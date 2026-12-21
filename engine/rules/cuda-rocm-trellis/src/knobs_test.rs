use super::prep_fuse::{resolve_tile, rocm_pre_ks, rocm_pre_tile};
use super::rocm_mma::Tune as RocmTune;
use super::{cuda_pre_ks, dtr_ks, dtr_tile, dtr_tile_for, moe, plan_target, tune::PickedTune};
use crate::{prefill_source, trellis_source};
use tessera_graph::{Dim, DimName::Rows, Graph};
use tessera_lower::form::named;
use tessera_lower::kept::Dense;
use tessera_lower::{Knobs, Pins, T, Tree};
use tessera_testkit::graphs::{linear, picked_trellis};

fn base_graph() -> Graph {
    linear(&[Dim::bounded(Rows, 64)], 128, 128)
}

/// A tree with `kernel` knobs set from `name=val` pairs.
fn tree_with<'a>(g: &'a Graph, kernel: &str, pairs: &str) -> Tree<'a> {
    let specs: Vec<_> = pairs
        .split_whitespace()
        .map(|kv| format!("{kernel}:{kv}"))
        .collect();
    scoped_tree(g, 64, "", &specs)
}

#[test]
fn t7_tile_knobs() {
    let g = base_graph();
    let tile = |t: &Tree, m, n| resolve_tile(t, "trellis_turned", m, n);
    let base = tree_with(&g, "trellis_turned", "");
    for (m, n, want) in [
        (24, 1024, 32),
        (80, 2048, 128),
        (80, 1024, 64),
        (256, 3072, 128),
    ] {
        assert_eq!(tile(&base, m, n), Ok(want));
    }
    // T7 regression: default thresholds preserve tile-32 and wide-N.
    let same = "prefill_min_groups=48 prefill_large_rows=128";
    let same = tree_with(&g, "trellis_turned", same);
    for (m, n, want) in [(24, 1024, 32), (80, 2048, 128), (80, 1024, 64)] {
        assert_eq!(tile(&same, m, n), Ok(want));
    }
    let forced = tree_with(&g, "trellis_turned", "prefill_tile=64");
    assert_eq!(tile(&forced, 24, 1024), Ok(64));
    let forced96 = tree_with(&g, "trellis_turned", "prefill_tile=96");
    assert_eq!(tile(&forced96, 24, 1024), Ok(96));
    let bad = tree_with(&g, "trellis_turned", "prefill_tile=80");
    assert!(tile(&bad, 24, 1024).is_err());
    let custom = "prefill_tile32_max_rows=64 prefill_wide_rows=128 prefill_wide_cols=4096";
    let custom = tree_with(&g, "trellis_turned", custom);
    for (m, n, want) in [(48, 2048, 32), (96, 2048, 64), (129, 4096, 128)] {
        assert_eq!(tile(&custom, m, n), Ok(want));
    }
}

#[test]
fn decode_schedule_knobs() {
    let g = base_graph();
    let ks = |t: &Tree, m| dtr_ks(m, 1024, 4096, t, "trellis_turned").unwrap();
    let base = tree_with(&g, "trellis_turned", "");
    for (m, want) in [(2, 16), (4, 16), (20, 8)] {
        assert_eq!(ks(&base, m), want);
    }
    let only_large = tree_with(&g, "trellis_turned", "target_large=16");
    assert_eq!((ks(&only_large, 4), ks(&only_large, 20)), (16, 2));
    let tuned = "small_rows=4 mid_rows=8 target_mid=32 split_cap_mid=4 split_cap_large=2";
    let tuned = tree_with(&g, "trellis_turned", tuned);
    for (m, want) in [(4, 4), (6, 4), (12, 2)] {
        assert_eq!(ks(&tuned, m), want);
    }
    for (m, want) in [(8, 8), (9, 16), (16, 16), (17, 32)] {
        assert_eq!(dtr_tile(&base, "trellis_mma", m), want);
    }
    let custom = tree_with(
        &g,
        "trellis_mma",
        "tile8_max_rows=4 tile16_max_rows=24 tile8_min_groups=64",
    );
    for (m, want) in [(4, 8), (5, 16), (24, 16), (25, 32)] {
        assert_eq!(dtr_tile(&custom, "trellis_mma", m), want);
    }
    assert_eq!(dtr_tile_for(&custom, "trellis_mma", 16, 64), 8);
    assert_eq!(dtr_tile_for(&custom, "trellis_mma", 16, 65), 16);
}

#[test]
fn prefill_moe_knobs() {
    let g = base_graph();
    let pks = |t: &Tree, m, n, tile| cuda_pre_ks(t, "trellis_turned", m, n, 4096, tile).unwrap();
    let base = tree_with(&g, "trellis_pre_sk", "");
    assert_eq!(pks(&base, 64, 1024, 64), 8);
    let hi = tree_with(&g, "trellis_pre_sk", "min_ibs=64");
    let lo = tree_with(&g, "trellis_pre_sk", "max_base=8");
    assert_eq!((pks(&hi, 64, 1024, 64), pks(&lo, 64, 1024, 64)), (1, 1));
    let capped = tree_with(
        &g,
        "trellis_pre_sk",
        "cap_small=4 cap_t128=2 cap=4 target=128",
    );
    assert_eq!(
        (pks(&capped, 64, 1024, 64), pks(&capped, 128, 3072, 128)),
        (4, 2)
    );
    let shifted = tree_with(&g, "trellis_pre_sk", "mid_base=4 cap=4");
    assert_eq!(pks(&shifted, 64, 1024, 64), 4);
    assert_eq!(moe::prefill_min_rows(&base, 64, 8), 192);
    assert_eq!(
        (
            moe::prefill_bm(&base, 767, 8, true),
            moe::prefill_bm(&base, 768, 8, true)
        ),
        (Ok(64), Ok(128))
    );
    for (rows, want) in [(31, 8), (32, 16), (96, 32)] {
        assert_eq!(moe::group_bm(&base, rows, 8), want);
    }
    let ratios = "pre_min_rows_per_expert=16 pre_bm_rows_per_expert=32 \
        group_bm32_per_expert=8 group_bm16_per_expert=2";
    let ratios = tree_with(&g, "picked_trellis", ratios);
    assert_eq!(moe::prefill_min_rows(&ratios, 64, 8), 128);
    assert_eq!(moe::prefill_bm(&ratios, 256, 8, true), Ok(128));
    assert_eq!(
        (moe::group_bm(&ratios, 16, 8), moe::group_bm(&ratios, 64, 8)),
        (16, 32)
    );
    let overrides = "pre_min_rows_per_expert=16 pre_min_rows=512 \
        pre_bm_rows_per_expert=32 pre_bm=64";
    let overrides = tree_with(&g, "picked_trellis", overrides);
    assert_eq!(moe::prefill_min_rows(&overrides, 64, 8), 512);
    assert_eq!(moe::prefill_bm(&overrides, 512, 8, true), Ok(64));
}

fn scoped_tree<'a>(g: &'a Graph, rows: u64, chip: &str, specs: &[impl AsRef<str>]) -> Tree<'a> {
    let mut knobs = Knobs::default();
    for spec in specs {
        knobs.parse(spec.as_ref()).unwrap();
    }
    let mut tree = Tree::new(g, 0, &[(Rows, rows)], &Pins::default(), &Dense).unwrap();
    tree.knobs = knobs;
    tree.chip = chip.into();
    tree
}

#[test]
fn scoped_trellis_knobs() {
    let g = base_graph();
    // Plan Rows=16 drives scoping even when op rows differ.
    let pairs = [
        ("trellis_turned:splits=2", 4),
        ("trellis_mma:tile8_max_rows=2", 4),
        ("trellis_turned:prefill_tile=64", 24),
        ("trellis_pre_sk:splits=2", 64),
        ("picked_trellis:pre_min_rows=512", 64),
        ("picked_trellis:pre_bm=128", 64),
        ("picked_trellis:group_bm32_per_expert=2", 32),
    ];
    let hit_s: Vec<_> = pairs
        .iter()
        .map(|(k, _)| format!("{k},rows=16..16,chip=sm_120"))
        .collect();
    let miss_s: Vec<_> = pairs
        .iter()
        .map(|(k, r)| format!("{k},rows={r}..{r},chip=sm_120"))
        .collect();
    let hit = scoped_tree(&g, 16, "sm_120", &hit_s);
    let miss_rows = scoped_tree(&g, 16, "sm_120", &miss_s);
    let miss_chip = scoped_tree(&g, 16, "sm_90", &hit_s);
    let eval = |t: &Tree| {
        (
            dtr_ks(4, 1024, 4096, t, "trellis_turned").unwrap(),
            dtr_tile(t, "trellis_mma", 4),
            resolve_tile(t, "trellis_turned", 24, 1024),
            cuda_pre_ks(t, "trellis_turned", 64, 1024, 4096, 64).unwrap(),
            moe::prefill_min_rows(t, 64, 8),
            moe::prefill_bm(t, 64, 8, true).unwrap(),
            moe::group_bm(t, 32, 8),
        )
    };
    let miss_want = (16, 8, Ok(32), 8, 192, 64, 16);
    assert_eq!(eval(&hit), (2, 16, Ok(64), 2, 512, 128, 32));
    assert_eq!(eval(&miss_rows), miss_want);
    assert_eq!(eval(&miss_chip), miss_want);
    let gm = |t: &Tree| PickedTune::at(&t.knobs, plan_target(t, 512)).group_min_rows();
    for (chip, sm, md, qa, o, dks, gmr) in [
        ("sm_120", 128, 128, 8, 4, (8, 16), 32),
        ("sm_121", 64, 128, 1, 1, (1, 8), 12),
        ("sm_90", 64, 64, 1, 1, (8, 16), 32),
    ] {
        let t = scoped_tree(&g, 512, chip, &[] as &[&str]);
        let tile = |n| resolve_tile(&t, "trellis_turned", 512, n);
        let sk = |n, k| cuda_pre_ks(&t, "trellis_turned", 512, n, k, 128).unwrap();
        assert_eq!(
            (tile(128), tile(512), sk(2048, 6144), sk(6144, 4096)),
            (Ok(sm), Ok(md), qa, o)
        );
        assert_eq!(
            (
                dtr_ks(1, 6144, 4096, &t, "trellis_turned").unwrap(),
                dtr_ks(4, 1536, 6144, &t, "trellis_turned").unwrap(),
                gm(&t),
            ),
            (dks.0, dks.1, gmr)
        );
        if chip == "sm_121" {
            let ks = |m, n, k| dtr_ks(m, n, k, &t, "trellis_turned").unwrap();
            let s121_got = (
                ks(8, 6144, 4096),
                ks(1, 4096, 2048),
                ks(16, 4096, 512),
                ks(16, 3072, 1536),
                ks(16, 6144, 2048),
                ks(12, 7168, 1536),
                ks(12, 7168, 512),
                ks(16, 128, 512),
            );
            assert_eq!(s121_got, (2, 4, 1, 2, 1, 2, 1, 4));
        }
    }
    let lo = scoped_tree(&g, 16, "sm_120", &["picked_trellis:group_min_rows=8"]);
    assert_eq!(gm(&lo), 8);
    let s121 = scoped_tree(&g, 256, "sm_121", &[] as &[&str]);
    let s121_off = scoped_tree(
        &g,
        256,
        "sm_121",
        &["trellis_turned:prefill_t128_tail_min=0"],
    );
    for (m, n, k, want_tile, want_sk) in [
        (192, 4096, 2048, 64, 1),
        (256, 4096, 2048, 96, 1),
        (512, 2048, 6144, 96, 1),
        (2048, 512, 512, 96, 1),
        (192, 6144, 4096, 64, 1),
        (384, 3072, 6144, 96, 1),
        (256, 5120, 4096, 128, 1),
        (128, 6144, 4096, 128, 1),
        (64, 6144, 4096, 64, 1),
        (256, 2048, 6144, 128, 3),
    ] {
        let tile = resolve_tile(&s121, "trellis_turned", m, n).unwrap();
        let sk = cuda_pre_ks(&s121, "trellis_turned", m, n, k, tile).unwrap();
        assert_eq!((tile, sk), (want_tile, want_sk), "m={m} n={n} k={k}");
    }
    assert_eq!(
        resolve_tile(&s121_off, "trellis_turned", 256, 4096),
        Ok(128)
    );
}

#[test]
fn trellis_entries() {
    let pre = "dtr_prep( dtr_reduce_epi( PTR_M1(k2,|4u) PTR_M1(k3,|6u) PTR_M1(k4,|8u) \
        DTR_PRE_DEF(dtr_pre_k4_t4, DTR_PRE_DEF(dtr_pre_k4_t4s, DTR_PRE_DEF(dtr_pre_k4_t4r, \
        DTR_PRE_DEF(dtr_pre_k4_t8, DTR_PRE_DEF(dtr_pre_k4_t8s, DTR_PRE_DEF(dtr_pre_k4_t8r, \
        DTR_PRE_DEF(dtr_pre_k4_t12, DTR_PRE_DEF(dtr_pre_k4_t12s, DTR_PRE_DEF(dtr_pre_k4_t12r, \
        DTR_PRE_DEF(dtr_pre_k4_t16, DTR_PRE_DEF(dtr_pre_k4_t16s, DTR_PRE_DEF(dtr_pre_k4_t16r,";
    for entry in pre.split_whitespace() {
        let e = entry.replace('|', " ");
        assert!(prefill_source().contains(&e), "missing {e}");
    }
    let tr = "DTR_K4_SET(dtr_k4_pmcgx, DTR_K4_PAIR(dtr_k4_t4, DTR_K4_SET(dtr_k4_mul1, \
        DTR_GEN_DEF(dtr_gen4, PTR_PMCGX_DEF(ptr_k3_pmcgx_t, PTR_PMCGX_DEF(ptr_k4_pmcgx_t, \
        PTR_BOOK_DEF(ptr_k2_mul1_t, PTR_BOOK_DEF(ptr_k4_mul1_t, PTR_KERNEL(ptr_pmcgx_t, \
        PTR_KERNEL(ptr_gen,";
    for entry in tr.split_whitespace() {
        assert!(trellis_source().contains(entry), "missing {entry}");
    }
}

/// Why `picked_trellis` declines a `form` site of `g` under `specs`.
fn picked_why(g: &Graph, form: &str, rows: u64, specs: &[&str]) -> Vec<String> {
    let pins = Pins::default().pin("w", named(form).unwrap());
    let mut tree = Tree::new(g, 0, &[(Rows, rows)], &pins, &Dense).unwrap();
    tree.chip = "sm_120".into();
    for spec in specs {
        tree.knobs.parse(&format!("picked_trellis:{spec}")).unwrap();
    }
    let rules = tessera_lower::rules();
    let rule = rules.iter().find(|r| r.name == "picked_trellis").unwrap();
    let mut out = Vec::new();
    for i in 0..tree.len() as u32 {
        out.extend(rule.propose.why_not(&tree, T(i)));
    }
    out
}

#[test]
fn knob_errors() {
    let g = base_graph();
    let t = |spec: &str| scoped_tree(&g, 64, "", &[spec]);
    let splits = t("trellis_turned:splits=7");
    assert!(dtr_ks(4, 1024, 4096, &splits, "trellis_turned").is_err());
    let pre_sk = t("trellis_pre_sk:splits=3");
    assert!(cuda_pre_ks(&pre_sk, "trellis_turned", 64, 1024, 4096, 64).is_err());
    assert!(moe::prefill_bm(&t("picked_trellis:pre_bm=100"), 64, 8, true).is_err());
    let small = picked_trellis([8, 4, 256, 256], true, true, 0);
    let wide = picked_trellis([128, 8, 2304, 1152], true, true, 0);
    let (k3, mx) = ("trellis_k3_pmcgx", "trellis_mix_pmcgx");
    for (g, form, rows, specs, want) in [
        (&small, k3, 1, &["split_k=4"][..], "split_k=4"),
        (&wide, k3, 1, &["split_k=2", "min_blocks=8"], "min_blocks=8"),
        (&wide, mx, 64, &["pf_min_blocks=4"], "pf_min_blocks=4"),
    ] {
        let why = picked_why(g, form, rows, specs);
        assert!(
            why.iter().any(|w| w.starts_with(want)),
            "{specs:?}: {why:?}"
        );
    }
}

#[test]
fn rocm_prefill_knobs() {
    let g = base_graph();
    let tune = |spec: &str| {
        let t = scoped_tree(&g, 64, "", &[format!("rocm_trellis_mma:{spec}")]);
        let at = |m| RocmTune::at(&t.knobs, plan_target(&t, m));
        (
            rocm_pre_tile(at(256), 256, 5120),
            rocm_pre_ks(at(128), 128, 1024, 4096),
        )
    };
    assert_eq!(tune("pre_sk_mid_base=32"), (256, 4));
    assert_eq!(tune("pre_t256_min_groups=41"), (128, 4));
    assert_eq!(tune("pre_full_grid=16"), (256, 1));
}
