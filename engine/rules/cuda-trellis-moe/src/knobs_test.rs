use super::moe_decode::{DecodeMoeTune, dec_pick, eff_split_k, pick_split_k, push_dec_prune};
use super::moe_prefill::{PrefillMoeTune, pf_pick, push_pf_prune};
use super::plan_target;
use tessera_graph::{Dim, DimName::Rows, Graph};
use tessera_lower::kept::Dense;
use tessera_lower::{Pins, Tree};
use tessera_testkit::graphs::linear;

/// A tree for `chip` with knobs from `specs`.
fn chip_tree<'a>(g: &'a Graph, rows: u64, chip: &str, specs: &[&str]) -> Tree<'a> {
    let mut tree = Tree::new(g, 0, &[(Rows, rows)], &Pins::default(), &Dense).unwrap();
    for spec in specs {
        tree.knobs.parse(spec).unwrap();
    }
    tree.chip = chip.into();
    tree
}

#[test]
fn scoped_moe_knobs() {
    let g = linear(&[Dim::bounded(Rows, 64)], 128, 128);
    for (chip, rpe, sw, fsk, fsk_wide, dec) in [
        ("sm_120", 8, 0, 0, 4, (32, 2, 2)),
        ("sm_121", 2, 1, 8, 6, (32, 2, 2)),
        ("sm_90", 0, 0, 0, 0, (8, 0, 4)),
    ] {
        let t = chip_tree(&g, 512, chip, &[]);
        let tgt = plan_target(&t, 512);
        let pf = PrefillMoeTune::at(&t.knobs, tgt);
        let dm = DecodeMoeTune::at(&t.knobs, tgt);
        assert_eq!(pf.fuse_f16_max_rpe(), if chip == "sm_120" { 24 } else { 0 });
        let got = (
            pf.min_rows_per_expert(),
            pf.down_swizzle(),
            dm.fc1_split_k(),
            dm.fc1_split_k_wide(),
        );
        assert_eq!(got, (rpe, sw, fsk, fsk_wide), "{chip}");
        let dec_rows = (dm.max_rows(), dm.max_rows_per_expert(), dm.group_min_rows());
        assert_eq!(dec_rows, dec, "{chip}");
        if chip == "sm_121" {
            let rpe = (pf.bm16_max_rpe(), pf.bm32_max_rpe(), pf.fuse_wide_max_rpe());
            assert_eq!(rpe, (3, 6, 6));
        }
    }
    for (ovr, want) in [
        (&[] as &[&str], [8, 7, 6]),
        (&["picked_trellis_decode:fc1_split_k=4"], [4, 4, 4]),
    ] {
        let t = chip_tree(&g, 4, "sm_121", ovr);
        let tgt = plan_target(&t, 4);
        let dm = DecodeMoeTune::at(&t.knobs, tgt);
        let got = [(6144, 512, 64), (3584, 512, 16), (3584, 512, 128)].map(|(h, f, s)| {
            let sk = eff_split_k(&t, tgt, &dm, (f / 128) * 2 * s);
            pick_split_k(h, f, s, sk)
        });
        assert_eq!(got, want);
    }
}

const PF_SLOTS: [&str; 5] = ["pf_fc1", "pf_fc1f1", "pf_fc1f2", "pf_dn1", "pf_dn2"];
fn chk_prune(defs: &[(&str, usize)], pfx: &str, book: usize, k2: u32, want_k: Option<usize>) {
    let g = |s| {
        defs.iter()
            .find(|d| d.0 == format!("{pfx}_{s}"))
            .map(|d| d.1)
    };
    let want = (Some(book), Some(k2 as usize), want_k);
    assert_eq!((g("ONLY_BOOK"), g("ONLY_K2"), g("ONLY_K")), want);
}
/// Uniform q7x and mul1-f16 decode and prefill entries.
#[test]
fn book_entries() {
    let chk_dec = |book: u32, k2: u32, tag: &str, want_k: Option<usize>| {
        for (slot, kind) in ["fc1", "down_s", "down_d"].iter().enumerate() {
            let (e, gen_k2, _) = dec_pick(slot, &[(k2, book); 3]);
            let want = format!("dec_{kind}_{tag}_v3");
            assert_eq!((e, gen_k2), (want.as_str(), false));
            let mut d = Vec::new();
            push_dec_prune(&mut d, e);
            chk_prune(&d, "DEC", book as usize, k2, want_k);
        }
    };
    let chk_pf = |book: u32, k2: u32, mx8: bool, tag: &str, want_k: Option<usize>| {
        for (slot, pfx) in PF_SLOTS.iter().enumerate() {
            let (e, gen_k2, _) = pf_pick(slot, &[(k2, book); 3], mx8, 64);
            assert_eq!((e, gen_k2), (format!("{pfx}_{tag}").as_str(), false));
            let mut d = Vec::new();
            push_pf_prune(&mut d, e);
            chk_prune(&d, "PF", book as usize, k2, want_k);
        }
    };
    for (k4, tag) in [(3, "k0p75"), (4, "k1"), (5, "k1p25")] {
        chk_dec(6, k4, &format!("{tag}_q7x"), None);
        for (mx8, sfx) in [(true, ""), (false, "_f16")] {
            chk_pf(6, k4, mx8, &format!("{tag}_q7x{sfx}"), None);
        }
    }
    assert_eq!(dec_pick(0, &[(3, 6), (5, 6), (4, 6)]).0, "dec_fc1_q7x_v3");
    for (k2, tag, pk2) in [
        (4u32, "k2", "k2"),
        (6, "k3", "k2"),
        (8, "k4", "k2"),
        (10, "k5", "k5"),
        (12, "k6", "k6"),
    ] {
        let wk = Some((k2 / 2) as usize);
        chk_dec(5, k2, &format!("{tag}_mul1_f16"), wk);
        chk_pf(5, k2, true, &format!("{tag}_mul1f"), wk);
        for (slot, pfx) in PF_SLOTS.iter().enumerate() {
            let want = format!("{pfx}_{pk2}");
            assert_eq!(pf_pick(slot, &[(k2, 5); 3], false, 64).0, want);
        }
    }
    for (codes, want) in [
        (&[(12, 5), (10, 5)][..], "dec_fc1_k6_gen_v3"),
        (&[(10, 5), (8, 3)], "dec_fc1_k5_gen_v3"),
        (&[(8, 5), (6, 5)], "dec_fc1_k2_gen_v3"),
    ] {
        assert_eq!(dec_pick(0, codes).0, want);
    }
}
