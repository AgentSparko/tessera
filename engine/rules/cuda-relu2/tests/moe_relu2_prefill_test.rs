//! Planner, needs, source, and CUDA tests for ReLU^2 prefill.

mod common;

use common::{R2Cfg, entry_of, ergo_moe_graph, l2, r2_knobs, rel_l2, shard4};
use tessera_cuda_linear as _;
use tessera_cuda_relu2 as _;
use tessera_device::{Backend, flatten_for, flatten_local};
use tessera_graph::{DimName::Rows, Graph, MoeShard, Op, PathSeg, Placement};
use tessera_interp::Tensor;
use tessera_lower::rule::ProposeFn;
use tessera_lower::{
    Compute, Device, Draft, Knobs, Plan, Platform, Rule, Settings, T, Term, Tree, Weight, form,
    lower, rules,
};
use tessera_mem::trellis;
use tessera_rule_cases::testing::cuda::{cuda_runner, cuda_sized, find_step, opt_bf16_x};
use tessera_rule_cases::testing::cuda::{ref_out, step_text};
use tessera_rule_cases::testing::{cuda::without_prefix, names};
use tessera_run::{Run, open};
use tessera_testkit::{Noise, cosine_f32, graphs::with_bf16_x, x_pair_of};

use form::{Load as Stored, named};
use tessera_cuda_rocm_trellis as _;
use tessera_cuda_trellis_moe as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_rules as _;

const R2_PF: &str = "picked_trellis_relu2_prefill";
#[rustfmt::skip]
const PF_PARITY: &[(u64, u64, &str, &str, u8, u64)] = &[
    (384, 256, "trellis_k2_mul1", "trellis_k2_mul1", 7, 96),
    (256, 256, "trellis_k4_mul1", "trellis_k4_mul1", 1, 96),
    (256, 256, "trellis_k3_pmcgx", "trellis_k3_pmcgx", 6, 96),
    (256, 256, "trellis_k2_mul1", "trellis_k3_pmcgx", 8, 96),
    (256, 256, "trellis_k2p5_pmul1x_f16", "trellis_k3_pmul1x_f16", 3, 96),
    (256, 256, "trellis_k2_mul1_f16", "trellis_k2_mul1_f16", 1, 96),
    (256, 256, "trellis_k3_mul1_f16", "trellis_k3_mul1_f16", 6, 96),
    (256, 256, "trellis_k4_mul1_f16", "trellis_k4_mul1_f16", 0, 96),
    (256, 256, "trellis_k5_mul1_f16", "trellis_k5_mul1_f16", 3, 96),
    (256, 256, "trellis_k6_mul1_f16", "trellis_k6_mul1_f16", 2, 96),
];

fn cuda_plat(arch: &str, name: &str, units: usize, bw: f64, mx8: bool) -> Platform {
    cuda_sized(arch, name, units, bw, Some(mx8))
}

fn gb10_plat() -> Platform {
    cuda_plat("sm_121", "NVIDIA GB10", 48, 273e9, true)
}
fn sm120_plat() -> Platform {
    cuda_plat("sm_120", "NVIDIA RTX 5090", 170, 1792e9, true)
}
fn sm89_plat() -> Platform {
    cuda_plat("sm_89", "NVIDIA sm_89", 128, 1008e9, false)
}

fn r2_device(
    plat: &Platform,
    up_f: &str,
    dn_f: &str,
    bf16: bool,
    compute: Compute,
    ranks: usize,
    rank: u32,
) -> Device {
    // Without this bar, decode takes small row counts.
    common::r2_device(plat, [up_f, dn_f], bf16, compute, ranks, rank)
        .without("picked_trellis_r2_dec_up")
        .without("picked_trellis_r2_dec_down")
}

fn r2_dev(plat: &Platform, up_f: &str, dn_f: &str, bf16: bool) -> Device {
    r2_device(plat, up_f, dn_f, bf16, Compute::Bf16, 1, 0)
}

fn pf_knobs(pairs: &[(&str, u64)]) -> Knobs {
    r2_knobs(R2_PF, pairs)
}

fn has_def(plan: &Plan, name: &str, needle: &str) -> bool {
    step_text(find_step(plan, name))
        .lines()
        .take_while(|line| line.starts_with("#define "))
        .any(|line| line == needle)
}

fn assert_pf_selected(plan: &Plan, label: &str) {
    let names = names(plan);
    for want in [
        "picked_trellis_r2_pf_group",
        "picked_trellis_r2_pf_prep",
        "picked_trellis_r2_pf_up",
        "picked_trellis_r2_pf_down",
    ] {
        assert!(
            names.contains(&want),
            "{label}: missing {want} in {names:?}"
        );
    }
    assert!(
        !names.iter().any(|n| n.starts_with("picked_trellis_mma")
            || n.starts_with("picked_trellis_pre")
            || *n == "picked_trellis_prep"),
        "{label}: unfused trellis step remained in {names:?}"
    );
}

fn assert_pf_declined(plan: &Plan, label: &str) {
    let names = names(plan);
    assert!(
        !names.iter().any(|n| n.starts_with("picked_trellis_r2_pf_")),
        "{label}: unexpected r2_pf step in {names:?}"
    );
}

#[test]
fn r2_ergo_shards() {
    let base = ergo_moe_graph(R2Cfg::ergo());
    let [tp, ep, epbal] =
        [MoeShard::Tp, MoeShard::Ep, MoeShard::EpBal(24)].map(|m| shard4(&base, m));
    let low = |g: &Graph, r: u64, d: &Device| lower(g, 0, &[(Rows, r)], d).unwrap();
    let shards = [
        ("tp-r0", &tp, 0u32),
        ("ep-r0", &ep, 0),
        ("ep-r1", &ep, 1),
        ("epbal-r1", &epbal, 1),
    ];
    for (pname, plat) in [("gb10", gb10_plat()), ("sm120", sm120_plat())] {
        for (sname, g, rank) in shards {
            let f = "trellis_k2_mul1";
            let dev = r2_device(&plat, f, f, true, Compute::Bf16, 4, rank);
            for r in [1, 4, 8, 9, 18, 36, 72] {
                assert_pf_declined(&low(g, r, &dev), &format!("{pname}/{sname}/spec={r}"));
            }
            let (dec_cap, bm128_min) = if pname == "gb10" {
                (288, 2048)
            } else {
                (72, 1024)
            };
            for r in [
                16, 64, 73, 74, 256, 288, 289, 512, 768, 896, 1023, 1024, 2048,
            ] {
                let lbl = format!("{pname}/{sname}/rows={r}");
                let p = low(g, r, &dev);
                if r <= dec_cap {
                    assert_pf_declined(&p, &lbl);
                    continue;
                }
                assert_pf_selected(&p, &lbl);
                let want = match (r >= bm128_min, pname) {
                    (true, _) => ("r2_pf16_up_k2_mul1", "r2_pf16_dn1_k2_mul1"),
                    (_, "gb10") => ("r2_pf_up_k2_mul1", "r2_pf_dn1_k2_mul1"),
                    _ => ("r2_pf_up_k2_mul1", "r2_pf_dn2_k2_mul1"),
                };
                let up = entry_of(&p, "picked_trellis_r2_pf_up");
                let dn = entry_of(&p, "picked_trellis_r2_pf_down");
                assert_eq!((up, dn), want, "{lbl}");
            }
            let ex = r2_device(&plat, f, f, true, Compute::Exact, 4, rank);
            assert_pf_declined(&low(g, 256, &ex), "exact");
        }
    }
    let f = "trellis_k2_mul1";
    let d89 = r2_device(&sm89_plat(), f, f, true, Compute::Bf16, 4, 0);
    let p89 = low(&tp, 256, &d89);
    assert_pf_selected(&p89, "sm89/tp-r0");
    assert_eq!(entry_of(&p89, "picked_trellis_r2_pf_up"), "r2_pf_up_k2_f16");
    let (u2, d2) = ("trellis_k2p5_pmul1x_f16", "trellis_k3_pmul1x_f16");
    let dk2 = r2_device(&sm120_plat(), u2, d2, true, Compute::Bf16, 4, 0);
    for r in [512, 2048] {
        let pk2 = low(&tp, r, &dk2);
        assert_pf_selected(&pk2, &format!("sm120/k2p5/rows={r}"));
        let got =
            ["prep", "up", "down"].map(|s| entry_of(&pk2, &format!("picked_trellis_r2_pf_{s}")));
        assert_eq!(
            got,
            ["r2_pf_prep_f16", "r2_pf_up_k2_f16", "r2_pf_dn2_k2_f16"]
        );
    }
    let mut ep_base = base.clone();
    for w in &mut ep_base.weights {
        if w.path.last() == Some(&PathSeg::Field("expert_norm".into())) {
            w.ty.placement = Placement::split(0);
        }
    }
    let ep_rgm = shard4(&ep_base, MoeShard::Ep);
    let bdev = || r2_device(&sm120_plat(), f, f, true, Compute::Bf16, 4, 0);
    let (rgm, dn) = ("rms_gather_mix", "picked_trellis_r2_pf_down");
    let (mut ep_dev, mut dec, mut slow, mut unm) = (bdev(), bdev(), bdev(), ep_rgm.clone());
    let ep_def = low(&ep_rgm, 256, &ep_dev);
    assert!(names(&ep_def).contains(&rgm));
    ep_dev.knobs = pf_knobs(&[("skip_zero", 0)]);
    let ep_nosz = low(&ep_rgm, 256, &ep_dev);
    let (def_k, nosz) = (lkey(&ep_def, dn), lkey(&ep_nosz, dn));
    ep_dev.knobs = pf_knobs(&[("skip_zero", 1)]);
    assert!(def_k == lkey(&low(&ep_rgm, 256, &ep_dev), dn) && def_k != nosz);
    let ld = find_step(&ep_def, dn).kernel.load(0).unwrap();
    let ln = find_step(&ep_nosz, dn).kernel.load(0).unwrap();
    assert_eq!((ld.written, ln.written), (8_388_608.0, 33_554_432.0));
    assert_eq!(ld.trip.fp8_flops, ln.trip.fp8_flops);
    dec.knobs.set("rms_gather_mix:cache_trips", 0).unwrap();
    slow.fit([(find_step(&ep_def, rgm), 1e-1)]);
    unm.regions.clear();
    fn mix(t: &Tree, a: T) -> Option<Vec<Draft>> {
        let mean = rules().into_iter().find(|r| r.name == "mean")?;
        matches!(t.node(a).term, Term::Op(Op::Mix(_))).then(|| mean.propose.at(t, a))?
    }
    let mr = Rule::made(rgm, "t", mix as ProposeFn);
    let mp = low(&ep_rgm, 256, &dec.clone().adding(mr).favoring(rgm));
    assert_eq!((find_step(&mp, "mix").rule, lkey(&mp, dn)), (rgm, nosz));
    for (g, d) in [
        (&ep_rgm, bdev().without(rgm)),
        (&ep_rgm, bdev().favoring("lane_norm")),
        (&ep_rgm, dec),
        (&ep_rgm, slow),
        (&unm, ep_dev),
    ] {
        assert_eq!(lkey(&low(g, 256, &d), dn), nosz);
    }
}

#[test]
fn r2_step_fusion() {
    let g = ergo_moe_graph(R2Cfg {
        with_tail: false,
        ..R2Cfg::small()
    });
    let dev = r2_dev(&gb10_plat(), "trellis_k2_mul1", "trellis_k2_mul1", true);
    let pf = lower(&g, 0, &[(Rows, 96)], &dev).unwrap();
    assert_eq!(
        names(&pf),
        vec![
            "picked_trellis_r2_pf_group",
            "picked_trellis_r2_pf_prep",
            "picked_trellis_r2_pf_up",
            "picked_trellis_r2_pf_down",
        ],
    );
}

#[test]
fn r2_format_matrix() {
    let plats = [("gb10", gb10_plat(), true), ("sm89", sm89_plat(), false)];
    let forms = [
        ("trellis_k2_mul1", "trellis_k2_mul1", true),
        ("trellis_k3_mul1", "trellis_k3_mul1", true),
        ("trellis_k4_mul1", "trellis_k4_mul1", true),
        ("trellis_k3_pmcgx", "trellis_k3_pmcgx", true),
        ("trellis_k4_pmcgx", "trellis_k4_pmcgx", true),
        ("trellis_k2_mul1", "trellis_k3_pmcgx", true),
        ("trellis_k1p5_pmcgx", "trellis_k1p5_pmcgx", false),
        ("trellis_k2p5_pmul1x_f16", "trellis_k2p5_pmul1x_f16", false),
    ];
    for (si, so) in [(true, true), (true, false), (false, true), (false, false)] {
        let g = ergo_moe_graph(R2Cfg {
            signs_in: si,
            signs_out: so,
            ffn: 512,
            ..R2Cfg::small()
        });
        for &(up_f, dn_f, mx8_form) in &forms {
            for bf16 in [false, true] {
                for &(pname, ref plat, has_mx8) in &plats {
                    let p = lower(&g, 0, &[(Rows, 96)], &r2_dev(plat, up_f, dn_f, bf16)).unwrap();
                    let lbl = format!("{pname}/{up_f}/{dn_f}/bf={bf16}/si={si}/so={so}");
                    assert_pf_selected(&p, &lbl);
                    let prep = if mx8_form && has_mx8 {
                        "r2_pf_prep"
                    } else {
                        "r2_pf_prep_f16"
                    };
                    assert_eq!(entry_of(&p, "picked_trellis_r2_pf_prep"), prep, "{lbl}");
                }
            }
        }
    }
}

#[test]
fn r2_extra_reader() {
    let g = ergo_moe_graph(R2Cfg {
        extra_relu_reader: true,
        ..R2Cfg::small()
    });
    let dev = r2_dev(&gb10_plat(), "trellis_k2_mul1", "trellis_k2_mul1", true);
    assert_pf_declined(&lower(&g, 0, &[(Rows, 96)], &dev).unwrap(), "extra-reader");
}

fn lkey(plan: &Plan, step: &str) -> u64 {
    find_step(plan, step).kernel.load_key().expect("load key")
}

#[test]
fn knob_overrides_apply() {
    let (g, plat) = (ergo_moe_graph(R2Cfg::small()), gb10_plat());
    let (p, u, d) = (
        "picked_trellis_r2_pf_prep",
        "picked_trellis_r2_pf_up",
        "picked_trellis_r2_pf_down",
    );
    let run = |k: Knobs| {
        let mut dev = r2_dev(&plat, "trellis_k2_mul1", "trellis_k2_mul1", true);
        dev.knobs = k;
        lower(&g, 0, &[(Rows, 96)], &dev).unwrap()
    };
    let lk = |pairs: &[(&str, u64)]| run(pf_knobs(pairs));
    let (pf, pf16) = (lk(&[("dual_ob", 0)]), lk(&[("bm", 128)]));
    assert_eq!(entry_of(&lk(&[("mx8_dual_ob", 1)]), d), "r2_pf_dn2_k2_mul1");
    assert_pf_selected(&pf, "knob-prefill");
    assert_pf_selected(&pf16, "knob-bm128");
    assert_eq!(entry_of(&pf, d), "r2_pf_dn1_k2_mul1");
    assert_eq!(entry_of(&pf16, u), "r2_pf16_up_k2_mul1");
    assert_eq!(entry_of(&pf16, d), "r2_pf16_dn1_k2_mul1");
    assert!(!has_def(&pf16, d, "#define R2_PF_DN_SWIZZLE 8"));
    let dn2 = lk(&[("bm", 128), ("dual_ob", 1)]);
    assert_eq!(entry_of(&dn2, d), "r2_pf_dn2_k2_mul1");
    let sh = lk(&[("bm", 128), ("dual_ob", 0), ("dn_split_half", 1)]);
    assert_eq!(entry_of(&sh, d), "r2_pf_dn1_k2_mul1");
    assert_eq!(find_step(&sh, d).kernel.needs().group_bytes, 17_472);
    assert_ne!(lkey(&pf16, d), lkey(&sh, d));
    for (base, bm, dob, shv) in [(&pf16, 128, 0, 0), (&dn2, 128, 1, 0), (&pf, 64, 0, 1)] {
        let got = lk(&[("bm", bm), ("dual_ob", dob), ("dn_split_half", shv)]);
        assert_eq!(lkey(base, d), lkey(&got, d));
    }
    let bad = "picked_trellis_relu2_prefill:dn_split_half=2";
    assert!(Knobs::default().parse(bad).is_err());
    let sz = lk(&[("bm", 128), ("dual_ob", 1), ("skip_zero", 1)]);
    assert!(lkey(&pf16, d) != lkey(&dn2, d) && lkey(&dn2, d) == lkey(&sz, d));
    let sw = lk(&[("bm", 128), ("down_swizzle", 8)]);
    assert!(has_def(&sw, d, "#define R2_PF_DN_SWIZZLE 8") && lkey(&pf16, d) != lkey(&sw, d));
    let cs = lk(&[("bm", 128), ("pre_cs", 1)]);
    let cs_d = "#define R2_PF_PRE_CS 1";
    for s in [p, u] {
        assert!(
            !has_def(&pf16, s, cs_d) && has_def(&cs, s, cs_d) && lkey(&pf16, s) != lkey(&cs, s)
        );
    }
    let blk = lk(&[
        ("prep_min_blocks", 8),
        ("up8_k2_min_blocks", 4),
        ("up_min_blocks", 1),
        ("dn_min_blocks", 1),
    ]);
    for (s, def) in [
        (p, "#define R2_PF_PREP_BLK 8"),
        (u, "#define R2_PF_UP8_K2_BLK 4"),
        (u, "#define R2_PF_UP_BLK 1"),
        (d, "#define R2_PF_DN_BLK 1"),
    ] {
        assert!(!has_def(&pf, s, def) && has_def(&blk, s, def) && lkey(&pf, s) != lkey(&blk, s));
    }
    // Plan Rows=96 (not routed picks 192) drives knob row scoping.
    let k_rule = "picked_trellis_relu2_prefill:prep_min_blocks=8";
    for (r, want) in [(96, true), (192, false)] {
        let mut k = Knobs::default();
        k.parse(&format!("{k_rule},rows={r}..{r}")).unwrap();
        assert_eq!(has_def(&run(k), p, "#define R2_PF_PREP_BLK 8"), want);
    }
}

#[test]
fn r2_needs_and_smem() {
    let (g, plat) = (ergo_moe_graph(R2Cfg::small()), sm120_plat());
    for (form, bm, dual_ob, up_smem, dn_smem) in [
        ("trellis_k2_mul1", 64u64, 1u64, 21_248usize, 17_472usize),
        ("trellis_k3_mul1", 64, 1, 38_400, 38_464),
        ("trellis_k4_mul1", 64, 1, 42_496, 42_560),
        ("trellis_k3_pmcgx", 64, 0, 38_400, 38_464),
        ("trellis_k4_pmcgx", 64, 0, 42_496, 42_560),
        ("trellis_k2_pmcgx", 64, 0, 42_560, 42_560),
        ("trellis_k2_mul1", 128, 1, 34_816, 17_472),
        ("trellis_k2_mul1", 128, 0, 34_816, 34_880),
        ("trellis_k3_mul1", 128, 0, 34_816, 34_880),
        ("trellis_k4_mul1", 128, 0, 43_008, 43_072),
        ("trellis_k2_pmcgx", 128, 0, 43_072, 43_072),
    ] {
        let mut dev = r2_dev(&plat, form, form, true);
        dev.knobs = pf_knobs(&[("bm", bm), ("dual_ob", dual_ob)]);
        let plan = lower(&g, 0, &[(Rows, 96)], &dev).unwrap();
        assert_pf_selected(&plan, form);
        for (name, want) in [
            ("picked_trellis_r2_pf_prep", 9_216usize),
            ("picked_trellis_r2_pf_up", up_smem),
            ("picked_trellis_r2_pf_down", dn_smem),
        ] {
            let needs = find_step(&plan, name).kernel.needs();
            assert!(
                needs.mxfp8_tile && needs.group_bytes == want,
                "{form}/{bm}/{dual_ob}/{name}"
            );
        }
        assert_eq!(
            find_step(&plan, "picked_trellis_r2_pf_group")
                .kernel
                .needs()
                .group_bytes,
            8_256
        );
    }
}

#[test]
fn mul1_f16_prefill_metadata() {
    let g = ergo_moe_graph(R2Cfg::small());
    let (up, dn) = ("picked_trellis_r2_pf_up", "picked_trellis_r2_pf_down");
    let forms = [
        ("trellis_k2_mul1_f16", 4u32),
        ("trellis_k3_mul1_f16", 6),
        ("trellis_k4_mul1_f16", 8),
        ("trellis_k5_mul1_f16", 10),
        ("trellis_k6_mul1_f16", 12),
    ];
    for (form, k2) in forms {
        let ww = 256 * k2 as usize;
        let f16 = (2 * 4096 + if ww <= 2048 { 2 * ww } else { ww }) * 4;
        for (plat, mx8) in [
            (sm89_plat(), false),
            (sm120_plat(), true),
            (gb10_plat(), true),
        ] {
            let mut dev = r2_dev(&plat, form, form, true);
            for (dual, dn_e) in [(0u64, "r2_pf_dn1_k2_f16"), (1, "r2_pf_dn2_k2_f16")] {
                dev.knobs = pf_knobs(&[("bm", 64), ("dual_ob", dual)]);
                let p = lower(&g, 0, &[(Rows, 96)], &dev).unwrap();
                let lbl = format!("{form}/mx8={mx8}/dual={dual}");
                assert_pf_selected(&p, &lbl);
                assert_eq!(entry_of(&p, up), "r2_pf_up_k2_f16", "{lbl}");
                assert_eq!(entry_of(&p, dn), dn_e, "{lbl}");
                for s in [up, dn] {
                    let step = find_step(&p, s);
                    let bits = format!("#define R2_PF_K2_BITS {k2}");
                    assert!(has_def(&p, s, "#define R2_PF_FORCE_FP16 1"), "{lbl}/{s}");
                    assert!(has_def(&p, s, "#define R2_PF_K2_BOOK 5"), "{lbl}/{s}");
                    assert!(has_def(&p, s, &bits), "{lbl}/{s}");
                    assert_eq!(step.kernel.needs().group_bytes, f16, "{lbl}/{s}");
                    assert_eq!(step.kernel.load(0).unwrap().group_bytes, f16 as f64);
                }
            }
            if !mx8 {
                continue;
            }
            dev.knobs = pf_knobs(&[("mx8_f16", 1), ("bm", 64), ("dual_ob", 0)]);
            let p = lower(&g, 0, &[(Rows, 96)], &dev).unwrap();
            if k2 <= 8 {
                assert_eq!(entry_of(&p, up), "r2_pf_up_k2_mx8");
                assert_eq!(entry_of(&p, dn), "r2_pf_dn1_k2_mx8");
                assert!(!has_def(&p, up, "#define R2_PF_FORCE_FP16 1"));
                let (u, d) = (find_step(&p, up), find_step(&p, dn));
                assert_eq!(
                    (u.kernel.needs().group_bytes, d.kernel.needs().group_bytes),
                    (21_248, 17_408)
                );
                assert_eq!(u.kernel.load(0).unwrap().group_bytes, 21_248.0);
                assert_eq!(d.kernel.load(0).unwrap().group_bytes, 17_408.0);
            } else {
                assert_eq!(entry_of(&p, up), "r2_pf_up_k2_f16");
                assert_eq!(entry_of(&p, dn), "r2_pf_dn1_k2_f16");
                assert!(has_def(&p, up, "#define R2_PF_FORCE_FP16 1"));
                assert_eq!(find_step(&p, up).kernel.needs().group_bytes, f16);
                assert_eq!(find_step(&p, dn).kernel.needs().group_bytes, f16);
            }
        }
    }
    for &(h, f, up_f, dn_f, mask, rows) in PF_PARITY {
        let (si, so, bf16, tail) = (
            mask & 1 != 0,
            mask & 2 != 0,
            mask & 4 != 0,
            mask & 8 != 0 || mask == 7,
        );
        let cfg = R2Cfg::new(8, 2, h, f, si, so, tail);
        let g = opt_bf16_x(ergo_moe_graph(cfg), bf16);
        for plat in [gb10_plat(), sm120_plat()] {
            let a8 = up_f.ends_with("pmul1x_f16");
            let mut dev = r2_dev(&plat, up_f, dn_f, bf16);
            dev.knobs = pf_knobs(&[("a8", u64::from(a8))]);
            let p = lower(&g, 0, &[(Rows, rows)], &dev.favoring(R2_PF)).unwrap();
            assert_pf_selected(&p, &format!("{up_f}/{dn_f}/m={mask}"));
        }
    }
}

/// A8 needs int8 `mma.sync` and `cp.async`, so sm_86 qualifies.
#[test]
fn a8_ampere_select() {
    let (f, plat) = (
        "trellis_k2p5_pmul1x_f16",
        Platform::preset("cuda", "sm_86").unwrap(),
    );
    let mut dev = r2_dev(&plat, f, f, false);
    dev.knobs = pf_knobs(&[("a8", 1)]);
    let (g, at) = (
        ergo_moe_graph(R2Cfg::new(8, 2, 256, 256, false, false, false)),
        [(Rows, 96)],
    );
    let plan = lower(&g, 0, &at, &dev).unwrap();
    assert!(has_def(
        &plan,
        "picked_trellis_r2_pf_up",
        "#define R2_PF_A8 1"
    ));
    let knobs = tessera_lower::explain(&g, 0, &at, &dev).unwrap().knobs;
    assert!(
        knobs.iter().any(|k| k.kernel == R2_PF && k.name == "a8"),
        "{knobs:?}"
    );
    // Dense keeps A8 where MXFP8 cannot serve it.
    for f in [f, "trellis_k3_pmul1x_f16"] {
        let mut dev = tessera_rule_cases::testing::trellis::pinned(&plat, Compute::Bf16, f);
        for kv in ["a8=1", "a8_scale=1", "mx8_f16=1"] {
            dev.knobs.parse(&format!("trellis_turned:{kv}")).unwrap();
        }
        let g = tessera_testkit::graphs::turned(&[tessera_graph::Dim::bounded(Rows, 256)]);
        let plan = lower(&g, 0, &[(Rows, 130)], &dev).unwrap();
        let a8 = plan
            .steps
            .iter()
            .find(|s| s.kernel.name().starts_with("trellis_turned_a8"));
        let a8 = a8.unwrap_or_else(|| panic!("{f}: no A8 step"));
        assert!(step_text(a8).contains("#define DTR_FORCE_FP16 1"), "{f}");
        let knobs = tessera_lower::explain(&g, 0, &[(Rows, 130)], &dev)
            .unwrap()
            .knobs;
        let read = |n: &str| {
            knobs
                .iter()
                .any(|k| k.kernel == "trellis_turned" && k.name == n)
        };
        assert!(read("a8") && read("a8_scale"), "{knobs:?}");
    }
}

#[test]
fn r2_source_symbols() {
    let grp_flat = flatten_for(
        Backend::Cuda,
        "moe_relu2_group.kernel",
        include_str!("../src/relu2/group.cu"),
    );
    assert!(grp_flat.contains("r2_pf_group"), "missing r2_pf_group");
    let pf_flat = flatten_local(
        Backend::Cuda,
        "moe_relu2_pf.kernel",
        include_str!("../src/relu2/prefill.cu"),
        &[("a8.cuh", tessera_cuda_trellis_a8::A8_CUH)],
    );
    for needle in [
        "r2_pf_prep",
        "R2_PF_UP_FAMILY(r2_pf_up,",
        "R2_PF_UP_FAMILY(r2_pf16_up,",
        "R2_PF_DN_FAMILY(r2_pf_dn1,",
        "R2_PF_DN_FAMILY(r2_pf_dn2,",
        "R2_PF_DN_FAMILY(r2_pf16_dn1,",
        "_k2_mul1",
        "_k3_mul1",
        "_k4_mul1",
        "_k3_pmcgx",
        "_k4_pmcgx",
        "_gen",
    ] {
        assert!(pf_flat.contains(needle), "missing {needle}");
    }
    let cfg = R2Cfg::new(4, 2, 128, 128, true, true, true);
    let (g, mut rng) = (ergo_moe_graph(cfg), Noise(19));
    let w = R2Weights::make(cfg, "trellis_k2_mul1", "trellis_k2_mul1", &mut rng);
    let ins = [
        rand_f32(vec![2, 128], 0.5, &mut rng),
        Tensor::u32(vec![2, 2], vec![0, 2, 1, 3]),
        Tensor::f32(vec![2, 2], vec![0.6, 0.4, 0.3, 0.7]),
    ];
    let out = eval_ref(&g, &w, cfg, &ins);
    assert!(out.len() == 256 && out.iter().all(|v| v.is_finite()));
}

fn cuda_mx8_runner() -> Option<(Settings, Platform)> {
    cuda_runner().filter(|(_, gpu)| gpu.mxfp8_tile().is_some())
}

fn rand_f32(shape: Vec<usize>, scale: f32, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * scale).collect())
}

fn rand_signs(len: usize, rng: &mut Noise) -> Tensor {
    Tensor::f32(
        vec![len],
        (0..len)
            .map(|_| if (rng.word() & 1) == 0 { 1.0 } else { -1.0 })
            .collect(),
    )
}

fn pack_trellis(e: usize, in_d: usize, out_d: usize, fname: &str, rng: &mut Noise) -> Vec<u8> {
    let (k2, _) = trellis::parse_form_half(fname).unwrap();
    let raw: Vec<u8> = (0..e * out_d * in_d * k2 as usize / 16)
        .map(|_| (rng.word() & 0xFF) as u8)
        .collect();
    trellis::packed(in_d, out_d, 1, &raw)
}

struct R2Weights {
    up_form: &'static dyn Stored,
    dn_form: &'static dyn Stored,
    signs_in: Option<Tensor>,
    up_w: Vec<u8>,
    up_su: Tensor,
    up_sv: Tensor,
    dn_w: Vec<u8>,
    dn_su: Tensor,
    dn_sv: Tensor,
    signs_out: Option<Tensor>,
    expert_norm: Option<Tensor>,
}

impl R2Weights {
    fn make(cfg: R2Cfg, up_name: &str, dn_name: &str, rng: &mut Noise) -> Self {
        let (e, h, f) = (cfg.experts as usize, cfg.hidden as usize, cfg.ffn as usize);
        Self {
            up_form: named(up_name).unwrap(),
            dn_form: named(dn_name).unwrap(),
            signs_in: cfg.signs_in.then(|| rand_signs(h, rng)),
            up_w: pack_trellis(e, h, f, up_name, rng),
            up_su: rand_f32(vec![e, h], 0.5, rng),
            up_sv: rand_f32(vec![e, f], 0.5, rng),
            dn_w: pack_trellis(e, f, h, dn_name, rng),
            dn_su: rand_f32(vec![e, f], 0.5, rng),
            dn_sv: rand_f32(vec![e, h], 0.5, rng),
            signs_out: cfg.signs_out.then(|| rand_signs(h, rng)),
            expert_norm: cfg.with_tail.then(|| rand_f32(vec![e, h], 0.8, rng)),
        }
    }

    fn ref_tensors(&self, cfg: R2Cfg) -> Vec<Tensor> {
        let (e, h, f) = (cfg.experts as usize, cfg.hidden as usize, cfg.ffn as usize);
        let mut out: Vec<Tensor> = self.signs_in.iter().cloned().collect();
        out.push(Tensor::f32(
            vec![e, f, h],
            self.up_form.unpack_all(&self.up_w),
        ));
        out.extend([self.up_su.clone(), self.up_sv.clone()]);
        out.push(Tensor::f32(
            vec![e, h, f],
            self.dn_form.unpack_all(&self.dn_w),
        ));
        out.extend([self.dn_su.clone(), self.dn_sv.clone()]);
        out.extend(self.signs_out.iter().cloned());
        out.extend(self.expert_norm.iter().cloned());
        out
    }

    fn load_into(&self, r: &mut dyn Run) {
        let mut wi = 0u32;
        if let Some(t) = &self.signs_in {
            r.load(wi, t.view()).unwrap();
            wi += 1;
        }
        for (form, w, su, sv) in [
            (self.up_form, &self.up_w, &self.up_su, &self.up_sv),
            (self.dn_form, &self.dn_w, &self.dn_su, &self.dn_sv),
        ] {
            r.load_weight(wi, &Weight::Packed(form, w.clone())).unwrap();
            r.load(wi + 1, su.view()).unwrap();
            r.load(wi + 2, sv.view()).unwrap();
            wi += 3;
        }
        for t in self.signs_out.iter().chain(&self.expert_norm) {
            r.load(wi, t.view()).unwrap();
            wi += 1;
        }
    }
}

fn make_ids(rows: usize, top_k: usize, experts: u32, rng: &mut Noise) -> Tensor {
    let mut ids = Vec::with_capacity(rows * top_k);
    for _ in 0..rows {
        let base = rng.word() % experts;
        ids.extend((0..top_k).map(|j| (base + j as u32 * 3) % experts));
    }
    Tensor::u32(vec![rows, top_k], ids)
}

/// Reference and device inputs: x, ids and tail gates.
fn pf_inputs(cfg: R2Cfg, rows: usize, bf16: bool, rng: &mut Noise) -> [Vec<Tensor>; 2] {
    let h = cfg.hidden as usize;
    let x_vals: Vec<f32> = (0..rows * h).map(|_| rng.draw() * 0.5).collect();
    let (xr, xg) = x_pair_of(vec![rows, h], x_vals, bf16);
    let ids = make_ids(rows, cfg.top_k as usize, cfg.experts as u32, rng);
    let (mut r_ins, mut g_ins) = (vec![xr, ids.clone()], vec![xg, ids]);
    if cfg.with_tail {
        let gates = rand_f32(vec![rows, cfg.top_k as usize], 0.5, rng);
        r_ins.push(gates.clone());
        g_ins.push(gates);
    }
    [r_ins, g_ins]
}

type PfRun = (Settings, Platform, Noise, Graph, R2Weights);

/// MXFP8 GPU, rng, graph and `form` weights for `cfg`.
fn pf_run(seed: u64, cfg: R2Cfg, form: &str) -> Option<PfRun> {
    let (set, gpu) = cuda_mx8_runner()?;
    let mut rng = Noise(seed);
    let w = R2Weights::make(cfg, form, form, &mut rng);
    Some((set, gpu, rng, ergo_moe_graph(cfg), w))
}

fn assert_pf_close(got: &[f32], want: &[f32], lbl: &str) {
    let ok = got.iter().all(|v| v.is_finite()) && cosine_f32(got, want) >= 0.995;
    assert!(ok, "{lbl}");
}

fn unfused_plan(g: &Graph, rows: u64, base_dev: &Device) -> Plan {
    let p = without_prefix(g, rows, base_dev, "picked_trellis_r2_pf_");
    let names = names(&p);
    assert!(
        names.contains(&"picked_trellis_group"),
        "missing group: {names:?}"
    );
    assert!(
        names
            .iter()
            .any(|n| n.starts_with("picked_pf_t_") || n.starts_with("picked_trellis_prep")),
        "missing unfused trellis baseline: {names:?}"
    );
    p
}

fn eval_plan(plan: Plan, set: &Settings, w: &R2Weights, ins: &[Tensor]) -> Vec<f32> {
    let mut runner = open(plan, set).unwrap();
    w.load_into(&mut *runner);
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    runner
        .run(&views)
        .unwrap()
        .remove(0)
        .floats()
        .unwrap()
        .to_vec()
}

fn eval_ref(base: &Graph, w: &R2Weights, cfg: R2Cfg, ins: &[Tensor]) -> Vec<f32> {
    ref_out(base, &w.ref_tensors(cfg), ins)
}

#[test]
fn cuda_pf_parity() {
    let Some((set, gpu)) = cuda_mx8_runner() else {
        return;
    };
    let mut rng = Noise(0x2A1E_5090);
    // Covers odd n_ob=3 (384), k2/k3/k4, signs, bf16_io, and tail.
    for &(h, f, up_f, dn_f, mask, rows) in PF_PARITY {
        let (si, so, bf16, tail) = (
            mask & 1 != 0,
            mask & 2 != 0,
            mask & 4 != 0,
            mask & 8 != 0 || mask == 7,
        );
        let cfg = R2Cfg::new(8, 2, h, f, si, so, tail);
        let base = ergo_moe_graph(cfg);
        let g = opt_bf16_x(base.clone(), bf16);
        let w = R2Weights::make(cfg, up_f, dn_f, &mut rng);
        let mut dev = r2_dev(&gpu, up_f, dn_f, bf16);
        let a8 = up_f.ends_with("pmul1x_f16");
        dev.knobs = pf_knobs(&[("a8", u64::from(a8))]);
        let fused = lower(&g, 0, &[(Rows, rows)], &dev.clone().favoring(R2_PF)).unwrap();
        let lbl = format!("{up_f}/{dn_f}/h={h}/bf={bf16}/tail={tail}");
        assert_pf_selected(&fused, &lbl);
        let a8_up = has_def(&fused, "picked_trellis_r2_pf_up", "#define R2_PF_A8 1");
        assert_eq!(a8_up, a8, "{lbl}");
        let unfused = unfused_plan(&g, rows, &dev);
        let [r_ins, g_ins] = pf_inputs(cfg, rows as usize, bf16, &mut rng);
        let ref_y = eval_ref(&base, &w, cfg, &r_ins);
        let (got, unf) = (
            eval_plan(fused, &set, &w, &g_ins),
            eval_plan(unfused, &set, &w, &g_ins),
        );
        assert!(got.iter().all(|v| v.is_finite()), "{lbl}: non-finite");
        let (cu, cr) = (cosine_f32(&got, &unf), cosine_f32(&got, &ref_y));
        assert!(cu >= 0.995 && cr >= 0.995, "{lbl}: cu={cu} cr={cr}");
        if !tail {
            assert!(l2(&ref_y) > 0.0, "{lbl}: zero ref");
            let (rr, ru) = (rel_l2(&got, &ref_y), rel_l2(&got, &unf));
            assert!(rr < 0.1 && ru < 0.1, "{lbl}: rr={rr} ru={ru}");
        }
    }
}

#[test]
fn cuda_pf_knobs() {
    let cfg = R2Cfg::new(6, 2, 384, 256, true, true, false);
    let Some((set, gpu, mut rng, base, w)) = pf_run(0x9A8B_1280, cfg, "trellis_k2_mul1") else {
        return;
    };
    let g = with_bf16_x(base.clone());
    let [r_ins, g_ins] = pf_inputs(cfg, 96, true, &mut rng);
    let ref_y = eval_ref(&base, &w, cfg, &r_ins);
    let sw8 = &[("bm", 128), ("down_swizzle", 8), ("pre_cs", 1)][..];
    let knob_sets: &[(&str, &[(&str, u64)])] = &[
        ("bm64-dn1", &[("bm", 64), ("dual_ob", 0)]),
        ("bm128-dn2", &[("bm", 128), ("dual_ob", 1)]),
        ("bm128-dn1", &[("bm", 128), ("dual_ob", 0)]),
        ("bm128-sw8-cs1", sw8),
    ];
    for &(lbl, pairs) in knob_sets {
        let mut dev = r2_dev(&gpu, "trellis_k2_mul1", "trellis_k2_mul1", true);
        dev.knobs = pf_knobs(pairs);
        let plan = lower(&g, 0, &[(Rows, 96)], &dev).unwrap();
        assert_pf_selected(&plan, lbl);
        assert_pf_close(&eval_plan(plan, &set, &w, &g_ins), &ref_y, lbl);
    }
}

#[test]
fn cuda_pf_range() {
    let cfg = R2Cfg::new(4, 2, 256, 256, true, true, false);
    let Some((set, gpu, mut rng, base, w)) = pf_run(0x7A2E_9002, cfg, "trellis_k2_mul1") else {
        return;
    };
    let ids = make_ids(48, 2, 4, &mut rng);
    // Exercises large-range overflow and tiny-range underflow in MXFP8.
    for (lbl, scale) in [("large", 8192.0f32), ("small", 2.0f32.powi(-32))] {
        for (bf16, bm) in [(false, 64u64), (true, 64), (true, 128)] {
            let g = opt_bf16_x(base.clone(), bf16);
            let x_vals: Vec<f32> = (0..48 * 256)
                .map(|i| scale * (1.0 + 0.125 * ((i % 5) as f32 - 2.0)))
                .collect();
            let (xr, xg) = x_pair_of(vec![48, 256], x_vals, bf16);
            let ref_y = eval_ref(&base, &w, cfg, &[xr, ids.clone()]);
            let mut dev = r2_dev(&gpu, "trellis_k2_mul1", "trellis_k2_mul1", bf16);
            dev.knobs = pf_knobs(&[("bm", bm)]);
            let plan = lower(&g, 0, &[(Rows, 48)], &dev).unwrap();
            assert_pf_selected(&plan, lbl);
            let got = eval_plan(plan, &set, &w, &[xg, ids.clone()]);
            let finite = got.iter().all(|v| v.is_finite()) && got.iter().any(|&v| v != 0.0);
            assert!(finite, "{lbl} {bf16} {bm}");
            let rmax = ref_y.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            let gmax = got.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
            let ratio = gmax / rmax.max(1e-38);
            let ok = (0.7..=1.35).contains(&ratio) && cosine_f32(&got, &ref_y) >= 0.99;
            assert!(ok, "{lbl} {bf16} {bm}: ratio {ratio}");
        }
    }
}

#[test]
fn cuda_pf_nt16_tails() {
    let cfg = R2Cfg::new(4, 2, 256, 256, true, true, false);
    let Some((set, gpu, mut rng, base, w)) = pf_run(0x16A1_7A11, cfg, "trellis_k2_mul1") else {
        return;
    };
    let g = with_bf16_x(base.clone());
    let mut dev = r2_dev(&gpu, "trellis_k2_mul1", "trellis_k2_mul1", true);
    let (up, dn) = ("picked_trellis_r2_pf_up", "picked_trellis_r2_pf_down");
    // Test NT=16 tails and dn_split_half second-half addressing.
    for nr in [5usize, 8, 37, 40, 69, 72, 101, 104] {
        let rows = 128usize;
        let x_vals: Vec<f32> = (0..rows * 256).map(|_| rng.draw() * 0.5).collect();
        let (xr, xg) = x_pair_of(vec![rows, 256], x_vals, true);
        let ids_v: Vec<u32> = (0..rows)
            .flat_map(|r| [u32::from(r >= nr), 2 + (r as u32 & 1)])
            .collect();
        let ids = Tensor::u32(vec![rows, 2], ids_v);
        let ref_y = eval_ref(&base, &w, cfg, &[xr, ids.clone()]);
        for (sh, dn_e) in [(0u64, "r2_pf16_dn1_k2_mul1"), (1, "r2_pf_dn1_k2_mul1")] {
            if sh == 1 && nr <= 64 {
                continue;
            }
            dev.knobs = pf_knobs(&[("bm", 128), ("dual_ob", 0), ("dn_split_half", sh)]);
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            assert_pf_selected(&plan, &format!("nt16-tail-{nr}-sh{sh}"));
            assert_eq!(entry_of(&plan, up), "r2_pf16_up_k2_mul1");
            assert_eq!(entry_of(&plan, dn), dn_e);
            let got = eval_plan(plan, &set, &w, &[xg.clone(), ids.clone()]);
            assert_pf_close(&got, &ref_y, &format!("nr={nr} sh={sh}"));
        }
    }
}

#[test]
fn cuda_pf_k3_parity() {
    let cfg = R2Cfg::new(4, 2, 256, 256, true, true, true);
    let Some((set, gpu, mut rng, base, w)) = pf_run(0x3B2F_5090, cfg, "trellis_k3_mul1") else {
        return;
    };
    let [r_ins, g_ins] = pf_inputs(cfg, 96, true, &mut rng);
    let ref_y = eval_ref(&base, &w, cfg, &r_ins);
    let mut dev = r2_dev(&gpu, "trellis_k3_mul1", "trellis_k3_mul1", true);
    dev.knobs = pf_knobs(&[("bm", 128), ("dual_ob", 0)]);
    let fused = lower(&with_bf16_x(base), 0, &[(Rows, 96)], &dev).unwrap();
    assert_pf_selected(&fused, "k3_mul1/bm=128");
    assert_pf_close(
        &eval_plan(fused, &set, &w, &g_ins),
        &ref_y,
        "k3_mul1/bm=128",
    );
}

#[test]
fn mx8_f16_selection() {
    let base = ergo_moe_graph(R2Cfg::ergo());
    let g = with_bf16_x(base);
    let (up, dn) = ("picked_trellis_r2_pf_up", "picked_trellis_r2_pf_down");
    let (up_f, dn_f) = ("trellis_k2p5_pmul1x_f16", "trellis_k3_pmul1x_f16");
    for (plat, expect_mx8) in [
        (gb10_plat(), true),
        (sm120_plat(), true),
        (sm89_plat(), false),
    ] {
        let mut dev = r2_dev(&plat, up_f, dn_f, true);
        let p0 = lower(&g, 0, &[(Rows, 1024)], &dev).unwrap();
        assert_pf_selected(&p0, "mx8_f16=0");
        assert_eq!(entry_of(&p0, up), "r2_pf_up_k2_f16");
        dev.knobs = pf_knobs(&[("mx8_f16", 1), ("bm", 64), ("dual_ob", 0)]);
        let p1 = lower(&g, 0, &[(Rows, 1024)], &dev).unwrap();
        assert_pf_selected(&p1, "mx8_f16=1/bm64");
        if expect_mx8 {
            assert_eq!(entry_of(&p1, up), "r2_pf_up_k2_mx8");
            assert_eq!(entry_of(&p1, dn), "r2_pf_dn1_k2_mx8");
            assert!(!has_def(&p1, up, "#define R2_PF_FORCE_FP16 1"));
            assert!(has_def(&p1, up, "#define R2_PF_K2_BITS 5"));
            assert!(has_def(&p1, dn, "#define R2_PF_K2_BITS 6"));
            dev.knobs = pf_knobs(&[("mx8_f16", 1), ("bm", 128), ("dual_ob", 0)]);
            let p2 = lower(&g, 0, &[(Rows, 1024)], &dev).unwrap();
            assert_eq!(entry_of(&p2, up), "r2_pf16_up_k2_mx8");
            assert_eq!(entry_of(&p2, dn), "r2_pf16_dn1_k2_mx8");
            dev.knobs = pf_knobs(&[("mx8_f16", 1), ("bm", 64), ("dual_ob", 1)]);
            let p3 = lower(&g, 0, &[(Rows, 1024)], &dev).unwrap();
            assert_eq!(entry_of(&p3, dn), "r2_pf_dn2_k2_mx8");
        } else {
            assert_eq!(entry_of(&p1, up), "r2_pf_up_k2_f16");
        }
    }
}

#[test]
fn cuda_pf_mx8f16_parity() {
    let Some((set, gpu)) = cuda_mx8_runner() else {
        return;
    };
    let mut rng = Noise(0x2A1E_5095);
    let cfg = R2Cfg::new(8, 2, 256, 256, true, true, false);
    let base = ergo_moe_graph(cfg);
    let g = with_bf16_x(base.clone());
    let (up, dn) = ("picked_trellis_r2_pf_up", "picked_trellis_r2_pf_down");
    for (up_f, dn_f) in [
        ("trellis_k2p5_pmul1x_f16", "trellis_k3_pmul1x_f16"),
        ("trellis_k2_pmul1x_f16", "trellis_k4_pmul1x_f16"),
        ("trellis_k2_mul1_f16", "trellis_k3_mul1_f16"),
        ("trellis_k4_mul1_f16", "trellis_k4_mul1_f16"),
    ] {
        let w = R2Weights::make(cfg, up_f, dn_f, &mut rng);
        let [r_ins, g_ins] = pf_inputs(cfg, 96, true, &mut rng);
        let ref_y = eval_ref(&base, &w, cfg, &r_ins);
        assert!(l2(&ref_y) > 0.0, "{up_f}/{dn_f}: zero ref");
        let mut dev = r2_dev(&gpu, up_f, dn_f, true);
        for (lbl, bm, dual, up_e, dn_e) in [
            (
                "bm64-dn1",
                64u64,
                0u64,
                "r2_pf_up_k2_mx8",
                "r2_pf_dn1_k2_mx8",
            ),
            ("bm64-dn2", 64, 1, "r2_pf_up_k2_mx8", "r2_pf_dn2_k2_mx8"),
            (
                "bm128-dn1",
                128,
                0,
                "r2_pf16_up_k2_mx8",
                "r2_pf16_dn1_k2_mx8",
            ),
        ] {
            dev.knobs = pf_knobs(&[("mx8_f16", 1), ("bm", bm), ("dual_ob", dual)]);
            let fused = lower(&g, 0, &[(Rows, 96)], &dev).unwrap();
            assert_pf_selected(&fused, lbl);
            assert_eq!(
                [entry_of(&fused, up), entry_of(&fused, dn)],
                [up_e, dn_e],
                "{up_f}/{lbl}"
            );
            let got = eval_plan(fused, &set, &w, &g_ins);
            assert!(
                got.iter().all(|v| v.is_finite()),
                "{up_f}/{lbl}: non-finite"
            );
            let (cr, rl) = (cosine_f32(&got, &ref_y), rel_l2(&got, &ref_y));
            assert!(cr >= 0.995 && rl < 0.15, "{up_f}/{lbl}: cr={cr} rel={rl}");
        }
    }
}
