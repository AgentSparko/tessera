//! Selection, knob, and CUDA parity tests for fused prefill MoE.

use tessera_cuda_rocm_trellis as _;
use tessera_cuda_trellis_moe as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::{Graph, Order};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::{Compute, Device, Plan, Platform, Settings, Source};
use tessera_rule_cases::testing::trellis::{
    MoeFix, MoeSpec, assert_entries, assert_parity, entries, fill_f32, gb10, grid, has_def,
    layer_scope, live_fp16_cuda, low, moe_dev, moe_graph, set_knobs as apply_knobs, sm86, sm120,
};
use tessera_run::open;
use tessera_run::overrides::{Overrides, Pending};
use tessera_testkit::{Noise, Scratch, cosine_f32};

type GpuCtx = (Settings, Platform);
const MOE_PF: &str = "picked_trellis_moe_prefill";
const MOE_GRP: &str = "picked_trellis";

fn synth_device(fname: &str, bf16: bool, compute: Compute) -> (Platform, Device) {
    let plat = sm120("NVIDIA RTX 5090", 170, 1792e9);
    (plat.clone(), moe_dev(&plat, compute, fname, bf16))
}
fn spec_dims(experts: usize, top_k: usize, hidden: usize, ffn: usize, out_dim: usize) -> MoeSpec {
    let mut s = MoeSpec::default();
    (s.experts, s.top_k, s.hidden, s.ffn, s.out_dim) = (experts, top_k, hidden, ffn, out_dim);
    s
}
fn set_knobs<'a>(d: &mut Device, ks: impl IntoIterator<Item = &'a str>) {
    apply_knobs(d, MOE_PF, ks);
}
fn step<'a>(p: &'a Plan, kernel: &str) -> &'a tessera_lower::Step {
    p.steps.iter().find(|s| s.kernel.name() == kernel).unwrap()
}
fn has_rule(p: &Plan, rule: &str) -> bool {
    p.steps.iter().any(|s| s.rule == rule)
}
type Route = (Vec<u32>, Vec<f32>);
fn perm_rows<T: Copy>(src: &[T], perm: &[usize], width: usize) -> Vec<T> {
    perm.iter()
        .flat_map(|&r| src[r * width..(r + 1) * width].iter().copied())
        .collect()
}
fn run_case(
    ctx: &GpuCtx,
    spec: MoeSpec,
    fname: &str,
    knobs: &[&str],
    rt: Route,
    x_in: Option<Tensor>,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let dev = moe_dev(&ctx.1, Compute::Bf16, fname, spec.bf16_io);
    run_on(ctx, spec, fname, knobs, rt, x_in, seed, dev, MOE_PF)
}
#[allow(clippy::too_many_arguments)]
fn run_on(
    ctx: &GpuCtx,
    spec: MoeSpec,
    fname: &str,
    knobs: &[&str],
    (picks, wts): Route,
    x_in: Option<Tensor>,
    seed: u64,
    mut dev: Device,
    rule: &str,
) -> (Vec<f32>, Vec<f32>) {
    let rows = picks.len() / spec.top_k;
    let mut rng = Noise(seed);
    let g = moe_graph(spec, None);
    let block_su = knobs.iter().any(|k| k.contains("one_slot="));
    set_knobs(&mut dev, knobs.iter().copied());
    let plan = low(&g, rows as u64, &dev);
    assert!(
        has_rule(&plan, rule),
        "{fname}: {:?}",
        plan.steps.iter().map(|s| s.rule).collect::<Vec<_>>()
    );
    if knobs.iter().any(|k| k.ends_with("one_slot=1")) {
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let single = |n: &&str| n.starts_with("picked_trellis_prep") && !n.contains("prep2");
        assert!(names.iter().any(single), "{fname}: {names:?}");
    }
    if rule == MOE_PF && spec.signs_in && !spec.bf16_w {
        assert!(!has_rule(&plan, "map"));
    }
    let fix = MoeFix::make(spec, fname, 1, block_su, [1.0, 0.25, 1.0], &mut rng);
    let mut runner = open(plan, &ctx.0).unwrap();
    fix.load_into(&mut *runner);
    let x_t = x_in.unwrap_or_else(|| fill_f32(vec![rows, spec.hidden], 0.5, &mut rng));
    let p_t = Tensor::u32(vec![rows, spec.top_k], picks);
    let w_t = Tensor::f32(vec![rows, spec.top_k], wts);
    let take = |mut v: Vec<Tensor>| v.remove(0).floats().unwrap().to_vec();
    let got = take(runner.run(&[x_t.view(), p_t.view(), w_t.view()]).unwrap());
    let want = take(run(&g, &fix.ref_w, 0, &[x_t, p_t, w_t]).unwrap());
    (got, want)
}
#[test]
fn pf_select_rules() {
    let (plat, dev) = synth_device("trellis_k3_pmcgx", true, Compute::Bf16);
    let spec = MoeSpec::default();
    let g = moe_graph(spec, None);
    let pfor = |p: &Platform, g: &Graph, f: &str, r: u64, bf: bool, c: Compute| {
        low(g, r, &moe_dev(p, c, f, bf))
    };
    let plan = low(&g, 128, &dev);
    let want = ["pf_prep2", "pf_fc1_k3", "pf_dn2_k3", "ptr_cast_bf16"];
    assert_entries("k3_default", &plan, &want);
    let (mut s_now, mut s_f32, mut s_ax0) = (spec, spec, spec);
    s_now.bf16_w = false;
    (s_f32.bf16_io, s_f32.softcap, s_ax0.mix_axis) = (false, Some(25.0), Some(0));
    assert!(!has_rule(&low(&moe_graph(s_now, None), 128, &dev), "map"));
    let dn_any = |s: &tessera_lower::Step| {
        s.kernel.name() == "picked_trellis_pf_down" && s.kernel.order() == Order::Any
    };
    assert!(plan.steps.iter().any(dn_any));
    let p_ex = pfor(&plat, &g, "trellis_k3_pmcgx", 128, true, Compute::Exact);
    let fused = |s: &tessera_lower::Step| s.rule.starts_with("picked_trellis_");
    assert!(!p_ex.steps.iter().any(fused));
    let g_f32 = moe_graph(s_f32, None);
    let mut d_f32 = moe_dev(&plat, Compute::Exact, "trellis_mix_pmcgx", false);
    let p_f16 = low(&g_f32, 128, &d_f32);
    assert_entries("exact_f16", &p_f16, &["ptr_prep2_f16", "ptr_pre8_pmcgx_k2"]);
    let k3p = "trellis_k3_pmul1x";
    let p_pm = pfor(&plat, &g_f32, k3p, 128, false, Compute::Exact);
    let want = ["ptr_prep2_f16", "ptr_pre8_pmul1x_k2"];
    assert_entries("exact_pmul1x", &p_pm, &want);
    assert!(!p_f16.steps.iter().any(|s| s.kernel.order() == Order::Any));
    let gmr = "picked_trellis:group_min_rows=512";
    d_f32.knobs.parse(gmr).unwrap();
    assert!(!entries(&low(&g_f32, 100, &d_f32), |_| true).contains(&"ptr_prep2_f16"));
    for proj in ["up", "gate", "down"] {
        for bf16_io in [true, false] {
            let gs = moe_graph(MoeSpec { bf16_io, ..spec }, Some(proj));
            let mut rec = moe_dev(&plat, Compute::Bf16, "trellis_k3_pmcgx", bf16_io).recipe();
            rec.scoped.push(layer_scope(Compute::Exact));
            let ps = low(&gs, 128, &Device::default().on(plat.clone()).with(&rec));
            let es = entries(&ps, |_| true);
            let prep = |e: &&str| e.starts_with("ptr_prep2") || e.starts_with("pf_prep2");
            assert!(!es.iter().any(prep));
        }
    }
    let g_ax0 = moe_graph(s_ax0, None);
    for (gr, rows) in [(&g_ax0, 128u64), (&g, 1)] {
        assert!(!has_rule(&low(gr, rows, &dev), MOE_PF));
    }
    let pbf = |p: &Platform, f: &str, r: u64| pfor(p, &g, f, r, true, Compute::Bf16);
    for (f, fc1, dn) in [
        ("trellis_k4_pmcgx", "pf_fc1_k4", "pf_dn2_k4"),
        ("trellis_mix_pmcgx", "pf_fc1_pmcgx", "pf_dn2_pmcgx"),
        ("trellis_k3_mul1", "pf_fc1_k3_mul1", "pf_dn2_k3_mul1"),
    ] {
        assert_entries(f, &pbf(&plat, f, 128), &["pf_prep2", fc1, dn]);
    }
    for (fname, book, bits) in [
        ("trellis_k1p5_pmul1x_f16", 3, Some(3)),
        ("trellis_k4p5_pmul1x_f16", 3, Some(9)),
        ("trellis_mix_pmul1x_f16", 3, None),
        ("trellis_k2p5_pmcgx", 2, Some(5)),
        ("trellis_k3_pmul1x_f16", 3, Some(6)),
        ("trellis_k2p5_pmul1x", 4, Some(5)),
    ] {
        let p = pbf(&plat, fname, 128);
        let pair = if bits == Some(9) {
            ["pf_fc1_k4p5", "pf_dn2_k4p5"]
        } else {
            ["pf_fc1_k2", "pf_dn2_k2"]
        };
        assert_entries(fname, &p, &["pf_prep2_f16", pair[0], pair[1]]);
        for entry in pair {
            assert!(has_def(&p, entry, &format!("#define PF_K2_BOOK {book}")));
            let want = bits.map(|b| format!("#define PF_K2_BITS {b}"));
            let needle = want.as_deref().unwrap_or("#define PF_K2_BITS");
            assert_eq!(has_def(&p, entry, needle), bits.is_some());
        }
    }
    for other in ["trellis_k2p5_pmcgx", "trellis_k2p5_pmul1x_f16"] {
        let p = pbf(&plat, &format!("trellis_k4p5_pmul1x_f16+{other}"), 128);
        assert!(!has_rule(&p, MOE_PF));
    }
    // Whole pmul1x widths stay on MXFP8 tiles.
    for k in [2, 3, 4] {
        let fname = format!("trellis_k{k}_pmul1x");
        let p = pbf(&plat, &fname, 2048);
        let [fc1, dn] = ["fc1", "dn2"].map(|s| format!("pf_{s}_k{k}_pmul1x"));
        assert_entries(&fname, &p, &["pf_prep2", &fc1, &dn]);
        let got = entries(&p, |_| true);
        let f16 = got.iter().any(|e| e.ends_with("_f16") || *e == "pf_fc1_k2");
        assert!(!f16, "{got:?}");
    }
    let p86_plat = sm86(&plat);
    for item in "k2:k2_mcg k3:k3_mcg k4:k4_mcg k2_mul1 k3_mul1 k4_mul1 mix_mul1:mul1 \
                 k3_pmcgx:k3 k4_pmul1x"
        .split_whitespace()
    {
        let (f, tag) = item.split_once(':').unwrap_or((item, item));
        let fname = format!("trellis_{f}");
        let [fc1, dn] = ["fc1", "dn2"].map(|s| format!("pf_{s}_{tag}_f16"));
        let p86 = pbf(&p86_plat, &fname, 128);
        assert_entries(&fname, &p86, &["pf_prep2_f16", &fc1, &dn, "ptr_cast_bf16"]);
        let sm120_entries = entries(&pbf(&plat, &fname, 128), |_| true);
        assert_ne!(entries(&p86, |_| true), sm120_entries);
    }
    // Measured on GB10: down + mean beats down with atomic Mix.
    let glm = moe_graph(spec_dims(256, 8, 6144, 2048, 6144), None);
    for fname in ["trellis_k4_mul1", "trellis_k2_mul1"] {
        let plan = pfor(&gb10(), &glm, fname, 8192, true, Compute::Bf16);
        let got = entries(&plan, |_| true);
        let mwb = got.iter().any(|e| e.ends_with("_mwb"));
        assert!(has_rule(&plan, "mean") && !mwb, "{got:?}");
    }
    // 64 experts on sm_120: bit 0 decode, bit 1 prefill.
    let g64 = moe_graph(spec_dims(64, 8, 512, 512, 512), None);
    let (k15, k4) = ("trellis_k1p5_pmul1x_f16", "trellis_k4_pmul1x");
    for (f, rows, want) in [(k15, 15, 1), (k15, 16, 2), (k4, 16, 2), (k4, 64, 2)] {
        let p = pfor(&plat, &g64, f, rows, true, Compute::Bf16);
        let hit = ["picked_trellis_decode", MOE_PF].map(|r| has_rule(&p, r));
        assert_eq!(hit, [want & 1 != 0, want & 2 != 0], "{f} rows={rows}");
    }
}
#[test]
fn pf_knobs_route() {
    let g = moe_graph(MoeSpec::default(), None);
    let mut dev = synth_device("trellis_k3_pmcgx", true, Compute::Bf16).1;
    let mut d_ord = dev.clone();
    let ks_a =
        "dual_ob=0 prep_min_blocks=4 fc1_min_blocks=1 down_min_blocks=1 bm=32 down_swizzle=2";
    set_knobs(&mut dev, ks_a.split_whitespace());
    set_knobs(&mut d_ord, ["ordered=1", "down_swizzle=2"]);
    let chk = |p: &Plan, spec: &str| {
        let es = entries(p, |_| true);
        for kv in spec.split(';') {
            let (e, d) = kv.split_once(':').unwrap();
            let (want, d) = d.strip_prefix('!').map_or((true, d), |s| (false, s));
            assert!(es.contains(&e), "missing {e}");
            let needle = format!("#define {d}");
            let hit = p.steps.iter().any(|s| match s.kernel.source() {
                Source::Fixed { entry, text } if entry == e => text.0.iter().any(|t| {
                    t.lines()
                        .take_while(|l| l.starts_with("#define "))
                        .any(|l| l.contains(&needle))
                }),
                _ => false,
            });
            assert_eq!(hit, want, "{e} {d}");
        }
    };
    let plan = low(&g, 128, &dev);
    assert_entries("knobs_dn1", &plan, &["pf_dn1_k3"]);
    chk(
        &plan,
        "pf_prep2:PF_PREP_BLK 4;pf_prep2:PF_BM 32;pf_fc1_k3:PF_FC1_BLK 1;pf_dn1_k3:PF_DOWN_BLK 1;pf_dn1_k3:PF_DOWN_SWIZZLE 2",
    );
    let p_ord = low(&g, 128, &d_ord);
    assert_entries("ordered_default", &p_ord, &["pf_dn1_k3"]);
    assert!(!has_def(&p_ord, "pf_dn1_k3", "#define PF_DOWN_SWIZZLE 2"));
    let down = p_ord.steps.last().unwrap();
    assert_eq!(down.kernel.name(), "picked_trellis_pf_down");
    assert_eq!(down.kernel.order(), Order::PerConfig);
    let mut sp = MoeSpec::default();
    (sp.experts, sp.top_k) = (32, 4);
    let (_, d_sp) = synth_device("trellis_k1p5_pmul1x_f16", true, Compute::Bf16);
    let g_sp = moe_graph(sp, None);
    let sp32 = "pf_fc1_k2:PF_BM 32;pf_fc1_k2:PF_FC1_BLK 3;pf_dn2_k2:PF_DOWN_BLK 3";
    let sp64 = "pf_fc1_k2:!PF_BM;pf_fc1_k2:!PF_FC1_BLK;pf_dn2_k2:!PF_DOWN_BLK";
    for (r, spec) in [(128, sp32), (256, sp64)] {
        chk(&low(&g_sp, r, &d_sp), spec);
    }
    // Check unset knobs and prefill evict/dn1_min_blocks routing.
    let k3 = "trellis_k3_pmcgx";
    for plat in [synth_device(k3, true, Compute::Bf16).0, gb10()] {
        let mut d0 = moe_dev(&plat, Compute::Bf16, k3, true);
        d0.knobs.parse("picked_trellis:evict=0").unwrap();
        let p0 = low(&g, 128, &d0);
        assert!(has_rule(&p0, MOE_PF));
        for e in entries(&p0, |_| true) {
            chk(&p0, &format!("{e}:!PF_W_EVICT;{e}:!PF_DN1_BLK"));
        }
    }
    let cases = [
        "trellis_k3_pmcgx|evict=0 dual_ob=0 dn1_min_blocks=4|\
         pf_fc1_k3:PF_W_EVICT 0;pf_dn1_k3:PF_W_EVICT 0;pf_dn1_k3:PF_DN1_BLK 4;\
         pf_prep2:!PF_W_EVICT;pf_dn1_k3:!PF_DOWN_BLK",
        "trellis_k3_pmcgx|evict=1 dual_ob=1 dn1_min_blocks=4|\
         pf_fc1_k3:PF_W_EVICT 1;pf_dn2_k3:PF_W_EVICT 1;\
         pf_prep2:!PF_W_EVICT;pf_dn2_k3:!PF_DN1_BLK",
        "trellis_k3_pmcgx|dual_ob=0 down_min_blocks=1 dn1_min_blocks=4|\
         pf_dn1_k3:PF_DOWN_BLK 1;pf_dn1_k3:PF_DN1_BLK 4",
        "trellis_mix_pmcgx|dual_ob=0 dn1_min_blocks=4|pf_dn1_pmcgx:!PF_DN1_BLK",
    ];
    for row in cases {
        let mut it = row.split('|');
        let (f, ks, spec) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
        let mut d = synth_device(f, true, Compute::Bf16).1;
        set_knobs(&mut d, ks.split_whitespace());
        chk(&low(&g, 128, &d), spec);
    }
}
// Skewed routing: expert 0 exceeds 64 rows, expert 4 empty.
fn skewed(rows: usize) -> (Vec<u32>, Vec<f32>) {
    let picks = (0..rows)
        .flat_map(|r| [0u32, (1 + (r % 3)) as u32, if r % 11 == 0 { 5 } else { 2 }])
        .collect();
    let wts = (0..rows * 3).map(|i| 0.2 + 0.1 * (i % 5) as f32).collect();
    (picks, wts)
}
#[test]
fn pf_cuda_parity() {
    let Some(ctx) = live_fp16_cuda() else { return };
    let (rows, spec) = (73usize, spec_dims(6, 3, 256, 256, 384));
    let (picks, wts) = skewed(rows);
    let run =
        |s, f, k: &[&str], sd| run_case(&ctx, s, f, k, (picks.clone(), wts.clone()), None, sd);
    let formats = "\
        trellis_k3_pmcgx trellis_k4_pmcgx trellis_mix_pmcgx trellis_k4 trellis_k3_mul1 trellis_mix_mul1 \
        trellis_k1p5_pmul1x_f16 trellis_mix_pmul1x_f16 \
        trellis_k1p5_pmul1x_f16+trellis_k2p5_pmul1x_f16 \
        trellis_k1p5_pmul1x_f16+trellis_k2p5_pmcgx trellis_k4p5_pmul1x_f16 \
        trellis_k2p5_pmcgx trellis_k3_pmul1x_f16 trellis_k3_pmul1x \
        trellis_k4_pmul1x trellis_mix_pmul1x trellis_k2p5_pmul1x \
        trellis_k2_mul1_f16 trellis_k4_mul1_f16 trellis_k5_mul1_f16 trellis_k6_mul1_f16 \
        trellis_k0p75_q7x trellis_k1_q7x trellis_k1p25_q7x";
    for (idx, fname) in formats.split_whitespace().enumerate() {
        let (got, want) = run(spec, fname, &[], 0xA11C_0001 + idx as u64);
        assert_parity(fname, &got, &want, 0.998);
    }
    // Ordered sums match across runs and row permutations.
    let x_ord = fill_f32(vec![rows, spec.hidden], 0.5, &mut Noise(0x0DE7_1234));
    let perm: Vec<usize> = (0..rows).map(|r| (r * 37 + 11) % rows).collect();
    let xr = perm_rows(x_ord.floats().unwrap(), &perm, spec.hidden);
    let xp = Tensor::f32(vec![rows, spec.hidden], xr);
    let rt_p = (
        perm_rows(&picks, &perm, spec.top_k),
        perm_rows(&wts, &perm, spec.top_k),
    );
    for dual in ["dual_ob=1", "dual_ob=0"] {
        let k = ["ordered=1", dual];
        let ord = |rt, x| run_case(&ctx, spec, "trellis_k3_pmcgx", &k, rt, Some(x), 0x0DE7_0001);
        let (a, want) = ord((picks.clone(), wts.clone()), x_ord.clone());
        let (b, _) = ord((picks.clone(), wts.clone()), x_ord.clone());
        let (po, _) = ord(rt_p.clone(), xp.clone());
        assert_parity(dual, &a, &want, 0.998);
        assert_eq!(a, b, "{dual}");
        assert_eq!(po, perm_rows(&a, &perm, spec.out_dim), "{dual} perm");
    }
    let mut cap = spec;
    (cap.softcap, cap.bf16_io, cap.bf16_w) = (Some(8.0), false, false);
    let (got_d, want_d) = run(cap, "trellis_k3_pmcgx", &[], 0xCA95_0002);
    assert_parity("softcap_dual", &got_d, &want_d, 0.998);
    let (got_s, _) = run(cap, "trellis_k3_pmcgx", &["dual_ob=0"], 0xCA95_0002);
    assert_parity("dual_vs_single", &got_d, &got_s, 0.99999);
    let mut clamp = spec;
    clamp.clamp = Some(7.0);
    let dev_k4 = moe_dev(&ctx.1, Compute::Bf16, "trellis_k4_pmcgx", true);
    assert!(has_rule(
        &low(&moe_graph(clamp, None), 128, &dev_k4),
        MOE_PF
    ));
    let (got_cl, want_cl) = run(clamp, "trellis_k4_pmcgx", &[], 0xC1A0_0003);
    assert_parity("clamp_k4_dual", &got_cl, &want_cl, 0.998);
    let (mut sw, k1p5, k2) = (spec, "trellis_k1p5_pmul1x_f16", "trellis_k2_pmul1x_f16");
    sw.out_dim = 640;
    for (idx, (t, f, k)) in [
        ("bm16", k1p5, "bm=16"),
        ("bm32_sw2", k1p5, "bm=32 down_swizzle=2"),
        ("bm16_ord", k1p5, "bm=16 ordered=1"),
        ("mx8_bm32", "trellis_k3_pmcgx", "bm=32"),
        ("fuse1", k1p5, "bm=32 fuse_prep=1"),
        ("fuse2", k1p5, "bm=32 fuse_prep=2"),
        ("fuse2_k2", k2, "bm=32 fuse_prep=2"),
        (
            "q7x_bm16_f1",
            "trellis_k1_q7x",
            "bm=16 fuse_prep=1 down_swizzle=4",
        ),
        (
            "q7x_bm32_f1",
            "trellis_k1_q7x",
            "bm=32 fuse_prep=1 down_swizzle=4",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let ks: Vec<_> = k.split_whitespace().collect();
        let (got, want) = run(sw, f, &ks, 0xB116_0001 + idx as u64);
        assert_parity(t, &got, &want, 0.998);
    }
}
#[test]
fn pf_cuda_exact_chain() {
    let Some(ctx) =
        live_fp16_cuda().filter(|c| c.1.row.as_ref().is_some_and(|r| r.mxfp8_tile.is_some()))
    else {
        return;
    };
    let (rows, rt) = (73usize, skewed(73));
    for (fname, softcap) in [
        ("trellis_mix_pmcgx", Some(25.0)),
        ("trellis_k3_mul1", None),
        ("trellis_k3_pmul1x", None),
    ] {
        let mut spec = spec_dims(6, 3, 256, 256, 384);
        (spec.softcap, spec.bf16_io, spec.bf16_w) = (softcap, false, false);
        let go = |d, r| run_on(&ctx, spec, fname, &[], rt.clone(), None, 0xE7AC_0001, d, r);
        let dev = moe_dev(&ctx.1, Compute::Exact, fname, false);
        let cdev = dev.clone().without("picked_trellis_prep2_f16");
        let g = moe_graph(spec, None);
        let grp = entries(&low(&g, rows as u64, &cdev), |r| r == MOE_GRP);
        let n_pf = grp.iter().filter(|e| e.starts_with("ptr_pf")).count();
        assert_eq!(n_pf, 3, "{grp:?}");
        let ((fused, want), (chain, _)) = (go(dev, "picked_trellis_prefill"), go(cdev, MOE_GRP));
        assert_parity(fname, &fused, &want, 0.998);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&fused), bits(&chain), "{fname}: mismatch");
    }
}
#[test]
fn pf_cuda_edges() {
    let Some(ctx) = live_fp16_cuda() else { return };
    let mut spec = spec_dims(4, 2, 128, 128, 384);
    (spec.signs_in, spec.signs_out, spec.bf16_w) = (false, false, false);
    let rows = 68usize;
    let picks_mix: Vec<u32> = (0..rows)
        .flat_map(|r| [if r % 3 == 0 { 99 } else { 0 }, 99])
        .collect();
    let val = |i: usize| {
        if i.is_multiple_of(7) {
            -0.0
        } else {
            0.25 * ((i % 5) as f32 - 2.0)
        }
    };
    let x_sz = Tensor::f32(
        vec![rows, spec.hidden],
        (0..rows * spec.hidden).map(val).collect(),
    );
    let w = vec![0.5f32; rows * 2];
    for knobs in [
        &[][..],
        &["ordered=1"][..],
        &["ordered=0", "fused_cast=1"][..],
        &["ordered=0", "fused_cast=1", "dual_ob=1"][..],
    ] {
        let mix = (picks_mix.clone(), Some(x_sz.clone()));
        let off = vec![99u32; rows * 2];
        for (tag, p, x, sd, min) in [
            ("all_off_rank", off, None, 0x0FF0_0001, 1.0),
            ("mixed_off_rank_neg_zero", mix.0, mix.1, 0x0FF0_0002, 0.998),
        ] {
            let (got, want) =
                run_case(&ctx, spec, "trellis_k3_pmcgx", knobs, (p, w.clone()), x, sd);
            assert_parity(tag, &got, &want, min);
        }
    }
}
#[test]
fn pf_cuda_odd_tails() {
    let Some(ctx) = live_fp16_cuda() else { return };
    // Odd MX8 tails: nr = 1, 17, 33, 49.
    let (spec, rows) = (spec_dims(4, 2, 128, 128, 256), 50usize);
    let (k1p5, k3) = ("trellis_k1p5_pmul1x_f16", "trellis_k3_pmcgx");
    let picks = (0..rows)
        .flat_map(|r| [if r < 49 { 3u32 } else { 0 }, if r < 17 { 1 } else { 2 }])
        .collect();
    let wts = (0..rows * 2).map(|i| 0.25 + 0.1 * (i % 4) as f32).collect();
    let rt = (picks, wts);
    for (idx, (tag, f, k)) in [
        ("odd_mx8_k3_dual", k3, ""),
        ("odd_mx8_k3_single", k3, "dual_ob=0"),
        ("odd_mx8_mix_dual", "trellis_mix_pmcgx", ""),
        ("odd_k1p5_dual", k1p5, ""),
        ("odd_k1p5_single", k1p5, "dual_ob=0"),
        ("odd_k1p5_ord", k1p5, "ordered=1"),
        ("odd_mix_f16_dual", "trellis_mix_pmul1x_f16", ""),
    ]
    .into_iter()
    .enumerate()
    {
        let ks: Vec<_> = k.split_whitespace().collect();
        let seed = 0x0DD7_0001 + idx as u64;
        let (got, want) = run_case(&ctx, spec, f, &ks, rt.clone(), None, seed);
        assert_parity(tag, &got, &want, 0.998);
    }
}
#[test]
fn pf_scoped_knobs() {
    let g = moe_graph(spec_dims(8, 4, 256, 256, 256), None);
    let (_, base) = synth_device("trellis_k3_pmcgx", false, Compute::Bf16);
    let pfx = "picked_trellis_moe_prefill:fc1_min_blocks=3,";
    // Plan Rows=64 drives scoping (not total_rows=256).
    for (tail, hit) in [
        ("rows=64..64,chip=sm_120", true),
        ("rows=256..256,chip=sm_120", false),
        ("rows=64..64,chip=sm_121", false),
    ] {
        let mut dev = base.clone();
        dev.knobs.parse(&format!("{pfx}{tail}")).unwrap();
        let ok = has_def(&low(&g, 64, &dev), "pf_fc1_k3", "#define PF_FC1_BLK 3");
        assert_eq!(ok, hit, "{tail}");
    }
}
#[test]
fn pf_one_slot() {
    let (spec, rows) = (MoeSpec::default(), 300usize);
    let (_, base) = synth_device("trellis_k2_mul1", true, Compute::Bf16);
    let g = moe_graph(spec, None);
    let mut on_dev = base.clone().favoring("picked_trellis_prefill");
    let off = low(&g, rows as u64, &on_dev);
    on_dev.knobs.parse("picked_trellis:one_slot=1").unwrap();
    let on = low(&g, rows as u64, &on_dev);
    let has = |p: &Plan, nm: &str| p.steps.iter().any(|s| s.kernel.name() == nm);
    assert!(has(&off, "picked_trellis_prep2") && !has(&off, "picked_trellis_prep"));
    assert!(has(&on, "picked_trellis_prep") && !has(&on, "picked_trellis_prep2"));
    let mk = "picked_trellis_moe_prefill:mx8_f16";
    for (k, f16_fc1) in [
        ("k4", "pf_fc1_k2"),
        ("k1p5", "pf_fc1_k2"),
        ("k2p5", "pf_fc1_k2"),
        ("k4p5", "pf_fc1_k4p5"),
    ] {
        let (_, mut d2) = synth_device(&format!("trellis_{k}_pmul1x_f16"), true, Compute::Bf16);
        assert_entries("f16_off", &low(&g, rows as u64, &d2), &[f16_fc1]);
        d2.knobs.parse(&format!("{mk}=1")).unwrap();
        let [fc1, dn2] = ["fc1", "dn2"].map(|s| format!("pf_{s}_{k}_pmul1xf"));
        assert_entries(
            "f16_on",
            &low(&g, rows as u64, &d2),
            &["pf_prep2", &fc1, &dn2],
        );
    }
    let ok_mx8 = |c: &GpuCtx| c.1.row.as_ref().is_some_and(|r| r.mxfp8_tile.is_some());
    let Some(ctx) = live_fp16_cuda().filter(ok_mx8) else {
        return;
    };
    let picks = (0..rows * 4)
        .map(|i| ((i * 3 + i / 4) % spec.experts) as u32)
        .collect();
    let rt = (picks, vec![0.25f32; rows * 4]);
    let rp = "picked_trellis_prefill";
    let f_one = "trellis_k2_mul1 trellis_k4_pmcgx trellis_k3_pmul1x_f16";
    let f_f16 = "trellis_k1p5_pmul1x_f16 trellis_k2_pmul1x_f16 trellis_k2p5_pmul1x_f16 \
        trellis_k3_pmul1x_f16 trellis_k4_pmul1x_f16 trellis_k4p5_pmul1x_f16 \
        trellis_k4_mul1_f16 trellis_k5_mul1_f16 trellis_k6_mul1_f16";
    for (rule, knob, seed, min_c, fnames) in [
        (rp, "picked_trellis:one_slot", 0x51A7u64, 0.99f32, f_one),
        (MOE_PF, mk, 0x6F16, 0.985, f_f16),
    ] {
        for f in fnames.split_whitespace() {
            let arm = |v: u8| {
                let mut d = moe_dev(&ctx.1, Compute::Bf16, f, true);
                if rule == rp {
                    d = d.favoring(rule);
                }
                let k = format!("{knob}={v}");
                run_on(&ctx, spec, f, &[&k], rt.clone(), None, seed, d, rule)
            };
            let ((st, want), (alt, _)) = (arm(0), arm(1));
            let c = [
                cosine_f32(&st, &want),
                cosine_f32(&alt, &want),
                cosine_f32(&alt, &st),
            ];
            assert!(
                alt.iter().all(|v| v.is_finite()) && c[0].min(c[1]).min(c[2]) >= min_c,
                "{rule} {f}: {c:?}"
            );
        }
    }
}
#[test]
fn pf_fuse_and_swizzle() {
    let mk = |h, f, o| moe_graph(spec_dims(16, 8, h, f, o), None);
    let (gb10, p86) = (gb10(), sm86(&sm120("sm_86", 82, 936e9)));
    let k1p5 = "trellis_k1p5_pmul1x_f16";
    let g = mk(512, 512, 512);
    let pk = |p: &Platform, gr: &Graph, f: &str, r: u64, ks: &[&str]| {
        let mut d = moe_dev(p, Compute::Bf16, f, true);
        set_knobs(&mut d, ks.iter().copied());
        low(gr, r, &d)
    };
    let fc1_shape = |p: &Plan| grid(p, "picked_trellis_pf_fc1");
    // Verify fuse_prep=0/1/2 plan shape, args, and versioned entries.
    for (fp, ent, prep, argc, across) in [
        ("fuse_prep=0", "pf_fc1_k2", true, 20usize, 4usize),
        ("fuse_prep=1", "pf_fc1f1_k2", false, 25, 4),
        ("fuse_prep=2", "pf_fc1f2_k2", false, 25, 2),
    ] {
        let p = pk(&gb10, &g, k1p5, 64, &["bm=32", fp]);
        let got = entries(&p, |_| true);
        let ok = got.contains(&"pf_prep2_f16") == prep
            && got.contains(&ent)
            && fc1_shape(&p) == (argc, across);
        assert!(ok, "{fp}: {got:?}");
        assert_eq!(has_def(&p, ent, "#define PF_FUSE_PREP 1"), !prep);
        assert_eq!(has_def(&p, ent, "#define PF_FC1_DUAL 1"), across == 2);
    }
    // Fast !mx8 entries fuse. Fallback entries refuse to fuse.
    let f2 = ["bm=32", "fuse_prep=2"];
    for (f, ent) in [
        ("trellis_k2_mul1", "pf_fc1f2_k2_mul1_f16"),
        ("trellis_k2", "pf_fc1f2_k2_mcg_f16"),
    ] {
        assert_entries(f, &pk(&p86, &g, f, 64, &f2), &[ent]);
    }
    for (f, ent) in [
        ("trellis_k2_pmcgx", "pf_fc1_pmcgx_f16"),
        ("trellis_mix", "pf_fc1_gen_f16"),
    ] {
        let p = pk(&p86, &g, f, 64, &f2);
        assert_entries(f, &p, &["pf_prep2_f16", ent]);
        assert!(!has_def(&p, ent, "#define PF_FUSE_PREP"), "{f}");
    }
    // Versioned entry keys isolate unfused and fused override files.
    let dir = Scratch::new("moe-pf-abi");
    let ov = Overrides::<()>::new(dir.to_path_buf(), Backend::Cuda);
    let sc = |k| ov.scan(k, false, String::new);
    let keys = ["pf_fc1_k2", "pf_fc1f1_k2", "pf_fc1f2_k2"];
    for &k in &keys {
        for (ext, body) in [("cu", "INVALID;"), ("launch.toml", "threads = 256\n")] {
            let path = dir.join(format!("{k}.{ext}"));
            std::fs::write(&path, body).unwrap();
            assert!(matches!(sc(k), Some(Pending::Compile { .. })));
            assert!(keys.iter().all(|&o| o == k || sc(o).is_none()));
            std::fs::remove_file(&path).unwrap();
        }
    }
    // Check Kimi auto-fuse, sm_120 f16 rpe cap, and down_swizzle auto-bump.
    let kimi = mk(7168, 512, 7168);
    let p_auto = pk(&gb10, &kimi, k1p5, 64, &[]);
    assert_entries("auto_kimi", &p_auto, &["pf_fc1f2_k2", "pf_dn2_k2"]);
    assert!(!entries(&p_auto, |_| true).contains(&"pf_prep2_f16"));
    let p120 = sm120("NVIDIA RTX PRO 6000", 188, 1792e9);
    let f0 = &format!("fuse_f16_max_rpe={}", u32::MAX);
    for (tag, rows, k, want, bm32) in [
        ("sm120_f16_fuse_lo", 48, "", "pf_fc1f2_k2", true),
        ("sm120_f16_fuse_hi", 64, "", "pf_prep2_f16 pf_fc1_k2", false),
        ("sm120_f16_fuse_uncap", 64, f0, "pf_fc1f2_k2", true),
    ] {
        let ks: Vec<_> = k.split_whitespace().collect();
        let ws: Vec<_> = want.split_whitespace().collect();
        let p = pk(&p120, &kimi, k1p5, rows, &ks);
        assert_entries(tag, &p, &ws);
        assert_eq!(has_def(&p, ws[0], "#define PF_BM 32"), bm32, "{tag}");
    }
    let huge = mk(1024, 3072, 1024);
    let huge_mx8 = moe_graph(spec_dims(64, 8, 1024, 3072, 1024), None);
    let (pm, m1) = ("trellis_k4_pmul1x", "trellis_k4_mul1");
    let sw_is = |p: &Plan, e: &str, n: u8| has_def(p, e, &format!("#define PF_DOWN_SWIZZLE {n}"));
    for (gr, f, e, r, k, n) in [
        (&huge, k1p5, "pf_dn2_k2", 512, "", 7),
        (&huge, k1p5, "pf_dn2_k2", 512, "down_swizzle=1", 1),
        (&huge_mx8, pm, "pf_dn2_k4_pmul1x", 1024, "", 4),
    ] {
        let ks: Vec<&str> = k.split_whitespace().collect();
        assert!(sw_is(&pk(&gb10, gr, f, r, &ks), e, n));
    }
    let tp4 = moe_graph(spec_dims(256, 8, 6144, 512, 6144), None);
    let dn = |p: &Plan| {
        let s = step(p, "picked_trellis_pf_down");
        (s.kernel.launches(s).len(), s.write.form.name().to_string())
    };
    let (dn1, pw, ca) = (
        "pf_dn1_k4_mul1",
        "#define PF_PIPE_W 1",
        "#define PF_BTAB_CA 1",
    );
    for (rows, n) in [(2048u64, 4), (4096, 4), (8192, 2)] {
        let p = pk(&gb10, &tp4, m1, rows, &[]);
        assert!(sw_is(&p, dn1, n) && dn(&p).0 == 1);
        assert!(has_def(&p, dn1, pw) && has_def(&p, dn1, ca));
        assert!(!has_def(&p, "pf_fc1_k4_mul1", ca));
        assert!(!entries(&p, |_| true).contains(&"ptr_cast_bf16"));
    }
    for (k, d) in [("down_pipe_w=0", pw), ("bm=32", pw), ("down_btab_l1=0", ca)] {
        assert!(!has_def(&pk(&gb10, &tp4, m1, 2048, &[k]), dn1, d));
    }
    let sw2 = pk(&gb10, &tp4, m1, 2048, &["single_ob_swizzle=2"]);
    assert!(sw_is(&sw2, "pf_dn1_k4_mul1", 2));
    let ord = pk(&gb10, &tp4, m1, 2304, &["ordered_max_mb=11"]);
    assert_entries("tp4_2304_ord", &ord, &["pf_dn1_k4_mul1"]);
    let p_f32 = low(&tp4, 2048, &moe_dev(&gb10, Compute::Bf16, m1, false));
    assert!(sw_is(&p_f32, "pf_dn1_k4_mul1", 4) && dn(&p_f32) == (1, "f32".into()));
    let w20 = ["single_ob_max_k=0", "swizzle_wide_mb=20"];
    for (ks, n) in [(&w20[..1], 4), (&w20[..], 1)] {
        assert!(sw_is(&pk(&gb10, &tp4, m1, 4096, ks), "pf_dn2_k4_mul1", n));
    }
    // L2-fit wide FFN selects single-OB with swizzle 1 on sm_121.
    let wide = moe_graph(spec_dims(64, 8, 6144, 2048, 6144), None);
    let p_l2 = low(&wide, 512, &moe_dev(&gb10, Compute::Bf16, m1, false));
    assert!(sw_is(&p_l2, "pf_dn1_k4_mul1", 1));
    assert_eq!(dn(&p_l2), (1, "f32".into()));
    let p_l2_off = pk(&gb10, &wide, m1, 512, &["ordered=0", "single_ob_max_mb=0"]);
    assert!(sw_is(&p_l2_off, "pf_dn2_k4_mul1", 1));
    let p_spill = low(&wide, 2048, &moe_dev(&gb10, Compute::Bf16, m1, false));
    assert!(sw_is(&p_spill, "pf_dn2_k4_mul1", 4));
    // Both MX8 and non-MX8 lower at 2 rows/expert on sm_121.
    let g128 = moe_graph(spec_dims(128, 8, 512, 512, 512), None);
    let hp = |f, r, ks| has_rule(&pk(&gb10, &g128, f, r, ks), MOE_PF);
    for f in [k1p5, pm] {
        assert!(hp(f, 32, &[]) && !hp(f, 24, &[]) && !hp(f, 32, &["min_rows_per_expert=8"]));
    }
    // Low-M decode handoff and low-rpe bm/fuse selection.
    let p24 = pk(&gb10, &tp4, m1, 24, &[]);
    assert!(has_rule(&p24, "picked_trellis_decode"));
    for (tag, rows, ent, def) in [
        ("tp4_64_b16f1", 64, "pf_fc1f1_k4_mul1", "#define PF_BM 16"),
        ("tp4_192_b32f2", 192, "pf_fc1f2_k4_mul1", "#define PF_BM 32"),
        ("tp4_256_b32f2", 256, "pf_fc1f2_k4_mul1", "#define PF_BM 32"),
    ] {
        let p = pk(&gb10, &tp4, m1, rows, &[]);
        assert_entries(tag, &p, &[ent]);
        assert!(has_def(&p, ent, def));
    }
    // q7x never lowers the spilling two-way fc1. Forcing it declines.
    for p in [&gb10, &p86] {
        let got = entries(&pk(p, &g, "trellis_k1_q7x", 64, &["bm=32"]), |_| true);
        let fc1 = got.iter().find(|e| e.starts_with("pf_fc1"));
        let ok = fc1.is_some_and(|e| e.contains("q7x") && !e.starts_with("pf_fc1f2_"));
        assert!(
            ok && !has_rule(&pk(p, &g, "trellis_k1_q7x", 64, &f2), MOE_PF),
            "{got:?}"
        );
    }
    // Kimi q7x on sm_121: SMEM wtiles bm<=32, direct bm=64.
    let kimi_q7x = moe_graph(spec_dims(896, 16, 3584, 1536, 3584), None);
    for (rows, bm_def) in [(512u64, "#define PF_BM 16"), (1024, "#define PF_BM 32")] {
        let p = pk(&gb10, &kimi_q7x, "trellis_k1_q7x", rows, &[]);
        assert_entries(
            "kimi_q7x",
            &p,
            &["pf_prep2", "pf_fc1_k1_q7x", "pf_dn1_k1_q7x"],
        );
        assert!(has_def(&p, "pf_fc1_k1_q7x", bm_def), "rows={rows}");
        assert!(
            has_def(&p, "pf_fc1_k1_q7x", "#define PF_Q7X_SMEM 1")
                && has_def(&p, "pf_fc1_k1_q7x", "#define PF_FC1_BLK 3")
                && has_def(&p, "pf_dn1_k1_q7x", "#define PF_Q7X_SMEM 1")
                && sw_is(&p, "pf_dn1_k1_q7x", 4),
            "rows={rows}"
        );
    }
    let p_64 = pk(&gb10, &kimi_q7x, "trellis_k1_q7x", 2048, &[]);
    assert!(!has_def(&p_64, "pf_fc1_k1_q7x", "#define PF_Q7X_SMEM 1"));
    let p_f1 = pk(&gb10, &kimi_q7x, "trellis_k1_q7x", 512, &["fuse_q7x=1"]);
    assert_entries("kimi_q7x_f1", &p_f1, &["pf_fc1f1_k1_q7x", "pf_dn1_k1_q7x"]);
}
/// A user `pre_min_rows` or `pre_min_rows_per_expert` always wins.
#[test]
fn pf_user_pre_min() {
    let g = moe_graph(spec_dims(128, 8, 512, 512, 512), None);
    for k in ["pre_min_rows=3072", "pre_min_rows_per_expert=24"] {
        let mut d = moe_dev(&gb10(), Compute::Bf16, "trellis_k4_pmul1x", true);
        set_knobs(&mut d, [format!("{MOE_GRP}:{k}").as_str()]);
        assert!(!has_rule(&low(&g, 32, &d), MOE_PF), "{k}");
    }
}
#[test]
fn pf_cuda_fcast_sync() {
    let Some(ctx) = live_fp16_cuda() else { return };
    // High-CTA fused_cast stress across both single-OB and dual-OB launches.
    let (mut spec, rows, fname) = (spec_dims(128, 8, 256, 256, 512), 96, "trellis_k4_pmul1x");
    (spec.signs_in, spec.signs_out) = (false, false);
    let (g, mut rng) = (moe_graph(spec, None), Noise(0xFCA5_7001));
    let picks = (0..rows * spec.top_k)
        .map(|i| ((i * 17 + i / spec.top_k * 5) % spec.experts) as u32)
        .collect();
    let x_t = fill_f32(vec![rows, spec.hidden], 0.5, &mut rng);
    let p_t = Tensor::u32(vec![rows, spec.top_k], picks);
    let w_t = Tensor::f32(vec![rows, spec.top_k], vec![0.125f32; rows * spec.top_k]);
    let fix = MoeFix::make(spec, fname, 1, false, [1.0, 0.25, 1.0], &mut rng);
    let take = |mut v: Vec<Tensor>| v.remove(0).floats().unwrap().to_vec();
    let want = take(run(&g, &fix.ref_w, 0, &[x_t.clone(), p_t.clone(), w_t.clone()]).unwrap());
    for (bf16_io, dual) in [(true, 0u8), (true, 1), (false, 0), (false, 1)] {
        let mut dev = moe_dev(&ctx.1, Compute::Bf16, fname, bf16_io);
        let ks = format!("ordered=0 fused_cast=1 bm=16 down_swizzle=2 dual_ob={dual}");
        set_knobs(&mut dev, ks.split_whitespace());
        let plan = low(&g, rows as u64, &dev);
        assert!(has_rule(&plan, MOE_PF));
        let mut runner = open(plan, &ctx.0).unwrap();
        fix.load_into(&mut *runner);
        for iter in 0..40 {
            let got = take(runner.run(&[x_t.view(), p_t.view(), w_t.view()]).unwrap());
            let tag = format!("fcast_b{}_d{dual}_it{iter}", u8::from(bf16_io));
            assert_parity(&tag, &got, &want, 0.99);
        }
    }
}
#[test]
#[rustfmt::skip]
fn pf_batched_bm() {
    use tessera_graph::DimName::{Rows, Segments, Seqs};
    let g = moe_graph(spec_dims(256, 8, 512, 1536, 512), None);
    let (gb10, rtx) = (gb10(), sm120("NVIDIA RTX 5090", 170, 1792e9));
    for (tag, plat) in [("sm_121", &gb10), ("sm_120", &rtx)] {
        let dev = moe_dev(plat, Compute::Bf16, "trellis_k3_pmcgx", true);
        for (s, m, want) in [(64, 128, 16), (64, 256, 16), (64, 384, 32), (1, 4096, 64)] {
            let p = tessera_lower::lower(&g, 0, &[(Rows, m), (Seqs, 64), (Segments, s)], &dev).unwrap();
            assert_eq!(step(&p, "picked_trellis_group").kernel.sizes()[2], want, "{tag} B={s} M={m}");
            if want < 64 && (m >= 256 || tag == "sm_121") {
                let d = format!("#define PF_BM {want}");
                assert!(has_def(&p, "pf_fc1_k3", &d) || has_def(&p, "pf_fc1f1_k3", &d));
            }
        }
    }
    let sk = |d: &Device, s, m| {
        let p = tessera_lower::lower(&g, 0, &[(Rows, m), (Seqs, 64), (Segments, s)], d).unwrap();
        step(&p, "picked_trellis_dec_fc1").kernel.sizes()[3]
    };
    let dev = moe_dev(&gb10, Compute::Bf16, "trellis_k3_pmcgx", true);
    let mut off = dev.clone();
    let ks = ["picked_trellis_decode:batch_sk_lo=0", "picked_trellis_decode:batch_sk_hi=0"];
    set_knobs(&mut off, ks);
    let mut single = dev.clone();
    set_knobs(&mut single, ["picked_trellis_decode:sk_cap_rows=0"]);
    assert!(
        sk(&dev, 1, 1) > 1
            && sk(&dev, 1, 16) == 1
            && sk(&dev, 16, 16) == 1
            && sk(&single, 1, 16) == sk(&off, 16, 16)
            && sk(&off, 1, 16) > 1
    );
}
#[test]
fn pf_wg2_select() {
    let gb10 = gb10();
    let p86 = sm86(&gb10);
    let glm = moe_graph(spec_dims(256, 8, 6144, 1536, 6144), None);
    let mk = |plat: &Platform, fname: &str, ks: &[&str], rows: u64| {
        let mut d = moe_dev(plat, Compute::Bf16, fname, true);
        set_knobs(&mut d, ks.iter().copied());
        low(&glm, rows, &d)
    };
    let p = mk(&gb10, "trellis_mix_mul1", &["bm=128", "dual_ob=0"], 16384);
    assert_entries(
        "wg2",
        &p,
        &["pf_prep2", "pf_fc1_mul1", "pf_dn2_mul1", "ptr_cast_bf16"],
    );
    for e in ["pf_fc1_mul1", "pf_dn2_mul1"] {
        assert!(has_def(&p, e, "#define PF_BM 128") && has_def(&p, e, "#define PF_THREADS 512"));
    }
    assert!(has_def(&p, "pf_dn2_mul1", "#define PF_DOWN_SWIZZLE 4"));
    for (k, threads, dyn_smem) in [
        ("fc1", 512, 86_016),
        ("down", 512, 68_608),
        ("prep2", 256, 0),
    ] {
        let n = step(&p, &format!("picked_trellis_pf_{k}")).kernel.needs();
        assert_eq!(
            (n.group_threads, n.dynamic_shared),
            (threads, dyn_smem),
            "{k}"
        );
    }
    // WG2 disables fuse_prep even when requested.
    let pf = mk(&gb10, "trellis_mix_mul1", &["bm=128", "fuse_prep=2"], 16384);
    assert!(entries(&pf, |_| true).contains(&"pf_prep2"));
    assert!(!has_def(&pf, "pf_fc1_mul1", "#define PF_FUSE_PREP 1"));
    // Auto bm=128, invalid bm decline, down_acc=2, non-MX8 cap.
    let p2 = mk(&gb10, "trellis_k3_mul1", &["bm128_min_rpe=128"], 2048);
    let p4 = mk(&gb10, "trellis_k3_mul1", &["bm128_min_rpe=128"], 4096);
    assert!(!has_def(&p2, "pf_fc1_k3_mul1", "#define PF_BM 128"));
    assert!(has_def(&p4, "pf_fc1_k3_mul1", "#define PF_BM 128"));
    let bm96 = mk(&gb10, "trellis_k3_mul1", &["bm=96"], 4096);
    assert!(!has_rule(&bm96, MOE_PF));
    let da2 = mk(&gb10, "trellis_mix_mul1", &["bm=128", "down_acc=2"], 16384);
    assert_entries("da2", &da2, &["pf_dn2_mul1"]);
    assert!(!entries(&da2, |_| true).contains(&"ptr_cast_bf16"));
    let p8 = mk(&p86, "trellis_k3_mul1", &["bm=128"], 1024);
    assert!(!has_def(
        &p8,
        "pf_fc1_k3_mul1_f16",
        "#define PF_THREADS 512"
    ));
}
#[test]
fn pf_cuda_wg2_parity() {
    let ok = |c: &GpuCtx| {
        c.1.row.as_ref().is_some_and(|r| r.mxfp8_tile.is_some())
            && c.1.limits.dynamic_group_bytes >= 92 * 1024
    };
    let Some(ctx) = live_fp16_cuda().filter(ok) else {
        return;
    };
    let mut spec = spec_dims(4, 2, 256, 256, 384);
    (spec.signs_in, spec.signs_out, spec.bf16_io) = (true, true, true);
    let rows = 140usize;
    let route = |r| {
        [
            (r >= 128) as u32 + (r >= 137) as u32,
            if r < 113 { 3 } else { 1 },
        ]
    };
    let picks: Vec<u32> = (0..rows).flat_map(route).collect();
    let wts: Vec<f32> = (0..rows * 2).map(|i| 0.2 + 0.1 * (i % 5) as f32).collect();
    let (k3, mix) = ("trellis_k3_mul1", "trellis_mix_mul1");
    let (fc, f16) = ("ordered=0 fused_cast=1", "mx8_f16=1 ordered=0 fused_cast=1");
    let cases = [
        ("trellis_k2_mul1", fc),
        (k3, fc),
        ("trellis_k4_mul1", fc),
        (mix, fc),
        ("trellis_k4_pmul1x_f16", f16),
        ("trellis_k4p5_pmul1x_f16", f16),
        ("trellis_k3_mul1+trellis_k4_pmcgx", fc),
        (mix, "ordered=1"),
        (k3, "ordered=0 fused_cast=0"),
        (k3, "ordered=0 fused_cast=1 down_acc=1"),
        (k3, "ordered=0 down_acc=2"),
        (mix, "ordered=0 fused_cast=1 down_acc=1"),
        (mix, "ordered=0 down_acc=2"),
        ("trellis_k1_q7x", fc),
    ];
    for (idx, (fname, k)) in cases.into_iter().enumerate() {
        let ks: Vec<_> = ["bm=128"].into_iter().chain(k.split_whitespace()).collect();
        let (rt, seed) = ((picks.clone(), wts.clone()), 0xA620_0001 + idx as u64);
        let dev = moe_dev(&ctx.1, Compute::Bf16, fname, spec.bf16_io).favoring(MOE_PF);
        let (got, want) = run_on(&ctx, spec, fname, &ks, rt, None, seed, dev, MOE_PF);
        assert_parity(&format!("wg2_{idx}_{fname}"), &got, &want, 0.995);
    }
}

#[test]
fn pf_compact_scales() {
    use tessera_rule_cases::testing::{check_compact_parity, compact_scale_pins};
    let (spec, g) = (MoeSpec::default(), moe_graph(MoeSpec::default(), None));
    let dev = Device::default()
        .on(gb10())
        .with_compute(Compute::Bf16)
        .pinned(compact_scale_pins("trellis_k1_q7x", true));
    let dec = low(&g, 1, &dev);
    assert!(
        dec.steps.iter().any(|s| s.rule == "picked_trellis_decode")
            && dec.steps.iter().all(|s| s.kernel.name() != "widen")
    );
    for (k, w) in [
        (
            "fuse_prep=0",
            &["pf_prep2", "pf_fc1_k1_q7x", "pf_dn1_k1_q7x"][..],
        ),
        ("fuse_prep=1", &["pf_fc1f1_k1_q7x", "pf_dn1_k1_q7x"][..]),
        (
            "bm=128",
            &["pf_prep2", "pf_fc1_k1_q7x", "pf_dn2_k1_q7x"][..],
        ),
    ] {
        let mut d = dev.clone();
        set_knobs(&mut d, [k]);
        let pl = low(&g, 128, &d);
        assert_entries(k, &pl, w);
        assert!(pl.steps.iter().all(|s| s.kernel.name() != "widen"));
    }
    let Some(ctx) = live_fp16_cuda() else { return };
    let mut cases: Vec<(usize, &str, &[&str])> = vec![
        (1, "picked_trellis_decode", &[]),
        (128, MOE_PF, &["fuse_prep=0", "ordered=1"]),
        (
            128,
            MOE_PF,
            &["fuse_prep=0", "ordered=1", "q7x_smem_max_bm=64"],
        ),
        (128, MOE_PF, &["fuse_prep=1", "ordered=1"]),
    ];
    if ctx.1.row.as_ref().and_then(|r| r.mxfp8_tile).is_some() {
        cases.push((128, MOE_PF, &["bm=128", "ordered=1"]));
    }
    check_compact_parity(&ctx, spec, "trellis_k1_q7x", &cases);
}
