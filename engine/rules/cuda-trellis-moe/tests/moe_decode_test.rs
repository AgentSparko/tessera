//! Selection and CUDA parity tests for decode trellis MoE.

use tessera_cuda_rocm_trellis as _;
use tessera_cuda_trellis_moe as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{Graph, NodeId, Op, Order};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::named;
use tessera_lower::{Compute, Device, Plan, Platform, Source, Step, explain};
use tessera_rule_cases::testing::trellis::{
    CancelFix, MoeFix, MoeSpec, cuda_preamble, entries, entry_of, fill_f32, first_out, grid,
    has_def, live_cuda, low, moe_dev, moe_graph, moe_pins, moe_spec, scope_node, scoped_recipe,
    sm120,
};
use tessera_run::open;
use tessera_run::overrides::{Overrides, Pending};
use tessera_testkit::{Noise, Scratch, cosine_f32, max_abs_diff};

fn sm120_platform() -> Platform {
    sm120("NVIDIA sm_120", 170, 1792e9)
}
fn plan_entries(plan: &Plan) -> Vec<&'static str> {
    entries(plan, |rule| rule == "picked_trellis_decode")
}
fn set_dec(d: &mut Device, ks: &[(&str, u64)]) {
    for &(k, v) in ks {
        d.knobs
            .set(&format!("picked_trellis_decode:{k}"), v)
            .unwrap();
    }
}
fn dec_graph() -> Graph {
    moe_graph(
        moe_spec([512, 10, 2560, 512], [true, true], None, false),
        None,
    )
}
#[test]
fn decode_moe_selection() {
    let cuda = sm120_platform();
    let g = dec_graph();
    let mk_dev = |c, f, bf| moe_dev(&cuda, c, f, bf);
    let dev = mk_dev(Compute::Bf16, "trellis_k3_pmcgx", false);
    let k3_u = ["dec_fc1_k3_pmcgx_v3", "dec_down_s_k3_pmcgx_v3"];
    let k3_g = ["ptr_group", "dec_fc1_k3_pmcgx_v3", "dec_down_s_k3_pmcgx_v3"];
    // Ungrouped rows=1: fused signs_in and fixed-order mix in down.
    let p1 = low(&g, 1, &dev);
    assert_eq!(plan_entries(&p1), k3_u);
    assert_eq!(p1.steps.len(), 2);
    assert_ne!(p1.order(), Order::Any);
    assert!(!explain(&g, 0, &[(Rows, 1)], &dev).unwrap().has_fallbacks());
    // sm_120 groups at rows>=2 up to max_rows=32.
    let is = |p: &Plan, w: &[&str]| (plan_entries(p), p.steps.len()) == (w.to_vec(), w.len());
    for m in [2u64, 3, 4, 5, 8, 9, 32] {
        assert!(is(&low(&g, m, &dev), &k3_g), "m={m}");
    }
    assert!(plan_entries(&low(&g, 33, &dev)).is_empty());
    // sm_90 stays ungrouped for rows=2..3, max_rows=8.
    let mut d90 = dev.clone();
    d90.platform.arch = "sm_90".into();
    for m in [2u64, 3, 4, 5, 8] {
        let want = if m < 4 { &k3_u[..] } else { &k3_g[..] };
        assert!(is(&low(&g, m, &d90), want), "sm_90 m={m}");
    }
    assert!(plan_entries(&low(&g, 9, &d90)).is_empty());
    let mut d121 = dev.clone();
    d121.platform.arch = "sm_121".into();
    for (m, want) in [(1u64, &k3_u[..]), (2, &k3_g[..]), (3, &k3_g[..])] {
        let p = low(&g, m, &d121);
        assert_eq!(plan_entries(&p), want);
        assert!(has_def(&p, k3_u[0], "#define DEC_FC1_K3_BLK 2"));
        assert!(has_def(&p, k3_u[1], "#define DEC_K3_BLK 2"));
    }
    let mut d121_k = mk_dev(Compute::Bf16, "trellis_k1p5_pmul1x_f16", false);
    d121_k.platform.arch = "sm_121".into();
    let pk = low(&g, 1, &d121_k);
    assert!(!has_def(&pk, "dec_fc1_k1p5_pmul1x_f16_v3", "K3_BLK 2"));
    assert!(!has_def(&pk, "dec_down_s_k1p5_pmul1x_f16_v3", "K3_BLK 2"));
    // BF16 outputs come from fused down+mix with BF16 scratch.
    let dev_bf = mk_dev(Compute::Bf16, "trellis_k3_pmcgx", true);
    let p_bf = low(&g, 1, &dev_bf);
    assert!(is(&p_bf, &k3_u));
    assert_eq!(p_bf.steps[1].write.form.name(), "bf16");
    let picks = p_bf.steps[1].also[0];
    assert_eq!(picks.form.bytes(picks.len), 2 * 10 * 2560);
    // Exact compute declines fusion for all forms.
    for fname in ["trellis_k3_pmcgx", "trellis_k2p5_pmul1x_f16"] {
        let dev_ex = mk_dev(Compute::Exact, fname, false);
        assert!(plan_entries(&low(&g, 1, &dev_ex)).is_empty());
    }
    // Scoped Exact on any single matmul declines fusion.
    let scoped_dev = |c| {
        Device::default()
            .on(cuda.clone())
            .with(&scoped_recipe(moe_pins("trellis_k3_pmcgx", false), c))
    };
    let (dev_sc_bf, dev_sc_ex) = (scoped_dev(Compute::Bf16), scoped_dev(Compute::Exact));
    let matmuls: Vec<usize> = g
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| (n.op == Op::Matmul).then_some(i))
        .collect();
    assert_eq!(matmuls.len(), 3);
    for (proj, &mm_idx) in ["up", "gate", "down"].iter().zip(&matmuls) {
        let mut g_sc = g.clone();
        scope_node(&mut g_sc, NodeId(mm_idx as u32));
        let sc = |d| plan_entries(&low(&g_sc, 1, d));
        assert_eq!(sc(&dev_sc_bf), k3_u, "scoped bf16 {proj}");
        assert!(sc(&dev_sc_ex).is_empty(), "scoped exact {proj}");
    }
    let mut s_cl = moe_spec([512, 16, 1024, 1536], [true, true], None, true);
    s_cl.clamp = Some(7.0);
    let d_k4 = mk_dev(Compute::Bf16, "trellis_k4_pmcgx", false);
    assert_eq!(
        plan_entries(&low(&moe_graph(s_cl, None), 1, &d_k4)),
        ["dec_fc1_k4_pmcgx_v3", "dec_down_s_k4_pmcgx_v3"]
    );
    // Dispatch variants: `form:tag`, or a form equal to its tag.
    let variants = "k2:k2_mcg k3:k3_mcg k4:k4_mcg mix:gen k4_pmcgx mix_pmcgx:pmcgx k3_mul1 \
        k4_mul1 mix_mul1:mul1 k1p5_pmul1x_f16 k2_pmul1x_f16 k3_pmul1x_f16 k4_pmul1x_f16 \
        k4p5_pmul1x_f16 k2p5_pmcgx:k2_gen k2p5_pmul1x_f16:k2_gen k4_pmul1x mix_pmul1x:pmul1x \
        k2_mul1_f16 k3_mul1_f16 k4_mul1_f16 k5_mul1_f16 k6_mul1_f16";
    for item in variants.split_whitespace() {
        let (form, tag) = item.split_once(':').unwrap_or((item, item));
        let fname = format!("trellis_{form}");
        let d = moe_dev(&cuda, Compute::Bf16, &fname, false);
        assert_eq!(
            plan_entries(&low(&g, 1, &d)),
            [format!("dec_fc1_{tag}_v3"), format!("dec_down_s_{tag}_v3")]
        );
    }
    // Specialized k1p5_pmul1x_f16 smem, mixed FC1, independent down, and Kimi shapes.
    let k2p5 = named("trellis_k2p5_pmul1x_f16").unwrap();
    let smem_of = |p: &Plan, e: &str| {
        p.steps.iter().find_map(|s| {
            matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry == e)
                .then(|| s.kernel.needs().group_bytes)
        })
    };
    let e_f = "dec_fc1_k1p5_pmul1x_f16_v3";
    let e_d = "dec_down_s_k1p5_pmul1x_f16_v3";
    let (f_k4, f_k2) = ("dec_fc1_k4p5_gen_v3", "dec_fc1_k2_gen_v3");
    let p_k15 = || moe_pins("trellis_k1p5_pmul1x_f16", false);
    let k4p5 = named("trellis_k4p5_pmul1x_f16").unwrap();
    for (pins, want, smems) in [
        (p_k15(), [e_f, e_d], [14_384, 10_272]),
        (p_k15().pin("w", k4p5), [f_k4, e_d], [26_672, 10_272]),
        (p_k15().pin("w", k2p5), [f_k2, e_d], [24_624, 10_272]),
        (
            p_k15().pin("w.down", k2p5),
            [e_f, "dec_down_s_k2_gen_v3"],
            [14_384, 20_512],
        ),
    ] {
        let d = Device::default()
            .on(cuda.clone())
            .with_compute(Compute::Bf16);
        let p = low(&g, 1, &d.pinned(pins));
        assert_eq!(
            (plan_entries(&p), want.map(|w| smem_of(&p, w))),
            (want.to_vec(), smems.map(Some))
        );
    }
    let mut gb10 = sm120("NVIDIA GB10", 48, 273e9);
    gb10.arch = "sm_121".into();
    let d_kimi = moe_dev(&gb10, Compute::Bf16, "trellis_k1p5_pmul1x_f16", true);
    for (dims, m) in [
        ([149, 16, 7168, 2048], 1u64),
        ([150, 16, 2048, 7168], 8),
        ([149, 16, 3584, 3072], 1),
    ] {
        let spec = moe_spec(dims, [true, true], Some(4.0), true);
        let p = low(&moe_graph(spec, None), m, &d_kimi);
        let es = plan_entries(&p);
        assert!(es.contains(&e_f) && es.contains(&e_d));
        let blk = dims[2] / 128;
        let max_slots = (m as usize * dims[1]).min(dims[0]);
        let wide = (dims[3] / 128) * 2 * max_slots > 800;
        let sk = if m >= 2 {
            1
        } else {
            blk.div_ceil(blk.div_ceil(if wide { 6 } else { 8 }))
        };
        let want = (dims[3] / 128) * 2 * sk;
        assert_eq!(grid(&p, "picked_trellis_dec_fc1").1, want);
    }
}
#[test]
fn decode_moe_knobs() {
    let cuda = sm120_platform();
    let g = dec_graph();
    let dev_knobs = |specs: &[(&str, u64)]| {
        let mut dev = moe_dev(&cuda, Compute::Bf16, "trellis_k3_pmcgx", false);
        set_dec(&mut dev, specs);
        dev
    };
    let s_u = &["dec_fc1_k3_pmcgx_v3", "dec_down_s_k3_pmcgx_v3"][..];
    let s_g = &["ptr_group", "dec_fc1_k3_pmcgx_v3", "dec_down_s_k3_pmcgx_v3"][..];
    let d_u = &["dec_fc1_k3_pmcgx_v3", "dec_down_d_k3_pmcgx_v3"][..];
    let d_g = &["ptr_group", "dec_fc1_k3_pmcgx_v3", "dec_down_d_k3_pmcgx_v3"][..];
    for (spec, m, want) in [
        (("max_rows", 4), 4u64, s_g),
        (("max_rows", 4), 5, &[][..]),
        (("max_rows", 12), 12, s_g),
        (("group_min_rows", 2), 2, s_g),
        (("group_min_rows", 9), 8, s_u),
        (("dual_ob_min_rows", 1), 1, d_u),
        (("dual_ob_min_rows", 2), 2, d_g),
        (("dual_ob_min_rows", 2), 4, d_g),
        (("compact_one", 0), 4, s_g),
        (("compact_one", 1), 4, s_g),
    ] {
        assert_eq!(plan_entries(&low(&g, m, &dev_knobs(&[spec]))), want);
    }
    // Atomic mix adds in the down kernel, no Mean.
    let atomic = low(&g, 1, &dev_knobs(&[("atomic_mix", 1)]));
    assert_eq!(plan_entries(&atomic), s_u);
    assert_eq!(atomic.steps.len(), 2);
    assert_eq!(atomic.steps[1].kernel.order(), Order::Any);
    let dev = dev_knobs(&[
        ("chunk", 2),
        ("compact_chunk", 6),
        ("fc1_k3_min_blocks", 2),
        ("k3_min_blocks", 3),
    ]);
    let plan = low(&g, 1, &dev);
    let fc1 = "FC1_K3_BLK 2\n#define DEC_CHUNK 2\n#define DEC_COMPACT_CHUNK 6";
    assert!(has_def(&plan, s_u[0], fc1));
    let down = |needle| has_def(&plan, s_u[1], needle);
    assert!(down("K3_BLK 3") && !down("CHUNK 2") && !down("CHUNK 6"));
    // Specialized k1p5_pmul1x_f16 prunes defines and routes block knobs.
    let mut d15 = dev;
    d15.pins = moe_pins("trellis_k1p5_pmul1x_f16", false);
    set_dec(&mut d15, &[("dual_ob_min_rows", 1)]);
    let p15 = low(&g, 1, &d15);
    let e15 = ["fc1", "down_d"].map(|k| format!("dec_{k}_k1p5_pmul1x_f16_v3"));
    assert_eq!(plan_entries(&p15), e15);
    for (entry, blk_def) in [
        (&e15[0], "#define DEC_FC1_K3_BLK 2"),
        (&e15[1], "#define DEC_K3_BLK 3"),
    ] {
        let src = |needle| has_def(&p15, entry, needle);
        assert!(src("#define DEC_ONLY_BOOK 3") && src("#define DEC_ONLY_K2 3") && src(blk_def));
        assert!(!src("#define DEC_ONLY_K2_GEN") && !src("#define DEC_ONLY_K "));
    }
    // Mixed-width mul1 down_s uses DEC_PMUL1X_BLK, while pmul1x down_s uses DEC_K3_BLK.
    const P: &str = "#define DEC_PMUL1X_BLK 5";
    const K: &str = "#define DEC_K3_BLK 3";
    for (book, dual, dn_def, absent) in [
        ("mul1", 33, P, K),
        ("mul1", 1, P, K),
        ("pmul1x", 33, K, P),
        ("pmul1x", 1, P, K),
    ] {
        let mut dm = dev_knobs(&[
            ("k3_min_blocks", 3),
            ("pmcgx_min_blocks", 5),
            ("dual_ob_min_rows", dual),
        ]);
        dm.pins = moe_pins(&format!("trellis_mix_{book}"), false);
        let pm = low(&g, 1, &dm);
        let fc1 = format!("dec_fc1_{book}_v3");
        let dn = format!("dec_down_{}_{book}_v3", if dual == 1 { "d" } else { "s" });
        assert_eq!(plan_entries(&pm), [fc1.as_str(), dn.as_str()]);
        assert!(has_def(&pm, &fc1, P) && has_def(&pm, &dn, dn_def) && !has_def(&pm, &dn, absent));
    }
    // Evict omits defines unset and routes fc1/down.
    let prefix = |p: &Plan, want: &str| -> String {
        let at = |s: &&Step| entry_of(s) == want;
        cuda_preamble(p.steps.iter().find(at).unwrap()).into()
    };
    let all_ev = |p: &Plan, want: &str| s_u.iter().all(|e| prefix(p, e).contains(want));
    assert!(s_u.iter().all(|e| !prefix(&plan, e).contains("DEC_EVICT")));
    let mut d_ev = dev_knobs(&[]);
    assert!(d_ev.knobs.set("picked_trellis_decode:evict", 2).is_err());
    for ev in [0u64, 1] {
        let p_ev = low(&g, 1, &dev_knobs(&[("evict", ev)]));
        assert!(all_ev(&p_ev, &format!("#define DEC_EVICT {ev}")));
    }
    let p_dual = low(&g, 1, &dev_knobs(&[("evict", 0), ("dual_ob_min_rows", 1)]));
    assert!(prefix(&p_dual, d_u[1]).contains("#define DEC_EVICT 0"));
    let ev_r4 = "picked_trellis_decode:evict=0,rows=4..8";
    d_ev.knobs.parse(ev_r4).unwrap();
    assert!(!prefix(&low(&g, 1, &d_ev), s_u[0]).contains("DEC_EVICT"));
    assert!(all_ev(&low(&g, 4, &d_ev), "#define DEC_EVICT 0"));
    // Q7X SMEM, fast math, and fused gate+up knobs on sm_121.
    let mut d121_q = dev_knobs(&[("fc1_split_k", 1), ("fc1_gu_min_blocks", 3)]);
    d121_q.platform.arch = "sm_121".into();
    d121_q.pins = moe_pins("trellis_k1_q7x", false);
    let p_q1 = low(&g, 1, &d121_q);
    assert_eq!(
        plan_entries(&p_q1),
        ["dec_fc1_k1_q7x_v3", "dec_down_s_k1_q7x_v3"]
    );
    assert!(has_def(
        &p_q1,
        "dec_fc1_k1_q7x_v3",
        "#define DEC_Q7X_SMEM 1"
    ));
    assert!(has_def(
        &p_q1,
        "dec_fc1_k1_q7x_v3",
        "#define DEC_FAST_MATH 1"
    ));
    assert!(has_def(
        &p_q1,
        "dec_down_s_k1_q7x_v3",
        "#define DEC_Q7X_SMEM 1"
    ));
    let p_q2 = low(&g, 2, &d121_q);
    assert_eq!(
        plan_entries(&p_q2),
        ["ptr_group", "dec_fc1_gu_k1_q7x_v3", "dec_down_s_k1_q7x_v3"]
    );
    assert!(has_def(
        &p_q2,
        "dec_fc1_gu_k1_q7x_v3",
        "#define DEC_FC1_GU_BLK 3"
    ));
    assert!(p_q2.steps[1].also.is_empty());
    set_dec(&mut d121_q, &[("q7x_smem", 0), ("fast_math", 0)]);
    let p_q0 = low(&g, 2, &d121_q);
    assert_eq!(
        plan_entries(&p_q0),
        ["ptr_group", "dec_fc1_k1_q7x_v3", "dec_down_s_k1_q7x_v3"]
    );
    assert!(!prefix(&p_q0, "dec_fc1_k1_q7x_v3").contains("DEC_Q7X_SMEM"));
    assert!(!prefix(&p_q0, "dec_fc1_k1_q7x_v3").contains("DEC_FAST_MATH"));
}
#[test]
fn decode_moe_cuda_parity() {
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0xDEC0_DE42);
    let spec = |ex, ffn, signs, softcap, clamp, bf| MoeSpec {
        clamp,
        ..moe_spec([ex, 4, 256, ffn], signs, softcap, bf)
    };
    // Flags: 1=sin, 2=sout, 4=softcap, 8=clamp, 16=bf16, 32=side2, 64=128 experts.
    let cases: &[(&str, usize, u8, &[usize])] = &[
        ("k3_pmcgx", 512, 3, &[1, 2, 4, 8]),
        ("k3_pmcgx", 512, 67, &[9, 32]),
        ("k3_pmcgx", 512, 19, &[1, 4, 8]),
        ("k4_pmcgx", 256, 4, &[1, 5]),
        ("k4_pmcgx", 256, 25, &[1, 4]),
        ("mix_pmcgx", 256, 35, &[1, 6]),
        ("k3_mul1", 256, 1, &[1, 4]),
        ("mix_mul1", 256, 51, &[1, 6]),
        ("k1p5_pmul1x_f16", 512, 7, &[1, 2, 4, 8]),
        ("k1p5_pmul1x_f16", 256, 55, &[1, 2, 4, 8]),
        ("k2_pmul1x_f16", 256, 17, &[1, 4, 8]),
        ("k3_pmul1x_f16", 256, 19, &[1, 4, 8]),
        ("k4_pmul1x_f16", 512, 19, &[1, 2, 4, 8]),
        ("k2p5_pmul1x_f16", 256, 3, &[1, 6]),
        ("k4p5_pmul1x_f16", 256, 3, &[1, 4, 8]),
        ("k2_mul1_f16", 256, 17, &[1, 4, 8]),
        ("k4_mul1_f16", 512, 19, &[1, 2, 4, 8]),
        ("k5_mul1_f16", 256, 3, &[1, 4, 8]),
        ("k6_mul1_f16", 256, 19, &[1, 4, 8]),
        ("k3_pmul1x", 512, 3, &[1, 4]),
        ("k2_pmul1x", 256, 17, &[1, 8]),
        ("mix_pmul1x", 256, 35, &[1, 6]),
        ("k1p5_pmul1x", 256, 3, &[1, 6]),
        ("k0p75_q7x", 256, 3, &[1, 4]),
        ("k1_q7x", 512, 19, &[1, 2, 4, 8]),
        ("k1p25_q7x", 256, 35, &[1, 6]),
    ];
    for &(tag, ffn, bits, row_list) in cases {
        let fname = format!("trellis_{tag}");
        let bf16 = (bits & 16) != 0;
        let side = if (bits & 32) != 0 { 2 } else { 1 };
        let soft = ((bits & 4) != 0).then_some(if tag == "k1p5_pmul1x_f16" { 4.0 } else { 7.0 });
        let clamp = ((bits & 8) != 0).then_some(7.0);
        let ex = if (bits & 64) != 0 { 128 } else { 16 };
        let cfg = spec(
            ex,
            ffn,
            [(bits & 1) != 0, (bits & 2) != 0],
            soft,
            clamp,
            bf16,
        );
        let label = format!("{tag}_{bits}");
        let fname = fname.as_str();
        let g = moe_graph(cfg, None);
        let (e, tk, h) = (cfg.experts, cfg.top_k, cfg.hidden);
        let weights = MoeFix::make(cfg, fname, side, false, [0.5; 3], &mut rng);
        let ref_w = &weights.ref_w;
        let mut dev = moe_dev(&platform, Compute::Bf16, fname, bf16);
        set_dec(&mut dev, &[("max_rows", 32)]);
        for &m in row_list {
            let x = fill_f32(vec![m, h], 0.5, &mut rng);
            let ids: Vec<u32> = (0..m * tk)
                .map(|i| (((i / tk) * 2 + (i % tk) * 3) % e) as u32)
                .collect();
            let wts: Vec<f32> = (0..m * tk)
                .map(|i| 0.1 + 0.2 * ((i % tk) as f32 + 1.0) / tk as f32)
                .collect();
            let inputs = vec![
                x,
                Tensor::u32(vec![m, tk], ids),
                Tensor::f32(vec![m, tk], wts),
            ];
            let want = run(&g, ref_w, 0, &inputs).unwrap();
            let plan = low(&g, m as u64, &dev);
            assert!(!plan_entries(&plan).is_empty(), "{label} m={m}");
            let mut runner = open(plan, &settings).unwrap();
            weights.load_into(&mut *runner);
            let got = first_out(&mut *runner, &inputs);
            assert_eq!(got, first_out(&mut *runner, &inputs), "{label} m={m}");
            let cos = cosine_f32(&got, want[0].floats().unwrap());
            let diff = max_abs_diff(&got, want[0].floats().unwrap());
            let min_cos = if bf16 { 0.999 } else { 0.9999 };
            assert!(cos >= min_cos, "{label} m={m}: cos={cos} diff={diff}");
        }
    }
}
#[test]
fn decode_bf16_cancel_cuda() {
    // Round BF16 down outputs before Mix weighting.
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let fix = CancelFix::new(0xBF16_DEC0);
    let run_gpu = |m: usize,
                   bf_w: bool,
                   with_mix: bool,
                   out_bf16: bool,
                   sv_down: &Tensor,
                   wts_vals: &[f32]| {
        let mut g = moe_graph(moe_spec([2, 2, 128, 128], [false, false], None, bf_w), None);
        if !with_mix {
            let mix_id = g.entries[0].outputs[0].node;
            g.entries[0].outputs[0].node = g.nodes[mix_id.0 as usize].args[0];
            g.entries[0].inputs.pop();
        }
        let dev = Device::default()
            .on(platform.clone())
            .with_compute(Compute::Bf16)
            .pinned(CancelFix::pins(out_bf16));
        let plan = low(&g, m as u64, &dev);
        if with_mix {
            assert!(!plan_entries(&plan).is_empty(), "bf_w={bf_w} m={m}");
        }
        fix.run(plan, &settings, m, sv_down, with_mix.then_some(wts_vals))
    };
    // Probe unrounded expert 0 output on GPU.
    let raw = run_gpu(1, false, false, false, &fix.ones, &[]);
    let (sv_cancel, active) = CancelFix::cancel(&raw);
    let down_bf16 = run_gpu(1, false, false, true, &sv_cancel, &[]);
    CancelFix::assert_rounded(&down_bf16, &active);
    for bf_w in [false, true] {
        for m in [1usize, 2, 4] {
            let out = run_gpu(m, bf_w, true, true, &sv_cancel, &vec![0.5; m * 2]);
            for tok in 0..m {
                let err = active
                    .iter()
                    .map(|&j| out[tok * 128 + j].abs())
                    .fold(0.0f32, f32::max);
                assert!(err < 1e-6, "bf_w={bf_w} m={m} tok={tok}: err={err}");
            }
        }
    }
}
#[test]
fn decode_moe_edges_cuda() {
    // Odd n_ob dual-ob tail, duplicates, and off-rank expert ids.
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0xED6E_CA5E);
    let cfg = moe_spec([8, 4, 1152, 256], [true, true], None, false);
    let (e, tk, h) = (8usize, 4usize, 1152usize);
    let g = moe_graph(cfg, None);
    for fname in [
        "trellis_k3_pmcgx",
        "trellis_k1p5_pmul1x_f16",
        "trellis_mix_mul1",
        "trellis_k4",
    ] {
        let weights = MoeFix::make(cfg, fname, 1, false, [0.5; 3], &mut rng);
        let ref_w = &weights.ref_w;
        let run_cuda = |m: usize, dual: u64, cmp: u64, x: &Tensor, ids: &[u32], wts: &[f32]| {
            let mut dev = moe_dev(&platform, Compute::Bf16, fname, false);
            let ks = [
                ("dual_ob_min_rows", dual),
                ("compact_one", cmp),
                ("fc1_split_k", 1),
            ];
            set_dec(&mut dev, &ks);
            let plan = low(&g, m as u64, &dev);
            assert!(!plan_entries(&plan).is_empty(), "{fname} m={m} dual={dual}");
            let mut runner = open(plan, &settings).unwrap();
            weights.load_into(&mut *runner);
            let it = Tensor::u32(vec![m, tk], ids.to_vec());
            let wt = Tensor::f32(vec![m, tk], wts.to_vec());
            first_out(&mut *runner, &[x.clone(), it, wt])
        };
        let run_ref = |m: usize, x: &Tensor, ids: &[u32], wts: &[f32]| {
            let keep = |(&id, &w): (&u32, &f32)| if id < e as u32 { (id, w) } else { (0, 0.0) };
            let (safe, mask): (Vec<u32>, Vec<f32>) = ids.iter().zip(wts).map(keep).unzip();
            let it = Tensor::u32(vec![m, tk], safe);
            let wt = Tensor::f32(vec![m, tk], mask);
            let out = run(&g, ref_w, 0, &[x.clone(), it, wt]).unwrap();
            out[0].floats().unwrap().to_vec()
        };
        // Single-row duplicates with odd n_ob single-ob and dual-ob.
        let x1 = fill_f32(vec![1, h], 0.5, &mut rng);
        let (ids_dup1, wts1) = ([3u32, 3, 3, 5], [0.25f32, 0.15, 0.35, 0.25]);
        let want_dup1 = run_ref(1, &x1, &ids_dup1, &wts1);
        let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
        for dual_min in [1u64, 33] {
            let got = run_cuda(1, dual_min, 1, &x1, &ids_dup1, &wts1);
            let cmp0 = run_cuda(1, dual_min, 0, &x1, &ids_dup1, &wts1);
            assert_eq!(bits(&got), bits(&cmp0));
            let cos = cosine_f32(&got, &want_dup1);
            assert!(cos >= 0.9999, "{fname} dup1 dual_min={dual_min}");
        }
        // Single-row all off-rank and mixed off-rank experts.
        let zero = |v: Vec<f32>| v.iter().all(|&v| v == 0.0);
        assert!(zero(run_cuda(1, 33, 1, &x1, &[99, 100, 101, 102], &wts1)));
        let ids_mix1 = [2u32, 99, 2, 100];
        let want_mix1 = run_ref(1, &x1, &ids_mix1, &wts1);
        assert!(cosine_f32(&run_cuda(1, 33, 1, &x1, &ids_mix1, &wts1), &want_mix1) >= 0.9999);
        // Grouped odd n_ob with duplicates and off-rank tokens.
        let x5 = fill_f32(vec![5, h], 0.5, &mut rng);
        let ids5 = [
            99u32, 99, 99, 99, 1, 99, 1, 5, 2, 2, 2, 2, 8, 9, 10, 11, 0, 3, 7, 3,
        ];
        let wts5: Vec<f32> = (0..5 * tk).map(|i| 0.1 + 0.05 * (i % 5) as f32).collect();
        let want5 = run_ref(5, &x5, &ids5, &wts5);
        for dual_min in [5u64, 33] {
            let got5 = run_cuda(5, dual_min, 1, &x5, &ids5, &wts5);
            let cmp0 = run_cuda(5, dual_min, 0, &x5, &ids5, &wts5);
            assert_eq!(bits(&got5), bits(&cmp0));
            for tok in [0usize, 3] {
                assert!(got5[tok * h..(tok + 1) * h].iter().all(|&v| v == 0.0));
            }
            for tok in [1usize, 2, 4] {
                let r = tok * h..(tok + 1) * h;
                let cos = cosine_f32(&got5[r.clone()], &want5[r]);
                assert!(cos >= 0.9999, "{fname} {dual_min} tok={tok}: {cos}");
            }
        }
        // Grouped all off-rank tokens produce exact zeros.
        let x4 = fill_f32(vec![4, h], 0.5, &mut rng);
        assert!(zero(run_cuda(4, 2, 1, &x4, &[42; 16], &[0.25; 16])));
    }
}
#[test]
fn decode_splitk_cuda() {
    // Verify split-K parity across dividing and non-dividing hidden sizes.
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0x5B17_C0DE);
    let cfg = moe_spec([8, 4, 640, 256], [true, true], None, false);
    let g = moe_graph(cfg, None);
    for fname in [
        "trellis_k3_pmcgx",
        "trellis_k1p5_pmul1x_f16",
        "trellis_k1_q7x",
    ] {
        let weights = MoeFix::make(cfg, fname, 1, false, [0.5; 3], &mut rng);
        let ref_w = &weights.ref_w;
        for m in [1usize, 4] {
            let x = fill_f32(vec![m, 640], 0.5, &mut rng);
            let ids: Vec<u32> = (0..m * 4).map(|i| ((i * 3 + m) % 8) as u32).collect();
            let wts: Vec<f32> = (0..m * 4).map(|i| 0.1 + 0.05 * (i % 5) as f32).collect();
            let inputs = [
                x,
                Tensor::u32(vec![m, 4], ids),
                Tensor::f32(vec![m, 4], wts),
            ];
            let want = run(&g, ref_w, 0, &inputs).unwrap()[0]
                .floats()
                .unwrap()
                .to_vec();
            let base = moe_dev(&platform, Compute::Bf16, fname, false);
            for sk in [1u64, 2, 4, 5] {
                let mut dev = base.clone();
                set_dec(&mut dev, &[("fc1_split_k", sk)]);
                let plan = low(&g, m as u64, &dev);
                assert!(!plan_entries(&plan).is_empty(), "{fname} m={m} sk={sk}");
                let mut runner = open(plan, &settings).unwrap();
                weights.load_into(&mut *runner);
                let got = first_out(&mut *runner, &inputs);
                assert!(cosine_f32(&got, &want) >= 0.9999, "{fname} m={m} sk={sk}");
            }
        }
    }
}
#[test]
fn decode_splitk_sm_units() {
    // Low-SM chips avoid over-splitting while high-SM chips split K.
    let g = moe_graph(
        moe_spec([256, 10, 2560, 640], [true, true], None, false),
        None,
    );
    let fc1 = |g: &Graph, n: &str, u: usize, bw: f64, f: &str, r: u64, k: u64| {
        let mut d = moe_dev(&sm120(n, u, bw), Compute::Bf16, f, f != "trellis_k3_pmcgx");
        if k > 0 {
            set_dec(&mut d, &[("fc1_split_k", k)]);
        }
        grid(&low(g, r, &d), "picked_trellis_dec_fc1").1
    };
    let (b, k3, mx) = (10, "trellis_k3_pmcgx", "trellis_mix_pmul1x");
    let (hi, lo, k4) = ("NVIDIA sm_120", "NVIDIA GB10", "trellis_k4_pmul1x_f16");
    assert_eq!(
        [1, 3, 4, 6, 8].map(|r| fc1(&g, lo, 48, 273e9, k3, r, 0)),
        [b; 5]
    );
    assert_eq!(fc1(&g, hi, 48, 273e9, k3, 1, 0), b);
    assert_eq!(fc1(&g, hi, 170, 1792e9, k3, 1, 0), b * 5);
    assert_eq!(fc1(&g, hi, 170, 1792e9, k3, 3, 0), b * 4);
    assert_eq!(fc1(&g, lo, 48, 273e9, k3, 1, 4), b * 4);
    assert_eq!(fc1(&g, hi, 170, 1792e9, k3, 1, 1), b);
    let g4 = moe_graph(moe_spec([256, 8, 6144, 512], [false; 2], None, true), None);
    let g2 = moe_graph(moe_spec([256, 8, 2048, 512], [false; 2], None, true), None);
    let rows = |g: &Graph, f: &str| [1, 2, 4, 8].map(|r| fc1(g, hi, 188, 1792e9, f, r, 0));
    assert_eq!((rows(&g4, mx), rows(&g2, k4)), ([40, 40, 32, 32], [32; 4]));
    assert_eq!([4, 8].map(|r| fc1(&g2, lo, 48, 273e9, k4, r, 0)), [8; 2]);
}
#[test]
fn decode_abi_override_isolation() {
    // Versioned v3 entry keys ignore stale pre-v3 override files.
    let dir = Scratch::new("moe-dec-abi");
    for pfx in ["dec_fc1", "dec_down_s", "dec_down_d"] {
        for suf in ["k3_pmcgx", "k4_pmcgx", "pmcgx", "gen", "k2_gen"] {
            for ver in ["", "_v2"] {
                let p = dir.join(format!("{pfx}_{suf}{ver}"));
                std::fs::write(p.with_extension("cu"), "INVALID;").unwrap();
                std::fs::write(p.with_extension("launch.toml"), "threads = 999999\n").unwrap();
            }
        }
    }
    let ov = Overrides::<()>::new(dir.to_path_buf(), Backend::Cuda);
    let g = dec_graph();
    let base = Device::default()
        .on(sm120_platform())
        .with_compute(Compute::Bf16);
    let mut seen = std::collections::HashSet::new();
    for suf in ["k3_pmcgx", "k4_pmcgx", "mix_pmcgx", "k3_mul1", "k2p5_pmcgx"] {
        let mut dev = base
            .clone()
            .pinned(moe_pins(&format!("trellis_{suf}"), false));
        for dual_min in [33u64, 1] {
            set_dec(&mut dev, &[("dual_ob_min_rows", dual_min)]);
            for e in plan_entries(&low(&g, 1, &dev)) {
                assert!(e.ends_with("_v3") && ov.scan(e, false, String::new).is_none());
                seen.insert(e);
            }
        }
    }
    assert_eq!(seen.len(), 15);
    for e in ["dec_fc1_k3_pmcgx_v3", "dec_down_s_k3_pmcgx_v3"] {
        std::fs::write(dir.join(format!("{e}.launch.toml")), "threads = 256\n").unwrap();
        assert!(matches!(
            ov.scan(e, false, String::new),
            Some(Pending::Compile { .. })
        ));
    }
    // Narrow overrides must not bind the wide FC1.
    let pins = moe_pins("trellis_k2p5_pmul1x_f16", false)
        .pin("w", named("trellis_k4p5_pmul1x_f16").unwrap());
    let wide = low(&g, 1, &base.pinned(pins));
    let (actual, down) = ("dec_fc1_k4p5_gen_v3", "dec_down_s_k2_gen_v3");
    assert_eq!(plan_entries(&wide), [actual, down]);
    let narrow = "dec_fc1_k2_gen_v3";
    for (ext, data) in [("cu", "INVALID;"), ("launch.toml", "threads = 128")] {
        for key in [down, narrow] {
            std::fs::write(dir.join(format!("{key}.{ext}")), data).unwrap();
            assert!(ov.scan(key, false, String::new).is_some());
        }
        assert!(ov.scan(actual, false, String::new).is_none());
        for key in [down, narrow] {
            std::fs::remove_file(dir.join(format!("{key}.{ext}"))).unwrap();
        }
    }
}

#[test]
fn decode_fused_gu_cuda() {
    let cuda = sm120_platform();
    let g = dec_graph();
    for (form, tag) in [
        ("trellis_k2_mul1", "k2_mul1"),
        ("trellis_k3_mul1", "k3_mul1"),
        ("trellis_k4_mul1", "k4_mul1"),
        ("trellis_mix_mul1", "mul1"),
        ("trellis_k4p5_pmul1x_f16", "k4p5_pmul1x_f16"),
        ("trellis_k3_pmcgx", "k3_pmcgx"),
        ("trellis_mix_pmcgx", "pmcgx"),
        ("trellis_k4_pmul1x", "k4_pmul1x"),
        ("trellis_mix_pmul1x", "pmul1x"),
    ] {
        let mut dev = moe_dev(&cuda, Compute::Bf16, form, false);
        set_dec(
            &mut dev,
            &[
                ("fc1_split_k", 1),
                ("fused_gu_min_rows", 2),
                ("fused_gu_min_ctas", 0),
                ("fused_gu_books", 1),
                ("fc1_gu_min_blocks", 2),
            ],
        );
        let p2 = low(&g, 2, &dev);
        let gu_entry = format!("dec_fc1_gu_{tag}_v3");
        assert_eq!(
            plan_entries(&p2),
            [
                "ptr_group".to_string(),
                gu_entry.clone(),
                format!("dec_down_s_{tag}_v3"),
            ]
        );
        let wide = tag.starts_with("k4") || !tag.starts_with('k');
        let blk_def = if wide {
            "#define DEC_FC1_GU_WIDE_BLK 2"
        } else {
            "#define DEC_FC1_GU_BLK 2"
        };
        assert!(has_def(&p2, &gu_entry, blk_def), "{form} {blk_def}");
        assert_eq!(
            plan_entries(&low(&g, 1, &dev)),
            [format!("dec_fc1_{tag}_v3"), format!("dec_down_s_{tag}_v3")]
        );
    }
    // Default sm_120 knobs select dec_fc1_gu automatically once active CTAs saturate.
    let g_1x = moe_graph(
        moe_spec([288, 8, 4096, 2048], [true, true], None, true),
        None,
    );
    let d_1x = moe_dev(&cuda, Compute::Bf16, "trellis_mix_mul1", true);
    assert!(plan_entries(&low(&g_1x, 12, &d_1x)).contains(&"dec_fc1_mul1_v3"));
    assert!(plan_entries(&low(&g_1x, 16, &d_1x)).contains(&"dec_fc1_gu_mul1_v3"));
    let g_2x = moe_graph(
        moe_spec([288, 8, 4096, 1024], [true, true], None, true),
        None,
    );
    let d_2x = moe_dev(&cuda, Compute::Bf16, "trellis_k4_mul1", true);
    assert!(plan_entries(&low(&g_2x, 16, &d_2x)).contains(&"dec_fc1_k4_mul1_v3"));
    assert!(plan_entries(&low(&g_2x, 24, &d_2x)).contains(&"dec_fc1_gu_k4_mul1_v3"));
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0xF05E_D901);
    let live_spec = moe_spec([12, 4, 768, 256], [true, true], None, true);
    let g_live = moe_graph(live_spec, None);
    for form in [
        "trellis_mix_mul1",
        "trellis_k4_mul1",
        "trellis_k4p5_pmul1x_f16",
        "trellis_k3_pmcgx",
    ] {
        let fix = MoeFix::make(live_spec, form, 1, false, [0.5; 3], &mut rng);
        for rows in [1usize, 4, 8] {
            let routed = rows * 4;
            let batch = [
                fill_f32(vec![rows, 768], 0.5, &mut rng),
                Tensor::u32(
                    vec![rows, 4],
                    (0..routed).map(|i| ((i * 5 + rows) % 12) as u32).collect(),
                ),
                Tensor::f32(
                    vec![rows, 4],
                    (0..routed).map(|i| 0.1 + 0.05 * (i % 5) as f32).collect(),
                ),
            ];
            let expected = run(&g_live, &fix.ref_w, 0, &batch).unwrap()[0]
                .floats()
                .unwrap()
                .to_vec();
            let eval_cfg = |fused: u64, cmp: u64, fm: u64| {
                let mut dev = moe_dev(&platform, Compute::Bf16, form, true);
                let mut ks = vec![
                    ("fc1_split_k", 1),
                    ("compact_one", cmp),
                    ("fast_math", fm),
                    ("fused_gu_books", fused),
                ];
                if fused != 0 {
                    ks.push(("fused_gu_min_rows", 1));
                    ks.push(("fused_gu_min_ctas", 0));
                }
                set_dec(&mut dev, &ks);
                let plan = low(&g_live, rows as u64, &dev);
                let es = plan_entries(&plan);
                assert_eq!(
                    es.iter().any(|e| e.starts_with("dec_fc1_gu_")),
                    fused != 0,
                    "{form} rows={rows} fused={fused} es={es:?}"
                );
                let mut runner = open(plan, &settings).unwrap();
                fix.load_into(&mut *runner);
                first_out(&mut *runner, &batch)
            };
            let unfused = eval_cfg(0, 1, 0);
            let fused_c1 = eval_cfg(1, 1, 0);
            let fused_c0 = eval_cfg(1, 0, 0);
            let fused_fm = eval_cfg(1, 1, 1);
            assert!(
                cosine_f32(&fused_c1, &expected) >= 0.9998,
                "{form} rows={rows} fused vs ref: {}",
                cosine_f32(&fused_c1, &expected)
            );
            assert!(
                cosine_f32(&fused_c1, &unfused) >= 0.99995,
                "{form} rows={rows} fused vs unfused: {} max={}",
                cosine_f32(&fused_c1, &unfused),
                max_abs_diff(&fused_c1, &unfused)
            );
            assert!(
                max_abs_diff(&fused_c1, &fused_c0) <= 1e-5,
                "{form} rows={rows} compact_one mismatch"
            );
            assert!(
                cosine_f32(&fused_fm, &expected) >= 0.9998,
                "{form} rows={rows} fast_math vs ref: {}",
                cosine_f32(&fused_fm, &expected)
            );
        }
    }
}

#[test]
fn ling_sm121_dispatch() {
    use tessera_rule_cases::testing::trellis::{grid, low, moe_dev, moe_graph, moe_spec, sm120};
    let mut gb10 = sm120("NVIDIA GB10", 48, 273e9);
    gb10.arch = "sm_121".into();
    let dev = moe_dev(&gb10, tessera_lower::Compute::Bf16, "trellis_k4_mul1", true);
    let set = |d: &tessera_lower::Device, ks: &[(&str, u64)]| {
        let mut out = d.clone();
        for &(k, v) in ks {
            out.knobs.set(k, v).unwrap();
        }
        out
    };
    let uncap = set(
        &dev,
        &[
            ("picked_trellis_decode:sk_cap_rows", 0),
            ("picked_trellis_decode:fused_gu_min_rows", 64),
        ],
    );
    let ovr = set(&uncap, &[("picked_trellis_decode:fc1_split_k", 4)]);
    let tgt = set(&uncap, &[("picked_trellis_decode:fc1_sk_target", 384)]);
    let pmr = set(&dev, &[("picked_trellis:pre_min_rows", 4096)]);
    let ppe = set(&dev, &[("picked_trellis:pre_min_rows_per_expert", 8)]);
    let mpe = set(
        &dev,
        &[("picked_trellis_moe_prefill:min_rows_per_expert", 1)],
    );
    let has = |p: &tessera_lower::Plan, r| p.steps.iter().any(|s| s.rule == r);
    let (pf, dec) = ("picked_trellis_moe_prefill", "picked_trellis_decode");
    let fc1 = "picked_trellis_dec_fc1";
    for (ffn, want_sk) in [(384usize, [8usize, 3, 2, 1, 1]), (640, [5, 2, 1, 1, 1])] {
        let g = moe_graph(
            moe_spec([512, 8, 4096, ffn], [true, true], None, true),
            None,
        );
        let base = (ffn / 128) * 2;
        assert_eq!(grid(&low(&g, 1, &dev), fc1).1, base * 8);
        for (m, sk) in [1u64, 3, 8, 16, 32].into_iter().zip(want_sk) {
            let (pd, pu, pt) = (low(&g, m, &dev), low(&g, m, &uncap), low(&g, m, &tgt));
            assert!(
                has(&pd, dec)
                    && !has(&pd, pf)
                    && grid(&pu, fc1).1 >= base * 6
                    && grid(&pt, fc1).1 == base * sk
            );
        }
        assert_eq!(
            (
                grid(&low(&g, 16, &ovr), fc1).1,
                grid(&low(&g, 16, &uncap), fc1).1
            ),
            (base * 4, base * if ffn > 384 { 6 } else { 8 })
        );
        assert!([33u64, 40, 64, 127].into_iter().all(|m| {
            let p = low(&g, m, &dev);
            !has(&p, pf) && !has(&p, dec)
        }));
        let p128 = low(&g, 128, &dev);
        assert!(has(&p128, pf) && !has(&p128, dec) && p128.steps.iter().any(|s| s.kernel.name() == "picked_trellis_group" && s.kernel.sizes()[2] == 16));
        assert!(
            [&pmr, &ppe]
                .into_iter()
                .all(|d| !has(&low(&g, 128, d), pf) && has(&low(&g, 512, d), pf))
        );
        assert!(!has(&low(&g, 63, &mpe), pf) && has(&low(&g, 64, &mpe), pf));
    }
}
