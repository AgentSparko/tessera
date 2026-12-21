use tessera_cuda_linear as _;
use tessera_cuda_relu2 as _;
use tessera_cuda_rocm_trellis as _;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    DType, Dim, DimExpr, F16, Graph, NodeId, Numerics, Op, Parts, Row, Stage, TensorType,
};
use tessera_graph_passes::{MoeShard, shard_mode};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Cluster, Compute, Device, Pins, Plan, Site, Source, Weight, ZoneKind, lower};
use tessera_mem::trellis;
use tessera_rule_cases::testing::{
    cuda::cuda_asked, cuda::cuda_runner, cuda::opt_bf16_x, cuda::push_f32_weight, cuda::rule_steps,
    cuda::step_entry, cuda::step_text, cuda::without_prefix, grid, names,
};
use tessera_run::open;
use tessera_testkit::graphs::{linear, moe_routed, push_node, push_relu2};
use tessera_testkit::{Noise, cosine_f32, x_pair, x_pair_of};

fn plat(arch: &str, gb: usize) -> Platform {
    cuda_asked(arch, arch, gb, 251e9, arch.starts_with("sm_121"))
}

fn r2_graph(k: u64, h: u64, dn: bool) -> Graph {
    let mut g = linear(&[Dim::bounded(Rows, 4096)], k, h);
    let up = g.entries[0].outputs[0].node;
    let h_ty = g.nodes[up.0 as usize].ty.clone();
    let sq = push_relu2(&mut g, up, h_ty.clone());
    if dn {
        let x_ty = g.entries[0].inputs[0].ty.clone();
        let w = push_f32_weight(
            &mut g,
            &["down"],
            vec![x_ty.shape.0[1].clone(), h_ty.shape.0[1].clone()],
        );
        g.entries[0].outputs[0].node = push_node(&mut g, Op::Matmul, vec![sq, w], x_ty);
    } else {
        g.entries[0].outputs[0].node = sq;
    }
    g
}

fn ergo_graph(hid: u64, sffn: u64, ffn: u64) -> Graph {
    let mut g = moe_routed(&[Dim::bounded(Rows, 4096)], [8, 2, hid, ffn], true);
    let (h, routed, h_ty) = (
        NodeId(0),
        g.entries[0].outputs[0].node,
        g.nodes[0].ty.clone(),
    );
    let (r, hd, sd) = (
        h_ty.shape.0[0].clone(),
        h_ty.shape.0[1].clone(),
        DimExpr::Const(sffn),
    );
    let s_ty = TensorType::new(vec![r, sd.clone()], DType::F32);
    let w_su = push_f32_weight(&mut g, &["shared_up"], vec![sd.clone(), hd.clone()]);
    let w_sd = push_f32_weight(&mut g, &["shared_down"], vec![hd.clone(), sd]);
    let w_sn = push_f32_weight(&mut g, &["shared_norm"], vec![hd]);
    let sh_up = push_node(&mut g, Op::Matmul, vec![h, w_su], s_ty.clone());
    let sh_mid = push_relu2(&mut g, sh_up, s_ty);
    let sh_dn = push_node(&mut g, Op::Matmul, vec![sh_mid, w_sd], h_ty.clone());
    let norm = Op::Row(Row(vec![Stage::RmsNorm { eps: 1e-6 }]));
    let sh_n = push_node(&mut g, norm, vec![sh_dn, w_sn], h_ty.clone());
    for id in [sh_up, sh_dn, sh_n] {
        g.nodes[id.0 as usize].numerics = Some(Numerics::default());
    }
    let add = Op::Row(Row(vec![Stage::Add]));
    g.entries[0].outputs[0].node = push_node(&mut g, add, vec![routed, sh_n], h_ty);
    g
}

fn check_ergo(hid: u64, sffn: u64, ffn: u64, ms: &[u64], bfs: &[bool]) {
    let mul1 = named("trellis_k4_mul1_rot").unwrap();
    let (base, parts) = (ergo_graph(hid, sffn, ffn), Parts::even(4));
    let mesh = Device::default().on(plat("sm_121a", 96 * 1024));
    let mesh = mesh.zoned(Cluster::mesh(4, ZoneKind::Gpu));
    let mesh = mesh.ranked(vec![0, 1, 2, 3]).as_rank(0);
    for moe in [MoeShard::Tp, MoeShard::Ep] {
        let sh = shard_mode(&base, &parts, &|_, _, _, _| true, moe).unwrap();
        let sh = sh.graph.wired(DType::F32);
        for &bf in bfs {
            let g = opt_bf16_x(sh.clone(), bf);
            let mut pins = Pins::all(BF16_FORM)
                .pin("shared_up", mul1)
                .pin("shared_down", mul1);
            if bf {
                pins = pins.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM);
            }
            let dev_ex = mesh
                .clone()
                .pinned(pins.clone())
                .with_compute(Compute::Exact);
            for &m in ms {
                let p_ex = lower(&g, 0, &[(Rows, m)], &dev_ex).unwrap();
                assert!(
                    p_ex.steps.iter().all(|s| s.rule != "trellis_shared_relu2"),
                    "Compute::Exact must decline trellis_shared_relu2 (m={m})"
                );
            }
            let dev = mesh.clone().pinned(pins).with_compute(Compute::Bf16);
            for &m in ms {
                let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
                assert!(plan.steps.iter().any(|s| s.rule == "trellis_shared_relu2"));
                assert!(plan.steps.iter().all(|s| s.rule != "trellis_mma"));
                let ks = names(&plan);
                let (a, b) = if m < 32 {
                    ("trellis_sr2_up_rot", "trellis_sr2_dn_prerot")
                } else {
                    ("trellis_sr2_pre_up_rot", "trellis_sr2_pre_dn")
                };
                assert!(ks.iter().any(|k| k.starts_with(a)));
                assert!(ks.iter().any(|k| k.starts_with(b)));
            }
        }
    }
}

fn sr2_steps(g: &Graph, m: u64, dev: &Device) -> Vec<(String, String, usize, bool)> {
    let plan = lower(g, 0, &[(Rows, m)], dev).unwrap();
    let mut out = Vec::new();
    for s in &plan.steps {
        if let Source::Fixed { text, entry } = s.kernel.source()
            && s.rule == "trellis_shared_relu2"
            && entry.starts_with("dtr_sr2_")
        {
            let (n, t) = (s.kernel.needs(), text[Backend::Cuda].into());
            out.push((entry.into(), t, n.group_bytes, n.mxfp8_tile));
        }
    }
    out
}

#[test]
fn defs_and_needs() {
    let (mul1, sm121) = (
        named("trellis_k4_mul1_rot").unwrap(),
        plat("sm_121a", 96 * 1024),
    );
    for dn in [false, true] {
        let (g, p0) = (r2_graph(1024, 256, dn), Pins::all(mul1));
        let p1 = p0.clone().site(Site::Matmul, BF16_FORM);
        let p2 = p0.clone().activations(BF16_FORM);
        let p3 = p2.clone().outputs(BF16_FORM);
        for (pins, flags) in [
            (p0, [false; 3]),
            (p1, [true, false, false]),
            (p2.site(Site::Matmul, F32_FORM), [true, dn, false]),
            (p3, [true, dn, !dn]),
        ] {
            let d = Device::default()
                .on(sm121.clone())
                .pinned(pins)
                .with_compute(Compute::Bf16);
            let dev = d.favoring("trellis_shared_relu2");
            for m in [1u64, 64] {
                let s = &sr2_steps(&g, m, &dev)[0].1;
                let got = ["SR2_RELU_BF16 1", "SR2_SQ_BF16 1", "Y_BF16 1"].map(|k| s.contains(k));
                assert_eq!(got, flags, "dn={dn} m={m}");
            }
        }
    }
    let (g1, g2) = (r2_graph(128, 128, true), r2_graph(1024, 256, true));
    let d121 = Device::default()
        .on(sm121.clone())
        .pinned(Pins::all(mul1))
        .with_compute(Compute::Bf16);
    let g_gb10 = r2_graph(8192, 2048, true);
    for m in [1u64, 4, 5, 8] {
        let p_gb10 = lower(&g_gb10, 0, &[(Rows, m)], &d121).unwrap();
        let ks = rule_steps(&p_gb10, "trellis_shared_relu2");
        assert_eq!(ks.len(), 2, "expected fused up+dn for m={m}");
        assert_eq!(ks[0].launches()[0].args[9], tessera_lower::Arg::count(15));
        assert_eq!(ks[1].launches()[0].args[9], tessera_lower::Arg::count(4));
    }
    for (m, tag, uks, dtag, dks) in [
        (24u64, "t4rs", 3usize, "t4s", 2usize),
        (32, "t4rs", 3, "t4s", 2),
        (48, "t8rs", 3, "t8s", 2),
        (64, "t8rs", 3, "t8s", 2),
        (128, "t16rs", 3, "t16", 1),
        (256, "t16r", 1, "t16", 1),
    ] {
        let p = lower(&g_gb10, 0, &[(Rows, m)], &d121).unwrap();
        let ks = rule_steps(&p, "trellis_shared_relu2");
        let entry = step_entry(ks[1]);
        let l = &ks[1].launches()[0];
        let want = format!("dtr_sr2_pre_mul1_{tag}");
        let n = if uks > 1 { 11 } else { 8 };
        assert_eq!((ks.len(), entry, l.args.len()), (3, want.as_str(), n));
        if uks > 1 {
            assert_eq!(l.args[8], tessera_lower::Arg::count(uks), "m={m}");
        }
        let dentry = step_entry(ks[2]);
        let dl = &ks[2].launches()[0];
        let dwant = format!("dtr_sr2_pre_mul1_{dtag}");
        let dn = if dks > 1 { 11 } else { 8 };
        assert_eq!((dentry, dl.args.len()), (dwant.as_str(), dn), "dn m={m}");
        if dks > 1 {
            assert_eq!(dl.args[8], tessera_lower::Arg::count(dks), "dn m={m}");
        }
    }
    let g_up = r2_graph(8192, 2048, false);
    let d121_f = d121.clone().favoring("trellis_shared_relu2");
    for (knob, val, m, tag) in [
        ("trellis_pre_sk:splits", 1u64, 32u64, "t4"),
        ("trellis_turned:splits", 1, 32, "t4"),
        ("trellis_turned:min_blocks", 6, 32, "t4"),
        ("trellis_turned:t8_min_blocks", 4, 64, "t8"),
        ("trellis_turned:t16_min_blocks", 3, 128, "t16"),
    ] {
        for dn in [true, false] {
            let mut d = if dn { d121.clone() } else { d121_f.clone() };
            d.knobs.set(knob, val).unwrap();
            let p = lower(if dn { &g_gb10 } else { &g_up }, 0, &[(Rows, m)], &d).unwrap();
            let s = rule_steps(&p, "trellis_shared_relu2")[1];
            let want = format!("dtr_sr2_pre_mul1_{tag}{}", if dn { "r" } else { "u" });
            let got = (step_entry(s), s.launches()[0].args.len());
            assert_eq!(got, (want.as_str(), 8), "{knob} {dn}");
        }
    }
    let mut kd = d121_f.clone().on(plat("sm_121", 96 * 1024));
    let p = lower(&r2_graph(4096, 4096, true), 0, &[(Rows, 256)], &kd).unwrap();
    let ks = rule_steps(&p, "trellis_shared_relu2");
    let (e1, e2) = (step_entry(ks[1]), step_entry(ks[2]));
    assert_eq!((e1, e2), ("dtr_sr2_pre_mul1_t12r", "dtr_sr2_pre_mul1_t12"));
    let (gb, blk) = (ks[1].kernel.needs().group_bytes, grid(ks[1]).1);
    assert_eq!((gb, blk), (26_112, 3));
    kd.knobs.set("trellis_turned:prefill_tile", 96).unwrap();
    let p = lower(&r2_graph(1024, 1024, true), 0, &[(Rows, 128)], &kd).unwrap();
    let ks = rule_steps(&p, "trellis_shared_relu2");
    let want = ("dtr_sr2_pre_mul1_t12rs", "dtr_sr2_pre_mul1_t12s");
    assert_eq!((step_entry(ks[1]), step_entry(ks[2])), want);
    for s in [ks[1], ks[2]] {
        let l = &s.launches()[0];
        assert_eq!(l.args.len(), 11);
        assert_eq!(l.args[8], tessera_lower::Arg::count(3));
    }
    assert_eq!((grid(ks[1]).0, grid(ks[1]).1), (24, 2));
    kd.knobs.set("trellis_turned:min_blocks", 6).unwrap();
    let p = lower(&g_gb10, 0, &[(Rows, 512)], &kd).unwrap();
    let s = rule_steps(&p, "trellis_shared_relu2")[1];
    let got = (step_entry(s), grid(s).1, s.kernel.needs().group_bytes);
    assert_eq!(got, ("dtr_sr2_pre_mul1_t12r", 6, 26_112));
    let t = step_text(s);
    assert!(t.contains("#define SR2_ONLY_NT 12") && t.contains("#define SR2_PRE_T12_BLK 3"));
    // Up projection with base >= 48 (M=32, K=2048, N=8192) stays unsplit.
    for dn in [false, true] {
        let want = ["dtr_sr2_pre_mul1_t4u", "dtr_sr2_pre_mul1_t4r"][usize::from(dn)];
        let p = lower(&r2_graph(2048, 8192, dn), 0, &[(Rows, 32)], &d121_f).unwrap();
        let s = rule_steps(&p, "trellis_shared_relu2")[1];
        let entry = step_entry(s);
        assert_eq!((entry, s.launches()[0].args.len()), (want, 8), "up dn={dn}");
    }
    // Exact compute declines trellis_shared_relu2 across decode & prefill.
    let d121_ex = Device::default()
        .on(sm121.clone())
        .pinned(Pins::all(mul1))
        .with_compute(Compute::Exact);
    for m in [1u64, 64] {
        assert!(sr2_steps(&g2, m, &d121_ex).is_empty(), "Exact m={m}");
    }
    // Pre-Blackwell declines MXFP8 prefill (decode still runs).
    let d89 = Device::default()
        .on(plat("sm_89", 48 * 1024))
        .pinned(Pins::all(mul1))
        .with_compute(Compute::Bf16);
    assert!(!sr2_steps(&g2, 1, &d89).is_empty(), "sm_89 decode");
    assert!(sr2_steps(&g2, 64, &d89).is_empty(), "sm_89 prefill");
    for (g, m) in [
        (&g1, 1u64),
        (&g2, 1),
        (&g2, 16),
        (&g2, 32),
        (&g2, 64),
        (&g2, 200),
        (&g2, 256),
    ] {
        for (e, _src, smem, nmx) in sr2_steps(g, m, &d121) {
            let (pre, rot) = (
                e.starts_with("dtr_sr2_pre_"),
                e.ends_with('r') || e.ends_with("rs"),
            );
            let pre_s = match (e.contains("_t4"), e.contains("_t16"), rot) {
                (true, _, true) => 21_248,
                (true, _, false) => 16_896,
                (false, false, true) => 21_248,
                (false, false, false) => 17_408,
                (false, true, true) => 42_496,
                (false, true, false) => 34_816,
            };
            let dec_s = if e.starts_with("dtr_sr2_dn_mul1_t1") {
                8_192
            } else {
                16_416
            };
            let want = if pre { pre_s } else { dec_s };
            assert_eq!((smem, nmx), (want, pre), "m={m} {e}");
        }
    }
    for gpu in [plat("sm_120a", 96 * 1024), plat("sm_121a", 96 * 1024)] {
        for dn in [false, true] {
            for (m, bf) in [(1, false), (4, true), (32, false), (64, true), (192, true)] {
                parity_plans(&gpu, (512, 256), dn, m, bf);
            }
        }
    }
}

fn parity_plans(gpu: &Platform, (k, h): (u64, u64), dn: bool, m: u64, bf: bool) -> [Plan; 2] {
    let mul1 = named("trellis_k4_mul1_rot").unwrap();
    let (base, mut pins) = (r2_graph(k, h, dn), Pins::all(mul1));
    let g = opt_bf16_x(base, bf);
    if bf {
        pins = pins.activations(BF16_FORM).site(Site::Matmul, BF16_FORM);
        pins = pins.outputs(BF16_FORM);
    }
    let dev = Device::default()
        .on(gpu.clone())
        .pinned(pins)
        .with_compute(Compute::Bf16);
    let fav = dev.clone().favoring("trellis_shared_relu2");
    let plan = lower(&g, 0, &[(Rows, m)], &fav).unwrap();
    assert!(plan.steps.iter().any(|s| s.rule == "trellis_shared_relu2"));
    if m >= 17 {
        let pre_steps: Vec<_> = plan
            .steps
            .iter()
            .filter(|s| s.kernel.name().starts_with("trellis_sr2_pre_"))
            .collect();
        assert!(
            !pre_steps.is_empty(),
            "expected trellis_sr2_pre_* for m={m}"
        );
        for s in pre_steps {
            assert!(
                s.kernel.needs().mxfp8_tile,
                "prefill kernel {} must require mxfp8_tile",
                s.kernel.name()
            );
        }
    }
    let uplan = without_prefix(&g, m, &dev, "trellis_sr2_");
    assert!(uplan.steps.iter().all(|s| s.rule != "trellis_shared_relu2"));
    if m >= 17 {
        assert!(
            uplan
                .steps
                .iter()
                .any(|s| s.kernel.name().starts_with("trellis_prep")),
            "baseline for m={m} must keep trellis_prep (got {:?})",
            names(&uplan)
        );
        assert!(
            uplan
                .steps
                .iter()
                .any(|s| s.kernel.name().starts_with("trellis_turned_pf")),
            "baseline for m={m} must use trellis_turned_pf (got {:?})",
            names(&uplan)
        );
    }
    [plan, uplan]
}

fn make_mul1(k: usize, n: usize, side: u32, rng: &mut Noise) -> (Vec<u8>, Tensor) {
    let form = named("trellis_k4_mul1_rot").unwrap();
    let codes: Vec<_> = (0..n * k / 2).map(|_| rng.word() as u8).collect();
    let mut b = trellis::packed(k, n, side, &codes);
    b.extend((0..k + n).flat_map(|i| F16::from(0.75 + (i % 7) as f32 / 8.0).0.to_le_bytes()));
    (b.clone(), Tensor::f32(vec![n, k], form.unpack_all(&b)))
}

/// Up and, with `dn`, down weights: f32 and packed.
fn mul1_weights(k: usize, h: usize, dn: bool, rng: &mut Noise) -> (Vec<Tensor>, Vec<Weight>) {
    let mul1 = named("trellis_k4_mul1_rot").unwrap();
    let (b0, w0) = make_mul1(k, h, 0, rng);
    let (mut ws, mut pk) = (vec![w0], vec![Weight::Packed(mul1, b0)]);
    if dn {
        let (b1, w1) = make_mul1(h, k, 2, rng);
        ws.push(w1);
        pk.push(Weight::Packed(mul1, b1));
    }
    (ws, pk)
}

fn eval_packed(plan: Plan, set: &tessera_lower::Settings, pk: &[Weight], x: &Tensor) -> Tensor {
    let mut r = open(plan, set).unwrap();
    for (i, w) in pk.iter().enumerate() {
        r.load_weight(i as u32, w).unwrap();
    }
    r.run(&[x.view()]).unwrap().remove(0)
}

#[test]
fn source_entries() {
    let src = include_str!("../src/shared_relu2.cu");
    let want = "SR2_DEC_PAIR(dtr_sr2_up_mul1_t1, SR2_DEC_PAIR(dtr_sr2_r2_mul1_t1, \
                SR2_DEC_PAIR(dtr_sr2_dn_mul1_t1, SR2_PRE_SET(dtr_sr2_pre_mul1_t4, \
                SR2_PRE_SET(dtr_sr2_pre_mul1_t8, SR2_PRE_SET(dtr_sr2_pre_mul1_t16, \
                SR2_PRE_SET(dtr_sr2_pre_mul1_t12,";
    for sym in want.split_whitespace() {
        assert!(src.contains(sym), "missing {sym}");
    }
}

#[test]
fn ergo_shared_matches() {
    check_ergo(512, 512, 512, &[1, 4, 56, 256], &[false, true]);
    check_ergo(8192, 8192, 2048, &[1, 4, 56, 64, 192, 2048], &[true]);
}

#[test]
fn cuda_parity() {
    let Some((set, gpu)) = cuda_runner() else {
        return;
    };
    for (k, h, dn, cases) in [
        (512, 256, false, &[(1, false), (4, true)][..]),
        (512, 256, false, &[(64, false), (192, true)]),
        (1024, 512, false, &[(24, true), (48, false), (128, true)]),
        (512, 256, true, &[(1, false), (4, true)]),
        (512, 256, true, &[(32, false), (64, true)]),
        (
            1024,
            512,
            true,
            &[(24, true), (32, false), (48, true), (64, true), (128, true)],
        ),
    ] {
        let mut rng = Noise(0x5A2E_1024);
        for &(m, bf) in cases {
            if m >= 17 && gpu.mxfp8_tile().is_none() {
                continue;
            }
            let [plan, uplan] = parity_plans(&gpu, (k as u64, h as u64), dn, m, bf);
            let (ws, pk) = mul1_weights(k, h, dn, &mut rng);
            let (xr, xg) = x_pair(m as usize, k, bf, &mut rng);
            let ry = run(&r2_graph(k as u64, h as u64, dn), &ws, 0, &[xr])
                .unwrap()
                .remove(0);
            let got = eval_packed(plan, &set, &pk, &xg);
            let unf = eval_packed(uplan, &set, &pk, &xg);
            let (gf, uf) = (got.floats().unwrap(), unf.floats().unwrap());
            assert!(
                gf.iter().all(|v| v.is_finite()),
                "{dn} {m} {bf}: non-finite"
            );
            let (cu, cr) = (cosine_f32(gf, uf), cosine_f32(gf, ry.floats().unwrap()));
            let (u_min, r_min) = if m >= 17 {
                (0.995, 0.995)
            } else {
                (0.9999, 0.999)
            };
            assert!(cu >= u_min && cr >= r_min, "{dn} {m} {bf}: cu={cu} cr={cr}");
        }
    }
    if gpu.mxfp8_tile().is_some() {
        let pins = Pins::all(named("trellis_k4_mul1_rot").unwrap());
        let mut dev = Device::default().on(gpu.clone()).pinned(pins);
        dev = dev.with_compute(Compute::Bf16);
        dev = dev.favoring("trellis_shared_relu2");
        dev.knobs.set("trellis_turned:prefill_tile", 96).unwrap();
        for (dn, m) in [(false, 211u64), (false, 130), (true, 211), (true, 130)] {
            let plan = lower(&r2_graph(512, 256, dn), 0, &[(Rows, m)], &dev).unwrap();
            let ks = rule_steps(&plan, "trellis_shared_relu2");
            let want = ["dtr_sr2_pre_mul1_t12u", "dtr_sr2_pre_mul1_t12r"][usize::from(dn)];
            assert_eq!(step_entry(ks[1]), want);
            let dn_e = ks.get(2).map(|s| step_entry(s));
            assert_eq!(dn_e, dn.then_some("dtr_sr2_pre_mul1_t12"));
            let (ws, pk) = mul1_weights(512, 256, dn, &mut Noise(0x5A2E_1296));
            let (xr, xg) = x_pair(m as usize, 512, false, &mut Noise(0x5A2E_1297));
            let mut out = run(&r2_graph(512, 256, dn), &ws, 0, &[xr]).unwrap();
            let ry = out.remove(0);
            let got = eval_packed(plan, &set, &pk, &xg);
            let (gf, rf) = (got.floats().unwrap(), ry.floats().unwrap());
            let scale = rf.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let diffs = gf.iter().zip(rf);
            let err = diffs.fold(0.0f32, |a, (x, y)| a.max((x - y).abs()));
            assert!(gf.iter().all(|v| v.is_finite()) && cosine_f32(gf, rf) > 0.995);
            assert!(scale > 0.0 && err <= 0.1 * scale, "dn={dn} m={m} err={err}");
        }
    }
}

#[test]
fn cuda_range() {
    let Some((set, gpu)) = cuda_runner() else {
        return;
    };
    for dn in [false, true] {
        for scale in [8192.0, 2.0f32.powi(-32)] {
            let mut rng = Noise(0x7A2E_9001);
            let (ws, pk) = mul1_weights(512, 256, dn, &mut rng);
            // Exercises FP16 overflow (large) and underflow (tiny) scaling.
            for (m, bf) in [(1u64, false), (1, true), (16, true), (64, true)] {
                if m >= 17 && gpu.mxfp8_tile().is_none() {
                    continue;
                }
                let [plan, _] = parity_plans(&gpu, (512, 256), dn, m, bf);
                let elems = m as usize * 512;
                let x_vals: Vec<f32> = (0..elems)
                    .map(|i| scale * (1.0 + 0.125 * ((i % 5) as f32 - 2.0)))
                    .collect();
                let (xr, xg) = x_pair_of(vec![m as usize, 512], x_vals, bf);
                let ry = run(&r2_graph(512, 256, dn), &ws, 0, &[xr])
                    .unwrap()
                    .remove(0);
                let got = eval_packed(plan, &set, &pk, &xg);
                let (gf, rf) = (got.floats().unwrap(), ry.floats().unwrap());
                assert!(
                    gf.iter().all(|v| v.is_finite()),
                    "range({scale:e}) dn={dn} m={m} bf={bf}: non-finite"
                );
                let g_max = gf.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                let r_max = rf.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
                assert!(
                    g_max > 0.0 && r_max > 0.0,
                    "range({scale:e}) dn={dn} m={m}: collapsed to zero"
                );
                let ratio = g_max / r_max;
                let tol = if m >= 32 { 0.15 } else { 0.05 };
                assert!(
                    (ratio - 1.0).abs() < tol,
                    "range({scale:e}) dn={dn} m={m}: max ratio={ratio}"
                );
                let cr = cosine_f32(gf, rf);
                let r_min = if m >= 32 { 0.99 } else { 0.999 };
                assert!(cr >= r_min, "range({scale:e}) dn={dn} m={m}: cr={cr}");
            }
        }
    }
}

#[test]
fn sr2_evict_knob() {
    let g = r2_graph(1024, 256, true);
    let base = Device::default()
        .on(plat("sm_121a", 96 * 1024))
        .pinned(Pins::all(named("trellis_k4_mul1_rot").unwrap()))
        .with_compute(Compute::Bf16)
        .favoring("trellis_shared_relu2");
    let mut ov = base.clone();
    ov.knobs.set("trellis_shared_relu2:evict", 0).unwrap();
    let (s0, s1) = (sr2_steps(&g, 1, &base), sr2_steps(&g, 1, &ov));
    assert_eq!(s0.len(), 2);
    for ((_, t0, _, _), (_, t1, _, _)) in s0.iter().zip(&s1) {
        assert!(!t0.contains("#define SR2_EVICT 0") && t1.contains("#define SR2_EVICT 0"));
    }
    let key = |d| {
        lower(&g, 0, &[(Rows, 1)], d).unwrap().steps[0]
            .kernel
            .load_key()
    };
    assert_ne!(key(&base), key(&ov));
    let dyn_g = r2_graph(2048, 2048, true);
    let mut fix_g = dyn_g.clone();
    fix_g.dims.retain(|d| d.name != Rows);
    fix_g.entries[0].inputs[0].ty.shape.0[0] = 32.into();
    for n in &mut fix_g.nodes {
        if n.ty.shape.0[0] == Rows.into() {
            n.ty.shape.0[0] = 32.into();
        }
    }
    let (t4, t8) = (("dtr_sr2_pre_mul1_t4rs", 11), ("dtr_sr2_pre_mul1_t8r", 8));
    for (gr, dims) in [(&fix_g, &[][..]), (&dyn_g, &[(Rows, 32)][..])] {
        for (sfx, want) in [
            ("!", t4),
            ("", t8),
            (",rows=32..32,chip=sm_121a", t8),
            (",rows=16..16,chip=sm_121a", t4),
            (",rows=32..32,chip=sm_120a", t4),
        ] {
            let mut d = base.clone();
            if sfx != "!" {
                for k in ["trellis_turned:prefill_tile=64", "trellis_pre_sk:splits=1"] {
                    d.knobs.parse(&format!("{k}{sfx}")).unwrap();
                }
            }
            let st = &lower(gr, 0, dims, &d).unwrap().steps[1];
            let ok = matches!(st.kernel.source(), Source::Fixed { entry, .. } if entry == want.0);
            assert!(
                ok && st.rule == "trellis_shared_relu2" && st.launches()[0].args.len() == want.1
            );
        }
    }
}

#[test]
fn sr2_pmul1x_f16() {
    let f = named("trellis_k4_pmul1x_f16_rot").unwrap();
    let g = opt_bf16_x(r2_graph(256, 256, true), true);
    let mut base = Device::default()
        .on(plat("sm_121a", 96 * 1024))
        .pinned(
            Pins::all(f)
                .site(Site::Matmul, BF16_FORM)
                .outputs(BF16_FORM),
        )
        .with_compute(Compute::Bf16)
        .favoring("trellis_shared_relu2");
    assert!(sr2_steps(&g, 1, &base).is_empty());
    assert!(sr2_steps(&g, 64, &base).is_empty());
    base.knobs.set("trellis_turned:mx8_f16", 1).unwrap();
    assert!(sr2_steps(&g, 1, &base).is_empty());
    let pre = sr2_steps(&g, 64, &base);
    assert_eq!(pre.len(), 2);
    assert!(pre[0].1.contains("#define SR2_BOOK 3"));
    let Some((set, gpu)) = cuda_runner() else {
        return;
    };
    if gpu.mxfp8_tile().is_none() {
        return;
    }
    let mut rng = Noise(0x5A2E_2048);
    let make = |k: usize, n: usize, side: u32, r: &mut Noise| -> (Vec<u8>, Tensor) {
        let codes: Vec<_> = (0..n * k / 2).map(|_| r.word() as u8).collect();
        let mut b = trellis::packed(k, n, side, &codes);
        b.extend((0..k + n).flat_map(|i| F16::from(0.75 + (i % 7) as f32 / 8.0).0.to_le_bytes()));
        (b.clone(), Tensor::f32(vec![n, k], f.unpack_all(&b)))
    };
    let (b0, w0) = make(256, 256, 0, &mut rng);
    let (b1, w1) = make(256, 256, 2, &mut rng);
    let pk = [Weight::Packed(f, b0), Weight::Packed(f, b1)];
    let ws = [w0, w1];
    let mut dev = Device::default()
        .on(gpu.clone())
        .pinned(
            Pins::all(f)
                .site(Site::Matmul, BF16_FORM)
                .outputs(BF16_FORM),
        )
        .with_compute(Compute::Bf16)
        .favoring("trellis_shared_relu2");
    dev.knobs.set("trellis_turned:mx8_f16", 1).unwrap();
    for m in [32u64, 64, 128, 211, 130] {
        if m == 211 {
            dev.knobs.set("trellis_turned:prefill_tile", 96).unwrap();
        }
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let ks = rule_steps(&plan, "trellis_shared_relu2");
        assert!(plan.steps.iter().any(|s| s.rule == "trellis_shared_relu2"));
        assert!(!matches!(m, 211 | 130) || step_entry(ks[1]) == "dtr_sr2_pre_mul1_t12r");
        let (xr, xg) = x_pair(m as usize, 256, true, &mut rng);
        let ry = run(&r2_graph(256, 256, true), &ws, 0, &[xr])
            .unwrap()
            .remove(0);
        let got = eval_packed(plan, &set, &pk, &xg);
        let gf = got.floats().unwrap();
        let cos = cosine_f32(gf, ry.floats().unwrap());
        assert!(
            gf.iter().all(|v| v.is_finite()) && cos > 0.99,
            "pmul1x m={m} cos={cos}"
        );
    }
}
