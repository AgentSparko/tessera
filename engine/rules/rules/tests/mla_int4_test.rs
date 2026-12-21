//! Parity and dispatch tests for MXFP8 MLA v512 kernels.

use tessera_rules as _;

use tessera_graph::DimName::{Context, HeadDim, Heads, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, Mask, PathSeg, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM};
use tessera_lower::{Backend, Device, Pins, Source, View, lower};
use tessera_rule_cases::testing::cuda::cuda_sized;
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

fn mla_graph(heads: u64, context: u64, width: u64, sinks: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 2),
        Dim::bounded(Rows, 256),
        Dim::bounded(Context, context),
        Dim::fixed(Heads, heads),
        Dim::fixed(HeadDim, width),
    ]);
    let (ids, one) = (TensorType::new([Rows], DType::U32), DimExpr::Const(1));
    let kv_ty = TensorType::new(vec![Rows.into(), one.clone(), HeadDim.into()], DType::F32);
    let q_ty = TensorType::new([Rows, Heads, HeadDim], DType::F32);
    let p = |role, ty| Port { role, ty };
    let ins = [
        p(Role::Tokens, q_ty),
        p(Role::Tokens, kv_ty),
        p(Role::Slots, ids.clone()),
        p(Role::Positions, ids),
    ];
    let [q, kv, sl, pos] = m.entry(EntryKind::Step, ins);
    let kd = vec![Seqs.into(), Context.into(), one, HeadDim.into()];
    let k = kv.append(&m.kept(TensorType::new(kd, DType::F32)), [&sl, &pos]);
    let mut out = if sinks {
        let sw_p = [PathSeg::Field("sinks".into())];
        let s = m.weight(&sw_p, TensorType::new([Heads], DType::F32));
        m.attend_rows_sinks(Mask::Causal, 0.125, [&q, &k, &k], [&sl, &pos], None, &s)
    } else {
        m.attend_rows(Mask::Causal, 0.125, [&q, &k, &k], [&sl, &pos], None)
    };
    if width > 512 {
        out = out.slice(2, 0u64, 512u64);
    }
    m.finish([(Role::Logits, &out)])
}

fn entry(plan: &tessera_lower::Plan) -> Option<&'static str> {
    plan.steps.iter().find_map(|s| match s.kernel.source() {
        Source::Fixed { entry, .. } => entry.strip_prefix("tessera_mla_attend_"),
        _ => None,
    })
}

fn mla_ins(n: usize, h: usize, w: usize, qa: f32, ka: f32, rng: &mut Noise) -> [Tensor; 4] {
    let mut mk = |s: Vec<usize>, a| {
        let v: Vec<f32> = (0..s.iter().product()).map(|_| rng.draw() * a).collect();
        Tensor::f32(s, v)
    };
    let (sl, po) = (
        Tensor::u32(vec![n], vec![0; n]),
        Tensor::u32(vec![n], (0..n as u32).collect()),
    );
    [mk(vec![n, h, w], qa), mk(vec![n, 1, w], ka), sl, po]
}

fn plan_mla(
    g: &Graph,
    mut dev: Device,
    (ctx, rows, fl, fp8, sp): (u64, u64, &str, bool, usize),
) -> tessera_lower::Plan {
    let kv = [FP8_FORM, INT4_FORM][usize::from(fl.contains('i'))];
    let mut pins = Pins::default();
    if fl.contains('b') {
        pins = Pins {
            weights: F32_FORM,
            ..Pins::all(BF16_FORM)
        };
    }
    let rule = ["fast_mla_attend", "fast_mla_attend_64"][usize::from(fl.contains('w'))];
    dev = dev.pinned(pins.kept(kv));
    if fl.contains('w') {
        dev = dev.favoring(rule);
    }
    let ks = [
        (fl.contains('w'), "multirow_fp8_row_keys=0"),
        (fl.contains('m'), "multirow_i4_min_rows=16"),
        (fl.contains('m'), "multirow_i4_min_keys=64"),
        (fp8, "fp8_q=1"),
        (sp > 0, &format!("splits={sp}")),
    ];
    for (on, k) in ks {
        if on {
            dev.knobs.parse(&format!("{rule}:{k}")).unwrap();
        }
    }
    lower(g, 0, &[(Seqs, 1), (Context, ctx), (Rows, rows)], &dev).unwrap()
}

fn run_pair(r: &mut dyn Run, br: &mut dyn Run, ins: &[Tensor]) -> (Vec<f32>, Vec<f32>) {
    let vs: Vec<View> = ins.iter().map(Tensor::view).collect();
    let f = |o: Vec<Tensor>| o[0].floats().unwrap().to_vec();
    (f(r.run(&vs).unwrap()), f(br.run(&vs).unwrap()))
}

#[test]
fn mla_int4_dispatch() {
    let mut pre = cuda_sized("sm_90", "", 48, 273e9, Some(false));
    let (g, a) = (mla_graph(32, 192, 576, false), (192, 16, "i", true, 0));
    let chk = |g: &Graph, p, a| entry(&plan_mla(g, Device::default().on(p), a));
    assert_eq!(chk(&g, pre.clone(), a), Some("int4_v512"));
    pre.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    assert_eq!(chk(&g, pre.clone(), a), Some("int4_32_v512"));
    let mut gb = cuda_sized("sm_121", "", 48, 273e9, Some(false));
    gb.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    let g24 = mla_graph(24, 512, 576, false);
    assert_eq!(chk(&g24, gb.clone(), a), Some("int4_32_v512"));
    let got = chk(&g24, gb, (512, 64, "iw", true, 0));
    assert_eq!(got, Some("64_int4_v512"));
    let cs = [
        (576, false, "64_512_int4"),
        (576, true, "64_int4_v512"),
        (512, true, "64_nope_int4_v512"),
    ];
    for (w, f, want) in cs {
        let gw = mla_graph(64, 192, w, false);
        assert_eq!(chk(&gw, pre.clone(), (192, 16, "iw", f, 0)), Some(want));
    }
}

#[test]
fn mla_int4_parity() {
    let Some(set) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let g0 = mla_graph(16, 128, 576, false);
    let probe = plan_mla(&g0, Device::guess(&set), (128, 16, "i", false, 0));
    let plat = open(probe, &set).unwrap().platform();
    if plat.row.as_ref().and_then(|r| r.mxfp8_tile).is_none() {
        return;
    }
    let dev = Device::guess(&set).on(plat);
    let plan = |g: &Graph, a| plan_mla(g, dev.clone(), a);
    let mut rng = Noise(20261130);
    for rows in [1u64, 12] {
        let g = mla_graph(32, 192, 576, false);
        let p = plan(&g, (192, rows, "i", true, 0));
        assert_eq!(entry(&p), Some("32_512_int4"));
    }
    let mut chk = |h: u64, w: u64, r: u64, sp: usize, fl: &'static str, mx8: &str, base: &str| {
        let g = mla_graph(h, 192, w, fl.contains('s'));
        let p = plan(&g, (192, r, fl, true, sp));
        let bp = plan(&g, (192, r, fl, false, sp));
        assert_eq!((entry(&p), entry(&bp)), (Some(mx8), Some(base)));
        let (n, nh, nw) = (r as usize, h as usize, w as usize);
        let mut d = vec![0.25f32; nh];
        (d[0], d[1], d[2], d[3], d[nh - 1]) =
            (f32::NEG_INFINITY, -1.5, 2.0, 10.0, f32::NEG_INFINITY);
        let s = fl.contains('s').then(|| Tensor::f32(vec![nh], d));
        let wts = s.as_slice();
        let ins = mla_ins(n, nh, nw, 0.4, 0.4, &mut rng);
        let wf = run_kept(&g, wts, &mut Store::default(), 0, &ins).unwrap()[0]
            .floats()
            .unwrap()
            .to_vec();
        let (mut run, mut brun) = (open(p, &set).unwrap(), open(bp, &set).unwrap());
        for s in wts {
            run.load(0, s.view()).unwrap();
            brun.load(0, s.view()).unwrap();
        }
        let (gf, bf) = run_pair(run.as_mut(), brun.as_mut(), &ins);
        assert!(
            gf.iter().all(|v| v.is_finite())
                && cosine_f32(&gf, &wf) > 0.990
                && cosine_f32(&gf, &bf) > 0.999
                && max_abs_diff(&gf, &bf) < 0.03,
            "{mx8} {fl}"
        );
    };
    // Plain INT4 plus all MXFP8 v512 kernels with sinks.
    for fl in ["i", "is"] {
        chk(16, 576, 16, 1, fl, "int4_v512", "512_int4");
        chk(16, 576, 33, 2, fl, "int4_v512", "512_int4");
        chk(32, 576, 16, 1, fl, "int4_32_v512", "32_512_int4");
    }
    chk(24, 576, 33, 2, "isb", "int4_32_v512", "32_512_int4");
    chk(32, 576, 64, 2, "isb", "int4_32_v512", "32_512_int4");
    chk(16, 512, 16, 1, "is", "nope_int4_v512", "nope_int4");
    chk(32, 512, 33, 2, "is", "nope_int4_32_v512", "nope_int4");
    chk(32, 576, 33, 2, "fsb", "fp8_v512", "512_fp8");
    chk(32, 512, 16, 1, "fs", "nope_fp8_v512", "nope_fp8");
    chk(64, 576, 33, 2, "fws", "64_fp8_v512", "64_512_fp8");
    chk(32, 576, 128, 1, "fws", "64_fp8_v512", "64_512_fp8");
    chk(64, 512, 16, 1, "fws", "64_nope_fp8_v512", "64_nope_fp8");
    chk(64, 576, 33, 2, "iws", "64_int4_v512", "64_512_int4");
    chk(64, 576, 33, 1, "iwsb", "64_int4_v512", "64_512_int4");
    chk(64, 512, 16, 1, "iws", "64_nope_int4_v512", "64_nope_int4");
    chk(24, 576, 16, 1, "iwsbm", "64_int4_v512", "32_512_int4");
    chk(24, 576, 33, 2, "iwsm", "64_int4_v512", "32_512_int4");
    chk(16, 512, 16, 1, "iwsm", "64_nope_int4_v512", "nope_int4");
    // Check high-magnitude (1024) and tiny (1e-4) K/V range.
    for &(h, want) in &[(16u64, "int4_v512"), (32u64, "int4_32_v512")] {
        let g = mla_graph(h, 64, 576, false);
        let p = plan(&g, (64, 16, "i", true, 1));
        let bp = plan(&g, (64, 16, "i", false, 1));
        assert_eq!(entry(&p), Some(want));
        let (mut run, mut brun) = (open(p, &set).unwrap(), open(bp, &set).unwrap());
        let mut hi = mla_ins(16, h as usize, 576, 0.0, 0.0, &mut rng);
        let kv_hi = (0..16 * 576)
            .map(|i| ((i % 576) < 512) as u8 as f32 * 1024.0)
            .collect();
        hi[1] = Tensor::f32(vec![16, 1, 576], kv_hi);
        let (gh, bh) = run_pair(run.as_mut(), brun.as_mut(), &hi);
        assert!(max_abs_diff(&gh, &bh) / 1024.0 < 0.035);
        for &(ka, qa) in &[(1024.0f32, 0.4 / 1024.0), (1e-4f32, 0.4f32)] {
            let ins = mla_ins(16, h as usize, 576, qa, ka, &mut rng);
            let (go, bo) = run_pair(run.as_mut(), brun.as_mut(), &ins);
            assert!(cosine_f32(&go, &bo) > 0.999);
        }
    }
}
