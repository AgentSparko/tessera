//! Checks on crafted inputs, outside the JSON case format.
mod common;
use common::{
    assert_close, bf16_io, bits, cuda, exec, fixed_src, gb10_host, live_platform, live_runs,
};
use common::{shift_input, sig_gate, smlp, to_f32, tuned, typed};
use tessera_cuda_kernels as _;
use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Context, Rows};
use tessera_graph::{Bf16, Composite, DType, Graph, NodeId, Op, Region};
use tessera_interp::{Tensor, run};
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F16_FORM, F32_FORM, named};
use tessera_lower::module::bare_bounds;
use tessera_lower::{
    Compute, Device, Pins, Plan, Recipe, Scoped, Settings, Site, Source, knob_faults, lower,
};
use tessera_rocm_kernels as _;
use tessera_rule_cases::testing::names;
use tessera_testkit::graphs::{Bias, Gates, HcInject, HcPost, Route, hc_post, route};
use tessera_testkit::graphs::{GateDown, HcMix, HcPart, MlpPart, Narrow, NarrowEpi};
use tessera_testkit::graphs::{WideTopK, gate_down, hc_mix, narrow, wide_top_k};
use tessera_testkit::{Noise, max_abs_diff, x_pair_of};
fn spec(width: u64, top_k: u64, bf16: bool, bias: Bias, gates: Gates) -> Route {
    let max_rows = if gates == Gates::None { 64 } else { 2048 };
    Route {
        width,
        top_k,
        max_rows,
        bf16,
        bias,
        gates,
        scale: 1.0,
    }
}
fn device(settings: &Settings, bf16: bool, compute: Compute) -> Device {
    let pins = match bf16 {
        true => bf16_io(Pins::all(BF16_FORM)),
        false => Pins::default(),
    };
    Device::guess(settings).pinned(pins).with_compute(compute)
}
fn tensor(bf16: bool, shape: Vec<usize>, vals: &[f32]) -> Tensor {
    let dt = if bf16 { DType::Bf16 } else { DType::F32 };
    typed(shape, dt, vals.to_vec())
}
/// Runs `spec` on `scores` under `compute`. NaN matches NaN.
fn check(settings: &Settings, spec: &Route, compute: Compute, scores: &[f32], shift: usize) {
    let (g, dev) = (route(spec), device(settings, spec.bf16, compute));
    let rows = scores.len() / spec.width as usize;
    let (wide, input) = x_pair_of(vec![rows, spec.width as usize], scores.to_vec(), spec.bf16);
    let mut f32_spec = spec.clone();
    f32_spec.bf16 = false;
    let want = run(&route(&f32_spec), &[], 0, &[wide]).unwrap();
    let mut plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
    assert_eq!(plan.steps.len(), 1, "{spec:?}");
    if shift > 0 {
        shift_input(&mut plan, shift);
    }
    let got = exec(plan, &[], &[input], settings);
    let ids = got.len() - 1;
    let (gi, wi) = (got[ids].indices().unwrap(), want[ids].indices().unwrap());
    if ids == 0 {
        assert_eq!(gi, wi, "{spec:?}");
        return;
    }
    let tol = if spec.bf16 { 1e-2 } else { 1e-5 };
    let (gg, wg) = (to_f32(&got[0]), want[0].floats().unwrap());
    for i in 0..wg.len() {
        let (g, w) = (gg[i], wg[i]);
        assert!(g.is_nan() == w.is_nan(), "{spec:?} slot {i}: {g} vs {w}");
        let near = w.is_nan() || (g - w).abs() < tol;
        assert!(near, "{spec:?} slot {i}: {g} vs {w}");
        // A slot of zero weight may name any id.
        assert!(w == 0.0 || gi[i] == wi[i], "{spec:?} slot {i}");
    }
}
fn live() -> Vec<Settings> {
    let all = [Backend::Cuda, Backend::Rocm];
    all.into_iter().filter_map(live_runs).collect()
}
/// Preserves -0.0 sign and wide unit-sum order.
#[test]
fn negative_zero_gate() {
    let gdev = Device::guess(&Settings::default()).on(gb10_host());
    for (w, trips) in [(896u64, 20.0), (1280, 80.0)] {
        let g = route(&spec(w, 16, false, Bias::None, Gates::Sum));
        let st = &lower(&g, 0, &[(Rows, 1)], &gdev).unwrap().steps[0];
        let got = st.kernel.load(0).unwrap().trips;
        assert!(st.rule == "cuda_route" && st.kernel.needs().group_bytes == 3104 && got == trips);
    }
    for settings in live() {
        for bf16 in [false, true] {
            let s = spec(256, 2, bf16, Bias::None, Gates::Sum);
            let mut sc = vec![-1.0f32; 256];
            (sc[0], sc[1]) = (1.0, -0.0);
            let dev = device(&settings, bf16, Compute::Exact);
            let plan = lower(&route(&s), 0, &[(Rows, 1)], &dev).unwrap();
            let got = to_f32(&exec(plan, &[], &[tensor(bf16, vec![1, 256], &sc)], &settings)[0]);
            assert_eq!(bits(&got[..2]), [0x3f80_0000, 0x8000_0000]);
        }
        let mut sc = vec![-33_554_432.0f32; 896];
        (sc[0], sc[1], sc[2]) = (16_777_216.0, 1.0, -16_777_214.0);
        let s = spec(896, 3, false, Bias::None, Gates::Sum);
        check(&settings, &s, Compute::Exact, &sc, 0);
    }
}
/// A bf16 bias add rounds a near tie down.
#[test]
fn bf16_bias_tie() {
    for settings in live() {
        for w in [128usize, 512, 576, 896, 1280] {
            let mut sc = vec![0.25f32; w];
            (sc[0], sc[1]) = (1.0, 1.0);
            let mut bv = vec![0.0f32; w];
            bv[1] = 1.0 / 512.0;
            let s = spec(w as u64, 1, true, Bias::Input, Gates::Sum);
            let dev = device(&settings, true, Compute::Exact);
            let plan = lower(&route(&s), 0, &[(Rows, 1)], &dev).unwrap();
            let ins = [tensor(true, vec![1, w], &sc), tensor(true, vec![w], &bv)];
            assert_eq!(exec(plan, &[], &ins, &settings)[1].indices().unwrap(), &[0]);
        }
    }
}
/// Rows with -inf, NaN, inf and signed zeros.
#[test]
fn special_rows() {
    for settings in live() {
        let f32w = [128, 512, 576, 896, 1280].map(|w| (w, false));
        for (w, bf16) in f32w.into_iter().chain([(896, true), (512, true)]) {
            let mut sc = vec![-8.0f32; 6 * w];
            (sc[3], sc[5]) = (0.0, 1.0);
            sc[w..2 * w].fill(f32::NEG_INFINITY);
            sc[w + 3] = 0.0;
            sc[2 * w..3 * w].fill(f32::NEG_INFINITY);
            sc[2 * w + 3] = -5.0;
            (sc[3 * w], sc[3 * w + 1], sc[3 * w + 7]) = (0.0, 0.0, f32::NAN);
            (sc[4 * w], sc[4 * w + 6]) = (0.0, f32::INFINITY);
            sc[5 * w..6 * w].fill(f32::NEG_INFINITY);
            let picked = spec(w as u64, 2, bf16, Bias::None, Gates::Picked);
            check(&settings, &picked, Compute::Exact, &sc, 0);
            let mut sc: Vec<f32> = (0..4 * w)
                .map(|i| ((i * 37 % 101) as f32) / 25.0 - 2.0)
                .collect();
            (sc[0], sc[3], sc[2 * w + 7]) = (1.5, 1.5, f32::NAN);
            sc[w..2 * w].fill(f32::NEG_INFINITY);
            (sc[w + 2], sc[w + 9], sc[w + 17]) = (-0.0, 0.0, -2.0);
            sc[3 * w..4 * w].fill(f32::NEG_INFINITY);
            let soft = spec(w as u64, 8, bf16, Bias::None, Gates::Softmax);
            check(&settings, &soft, Compute::Bf16, &sc, 0);
        }
    }
}
/// A bf16 view two bytes past its buffer start.
#[test]
fn misaligned_bf16() {
    for settings in live() {
        let sc: Vec<f32> = (0..4 * 512)
            .map(|i| ((i * 37 % 101) as f32) / 50.0 - 1.0)
            .collect();
        for gates in [Gates::None, Gates::Sum] {
            let s = spec(512, 10, true, Bias::None, gates);
            check(&settings, &s, Compute::Exact, &sc, 2);
        }
    }
}
/// Gate-down checks on overflow, cancellation and leakage.
mod gate_down {
    use super::*;
    const RULE: &str = "cuda_gate_down_mxfp8";
    fn graph(widths: [u64; 2], rank: u64) -> Graph {
        gate_down(&GateDown {
            widths,
            rank,
            slots: 0,
            slot: 0,
            max_rows: 4096,
        })
    }
    fn pins() -> Pins {
        Pins::all(named("mxfp8").expect("mxfp8 form"))
    }
    fn live() -> Option<(Settings, Device)> {
        let mx = |d: Device| d.pinned(pins()).with_compute(Compute::Bf16);
        let g = graph([256, 256], 64);
        let probe = |s: &Settings| lower(&g, 0, &[(Rows, 8)], &mx(Device::guess(s))).unwrap();
        let (settings, platform) = live_platform(probe)?;
        platform.mxfp8_tile()?;
        let dev = mx(Device::guess(&settings).on(platform));
        Some((settings, dev))
    }
    /// An mxfp8 weight of `shape`, zero outside `set`.
    fn sparse(shape: [usize; 2], set: &[(usize, f32)]) -> Tensor {
        let mut raw = vec![0.0f32; shape[0] * shape[1]];
        set.iter().for_each(|&(at, val)| raw[at] = val);
        let mx = named("mxfp8").expect("mxfp8 form");
        Tensor::f32(shape.to_vec(), mx.roundtrip(&raw))
    }
    fn fused(plan: &Plan) -> bool {
        plan.steps.iter().any(|s| s.kernel.name() == RULE)
    }
    fn out(plan: Plan, w: &Tensor, ins: &[Tensor], settings: &Settings) -> Vec<f32> {
        to_f32(&exec(plan, std::slice::from_ref(w), ins, settings)[0])
    }
    fn row(rows: usize, width: usize, val: f32) -> Tensor {
        Tensor::f32(vec![rows, width], vec![val; rows * width])
    }
    fn rel(g: f32, w: f32) -> f32 {
        (g - w).abs() / w.abs().max(1.0)
    }
    /// Huge weights and inputs stay finite. Overflowing squares give zero.
    #[test]
    fn extreme_values() {
        let Some((s, dev)) = live() else { return };
        let g = graph([128, 128], 16);
        let half = |val: f32| {
            let set: Vec<_> = (0..16 * 256)
                .filter(|i| i % 256 < 128)
                .map(|i| (i, val))
                .collect();
            sparse([16, 256], &set)
        };
        let (a, b) = (row(1, 128, 4096.0), row(1, 128, 0.0));
        let w = half(2.0f32.powi(110));
        let want = run(&g, std::slice::from_ref(&w), 0, &[a.clone(), b.clone()]).unwrap();
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert!(fused(&plan));
        let got = out(plan.clone(), &w, &[a, b.clone()], &s);
        assert_close(&got, want[0].floats().unwrap(), 1e-4, "extreme");
        let a = row(1, 128, 2.0f32.powi(70));
        let got = out(plan, &half(1.0), &[a, b], &s);
        assert!(got.iter().all(|&g| g == 0.0));
    }
    /// An extreme row or column leaves others bit-exact.
    #[test]
    fn no_leakage() {
        let Some((s, dev)) = live() else { return };
        let g = graph([256, 256], 64);
        let big = 2.0f32.powi(20);
        let w_row = sparse([64, 512], &[(0, big), (1, -big)]);
        let mut cols = Vec::new();
        (1..64).for_each(|col| cols.extend([(col * 512, big), (col * 512 + 1, -big)]));
        let w_ord = sparse([64, 512], &cols);
        cols.push((0, 2.0f32.powi(110)));
        let w_mix = sparse([64, 512], &cols);
        for rows in [2usize, 16, 128] {
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            assert!(fused(&plan));
            let mut a = vec![1.0f32; rows * 256];
            a[1] = 1.0 + 1.0 / 32.0;
            let zero = row(rows, 256, 0.0);
            let oz = [Tensor::f32(vec![rows, 256], a.clone()), zero.clone()];
            a[256..512].fill(2.0f32.powi(44));
            let mixed = Tensor::f32(vec![rows, 256], a);
            let base = out(plan.clone(), &w_row, &oz, &s);
            let got = out(plan.clone(), &w_row, &[mixed, zero.clone()], &s);
            for c in 0..64 {
                assert_eq!(base[c].to_bits(), got[c].to_bits(), "rows={rows} col={c}");
                assert_eq!(got[64 + c], 0.0, "rows={rows} col={c}");
            }
            if rows <= 8 {
                let want = run(&g, std::slice::from_ref(&w_row), 0, &oz).unwrap();
                assert!(rel(base[0], want[0].floats().unwrap()[0]) < 1e-4);
            }
            let mut tree = vec![2.0f32.powi(50); rows * 256];
            (0..rows).for_each(|r| tree[r * 256] = 2.0f32.powi(64).next_down());
            let tree = Tensor::f32(vec![rows, 256], tree);
            let w_one = sparse([64, 512], &[(0, 1.0)]);
            let got = out(plan.clone(), &w_one, &[tree, zero], &s);
            assert!((0..rows).all(|r| got[r * 64] == 0.0), "rows={rows}");
            let base = out(plan.clone(), &w_ord, &oz, &s);
            let got = out(plan, &w_mix, &oz, &s);
            let want = run(&g, std::slice::from_ref(&w_mix), 0, &oz).unwrap();
            let want = want[0].floats().unwrap();
            for r in 0..rows {
                let at = r * 64;
                assert!(got[at].is_finite() && rel(got[at], want[at]) < 1e-4);
                for c in at + 1..at + 64 {
                    assert_eq!(base[c].to_bits(), got[c].to_bits(), "rows={rows} at={c}");
                }
            }
        }
    }
    /// Outputs of `dev`'s plan and of the unfused plan.
    fn with_parent(g: &Graph, dev: &Device, w: &Tensor, ins: &[Tensor; 2]) -> [Vec<f32>; 2] {
        let (settings, _) = live().expect("a live device");
        let rows = [(Rows, ins[0].shape[0] as u64)];
        let plan = lower(g, 0, &rows, dev).unwrap();
        let parent = lower(g, 0, &rows, &dev.clone().without(RULE)).unwrap();
        assert!(!fused(&parent));
        [out(plan, w, ins, &settings), out(parent, w, ins, &settings)]
    }
    /// A declined plan matches its parent and `first` exactly.
    fn declines(g: &Graph, dev: &Device, w: &Tensor, ins: &[Tensor; 2], first: f32) {
        let rows = [(Rows, ins[0].shape[0] as u64)];
        assert!(!fused(&lower(g, 0, &rows, dev).unwrap()));
        let [got, want] = with_parent(g, dev, w, ins);
        assert_eq!(got[0].to_bits(), want[0].to_bits());
        assert!((got[0] - first).abs() < 1e-4, "{} vs {first}", got[0]);
    }
    /// Rows of one huge lane and many large lanes.
    fn overflow_rows(rows: usize, width: usize, lanes: &[usize]) -> Tensor {
        let mut a = vec![0.0f32; rows * width];
        a[0] = 2.0f32.powi(64).next_down();
        lanes.iter().for_each(|&l| a[l] = 1.25 * 2.0f32.powi(51));
        Tensor::f32(vec![rows, width], a)
    }
    /// Fused and declined plans match the unfused plan.
    #[test]
    fn parent_parity() {
        let Some((_, dev)) = live() else { return };
        let mut a = vec![0.0f32; 16 * 256];
        (0..16).for_each(|r| (a[r * 256], a[r * 256 + 1]) = (1.0, 1.0 + 1.0 / 32.0));
        let ins = [Tensor::f32(vec![16, 256], a), row(16, 384, 0.0)];
        let w = sparse([64, 640], &[(0, 1.0), (1, -1.0)]);
        let unequal = graph([256, 384], 64);
        assert!(fused(&lower(&unequal, 0, &[(Rows, 16)], &dev).unwrap()));
        let [got, want] = with_parent(&unequal, &dev, &w, &ins);
        for r in 0..16 {
            let (g, w) = (got[r * 64], want[r * 64]);
            assert!((g - w).abs() < 1e-4 && g.abs() > 0.1, "r={r}: {g:e} {w:e}");
        }
        let wide = graph([2304, 2304], 64);
        let lanes: Vec<usize> = (1..18).map(|j| 128 * j).collect();
        let ins = [overflow_rows(1, 2304, &lanes), row(1, 2304, 0.0)];
        let w = sparse([64, 4608], &[(0, 1.0)]);
        let warps1 = tuned(&dev, &["pair_rms_concat:warps=1"]);
        let barred = dev.clone().without("pair_lane_rms");
        let barred = barred.without("pair_block_rms");
        let site = barred.clone().pinned(pins().site(Site::Norm, BF16_FORM));
        let narrow = graph([512, 512], 64);
        let lanes: Vec<usize> = [1usize, 2, 4, 8, 16].iter().map(|l| 128 + 4 * l).collect();
        let ins9 = [overflow_rows(9, 512, &lanes), row(9, 512, 0.0)];
        let w9 = sparse([64, 1024], &[(0, 1.0)]);
        let mut a = vec![1.0f32; 512];
        a[1] = 1.0 + 2.0f32.powi(-10);
        let ins1 = [Tensor::f32(vec![1, 512], a), row(1, 512, 0.0)];
        let w1 = sparse([64, 1024], &[(0, 1024.0), (1, -1024.0)]);
        assert!(fused(&lower(&wide, 0, &[(Rows, 1)], &dev).unwrap()));
        let [got, want] = with_parent(&wide, &dev, &w, &ins);
        assert_eq!((got[0].to_bits(), got[0]), (want[0].to_bits(), 0.0));
        declines(&wide, &warps1, &w, &ins, 48.0);
        declines(&narrow, &barred, &w9, &ins9, 0.0);
        declines(&narrow, &site, &w1, &ins1, 0.0);
    }
}
/// `g` with its matmul `which` in a layer region.
fn scoped(mut g: Graph, which: usize) -> Graph {
    let mut mats = Vec::new();
    for (i, n) in g.nodes.iter().enumerate() {
        if n.op == Op::Matmul {
            mats.push(i);
        }
    }
    let at = mats[which];
    let id = NodeId(at as u32);
    g.regions.push(Region {
        kind: Composite::Layer,
        start: id,
        end: NodeId(id.0 + 1),
        inputs: g.nodes[at].args.clone(),
        outputs: vec![id],
        named: None,
    });
    g
}
/// Exact compute on one matmul rejects its rule.
#[test]
fn hc_mix_exact_rejects() {
    let recipe = Recipe {
        pins: Pins::all(BF16_FORM),
        compute: Compute::Bf16,
        scoped: vec![Scoped {
            at: "layer.0".into(),
            compute: Some(Compute::Exact),
            ..Scoped::default()
        }],
        ..Recipe::default()
    };
    let dev = Device::guess(&Settings::default())
        .on(gb10_host())
        .with(&recipe);
    let pre = hc_mix(&HcMix {
        part: HcPart::Pre,
        hidden: 2560,
        rank: 320,
        inject: 4,
        batch: 0,
        bf16_down: false,
        bf16_hn: false,
        bf16_weights: true,
        max_rows: 2048,
        inject_first: false,
    });
    let inject = "cuda_hc_down_inject";
    for (which, rule) in [inject, inject, "cuda_hc_up_mix"].into_iter().enumerate() {
        let plan = lower(&scoped(pre.clone(), which), 0, &[(Rows, 2048)], &dev).unwrap();
        assert!(plan.steps.iter().all(|s| s.rule != rule), "matmul {which}");
    }
}
type TopCase<'a> = (usize, usize, u64, &'a [&'a str], &'a str);
/// Values on a 1/8 grid tie at the threshold.
#[test]
fn top_k_ties() {
    let Some(s) = cuda() else { return };
    let mut rng = Noise(4099);
    let rk = |w| ["fast_top_k:splits=1", "fast_top_k:min_row_rows=1", w];
    let kw = rk("fast_top_k:row_wide_min_width=16384");
    let kf = rk("fast_top_k:row_full_min_width=49152");
    let cases: &[TopCase<'_>] = &[
        (1, 65_536, 2048, &[], "fast_top_k"),
        (256, 16_384, 256, &[], ""),
        (256, 16_384, 256, &["fast_top_k:splits=4"], "fast_top_k"),
        (16, 16_385, 2048, &[], "fast_top_k"),
        (16, 32_768, 2048, &[], "fast_top_k"),
        (16, 32_768, 2048, &kw, "fast_top_k_row_wide"),
        (16, 65_536, 2048, &kf, "fast_top_k_row_full"),
    ];
    let pins = [Pins::default(), bf16_io(Pins::all(BF16_FORM))];
    for bf16 in [false, true] {
        let dev = Device::guess(&s).pinned(pins[usize::from(bf16)].clone());
        for &c in cases {
            run_topk(&s, &dev, &mut rng, c, Backend::Cuda, bf16);
        }
    }
}
/// Narrow matmul on exact, extreme and rounding inputs.
mod narrow {
    use super::*;
    fn spec(epi: NarrowEpi) -> Narrow {
        Narrow {
            k: 64,
            n: 4,
            epi,
            prep: false,
            batch: 0,
            keep_product: false,
            max_rows: 4096,
        }
    }
    fn plan(g: &tessera_graph::Graph, rows: usize, pins: Pins, s: &Settings) -> Plan {
        let plan = lower(g, 0, &[(Rows, rows as u64)], &Device::guess(s).pinned(pins)).unwrap();
        assert!(names(&plan).contains(&"cuda_mm_bf16_narrow"));
        plan
    }
    fn bf16(v: f32) -> f32 {
        f32::from(Bf16::from(v))
    }
    /// Fp32 range stays bit-exact. Huge inputs avoid NaN.
    #[test]
    fn exact_range() {
        let Some(s) = cuda() else { return };
        let g = narrow(&spec(NarrowEpi::Plain));
        for rows in [4usize, 64] {
            let mut x = vec![0.0f32; rows * 64];
            for r in 0..rows {
                x[r * 64..r * 64 + 4].copy_from_slice(&[131072.0, 2.0f32.powi(-25), 1.0e38, -1.0]);
            }
            let mut w = vec![0.0f32; 4 * 64];
            [0, 1, 65, 128, 131, 194]
                .into_iter()
                .for_each(|i| w[i] = 1.0);
            let (x, w) = (Tensor::f32(vec![rows, 64], x), Tensor::f32(vec![4, 64], w));
            let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
            let got = exec(plan(&g, rows, Pins::all(BF16_FORM), &s), &[w], &[x], &s);
            let [g, w] = [&got[0], &want[0]].map(|t| bits(t.floats().unwrap()));
            assert_eq!(g, w, "rows={rows}");
        }
        use NarrowEpi::{HcInject, Relu, Sigmoid, Silu, Tanh};
        for epi in [HcInject, Sigmoid, Silu, Tanh, Relu] {
            let g = narrow(&spec(epi));
            let (mut x, mut w) = (vec![0.0f32; 4 * 64], vec![0.0f32; 4 * 64]);
            for i in 0..4 {
                x[i * 64] = if i % 2 == 0 { 1.0e38 } else { -1.0e38 };
                w[i * 64] = 1.0;
            }
            let (ins, ws) = ([Tensor::f32(vec![4, 64], x)], [Tensor::f32(vec![4, 64], w)]);
            let got = exec(plan(&g, 4, Pins::all(BF16_FORM), &s), &ws, &ins, &s);
            assert!(to_f32(&got[0]).iter().all(|v| !v.is_nan()), "{epi:?}");
        }
    }
    /// Bf16 activations round at each stage boundary.
    #[test]
    fn bf16_rounding() {
        let Some(s) = cuda() else { return };
        let g = narrow(&spec(NarrowEpi::HcInject));
        let pins = Pins::all(BF16_FORM).activations(BF16_FORM);
        for rows in [4usize, 40] {
            let x: Vec<f32> = (0..rows * 64)
                .map(|i| (((i / 64) * 7 + (i % 64) * 3) as f32 * 0.017).sin())
                .collect();
            let w: Vec<f32> = (0..4 * 64)
                .map(|i| bf16((((i / 64) * 13 + (i % 64) * 5) as f32 * 0.031).cos() * 0.25))
                .collect();
            let mut want = vec![0.0f32; rows * 4];
            for r in 0..rows {
                for c in 0..4 {
                    let mut acc = 0.0f32;
                    for k in 0..64 {
                        acc = w[c * 64 + k].mul_add(x[r * 64 + k], acc);
                    }
                    let t = bf16(0.25 * bf16(acc));
                    want[r * 4 + c] = 2.0 * bf16(1.0 / (1.0 + (-t).exp()));
                }
            }
            let ins = [Tensor::f32(vec![rows, 64], x)];
            let ws = [Tensor::f32(vec![4, 64], w)];
            let got = exec(plan(&g, rows, pins.clone(), &s), &ws, &ins, &s);
            let got = got[0].floats().unwrap();
            let off = max_abs_diff(got, &want);
            assert!(off <= 1e-6, "rows={rows} off={off:e}");
        }
    }
}
/// A huge input times a block scale stays finite.
#[test]
fn smlp_finite_range() {
    let Some(s) = cuda() else { return };
    for (form, x_bits, w) in [
        ("mxfp8", 0x7c00_0000u32, 1.0f32),
        ("int4_g32", 0x7e80_0000, 0.5),
    ] {
        let form = named(form).expect("a weight form");
        let dev = Device::guess(&s).pinned(Pins::all(form));
        use MlpPart::{Down, Swiglu};
        for (part, residual) in [(Swiglu, false), (Down, false), (Down, true)] {
            let g = smlp(part, 32, 2, residual);
            let mut x = vec![0.0f32; 32];
            let one = if part == Swiglu { 1.0 } else { 0.0 };
            (x[0], x[1]) = (f32::from_bits(x_bits), one);
            let mut ins = vec![Tensor::f32(vec![1, 32], x)];
            let mut ws = Vec::new();
            if part == MlpPart::Swiglu {
                let (mut wg, mut wu) = (vec![0.0f32; 64], vec![0.0f32; 64]);
                (wg[0], wg[33], wu[1], wu[32]) = (w, 1.0, 1.0, w);
                ws.extend([wg, wu]);
            } else {
                let mut wd = vec![0.0f32; 64];
                (wd[0], wd[32]) = (w, -w);
                ws.push(wd);
                ins.push(Tensor::f32(vec![1, 1], vec![1.0]));
                if residual {
                    ins.push(Tensor::f32(vec![1, 2], vec![0.0, 0.0]));
                }
            }
            let ws: Vec<Tensor> = ws
                .iter()
                .map(|v| Tensor::f32(vec![2, 32], form.roundtrip(v)))
                .collect();
            let want = run(&g, &ws, 0, &ins).unwrap();
            let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
            assert_eq!(plan.steps.len(), 1, "{part:?}");
            let got = exec(plan, &ws, &ins, &s);
            let (gf, wf) = (got[0].floats().unwrap(), want[0].floats().unwrap());
            assert_close(gf, wf, 1e-5, &format!("{part:?}"));
        }
    }
}
/// Norm gate rounding and range on crafted values.
mod norm_gate {
    use super::*;
    const PROBES: [u32; 8] = [
        0x3f80_8000,
        0x3f81_8000,
        0xbf80_8000,
        0xbf81_8000,
        0x7f7f_0000,
        0x7f7f_c000,
        0xff7f_c000,
        0,
    ];
    /// One row through a norm gate of weight `w`.
    fn go(s: &Settings, pins: Pins, eps: f32, ins: [Vec<f32>; 3]) -> Vec<f32> {
        let [w, x, z] = ins;
        let width = w.len();
        let g = sig_gate(1, width as u64, eps, 2048);
        let plan = lower(&g, 0, &[(Rows, 1)], &Device::guess(s).pinned(pins)).unwrap();
        assert_eq!(plan.steps.len(), 1);
        let row = |v| Tensor::f32(vec![1, 1, width], v);
        let got = exec(plan, &[Tensor::f32(vec![width], w)], &[row(x), row(z)], s);
        got[0].view().to_f32().unwrap()
    }
    /// Bf16 outputs round half to even and saturate.
    #[test]
    fn bf16_rounding() {
        let Some(s) = cuda() else { return };
        let pins = bf16_io(Pins::default()).pin("norm", F32_FORM);
        let w: Vec<f32> = (0..128).map(|i| f32::from_bits(PROBES[i % 8])).collect();
        let got = go(&s, pins, 0.0, [w.clone(), vec![1.0; 128], vec![100.0; 128]]);
        for (g, w) in got.iter().zip(&w) {
            assert_eq!(g.to_bits(), u32::from(Bf16::from(*w).0) << 16);
        }
    }
    /// Huge, tiny, NaN and inf rows follow the norm.
    #[test]
    fn extreme_rows() {
        let Some(s) = cuda() else { return };
        let pins = Pins::default().pin("norm", F32_FORM);
        for wl in [128usize, 256] {
            let (z, one) = (vec![0.0; wl], vec![1.0; wl]);
            for (scale, eps) in [(1e20, 1e-6), (3e38, 1e-6), (1e-22, 0.0), (1e-20, 0.0)] {
                let got = go(
                    &s,
                    pins.clone(),
                    eps,
                    [one.clone(), vec![scale; wl], z.clone()],
                );
                assert!(got.iter().all(|v| v.is_finite() && (v - 0.5).abs() < 1e-5));
            }
            let got = go(
                &s,
                pins.clone(),
                1e-6,
                [vec![3e38; wl], vec![0.5; wl], z.clone()],
            );
            assert_close(&got, &vec![1.5e38; wl], 1e-5, "huge weight");
            let (mut nan, mut inf) = (vec![1.0; wl], vec![1.0; wl]);
            (nan[wl - 7], inf[17]) = (f32::NAN, f32::INFINITY);
            let got = go(&s, pins.clone(), 1e-6, [one.clone(), nan, z.clone()]);
            assert!(got.iter().all(|v| v.is_nan()));
            let got = go(&s, pins.clone(), 1e-6, [one.clone(), inf, z.clone()]);
            assert!(got[17].is_nan() && got.iter().enumerate().all(|(i, &v)| i == 17 || v == 0.0));
        }
    }
}
const PNI: &str = "cuda_hc_post_norm_inject";
fn g_inj(hc: u64, hidden: u64, bf16: bool, n: u64, wb: bool, s1: f32, s2: f32) -> Graph {
    hc_post(&HcPost {
        hc,
        hidden,
        bf16,
        swap_add: false,
        swap_mul: false,
        gated: false,
        norm: true,
        export_mul: false,
        export_rms: false,
        max_rows: u64::MAX,
        inject: Some(HcInject {
            n_inj: n,
            bf16_weight: wb,
            s1: Some(s1),
            s2: Some(s2),
            export_mid: false,
            export_hn: false,
        }),
    })
}
/// Non-finite pre/post scales decline the fused inject kernel.
#[test]
fn nonfinite_scale_declines() {
    let pins = bf16_io(Pins::default()).pin("w_inj", BF16_FORM);
    let dev = Device::guess(&Settings::default())
        .pinned(pins)
        .on(gb10_host());
    for (s1, s2) in [(f32::NAN, 2.0), (0.25, f32::INFINITY)] {
        let g = g_inj(4, 2560, true, 4, true, s1, s2);
        let p = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
        assert!(p.steps.iter().all(|x| x.rule != PNI));
    }
}
/// Extreme 1e20f pre-scale stability for fast and wide paths.
#[test]
fn prescale_stability() {
    let Some(s) = cuda() else { return };
    let mut rng = Noise(4242);
    let dev = Device::guess(&s).pinned(Pins::default().pin("w_inj", BF16_FORM));
    for h in [2560usize, 3072usize] {
        let (kd, hu) = (4 * h, h as u64);
        let g = g_inj(4, hu, false, 4, true, 0.25, 2.0);
        let p = lower(&g, 0, &[(Rows, 33)], &dev).unwrap();
        assert_eq!(p.steps[0].rule, PNI);
        let w = rng.scaled(&[4, kd], true, (kd as f32).sqrt().recip());
        let shapes = [vec![33, 4, h], vec![33, h], vec![33, 4], vec![kd]];
        let b = shapes.map(|sh| rng.scaled(&sh, false, 0.5));
        let up = |t: &Tensor| {
            let v = to_f32(t).iter().map(|x| x * 1e20).collect();
            Tensor::f32(t.shape.to_vec(), v)
        };
        let big = [up(&b[0]), up(&b[1]), b[2].clone(), b[3].clone()];
        let wf = Tensor::f32(w.shape.to_vec(), to_f32(&w));
        let want = run(&g_inj(4, hu, false, 4, false, 0.25, 2.0), &[wf], 0, &b).unwrap();
        let outs = exec(p, std::slice::from_ref(&w), &big, &s);
        for (i, (go, wo)) in outs.iter().zip(&want).take(2).enumerate() {
            let (gv, wv) = (to_f32(go), wo.floats().unwrap());
            assert!(gv.iter().all(|v| v.is_finite()) && max_abs_diff(&gv, wv) <= [5e-4, 5e-3][i]);
        }
    }
}
/// BF16 RNE tie-to-even, saturation, and pinned intermediate rounding.
#[test]
fn bf16_rne_and_sat() {
    let Some(s) = cuda() else { return };
    let mut rng = Noise(4242);
    let pins = bf16_io(Pins::default()).pin("w_inj", BF16_FORM);
    let dev = Device::guess(&s).pinned(pins);
    let g = g_inj(2, 16, false, 2, true, 0.5, 2.0);
    let w = rng.scaled(&[2, 32], true, 0.25);
    let mut hv = vec![1.0f32; 33 * 32];
    (hv[0], hv[1], hv[2]) = (1.0 + 1.0 / 256.0, 1.0 + 3.0 / 256.0, 3.4e38);
    let z = |sh: &[usize]| Tensor::f32(sh.to_vec(), vec![0.0; sh.iter().product()]);
    let h = Tensor::f32(vec![33, 2, 16], hv);
    let x = [h, z(&[33, 16]), z(&[33, 2]), z(&[32])];
    let p = lower(&g, 0, &[(Rows, 33)], &dev).unwrap();
    let pp = lower(&g, 0, &[(Rows, 33)], &dev.without(PNI)).unwrap();
    let got = exec(p, std::slice::from_ref(&w), &x, &s);
    let gp = exec(pp, std::slice::from_ref(&w), &x, &s);
    let (hyp, g0, p0) = (to_f32(&got[2]), to_f32(&got[0]), to_f32(&gp[0]));
    assert_eq!((hyp[0], hyp[1]), (1.0, 1.015_625));
    assert!(hyp[2].is_infinite() && hyp[2].is_sign_positive() && max_abs_diff(&g0, &p0) <= 2e-2);
}
/// Fused pre-scale, RMSNorm, residual add, and scalar multiply parity.
#[test]
fn norm_post_cuda_parity() {
    use tessera_graph::{Dim, DimName::Hidden, EntryKind, Role};
    use tessera_testkit::graphs::floats;
    use tessera_trace::{Model, Norm, Scalar, Weights, declare};
    #[derive(Weights)]
    struct Pw {
        #[shape(Hidden)]
        w: Norm,
        #[shape()]
        s: Scalar,
    }
    let Some(s) = cuda() else { return };
    let mut rng = Noise(9057);
    let dev = Device::guess(&s).pinned(bf16_io(Pins::default()));
    let d0 = dev.clone().without("norm_post_cuda");
    let fp = || floats([Rows, Hidden]);
    for (mode, rows, w, want_k) in [
        (0u8, 128, 512, "norm_add_scale_cuda"),
        (1, 16, 512, "norm_add_cuda"),
        (2, 130, 512, "scale_norm_cuda"),
        (0, 73, 2048, "norm_add_scale_cuda"),
    ] {
        let dims = vec![
            Dim::bounded(Rows, rows as u64),
            Dim::fixed(Hidden, w as u64),
        ];
        let m = Model::new(dims);
        let pw: Pw = declare(&m);
        let [y, res] = m.entry(EntryKind::Forward, [fp(), fp()]);
        let out = match mode {
            0 => res.add(&y.rms_norm(&pw.w, 1e-6)).mul_scalar(&pw.s),
            1 => res.add(&y.rms_norm(&pw.w, 1e-6)),
            _ => y.scale((w as f32).powf(-0.5)).rms_norm(&pw.w, 1e-6),
        };
        let g = m.finish([(Role::Logits, &out)]);
        let d = [(Rows, rows as u64)];
        let p1 = lower(&g, 0, &d, &dev).unwrap();
        let p0 = lower(&g, 0, &d, &d0).unwrap();
        assert!(p1.steps.iter().any(|st| st.kernel.name() == want_k));
        let ws = [rng.scaled(&[w], false, 1.0), rng.scaled(&[1], false, 0.5)];
        let x = rng.scaled(&[rows, w], false, 1.0);
        let xs = [x.clone(), x];
        let wn = &ws[..1 + usize::from(mode == 0)];
        let (a, b) = (
            to_f32(&exec(p1, wn, &xs, &s)[0]),
            to_f32(&exec(p0, wn, &xs, &s)[0]),
        );
        assert!(max_abs_diff(&a, &b) <= 2e-2);
    }
}
fn scaled_top_k(r: u64, w: u64, k: u64) -> Graph {
    use tessera_graph::{Dim, DimName::TopK, EntryKind, Role::Logits, TensorType};
    use tessera_trace::{Model, Port};
    let (b, f) = (Dim::bounded, Dim::fixed);
    let m = Model::new(vec![b(Rows, r), b(Context, w), f(TopK, k)]);
    let ty = TensorType::new([Rows, Context], DType::F32);
    let [x] = m.entry(EntryKind::Forward, [Port { role: Logits, ty }]);
    m.finish([(Logits, &x.scale(1.0).top_k(TopK))])
}
fn low_top(g: &Graph, r: u64, w: u64, d: &Device) -> Plan {
    lower(g, 0, &[(Rows, r), (Context, w)], d).unwrap()
}
fn topk_step<'a>(p: &'a Plan, name: &str) -> &'a tessera_lower::Step {
    p.steps.iter().find(|s| s.kernel.name() == name).unwrap()
}
fn topk_src(s: &tessera_lower::Step, b: Backend) -> (&'static str, bool) {
    match s.kernel.source() {
        Source::Fixed { entry, text } => (entry, text[b].contains("#define TOPK_BF16 1\n")),
        Source::Made(_) => ("", false),
    }
}
fn run_topk(s: &Settings, dev: &Device, rng: &mut Noise, c: TopCase<'_>, b: Backend, bf16: bool) {
    let ((r, w, k, knob, want_k), rocm) = (c, b == Backend::Rocm);
    let (g, mut x) = (scaled_top_k(r as u64, w as u64, k), vec![0.0; r * w]);
    x.fill_with(|| (rng.draw() * 8.0).round() / 8.0);
    let h = [
        [4.0, 4.0, 0.0, -0.0, f32::NAN, f32::NEG_INFINITY],
        [4.0, f32::INFINITY, 4.0, 0.0, -0.0, f32::NAN],
    ][usize::from(rocm)];
    x[..6].copy_from_slice(&h);
    x[w - 1] = f32::NEG_INFINITY;
    if rocm && r >= 4 {
        x[3 * w..4 * w].fill(f32::NEG_INFINITY);
        x[3 * w + 7] = 1.5;
    }
    let ins = [Tensor::f32(vec![r, w], x)];
    let want = run(&g, &[], 0, &ins).unwrap();
    let plan = low_top(&g, r as u64, w as u64, &tuned(dev, knob));
    if !rocm {
        let st = match want_k {
            "" => plan.steps.iter().find(|s| s.rule == "fast_top_k").unwrap(),
            k => topk_step(&plan, k),
        };
        let (e, is_bf) = topk_src(st, b);
        assert!(is_bf == bf16 && e.starts_with("tessera_topk_"));
        assert_eq!(e.starts_with("tessera_topk_bf16_"), bf16);
    } else if !want_k.is_empty() {
        assert_eq!(topk_src(topk_step(&plan, want_k), b).1, bf16);
    }
    assert_eq!(
        exec(plan, &[], &ins, s)[0].indices().unwrap(),
        want[0].indices().unwrap()
    );
}
#[test]
fn cuda_topk_bf16() {
    let base = Device::guess(&Settings::default()).on(gb10_host());
    let d_bf = base.clone().pinned(bf16_io(Pins::all(BF16_FORM)));
    let lp = |r, w, d: &Device| low_top(&scaled_top_k(r, w, 2048), r, w, d);
    let (p0, b) = (lp(128, 4096, &base), Backend::Cuda);
    let s0 = topk_step(&p0, "fast_top_k_row");
    let t0 = fixed_src(s0.kernel.source(), b);
    assert_eq!(topk_src(s0, b), ("tessera_topk_row", false));
    assert_eq!(t0.matches("#define TOPK_BF16").count(), 1);
    let no_cast = |n: &&str| !n.contains("widen") && !n.contains("narrow");
    let sp = ["hist", "filter", "finish"];
    for (r, w, tags) in [
        (128, 4096, &["row"][..]),
        (128, 32_768, &["row_wide"]),
        (128, 49_152, &["row_full"]),
        (1, 65_536, &sp),
    ] {
        let p = lp(r, w, &d_bf);
        assert!(names(&p).iter().all(no_cast));
        for &t in tags {
            let st = topk_step(
                &p,
                ["fast_top_k", &format!("fast_top_k_{t}")][usize::from(t != "finish")],
            );
            let (e, bf) = topk_src(st, b);
            assert!(bf && e == format!("tessera_topk_bf16_{t}"));
            assert!(t != "row" || st.kernel.load_key() != s0.kernel.load_key());
        }
    }
    let f16 = Pins::all(F16_FORM).activations(F16_FORM).outputs(F16_FORM);
    let ns = names(&lp(128, 4096, &base.pinned(f16)));
    assert!(ns.iter().all(|n| !n.starts_with("fast_top_k")));
}
#[test]
fn rocm_top_k_plans() {
    let cu = include_str!("../src/topk.cu");
    assert!(knob_faults().is_empty() && bare_bounds(cu, Backend::Rocm) == 0);
    let rocm = |a| Device::guess(&Settings::default()).on(Platform::preset("rocm", a).expect(a));
    let (dev, cdna) = (rocm("gfx1151"), rocm("gfx942"));
    let wt = |r, w| WideTopK {
        max_rows: r,
        max_width: w,
        top_k: 2048,
    };
    let lp = |r, w, d: &Device| low_top(&wide_top_k(&wt(r, w)), r, w, d);
    let no_rk = |p: &Plan| names(p).iter().all(|n| !n.starts_with("rocm_top_k"));
    let (p_split, rk) = (lp(1, 16_384, &dev), "rocm_top_k");
    let ns = names(&p_split);
    assert!(ns.contains(&"rocm_top_k_hist") && ns.contains(&rk));
    assert!(names(&lp(1, 4096, &dev)).contains(&"rocm_top_k_row"));
    assert!(names(&lp(128, 16_384, &dev)).contains(&"rocm_top_k_row_wide"));
    assert!(names(&lp(128, 32_768, &dev)).contains(&"rocm_top_k_row_full"));
    assert!(no_rk(&lp(1, 128, &dev)) && no_rk(&lp(1, 2048, &dev)) && no_rk(&lp(1, 16_384, &cdna)));
    let d_bf = dev.clone().pinned(bf16_io(Pins::all(BF16_FORM)));
    let p_bf = low_top(&scaled_top_k(1, 4096, 2048), 1, 4096, &d_bf);
    assert!(topk_src(topk_step(&p_bf, "rocm_top_k_row"), Backend::Rocm).1);
    let p_w = lp(1, 16_384, &tuned(&dev, &["rocm_top_k:waves_per_eu=4"]));
    let (s0, s1) = (topk_step(&p_split, rk), topk_step(&p_w, rk));
    assert!(fixed_src(s1.kernel.source(), Backend::Rocm).contains("#define ROCM_TOPK_WAVES 4\n"));
    assert_ne!(s0.kernel.load_key(), s1.kernel.load_key());
}
#[test]
fn rocm_top_k_parity() {
    let b = Backend::Rocm;
    let Some(s) = live_runs(b) else { return };
    let base = Device::guess(&s);
    if base.platform.limits.lanes != 32 {
        return;
    }
    let mut rng = Noise(4099);
    let (k_sp1, k_sp4) = (["rocm_top_k:splits=1"], ["rocm_top_k:splits=4"]);
    let f32s: &[TopCase<'_>] = &[
        (1, 128, 128, &[], ""),
        (1, 2048, 2048, &[], ""),
        (1, 4096, 2048, &[], "rocm_top_k_row"),
        (4, 4097, 2048, &[], "rocm_top_k_row"),
        (1, 16_384, 2048, &[], "rocm_top_k"),
        (1, 32_768, 2048, &[], "rocm_top_k"),
        (1, 65_536, 2048, &[], "rocm_top_k"),
        (4, 16_385, 2048, &k_sp1, "rocm_top_k_row_wide"),
        (4, 16_385, 2048, &k_sp4, "rocm_top_k"),
        (4, 32_768, 2048, &k_sp1, "rocm_top_k_row_full"),
    ];
    let bf16s: &[TopCase<'_>] = &[
        (1, 2048, 2048, &[], ""),
        (4, 4097, 2048, &[], "rocm_top_k_row"),
        (2, 16_385, 2048, &k_sp1, "rocm_top_k_row_wide"),
        (2, 32_768, 2048, &k_sp1, "rocm_top_k_row_full"),
        (4, 16_385, 2048, &k_sp4, "rocm_top_k"),
        (1, 65_536, 2048, &[], "rocm_top_k"),
    ];
    for (bf16, cases) in [(false, f32s), (true, bf16s)] {
        let f = if bf16 { BF16_FORM } else { F32_FORM };
        let dev = base.clone().pinned(Pins::all(f).activations(f).outputs(f));
        for &c in cases {
            run_topk(&s, &dev, &mut rng, c, b, bf16);
        }
    }
}
