//! Shared CUDA test helpers for device-linear tests.
#![allow(dead_code)]
use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Dim, DimExpr, Graph, Node, NodeId, Op, PathSeg, Row, Stage};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{Device, Limits, Plan, Platform, Settings, Weight, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, push_node};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
/// Case tuples, several to a line.
macro_rules! cases {
    ($(($($x:expr),* $(,)?));* $(;)?) => { [$(($($x),*)),*] };
}
pub(crate) use cases;
/// Returns `(settings, platform)` when CUDA is selected and available.
pub fn cuda_platform() -> Option<(Settings, Platform)> {
    tessera_gpukit::testing::require_gpu();
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let g = linear(&[Dim::bounded(Rows, 64)], 64, 64);
    let probe = lower(&g, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    Some((settings, plat))
}
pub fn cuda_bf16() -> Option<(Settings, Platform)> {
    cuda_platform().filter(|(_, p)| p.bf16_tile().is_some())
}
/// `dev` with each `kernel:knob=value` of `knobs`.
pub fn tuned(mut dev: Device, knobs: &[impl AsRef<str>]) -> Device {
    for k in knobs {
        dev.knobs.parse(k.as_ref()).unwrap();
    }
    dev
}
/// Sibling projections of widths `ns` sharing one input.
pub fn multi_graph(rows: &[Dim], k: u64, ns: &[u64], early: Option<usize>, silu: bool) -> Graph {
    let mut g = linear(rows, k, ns[0]);
    let mat0_id = g.entries[0].outputs[0].node;
    let mat0 = g.nodes[mat0_id.0 as usize].clone();
    let (x_in, w0_spec) = (mat0.args[0], g.weights[0].clone());
    let (w0_ty, out_tmpl) = (
        g.nodes[mat0.args[1].0 as usize].ty.clone(),
        g.entries[0].outputs[0].clone(),
    );
    let scale = || Op::Row(Row(vec![Stage::Scale(1.0)]));
    let push_out = |g: &mut Graph, op, node, ty| {
        let mut out = out_tmpl.clone();
        out.node = push_node(g, op, vec![node], ty);
        g.entries[0].outputs.push(out);
    };
    let mut mats = vec![(mat0_id, mat0.ty.clone())];
    for (idx, &n) in ns.iter().enumerate().skip(1) {
        if early == Some(idx - 1) {
            let (prev, prev_ty) = mats[idx - 1].clone();
            push_out(&mut g, scale(), prev, prev_ty);
        }
        let mut w_ty = w0_ty.clone();
        w_ty.shape = vec![DimExpr::Const(n), DimExpr::Const(k)].into();
        let mut w_spec = w0_spec.clone();
        w_spec.path.push(PathSeg::Index(idx as u32));
        w_spec.ty = w_ty.clone();
        g.weights.push(w_spec);
        let w_id = push_node(&mut g, Op::Weight(idx as u32), vec![], w_ty);
        let mut m_ty = mat0.ty.clone();
        m_ty.shape = vec![DimExpr::Dim(Rows), DimExpr::Const(n)].into();
        mats.push((
            push_node(&mut g, Op::Matmul, vec![x_in, w_id], m_ty.clone()),
            m_ty,
        ));
    }
    g.entries[0].outputs.clear();
    for (idx, (m_id, m_ty)) in mats.into_iter().enumerate() {
        if early == Some(idx) {
            continue;
        }
        let op = if silu && idx + 1 == ns.len() {
            Op::Row(Row(vec![Stage::Act(Act::Silu)]))
        } else {
            scale()
        };
        push_out(&mut g, op, m_id, m_ty);
    }
    g
}
/// `g` with an RMS norm of the matmul input.
pub fn with_rms_x(mut g: Graph, eps: f32) -> Graph {
    let mat_id = g.entries[0].outputs[0].node;
    let mat = g.nodes[mat_id.0 as usize].clone();
    let (x, w) = (mat.args[0], mat.args[1]);
    g.nodes[mat_id.0 as usize] = Node {
        op: Op::Row(Row(vec![Stage::Rms { eps }])),
        args: vec![x],
        ty: g.nodes[x.0 as usize].ty.clone(),
        numerics: None,
    };
    g.entries[0].outputs[0].node = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        args: vec![mat_id, w],
        ..mat
    });
    g
}
/// Builds a CUDA test platform with optional dynamic smem.
pub fn cuda_plat(arch: &str, units: usize, bw: f64, dyn_bytes: usize) -> Platform {
    let mut p = Platform {
        backend: "cuda".into(),
        arch: arch.into(),
        units,
        bandwidth: bw,
        ..Platform::host(Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: dyn_bytes,
            ..Limits::assumed()
        })
    };
    if arch.starts_with("sm_12") {
        p.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    }
    p
}
/// The `fast_mm_mxfp8_multi` step of `p`, if any.
pub fn find_multi(p: &Plan) -> Option<&tessera_lower::Step> {
    p.steps
        .iter()
        .find(|s| s.kernel.name() == "fast_mm_mxfp8_multi")
}
/// Returns `(entry, preamble)` for a fixed CUDA kernel step.
pub fn fixed_meta(step: &tessera_lower::Step) -> (&str, &str) {
    let tessera_lower::Source::Fixed { entry, text, .. } = step.kernel.source() else {
        panic!("expected fixed source");
    };
    let pre = text
        .0
        .iter()
        .find(|s| s.contains("TESSERA_CUDA"))
        .and_then(|s| s.split("#line 1 ").next())
        .unwrap_or("");
    (entry, pre)
}
/// `scale` times noise, `len` long.
pub fn draw(len: usize, scale: f32, rng: &mut Noise) -> Vec<f32> {
    (0..len).map(|_| rng.draw() * scale).collect()
}
/// The same noise for the reference and the device.
pub fn same(shape: Vec<usize>, scale: f32, rng: &mut Noise) -> (Tensor, Tensor) {
    let t = Tensor::f32(shape.clone(), draw(shape.iter().product(), scale, rng));
    (t.clone(), t)
}
/// Noise in `form`'s rounding, loaded as floats.
pub fn floats_weight(
    form: &dyn Stored,
    shape: Vec<usize>,
    scale: f32,
    rng: &mut Noise,
) -> (Tensor, Weight) {
    let raw = draw(shape.iter().product(), scale, rng);
    let t = Tensor::f32(shape, form.roundtrip(&raw));
    (t.clone(), Weight::Floats(t))
}
/// Noise packed in `form`, with its widened reference.
pub fn packed_weight(
    form: &'static dyn Stored,
    shape: Vec<usize>,
    rng: &mut Noise,
) -> (Tensor, Weight) {
    let bytes = form.pack(&draw(shape.iter().product(), 0.25, rng));
    let t = Tensor::f32(shape, form.unpack_all(&bytes));
    (t, Weight::Packed(form, bytes))
}
/// Loads `weights` in order, runs `ins` and returns every output.
pub fn device_run(set: &Settings, plan: Plan, weights: &[&Weight], ins: &[&Tensor]) -> Vec<Tensor> {
    let mut exe = open(plan, set).unwrap();
    for (i, w) in weights.iter().enumerate() {
        exe.load_weight(i as u32, w).unwrap();
    }
    let views: Vec<_> = ins.iter().map(|t| t.view()).collect();
    exe.run(&views).unwrap()
}
/// Lowest cosine and largest gap over outputs against `reference`.
pub fn parity(
    set: &Settings,
    plan: Plan,
    reference: &Graph,
    weights: &[(Tensor, Weight)],
    ins: &[(Tensor, Tensor)],
    y_bf16: bool,
) -> (f32, f32) {
    let ref_w: Vec<Tensor> = weights.iter().map(|w| w.0.clone()).collect();
    let ref_in: Vec<Tensor> = ins.iter().map(|i| i.0.clone()).collect();
    let want = run(reference, &ref_w, 0, &ref_in).unwrap();
    let dev_w: Vec<&Weight> = weights.iter().map(|w| &w.1).collect();
    let dev_in: Vec<&Tensor> = ins.iter().map(|i| &i.1).collect();
    let got = device_run(set, plan, &dev_w, &dev_in);
    assert!(!got.is_empty() && got.len() == want.len());
    let (mut cos, mut gap) = (f32::INFINITY, 0.0f32);
    for (g, w) in got.iter().zip(&want) {
        let wf = w.floats().unwrap();
        let wv = if y_bf16 {
            BF16_FORM.roundtrip(wf)
        } else {
            wf.to_vec()
        };
        let gf = g.floats().unwrap();
        assert!(gf.iter().all(|v| v.is_finite()), "non-finite output");
        cos = cos.min(cosine_f32(gf, &wv));
        gap = gap.max(max_abs_diff(gf, &wv));
    }
    (cos, gap)
}
