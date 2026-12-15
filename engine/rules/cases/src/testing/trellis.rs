//! Shared helpers for the trellis rule tests.

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, Composite, DType, Dim, DimExpr, Graph, Node, NodeId, Op, PathSeg, Port, Region, Role, Row,
    Select, Stage, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, Load, named};
use tessera_lower::{
    Compute, Device, Knobs, Limits, Pins, Plan, Platform, Recipe, Scoped, Settings, Shape, Source,
    Step, Weight, lower,
};
use tessera_mem::trellis::{self, Codebook, form_for_half, packed};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, picked_trellis, push_node};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

/// A mock GPU. `ids` is backend, arch and name.
pub fn gpu_platform(
    ids: [&str; 3],
    units: usize,
    bandwidth: f64,
    group_bytes: [usize; 2],
    mx8: bool,
) -> Platform {
    let mut plat = Platform::host(Limits {
        group_bytes: group_bytes[0],
        dynamic_group_bytes: group_bytes[1],
        ..Limits::assumed()
    });
    (plat.backend, plat.arch, plat.name) = (ids[0].into(), ids[1].into(), ids[2].into());
    (plat.units, plat.bandwidth) = (units, bandwidth);
    if mx8 {
        plat.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    }
    plat
}

/// A mock CUDA `sm_120` GPU with an mxfp8 tile.
pub fn sm120(name: &str, units: usize, bandwidth: f64) -> Platform {
    let ids = ["cuda", "sm_120", name];
    gpu_platform(ids, units, bandwidth, [48 * 1024, 99 * 1024], true)
}

/// A mock CUDA `sm_121` GB10 GPU with an mxfp8 tile.
pub fn gb10() -> Platform {
    let sm = [48 << 10, 99 << 10];
    gpu_platform(["cuda", "sm_121", "NVIDIA GB10"], 48, 273e9, sm, true)
}

/// A mock ROCm `gfx942` GPU.
pub fn rocm_gfx942() -> Platform {
    let ids = ["rocm", "gfx942", "rocm gfx942"];
    gpu_platform(ids, 304, 5300e9, [64 * 1024, 64 * 1024], false)
}

/// A copy of `base` downgraded to `sm_86` without mxfp8 tiles.
pub fn sm86(base: &Platform) -> Platform {
    let mut p = base.clone();
    p.arch = "sm_86".into();
    if let Some(r) = p.row.as_mut() {
        r.mxfp8_tile = None;
    }
    p
}

fn no_cuda_device(err: &tessera_run::Error) -> bool {
    let tessera_run::Error::Gpu(tessera_gpukit::Error::Cuda(msg)) = err else {
        return false;
    };
    msg.contains("CUDA_ERROR_NO_DEVICE") || msg.contains("0 visible CUDA devices")
}

/// The CUDA run settings, when this build has them.
pub fn cuda_runs() -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda))
}

/// The platform of the CUDA device, when one is visible.
pub fn probe_platform(settings: &Settings) -> Option<Platform> {
    let probe = linear(&[Dim::bounded(Rows, 64)], 64, 64);
    let plan = lower(&probe, 0, &[(Rows, 1)], &Device::guess(settings)).unwrap();
    match open(plan, settings) {
        Ok(runner) => Some(runner.platform()),
        Err(err)
            if no_cuda_device(&err) && !tessera_gpukit::testing::gpu_required(Backend::Cuda) =>
        {
            None
        }
        Err(err) => panic!("open CUDA probe failed: {err}"),
    }
}

/// Settings and platform of a ready CUDA device.
pub fn live_cuda() -> Option<(Settings, Platform)> {
    tessera_gpukit::testing::require_gpu();
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = cuda_runs()?;
    let plat = probe_platform(&settings)?;
    Some((settings, plat))
}

/// Settings and platform of a CUDA device with fp16 tiles.
pub fn live_fp16_cuda() -> Option<(Settings, Platform)> {
    let ctx = live_cuda()?;
    ctx.1.row.as_ref()?.fp16_tile.map(|_| ctx)
}

/// Parses `ks`, prefixing bare keys with `rule`.
pub fn set_knobs<'a>(d: &mut Device, rule: &str, ks: impl IntoIterator<Item = &'a str>) {
    for k in ks {
        let full = if k.contains(':') {
            k.into()
        } else {
            format!("{rule}:{k}")
        };
        d.knobs
            .parse(&full)
            .unwrap_or_else(|e| panic!("{full}: {e}"));
    }
}

/// Rule, entry and CUDA text of each fixed step.
pub fn cuda_texts(plan: &Plan) -> Vec<(&'static str, &'static str, String)> {
    let mut out = Vec::new();
    for step in &plan.steps {
        if let Source::Fixed { entry, text } = step.kernel.source() {
            out.push((step.rule, entry, text[Backend::Cuda].to_string()));
        }
    }
    out
}

/// Asserts that `plan` contains every entry in `wants`.
pub fn assert_entries(tag: &str, plan: &Plan, wants: &[&str]) {
    let got = entries(plan, |_| true);
    for &want in wants {
        assert!(got.contains(&want), "{tag}: missing {want} in {got:?}");
    }
}

/// Asserts finite `got`, `max_abs_diff < max_off`, and `cosine > min_cos`.
pub fn assert_close(tag: &str, got: &[f32], want: &[f32], (max_off, min_cos): (f32, f32)) {
    assert_eq!(got.len(), want.len(), "{tag}");
    assert!(got.iter().all(|v| v.is_finite()), "{tag}: non-finite");
    let (off, cos) = (max_abs_diff(got, want), cosine_f32(got, want));
    assert!(off < max_off && cos > min_cos, "{tag}: off={off} cos={cos}");
}

/// Asserts finite `got` within relative tolerance and `min_cos`.
pub fn assert_parity(tag: &str, got: &[f32], want: &[f32], min_cos: f32) {
    assert_eq!(got.len(), want.len(), "{tag}: length");
    assert!(got.iter().all(|v| v.is_finite()), "{tag}: non-finite");
    let peak = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    if peak == 0.0 {
        assert!(got.iter().all(|&v| v == 0.0), "{tag}: non-zero");
        return;
    }
    let (cos, diff) = (cosine_f32(got, want), max_abs_diff(got, want));
    assert!(
        cos >= min_cos && diff < 0.08 * peak + 1e-3,
        "{tag}: cos={cos:.6} diff={diff:.6}"
    );
}

/// A tensor of noise scaled by `amp`.
pub fn fill_f32(shape: Vec<usize>, amp: f32, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| rng.draw() * amp).collect())
}

/// Packs noise weights. `dims` is experts, in, out.
pub fn pack_form(
    dims: [usize; 3],
    fname: &str,
    widths: Option<&[u32]>,
    side: u32,
    rng: &mut Noise,
) -> Vec<u8> {
    let [experts, inp, out] = dims;
    let Some(ws) = widths else {
        let (k2, _) = trellis::parse_form_half(fname).unwrap();
        let len = experts * out * inp * k2 as usize / 16;
        let bytes: Vec<u8> = (0..len).map(|_| rng.word() as u8).collect();
        return trellis::packed(inp, out, side, &bytes);
    };
    let (mut buf, offs) = trellis::alloc_mixed(inp, out, side, ws);
    for (&off, &k) in offs.iter().zip(ws) {
        buf[off..off + inp * out * k as usize / 8].fill_with(|| rng.word() as u8);
    }
    buf
}

/// `pack_form`, with cycled widths for a mixed form.
fn pack_cycled(dims: [usize; 3], fname: &str, side: u32, rng: &mut Noise) -> Vec<u8> {
    let cycle: Vec<u32> = (0..dims[0]).map(|i| [2u32, 3, 4][i % 3]).collect();
    let mixed = trellis::parse_form_half(fname).is_none();
    pack_form(dims, fname, mixed.then_some(&cycle[..]), side, rng)
}

/// Fixed kernel entries of the steps whose rule passes `keep`.
pub fn entries(plan: &Plan, keep: impl Fn(&str) -> bool) -> Vec<&'static str> {
    let mut out = Vec::new();
    for step in &plan.steps {
        if let Source::Fixed { entry, .. } = step.kernel.source()
            && keep(step.rule)
        {
            out.push(entry);
        }
    }
    out
}

/// Lowers `g` at `rows` rows.
pub fn low(g: &Graph, rows: u64, dev: &Device) -> Plan {
    lower(g, 0, &[(Rows, rows)], dev).unwrap()
}

/// Argument count and `across` of the first `name` launch.
pub fn grid(plan: &Plan, name: &str) -> (usize, usize) {
    let step = plan.steps.iter().find(|s| s.kernel.name() == name);
    let launch = &step.unwrap().kernel.launches(step.unwrap())[0];
    let Shape::Grid { across, .. } = launch.shape else {
        panic!("{name}: expected a grid launch");
    };
    (launch.args.len(), across)
}

/// Whether the text of fixed entry `want` contains `needle`.
pub fn has_def(plan: &Plan, want: &str, needle: &str) -> bool {
    plan.steps.iter().any(|s| match s.kernel.source() {
        Source::Fixed { entry, text, .. } if entry == want => {
            text.0.iter().any(|t| t.contains(needle))
        }
        _ => false,
    })
}

/// A `plat` device with `w` pinned to `fname`.
pub fn pinned(plat: &Platform, compute: Compute, fname: &str) -> Device {
    Device::default()
        .on(plat.clone())
        .with_compute(compute)
        .pinned(Pins::default().pin("w", named(fname).unwrap()))
}

/// The fixed entry of `step`.
pub fn entry_of(step: &Step) -> &'static str {
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("{}: expected fixed source", step.kernel.name());
    };
    entry
}

/// The `picked_pre` step of the `picked_trellis_prefill` rule.
pub fn pre_step(plan: &Plan) -> &Step {
    let pre =
        |s: &&Step| s.rule == "picked_trellis_prefill" && s.kernel.name().contains("picked_pre");
    plan.steps.iter().find(pre).expect("a picked_pre step")
}

/// Runs `inputs` and returns the first output.
pub fn first_out(runner: &mut dyn Run, inputs: &[Tensor]) -> Vec<f32> {
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    got.floats().unwrap().to_vec()
}

/// Runs `plan` of a `turned` graph on rows `x`.
pub fn run_turned(plan: Plan, at: &Settings, w: Weight, [suh, svh, x]: &[Tensor; 3]) -> Vec<f32> {
    let mut runner = open(plan, at).unwrap();
    let ws = [Weight::Floats(suh.clone()), w, Weight::Floats(svh.clone())];
    for (i, w) in (0..).zip(ws) {
        runner.load_weight(i, &w).unwrap();
    }
    first_out(&mut *runner, std::slice::from_ref(x))
}

/// Adds an F32 weight named `name` and its node.
pub fn push_weight(g: &mut Graph, name: &str, ty: TensorType) -> NodeId {
    let idx = g.weights.len() as u32;
    g.weights.push(tessera_graph::Weight {
        path: vec![PathSeg::Field(name.into())],
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(idx), Vec::new(), ty)
}

/// Wraps node `at` in a layer region of its own.
pub fn scope_node(g: &mut Graph, at: NodeId) {
    let (span, reads) = ([at, NodeId(at.0 + 1)], g.nodes[at.0 as usize].args.clone());
    g.regions
        .push(Region::new(Composite::Layer, span, reads, vec![at]));
}

/// A `layer.0` scope that sets `compute`.
pub fn layer_scope(compute: Compute) -> Scoped {
    Scoped {
        at: "layer.0".into(),
        compute: Some(compute),
        ..Scoped::default()
    }
}

/// A BF16 recipe with `compute` scoped to `layer.0`.
pub fn scoped_recipe(pins: Pins, compute: Compute) -> Recipe {
    Recipe {
        pins,
        compute: Compute::Bf16,
        scoped: vec![layer_scope(compute)],
        ..Recipe::default()
    }
}

/// Pins the up, gate and down weights to `fname`.
pub fn moe_pins(fname: &str, bf16: bool) -> Pins {
    let form = named(fname).unwrap();
    let mut pins = Pins::default()
        .pin("w", form)
        .pin("w.gate", form)
        .pin("w.down", form);
    if bf16 {
        (pins.activations, pins.outputs) = (BF16_FORM, BF16_FORM);
    }
    pins
}

/// A MoE device. `fname` may name `up+gate` forms.
pub fn moe_dev(plat: &Platform, compute: Compute, fname: &str, bf16: bool) -> Device {
    let (up, gate) = fname.split_once('+').unwrap_or((fname, fname));
    let mut pins = moe_pins(up, bf16);
    if gate != up {
        pins = pins.pin("w.gate", named(gate).unwrap());
    }
    Device::default()
        .on(plat.clone())
        .with_compute(compute)
        .pinned(pins)
}

/// The shape of a gated MoE test graph.
#[derive(Clone, Copy)]
pub struct MoeSpec {
    pub experts: usize,
    pub top_k: usize,
    pub hidden: usize,
    pub ffn: usize,
    pub out_dim: usize,
    pub signs_in: bool,
    pub signs_out: bool,
    pub softcap: Option<f32>,
    pub clamp: Option<f32>,
    pub bf16_io: bool,
    pub bf16_w: bool,
    pub mix_axis: Option<u32>,
    /// Mix weight and output shapes follow `mix_axis`.
    pub axis_shapes: bool,
}

impl Default for MoeSpec {
    fn default() -> Self {
        Self {
            experts: 8,
            top_k: 4,
            hidden: 256,
            ffn: 256,
            out_dim: 256,
            signs_in: true,
            signs_out: true,
            softcap: None,
            clamp: None,
            bf16_io: true,
            bf16_w: true,
            mix_axis: Some(1),
            axis_shapes: false,
        }
    }
}

impl MoeSpec {
    /// A 128-wide F32 MoE with no signs.
    pub fn plain(experts: usize, top_k: usize) -> Self {
        Self {
            experts,
            top_k,
            hidden: 128,
            ffn: 128,
            out_dim: 128,
            signs_in: false,
            signs_out: false,
            bf16_io: false,
            bf16_w: false,
            ..Self::default()
        }
    }
}

/// A MoE spec. `dims` is experts, top-k, hidden, ffn.
pub fn moe_spec(dims: [usize; 4], signs: [bool; 2], softcap: Option<f32>, bf16: bool) -> MoeSpec {
    MoeSpec {
        experts: dims[0],
        top_k: dims[1],
        hidden: dims[2],
        ffn: dims[3],
        out_dim: dims[2],
        signs_in: signs[0],
        signs_out: signs[1],
        softcap,
        bf16_io: bf16,
        bf16_w: bf16,
        ..MoeSpec::default()
    }
}

fn add_row(g: &mut Graph, stages: Vec<Stage>, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    push_node(g, Op::Row(Row(stages)), args, ty)
}

/// Replaces input 0 by `x * signs_in`, else by `x * 1`.
pub fn wrap_x(g: &mut Graph, signs: bool) {
    let (x_ty, first) = (g.nodes[0].ty.clone(), g.nodes.len());
    let (stage, args) = if signs {
        let ty = TensorType::new(vec![x_ty.shape.0[1].clone()], DType::F32);
        push_weight(g, "signs_in", ty);
        (Stage::Mul, vec![NodeId(0), NodeId(2)])
    } else {
        (Stage::Scale(1.0), vec![NodeId(0)])
    };
    add_row(g, vec![stage], args, x_ty);
    let extra: Vec<Node> = g.nodes.drain(first..).collect();
    let delta = extra.len() as u32;
    for (off, nd) in extra.into_iter().enumerate() {
        g.nodes.insert(2 + off, nd);
    }
    let shift = |v: u32| if v >= 2 { v + delta } else { v };
    for nd in &mut g.nodes[(2 + delta as usize)..] {
        for arg in &mut nd.args {
            arg.0 = if arg.0 == 0 { 1 + delta } else { shift(arg.0) };
        }
    }
    for reg in &mut g.regions {
        reg.start.0 += delta;
        reg.end.0 += delta;
        for a in reg.inputs.iter_mut().chain(reg.outputs.iter_mut()) {
            a.0 = shift(a.0);
        }
    }
    for out in &mut g.entries[0].outputs {
        out.node.0 = shift(out.node.0);
    }
}

/// A gated MoE. `scope_proj` puts one matmul in a layer.
pub fn moe_graph(spec: MoeSpec, scope_proj: Option<&str>) -> Graph {
    let s = spec;
    let [e, k, h, f, o] = [s.experts, s.top_k, s.hidden, s.ffn, s.out_dim].map(|d| d as u64);
    let mut g = picked_trellis([e, k, h, f], true, true, 0);
    let up_node = g.entries[0].outputs[0].node;
    let r_dim = DimExpr::from(Rows);
    let [k_dim, h_dim, f_dim, o_dim] = [k, h, f, o].map(DimExpr::Const);
    let f32_ty = |dims: Vec<DimExpr>| TensorType::new(dims, DType::F32);
    let rk = |d: &DimExpr| f32_ty(vec![r_dim.clone(), k_dim.clone(), d.clone()]);
    let (ffn_ty, out3_ty) = (rk(&f_dim), rk(&o_dim));

    if scope_proj == Some("up") {
        let mm_i = g.nodes.iter().position(|n| matches!(n.op, Op::Matmul));
        scope_node(&mut g, NodeId(mm_i.unwrap() as u32));
    }

    let gate_base = g.weights.len() as u32;
    for i in 0..3 {
        let mut wt = g.weights[i].clone();
        wt.path.push(PathSeg::Field("gate".into()));
        g.weights.push(wt);
    }
    let dn_base = g.weights.len() as u32;
    let dn_shapes = [
        vec![o_dim.clone(), f_dim.clone()],
        vec![f_dim.clone()],
        vec![o_dim.clone()],
    ];
    for (idx, sh) in dn_shapes.into_iter().enumerate() {
        let mut wt = g.weights[idx].clone();
        wt.path.push(PathSeg::Field("down".into()));
        wt.ty = f32_ty([vec![DimExpr::Const(e)], sh].concat());
        g.weights.push(wt);
    }

    let add_proj = |g: &mut Graph, tag: &str, src: NodeId, w_off: u32, io: [&DimExpr; 2]| {
        let mut gather = |slot: u32, ty: TensorType| {
            let wt_ty = g.weights[(w_off + slot) as usize].ty.clone();
            let wn = push_node(g, Op::Weight(w_off + slot), vec![], wt_ty);
            push_node(g, Op::Select(Select::Gather), vec![wn, NodeId(1)], ty)
        };
        let [in_d, out_d] = io;
        let (in_ty, y_ty) = (rk(in_d), rk(out_d));
        let w_dims = [&r_dim, &k_dim, out_d, in_d].map(|d| d.clone());
        let gw = gather(0, f32_ty(w_dims.to_vec()));
        let gsu = gather(1, in_ty.clone());
        let gsv = gather(2, y_ty.clone());
        let had = vec![Stage::Hadamard { block: 128 }];
        let sc = add_row(g, vec![Stage::Mul], vec![src, gsu], in_ty.clone());
        let rot = add_row(g, had.clone(), vec![sc], in_ty);
        let mm = push_node(g, Op::Matmul, vec![rot, gw], y_ty.clone());
        if scope_proj == Some(tag) {
            scope_node(g, mm);
        }
        let yt = add_row(g, had, vec![mm], y_ty.clone());
        add_row(g, vec![Stage::Mul], vec![yt, gsv], y_ty)
    };

    let x_mul = |n: &&Node| matches!(&n.op, Op::Row(rw) if rw.0 == [Stage::Mul]);
    let x_bcast = g.nodes.iter().find(x_mul).unwrap().args[0];
    let gate_node = add_proj(&mut g, "gate", x_bcast, gate_base, [&h_dim, &f_dim]);

    let row = |g: &mut Graph, st: Stage, x: NodeId| add_row(g, vec![st], vec![x], ffn_ty.clone());
    let mul = |g: &mut Graph, st: Stage, a: NodeId, b: NodeId| {
        add_row(g, vec![st], vec![a, b], ffn_ty.clone())
    };
    let (up_act, gate_act) = if let Some(cap) = spec.softcap {
        let cap_it = |g: &mut Graph, x: NodeId| {
            let a = row(g, Stage::Scale(cap.recip()), x);
            let b = row(g, Stage::Act(Act::Tanh), a);
            row(g, Stage::Scale(cap), b)
        };
        let u_c = cap_it(&mut g, up_node);
        let g_c = cap_it(&mut g, gate_node);
        let half = row(&mut g, Stage::Scale(0.5), g_c);
        let gh = row(&mut g, Stage::Scale(0.5), gate_node);
        let th = row(&mut g, Stage::Act(Act::Tanh), gh);
        let swung = mul(&mut g, Stage::Mul, half, th);
        (u_c, mul(&mut g, Stage::Add, half, swung))
    } else if let Some(cap) = spec.clamp {
        let u_min = row(&mut g, Stage::Min(cap), up_node);
        let u_c = row(&mut g, Stage::Max(-cap), u_min);
        let g_c = row(&mut g, Stage::Min(cap), gate_node);
        (u_c, row(&mut g, Stage::Act(Act::Silu), g_c))
    } else {
        (up_node, row(&mut g, Stage::Act(Act::Silu), gate_node))
    };
    let mid = mul(&mut g, Stage::Mul, gate_act, up_act);
    let mut out = add_proj(&mut g, "down", mid, dn_base, [&f_dim, &o_dim]);

    if spec.signs_out {
        let sg = push_weight(&mut g, "signs_out", f32_ty(vec![o_dim.clone()]));
        out = add_row(&mut g, vec![Stage::Mul], vec![out, sg], out3_ty);
    }

    if let Some(axis) = spec.mix_axis {
        let (w_shape, out_shape) = if axis == 0 && spec.axis_shapes {
            (vec![r_dim.clone()], vec![k_dim.clone(), o_dim])
        } else {
            (
                vec![r_dim.clone(), k_dim.clone()],
                vec![r_dim.clone(), o_dim],
            )
        };
        let wt_ty = f32_ty(w_shape);
        let port = g.entries[0].inputs.len() as u32;
        let (role, ty) = (Role::Logits, wt_ty.clone());
        g.entries[0].inputs.push(Port { role, ty });
        let w_in = push_node(&mut g, Op::Input { entry: 0, port }, vec![], wt_ty.clone());
        let mix_w = if spec.bf16_w {
            add_row(&mut g, vec![Stage::Scale(1.0)], vec![w_in], wt_ty)
        } else {
            w_in
        };
        out = push_node(&mut g, Op::Mix(axis), vec![out, mix_w], f32_ty(out_shape));
    }
    g.entries[0].outputs[0].node = out;
    if spec.signs_in || spec.bf16_io {
        wrap_x(&mut g, spec.signs_in);
    }
    g
}

/// One picked trellis projection: `dims` is experts, top-k, in, out.
#[derive(Clone, Copy)]
pub struct PickedCase<'a> {
    pub dims: [usize; 4],
    pub fname: &'a str,
    pub widths: Option<&'a [u32]>,
    pub side: u32,
    pub turned: bool,
    pub repeat: bool,
    pub post: u32,
}

impl PickedCase<'_> {
    /// A turned, repeated case with uniform widths and no post-op.
    pub fn plain(dims: [usize; 4], fname: &str) -> PickedCase<'_> {
        PickedCase {
            dims,
            fname,
            widths: None,
            side: 1,
            turned: true,
            repeat: true,
            post: 0,
        }
    }

    pub fn graph(&self) -> Graph {
        let dims = self.dims.map(|d| d as u64);
        picked_trellis(dims, self.turned, self.repeat, self.post)
    }

    /// Draws the packed weight, then scales, then post signs.
    pub fn fixture(&self, rng: &mut Noise) -> PickedFix {
        let [experts, _, inp, out] = self.dims;
        let form = named(self.fname).unwrap();
        let wdims = [experts, inp, out];
        let bytes = pack_form(wdims, self.fname, self.widths, self.side, rng);
        let mut extra = Vec::new();
        if self.turned {
            extra.push(fill_f32(vec![experts, inp], 0.5, rng));
            extra.push(fill_f32(vec![experts, out], 0.5, rng));
        }
        if self.post == 1 {
            extra.push(fill_f32(vec![out], 0.5, rng));
        }
        let mut ref_w = vec![Tensor::f32(
            vec![experts, out, inp],
            form.unpack_all(&bytes),
        )];
        ref_w.extend(extra.iter().cloned());
        PickedFix {
            form,
            packed: Weight::Packed(form, bytes),
            extra,
            ref_w,
        }
    }

    /// Draws activations for `m` rows. Absent `ids` cycle the experts.
    pub fn inputs(&self, m: usize, ids: Option<Vec<u32>>, rng: &mut Noise) -> Vec<Tensor> {
        let [experts, top_k, inp, out] = self.dims;
        let ids = match ids {
            Some(ids) => ids,
            None => (0..m * top_k).map(|i| (i % experts) as u32).collect(),
        };
        let x_shape = if self.repeat {
            vec![m, inp]
        } else {
            vec![m, top_k, inp]
        };
        let mut inputs = vec![
            fill_f32(x_shape, 0.5, rng),
            Tensor::u32(vec![m, top_k], ids),
        ];
        if matches!(self.post, 2 | 4) {
            inputs.push(fill_f32(vec![m, top_k, out], 0.5, rng));
        }
        inputs
    }
}

/// The weights of one picked trellis projection.
pub struct PickedFix {
    pub form: &'static dyn Load,
    pub packed: Weight,
    pub extra: Vec<Tensor>,
    pub ref_w: Vec<Tensor>,
}

impl PickedFix {
    /// Opens `plan`, loads the weights and runs `inputs`.
    pub fn run(&self, plan: Plan, settings: &Settings, inputs: &[Tensor]) -> Vec<f32> {
        let mut runner = open(plan, settings).unwrap();
        runner.load_weight(0, &self.packed).unwrap();
        for (idx, w) in self.extra.iter().enumerate() {
            runner.load((idx + 1) as u32, w.view()).unwrap();
        }
        first_out(&mut *runner, inputs)
    }

    /// The interpreter output of `g`.
    pub fn want(&self, g: &Graph, inputs: &[Tensor]) -> Vec<f32> {
        let want = run(g, &self.ref_w, 0, inputs).unwrap().remove(0);
        want.floats().unwrap().to_vec()
    }
}

/// Two equal experts for the BF16 cancel tests.
pub struct CancelFix {
    form: &'static dyn Load,
    packed: Vec<Vec<u8>>,
    pub ones: Tensor,
    x_row: Vec<f32>,
}

impl CancelFix {
    pub fn new(seed: u64) -> Self {
        let mut rng = Noise(seed);
        let mut packed = Vec::new();
        for _ in 0..3 {
            let e0: Vec<u8> = (0..128 * 128 * 3 / 8).map(|_| rng.word() as u8).collect();
            packed.push(trellis::packed(128, 128, 1, &[&e0[..], &e0[..]].concat()));
        }
        Self {
            form: named("trellis_k3_pmcgx").unwrap(),
            packed,
            ones: Tensor::f32(vec![2, 128], vec![1.0; 256]),
            x_row: (0..128).map(|i| 0.5 + 0.005 * i as f32).collect(),
        }
    }

    /// BF16 activation pins, with BF16 outputs if `out_bf16`.
    pub fn pins(out_bf16: bool) -> Pins {
        let mut pins = moe_pins("trellis_k3_pmcgx", false);
        pins.activations = BF16_FORM;
        if out_bf16 {
            pins.outputs = BF16_FORM;
        }
        pins
    }

    /// Runs `m` rows of both experts, mixed by `wts`.
    pub fn run(
        &self,
        plan: Plan,
        settings: &Settings,
        m: usize,
        sv_down: &Tensor,
        wts: Option<&[f32]>,
    ) -> Vec<f32> {
        let mut runner = open(plan, settings).unwrap();
        for (i, w) in self.packed.iter().enumerate() {
            let weight = Weight::Packed(self.form, w.clone());
            runner.load_weight((i * 3) as u32, &weight).unwrap();
            runner.load((i * 3 + 1) as u32, self.ones.view()).unwrap();
            let sv = if i == 2 { sv_down } else { &self.ones };
            runner.load((i * 3 + 2) as u32, sv.view()).unwrap();
        }
        let mut inputs = vec![
            Tensor::f32(vec![m, 128], self.x_row.repeat(m)),
            Tensor::u32(vec![m, 2], [0u32, 1].repeat(m)),
        ];
        if let Some(vals) = wts {
            inputs.push(Tensor::f32(vec![m, 2], vals.to_vec()));
        }
        first_out(&mut *runner, &inputs)
    }

    /// Down scales that cancel `raw`, and their channels.
    pub fn cancel(raw: &[f32]) -> (Tensor, Vec<usize>) {
        let (mut sv_vals, mut active) = (vec![0.0f32; 256], Vec::new());
        for (j, &r) in raw[..128].iter().enumerate() {
            if r.abs() > 1e-3 {
                (sv_vals[j], sv_vals[128 + j]) = ((1.0 + 1.0 / 512.0) / r, -1.0 / r);
                active.push(j);
            }
        }
        assert!(active.len() >= 64);
        (Tensor::f32(vec![2, 128], sv_vals), active)
    }

    /// Asserts the BF16 down outputs round to 1 and -1.
    pub fn assert_rounded(down_bf16: &[f32], active: &[usize]) {
        for &j in active {
            assert_eq!((down_bf16[j], down_bf16[128 + j]), (1.0, -1.0), "ch={j}");
        }
    }
}

/// Gated MoE weights in load order, plus F32 references.
pub struct MoeFix {
    pub loads: Vec<Weight>,
    pub ref_w: Vec<Tensor>,
}

impl MoeFix {
    /// Builds packed up/gate/down weights and scales for `spec`.
    pub fn make(
        spec: MoeSpec,
        fname: &str,
        side: u32,
        block_su: bool,
        amps: [f32; 3],
        rng: &mut Noise,
    ) -> Self {
        let (up_n, gate_n) = fname.split_once('+').unwrap_or((fname, fname));
        let (h, f, o) = (spec.hidden, spec.ffn, spec.out_dim);
        let (mut loads, mut ref_w) = (Vec::with_capacity(11), Vec::with_capacity(11));
        for (idx, (name, in_d, out_d)) in [(up_n, h, f), (gate_n, h, f), (up_n, f, o)]
            .into_iter()
            .enumerate()
        {
            let form = named(name).unwrap();
            let buf = pack_cycled([spec.experts, in_d, out_d], name, side, rng);
            let su = if block_su && idx < 2 {
                let mut v = Vec::with_capacity(spec.experts * in_d);
                for _ in 0..spec.experts * in_d / 128 {
                    let s = -(0.005 + rng.draw().abs() * 0.025);
                    v.extend(std::iter::repeat_n(s, 128));
                }
                Tensor::f32(vec![spec.experts, in_d], v)
            } else {
                fill_f32(vec![spec.experts, in_d], amps[0], rng)
            };
            let sv = fill_f32(vec![spec.experts, out_d], amps[1], rng);
            let raw = Tensor::f32(vec![spec.experts, out_d, in_d], form.unpack_all(&buf));
            loads.extend([
                Weight::Packed(form, buf),
                Weight::Floats(su.clone()),
                Weight::Floats(sv.clone()),
            ]);
            ref_w.extend([raw, su, sv]);
        }
        for (on, dim) in [(spec.signs_out, o), (spec.signs_in, h)] {
            if on {
                let sg = fill_f32(vec![dim], amps[2], rng);
                loads.push(Weight::Floats(sg.clone()));
                ref_w.push(sg);
            }
        }
        Self { loads, ref_w }
    }

    /// Loads every weight into `runner` in graph order.
    pub fn load_into(&self, runner: &mut dyn Run) {
        for (i, w) in (0u32..).zip(&self.loads) {
            runner.load_weight(i, w).unwrap();
        }
    }
}

/// The CUDA define block before `#line 1 ` of `step`.
pub fn cuda_preamble(step: &Step) -> &str {
    let Source::Fixed { text, .. } = step.kernel.source() else {
        panic!("{}: expected fixed source", step.kernel.name());
    };
    let cuda = text.0.iter().find(|s| !s.is_empty()).unwrap();
    cuda.split("#line 1 ").next().unwrap_or("")
}

/// A Bf16 device on `plat` with `pins` and `knobs` set.
pub fn bf16_dev(plat: &Platform, pins: Pins, knobs: &[(&str, u64)]) -> Device {
    let mut shape = Knobs::default();
    for &(k, v) in knobs {
        shape.set(k, v).unwrap();
    }
    let recipe = Recipe {
        pins,
        compute: Compute::Bf16,
        shape,
        ..Recipe::default()
    };
    Device::default().on(plat.clone()).with(&recipe)
}

/// `x` times `w` transposed. `dims` is rows, in, out.
pub fn ref_matmul(x: &[f32], w: &[f32], dims: [usize; 3]) -> Vec<f32> {
    let [m, inp, out] = dims;
    let mut want = vec![0.0f32; m * out];
    for r in 0..m {
        for c in 0..out {
            let mut acc = 0.0f32;
            for i in 0..inp {
                acc += x[r * inp + i] * w[c * inp + i];
            }
            want[r * out + c] = acc;
        }
    }
    want
}

/// Packs one dense trellis weight and unpacks its F32 reference.
pub fn make_dense_weight(
    dims: [usize; 2],
    k2: u32,
    book: Codebook,
    side: u32,
    next: impl FnMut() -> u8,
) -> (&'static dyn Load, Vec<f32>, Weight) {
    let [inp, out] = dims;
    let form = form_for_half(k2, book).unwrap();
    let load = named(form.name()).unwrap();
    let mut codes = vec![0u8; inp * out * k2 as usize / 16];
    codes.fill_with(next);
    let bytes = packed(inp, out, side, &codes);
    let w_f32 = form.unpack_all(&bytes);
    (load, w_f32, Weight::Packed(load, bytes))
}

/// RmsNorm feeding two summed Matmuls, for fused dense prep.
pub fn rms_pair() -> Graph {
    let mut g = linear(&[Dim::bounded(Rows, 64)], 512, 256);
    let old_mm = g.nodes.pop().unwrap();
    let [x_id, w_id] = [old_mm.args[0], old_mm.args[1]];
    let (x_ty, w_ty) = (
        g.nodes[x_id.0 as usize].ty.clone(),
        g.nodes[w_id.0 as usize].ty.clone(),
    );
    let nw = push_weight(
        &mut g,
        "nw",
        TensorType::new(vec![x_ty.shape.0[1].clone()], DType::F32),
    );
    let w2 = push_weight(&mut g, "w2", w_ty);
    let normed = add_row(
        &mut g,
        vec![Stage::RmsNorm { eps: 1e-6 }],
        vec![x_id, nw],
        x_ty,
    );
    let mm1 = push_node(&mut g, Op::Matmul, vec![normed, w_id], old_mm.ty.clone());
    let mm2 = push_node(&mut g, Op::Matmul, vec![normed, w2], old_mm.ty.clone());
    g.entries[0].outputs[0].node = add_row(&mut g, vec![Stage::Add], vec![mm1, mm2], old_mm.ty);
    g
}

/// Asserts that `plan` uses none of `rules` or `prefix` entries.
pub fn assert_declined(tag: &str, plan: &Plan, rules: &[&str], prefix: &str) {
    for step in &plan.steps {
        assert!(!rules.contains(&step.rule), "{tag} hit {}", step.rule);
        if let Source::Fixed { entry, .. } = step.kernel.source() {
            assert!(!entry.starts_with(prefix), "{tag} hit {entry}");
        }
    }
}

/// Runs a dense trellis matmul on `target` and checks parity.
pub fn run_dense_check(
    target: &Settings,
    g: &Graph,
    (load, weight, w_f32): (&'static dyn Load, &Weight, &[f32]),
    x_data: Vec<f32>,
    dims: [usize; 3],
    (compute, want_mma, max_off, min_cos): (Compute, bool, f32, f32),
) {
    let [m, inp, _] = dims;
    let want = ref_matmul(&x_data, w_f32, dims);
    let x = Tensor::f32(vec![m, inp], x_data);
    let dev = Device::guess(target)
        .with_compute(compute)
        .pinned(Pins::default().pin("w", load));
    let plan = low(g, m as u64, &dev);
    let hit_mma = plan.steps.iter().any(|s| s.rule == "trellis_mma");
    assert_eq!(hit_mma, want_mma, "{} m={m} mma={hit_mma}", load.name());
    let mut runner = open(plan, target).unwrap();
    runner.load_weight(0, weight).unwrap();
    let got = first_out(&mut *runner, &[x]);
    assert_close(load.name(), &got, &want, (max_off, min_cos));
}
