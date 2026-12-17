//! ReLU^2-fused MXFP8 decode GEMV rule.

use crate::plain_bf16;
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_linear::io::{weight_x_accepts, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Draft, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Term, Tree, load_key, plan_target,
};

const MXFP8_GEMV: &str = include_str!("mxfp8_gemv.cu");
const WARPS: usize = 8;
const SMEM_U32_PER_WARP: usize = 136;
const RELU2_SMEM: usize = (WARPS * SMEM_U32_PER_WARP) * 4;

pub(crate) const MAX_N: usize = (u32::MAX as usize) - 16;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 1024;

pub(crate) fn check_bounds(n: usize, k: usize) -> Option<()> {
    if n == 0 || n > MAX_N || !(256..=MAX_K).contains(&k) || !k.is_multiple_of(256) {
        return None;
    }
    u32::try_from(n).ok()?;
    u32::try_from(k).ok()?;
    let groups = n.div_ceil(WARPS);
    u32::try_from(groups).ok()?;
    let nblk = k / 32;
    let row_bytes = nblk.checked_mul(33)?;
    n.checked_mul(row_bytes)?;
    k.checked_mul(4)?;
    n.checked_mul(4)?;
    Some(())
}

tessera_device::device_module!(
    mxfp8_gemv_source,
    mxfp8_gemv_source_with = Cuda("mxfp8_gemv.kernel", MXFP8_GEMV, crate::LINEAR_UTIL)
);

tessera_kernel_registry::knob_table! {
    kernel "fast_gemv_mxfp8_relu2" as Relu2Tune;
    min_blocks, knob 1..=16, unset;
    load_hint, knob 0..=2, unset;
    load_hint = 1, chip "sm_121";
    unroll, knob 1..=8, unset;
    unroll = 1, chip "sm_121";
}

/// 8-warp chunk-tiled MXFP8 decode GEMV with fused ReLU^2 epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_gemv_mxfp8_relu2",
    sizes = [1, self.n, self.k],
    work = self.n * self.k,
    accepts = weight_x_accepts(input, self.x_bf16, self.form, form),
    emits = x_accepts(self.y_bf16, form),
    needs = needs(Backend::Cuda, RELU2_SMEM, WARPS * 32),
    order = Order::PerConfig,
    source = relu2_source(self),
    launches = relu2_launches,
    shape = Shape::Grid {
        across: self.n.div_ceil(WARPS),
        down: 1,
        threads: WARPS * 32,
    },
    load = relu2_load,
    load_key = load_key((
        self.n, self.k, self.min_blocks, self.load_hint, self.unroll,
        self.x_bf16, self.y_bf16, self.mid_bf16, self.form.name(),
    )),
    unproven,
    pdl,
)]
struct Mxfp8GemvRelu2 {
    n: usize,
    k: usize,
    min_blocks: Option<u32>,
    load_hint: Option<u32>,
    unroll: Option<u32>,
    x_bf16: bool,
    y_bf16: bool,
    mid_bf16: bool,
    form: &'static dyn Stored,
}

fn relu2_source(k: &Mxfp8GemvRelu2) -> Source {
    let mut defs = Vec::new();
    if let Some(mb) = k.min_blocks {
        defs.push(("GEMV_MXFP8_RELU2_BLK", mb as usize));
    }
    if let Some(lh) = k.load_hint {
        defs.push(("GEMV_MXFP8_RELU2_LOAD", lh as usize));
    }
    if let Some(u) = k.unroll {
        defs.push(("GEMV_MXFP8_RELU2_UNROLL", u as usize));
    }
    let mut defs = io_defs(defs, k.x_bf16, k.y_bf16, false);
    if k.mid_bf16 {
        defs.push(("MID_BF16", 1));
    }
    if k.k.is_multiple_of(512) {
        defs.push(("GEMV_MXFP8_NO_T256", 1));
    }
    mxfp8_gemv_source_with("tessera_gemv_mxfp8_relu2", defs)
}

fn relu2_load(k: &Mxfp8GemvRelu2, _: usize) -> Option<Load> {
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let held = if k.x_bf16 { 42.0 } else { 53.0 };
    let groups = k.n.div_ceil(WARPS);
    let group = WARPS * 32;
    Some(Load {
        threads: groups * group,
        group,
        trips: (k.k as f64 / 512.0).max(1.0),
        trip: Ops {
            float: 20.0,
            int: 20.0,
            loads: 1.5,
            width: 16.0,
            fresh: 1.0,
            shared: 1.0,
            held,
            e4m3: 16.0,
            ..Ops::default()
        },
        reads: vec![k.form.bytes(k.n * k.k) as f64, (x_elem * k.k) as f64],
        written: (y_elem * k.n) as f64,
        flight: 256.0,
        group_bytes: RELU2_SMEM as f64,
    })
}

fn relu2_launches(k: &Mxfp8GemvRelu2, step: &Step) -> Vec<Launch> {
    vec![Launch::plain(step, &[k.n, k.k], k.shape().expect("a grid"))]
}

/// Matches `ReLU^2` or `ReLU(cap * tanh(x / cap))^2` over an unshared matmul.
pub(crate) fn match_clamped_relu2(tree: &Tree, at: T) -> Option<(T, bool, u32)> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) || node.args.len() != 2 || node.args[0] != node.args[1]
    {
        return None;
    }
    let relu = node.args[0];
    let rnode = tree.node(relu);
    if !tree.joins_square(relu) || rnode.term != Term::Stage(Stage::Act(Act::Relu)) {
        return None;
    }
    let relu_bf16 = plain_bf16(rnode.form)?;
    let &src = rnode.args.first()?;
    let (mat, clamp_bits) = match tessera_lower::sites::Coded::softcap(tree, src) {
        Some((x, cap)) => (x, cap.to_bits()),
        None => (src, 0),
    };
    if tree.root(mat) || tree.node(mat).term != Term::Op(Op::Matmul) {
        return None;
    }
    let mat_bf16 = plain_bf16(tree.node(mat).form)?;
    Some((mat, mat_bf16 || relu_bf16, clamp_bits))
}

/// Matches plain `ReLU^2` over an unshared matmul, returning `(mat, mid_bf16)`.
pub(crate) fn match_relu2(tree: &Tree, at: T) -> Option<(T, bool)> {
    match_clamped_relu2(tree, at)
        .filter(|&(_, _, c)| c == 0)
        .map(|(m, b, _)| (m, b))
}

/// Validates a single-row MXFP8 matmul leaf with f32/bf16 IO.
fn mxfp8_vec_site(tree: &Tree, mat: T) -> Option<(T, T, usize, usize, bool, &'static dyn Stored)> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if tree.elements(x) != k || !tree.leaf(w) {
        return None;
    }
    check_bounds(n, k)?;
    let wform = tree.node(w).form;
    if wform.name() != "mxfp8" {
        return None;
    }
    plain_bf16(node.form)?;
    let x_bf16 = plain_bf16(tree.node(x).form)?;
    Some((x, w, n, k, x_bf16, wform))
}

fn propose_mxfp8_gemv_relu2(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = plain_bf16(tree.node(at).form)?;
    let (mat, mid_bf16) = match_relu2(tree, at)?;
    let (x, w, n, k, x_bf16, form) = mxfp8_vec_site(tree, mat)?;
    let tune = Relu2Tune::at(&tree.knobs, plan_target(tree, 1));
    let kernel = Mxfp8GemvRelu2 {
        n,
        k,
        min_blocks: tune.min_blocks().map(|v| v as u32),
        load_hint: tune.load_hint().map(|v| v as u32),
        unroll: tune.unroll().map(|v| v as u32),
        x_bf16,
        y_bf16,
        mid_bf16,
        form,
    };
    Some(vec![Draft::new(kernel, [x, w], n)])
}

cuda_rule!("fast_gemv_mxfp8_relu2", propose_mxfp8_gemv_relu2);
