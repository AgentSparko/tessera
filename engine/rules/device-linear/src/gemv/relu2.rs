//! ROCm cooperative BF16 GEMV with a softcapped squared ReLU.

use super::{
    GemvKind, R4_ROWS, R4_SMEM, R4_STEP, RocmBf16Tune, rocm_bf16_kind, rocm_gemv_source, rocm_trip,
};
use crate::{Backend, gemv_launch, gemv_load_for, needs, plan_target, rocm_rule};
use tessera_device::form_bf16;
use tessera_graph::{Act, Order, Stage};
use tessera_linear::io::{THREADS, weight_x_accepts, x_accepts};
use tessera_lower::form::BF16_FORM;
use tessera_lower::sites::Coded;
use tessera_lower::{Draft, Kernel, Launch, Load, Shape, Source, Step, T, Term, Tree};

pub(super) const NAME: &str = "rocm_gemv_bf16_relu2";

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = NAME,
    sizes = [1, self.n, self.k],
    work = self.n * self.k,
    accepts = weight_x_accepts(input, self.x_bf16, BF16_FORM, form),
    emits = x_accepts(self.y_bf16, form),
    needs = needs(Backend::Rocm, R4_SMEM, THREADS),
    order = Order::PerConfig,
    source = relu2_source(self),
    launches = relu2_launches,
    shape = Shape::grid((self.groups, 1), THREADS),
    load = relu2_load,
    load_key = tessera_lower::load_key((
        self.n, self.k, self.groups, self.waves, self.x_bf16, self.y_bf16,
        self.mid_bf16, self.inv.to_bits(), self.cap.to_bits(),
    )),
    unproven,
)]
struct ClampedRelu2 {
    n: usize,
    k: usize,
    groups: usize,
    waves: Option<usize>,
    x_bf16: bool,
    y_bf16: bool,
    mid_bf16: bool,
    inv: f32,
    cap: f32,
}

fn relu2_source(k: &ClampedRelu2) -> Source {
    let entry = match (k.x_bf16, k.y_bf16) {
        (false, false) => NAME,
        (false, true) => "rocm_gemv_bf16_relu2_y",
        (true, false) => "rocm_gemv_bf16_relu2_x",
        (true, true) => "rocm_gemv_bf16_relu2_xy",
    };
    let waves = k.waves.map(|w| ("ROCM_GEMV_WAVES", w));
    Source::rocm(
        tessera_device::cuda_prefixed(rocm_gemv_source(), waves),
        entry,
    )
}

fn relu2_launches(k: &ClampedRelu2, step: &Step) -> Vec<Launch> {
    let act = (u32::from(k.mid_bf16), k.inv, k.cap);
    gemv_launch(k.shape().expect("a grid"), k.n, k.k, Some(act), step)
}

fn relu2_load(k: &ClampedRelu2, _: usize) -> Option<Load> {
    let passes = k.n.div_ceil(R4_ROWS).div_ceil(k.groups);
    let trips = (k.k as f64 / R4_STEP).max(1.0) * passes as f64;
    gemv_load_for(
        BF16_FORM,
        [k.n, k.k],
        [k.groups, THREADS],
        trips,
        rocm_trip(8.0, 4.0, 0.0, 0.0),
        [if k.x_bf16 { 2 } else { 4 }, if k.y_bf16 { 2 } else { 4 }],
    )
}

fn clamped_relu2(tree: &Tree, at: T) -> Option<(T, f32, f32)> {
    let node = tree.node(at);
    let &[r, other] = node.args.as_slice() else {
        return None;
    };
    if node.term != Term::Stage(Stage::Mul) || r != other || !tree.joins_square(r) {
        return None;
    }
    let relu = tree.node(r);
    if relu.term != Term::Stage(Stage::Act(Act::Relu)) {
        return None;
    }
    form_bf16(relu.form)?;
    let cap = relu.args[0];
    let (mat, scale) = Coded::softcap(tree, cap)?;
    let tanh = tree.node(cap).args[0];
    let scaled = tree.node(tanh).args[0];
    let Term::Stage(Stage::Scale(inv)) = tree.node(scaled).term else {
        return None;
    };
    (!tree.root(mat)).then_some((mat, inv, scale))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (mat, inv, cap) = clamped_relu2(tree, at)?;
    let site = tessera_linear::check_mm_base_f16(tree, mat, false, 1)?.ok()?;
    let (n, k) = (site.n, site.k);
    if site.m != 1 || site.form.name() != "bf16" || !k.is_multiple_of(8) {
        return None;
    }
    u32::try_from(n).ok()?;
    u32::try_from(k).ok()?;
    let tune = RocmBf16Tune::at(&tree.knobs, plan_target(tree, 1));
    if rocm_bf16_kind(&tune, n, k) != GemvKind::Bf16R4 {
        return None;
    }
    let kernel = ClampedRelu2 {
        n,
        k,
        groups: n.div_ceil(R4_ROWS).min(tune.max_groups()),
        waves: tune.waves_per_eu(),
        x_bf16: form_bf16(tree.node(site.x).form)?,
        y_bf16: form_bf16(tree.node(at).form)?,
        mid_bf16: form_bf16(tree.node(mat).form)?,
        inv,
        cap,
    };
    Some(vec![Draft::new(kernel, [site.x, site.w], n)])
}

rocm_rule!("rocm_gemv_bf16_relu2", propose);
