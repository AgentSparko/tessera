//! Narrow-N ROCm Q8_0 prefill WMMA GEMM.

mod multi;

use crate::bf16_multi::{match_site, plain_bf16};
use tessera_device::{Backend, cuda_prefixed, needs, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
    load_key,
};

const SRC: &str = include_str!("q8_pf.cu");
const BN: usize = 256;
const BK: usize = 32;
pub(super) const THREADS: usize = 256;

tessera_device::device_module!(pub(super) rocm_text = Rocm("q8_pf.kernel", SRC, &[]));

tessera_lower::knob_table! {
    kernel "rocm_q8_pf" as Q8PfTune;
    min_m = 32, knob 16..=4096;
    max_n = 256, knob 64..=1024;
    min_k = 2048, knob 256..=131072;
    m32_min_m = 641, knob 16..=8192;
    m64_min_m = 3073, knob 16..=16384;
    waves_per_eu, knob 1..=16, unset;
}

/// Narrow-N ROCm Q8_0 prefill WMMA GEMM.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_q8_pf",
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.12,
    order = Order::PerConfig,
    needs = q8pf_needs(self),
    accepts = q8pf_accepts,
    emits = q8pf_emits,
    source = q8pf_source(self),
    launches = q8pf_launches,
    shape = q8pf_shape(self),
    load = q8pf_load,
    load_key = load_key((
        (self.m, self.n, self.k, self.bm, self.x_bf16, self.y_bf16),
        (self.mode, self.waves),
    )),
)]
struct Q8Pf {
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    x_bf16: bool,
    y_bf16: bool,
    mode: u32,
    a: f32,
    b: f32,
    waves: Option<usize>,
}

fn q8pf_smem(bm: usize) -> usize {
    (bm + BN) * BK * 2
}

fn q8pf_needs(k: &Q8Pf) -> Needs {
    needs(Backend::Rocm, q8pf_smem(k.bm), THREADS)
}

fn q8pf_shape(k: &Q8Pf) -> Shape {
    Shape::grid((k.n.div_ceil(BN), k.m.div_ceil(k.bm)), THREADS)
}

fn q8pf_source(k: &Q8Pf) -> Source {
    let entry = match (k.bm, k.x_bf16) {
        (16, false) => "rocm_q8_pf_bn256_m16",
        (16, true) => "rocm_q8_pf_bn256_m16_bf16x",
        (32, false) => "rocm_q8_pf_bn256_m32",
        (32, true) => "rocm_q8_pf_bn256_m32_bf16x",
        (_, false) => "rocm_q8_pf_bn256_m64",
        (_, true) => "rocm_q8_pf_bn256_m64_bf16x",
    };
    let text = cuda_prefixed(rocm_text(), k.waves.map(|v| ("Q8PF_WAVES", v)));
    Source::rocm(text, entry)
}

fn q8pf_accepts(k: &Q8Pf, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => plain_bf16(form) == Some(k.x_bf16),
        1 => form.name() == "q8_0",
        _ => false,
    }
}

fn q8pf_emits(k: &Q8Pf, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.y_bf16)
}

fn q8pf_launches(k: &Q8Pf, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::value(&k.mode),
        Arg::value(&k.a),
        Arg::value(&k.b),
        Arg::count(usize::from(k.y_bf16)),
    ];
    vec![Launch {
        args,
        shape: q8pf_shape(k),
    }]
}

fn q8pf_load(k: &Q8Pf, _: usize) -> Option<Load> {
    let gx = k.n.div_ceil(BN);
    let gy = k.m.div_ceil(k.bm);
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let x_bytes = (gx * k.m * k.k * x_elem) as f64;
    let w_bytes = (k.n * (k.k / 32) * 34) as f64;
    Some(Load {
        threads: gx * gy * THREADS,
        group: THREADS,
        trips: (k.k / BK) as f64,
        reads: vec![x_bytes, w_bytes],
        written: (k.m * k.n * y_elem) as f64,
        flight: 512.0,
        group_bytes: q8pf_smem(k.bm) as f64,
        trip: Ops {
            fresh: 1.0,
            ..Ops::default()
        },
    })
}

fn propose_q8_pf(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !tree.chip.starts_with("gfx11") && !tree.chip.starts_with("gfx12") {
        return None;
    }
    let s = match_site(tree, at, None, "q8_0", 32, usize::MAX, false)?;
    let tune = Q8PfTune::at(&tree.knobs, crate::plan_target(tree, s.rows));
    if s.rows < tune.min_m() || s.n > tune.max_n() || s.k < tune.min_k() {
        return None;
    }
    let bm = if s.rows >= tune.m64_min_m() {
        64
    } else if s.rows >= tune.m32_min_m() {
        32
    } else {
        16
    };
    let kernel = Q8Pf {
        m: s.rows,
        n: s.n,
        k: s.k,
        bm,
        x_bf16: s.x_bf16,
        y_bf16: s.y_bf16,
        mode: s.mode,
        a: s.a,
        b: s.b,
        waves: tune.waves_per_eu(),
    };
    Some(vec![Draft::new(
        kernel,
        vec![Read::Node(s.x), Read::Node(s.w)],
        s.rows * s.n,
    )])
}

rocm_rule!("rocm_q8_pf", propose_q8_pf);
