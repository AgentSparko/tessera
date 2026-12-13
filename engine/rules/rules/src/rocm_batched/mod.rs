//! RDNA 3/3.5/4 ROCm WMMA and tiled batched matmul rule.

use tessera_device::{Backend, needs, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree,
};

const THREADS: usize = 128;
const SRC: &str = include_str!("batched.cu");

tessera_device::device_module!(rocm_batched_src = Rocm("rocm_batched.kernel", SRC));

fn fmt_code(form: &dyn Stored) -> Option<u8> {
    match form.name() {
        "f32" => Some(0),
        "bf16" => Some(1),
        "f16" => Some(2),
        _ => None,
    }
}

fn fmt_name(code: u8) -> &'static str {
    match code {
        1 => "bf16",
        2 => "f16",
        _ => "f32",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum BatchedMode {
    F32,
    F16,
    Bf16,
}

/// RDNA 3/3.5/4 tiled or WMMA batched matmul kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_batched",
    sizes = [self.batches, self.m, self.n, self.k],
    work = self.batches * self.m * self.n * self.k,
    accepts = bm_accepts,
    emits = form.name() == fmt_name(self.fmts[2]),
    needs = Needs {
        tile: self.mode != BatchedMode::F32,
        ..needs(Backend::Rocm, self.smem(), THREADS)
    },
    order = Order::PerConfig,
    source = bm_source(self),
    launches = bm_launches,
    shape = Shape::grid(self.grid(), THREADS),
    load = bm_load,
    load_key = tessera_lower::load_key((
        self.batches, self.m, self.n, self.k, self.x_div, self.fmts, self.mode,
    )),
    unproven,
)]
struct RocmBatched {
    batches: usize,
    m: usize,
    n: usize,
    k: usize,
    x_div: usize,
    /// `[x_fmt, w_fmt, y_fmt]`: 0=f32, 1=bf16, 2=f16.
    fmts: [u8; 3],
    mode: BatchedMode,
}

impl RocmBatched {
    fn tile(self) -> (usize, usize) {
        if self.mode == BatchedMode::F32 {
            (32, 32)
        } else if self.m <= 32 {
            (32, 64)
        } else {
            (64, 64)
        }
    }

    fn entry(self) -> &'static str {
        match (self.mode, self.tile().0) {
            (BatchedMode::F32, _) => "rocm_batched_f32_r32",
            (BatchedMode::F16, 32) => "rocm_batched_f16_r32",
            (BatchedMode::F16, _) => "rocm_batched_f16_r64",
            (BatchedMode::Bf16, 32) => "rocm_batched_bf16_r32",
            (BatchedMode::Bf16, _) => "rocm_batched_bf16_r64",
        }
    }

    fn smem(self) -> usize {
        if self.mode == BatchedMode::F32 {
            2 * 32 * 33 * 4
        } else {
            let (bm, bn) = self.tile();
            2 * (bm + bn) * 32 * 2
        }
    }

    fn grid(self) -> (usize, usize) {
        let (bm, bn) = self.tile();
        (self.n.div_ceil(bn), self.batches * self.m.div_ceil(bm))
    }
}

fn bm_accepts(k: &RocmBatched, input: usize, form: &dyn Stored) -> bool {
    matches!(input, 0 | 1) && form.name() == fmt_name(k.fmts[input])
}

fn bm_source(k: &RocmBatched) -> Source {
    Source::rocm(rocm_batched_src(), k.entry())
}

fn bm_launches(k: &RocmBatched, step: &Step) -> Vec<Launch> {
    let fmts = u32::from(k.fmts[0]) | (u32::from(k.fmts[1]) << 2) | (u32::from(k.fmts[2]) << 4);
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::count(k.x_div),
        Arg::count(k.batches),
        Arg::value(&fmts),
    ];
    vec![Launch {
        args,
        shape: Shape::grid(k.grid(), THREADS),
    }]
}

fn bm_load(k: &RocmBatched, _: usize) -> Option<Load> {
    let (gx, gy) = k.grid();
    let elem = |f: u8| if f == 0 { 4 } else { 2 };
    let x_rows = (k.batches * k.m) / k.x_div.max(1);
    let mut load = Load {
        threads: gx * gy * THREADS,
        group: THREADS,
        trips: k.k.div_ceil(32) as f64,
        reads: vec![
            (elem(k.fmts[0]) * x_rows * k.k) as f64,
            (elem(k.fmts[1]) * k.batches * k.n * k.k) as f64,
        ],
        written: (elem(k.fmts[2]) * k.batches * k.m * k.n) as f64,
        flight: 512.0,
        group_bytes: k.smem() as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let tessera_linear::BatchedSite {
        x,
        w,
        len,
        batches,
        m,
        n,
        k,
        x_div,
    } = tessera_linear::match_batched(tree, at)?;
    if m.min(n).min(k) < 16
        || [m, n, k, x_div, batches]
            .into_iter()
            .any(|v| u32::try_from(v).is_err())
    {
        return None;
    }
    let fmts = [
        fmt_code(tree.node(x).form)?,
        fmt_code(tree.node(w).form)?,
        fmt_code(tree.node(at).form)?,
    ];
    let mode = if fmts[0] == 2 || fmts[1] == 2 || (fmts[0] == 0 && fmts[1] == 0 && fmts[2] == 2) {
        BatchedMode::F16
    } else if fmts[0] == 1 || fmts[1] == 1 || fmts[2] == 1 || tree.compute_at(at) == Compute::Bf16 {
        BatchedMode::Bf16
    } else {
        BatchedMode::F32
    };
    let kernel = RocmBatched {
        batches,
        m,
        n,
        k,
        x_div,
        fmts,
        mode,
    };
    Some(vec![Draft::new(kernel, [x, w], len)])
}

rocm_rule!("rocm_batched", propose);
