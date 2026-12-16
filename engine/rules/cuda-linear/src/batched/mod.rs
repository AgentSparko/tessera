//! Coalesced warp-dot batched matmul rule on CUDA.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Shape, Step, T, Tree, load_key, plan_target,
};

const GROUP: usize = 32;
const STEP: usize = 128;
const MAX_MT: usize = 4;
const MAX_GRID_X: usize = i32::MAX as usize;
const MAX_GRID_Y: usize = u16::MAX as usize;

const SRC: &str = include_str!("batched.cu");

tessera_device::device_module!(
    batched_source,
    batched_source_with = Cuda("batched.kernel", SRC, &[])
);

tessera_kernel_registry::knob_table! {
    kernel "cuda_batched" as BatchedTune;
    warps = 4, knob 1..=16;
    cols = 4, knob 1..=8;
    min_blocks = 4, knob 1..=16;
    hw16_min_blocks, knob 1..=16, unset;
    min_grid = 0, knob 0..=2048;
    max_mt = 4, knob 1..=4;
    evict = 0, knob 0..=1;
    hw16 = 1, knob 0..=1;
    u4_min_k = 1024, knob 256..=16384;
    hw16_min_blocks = 6, chip "sm_121";
    min_grid = 96, chip "sm_121";
}

const DOT_ENTRIES: [&str; 3] = [
    "cuda_batched_dot_m1",
    "cuda_batched_dot_m2",
    "cuda_batched_dot_m4",
];

fn dot_mt(m: usize, max_mt: usize) -> usize {
    if m >= 4 && max_mt >= 4 {
        4
    } else if m >= 2 && max_mt >= 2 {
        2
    } else {
        1
    }
}

fn dot_entry(mt: usize) -> &'static str {
    match mt {
        1 => DOT_ENTRIES[0],
        2 => DOT_ENTRIES[1],
        _ => DOT_ENTRIES[2],
    }
}

fn plain_fmt(f: &dyn Stored) -> Option<u8> {
    match f.name() {
        "f32" => Some(0),
        "bf16" => Some(1),
        "f16" => Some(2),
        _ => None,
    }
}

fn slot_fmt(flags: u8, slot: u8) -> u8 {
    (flags >> (slot * 2)) & 3
}

fn flag_bytes(flags: u8, slot: u8, elems: usize) -> f64 {
    (if slot_fmt(flags, slot) == 0 { 4 } else { 2 } * elems) as f64
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_batched",
    sizes = [self.batches, self.m, self.n, self.k],
    work = self.batches * self.m * self.n * self.k,
    accepts = bm_accepts,
    emits = bm_emits,
    needs = needs(Backend::Cuda, 0, self.threads()),
    order = Order::PerConfig,
    source = batched_source_with(dot_entry(self.mt), self.defs()),
    launches = bm_launches,
    load = bm_load,
    load_key = load_key((
        self.batches,
        self.m,
        self.n,
        self.k,
        self.x_div,
        self.mt,
        self.flags,
        self.warps,
        self.cols,
        self.min_blocks,
        [self.evict, self.hw16, self.u4],
    )),
    unproven,
)]
struct CudaBatched {
    batches: usize,
    m: usize,
    n: usize,
    k: usize,
    x_div: usize,
    mt: usize,
    flags: u8,
    warps: usize,
    cols: usize,
    min_blocks: usize,
    evict: bool,
    hw16: bool,
    u4: bool,
}

impl CudaBatched {
    fn threads(self) -> usize {
        self.warps * GROUP
    }

    fn grid(self) -> (usize, usize) {
        let rtiles = self.m.div_ceil(self.mt);
        let groups = self.warps * if self.hw16 { 2 } else { 1 };
        let ctiles = self.n.div_ceil(groups * self.cols);
        (self.batches.saturating_mul(rtiles), ctiles)
    }

    fn defs(self) -> Vec<(&'static str, usize)> {
        let mut out = Vec::new();
        if self.warps != 4 {
            out.push(("BM_WARPS", self.warps));
        }
        if self.cols != 4 {
            out.push(("BM_COLS", self.cols));
        }
        if self.min_blocks != 4 {
            out.push(("BM_MIN_BLK", self.min_blocks));
        }
        if slot_fmt(self.flags, 0) != 0 {
            out.push(("BM_X_FMT", slot_fmt(self.flags, 0) as usize));
        }
        if slot_fmt(self.flags, 1) != 0 {
            out.push(("BM_W_FMT", slot_fmt(self.flags, 1) as usize));
        }
        if slot_fmt(self.flags, 2) != 0 {
            out.push(("BM_Y_FMT", slot_fmt(self.flags, 2) as usize));
        }
        if self.evict {
            out.push(("BM_EVICT", 1));
        }
        if self.hw16 {
            out.push(("BM_HW16", 1));
        }
        if self.u4 {
            out.push(("BM_U4", 1));
        }
        out
    }
}

fn bm_accepts(k: &CudaBatched, i: usize, f: &dyn Stored) -> bool {
    matches!(i, 0 | 1) && plain_fmt(f) == Some(slot_fmt(k.flags, i as u8))
}

fn bm_emits(k: &CudaBatched, f: &dyn Stored) -> bool {
    plain_fmt(f) == Some(slot_fmt(k.flags, 2))
}

fn bm_launches(k: &CudaBatched, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::count(k.x_div),
        Arg::count(k.batches),
    ];
    vec![Launch {
        args,
        shape: Shape::grid(k.grid(), k.threads()),
    }]
}

fn bm_load(k: &CudaBatched, _: usize) -> Option<Load> {
    let (gx, gy) = k.grid();
    let threads = k.threads();
    let x_rows = (k.batches * k.m) / k.x_div.max(1);
    Some(Load {
        threads: gx.saturating_mul(gy).saturating_mul(threads),
        group: threads,
        trips: k.k.div_ceil(STEP) as f64,
        reads: vec![
            flag_bytes(k.flags, 0, x_rows.saturating_mul(k.k)),
            flag_bytes(
                k.flags,
                1,
                k.batches.saturating_mul(k.n).saturating_mul(k.k),
            ),
        ],
        written: flag_bytes(
            k.flags,
            2,
            k.batches.saturating_mul(k.m).saturating_mul(k.n),
        ),
        flight: 512.0,
        ..Load::default()
    })
}

fn propose_batched(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let s: tessera_linear::BatchedSite = tessera_linear::match_batched(tree, at)?;
    let (x, w, len, batches, m, n, k, x_div) = (s.x, s.w, s.len, s.batches, s.m, s.n, s.k, s.x_div);
    if u32::try_from(m.saturating_add(MAX_MT)).is_err()
        || u32::try_from(n).is_err()
        || u32::try_from(k.saturating_add(2 * STEP)).is_err()
        || u32::try_from(x_div).is_err()
        || u32::try_from(batches).is_err()
    {
        return None;
    }
    let node = tree.node(at);
    let wn = tree.node(w);
    let x_fmt = plain_fmt(tree.node(x).form)?;
    let w_fmt = plain_fmt(wn.form)?;
    let y_fmt = plain_fmt(node.form)?;
    let flags = x_fmt | (w_fmt << 2) | (y_fmt << 4);
    let same_half = x_fmt != 0 && x_fmt == w_fmt;

    let tune = BatchedTune::at(&tree.knobs, plan_target(tree, m));
    let mt = dot_mt(m, tune.max_mt());
    let hw16 = same_half && k == STEP && tune.hw16() != 0;
    let u4 = !hw16 && same_half && k >= tune.u4_min_k() && k.is_multiple_of(8);
    let warps = tune.warps();
    let groups = warps * if hw16 { 2 } else { 1 };
    let rtiles = m.div_ceil(mt);
    let mut cols = tune.cols();
    let min_grid = tune.min_grid();
    while cols > 1
        && batches
            .saturating_mul(rtiles)
            .saturating_mul(n.div_ceil(groups * cols))
            < min_grid
    {
        cols = cols.div_ceil(2);
    }
    let min_blocks = if hw16 {
        tune.hw16_min_blocks().unwrap_or_else(|| tune.min_blocks())
    } else {
        tune.min_blocks()
    };
    let kernel = CudaBatched {
        batches,
        m,
        n,
        k,
        x_div,
        mt,
        flags,
        warps,
        cols,
        min_blocks,
        evict: tune.evict() != 0,
        hw16,
        u4,
    };
    let (gx, gy) = kernel.grid();
    if gx == 0 || gy == 0 || gx > MAX_GRID_X || gy > MAX_GRID_Y {
        return None;
    }
    Some(vec![Draft::new(kernel, [x, w], len)])
}

cuda_rule!("cuda_batched", propose_batched);
