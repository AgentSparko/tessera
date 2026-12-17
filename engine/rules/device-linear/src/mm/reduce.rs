//! Split-K reduction kernel and shared matmul draft helper.

use super::linear_source_with;
use crate::epi::{has_bias2, has_other, rocm_o_bf16};
use crate::{Backend, io_defs, needs};
use tessera_device::epilogue::{self, EPI_ROW_SCALE_ADD};
use tessera_graph::Order;
use tessera_linear::io::{RocmSource, epi_accepts, push_epi_reads, rocm_needs, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T};

/// Deterministic split-K reduction and matmul epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm.is_some() { "rocm_mm_reduce" } else { "fast_mm_reduce" },
    sizes = [self.m, self.n, self.ks],
    work = self.m * self.n * self.ks,
    accepts = mm_red_accepts,
    emits = x_accepts(self.y_bf16, form),
    needs = mm_red_needs(self),
    order = Order::PerConfig,
    source = red_source(self),
    launches = mm_red_launches,
    load = mm_red_load,
    load_key = tessera_lower::load_key((
        self.m, self.n, self.ks, self.mode, self.rocm.is_some(), self.min_blocks,
        (self.y_bf16, self.o_bf16),
    )),
    unproven,
)]
pub(super) struct FastMmReduce {
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) ks: usize,
    pub(super) mode: u32,
    pub(super) rocm: RocmSource,
    pub(super) min_blocks: Option<u32>,
    pub(super) y_bf16: bool,
    pub(super) o_bf16: bool,
}

fn red_source(r: &FastMmReduce) -> tessera_lower::Source {
    if let Some(src) = r.rocm.0 {
        return tessera_lower::Source::rocm(src, "rocm_mm_reduce");
    }
    let rsa = epilogue::code(r.mode) == EPI_ROW_SCALE_ADD;
    let blk = r.min_blocks.map(|v| ("MM_RED_BLK", v as usize));
    let mut defs = io_defs(blk, false, r.y_bf16, r.o_bf16);
    let entry = if rsa {
        defs.push(("MM_ROW_SCALE_ADD", 1));
        "tessera_mm_reduce_rsa"
    } else {
        "tessera_mm_reduce"
    };
    linear_source_with(entry, defs)
}

fn mm_red_accepts(r: &FastMmReduce, input: usize, form: &dyn Stored) -> bool {
    if input >= 1 {
        epi_accepts(r.mode, input, 1, r.o_bf16, form)
    } else {
        form.name() == "f32"
    }
}

fn mm_red_threads(r: &FastMmReduce) -> usize {
    if r.rocm.is_some() {
        let total = r.m * r.n;
        if total <= 2048 {
            32
        } else if total <= 8192 {
            64
        } else {
            256
        }
    } else {
        256
    }
}

fn mm_red_needs(r: &FastMmReduce) -> Needs {
    let threads = mm_red_threads(r);
    if r.rocm.is_some() {
        rocm_needs(0, threads, false)
    } else {
        needs(Backend::Cuda, 0, threads)
    }
}

fn mm_red_load(r: &FastMmReduce, _: usize) -> Option<Load> {
    let threads = mm_red_threads(r);
    let mut reads = vec![(4 * r.ks * r.m * r.n) as f64];
    push_epi_reads(&mut reads, r.mode, r.o_bf16, r.m, r.n);
    Some(Load {
        threads: (r.m * r.n).div_ceil(threads) * threads,
        group: threads,
        trips: r.ks as f64,
        reads,
        written: (if r.y_bf16 { 2 } else { 4 } * r.m * r.n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn mm_red_launches(r: &FastMmReduce, step: &Step) -> Vec<Launch> {
    let threads = mm_red_threads(r);
    let shape = Shape::grid(((r.m * r.n).div_ceil(threads), 1), threads);
    let pick = |ok, i| step.read(if ok { i } else { 0 });
    let args = vec![
        step.read(0),
        pick(has_other(r.mode), 1),
        pick(has_bias2(r.mode), 2),
        step.out(),
        Arg::count(r.m),
        Arg::count(r.n),
        Arg::count(r.ks),
        Arg::value(&r.mode),
    ];
    crate::one_launch(args, shape)
}

/// Drafts a matmul and, when split, its reduction.
#[allow(clippy::too_many_arguments)]
pub fn mm_draft<K: Kernel + 'static>(
    mm: K,
    [m, n]: [usize; 2],
    [x, w]: [T; 2],
    ks: usize,
    mode: u32,
    [other, bias2]: [Option<T>; 2],
    [y_bf16, o_bf16]: [bool; 2],
    rocm: RocmSource,
) -> Vec<Draft> {
    if ks > 1 {
        let red = FastMmReduce {
            m,
            n,
            ks,
            mode,
            rocm,
            min_blocks: None,
            y_bf16,
            o_bf16: o_bf16 || (rocm.is_some() && rocm_o_bf16(mode)),
        };
        let red_reads = [Read::Draft(0)]
            .into_iter()
            .chain(other.map(Read::Node))
            .chain(bias2.map(Read::Node));
        return vec![
            Draft::new(mm, [x, w], ks * m * n),
            Draft::new(red, red_reads, m * n),
        ];
    }
    let reads = [x, w].into_iter().chain(other).chain(bias2);
    vec![Draft::new(mm, reads, m * n)]
}
