//! Multi-output ROCm Q8_0 prefill WMMA GEMM sharing one activation matrix.

use super::{THREADS, rocm_text};
use crate::bf16_multi::{MultiPf, find_group_for, multi_draft, plain_bf16};
use tessera_device::{Backend, cuda_prefixed, needs, rocm_rule};
use tessera_graph::Order;
use tessera_lower::{Draft, GUESS, Kernel, Launch, Load, Needs, Source, Step, T, Tree};

const BK: usize = 64;
const TILE_R64X128: u8 = 0;
const TILE_R16X64: u8 = 1;
const TILE_R16X32: u8 = 2;

tessera_lower::knob_table! {
    kernel "rocm_q8_multi_pf" as Q8MultiPfTune;
    min_m = 32, knob 16..=4096;
    small_min_m = 5, knob 5..=32;
    small_max_m = 16, knob 0..=32;
    narrow_max_n = 2048, knob 0..=32768;
    min_total_n = 512, knob 128..=32768;
    group_m = 4, knob 1..=16;
    nt_min_mib = 16, knob 0..=1024;
    waves_per_eu, knob 1..=16, unset;
}

/// Fused sibling ROCm Q8_0 prefill WMMA GEMMs sharing one input.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_q8_multi_pf",
    sizes = [self.pf.rows, self.pf.g.total_n(), self.pf.k],
    work = self.pf.rows * self.pf.g.total_n() * self.pf.k,
    guess = GUESS * 0.10,
    order = Order::PerConfig,
    needs = Needs { tile: true, ..needs(Backend::Rocm, self.smem(), self.threads()) },
    accepts = match input {
        0 => plain_bf16(form) == Some(self.pf.x_bf16),
        i if i <= self.pf.g.count() => form.name() == "q8_0",
        _ => false,
    },
    emits = plain_bf16(form) == Some(self.pf.g.y_bf16(0)),
    emits_at = output < self.pf.g.count() && plain_bf16(form) == Some(self.pf.g.y_bf16(output)),
    source = Source::rocm(
        cuda_prefixed(rocm_text(), self.pf.waves.map(|v| ("Q8PF_WAVES", v))),
        self.entry(),
    ),
    launches = mpf_launches,
    shape = self.pf.shape(self.bm(), self.bn(), self.threads()),
    load = mpf_load,
    load_key = self.pf.load_key(),
)]
struct Q8MultiPf {
    pf: MultiPf,
}

impl Q8MultiPf {
    fn bm(self) -> usize {
        if self.pf.tile == TILE_R64X128 { 64 } else { 16 }
    }

    fn bn(self) -> usize {
        match self.pf.tile {
            TILE_R64X128 => 128,
            TILE_R16X64 => 64,
            _ => 32,
        }
    }

    fn threads(self) -> usize {
        match self.pf.tile {
            TILE_R64X128 => THREADS,
            TILE_R16X64 => 128,
            _ => 64,
        }
    }

    fn smem(self) -> usize {
        (self.bm() + self.bn()) * BK * 2
    }

    fn entry(self) -> &'static str {
        match (self.pf.tile, self.pf.x_bf16) {
            (TILE_R64X128, false) => "rocm_q8mpf_r64x128",
            (TILE_R64X128, true) => "rocm_q8mpf_r64x128_bf16x",
            (TILE_R16X64, false) => "rocm_q8mpf_r16x64",
            (TILE_R16X64, true) => "rocm_q8mpf_r16x64_bf16x",
            (_, false) => "rocm_q8mpf_r16x32",
            (_, true) => "rocm_q8mpf_r16x32_bf16x",
        }
    }
}

fn mpf_launches(k: &Q8MultiPf, step: &Step) -> Vec<Launch> {
    k.pf.launch(step, k.bm(), k.bn(), k.threads())
}

fn mpf_load(k: &Q8MultiPf, _: usize) -> Option<Load> {
    k.pf.load(
        (k.bm(), k.bn(), k.threads(), BK),
        (k.pf.g.total_n() * (k.pf.k / 32) * 34) as f64,
        k.smem(),
    )
}

fn propose_q8_multi_pf(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !tree.chip.starts_with("gfx11") && !tree.chip.starts_with("gfx12") {
        return None;
    }
    let group = find_group_for(tree, at, "q8_0", BK, usize::MAX, false)?;
    if group.len() < 2 {
        return None;
    }
    let total_n: usize = group.iter().map(|s| s.n).sum();
    let rows = group[0].rows;
    let tune = Q8MultiPfTune::at(&tree.knobs, crate::plan_target(tree, rows));
    let is_small = rows >= tune.small_min_m() && rows <= tune.small_max_m();
    if (!is_small && rows < tune.min_m()) || total_n < tune.min_total_n() {
        return None;
    }
    let tile = if !is_small {
        TILE_R64X128
    } else if total_n <= tune.narrow_max_n() {
        TILE_R16X32
    } else {
        TILE_R16X64
    };
    let group_m = if is_small { 1 } else { tune.group_m() };
    let (pf, reads) = MultiPf::from_sites(
        &group,
        tile,
        group_m,
        tune.nt_min_mib(),
        tune.waves_per_eu(),
    );
    Some(vec![multi_draft(Q8MultiPf { pf }, reads, &group)])
}

rocm_rule!("rocm_q8_multi_pf", propose_q8_multi_pf);
