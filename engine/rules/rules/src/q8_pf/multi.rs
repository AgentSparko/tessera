//! Multi-output ROCm Q8_0 prefill WMMA GEMM sharing one activation matrix.

use super::{THREADS, rocm_text};
use crate::bf16_multi::{MultiGroup, find_group_for, multi_draft, plain_bf16};
use tessera_device::{Backend, cuda_prefixed, needs, rocm_rule};
use tessera_graph::Order;
use tessera_lower::{
    Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree, load_key,
};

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
    sizes = [self.rows, self.g.total_n(), self.k],
    work = self.rows * self.g.total_n() * self.k,
    guess = GUESS * 0.10,
    order = Order::PerConfig,
    needs = Needs { tile: true, ..needs(Backend::Rocm, self.smem(), self.threads()) },
    accepts = match input {
        0 => plain_bf16(form) == Some(self.x_bf16),
        i if i <= self.g.count() => form.name() == "q8_0",
        _ => false,
    },
    emits = plain_bf16(form) == Some(self.g.y_bf16(0)),
    emits_at = output < self.g.count() && plain_bf16(form) == Some(self.g.y_bf16(output)),
    source = Source::rocm(
        cuda_prefixed(rocm_text(), self.waves.map(|v| ("Q8PF_WAVES", v))),
        self.entry(),
    ),
    launches = mpf_launches,
    shape = Shape::grid((self.g.total_tiles(self.bn()), self.rows.div_ceil(self.bm())), self.threads()),
    load = mpf_load,
    load_key = load_key((
        (self.rows, self.g.count, self.g.ns, self.k, self.x_bf16, self.g.y_mask),
        (self.g.modes, self.tile, self.group_m, self.use_nt, self.waves),
    )),
)]
struct Q8MultiPf {
    rows: usize,
    g: MultiGroup,
    tile: u8,
    x_bf16: bool,
    k: usize,
    group_m: usize,
    use_nt: bool,
    waves: Option<usize>,
}

impl Q8MultiPf {
    fn bm(self) -> usize {
        if self.tile == TILE_R64X128 { 64 } else { 16 }
    }

    fn bn(self) -> usize {
        match self.tile {
            TILE_R64X128 => 128,
            TILE_R16X64 => 64,
            _ => 32,
        }
    }

    fn threads(self) -> usize {
        match self.tile {
            TILE_R64X128 => THREADS,
            TILE_R16X64 => 128,
            _ => 64,
        }
    }

    fn smem(self) -> usize {
        (self.bm() + self.bn()) * BK * 2
    }

    fn entry(self) -> &'static str {
        match (self.tile, self.x_bf16) {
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
    k.g.pf_launch(
        step,
        (k.rows, k.k),
        (k.bm(), k.bn(), k.threads()),
        (k.group_m, k.use_nt),
    )
}

fn mpf_load(k: &Q8MultiPf, _: usize) -> Option<Load> {
    k.g.pf_load(
        (k.rows, k.k),
        (k.bm(), k.bn(), k.threads(), BK),
        k.x_bf16,
        (k.g.total_n() * (k.k / 32) * 34) as f64,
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
    let nt_mib = tune.nt_min_mib();
    let out_bytes: usize = group
        .iter()
        .map(|s| {
            rows.saturating_mul(s.n)
                .saturating_mul(if s.y_bf16 { 2 } else { 4 })
        })
        .sum();
    let use_nt = nt_mib > 0 && out_bytes >= nt_mib << 20;
    let (g, reads) = MultiGroup::from_sites(&group);
    let kernel = Q8MultiPf {
        rows,
        g,
        tile,
        x_bf16: group[0].x_bf16,
        k: group[0].k,
        group_m,
        use_nt,
        waves: tune.waves_per_eu(),
    };
    Some(vec![multi_draft(kernel, reads, &group)])
}

rocm_rule!("rocm_q8_multi_pf", propose_q8_multi_pf);
