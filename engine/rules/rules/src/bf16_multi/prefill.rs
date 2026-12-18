//! Multi-output ROCm BF16 prefill WMMA GEMM sharing one activation.

use super::{MultiPf, Site, bf16_accepts, find_group_for, multi_draft, plain_bf16};
use tessera_device::{Backend, cuda_prefixed, needs, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{Draft, GUESS, Kernel, Launch, Load, Needs, Source, Step, T, Tree};

const SRC: &str = include_str!("prefill.cu");
const BK: usize = 64;
const TILE_R128X128: u8 = 0;
const TILE_R64X128: u8 = 1;
const TILE_R64X64: u8 = 2;
const TILE_R32X64: u8 = 3;

tessera_device::device_module!(rocm_pf_text = Rocm("bf16_multi_pf.kernel", SRC, &[]));

tessera_lower::knob_table! {
    kernel "rocm_bf16_multi_pf" as Bf16MultiPfTune;
    min_m = 17, knob 16..=4096;
    r128_min_m = 512, knob 128..=4096;
    narrow_max_n = 512, knob 0..=32768;
    group_m = 4, knob 1..=16;
    nt_min_mib = 16, knob 0..=1024;
    waves_per_eu, knob 1..=16, unset;
}

/// Fused sibling ROCm BF16 prefill WMMA GEMMs sharing one input.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_bf16_multi_pf",
    sizes = [self.pf.rows, self.pf.g.total_n(), self.pf.k],
    work = self.pf.rows * self.pf.g.total_n() * self.pf.k,
    guess = GUESS * 0.10,
    order = Order::PerConfig,
    needs = Needs { tile: true, ..needs(Backend::Rocm, self.smem(), self.threads()) },
    accepts = pf_accepts,
    emits = pf_emits,
    emits_at = pf_emits_at,
    source = Source::rocm(
        cuda_prefixed(rocm_pf_text(), self.pf.waves.map(|v| ("BMPF_WAVES", v))),
        self.entry(),
    ),
    launches = pf_launches,
    shape = self.pf.shape(self.bm(), self.bn(), self.threads()),
    load = pf_load,
    load_key = self.pf.load_key(),
)]
struct Bf16MultiPf {
    pf: MultiPf,
}

impl Bf16MultiPf {
    fn bm(self) -> usize {
        match self.pf.tile {
            TILE_R128X128 => 128,
            TILE_R32X64 => 32,
            _ => 64,
        }
    }

    fn bn(self) -> usize {
        if self.pf.tile <= TILE_R64X128 {
            128
        } else {
            64
        }
    }

    fn threads(self) -> usize {
        if self.pf.tile <= TILE_R64X128 {
            256
        } else {
            128
        }
    }

    fn smem(self) -> usize {
        (self.bm() + self.bn()) * BK * 2
    }

    fn entry(self) -> &'static str {
        match (self.pf.tile, self.pf.x_bf16) {
            (TILE_R128X128, false) => "rocm_bmpf_r128x128_f32x",
            (TILE_R128X128, true) => "rocm_bmpf_r128x128_bf16x",
            (TILE_R64X128, false) => "rocm_bmpf_r64x128_f32x",
            (TILE_R64X128, true) => "rocm_bmpf_r64x128_bf16x",
            (TILE_R64X64, false) => "rocm_bmpf_r64x64_f32x",
            (TILE_R64X64, true) => "rocm_bmpf_r64x64_bf16x",
            (_, false) => "rocm_bmpf_r32x64_f32x",
            (_, true) => "rocm_bmpf_r32x64_bf16x",
        }
    }
}

fn pf_accepts(k: &Bf16MultiPf, input: usize, form: &dyn Stored) -> bool {
    bf16_accepts(k.pf.x_bf16, k.pf.g.count(), input, form)
}

fn pf_emits(k: &Bf16MultiPf, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.pf.g.y_bf16(0))
}

fn pf_emits_at(k: &Bf16MultiPf, output: usize, form: &dyn Stored) -> bool {
    if output < k.pf.g.count() {
        plain_bf16(form) == Some(k.pf.g.y_bf16(output))
    } else {
        true
    }
}

fn pf_launches(k: &Bf16MultiPf, step: &Step) -> Vec<Launch> {
    k.pf.launch(step, k.bm(), k.bn(), k.threads())
}

fn pf_load(k: &Bf16MultiPf, _: usize) -> Option<Load> {
    k.pf.load(
        (k.bm(), k.bn(), k.threads(), BK),
        (2 * k.pf.g.total_n() * k.pf.k) as f64,
        k.smem(),
    )
}

fn pick_tile(group: &[Site], rows: usize, total_n: usize, tune: &Bf16MultiPfTune<'_>) -> u8 {
    if rows < 64 {
        return TILE_R32X64;
    }
    if total_n <= tune.narrow_max_n() {
        return TILE_R64X64;
    }
    let r128_tiles: usize = group.iter().map(|s| s.n.div_ceil(128)).sum();
    if rows >= tune.r128_min_m() && r128_tiles * rows.div_ceil(128) >= 32 {
        TILE_R128X128
    } else {
        TILE_R64X128
    }
}

fn propose_bf16_pf(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !tree.chip.starts_with("gfx11") && !tree.chip.starts_with("gfx12") {
        return None;
    }
    let group = find_group_for(tree, at, BF16_FORM.name(), 8, usize::MAX, false)?;
    if group.len() < 2 {
        return None;
    }
    let rows = group[0].rows;
    let tune = Bf16MultiPfTune::at(&tree.knobs, crate::plan_target(tree, rows));
    if rows < tune.min_m() {
        return None;
    }
    let total_n: usize = group.iter().map(|s| s.n).sum();
    let tile = pick_tile(&group, rows, total_n, &tune);
    let (pf, reads) = MultiPf::from_sites(
        &group,
        tile,
        tune.group_m(),
        tune.nt_min_mib(),
        tune.waves_per_eu(),
    );
    Some(vec![multi_draft(Bf16MultiPf { pf }, reads, &group)])
}

rocm_rule!("rocm_bf16_multi_pf", propose_bf16_pf);
