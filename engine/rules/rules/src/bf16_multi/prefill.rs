//! Multi-output ROCm BF16 prefill WMMA GEMM sharing one activation.

use super::{MultiGroup, Site, bf16_accepts, find_group_for, multi_draft, plain_bf16};
use tessera_device::{Backend, cuda_prefixed, needs, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{
    Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree, load_key,
};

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
    sizes = [self.rows, self.g.total_n(), self.k],
    work = self.rows * self.g.total_n() * self.k,
    guess = GUESS * 0.10,
    order = Order::PerConfig,
    needs = Needs { tile: true, ..needs(Backend::Rocm, self.smem(), self.threads()) },
    accepts = pf_accepts,
    emits = pf_emits,
    emits_at = pf_emits_at,
    source = Source::rocm(
        cuda_prefixed(rocm_pf_text(), self.waves.map(|v| ("BMPF_WAVES", v))),
        self.entry(),
    ),
    launches = pf_launches,
    shape = Shape::grid((self.g.total_tiles(self.bn()), self.rows.div_ceil(self.bm())), self.threads()),
    load = pf_load,
    load_key = load_key((
        (self.rows, self.g.count, self.g.ns, self.k, self.x_bf16, self.g.y_mask),
        (self.g.modes, self.tile, self.group_m, self.use_nt, self.waves),
    )),
)]
struct Bf16MultiPf {
    rows: usize,
    g: MultiGroup,
    tile: u8,
    x_bf16: bool,
    k: usize,
    group_m: usize,
    use_nt: bool,
    waves: Option<usize>,
}

impl Bf16MultiPf {
    fn bm(self) -> usize {
        match self.tile {
            TILE_R128X128 => 128,
            TILE_R32X64 => 32,
            _ => 64,
        }
    }

    fn bn(self) -> usize {
        if self.tile <= TILE_R64X128 { 128 } else { 64 }
    }

    fn threads(self) -> usize {
        if self.tile <= TILE_R64X128 { 256 } else { 128 }
    }

    fn smem(self) -> usize {
        (self.bm() + self.bn()) * BK * 2
    }

    fn entry(self) -> &'static str {
        match (self.tile, self.x_bf16) {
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
    bf16_accepts(k.x_bf16, k.g.count(), input, form)
}

fn pf_emits(k: &Bf16MultiPf, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.g.y_bf16(0))
}

fn pf_emits_at(k: &Bf16MultiPf, output: usize, form: &dyn Stored) -> bool {
    if output < k.g.count() {
        plain_bf16(form) == Some(k.g.y_bf16(output))
    } else {
        true
    }
}

fn pf_launches(k: &Bf16MultiPf, step: &Step) -> Vec<Launch> {
    k.g.pf_launch(
        step,
        (k.rows, k.k),
        (k.bm(), k.bn(), k.threads()),
        (k.group_m, k.use_nt, true),
    )
}

fn pf_load(k: &Bf16MultiPf, _: usize) -> Option<Load> {
    let threads = k.threads();
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let mut written = 0usize;
    for idx in 0..k.g.count() {
        let y_elem = if k.g.y_bf16(idx) { 2 } else { 4 };
        written += k.rows * k.g.ns[idx] * y_elem;
    }
    let reads = vec![
        (2 * k.g.total_n() * k.k) as f64,
        (x_elem * k.rows * k.k) as f64,
    ];
    Some(Load {
        threads: k.g.total_tiles(k.bn()) * k.rows.div_ceil(k.bm()) * threads,
        group: threads,
        trips: k.k.div_ceil(BK).max(1) as f64,
        reads,
        written: written as f64,
        flight: 1024.0,
        group_bytes: k.smem() as f64,
        trip: Ops {
            fresh: 1.0,
            ..Ops::default()
        },
    })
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
    let kernel = Bf16MultiPf {
        rows,
        g,
        tile,
        x_bf16: group[0].x_bf16,
        k: group[0].k,
        group_m: tune.group_m(),
        use_nt,
        waves: tune.waves_per_eu(),
    };
    Some(vec![multi_draft(kernel, reads, &group)])
}

rocm_rule!("rocm_bf16_multi_pf", propose_bf16_pf);
