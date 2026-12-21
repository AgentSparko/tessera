//! Int8 activation (A8) path for rotated pmul1x-f16 trellis matmuls.

use tessera_device::Dense;
use tessera_device::io::{BLOCK, THREADS, cuda_needs, x_accepts};
use tessera_device::{f32_only, io_defs, sm_arch};
use tessera_graph::{DimName, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{Arg, Compute, Draft, Kernel, Launch, Load, Read, Shape, Step, T, Tree};
pub use tessera_mem::trellis::int8::{quantize, weight_code};

mod fused;
pub use fused::{FusedSpec, fused_prep_draft, norm_accepts, norm_input_slots};

/// Device code that `prefill.cu` includes for `DTR_A8` entries.
pub const A8_CUH: &str = include_str!("a8.cuh");

/// The pmul1x-f16 codebook index.
const PMUL1X_F16: u32 = 3;

/// Words of one int8 tile: 8 rows, 128 inputs.
const TILE_WORDS: usize = 256;

/// The largest int8 product, weights and activations both.
const MAX_PRODUCT: usize = 127 * 127;

tessera_device::device_module!(
    a8_source,
    a8_source_with = Cuda(
        "a8_prep.kernel",
        include_str!("a8_prep.cu"),
        &[("a8.cuh", A8_CUH)]
    )
);

macro_rules! a8_knobs {
    ($($kernel:literal as $name:ident;)*) => {$(
        tessera_lower::knob_table! {
            kernel $kernel as $name;
            a8 = 0, knob 0..=1;
            a8_scale = 0, knob 0..=1;
            a8_fuse = 1, knob 0..=1;
            a8_fuse = 0, rows 513..=u64::MAX, chip "sm_121";
            a8_norm_min_rows = 128, knob 1..=65536;
        }
    )*};
}

a8_knobs! {
    "trellis_mma" as MmaA8;
    "trellis_turned" as TurnedA8;
}

/// Prefill entry names by tile rows, `k2` and split.
macro_rules! pre_names {
    ($($nt:literal),*) => {[$(pre_names!(@k2 $nt; 3, 4, 5, 6, 8)),*]};
    (@k2 $nt:literal; $($k2:literal),*) => {[$([
        concat!("dtr_pre_pmul_i8_k", $k2, "_", $nt),
        concat!("dtr_pre_pmul_i8_k", $k2, "_", $nt, "s"),
    ]),*]};
}

/// The int8 prefill entry for `nt` tile rows.
pub fn pre_entry(nt: usize, k2: u32, split: bool) -> &'static str {
    const NAMES: [[[&str; 2]; 5]; 4] = pre_names!(4, 8, 12, 16);
    let ki = [3, 4, 5, 6, 8]
        .iter()
        .position(|&v| v == k2)
        .expect("A8 width");
    NAMES[nt / 4 - 1][ki][usize::from(split)]
}

/// A8 mode of a dense prefill site, 0 under MXFP8.
pub fn dense_mode(tree: &Tree, mm: T, d: &Dense, mx8: bool) -> u32 {
    let rows = tree.size(DimName::Rows).unwrap_or(d.m as u64);
    let target = Target {
        rows,
        chip: &tree.chip,
    };
    let on = if d.turned() {
        let t = TurnedA8::at(&tree.knobs, target);
        [t.a8(), t.a8_scale()]
    } else {
        let t = MmaA8::at(&tree.knobs, target);
        [t.a8(), t.a8_scale()]
    };
    let act = tree.act_dtypes.dense;
    let on = match act {
        tessera_lower::form::ActDtype::Int8 => [1, on[1]],
        tessera_lower::form::ActDtype::Fp16
        | tessera_lower::form::ActDtype::Fp8
        | tessera_lower::form::ActDtype::Fp4 => [0, on[1]],
        tessera_lower::form::ActDtype::Auto => on,
    };
    // MXFP8 tiles need sm_120 or later.
    let mx8_tile = mx8
        && act != tessera_lower::form::ActDtype::Int8
        && sm_arch(&tree.chip).is_some_and(|v| v >= 120);
    let ok = [
        d.turned() && !mx8_tile,
        tree.compute_at(mm) == Compute::Bf16,
    ];
    mode(on, &tree.chip, [d.k2, d.book], ok, d.k)
}

/// Largest `k / 128` handled in one register-buffered token-scale pass.
pub const MAX_SINGLE_NBLK: usize = 16;

/// Fused A8 prep toggle and minimum rows for norm absorption.
pub fn fuse_cfg(tree: &Tree, m: usize) -> (bool, usize) {
    let rows = tree.size(DimName::Rows).unwrap_or(m as u64);
    let t = TurnedA8::at(
        &tree.knobs,
        Target {
            rows,
            chip: &tree.chip,
        },
    );
    (t.a8_fuse() != 0, t.a8_norm_min_rows())
}

/// Output byte threshold above which `a8_prep` streams stores past L2.
pub(crate) const STREAM_BYTES: usize = 20 << 20;

/// Int8 prep draft, or `plain` when A8 is off.
pub fn prep_or(
    d: &Dense,
    mode: u32,
    min_blocks: Option<u32>,
    reads: Vec<Read>,
    plain: impl FnOnce(Vec<Read>) -> Draft,
) -> Draft {
    if mode == 0 {
        return plain(reads);
    }
    let (m, k, x_bf16) = (d.m, d.k, d.x_bf16);
    let single = mode == 1 && (k / BLOCK) <= MAX_SINGLE_NBLK;
    let stream_out = m.saturating_mul(k) >= STREAM_BYTES;
    let prep = A8Prep {
        m,
        k,
        mode,
        x_bf16,
        min_blocks,
        single,
        stream_out,
    };
    Draft::new(prep, reads, xpre_len(m, k, mode, single))
}

/// A8 mode: 0 off, 1 token scales, 2 block scales.
pub fn mode(
    [on, block]: [usize; 2],
    chip: &str,
    [k2, book]: [u32; 2],
    [turned, bf16]: [bool; 2],
    k: usize,
) -> u32 {
    // Token scales hold one int32 sum over all of `k`.
    let fits = block != 0 || k.saturating_mul(MAX_PRODUCT) <= i32::MAX as usize;
    let form = book == PMUL1X_F16 && matches!(k2, 3 | 4 | 5 | 6 | 8);
    if on == 0 || !turned || !bf16 || !form || !int8_mma(chip) || !fits {
        return 0;
    }
    1 + u32::from(block != 0)
}

/// Whether `chip` runs `mma.sync` m16n8k32 on int8.
fn int8_mma(chip: &str) -> bool {
    let Some(rest) = chip.strip_prefix("sm_") else {
        return false;
    };
    let digits = rest.trim_end_matches(|c: char| !c.is_ascii_digit());
    digits.parse::<u32>().is_ok_and(|v| v >= 80)
}

/// Prep output words: tiles, scales, and two-pass maxima.
fn xpre_len(m: usize, k: usize, mode: u32, single: bool) -> usize {
    let (tiles, blocks) = (m.div_ceil(64), k / BLOCK);
    let data = tiles * blocks * 8 * TILE_WORDS;
    match (mode, single) {
        (1, true) => data + tiles * 64,
        (1, false) => data + tiles * 64 + m * blocks,
        _ => data + tiles * 64 * blocks,
    }
}

/// Words of one routed slot: tiles, then row scales.
pub fn slot_words(bm: usize) -> usize {
    bm / 8 * TILE_WORDS + bm
}

/// Shared bytes of one A8 prefill group.
pub fn mma_smem(nt: usize, k2: u32, token: bool) -> usize {
    let slot = nt * TILE_WORDS + if token { 0 } else { 8 * nt };
    let words = |ws: usize| (2 * slot + ws * TILE_WORDS * k2 as usize) * 4;
    let k_bytes = if token && words(2) <= 48 * 1024 {
        words(2)
    } else {
        words(1)
    };
    let step = if nt.is_multiple_of(8) && k_bytes >= 64 * 132 * 4 {
        8
    } else {
        nt.min(4)
    };
    let stride = if k_bytes >= 32 * 132 * 4 { 132 } else { 128 };
    k_bytes.max(step * 8 * stride * 4)
}

fn prep_smem(p: &A8Prep) -> usize {
    if p.single {
        let nb = p.k / BLOCK;
        let g = if nb.is_multiple_of(4) {
            4
        } else if nb.is_multiple_of(2) {
            2
        } else {
            1
        };
        g * TILE_WORDS * 4 + 32
    } else if p.mode == 2 {
        TILE_WORDS * 4 + 32
    } else {
        8 * TILE_WORDS * 4 + 256
    }
}

fn prep_defs(p: &A8Prep) -> Vec<(&'static str, usize)> {
    let mut defs = vec![("A8_GRAN", p.mode as usize)];
    if p.single {
        defs.push(("A8_SINGLE_NBLK", p.k / BLOCK));
    }
    if p.stream_out {
        defs.push(("A8_PREP_STREAM", 1));
    }
    if let Some(v) = p.min_blocks {
        defs.push(("A8_PREP_BLK", v as usize));
    }
    io_defs(defs, p.x_bf16, false, false)
}

/// Rotates rows and quantizes them to int8 tiles with scales.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_prep_a8",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    accepts = prep_accepts,
    emits = f32_only,
    needs = cuda_needs(prep_smem(self)),
    order = Order::PerConfig,
    source = a8_source_with("a8_prep", prep_defs(self)),
    launches = prep_launches,
    load = prep_load,
    load_key = tessera_lower::load_key((self.m, self.k, self.mode, self.x_bf16, self.min_blocks, self.single, self.stream_out)),
    shared,
    unproven,
)]
struct A8Prep {
    m: usize,
    k: usize,
    mode: u32,
    x_bf16: bool,
    min_blocks: Option<u32>,
    single: bool,
    stream_out: bool,
}

fn prep_accepts(p: &A8Prep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(p.x_bf16, form),
        _ => form.name() == "f32",
    }
}

fn prep_load(p: &A8Prep, _: usize) -> Option<Load> {
    let passes = if p.mode == 1 && !p.single { 2.0 } else { 1.0 };
    let x_elem = if p.x_bf16 { 2 } else { 4 };
    let (across, down) = if p.single {
        (1, p.m.div_ceil(8))
    } else if p.mode == 2 {
        (p.k / BLOCK, p.m.div_ceil(8))
    } else {
        (p.k / BLOCK, p.m.div_ceil(64))
    };
    Some(Load {
        threads: across * down * THREADS,
        group: THREADS,
        trips: passes,
        reads: vec![(x_elem * p.m * p.k) as f64 * passes, (4 * p.k) as f64],
        written: (p.m * p.k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn prep_launches(p: &A8Prep, step: &Step) -> Vec<Launch> {
    let (first, across, down) = if p.single {
        (1u32, 1, p.m.div_ceil(8))
    } else if p.mode == 2 {
        (1u32, p.k / BLOCK, p.m.div_ceil(8))
    } else {
        (0u32, p.k / BLOCK, p.m.div_ceil(64))
    };
    let mut launches = Vec::with_capacity(2 - first as usize);
    for phase in first..2 {
        let args = vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(p.m),
            Arg::count(p.k),
            Arg::value(&phase),
        ];
        let shape = Shape::Grid {
            across,
            down,
            threads: THREADS,
        };
        launches.push(Launch { args, shape });
    }
    launches
}
