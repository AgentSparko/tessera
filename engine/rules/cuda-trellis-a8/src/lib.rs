//! Int8 activation (A8) path for rotated pmul1x-f16 trellis matmuls.

use tessera_device::{f32_only, io_defs};
use tessera_graph::{DimName, Order};
use tessera_linear::Dense;
use tessera_linear::io::{BLOCK, THREADS, cuda_needs, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{Arg, Compute, Draft, Kernel, Launch, Load, Read, Shape, Step, T, Tree};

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
        tessera_registry::knob_table! {
            kernel $kernel as $name;
            a8 = 0, knob 0..=1;
            a8_scale = 0, knob 0..=1;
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
    const NAMES: [[[&str; 2]; 5]; 3] = pre_names!(4, 8, 16);
    let ki = [3, 4, 5, 6, 8]
        .iter()
        .position(|&v| v == k2)
        .expect("A8 width");
    NAMES[nt.ilog2() as usize - 2][ki][usize::from(split)]
}

/// A8 mode of a dense prefill site.
pub fn dense_mode(tree: &Tree, mm: T, d: &Dense) -> u32 {
    let rows = tree.size(DimName::Rows).unwrap_or(d.m as u64);
    let target = Target {
        rows,
        chip: &tree.chip,
    };
    let kernel = if d.turned() {
        "trellis_turned"
    } else {
        "trellis_mma"
    };
    // A set `mx8_f16` keeps the MXFP8 path.
    if tree
        .knobs
        .lookup_at(kernel, "mx8_f16", &target)
        .is_some_and(|v| v != 0)
    {
        return 0;
    }
    let on = if d.turned() {
        let t = TurnedA8::at(&tree.knobs, target);
        [t.a8(), t.a8_scale()]
    } else {
        let t = MmaA8::at(&tree.knobs, target);
        [t.a8(), t.a8_scale()]
    };
    let ok = [d.turned(), tree.compute_at(mm) == Compute::Bf16];
    mode(on, &tree.chip, [d.k2, d.book], ok, d.k)
}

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
    let prep = A8Prep {
        m,
        k,
        mode,
        x_bf16,
        min_blocks,
    };
    Draft::new(prep, reads, xpre_len(m, k, mode))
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

/// Prep output words: tiles, scales, token maxima.
fn xpre_len(m: usize, k: usize, mode: u32) -> usize {
    let (tiles, blocks) = (m.div_ceil(64), k / BLOCK);
    let data = tiles * blocks * 8 * TILE_WORDS;
    match mode {
        1 => data + tiles * 64 + m * blocks,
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
    let step = if nt >= 8 && k_bytes >= 64 * 132 * 4 {
        8
    } else {
        nt.min(4)
    };
    let stride = if k_bytes >= 32 * 132 * 4 { 132 } else { 128 };
    k_bytes.max(step * 8 * stride * 4)
}

/// Int8 code of step `S - 510`, ties toward zero.
pub fn weight_code(d: i32) -> i32 {
    let e = d + 1;
    (e - (e >> 31)) >> 2
}

/// Int8 codes and dequant scale of one rotated span.
pub fn quantize(v: &[f32]) -> (Vec<i32>, f32) {
    let amax = v.iter().fold(0f32, |a, x| a.max(x.abs()));
    let s = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let q = v
        .iter()
        .map(|x| ((x * s).round_ties_even() as i32).clamp(-127, 127));
    (q.collect(), amax / 127.0)
}

/// Rotates rows and quantizes them to int8 tiles with scales.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_prep_a8",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    accepts = prep_accepts,
    emits = f32_only,
    needs = cuda_needs(8 * TILE_WORDS * 4),
    order = Order::PerConfig,
    source = a8_source_with(
        "a8_prep",
        io_defs(
            [("A8_GRAN", self.mode as usize)]
                .into_iter()
                .chain(self.min_blocks.map(|v| ("A8_PREP_BLK", v as usize))),
            self.x_bf16,
            false,
            false,
        ),
    ),
    launches = prep_launches,
    load = prep_load,
    load_key = tessera_lower::load_key((self.m, self.k, self.mode, self.x_bf16, self.min_blocks)),
    shared,
    unproven,
)]
struct A8Prep {
    m: usize,
    k: usize,
    mode: u32,
    x_bf16: bool,
    min_blocks: Option<u32>,
}

fn prep_accepts(p: &A8Prep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(p.x_bf16, form),
        _ => form.name() == "f32",
    }
}

fn prep_load(p: &A8Prep, _: usize) -> Option<Load> {
    let passes = if p.mode == 1 { 2.0 } else { 1.0 };
    let x_elem = if p.x_bf16 { 2 } else { 4 };
    Some(Load {
        threads: (p.k / BLOCK) * p.m.div_ceil(64) * THREADS,
        group: THREADS,
        trips: passes,
        reads: vec![(x_elem * p.m * p.k) as f64 * passes, (4 * p.k) as f64],
        written: (p.m * p.k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn prep_launches(p: &A8Prep, step: &Step) -> Vec<Launch> {
    let first = if p.mode == 1 { 0u32 } else { 1 };
    let mut launches = Vec::with_capacity(2);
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
            across: p.k / BLOCK,
            down: p.m.div_ceil(64),
            threads: THREADS,
        };
        launches.push(Launch { args, shape });
    }
    launches
}
