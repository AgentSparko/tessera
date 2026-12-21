//! Native CUDA and ROCm multi-Householder Gated DeltaProduct rules.

use crate::kit::{
    Backend, accepts_io, delta_args, emits_io, flag_bf16, flag_bytes, form_bf16, kernel_file,
    needs, plan_target,
};
use tessera_device::{cuda_prefixed, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops, Read, Shape,
    Source, Step, T, Tree, load_key, sites,
};

const KERNEL: &str = include_str!("delta_hh.cu");
const DEC_MAX_ROWS: usize = 16;
const HH_SMEM: usize = 256;

tessera_device::device_module!(rocm_hh_source = Rocm("delta_hh.kernel", KERNEL));

tessera_lower::knob_table! {
    kernel "rocm_delta_hh" as RocmTune;
    dec_max_rows = DEC_MAX_ROWS, knob 0..=16;
    one_row = 1, knob 0..=1;
    dec_v4 = 1, knob 0..=1;
    chunk_v4 = 0, knob 0..=1;
    waves_per_eu, knob 1..=16, unset;
}

kernel_file! {
    kernel = "delta_hh",
    file = "delta_hh.cu",
    rule = "cuda_delta_hh",
    check = propose,
    concrete {
        cdh_threads: CDH_THREADS = 128;
        cdh_dec_groups: CDH_DEC_GROUPS = 2, knob 1..=3;
        cdh_c128_groups: CDH_C128_GROUPS = 3, knob 1..=4;
        cdh_c64_groups: CDH_C64_GROUPS = 4, knob 1..=7;
        cdh_n16_threads: CDH_N16_THREADS = 64;
        cdh_n16_groups: CDH_N16_GROUPS = 6, knob 1..=12;
    }
    entries {
        cdh_dec_groups = 3, chip "sm_121";
        cdh_c64_groups = 6, chip "sm_121";
    }
}

tessera_lower::knob_table! {
    kernel "cuda_delta_hh_dec" as DecTune;
    dec_narrow = 0, knob 0..=1;
    dec_narrow = 1, chip "sm_121";
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HhMode {
    One128,
    Dec128,
    Wide128,
    Chunk128,
    Chunk64,
    One128N16,
    Dec128N16,
    Wide128N16,
}

const HH_ENTRIES: [[&str; 8]; 2] = [
    [
        "cuda_delta_hh_one128",
        "cuda_delta_hh_dec128",
        "cuda_delta_hh_wide128",
        "cuda_delta_hh_128",
        "cuda_delta_hh_64",
        "cuda_delta_hh_one128_n16",
        "cuda_delta_hh_dec128_n16",
        "cuda_delta_hh_wide128_n16",
    ],
    [
        "cuda_delta_hh_one128_bf16",
        "cuda_delta_hh_dec128_bf16",
        "cuda_delta_hh_wide128_bf16",
        "cuda_delta_hh_128_bf16",
        "cuda_delta_hh_64_bf16",
        "cuda_delta_hh_one128_n16_bf16",
        "cuda_delta_hh_dec128_n16_bf16",
        "cuda_delta_hh_wide128_n16_bf16",
    ],
];

impl HhMode {
    fn entry(self, bf16: bool) -> &'static str {
        HH_ENTRIES[usize::from(bf16)][self as usize]
    }

    fn group(self) -> [usize; 2] {
        match self {
            Self::One128 | Self::Dec128 | Self::Wide128 => [128, 64],
            Self::One128N16 | Self::Dec128N16 | Self::Wide128N16 => [64, 16],
            Self::Chunk128 | Self::Chunk64 => [128, 32],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RocmHhMode {
    One128V2,
    One128V4,
    Dec128V2,
    Dec128V4,
    Chunk128V2,
    Chunk128V4,
    Chunk64,
}

impl RocmHhMode {
    fn entry(self, bf16: bool) -> &'static str {
        match (bf16, self) {
            (false, Self::One128V2) => "rocm_delta_hh_one128_v2",
            (false, Self::One128V4) => "rocm_delta_hh_one128_v4",
            (false, Self::Dec128V2) => "rocm_delta_hh_dec128_v2",
            (false, Self::Dec128V4) => "rocm_delta_hh_dec128_v4",
            (false, Self::Chunk128V2) => "rocm_delta_hh_128_v2",
            (false, Self::Chunk128V4) => "rocm_delta_hh_128_v4",
            (false, Self::Chunk64) => "rocm_delta_hh_64",
            (true, Self::One128V2) => "rocm_delta_hh_one128_v2_bf16",
            (true, Self::One128V4) => "rocm_delta_hh_one128_v4_bf16",
            (true, Self::Dec128V2) => "rocm_delta_hh_dec128_v2_bf16",
            (true, Self::Dec128V4) => "rocm_delta_hh_dec128_v4_bf16",
            (true, Self::Chunk128V2) => "rocm_delta_hh_128_v2_bf16",
            (true, Self::Chunk128V4) => "rocm_delta_hh_128_v4_bf16",
            (true, Self::Chunk64) => "rocm_delta_hh_64_bf16",
        }
    }

    fn group(self) -> [usize; 2] {
        match self {
            Self::One128V4 | Self::Dec128V4 | Self::Chunk128V4 => [128, 64],
            Self::One128V2 | Self::Dec128V2 | Self::Chunk128V2 | Self::Chunk64 => [128, 32],
        }
    }
}

fn rocm_source(waves: Option<usize>, entry: &'static str) -> Source {
    Source::rocm(
        cuda_prefixed(rocm_hh_source(), waves.map(|v| ("ROCM_CDH_WAVES", v))),
        entry,
    )
}

fn site_load_key(
    mode: u8,
    d: &sites::Delta,
    keeping: Keeping,
    io_flags: u8,
    extra: Option<usize>,
) -> u64 {
    load_key((
        mode,
        d.seqs,
        d.rows,
        d.heads,
        d.kv_heads,
        d.key_width,
        d.width,
        d.householder,
        keeping as u8,
        io_flags,
        extra,
    ))
}

fn build_launches(
    site: &sites::Delta,
    keeping: Keeping,
    io_flags: u8,
    [threads, cols]: [usize; 2],
    step: &Step,
) -> Vec<Launch> {
    let store = usize::from(keeping != Keeping::Peeks)
        | (usize::from(io_flags) << 1)
        | (site.householder << 8);
    let blocks = site.seqs * site.heads * site.width.div_ceil(cols);
    let args = delta_args(site, keeping, step, store);
    vec![Launch {
        args,
        shape: Shape::grid((blocks, 1), threads),
    }]
}

fn match_site(tree: &Tree, at: T) -> Option<(sites::Delta, u8, Vec<Read>)> {
    let site: sites::Delta = tree.site(at)?;
    let hh_ok = site.householder > 1 && site.householder <= (u32::MAX >> 8) as usize;
    let (site, reads, io_flags) = crate::delta::check_site(tree, at, site, true, hh_ok)?;
    Some((site, io_flags, reads))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_hh",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * self.site.householder * 4,
    guess = GUESS * 0.25,
    accepts = hh_accepts,
    emits = hh_emits,
    needs = hh_needs(self),
    order = Order::PerConfig,
    source = hh_source(self),
    launches = hh_launches,
    commit = hh_commit,
    load_key = site_load_key(self.mode as u8, &self.site, self.keeping, self.io_flags, None),
    no_spare, pdl,
)]
struct CudaDeltaHh {
    site: sites::Delta,
    keeping: Keeping,
    mode: HhMode,
    tune: base::Tune,
    io_flags: u8,
}

const WY_KERNEL: &str = include_str!("delta_hh_wy.cu");
const WY_LOCAL: &[(&str, &str)] = &[
    ("delta_hh_wy_prep.cuh", include_str!("delta_hh_wy_prep.cuh")),
    ("delta_hh_wy_v8.cuh", include_str!("delta_hh_wy_v8.cuh")),
];
const WY_THREADS: usize = 256;
const WY_SCAN_SMEM: usize = 1_024;
const WY_PREP_SMEM: usize = 40_032;
const WY_REC_SMEM_V8: usize = 47_104;
const WY_REC_SMEM_V16: usize = 47_104;
const WY_DESC_WORDS: usize = 28;
const WY_PREP_WORDS: usize = 4_228;
const WY_MAX_TOKS: usize = 24;
// Guard u32 scan stride (+32) and 0xFFFFFFFF row sentinel.
const WY_MAX_ROWS: usize = (u32::MAX as usize) - 32;
// Guard u32 tile column arithmetic (v_base + 16).
const WY_MAX_WIDTH: usize = (u32::MAX as usize) - 16;
const WY_MAX_GRID_X: usize = (1 << 31) - 1;
const WY_MAX_GRID_Y: usize = 65_535;

tessera_device::device_module!(wy_source = Cuda("delta_hh_wy.cu", WY_KERNEL, WY_LOCAL));

tessera_lower::knob_table! {
    kernel "cuda_delta_hh_wy" as WyTune;
    enabled = 1, knob 0..=1;
    min_rows = 256, knob 17..=65536;
    // Legacy pins 3..=4 from the 128-thread kernel clamp to 2.
    groups = 2, knob 1..=4;
    // 0 = auto, 1 = 8-column tile, 2 = 16-column tile.
    rec_v_tile = 0, knob 0..=2;
}

fn wy_src(groups: usize, entry: &'static str) -> Source {
    Source::cuda(
        cuda_prefixed(wy_source(), [("CDH_WY_GROUPS", groups)]),
        entry,
    )
}

fn wy_needs(smem: usize) -> Needs {
    Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, smem, WY_THREADS)
    }
}

fn wy_store(site: &sites::Delta, io_flags: u8) -> usize {
    1usize | (usize::from(io_flags) << 1) | (site.householder << 8)
}

fn wy_scan_work(k: &CudaDeltaHhWyScan) -> f64 {
    (k.site.rows.most() as f64) * (k.site.seqs as f64)
}

fn wy_prep_work(k: &CudaDeltaHhWyPrep) -> f64 {
    (k.max_chunks as f64) * (k.site.heads as f64) * (k.site.key_width as f64) * 128.0
}

fn wy_rec_work(k: &CudaDeltaHhWyRec) -> f64 {
    let d = &k.site;
    (d.rows.most() as f64)
        * (d.heads as f64)
        * (d.width as f64)
        * (d.key_width as f64)
        * (d.householder as f64)
        * 2.0
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_hh_wy_scan",
    sizes = [self.site.seqs, self.site.rows.most()],
    work = wy_scan_work(self),
    guess = GUESS * 0.05,
    accepts = wy_scan_accepts,
    emits = wy_f32_emits,
    needs = wy_needs(WY_SCAN_SMEM),
    order = Order::PerConfig,
    source = wy_src(self.groups, "cuda_delta_hh_wy_scan"),
    launches = wy_scan_launches,
    load = wy_scan_load,
    load_key = load_key((self.site.seqs, self.site.rows, self.max_toks, self.max_chunks, self.groups)),
    pdl,
)]
struct CudaDeltaHhWyScan {
    site: sites::Delta,
    max_toks: usize,
    max_chunks: usize,
    groups: usize,
}

fn wy_scan_accepts(_: &CudaDeltaHhWyScan, input: usize, form: &dyn Stored) -> bool {
    input <= 1 && form.name() == "u32"
}

fn wy_f32_emits<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn wy_scan_load(k: &CudaDeltaHhWyScan, _: usize) -> Option<Load> {
    let rows = k.site.rows.most().max(1);
    let chunks = rows.div_ceil(k.max_toks.max(1)).clamp(1, k.max_chunks);
    let seq_passes = k.site.seqs.div_ceil(8).max(1);
    let words = 4 + ((k.site.seqs + 3) & !3) + chunks * WY_DESC_WORDS;
    let idx_bytes = (rows * 4) as f64;
    Some(Load {
        threads: WY_THREADS,
        group: WY_THREADS,
        trips: (seq_passes * chunks) as f64,
        trip: Ops {
            int: 8.0,
            loads: 2.0,
            stores: 1.0,
            width: 4.0,
            held: 32.0,
            ..Ops::default()
        },
        reads: vec![idx_bytes, idx_bytes],
        written: (words * 4) as f64,
        flight: 16.0,
        group_bytes: WY_SCAN_SMEM as f64,
    })
}

fn wy_scan_launches(k: &CudaDeltaHhWyScan, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(k.site.seqs),
        Arg::size(Keeping::Stores.rows(k.site.rows)),
        Arg::count(k.max_toks),
        Arg::count(k.max_chunks),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((1, 1), WY_THREADS),
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_hh_wy_prep",
    sizes = [self.max_chunks, self.site.heads, self.site.householder],
    work = wy_prep_work(self),
    guess = GUESS * 0.1,
    accepts = wy_prep_accepts,
    emits = wy_f32_emits,
    needs = wy_needs(WY_PREP_SMEM),
    order = Order::PerConfig,
    source = wy_src(self.groups, "cuda_delta_hh_wy_prep"),
    launches = wy_prep_launches,
    load = wy_prep_load,
    load_key = load_key((
        1u8,
        self.site.seqs,
        self.site.rows,
        self.site.heads,
        self.site.kv_heads,
        self.site.key_width,
        self.site.householder,
        self.io_flags,
        self.groups,
        self.max_chunks,
    )),
    pdl,
)]
struct CudaDeltaHhWyPrep {
    site: sites::Delta,
    max_chunks: usize,
    groups: usize,
    io_flags: u8,
}

fn wy_prep_accepts(k: &CudaDeltaHhWyPrep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=3 => {
            let bit = [0u8, 1, 3, 4][input];
            form_bf16(form) == Some(flag_bf16(k.io_flags, bit))
        }
        4 => form.name() == "f32",
        _ => false,
    }
}

fn wy_prep_load(k: &CudaDeltaHhWyPrep, _: usize) -> Option<Load> {
    let d = &k.site;
    let rows = d.rows.most().max(1);
    let max_toks = (64 / d.householder).clamp(1, WY_MAX_TOKS);
    let chunks = rows.div_ceil(max_toks).clamp(1, k.max_chunks);
    let steps = max_toks * d.householder;
    let q_blocks = max_toks.div_ceil(16);
    let k_blocks = steps.div_ceil(16);
    let mma_blocks = k_blocks * (k_blocks + 1) / 2 + q_blocks * k_blocks;
    let q_bytes = flag_bytes(k.io_flags, 0, rows * d.kv_heads * d.key_width);
    let k_bytes = flag_bytes(
        k.io_flags,
        1,
        rows * d.kv_heads * d.householder * d.key_width,
    );
    let g_bytes = flag_bytes(k.io_flags, 3, rows * d.heads);
    let b_bytes = flag_bytes(k.io_flags, 4, rows * d.heads * d.householder);
    let scan_bytes = ((4 + ((d.seqs + 3) & !3) + chunks * WY_DESC_WORDS) * 4) as f64;
    let prep_bytes = (chunks * d.heads * WY_PREP_WORDS * 4) as f64;
    let cta_load_bytes = flag_bytes(k.io_flags, 0, max_toks * d.key_width)
        + flag_bytes(k.io_flags, 1, steps * d.key_width)
        + flag_bytes(k.io_flags, 3, max_toks)
        + flag_bytes(k.io_flags, 4, steps)
        + (WY_DESC_WORDS * 4) as f64;
    Some(Load {
        threads: chunks * d.heads * WY_THREADS,
        group: WY_THREADS,
        trips: 1.0,
        trip: Ops {
            float: (steps * steps * 4) as f64 / WY_THREADS as f64 + 32.0,
            int: 48.0,
            special: (max_toks * 2) as f64 / WY_THREADS as f64,
            loads: cta_load_bytes / (WY_THREADS as f64 * 16.0),
            stores: (WY_PREP_WORDS * 4) as f64 / (WY_THREADS as f64 * 16.0),
            width: 16.0,
            bf16_flops: (mma_blocks * 2 * d.key_width) as f64,
            shared: (mma_blocks * 16) as f64,
            held: 64.0,
            ..Ops::default()
        },
        reads: vec![q_bytes, k_bytes, g_bytes, b_bytes, scan_bytes],
        written: prep_bytes,
        flight: 64.0,
        group_bytes: WY_PREP_SMEM as f64,
    })
}

fn wy_prep_launches(k: &CudaDeltaHhWyPrep, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    let mut args: Vec<_> = (0..5).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        Arg::value(&d.scale),
        Arg::count(d.seqs),
        Arg::count(d.heads),
        Arg::count(d.kv_heads),
        Arg::count(wy_store(d, k.io_flags)),
    ]);
    vec![Launch {
        args,
        shape: Shape::grid((k.max_chunks, d.heads), WY_THREADS),
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_hh_wy",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = wy_rec_work(self),
    guess = GUESS * 0.1,
    accepts = wy_rec_accepts,
    emits = wy_rec_emits,
    needs = wy_needs(if self.v_tile == 8 { WY_REC_SMEM_V8 } else { WY_REC_SMEM_V16 }),
    order = Order::PerConfig,
    source = wy_src(self.groups, if self.v_tile == 8 { "cuda_delta_hh_wy_v8" } else { "cuda_delta_hh_wy_v16" }),
    launches = wy_rec_launches,
    load = wy_rec_load,
    load_key = site_load_key(if self.v_tile == 8 { 2 } else { 3 }, &self.site, Keeping::Stores, self.io_flags, Some(self.groups)),
    pdl,
)]
struct CudaDeltaHhWyRec {
    site: sites::Delta,
    v_tile: usize,
    groups: usize,
    io_flags: u8,
}

fn wy_rec_accepts(k: &CudaDeltaHhWyRec, input: usize, form: &dyn Stored) -> bool {
    input <= 9 && accepts_io(k.io_flags, input, form)
}

fn wy_rec_emits(k: &CudaDeltaHhWyRec, form: &dyn Stored) -> bool {
    emits_io(k.io_flags, form)
}

fn wy_rec_load(k: &CudaDeltaHhWyRec, _: usize) -> Option<Load> {
    let d = &k.site;
    let rows = d.rows.most().max(1);
    let active = d.seqs.min(rows);
    let max_toks = (64 / d.householder).clamp(1, WY_MAX_TOKS);
    let chunks = rows.div_ceil(max_toks).max(1);
    let steps = max_toks * d.householder;
    let k_blocks = steps.div_ceil(16);
    let t_blocks = k_blocks * (k_blocks + 1) / 2;
    let tiles = d.width.div_ceil(k.v_tile).max(1);
    let q_bytes = flag_bytes(k.io_flags, 0, rows * d.kv_heads * d.key_width);
    let k_bytes = flag_bytes(
        k.io_flags,
        1,
        rows * d.kv_heads * d.householder * d.key_width,
    );
    let v_bytes = flag_bytes(k.io_flags, 2, rows * d.heads * d.householder * d.width);
    let g_bytes = flag_bytes(k.io_flags, 3, rows * d.heads);
    let b_bytes = flag_bytes(k.io_flags, 4, rows * d.heads * d.householder);
    let state_bytes = (active * d.heads * d.key_width * d.width * 4) as f64;
    let scan_bytes = ((4 + ((d.seqs + 3) & !3) + chunks * WY_DESC_WORDS) * 4) as f64;
    let prep_bytes = (chunks * d.heads * WY_PREP_WORDS * 4) as f64;
    let o_bytes = flag_bytes(k.io_flags, 5, rows * d.heads * d.width);
    let tile_load_bytes = ((WY_PREP_WORDS + WY_DESC_WORDS) * 4) as f64
        + flag_bytes(k.io_flags, 0, max_toks * d.key_width)
        + flag_bytes(k.io_flags, 1, steps * d.key_width)
        + flag_bytes(k.io_flags, 2, steps * k.v_tile);
    let (v, dk, l, t) = (
        k.v_tile as f64,
        d.key_width as f64,
        steps as f64,
        max_toks as f64,
    );
    // Three-plane BF16 state ops and seven-pass TF32 triangular solves.
    let extra_q = if max_toks > 16 { steps.div_ceil(8) } else { 0 };
    let q_steps = (max_toks.min(16) * d.householder).div_ceil(8) + extra_q;
    let bf16_cta = (12.0 * l * dk + 6.0 * t * dk) * v;
    let tf32_cta = 7.0 * ((t_blocks * 2 + q_steps) as f64) * 256.0 * v;
    let (smem, held) = if k.v_tile == 8 {
        (WY_REC_SMEM_V8, 91.0)
    } else {
        (WY_REC_SMEM_V16, 96.0)
    };
    Some(Load {
        threads: active * d.heads * tiles * WY_THREADS,
        group: WY_THREADS,
        trips: (chunks as f64 / active as f64).max(1.0),
        trip: Ops {
            float: ((d.key_width + 3 * steps + max_toks) * k.v_tile * 4) as f64 / WY_THREADS as f64,
            int: 48.0,
            loads: tile_load_bytes / (WY_THREADS as f64 * 16.0),
            stores: flag_bytes(k.io_flags, 5, max_toks * k.v_tile) / (WY_THREADS as f64 * 16.0),
            width: 16.0,
            // Sim prices three TF32 passes per tile_flop.
            tile_flops: tf32_cta / (3.0 * WY_THREADS as f64),
            bf16_flops: bf16_cta / WY_THREADS as f64,
            shared: ((steps * d.key_width / 2 + steps * k.v_tile * 4 + d.key_width * k.v_tile * 2)
                as f64)
                / WY_THREADS as f64,
            held,
            ..Ops::default()
        },
        reads: vec![
            q_bytes,
            k_bytes,
            v_bytes,
            g_bytes,
            b_bytes,
            state_bytes,
            scan_bytes,
            prep_bytes,
        ],
        written: o_bytes + state_bytes,
        flight: 64.0,
        group_bytes: smem as f64,
    })
}

fn wy_rec_launches(k: &CudaDeltaHhWyRec, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    let mut args: Vec<_> = (0..7).map(|i| step.read(i)).collect();
    args.extend([
        step.read(9),
        step.read(7),
        step.read(8),
        step.out(),
        Keeping::Stores.keep(step),
        Arg::value(&d.scale),
        Arg::count(d.seqs),
        Arg::count(d.heads),
        Arg::count(d.kv_heads),
        Arg::count(d.width),
        Arg::size(Keeping::Stores.rows(d.rows)),
        Arg::count(wy_store(d, k.io_flags)),
    ]);
    vec![Launch {
        args,
        shape: Shape::grid((d.width.div_ceil(k.v_tile), d.seqs * d.heads), WY_THREADS),
    }]
}

fn wy_drafts(site: sites::Delta, io_flags: u8, reads: Vec<Read>, wy: WyTune) -> Option<Vec<Draft>> {
    let rows = site.rows.most();
    if rows == 0
        || rows > WY_MAX_ROWS
        || site.seqs == 0
        || site.heads == 0
        || site.heads > WY_MAX_GRID_Y
        || site.width == 0
        || site.width > WY_MAX_WIDTH
        || site.seqs.checked_mul(site.heads)? > WY_MAX_GRID_Y
    {
        return None;
    }
    let groups = wy.groups().min(2);
    let v_tile = match wy.rec_v_tile() {
        0 if site.seqs == 1 && site.heads <= 16 => 8,
        1 => 8,
        _ => 16,
    };
    let max_toks = (64 / site.householder).min(WY_MAX_TOKS);
    let max_chunks = rows
        .div_ceil(max_toks)
        .saturating_add(site.seqs.saturating_mul(2))
        .saturating_add(16)
        .min(rows);
    let tiles = site.width.div_ceil(v_tile);
    if max_chunks > WY_MAX_GRID_X || tiles > WY_MAX_GRID_X {
        return None;
    }
    let _ = max_chunks
        .checked_mul(site.heads)?
        .checked_mul(WY_THREADS)?;
    let _ = site
        .seqs
        .checked_mul(site.heads)?
        .checked_mul(tiles)?
        .checked_mul(WY_THREADS)?;
    let out_elems = rows.checked_mul(site.heads)?.checked_mul(site.width)?;
    let _ = out_elems.checked_mul(site.householder)?.checked_mul(4)?;
    let _ = rows
        .checked_mul(site.kv_heads)?
        .checked_mul(site.householder)?
        .checked_mul(site.key_width)?
        .checked_mul(4)?;
    let _ = site
        .seqs
        .checked_mul(site.heads)?
        .checked_mul(site.key_width)?
        .checked_mul(site.width)?
        .checked_mul(4)?;
    let head_pad = site.seqs.checked_add(3)? & !3;
    let scan_words = 4usize
        .checked_add(head_pad)?
        .checked_add(max_chunks.checked_mul(WY_DESC_WORDS)?)?;
    let _ = scan_words.checked_mul(4)?;
    let prep_words = max_chunks
        .checked_mul(site.heads)?
        .checked_mul(WY_PREP_WORDS)?;
    let _ = prep_words.checked_mul(4)?;
    let scan = CudaDeltaHhWyScan {
        site,
        max_toks,
        max_chunks,
        groups,
    };
    let prep = CudaDeltaHhWyPrep {
        site,
        max_chunks,
        groups,
        io_flags,
    };
    let rec = CudaDeltaHhWyRec {
        site,
        v_tile,
        groups,
        io_flags,
    };
    let d0 = Draft::new(scan, vec![reads[5], reads[6]], scan_words);
    let d1 = Draft::new(
        prep,
        vec![reads[0], reads[1], reads[3], reads[4], Read::Draft(0)],
        prep_words,
    );
    let mut rec_reads = reads;
    let kept = rec_reads.pop()?;
    rec_reads.extend([Read::Draft(0), Read::Draft(1), kept]);
    Some(vec![d0, d1, Draft::new(rec, rec_reads, out_elems)])
}

fn hh_source(k: &CudaDeltaHh) -> Source {
    PORT.source(k.tune, k.mode.entry(k.io_flags != 0))
}

fn hh_needs(k: &CudaDeltaHh) -> Needs {
    let threads = match k.mode {
        HhMode::One128N16 | HhMode::Dec128N16 | HhMode::Wide128N16 => 64,
        _ => 128,
    };
    needs(Backend::Cuda, HH_SMEM, threads)
}

fn hh_accepts(k: &CudaDeltaHh, input: usize, form: &dyn Stored) -> bool {
    accepts_io(k.io_flags, input, form)
}

fn hh_emits(k: &CudaDeltaHh, form: &dyn Stored) -> bool {
    emits_io(k.io_flags, form)
}

fn hh_launches(k: &CudaDeltaHh, step: &Step) -> Vec<Launch> {
    build_launches(&k.site, k.keeping, k.io_flags, k.mode.group(), step)
}

fn hh_commit(k: &CudaDeltaHh) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaDeltaHh { keeping, ..*k })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_delta_hh",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * self.site.householder * 4,
    guess = GUESS * 0.25,
    accepts = rocm_accepts,
    emits = rocm_emits,
    needs = needs(Backend::Rocm, HH_SMEM, 128),
    order = Order::PerConfig,
    source = rocm_source(self.waves, self.mode.entry(self.io_flags != 0)),
    launches = rocm_launches,
    commit = rocm_commit,
    load_key = site_load_key(self.mode as u8, &self.site, self.keeping, self.io_flags, self.waves),
    no_spare,
)]
struct RocmDeltaHh {
    site: sites::Delta,
    keeping: Keeping,
    mode: RocmHhMode,
    waves: Option<usize>,
    io_flags: u8,
}

fn rocm_accepts(k: &RocmDeltaHh, input: usize, form: &dyn Stored) -> bool {
    accepts_io(k.io_flags, input, form)
}

fn rocm_emits(k: &RocmDeltaHh, form: &dyn Stored) -> bool {
    emits_io(k.io_flags, form)
}

fn rocm_launches(k: &RocmDeltaHh, step: &Step) -> Vec<Launch> {
    build_launches(&k.site, k.keeping, k.io_flags, k.mode.group(), step)
}

fn rocm_commit(k: &RocmDeltaHh) -> Option<KernelRef> {
    k.keeping.twin(|keeping| RocmDeltaHh { keeping, ..*k })
}

fn pick_mode(site: &sites::Delta, dec_max: usize, one_row: usize) -> Option<HhMode> {
    let one = one_row == 1 && site.rows.most() == 1 && dec_max >= 1;
    if dec_max > DEC_MAX_ROWS {
        return None;
    }
    match site.key_width {
        128 if one && site.width.is_multiple_of(16) => Some(HhMode::One128),
        128 if site.rows.most() <= dec_max && site.width.is_multiple_of(16) => Some(HhMode::Dec128),
        128 => Some(HhMode::Chunk128),
        64 => Some(HhMode::Chunk64),
        _ => None,
    }
}

fn pick_rocm_mode(site: &sites::Delta, tune: RocmTune) -> Option<RocmHhMode> {
    let rows = site.rows.most();
    let dec_max = tune.dec_max_rows();
    if dec_max > DEC_MAX_ROWS {
        return None;
    }
    let one = tune.one_row() == 1 && rows == 1 && dec_max >= 1;
    let v4_ok = site.width.is_multiple_of(16);
    let dec_v4 = tune.dec_v4() == 1 && v4_ok;
    let chunk_v4 = tune.chunk_v4() == 1 && v4_ok;
    match site.key_width {
        128 if one => Some(if dec_v4 {
            RocmHhMode::One128V4
        } else {
            RocmHhMode::One128V2
        }),
        128 if rows <= dec_max => Some(if dec_v4 {
            RocmHhMode::Dec128V4
        } else {
            RocmHhMode::Dec128V2
        }),
        128 => Some(if chunk_v4 {
            RocmHhMode::Chunk128V4
        } else {
            RocmHhMode::Chunk128V2
        }),
        64 => Some(RocmHhMode::Chunk64),
        _ => None,
    }
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    let (site, io_flags, reads) = match_site(tree, at)?;
    let rows = site.rows.most();
    let plan = plan_target(tree, rows);
    let [dec_max, one_row, slot_rows] = crate::delta::row_knobs(tree, rows);
    let wide =
        rows > DEC_MAX_ROWS && rows <= site.seqs * slot_rows && site.width.is_multiple_of(16);
    let mut mode = match pick_mode(&site, dec_max, one_row)? {
        HhMode::Chunk128 if wide => HhMode::Wide128,
        mode => mode,
    };
    if DecTune::at(&tree.knobs, plan).dec_narrow() == 1 {
        mode = match mode {
            HhMode::One128 => HhMode::One128N16,
            HhMode::Dec128 => HhMode::Dec128N16,
            HhMode::Wide128 => HhMode::Wide128N16,
            mode => mode,
        };
    }
    if mode == HhMode::Chunk128 && !site.rows.runtime() && tree.keeping() == Keeping::Stores {
        let wy = WyTune::at(&tree.knobs, plan);
        if rows >= wy.min_rows()
            && wy.enabled() != 0
            && site.householder <= 16
            && site.heads.is_multiple_of(site.kv_heads)
            && tree.compute_at(at) == Compute::Bf16
            && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 80)
            && let Some(drafts) = wy_drafts(site, io_flags, reads.clone(), wy)
        {
            return Some(Ok(drafts));
        }
    }
    let kernel = CudaDeltaHh {
        site,
        keeping: tree.keeping(),
        mode,
        tune: port.tune(&tree.knobs, &plan),
        io_flags,
    };
    Some(Ok(vec![Draft::new(kernel, reads, site.out())]))
}

fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, io_flags, reads) = match_site(tree, at)?;
    let plan = plan_target(tree, site.rows.most());
    let tune = RocmTune::at(&tree.knobs, plan);
    let mode = pick_rocm_mode(&site, tune)?;
    let kernel = RocmDeltaHh {
        site,
        keeping: tree.keeping(),
        mode,
        waves: tune.waves_per_eu(),
        io_flags,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

rocm_rule!("rocm_delta_hh", propose_rocm);
