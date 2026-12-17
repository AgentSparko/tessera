//! RDNA 3/3.5/4 ROCm WMMA GEMM rule.

use crate::plan_target;
use tessera_device::epilogue::{
    EPI_BIAS_BF16, has_bias2, has_other, per_col, per_out, rocm_o_bf16,
};
use tessera_device::{cuda_prefixed, f32_only, rocm_rule};
use tessera_device_linear::{LOCAL, mm_draft};
use tessera_graph::Order;
use tessera_linear::io::{
    RocmSource, THREADS, epi_f16_accepts, f16_io_accepts, pick_divisor, push_epi_reads_sized,
    rocm_needs,
};
use tessera_linear::{Epi, MatmulBase, MmDims, check_mm_base_f16, match_f16_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Read, Shape, Source, Step, T, Tree};

const ROCM_MM: &str = include_str!("mm.cu");
const ROCM_MM_IU8: &str = include_str!("iu8.cu");
const MM_COMMON: (&str, &str) = ("mm_common.cuh", include_str!("mm_common.cuh"));
const MM_LOCAL: &[(&str, &str)] = &[
    LOCAL[0],
    crate::ROCMFPX_CUH,
    MM_COMMON,
    ("gfx12.cuh", include_str!("gfx12.cuh")),
];
const MM_IU8_LOCAL: &[(&str, &str)] = &[LOCAL[0], crate::ROCMFPX_CUH, MM_COMMON];
const MM_THREADS: usize = 128;

tessera_device::device_module!(pub(crate) rocm_mm_source = Rocm("rocm_mm.kernel", ROCM_MM, MM_LOCAL));
tessera_device::device_module!(pub(crate) rocm_mm_iu8 = Rocm("rocm_mm_iu8.kernel", ROCM_MM_IU8, MM_IU8_LOCAL));

tessera_kernel_registry::knob_table! {
    kernel "rocm_mm";
    splits = 0, knob 0..=16;
    mv_max_groups = 160, knob 40..=65535;
    nt_min_elems = 0, knob 0..=67_108_864;
    wide_n_min = 8192, knob 512..=32_768;
    wide_n_min = 512, chip "gfx1201";
    r128_min_m = 1024, knob 128..=4096;
    r128_min_m = 512, chip "gfx1151";
    db_min_k = 0, knob 0..=16_384;
    db64_min_k = 1024, knob 0..=16_384;
    sk_target = 48, knob 32..=320;
    waves_per_eu, knob 1..=16, unset;
    reduce_waves_per_eu, knob 1..=16, unset;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TileTune {
    wide_n_min: usize,
    r128_min_m: usize,
    db_min_k: usize,
    db64_min_k: usize,
    sk_target: usize,
}

fn mm_text(
    base: &'static str,
    waves: Option<usize>,
    red_waves: Option<usize>,
    nt_min: Option<usize>,
    io: [bool; 3],
    f16_io: [bool; 3],
) -> &'static str {
    let defs = [
        waves.map(|v| ("ROCM_MM_WAVES", v)),
        red_waves.map(|v| ("ROCM_MM_RED_WAVES", v)),
        nt_min.map(|v| ("ROCM_MM_NT_MIN_ELEMS", v)),
        io[0].then_some(("ROCM_MM_X_BF16", 1)),
        io[1].then_some(("ROCM_MM_Y_BF16", 1)),
        io[2].then_some(("ROCM_MM_O_BF16", 1)),
        f16_io[0].then_some(("ROCM_MM_X_F16", 1)),
        f16_io[1].then_some(("ROCM_MM_Y_F16", 1)),
        f16_io[2].then_some(("ROCM_MM_O_F16", 1)),
    ];
    cuda_prefixed(base, defs.into_iter().flatten())
}

macro_rules! mm_tile_entry {
    ($pre:literal, $bm:expr, $bn:expr, $split:expr) => {
        match ($bm, $bn, $split) {
            (16, _, false) => concat!($pre, "_r16"),
            (16, _, true) => concat!($pre, "_r16_sk"),
            (32, _, false) => concat!($pre, "_r32"),
            (32, _, true) => concat!($pre, "_r32_sk"),
            (64, 64, false) => concat!($pre, "_r64"),
            (64, 64, true) => concat!($pre, "_r64_sk"),
            (64, _, false) => concat!($pre, "_r64x128"),
            (64, _, true) => concat!($pre, "_r64x128_sk"),
            (_, _, false) => concat!($pre, "_r128"),
            (_, _, true) => concat!($pre, "_r128_sk"),
        }
    };
}

/// Double-buffered BF16 tiles: wide N and long K.
fn bf16_db(bm: usize, bn: usize, k: usize, tile: TileTune) -> bool {
    (bm == 64 && bn > 64 && tile.db64_min_k > 0 && k >= tile.db64_min_k)
        || (bm >= 128 && bn == 128 && tile.db_min_k > 0 && k >= tile.db_min_k)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RocmMmForm {
    Bf16,
    F16,
    F32,
    Int4,
    Q4_0,
    Mxfp8,
    Q8_0,
    RocmFp4,
    RocmFp4Fast,
    RocmFp2,
}

impl RocmMmForm {
    fn is_half(self) -> bool {
        matches!(self, RocmMmForm::Bf16 | RocmMmForm::F16)
    }

    fn is_lowbit(self) -> bool {
        matches!(
            self,
            RocmMmForm::Int4
                | RocmMmForm::Q4_0
                | RocmMmForm::RocmFp4
                | RocmMmForm::RocmFp4Fast
                | RocmMmForm::RocmFp2
        )
    }

    fn entry(self, bm: usize, bn: usize, k: usize, tile: TileTune, split: bool) -> &'static str {
        match self {
            RocmMmForm::Bf16 if bm == 128 && bn == 256 => {
                if split {
                    "rocm_mm_bf16_r128x256_sk"
                } else {
                    "rocm_mm_bf16_r128x256"
                }
            }
            RocmMmForm::Bf16 if bf16_db(bm, bn, k, tile) => match (bm, split) {
                (64, false) => "rocm_mm_bf16_r64x128_db",
                (64, true) => "rocm_mm_bf16_r64x128_db_sk",
                (_, false) => "rocm_mm_bf16_r128_db",
                (_, true) => "rocm_mm_bf16_r128_db_sk",
            },
            RocmMmForm::Bf16 => mm_tile_entry!("rocm_mm_bf16", bm, bn, split),
            RocmMmForm::F16 if bm == 128 && bn == 256 => "rocm_mm_f16_r128x256",
            RocmMmForm::F16 if bf16_db(bm, bn, k, tile) => {
                if bm == 64 {
                    "rocm_mm_f16_r64x128_db"
                } else {
                    "rocm_mm_f16_r128_db"
                }
            }
            RocmMmForm::F16 => mm_tile_entry!("rocm_mm_f16", bm, bn, false),
            RocmMmForm::F32 => self.name(split),
            RocmMmForm::Int4 => mm_tile_entry!("rocm_mm_int4", bm, bn, split),
            RocmMmForm::Q4_0 => mm_tile_entry!("rocm_mm_q4_0", bm, bn, split),
            RocmMmForm::Mxfp8 => mm_tile_entry!("rocm_mm_mxfp8", bm, bn, split),
            RocmMmForm::Q8_0 => mm_tile_entry!("rocm_mm_q8_0", bm, bn, split),
            RocmMmForm::RocmFp4 => mm_tile_entry!("rocm_mm_rocmfp4", bm, bn, split),
            RocmMmForm::RocmFp4Fast => mm_tile_entry!("rocm_mm_rocmfp4_fast", bm, bn, split),
            RocmMmForm::RocmFp2 => mm_tile_entry!("rocm_mm_rocmfp2", bm, bn, split),
        }
    }

    fn name(self, split: bool) -> &'static str {
        const NM: [[&str; 2]; 10] = [
            ["rocm_mm_bf16", "rocm_mm_bf16_sk"],
            ["rocm_mm_f16", "rocm_mm_f16"],
            ["rocm_mm_f32", "rocm_mm_f32_sk"],
            ["rocm_mm_int4_g32", "rocm_mm_int4_g32_sk"],
            ["rocm_mm_q4_0", "rocm_mm_q4_0_sk"],
            ["rocm_mm_mxfp8", "rocm_mm_mxfp8_sk"],
            ["rocm_mm_q8_0", "rocm_mm_q8_0_sk"],
            ["rocm_mm_rocmfp4", "rocm_mm_rocmfp4_sk"],
            ["rocm_mm_rocmfp4_fast", "rocm_mm_rocmfp4_fast_sk"],
            ["rocm_mm_rocmfp2", "rocm_mm_rocmfp2_sk"],
        ];
        NM[self as usize][usize::from(split)]
    }

    fn smem(self, bm: usize, bn: usize, k: usize, tile: TileTune, rdna4: bool) -> usize {
        if self == RocmMmForm::Mxfp8 && rdna4 {
            return 144 * (bm + bn);
        }
        if self.is_half() && bm == 128 && bn == 256 {
            return 48 * 1024;
        }
        if self.is_half() && bf16_db(bm, bn, k, tile) {
            return if bm == 64 { 48 * 1024 } else { 64 * 1024 };
        }
        match (self, bm, bn) {
            (RocmMmForm::Mxfp8 | RocmMmForm::Q8_0, 16, _) => 10 * 1024,
            (k, 16, _) if k.is_half() || k.is_lowbit() => 20 * 1024,
            (k, 32, _) if k.is_half() || k.is_lowbit() => 24 * 1024,
            (RocmMmForm::F32, _, _) => 9 * 1024,
            (_, 64, 64) => 16 * 1024,
            (_, 64, _) => 24 * 1024,
            (_, _, _) => 32 * 1024,
        }
    }
}

fn use_iu8(rdna4: bool, kind: RocmMmForm, m: usize, k: usize) -> bool {
    rdna4 && kind.is_lowbit() && m >= 64 && k.is_multiple_of(256)
}

fn q8_buf_len(m: usize, k: usize) -> usize {
    m * (k / 4) + m * (k / 256)
}

/// Quantizes activations into planar G=256 Q8_0 blocks.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_quant_q8",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    accepts = quant_q8_accepts,
    emits = f32_only,
    needs = rocm_needs(0, THREADS, true),
    order = Order::PerConfig,
    source = Source::rocm(rocm_mm_iu8(), "rocm_quant_q8"),
    launches = quant_q8_launches,
    shape = Shape::grid(
        (self.k / 256, self.m.div_ceil(8)),
        THREADS,
    ),
    load = quant_q8_load,
    load_key = tessera_lower::load_key((self.m, self.k)),
    shared,
    unproven,
)]
struct RocmQuantQ8 {
    m: usize,
    k: usize,
}

fn quant_q8_accepts(_: &RocmQuantQ8, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn quant_q8_launches(q: &RocmQuantQ8, step: &Step) -> Vec<Launch> {
    let shape = q.shape().expect("a grid");
    let args = vec![step.read(0), step.out(), Arg::count(q.m), Arg::count(q.k)];
    vec![Launch { args, shape }]
}

fn quant_q8_load(q: &RocmQuantQ8, _: usize) -> Option<Load> {
    let across = q.k / 256;
    let down = q.m.div_ceil(8);
    Some(Load {
        threads: across * down * THREADS,
        group: THREADS,
        trips: 1.0,
        reads: vec![(4 * q.m * q.k) as f64],
        written: (4 * q8_buf_len(q.m, q.k)) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn prepend_prep(prep: Draft, mut drafts: Vec<Draft>) -> Vec<Draft> {
    for d in &mut drafts {
        for r in &mut d.reads {
            if let Read::Draft(i) = r {
                *i += 1;
            }
        }
    }
    drafts[0].reads[0] = Read::Draft(0);
    drafts.insert(0, prep);
    drafts
}

/// RDNA 3/3.5/4 WMMA GEMM and multi-row BF16 GEMV kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = mm_name(self.kind, self.m, self.ks > 1),
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = mm_accepts,
    emits = f16_io_accepts(self.ks == 1 && self.y_bf16, self.ks == 1 && self.f16_io[1], form),
    needs = rocm_needs(
        self.smem(),
        self.threads(),
        !is_bf16_mv(self.kind, self.m)
            && !self.is_bf16_mv8()
            && !self.is_bf16_mv8_w8()
            && !is_bf16_narrow_n(self.kind, self.m, self.n, self.k)
            && self.kind != RocmMmForm::F32,
    ),
    order = Order::PerConfig,
    source = Source::rocm(
        mm_text(
            if self.iu8 || self.is_bf16_mv8() || self.is_bf16_mv8_w8() {
                rocm_mm_iu8()
            } else {
                rocm_mm_source()
            },
            self.min_blocks,
            None,
            (self.nt_min_elems != 0).then_some(self.nt_min_elems),
            [
                self.x_bf16,
                self.ks == 1 && self.y_bf16,
                self.ks == 1 && per_out(self.mode) && self.o_bf16,
            ],
            [
                self.f16_io[0],
                self.ks == 1 && self.f16_io[1],
                self.ks == 1 && has_other(self.mode) && self.f16_io[2],
            ],
        ),
        self.entry(),
    ),
    launches = mm_launches,
    shape = Shape::grid(self.grid(), self.threads()),
    load = mm_load,
    load_key = tessera_lower::load_key((
        (self.m, self.n, self.k, self.ks), self.mode, self.kind, self.form.name(),
        self.iu8, self.rdna4, self.mv_cap, self.tile,
        (self.x_bf16, self.y_bf16, self.o_bf16), self.f16_io,
    )),
    unproven,
)]
struct RocmMm {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mv_cap: usize,
    nt_min_elems: usize,
    tile: TileTune,
    mode: u32,
    kind: RocmMmForm,
    form: &'static dyn Stored,
    min_blocks: Option<usize>,
    iu8: bool,
    rdna4: bool,
    x_bf16: bool,
    y_bf16: bool,
    o_bf16: bool,
    f16_io: [bool; 3],
}

fn is_bf16_mv(kind: RocmMmForm, m: usize) -> bool {
    matches!(kind, RocmMmForm::Bf16) && m <= 4
}

fn is_bf16_narrow_n(kind: RocmMmForm, m: usize, n: usize, k: usize) -> bool {
    matches!(kind, RocmMmForm::Bf16) && m > 4 && n <= 4 && k >= 256
}

/// Cooperative MV layout for `(n, k)`: `(cols_per_group, groups_per_wg, warps_per_group, threads)`.
fn mv_cfg(n: usize, k: usize) -> (usize, usize, usize, usize) {
    if k >= 2048 && n > 256 {
        (4, 1, 8, THREADS)
    } else if k >= 2048 {
        (1, 1, 8, THREADS)
    } else if k >= 1024 {
        (1, 1, 4, MM_THREADS)
    } else if k >= 512 {
        (1, 2, 2, MM_THREADS)
    } else {
        (1, 4, 1, MM_THREADS)
    }
}

macro_rules! mv_entries {
    ($pre:literal) => {
        [
            [concat!($pre, "_w1"), concat!($pre, "_w1_sk")],
            [concat!($pre, "_w2"), concat!($pre, "_w2_sk")],
            [concat!($pre, "_w4"), concat!($pre, "_w4_sk")],
            [concat!($pre, "_w8"), concat!($pre, "_w8_sk")],
            [concat!($pre, "_w8r4"), concat!($pre, "_w8r4_sk")],
        ]
    };
}

const MV_ENTRIES: [[[[&str; 2]; 5]; 1]; 3] = [
    [mv_entries!("rocm_mm_bf16_mv2")],
    [mv_entries!("rocm_mm_bf16_mv3")],
    [mv_entries!("rocm_mm_bf16_mv4")],
];

impl RocmMm {
    fn is_bf16_mv8(&self) -> bool {
        self.kind == RocmMmForm::Bf16
            && self.ks == 1
            && self.m > 4
            && self.m <= 8
            && self.n > 4
            && (self.k <= 1024 || (self.rdna4 && self.n < 512))
            && self.k.is_multiple_of(8)
    }

    fn is_bf16_mv8_w8(&self) -> bool {
        self.rdna4
            && self.kind == RocmMmForm::Bf16
            && self.ks == 1
            && self.m > 4
            && self.m <= 8
            && self.n >= 512
            && self.k > 1024
            && self.k.is_multiple_of(8)
    }

    fn entry(&self) -> &'static str {
        let split = self.ks > 1;
        if is_bf16_narrow_n(self.kind, self.m, self.n, self.k) {
            return "rocm_mm_bf16_narrow_n";
        }
        if self.is_bf16_mv8() {
            return "rocm_mm_bf16_mv8";
        }
        if self.is_bf16_mv8_w8() {
            return "rocm_mm_bf16_mv8_w8";
        }
        if !is_bf16_mv(self.kind, self.m) {
            let (bm, bn) = mm_tile(self.kind, self.m, self.n, self.k, self.tile);
            if self.iu8 {
                return match self.kind {
                    RocmMmForm::Int4 => mm_tile_entry!("rocm_mm_int4_iu8", bm, bn, split),
                    RocmMmForm::Q4_0 => mm_tile_entry!("rocm_mm_q4_0_iu8", bm, bn, split),
                    RocmMmForm::RocmFp4 => mm_tile_entry!("rocm_mm_rocmfp4_iu8", bm, bn, split),
                    RocmMmForm::RocmFp4Fast => {
                        mm_tile_entry!("rocm_mm_rocmfp4_fast_iu8", bm, bn, split)
                    }
                    RocmMmForm::RocmFp2 => mm_tile_entry!("rocm_mm_rocmfp2_iu8", bm, bn, split),
                    _ => unreachable!(),
                };
            }
            return self.kind.entry(bm, bn, self.k, self.tile, split);
        }
        let (rn, _, nw, _) = mv_cfg(self.n, self.k);
        let wi = match (nw, rn) {
            (1, _) => 0,
            (2, _) => 1,
            (4, _) => 2,
            (8, 1) => 3,
            _ => 4,
        };
        MV_ENTRIES[self.m.clamp(2, 4) - 2][0][wi][usize::from(split)]
    }

    fn smem(&self) -> usize {
        if is_bf16_narrow_n(self.kind, self.m, self.n, self.k) {
            return 4 * 8 * 4;
        }
        if self.is_bf16_mv8() || self.is_bf16_mv8_w8() {
            return 0;
        }
        if is_bf16_mv(self.kind, self.m) {
            let (rn, g, nw, _) = mv_cfg(self.n, self.k);
            return if nw > 1 { g * rn * self.m * nw * 4 } else { 0 };
        }
        let (bm, bn) = mm_tile(self.kind, self.m, self.n, self.k, self.tile);
        if self.iu8 {
            return match (bm, bn) {
                (64, 64) => 9 * 1024,
                (64, _) => 14 * 1024,
                _ => 18 * 1024,
            };
        }
        self.kind.smem(bm, bn, self.k, self.tile, self.rdna4)
    }

    fn threads(&self) -> usize {
        if is_bf16_narrow_n(self.kind, self.m, self.n, self.k) {
            THREADS
        } else if self.is_bf16_mv8() {
            64
        } else if self.is_bf16_mv8_w8() {
            THREADS
        } else if is_bf16_mv(self.kind, self.m) {
            mv_cfg(self.n, self.k).3
        } else {
            match mm_tile(self.kind, self.m, self.n, self.k, self.tile).1 {
                256 => 512,
                128 => THREADS,
                _ => MM_THREADS,
            }
        }
    }

    fn grid(&self) -> (usize, usize) {
        if is_bf16_narrow_n(self.kind, self.m, self.n, self.k) {
            return (self.m.min(self.mv_cap), 1);
        }
        if self.is_bf16_mv8() {
            return (self.n.div_ceil(4), 1);
        }
        if self.is_bf16_mv8_w8() {
            return (self.n.div_ceil(8), 1);
        }
        if is_bf16_mv(self.kind, self.m) {
            let (rn, g, _, _) = mv_cfg(self.n, self.k);
            let cap = mv_cap_for(self.n, self.k, self.mv_cap);
            return (self.n.div_ceil(rn * g).min(cap) * self.ks, 1);
        }
        let (bm, bn) = mm_tile(self.kind, self.m, self.n, self.k, self.tile);
        (self.n.div_ceil(bn) * self.ks, self.m.div_ceil(bm))
    }
}

fn mm_name(kind: RocmMmForm, m: usize, split: bool) -> &'static str {
    match (is_bf16_mv(kind, m), split) {
        (true, false) => "rocm_mm_bf16_mv",
        (true, true) => "rocm_mm_bf16_mv_sk",
        (false, _) => kind.name(split),
    }
}

fn mm_tile(kind: RocmMmForm, m: usize, n: usize, k: usize, tile: TileTune) -> (usize, usize) {
    if kind == RocmMmForm::F32 {
        (32, 32)
    } else if m <= 16 {
        (16, 64)
    } else if (kind.is_half() || kind.is_lowbit()) && m <= 32 {
        (32, 64)
    } else if kind.is_half() {
        if m >= tile.r128_min_m
            && n >= tile.wide_n_min
            && k >= 512
            && (m >= 1024 || m.div_ceil(128) * n.div_ceil(256) >= 32)
        {
            (128, 256)
        } else if m >= tile.r128_min_m
            && n >= 1024
            && k >= 1024
            && m.div_ceil(128) * n.div_ceil(128) >= 32
        {
            (128, 128)
        } else if m > 64 && n >= 128 && m.div_ceil(64) * n.div_ceil(128) >= 32 {
            (64, 128)
        } else {
            (64, 64)
        }
    } else if matches!(kind, RocmMmForm::Mxfp8 | RocmMmForm::Q8_0) {
        if m >= 64 && n >= 128 && m.div_ceil(64) * n.div_ceil(128) >= 32 {
            (64, 128)
        } else {
            (64, 64)
        }
    } else if m >= 128 && n >= 128 && m.div_ceil(128) * n.div_ceil(128) >= 32 {
        (128, 128)
    } else if m > 64 && n >= 128 && m.div_ceil(64) * n.div_ceil(128) >= 32 {
        (64, 128)
    } else {
        (64, 64)
    }
}

fn mm_bk(kind: RocmMmForm, bm: usize, iu8: bool, rdna4: bool) -> usize {
    if iu8 {
        256
    } else if (kind.is_half() || kind.is_lowbit()) && bm <= 32 {
        128
    } else if kind.is_half()
        || matches!(kind, RocmMmForm::Mxfp8 | RocmMmForm::Q8_0)
        || (rdna4 && kind.is_lowbit())
    {
        64
    } else {
        32
    }
}

fn mv_cap_for(n: usize, k: usize, mv_cap: usize) -> usize {
    let (rn, _, nw, _) = mv_cfg(n, k);
    if rn > 1 {
        mv_cap
    } else if nw == 8 {
        mv_cap.max(256)
    } else {
        2048
    }
}

fn mm_accepts(k: &RocmMm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => f16_io_accepts(k.x_bf16, k.f16_io[0], form),
        1 => form.name() == k.form.name(),
        _ if k.ks == 1 => epi_f16_accepts(k.mode, input, 2, [k.o_bf16, k.f16_io[2]], form),
        _ => form.name() == "f32",
    }
}

fn mm_load(k: &RocmMm, _: usize) -> Option<Load> {
    let ((across, down), threads) = (k.grid(), k.threads());
    let x_bytes = if k.iu8 {
        4 * q8_buf_len(k.m, k.k)
    } else if k.x_bf16 || k.f16_io[0] {
        2 * k.m * k.k
    } else {
        4 * k.m * k.k
    };
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, x_bytes as f64];
    if k.ks == 1 {
        let o_elem = if k.o_bf16 || k.f16_io[2] { 2.0 } else { 4.0 };
        push_epi_reads_sized(&mut reads, k.mode, o_elem, k.m, k.n);
    }
    let (step_k, passes) = if is_bf16_narrow_n(k.kind, k.m, k.n, k.k) {
        (2048, k.m.div_ceil(k.m.min(k.mv_cap)))
    } else if is_bf16_mv(k.kind, k.m) {
        let (rn, g, nw, _) = mv_cfg(k.n, k.k);
        let total = k.n.div_ceil(rn * g);
        (
            nw * 256,
            total.div_ceil(total.min(mv_cap_for(k.n, k.k, k.mv_cap))),
        )
    } else {
        (
            mm_bk(
                k.kind,
                mm_tile(k.kind, k.m, k.n, k.k, k.tile).0,
                k.iu8,
                k.rdna4,
            ),
            1,
        )
    };
    let mut load = Load {
        threads: across * down * threads,
        group: threads,
        trips: (k.k.div_ceil(step_k) as f64 / k.ks as f64).max(1.0) * passes as f64,
        reads,
        written: (if k.ks == 1 && (k.y_bf16 || k.f16_io[1]) {
            2
        } else {
            4
        } * k.ks
            * k.m
            * k.n) as f64,
        flight: 1024.0,
        group_bytes: k.smem() as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn mm_launches(k: &RocmMm, step: &Step) -> Vec<Launch> {
    let opt = |ok, idx| step.read(if k.ks == 1 && ok { idx } else { 0 });
    let mut args = vec![
        step.read(0),
        step.read(1),
        opt(has_other(k.mode), 2),
        opt(has_bias2(k.mode), 3),
        step.out(),
    ];
    args.extend([k.m, k.n, k.k].map(Arg::count));
    args.extend([Arg::value(&k.mode), Arg::count(k.ks)]);
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

struct RocmSite {
    x: T,
    w: T,
    mm: RocmMm,
    red_min_blocks: Option<usize>,
}

impl MmDims for RocmSite {
    fn dims(&self) -> (usize, usize) {
        (self.mm.m, self.mm.n)
    }
}

impl RocmSite {
    fn draft(mut self, epi: Epi) -> Vec<Draft> {
        let ks = self.mm.ks;
        let mode = epi.mode
            | if per_col(epi.mode) && epi.o_bf16 {
                EPI_BIAS_BF16
            } else {
                0
            };
        let o_bf16 = epi.o_bf16 || rocm_o_bf16(mode);
        self.mm.mode = if ks > 1 { 0 } else { mode };
        self.mm.y_bf16 = ks == 1 && epi.y_bf16;
        self.mm.o_bf16 = ks == 1 && o_bf16;
        self.mm.f16_io[1] = ks == 1 && epi.y_f16;
        self.mm.f16_io[2] = ks == 1 && epi.o_f16;
        let (m, n, k, iu8) = (self.mm.m, self.mm.n, self.mm.k, self.mm.iu8);
        let red_io = [false, epi.y_bf16, per_out(mode) && o_bf16];
        let drafts = mm_draft(
            self.mm,
            [m, n],
            [self.x, self.w],
            ks,
            mode,
            [epi.other, epi.bias2],
            [epi.y_bf16, o_bf16],
            RocmSource(Some(mm_text(
                rocm_mm_source(),
                None,
                self.red_min_blocks,
                None,
                red_io,
                [false; 3],
            ))),
        );
        if iu8 {
            let prep = Draft::new(RocmQuantQ8 { m, k }, [Read::Node(self.x)], q8_buf_len(m, k));
            return prepend_prep(prep, drafts);
        }
        drafts
    }
}

fn rocm_mv_ks(n: usize, k: usize) -> usize {
    let (rn, g, nw, _) = mv_cfg(n, k);
    let k8 = k / 8;
    let base = n.div_ceil(rn * g);
    if nw >= 4 && (base >= 40 || k < 32768) {
        return 1;
    }
    if k8 < 128 || base >= 192 {
        return 1;
    }
    let cap = if base >= 64 { 4 } else { 12 }.min(k8 / 32);
    let want = 192usize.div_ceil(base).clamp(1, cap);
    pick_divisor(k8, want, cap)
}

fn rocm_mm_ks(
    kind: RocmMmForm,
    m: usize,
    n: usize,
    k: usize,
    tile: TileTune,
    iu8: bool,
    rdna4: bool,
) -> usize {
    if is_bf16_narrow_n(kind, m, n, k) {
        return 1;
    }
    if is_bf16_mv(kind, m) {
        return rocm_mv_ks(n, k);
    }
    let (bm, bn) = mm_tile(kind, m, n, k, tile);
    let bk = mm_bk(kind, bm, iu8, rdna4);
    let chunks = k.div_ceil(bk);
    let base = n.div_ceil(bn) * m.div_ceil(bm);
    if bk == 256 {
        if chunks < 4 || base >= 32 {
            return 1;
        }
        let cap = if base >= 16 { 4 } else { 8 }.min(chunks / 2);
        let want = 48usize.div_ceil(base).clamp(1, cap);
        return pick_divisor(chunks, want, cap);
    }
    if bk == 128 {
        if kind == RocmMmForm::Bf16 && m > 4 && m <= 8 && (rdna4 || k <= 1024) {
            // Keep ks=2 on 8x2048x2048 for bm_wide_f32 fusion.
            if n == 2048 && k == 2048 {
                return 2;
            }
            return 1;
        }
        let (cap, want) = if kind.is_lowbit() {
            if chunks < 8 || base >= 96 {
                return 1;
            }
            let cap = if base < 16 { 10 } else { 5 };
            (cap, 160usize)
        } else if base < 16 && chunks >= 8 {
            (8, 48)
        } else if m <= 8 && base < 64 && chunks >= 32 {
            (4, 160)
        } else {
            return 1;
        };
        let cap = cap.min(chunks / 2);
        return pick_divisor(chunks, want.div_ceil(base).clamp(1, cap), cap);
    }
    let min_chunks = if bk == 64 { 16 } else { 32 };
    let div = if bk == 64 { 2 } else { 4 };
    if matches!(kind, RocmMmForm::Mxfp8 | RocmMmForm::Q8_0) && bm == 16 {
        if chunks < min_chunks || base >= 128 {
            return 1;
        }
        let max_ks = if base < 16 { 16 } else { 4 };
        let cap = max_ks.min(chunks / div);
        let want = 160usize.div_ceil(base).clamp(1, cap);
        return pick_divisor(chunks, want, cap);
    }
    let max_base = (tile.sk_target * 2) / 3;
    if chunks < min_chunks || base >= max_base {
        return 1;
    }
    let cap = if base >= 16 { 4 } else { 8 }.min(chunks / div);
    let want = tile.sk_target.div_ceil(base).clamp(1, cap);
    pick_divisor(chunks, want, cap)
}

fn check_mm(tree: &Tree, mat: T) -> Option<Result<RocmSite, String>> {
    let MatmulBase {
        x,
        w,
        m,
        n,
        k,
        x_bf16,
        x_f16,
        form,
        ..
    } = match check_mm_base_f16(tree, mat, false, 1)? {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    if m < 2 && form.name() != "f16" {
        return None;
    }
    if (x_bf16 && !matches!(form.name(), "bf16" | "q8_0")) || (x_f16 && form.name() != "f16") {
        return None;
    }
    let (kind, k_req) = match form.name() {
        "bf16" => (RocmMmForm::Bf16, if m <= 32 { 8 } else { 16 }),
        "f16" => (RocmMmForm::F16, if m <= 32 { 8 } else { 16 }),
        "f32" => (RocmMmForm::F32, 4),
        "int4_g32" => (RocmMmForm::Int4, 32),
        "q4_0" => (RocmMmForm::Q4_0, 32),
        "mxfp8" => (RocmMmForm::Mxfp8, 32),
        "q8_0" => (RocmMmForm::Q8_0, 32),
        "rocmfp4" => (RocmMmForm::RocmFp4, 32),
        "rocmfp4_fast" => (RocmMmForm::RocmFp4Fast, 32),
        "rocmfp2" => (RocmMmForm::RocmFp2, 32),
        other => {
            return Some(Err(format!(
                "weight form {other} (supports f32, f16, bf16, int4_g32, q4_0, mxfp8, q8_0, rocmfp4, rocmfp4_fast, rocmfp2)"
            )));
        }
    };
    if !k.is_multiple_of(k_req) {
        return Some(Err(format!(
            "k={k} is not a multiple of {k_req} for {}",
            form.name()
        )));
    }
    let rdna4 = tree.chip.starts_with("gfx12");
    let iu8 = use_iu8(rdna4, kind, m, k);
    let tune = Tune::at(&tree.knobs, plan_target(tree, m));
    let tile = TileTune {
        wide_n_min: tune.wide_n_min(),
        r128_min_m: tune.r128_min_m(),
        db_min_k: tune.db_min_k(),
        db64_min_k: tune.db64_min_k(),
        sk_target: tune.sk_target(),
    };
    let splits = tune.splits();
    let ks = if kind == RocmMmForm::F16 {
        1
    } else if splits == 0 {
        rocm_mm_ks(kind, m, n, k, tile, iu8, rdna4)
    } else if is_bf16_mv(kind, m) {
        pick_divisor(k / 8, splits, splits)
    } else {
        let bk = mm_bk(kind, mm_tile(kind, m, n, k, tile).0, iu8, rdna4);
        pick_divisor(k.div_ceil(bk), splits, splits)
    };
    Some(Ok(RocmSite {
        x,
        w,
        mm: RocmMm {
            m,
            n,
            k,
            ks,
            mv_cap: tune.mv_max_groups(),
            nt_min_elems: tune.nt_min_elems(),
            tile,
            mode: 0,
            kind,
            form,
            min_blocks: tune.waves_per_eu(),
            iu8,
            rdna4,
            x_bf16,
            y_bf16: false,
            o_bf16: false,
            f16_io: [x_f16, false, false],
        },
        red_min_blocks: tune.reduce_waves_per_eu(),
    }))
}

fn mm_site(tree: &Tree, mat: T) -> Option<RocmSite> {
    check_mm(tree, mat)?.ok()
}

fn propose_rocm_mm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_f16_site(tree, at, mm_site, false)?;
    let bf16_ok = matches!(site.mm.kind, RocmMmForm::Bf16 | RocmMmForm::Q8_0);
    let bad_bf16 = !bf16_ok && (epi.y_bf16 || (per_out(epi.mode) && epi.o_bf16));
    let bad_f16 = site.mm.kind != RocmMmForm::F16 && (epi.y_f16 || epi.o_f16);
    if bad_bf16 || bad_f16 {
        return None;
    }
    Some(site.draft(epi))
}

fn why_mm(tree: &Tree, at: T) -> Option<String> {
    check_mm(tree, at)?.err()
}

rocm_rule!("rocm_mm", propose_rocm_mm, why = why_mm);
