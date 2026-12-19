//! Streaming BF16 and MXFP8 Tensor-Core small-batch matmul rule.

use crate::epi::{SplitK, has_bias2, has_other, r64_ks};
use crate::{Backend, f32_only, io_defs, needs};
use tessera_device::epilogue::{
    self, EPI_BIAS_ADD, EPI_BIAS_SILU, EPI_GELU, EPI_GELU_TANH, EPI_ROW_SCALE_ADD,
};
use tessera_linear::io::{
    RocmSource, epi_f16_accepts, f16_io_accepts, mx8_code, push_epi_reads_sized, x_accepts,
};
use tessera_linear::{
    Epi, MatmulBase, MmDims, check_mm_base_f16, match_cuda_site, match_f16_site, match_mm_site,
};
mod multi;
mod mx8;
mod norm;
mod reduce;
mod tune;

use tune::{
    Bf16SkTune, Bf16Tune, Int4SkTune, Int4Tune, Mxfp8SkTune, Mxfp8Tune, bf16_ks, fit_splits,
    mxi8_ks,
};

#[cfg(test)]
pub(crate) use multi::propose_mm_multi_mx8;
pub(crate) use mx8::propose_mm_mx8;
use mx8::{MxIo, Mxfp8Reduce};
#[cfg(test)]
pub(crate) use mx8::{propose_mm_mxfp8_wide, propose_r64_mx8};
use reduce::FastMmReduce;
pub use reduce::mm_draft;
use tessera_graph::Order;
use tessera_lower::form::{F16_FORM, Load as Stored};
use tessera_lower::{Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Tree};

const LINEAR: &str = include_str!("linear.cu");
const BF16: &str = include_str!("bf16.cu");
const INT4: &str = include_str!("int4.cu");
const MX8: &str = include_str!("mx8.cu");
pub(super) const MX64_SMEM: usize = (64 * 140 + 64 * 36 + 64) * 4;
pub(super) const MX64_DBUF_SMEM: usize = (2 * 64 * 68 + 2 * 64 * 36 + 2 * 64) * 4;
pub(super) const fn mx_small_smem(dbuf: bool) -> usize {
    (if dbuf { 2 * 16 * 140 } else { 2 * 16 * 72 }) * 4
}

tessera_device::device_module!(pub(crate) linear_source, linear_source_with = Cuda("linear.kernel", LINEAR, crate::LOCAL));
tessera_device::device_module!(pub(crate) bf16_source, bf16_source_with = Cuda("bf16_mm.kernel", BF16, crate::LOCAL));
tessera_device::device_module!(pub(crate) int4_source, int4_source_with = Cuda("int4.kernel", INT4, crate::LOCAL));
tessera_device::device_module!(pub(crate) mx8_source, mx8_source_with = Cuda("mx8.kernel", MX8, crate::LOCAL));

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum MmKind {
    Bf16,
    Bf16Split,
    Bf16SplitK,
    Bf16Tall,
    Bf16TallSplit,
    Bf16Wide,
    Bf16Big,
    Mxint8,
    Mxint8Split,
    Mxint8Big,
    Mxfp8,
    Mxfp8Split,
    Mxfp8Wide,
    Mxfp8WideSplit,
    Mxfp8Mid,
    Mxfp8MidSplit,
    Mxfp8Tall,
    Mxfp8TallSplit,
    Mxfp8TallDbuf,
    Mxfp8TallDbufSplit,
    Int4,
    Int4Split,
    Int4Wide,
    Int4WideSplit,
    Int4Tall,
    Int4TallSplit,
    F32Narrow,
    Bf16Narrow,
}

impl MmKind {
    fn name(self) -> &'static str {
        use MmKind::*;
        match self {
            Bf16 | Bf16Split | Bf16Tall | Bf16Wide | Bf16Big | Bf16Narrow => "fast_mm_bf16",
            Bf16SplitK | Bf16TallSplit => "fast_mm_bf16_sk",
            Mxint8 | Mxint8Big => "fast_mm_mxint8",
            Mxint8Split => "fast_mm_mxint8_sk",
            Mxfp8 | Mxfp8Wide | Mxfp8Mid | Mxfp8Tall | Mxfp8TallDbuf => "fast_mm_mxfp8",
            Mxfp8Split | Mxfp8WideSplit | Mxfp8MidSplit | Mxfp8TallSplit | Mxfp8TallDbufSplit => {
                "fast_mm_mxfp8_sk"
            }
            Int4 | Int4Wide | Int4Tall => "fast_mm_int4",
            Int4Split | Int4WideSplit | Int4TallSplit => "fast_mm_int4_sk",
            F32Narrow => "fast_mm_f32",
        }
    }

    fn entry_blk(self) -> (&'static str, &'static str) {
        use MmKind::*;
        match self {
            Bf16 => ("tessera_mm_bf16", "MM_BF16_BLK"),
            Bf16Split => ("tessera_mm_bf16_ks2", "MM_BF16_KS2_BLK"),
            Bf16SplitK => ("tessera_mm_bf16_sk", "MM_BF16_SK_BLK"),
            Bf16Tall => ("tessera_mm_bf64", "MM_BF64_BLK"),
            Bf16TallSplit => ("tessera_mm_bf64_sk", "MM_BF64_SK_BLK"),
            Bf16Wide => ("tessera_mm_bf128", "MM_BF128_BLK"),
            Bf16Big => ("tessera_mm_bf128x128", "MM_BF128X128_BLK"),
            Mxint8 => ("tessera_mm_mxi8", "MM_MXI8_BLK"),
            Mxint8Split => ("tessera_mm_mxi8_sk", "MM_MXI8_SK_BLK"),
            Mxint8Big => ("tessera_mm_mxi8_128", "MM_MXI8_BIG_BLK"),
            Mxfp8 => ("tessera_mm_mxfp8_r8", "MM_MX_R8_BLK"),
            Mxfp8Split => ("tessera_mm_mxfp8_r8_sk", "MM_MX_R8_SK_BLK"),
            Mxfp8Wide => ("tessera_mm_mxfp8_r16", "MM_MX_R16_BLK"),
            Mxfp8WideSplit => ("tessera_mm_mxfp8_r16_sk", "MM_MX_R16_SK_BLK"),
            Mxfp8Mid => ("tessera_mm_mxfp8_r32", "MM_MX_R32_BLK"),
            Mxfp8MidSplit => ("tessera_mm_mxfp8_r32_sk", "MM_MX_R32_SK_BLK"),
            Mxfp8Tall => ("tessera_mm_mxfp8_r64", "MM_MX_R64_BLK"),
            Mxfp8TallSplit => ("tessera_mm_mxfp8_r64_sk", "MM_MX_R64_SK_BLK"),
            Mxfp8TallDbuf => ("tessera_mm_mxfp8_r64_dbuf", "MM_MX_R64_DBUF_BLK"),
            Mxfp8TallDbufSplit => ("tessera_mm_mxfp8_r64_dbuf_sk", "MM_MX_R64_DBUF_SK_BLK"),
            Int4 => ("tessera_mm_int4_r8", "MM_I4_R8_BLK"),
            Int4Split => ("tessera_mm_int4_r8_sk", "MM_I4_R8_SK_BLK"),
            Int4Wide => ("tessera_mm_int4_r16", "MM_I4_R16_BLK"),
            Int4WideSplit => ("tessera_mm_int4_r16_sk", "MM_I4_R16_SK_BLK"),
            Int4Tall => ("tessera_mm_int4_r64", "MM_I4_R64_BLK"),
            Int4TallSplit => ("tessera_mm_int4_r64_sk", "MM_I4_R64_SK_BLK"),
            F32Narrow => ("tessera_mm_f32_narrow", "MM_F32_NARROW_BLK"),
            Bf16Narrow => ("tessera_mm_bf16_narrow", "MM_BF16_NARROW_BLK"),
        }
    }

    fn entry(self) -> &'static str {
        self.entry_blk().0
    }

    fn in_bf16_mm(self) -> bool {
        use MmKind::*;
        matches!(
            self,
            Bf16Tall | Bf16TallSplit | Bf16Wide | Bf16Big | Mxint8 | Mxint8Split | Mxint8Big
        )
    }

    pub(super) fn is_int4(self) -> bool {
        use MmKind::*;
        matches!(
            self,
            Int4 | Int4Split | Int4Wide | Int4WideSplit | Int4Tall | Int4TallSplit
        )
    }

    fn takes_bias2(self) -> bool {
        self.in_bf16_mm() || self.is_int4()
    }

    fn is_mx_small(self) -> bool {
        use MmKind::*;
        matches!(
            self,
            Mxfp8 | Mxfp8Split | Mxfp8Wide | Mxfp8WideSplit | Mxfp8Mid | Mxfp8MidSplit
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn source(
        self,
        [blk, evict]: [Option<u32>; 2],
        [xb, yb, ob]: [bool; 3],
        [xf, yf, of]: [bool; 3],
        [dbuf, w8a16, w_f16]: [bool; 3],
        mode: u32,
        rms_eps: Option<f32>,
        form: &dyn Stored,
    ) -> tessera_lower::Source {
        let blk_def = blk.map(|v| (self.entry_blk().1, v as usize));
        if self.in_bf16_mm() {
            let mut defs = io_defs(blk_def, xb, yb, ob);
            let f16_defs = [
                (w_f16, "W_F16"),
                (xf, "X_F16"),
                (yf, "Y_F16"),
                (of, "O_F16"),
            ];
            defs.extend(
                f16_defs
                    .into_iter()
                    .filter(|(on, _)| *on)
                    .map(|(_, s)| (s, 1)),
            );
            let entry = if epilogue::code(mode) == EPI_ROW_SCALE_ADD {
                defs.push(("MM_ROW_SCALE_ADD", 1));
                match self {
                    MmKind::Bf16Tall => "tessera_mm_bf64_rsa",
                    MmKind::Bf16Wide => "tessera_mm_bf128_rsa",
                    MmKind::Bf16Big => "tessera_mm_bf128x128_rsa",
                    _ => unreachable!("row-scale entry"),
                }
            } else {
                self.entry()
            };
            return bf16_source_with(entry, defs);
        }
        if self.is_int4() {
            let mut defs = io_defs(blk_def, xb, yb, ob);
            if let Some(ev) = evict {
                defs.push(("MM_I4_EVICT", ev as usize));
            }
            defs.extend(crate::rocmfpx_code(form, "MM_I4_FORM"));
            return int4_source_with(self.entry(), defs);
        }
        let mut defs = io_defs(blk_def, xb, yb, ob);
        if self.is_mx_small() {
            if dbuf {
                defs.push(("MM_MX_DBUF", 1));
            }
            if w8a16 {
                defs.push(("MM_MX_W8A16", 1));
            }
        }
        if let Some(eps) = rms_eps {
            defs.push(("RMS_EPS_BITS", eps.to_bits() as usize));
        }
        defs.extend(mx8_code(form));
        linear_source_with(self.entry(), defs)
    }

    fn threads(self) -> usize {
        use MmKind::*;
        match self {
            Bf16Tall | Bf16TallSplit | Bf16Wide | Bf16Big | Mxint8 | Mxint8Split | Mxint8Big
            | Mxfp8Tall | Mxfp8TallSplit | Mxfp8TallDbuf | Mxfp8TallDbufSplit | Int4Tall
            | Int4TallSplit | F32Narrow | Bf16Narrow => 256,
            _ => 128,
        }
    }

    fn smem(self, x_bf16: bool, dbuf: bool) -> usize {
        use MmKind::*;
        let xp = if x_bf16 { 1 } else { 2 };
        let mx = mx_small_smem(dbuf);
        match self {
            Bf16 => ((xp * 16 * 36 + 4 * 8 * 36) * 4).max(16 * 132 * 4),
            Bf16Split | Bf16SplitK => (xp * 2 * 16 * 36 + 4 * 8 * 36) * 4,
            Bf16Tall | Bf16TallSplit => (2 * (64 + 64) * 32) * 4,
            Bf16Wide => (2 * (128 + 64) * 32) * 4,
            Bf16Big => (3 * (128 + 128) * 16) * 4,
            Mxint8 | Mxint8Split => (4 * 128 * 10 + 128 * 16 + 4 * 64 * 16) * 4,
            Mxint8Big => (3 * 128 * 10 + 128 * 16 + 3 * 128 * 16) * 4,
            Mxfp8 | Mxfp8Wide | Mxfp8Mid => mx,
            Mxfp8Split | Mxfp8WideSplit | Mxfp8MidSplit => mx + 16,
            Mxfp8Tall => MX64_SMEM,
            Mxfp8TallSplit => MX64_SMEM + 16,
            Mxfp8TallDbuf | Mxfp8TallDbufSplit => 0,
            Int4 | Int4Split | Int4Wide | Int4WideSplit => 16 * 76 * 4,
            Int4Tall | Int4TallSplit => (128 * 36 + 2 * 64 * 32) * 4,
            F32Narrow => 8 * 17 * 4,
            Bf16Narrow => 8 * 2 * 4,
        }
    }

    fn dynamic_smem(self) -> usize {
        match self {
            MmKind::Mxfp8TallDbuf | MmKind::Mxfp8TallDbufSplit => MX64_DBUF_SMEM,
            _ => 0,
        }
    }

    fn needs_mxfp8_tile(self) -> bool {
        matches!(self, MmKind::Mxfp8TallDbuf | MmKind::Mxfp8TallDbufSplit)
    }

    pub(super) fn fallback_r64(self) -> Option<Self> {
        use MmKind::*;
        match self {
            Bf16Big => Some(Bf16Tall),
            Mxfp8TallDbuf => Some(Mxfp8Tall),
            Mxfp8TallDbufSplit => Some(Mxfp8TallSplit),
            _ => None,
        }
    }

    fn grid(self, m: usize, n: usize, k: usize, ks: usize) -> (usize, usize) {
        use MmKind::*;
        match self {
            Bf16 => (
                n / if k.is_multiple_of(256) { 16 } else { 32 },
                m.div_ceil(16),
            ),
            Bf16Split => (n.div_ceil(16), m.div_ceil(16)),
            Bf16SplitK => (n.div_ceil(16) * ks, m.div_ceil(16)),
            Mxfp8Wide | Int4Wide => (n / 16, m.div_ceil(16)),
            Mxfp8WideSplit | Int4WideSplit => ((n / 16) * ks, m.div_ceil(16)),
            Mxfp8Mid => (n / 16, m.div_ceil(32)),
            Mxfp8MidSplit => ((n / 16) * ks, m.div_ceil(32)),
            Bf16Wide | Mxint8 | Int4Tall => (n.div_ceil(128), m.div_ceil(64)),
            Mxint8Split => (n.div_ceil(128) * ks, m.div_ceil(64)),
            Bf16Big | Mxint8Big => (n.div_ceil(128), m.div_ceil(128)),
            Bf16Tall | Mxfp8Tall | Mxfp8TallDbuf => (n.div_ceil(64), m.div_ceil(64)),
            Bf16TallSplit | Mxfp8TallSplit | Mxfp8TallDbufSplit => {
                (n.div_ceil(64) * ks, m.div_ceil(64))
            }
            Mxfp8 | Int4 => (n / 16, 1),
            Mxfp8Split | Int4Split => ((n / 16) * ks, 1),
            Int4TallSplit => (n.div_ceil(128) * ks, m.div_ceil(64)),
            F32Narrow => {
                if m <= 32 {
                    (n, m)
                } else {
                    (m, 1)
                }
            }
            Bf16Narrow => (n, m),
        }
    }

    fn step(self) -> f64 {
        use MmKind::*;
        match self {
            Bf16 | Bf16Tall | Bf16TallSplit | Bf16Wide => 64.0,
            Bf16Split | Bf16SplitK => 128.0,
            Bf16Big | Mxint8 | Mxint8Split | Mxint8Big => 32.0,
            F32Narrow => 1024.0,
            Bf16Narrow => 2048.0,
            _ => 256.0,
        }
    }

    fn is_split(self) -> bool {
        use MmKind::*;
        matches!(
            self,
            Bf16SplitK
                | Bf16TallSplit
                | Mxint8Split
                | Mxfp8Split
                | Mxfp8WideSplit
                | Mxfp8MidSplit
                | Mxfp8TallSplit
                | Mxfp8TallDbufSplit
                | Int4Split
                | Int4WideSplit
                | Int4TallSplit
        )
    }

    fn is_fused_split(self) -> bool {
        use MmKind::*;
        matches!(self, Mxfp8Split | Mxfp8WideSplit | Mxfp8MidSplit)
    }
}

/// Streaming BF16 and MXFP8 Tensor-Core small-batch matmul.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if is_f16(self.form) { "fast_mm_f16" } else { crate::rocmfpx_mm_name(self.kind.is_int4(), self.kind.is_split(), self.form.name(), self.kind.name()) },
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = mm_accepts,
    emits = f16_io_accepts(self.y_bf16, self.f16_io[1], form),
    needs = mm_needs(self),
    order = Order::PerConfig,
    source = self.kind.source(
        [self.min_blocks, self.evict],
        [self.x_bf16 || self.x_pairs, self.y_bf16, self.o_bf16],
        self.f16_io,
        [self.k.is_multiple_of(512), self.w8a16, is_f16(self.form)],
        self.mode,
        self.rms_eps,
        self.form,
    ),
    launches = mm_launches,
    shape = Shape::grid(
        self.kind.grid(self.m, self.n, self.k, self.ks),
        self.kind.threads(),
    ),
    load = mm_load,
    load_key = tessera_lower::load_key((
        self.m, self.n, self.k, self.ks, self.mode, self.min_blocks, self.evict, self.kind,
        self.form.name(), self.f16_io,
        (self.x_bf16, self.x_pairs, self.y_bf16, self.o_bf16, self.w8a16, self.rms_eps.map(f32::to_bits)),
    )),
    unproven,
)]
struct FastMm {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
    min_blocks: Option<u32>,
    evict: Option<u32>,
    pub(super) kind: MmKind,
    rms_eps: Option<f32>,
    x_bf16: bool,
    y_bf16: bool,
    o_bf16: bool,
    f16_io: [bool; 3],
    w8a16: bool,
    form: &'static dyn Stored,
    /// Input 0 holds BF16 pairs in an f32 scratch buffer.
    x_pairs: bool,
}

fn is_f16(form: &dyn Stored) -> bool {
    form.name() == F16_FORM.name()
}

fn mm_accepts(k: &FastMm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => f16_io_accepts(k.x_bf16, k.f16_io[0], form),
        1 => form.name() == k.form.name(),
        _ => epi_f16_accepts(k.mode, input, 2, [k.o_bf16, k.f16_io[2]], form),
    }
}

fn mm_needs(k: &FastMm) -> Needs {
    let w_f16 = is_f16(k.form);
    let mxfp8 = k.kind.needs_mxfp8_tile();
    Needs {
        fp16_tile: !mxfp8 && !matches!(k.kind, MmKind::F32Narrow | MmKind::Bf16Narrow),
        bf16_tile: false,
        mxfp8_tile: mxfp8,
        dynamic_shared: k.kind.dynamic_smem(),
        ..needs(
            Backend::Cuda,
            k.kind
                .smem(k.x_bf16 || k.f16_io[0] || w_f16, k.k.is_multiple_of(512)),
            k.kind.threads(),
        )
    }
}

fn mm_load(k: &FastMm, _: usize) -> Option<Load> {
    use MmKind::*;
    let w_f16 = is_f16(k.form);
    let x_half = k.x_bf16 || k.f16_io[0] || k.x_pairs;
    let ((across, down), threads) = (k.kind.grid(k.m, k.n, k.k, k.ks), k.kind.threads());
    let x_bytes = (if x_half { 2 } else { 4 } * k.m * k.k) as f64;
    let tall_f16 = w_f16 && k.m > k.n * 8;
    let tall_wide = tall_f16 || (k.form.name() == "bf16" && k.m > k.n * 8 && k.k >= 512);
    let (xt, xc) = match k.kind {
        Bf16Tall | Bf16TallSplit => (64, if tall_f16 { 0 } else { 2 }),
        Bf16Wide | Bf16Big => (128, if tall_wide { 0 } else { 2 }),
        Mxint8 | Mxint8Split | Mxint8Big => (128, 2),
        Mxfp8Tall | Mxfp8TallSplit | Mxfp8TallDbuf | Mxfp8TallDbufSplit if k.m > 64 => (64, 63),
        _ => (0, 0),
    };
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, x_bytes];
    if xt > 0 && xc > 0 {
        reads.resize(2 + k.n.div_ceil(xt).saturating_sub(1).min(xc), x_bytes);
    }
    let o_elem = if k.o_bf16 || k.f16_io[2] { 2.0 } else { 4.0 };
    push_epi_reads_sized(&mut reads, k.mode, o_elem, k.m, k.n);
    let out_mult = if k.kind.is_fused_split() { 1 } else { k.ks };
    let y_elem = if k.y_bf16 || k.f16_io[1] { 2 } else { 4 };
    let mut load = Load {
        threads: across * down * threads,
        group: threads,
        trips: k.k as f64 / (k.kind.step() * k.ks as f64),
        reads,
        written: (y_elem * out_mult * k.m * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    let t = &mut load.trip;
    t.fresh = 1.0;
    let set = |t: &mut tessera_lower::Ops, f: usize, ld: f64| {
        (t.bf16_flops, t.loads, t.width) = (f as f64, ld, 16.0);
    };
    let bf16_f = if k.x_bf16 || k.f16_io[0] || w_f16 {
        512
    } else {
        1024
    };
    match k.kind {
        Bf16 => set(t, bf16_f, 4.0),
        Bf16Split | Bf16SplitK => set(t, bf16_f, 6.0),
        Bf16Big | Bf16Wide | Bf16Tall | Bf16TallSplit if xt == 128 || k.m > 64 => set(
            t,
            if !k.x_bf16 && !w_f16 && xt == 64 {
                2560
            } else {
                32 * xt
            },
            if k.kind == Bf16Big { 4.0 } else { 6.0 },
        ),
        Bf16Big | Bf16Wide | Bf16Tall | Bf16TallSplit => {}
        // A 64x128x32 step: 1024 products per thread.
        Mxint8 | Mxint8Split => set(t, 2048, 4.0),
        Mxint8Big => set(t, 4096, 4.0),
        Mxfp8 | Mxfp8Split | Mxfp8Wide | Mxfp8WideSplit | Mxfp8Mid | Mxfp8MidSplit => {
            mx8::mxfp8_small_load(&mut load, k.kind, k.ks, k.m, k.n, k.x_bf16);
        }
        Mxfp8Tall | Mxfp8TallSplit | Mxfp8TallDbuf | Mxfp8TallDbufSplit => {
            let dbuf = matches!(k.kind, Mxfp8TallDbuf | Mxfp8TallDbufSplit);
            let smem = k.kind.smem(k.x_bf16, k.k.is_multiple_of(512));
            mx8::mx64_tile_ops(&mut load, dbuf, smem, xt > 0);
        }
        Int4 | Int4Split => set(t, 1024, 9.0),
        Int4Wide | Int4WideSplit => set(t, 2048, 9.0),
        Int4Tall | Int4TallSplit => set(t, 16384, 20.5),
        F32Narrow => {
            let cols = if k.m <= 32 { 1 } else { k.n };
            (t.loads, t.width, t.float) = ((1 + cols) as f64, 16.0, (4 * cols) as f64);
        }
        Bf16Narrow => {
            (t.loads, t.width, t.float) = (3.0, 16.0, 16.0);
        }
    }
    Some(load)
}

fn mm_launches(k: &FastMm, step: &Step) -> Vec<Launch> {
    let pick = |ok, i| step.read(if ok { i } else { 0 });
    let mut args = vec![step.read(0), step.read(1), pick(has_other(k.mode), 2)];
    if k.kind.takes_bias2() {
        args.push(pick(has_bias2(k.mode), 3));
    }
    args.extend([
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::value(&k.mode),
    ]);
    if k.kind.is_split() {
        args.push(Arg::count(k.ks));
    }
    if k.kind.is_fused_split() {
        args.extend([step.out_at(1), step.out_at(2)]);
    }
    crate::one_launch(args, k.shape().expect("a grid"))
}

pub(super) struct MmSite {
    pub(super) x: T,
    pub(super) w: T,
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) ks: usize,
    pub(super) kind: MmKind,
    pub(super) min_blocks: Option<u32>,
    pub(super) prep_min_blocks: Option<u32>,
    pub(super) reduce_min_blocks: Option<u32>,
    pub(super) evict: Option<u32>,
    pub(super) rms_eps: Option<f32>,
    pub(super) x_bf16: bool,
    pub(super) x_f16: bool,
    pub(super) x_mx8: bool,
    pub(super) w8a16: bool,
    pub(super) form: &'static dyn Stored,
    /// Convert f32 input to BF16 once before an MXINT8 tile.
    pub(super) x_pairs: bool,
}

impl MmDims for MmSite {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

impl MmSite {
    pub(super) fn rebind(&mut self, tree: &Tree, kind: MmKind, ks: usize) {
        let target = crate::plan_target(tree, self.m);
        (self.kind, self.ks) = (kind, ks);
        self.w8a16 = kind.is_mx_small() && tune::mx_w8a16(&tree.knobs, target, self.m);
        self.min_blocks = kind.min_blocks(&tree.knobs, target);
        self.reduce_min_blocks = kind.reduce_min_blocks(&tree.knobs, target);
        self.evict = kind.evict(&tree.knobs, target);
    }

    pub(super) fn reduce_draft(&self, prev: usize, epi: Epi) -> Draft {
        let reads = [Read::Draft(prev)]
            .into_iter()
            .chain(epi.other.map(Read::Node))
            .chain(epi.bias2.map(Read::Node));
        if epi.y_mx8 || epi.o_mx8 {
            let red = Mxfp8Reduce {
                m: self.m,
                n: self.n,
                ks: self.ks,
                mode: epi.mode,
                min_blocks: self.reduce_min_blocks,
                evict: self.evict,
                y_io: MxIo::from_flags(epi.y_bf16, epi.y_mx8),
                o_io: MxIo::from_flags(epi.o_bf16, epi.o_mx8),
            };
            return Draft::new(red, reads, self.m * self.n);
        }
        let red = FastMmReduce {
            m: self.m,
            n: self.n,
            ks: self.ks,
            mode: epi.mode,
            rocm: RocmSource(None),
            min_blocks: self.reduce_min_blocks,
            y_bf16: epi.y_bf16,
            o_bf16: epi.o_bf16,
        };
        Draft::new(red, reads, self.m * self.n)
    }

    pub(super) fn draft(self, epi: Epi) -> Vec<Draft> {
        let ks = if self.kind.is_split() { self.ks } else { 1 };
        let fused = self.kind.is_fused_split();
        let direct = ks == 1 || fused;
        let mm = FastMm {
            m: self.m,
            n: self.n,
            k: self.k,
            ks,
            mode: if direct { epi.mode } else { 0 },
            min_blocks: self.min_blocks,
            evict: self.evict,
            kind: self.kind,
            rms_eps: self.rms_eps,
            x_bf16: self.x_bf16,
            y_bf16: direct && epi.y_bf16,
            o_bf16: direct && epi.o_bf16,
            f16_io: [self.x_f16, direct && epi.y_f16, direct && epi.o_f16],
            w8a16: self.w8a16,
            form: self.form,
            x_pairs: self.x_pairs,
        };
        let len = self.m * self.k;
        let mut out: Vec<Draft> = match self.x_pairs {
            true => vec![Draft::new(mx8::XBf16 { len }, [self.x], len / 2)],
            false => Vec::new(),
        };
        let x = out.first().map_or(Read::Node(self.x), |_| Read::Draft(0));
        if !direct {
            out.push(Draft::new(
                mm,
                [x, Read::Node(self.w)],
                ks * self.m * self.n,
            ));
            out.push(self.reduce_draft(out.len() - 1, epi));
            return out;
        }
        let reads = [x, Read::Node(self.w)]
            .into_iter()
            .chain(epi.other.map(Read::Node))
            .chain(epi.bias2.map(Read::Node));
        let mut d = Draft::new(mm, reads, self.m * self.n);
        if fused {
            let (_, down) = self.kind.grid(self.m, self.n, self.k, ks);
            d = d
                .scratch(ks * self.m * self.n)
                .counters((self.n / 16) * down);
        }
        out.push(d);
        out
    }
}

/// Validates a multi-row 2D matmul site or explains its rejection.
fn check_mm(tree: &Tree, mat: T, allow_mx8: bool) -> Option<Result<MmSite, String>> {
    let MatmulBase {
        mut x,
        w,
        m,
        n,
        k,
        mut x_bf16,
        x_f16,
        x_mx8,
        form,
    } = match check_mm_base_f16(tree, mat, allow_mx8, 1)? {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    if (!is_f16(form) && (m < 2 || x_f16)) || (is_f16(form) && x_bf16) {
        return None;
    }
    let mut rms_eps = None;
    let target = crate::plan_target(tree, m);
    let bf16_tune = Bf16Tune::at(&tree.knobs, target);
    let split_groups = if x_bf16 {
        bf16_tune
            .bf16_split_groups()
            .unwrap_or_else(|| bf16_tune.split_groups())
    } else {
        bf16_tune.split_groups()
    };
    let (kind, ks) = match form.name() {
        "bf16"
            if m <= 32
                && n <= 64
                && k.is_multiple_of(8)
                && k >= 256
                && let Some((xi, eps)) = crate::gemv::peel_rms(tree, x, k) =>
        {
            x = xi;
            x_bf16 = tree.node(xi).form.name() == "bf16";
            rms_eps = Some(eps);
            (MmKind::Bf16Narrow, 1)
        }
        "bf16"
            if m <= 16
                && (n.is_multiple_of(16) || (n.is_multiple_of(8) && k.is_multiple_of(256)))
                && k.is_multiple_of(128)
                && (!n.is_multiple_of(32) || (n / 32) * m.div_ceil(16) < split_groups) =>
        {
            let chunks = k / if n.is_multiple_of(16) { 128 } else { 256 };
            let ks = fit_splits(Bf16SkTune::at(&tree.knobs, target).splits(), chunks)
                .unwrap_or_else(|| bf16_ks(m, n, k, bf16_tune.target_groups()));
            (
                if ks > 1 {
                    MmKind::Bf16SplitK
                } else {
                    MmKind::Bf16Split
                },
                ks,
            )
        }
        "bf16"
            if (m <= 16 || (n < 4096 && k < 8192))
                && m <= 32
                && n.is_multiple_of(32)
                && k.is_multiple_of(64) =>
        {
            (MmKind::Bf16, 1)
        }
        "bf16" if k.is_multiple_of(16) => {
            let steps = k.div_ceil(32);
            let ks = fit_splits(Bf16SkTune::at(&tree.knobs, target).splits(), steps)
                .unwrap_or_else(|| r64_ks(m, n, steps));
            let big = x_bf16
                && n.is_multiple_of(16)
                && m >= 256
                && n >= bf16_tune.bf128x128_min_n()
                && m.div_ceil(128) * n.div_ceil(128) >= 48;
            let knd = match (ks > 1, big) {
                (true, _) => MmKind::Bf16TallSplit,
                (_, true) => MmKind::Bf16Big,
                _ => MmKind::Bf16Tall,
            };
            (knd, ks)
        }
        "bf16" => return Some(Err(format!("k={k} is not a multiple of 16 for bf16"))),
        "f16" if k.is_multiple_of(16) => {
            let big = n.is_multiple_of(16)
                && m >= 128
                && n >= 128
                && m.div_ceil(128) * n.div_ceil(128) >= 48;
            (
                if big {
                    MmKind::Bf16Big
                } else {
                    MmKind::Bf16Tall
                },
                1,
            )
        }
        "f16" => return Some(Err(format!("k={k} is not a multiple of 16 for f16"))),
        f @ ("mxfp8" | "mxint8") if n.is_multiple_of(16) && k.is_multiple_of(256) => {
            let set = fit_splits(Mxfp8SkTune::at(&tree.knobs, target).splits(), k / 256);
            let mx_tune = Mxfp8Tune::at(&tree.knobs, target);
            // The f16 path spills at 32 rows: tiles take over.
            if f == "mxint8" && m > 16 {
                let steps = k / 32;
                let ks = fit_splits(Bf16SkTune::at(&tree.knobs, target).splits(), steps)
                    .unwrap_or_else(|| mxi8_ks(m, n, steps));
                let big = m >= 256 && m.div_ceil(128) * n.div_ceil(128) >= 48;
                match (ks > 1, big) {
                    (true, _) => (MmKind::Mxint8Split, ks),
                    (false, true) => (MmKind::Mxint8Big, 1),
                    (false, false) => (MmKind::Mxint8, 1),
                }
            } else if m <= mx_tune.tall_rows() {
                let tier = if m <= mx_tune.wide_rows() {
                    0u8
                } else if m <= 16 {
                    1
                } else {
                    2
                };
                let ks =
                    set.unwrap_or_else(|| mx8::mxfp8_ks(n, k, tier > 0, mx_tune.target_groups()));
                let kind = match (tier, ks > 1) {
                    (0, true) => MmKind::Mxfp8Split,
                    (0, false) => MmKind::Mxfp8,
                    (1, true) => MmKind::Mxfp8WideSplit,
                    (1, false) => MmKind::Mxfp8Wide,
                    (_, true) => MmKind::Mxfp8MidSplit,
                    (_, false) => MmKind::Mxfp8Mid,
                };
                (kind, ks)
            } else {
                let (min_g, target) = (mx_tune.tall_min_groups(), mx_tune.tall_target_groups());
                let ks = set.unwrap_or_else(|| mx8::mxfp8_tile_ks(m, n, k, 64, min_g, 64, target));
                // Double-buffered tiles need native E4M3 Tensor-Core codes.
                let kind = match (ks > 1, f == "mxfp8") {
                    (true, true) => MmKind::Mxfp8TallDbufSplit,
                    (false, true) => MmKind::Mxfp8TallDbuf,
                    (true, false) => MmKind::Mxfp8TallSplit,
                    (false, false) => MmKind::Mxfp8Tall,
                };
                (kind, ks)
            }
        }
        f @ ("mxfp8" | "mxint8") if !n.is_multiple_of(16) => {
            return Some(Err(format!("n={n} is not a multiple of 16 for {f}")));
        }
        f @ ("mxfp8" | "mxint8") => {
            return Some(Err(format!("k={k} is not a multiple of 256 for {f}")));
        }
        "int4_g32" | "rocmfp4" | "rocmfp4_fast" | "rocmfp2"
            if n.is_multiple_of(16) && k.is_multiple_of(256) =>
        {
            let chunks = k / 256;
            let i4 = Int4Tune::at(&tree.knobs, target);
            let set = fit_splits(Int4SkTune::at(&tree.knobs, target).splits(), chunks);
            if m <= i4.tall_rows() {
                let nb = (n / 16) * m.div_ceil(16);
                let ks = set.unwrap_or_else(|| SplitK::new(112, 32, [6, 12], 320).ks(chunks, nb));
                let kind = match (m > i4.wide_rows(), ks > 1) {
                    (false, true) => MmKind::Int4Split,
                    (false, false) => MmKind::Int4,
                    (true, true) => MmKind::Int4WideSplit,
                    (true, false) => MmKind::Int4Wide,
                };
                (kind, ks)
            } else {
                let base = n.div_ceil(128) * m.div_ceil(64);
                let ks = set.unwrap_or_else(|| SplitK::new(96, 48, [4, 12], 144).ks(chunks, base));
                (
                    if ks > 1 {
                        MmKind::Int4TallSplit
                    } else {
                        MmKind::Int4Tall
                    },
                    ks,
                )
            }
        }
        f @ ("int4_g32" | "rocmfp4" | "rocmfp4_fast" | "rocmfp2") if !n.is_multiple_of(16) => {
            return Some(Err(format!("n={n} is not a multiple of 16 for {f}")));
        }
        f @ ("int4_g32" | "rocmfp4" | "rocmfp4_fast" | "rocmfp2") => {
            return Some(Err(format!("k={k} is not a multiple of 256 for {f}")));
        }
        "f32" if n <= 16 && k.is_multiple_of(4) && k >= 256 => {
            if let Some((xi, eps)) = crate::gemv::peel_rms(tree, x, k) {
                x = xi;
                x_bf16 = tree.node(xi).form.name() == "bf16";
                rms_eps = Some(eps);
            }
            (MmKind::F32Narrow, 1)
        }
        "f32" if n <= 128 => return None,
        other => {
            return Some(Err(format!(
                "weight form {other} (supports bf16, f16, mxfp8, mxint8, int4_g32, rocmfp4, rocmfp4_fast, rocmfp2)"
            )));
        }
    };
    let min_blocks = kind.min_blocks(&tree.knobs, target);
    let reduce_min_blocks = kind.reduce_min_blocks(&tree.knobs, target);
    Some(Ok(MmSite {
        x,
        w,
        m,
        n,
        k,
        ks,
        kind,
        min_blocks,
        prep_min_blocks: None,
        reduce_min_blocks,
        evict: kind.evict(&tree.knobs, target),
        rms_eps,
        x_bf16,
        x_f16,
        x_mx8,
        w8a16: kind.is_mx_small() && tune::mx_w8a16(&tree.knobs, target, m),
        form,
        x_pairs: matches!(
            kind,
            MmKind::Mxint8 | MmKind::Mxint8Split | MmKind::Mxint8Big
        ) && !x_bf16
            && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 80)
            && Mxfp8Tune::at(&tree.knobs, target).mxint8_bf16_x() == 1,
    }))
}

pub(super) fn mm_site(tree: &Tree, mat: T) -> Option<MmSite> {
    check_mm(tree, mat, false)?.ok()
}

pub(super) fn mm_site_mx8(tree: &Tree, mat: T) -> Option<MmSite> {
    check_mm(tree, mat, true)?.ok()
}

fn match_site_io(
    tree: &Tree,
    at: T,
    pick: fn(&Tree, T) -> Option<MmSite>,
) -> Option<(MmSite, Epi)> {
    let (site, epi) = match_f16_site(tree, at, pick, true)?;
    if !is_f16(site.form) && (epi.y_f16 || epi.o_f16) {
        return None;
    }
    Some((site, epi))
}

pub(crate) fn propose_mm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    use MmKind::*;
    let (mut site, epi) = match_site_io(tree, at, mm_site)?;
    let code = epilogue::code(epi.mode);
    if (site.kind.is_mx_small()
        && (matches!(
            code,
            EPI_GELU_TANH | EPI_GELU | EPI_BIAS_ADD | EPI_BIAS_SILU
        ) || has_bias2(epi.mode)))
        || (code == EPI_ROW_SCALE_ADD && !matches!(site.form.name(), "bf16" | "f16"))
    {
        return None;
    }
    if !site.kind.is_split()
        && !site.kind.takes_bias2()
        && (has_bias2(epi.mode) || code == EPI_ROW_SCALE_ADD)
    {
        matches!(site.form.name(), "bf16" | "f16").then_some(())?;
        let ks = if is_f16(site.form) {
            1
        } else {
            let steps = site.k.div_ceil(32);
            fit_splits(
                Bf16SkTune::at(&tree.knobs, crate::plan_target(tree, site.m)).splits(),
                steps,
            )
            .unwrap_or_else(|| r64_ks(site.m, site.n, steps))
        };
        site.rebind(tree, if ks > 1 { Bf16TallSplit } else { Bf16Tall }, ks);
    }
    Some(site.draft(epi))
}

fn bf128_site(tree: &Tree, mat: T) -> Option<MmSite> {
    let mut site = mm_site(tree, mat)?;
    let tune = Bf16Tune::at(&tree.knobs, crate::plan_target(tree, site.m));
    let tall_cnn = site.m > site.n * 8 && site.k >= 512;
    let min_n = if site.x_bf16 || site.x_f16 || tall_cnn {
        tune.bf128_min_n()
    } else {
        512
    };
    if !matches!(site.form.name(), "bf16" | "f16")
        || site.kind == MmKind::Bf16Big
        || !site.n.is_multiple_of(16)
        || site.m <= 64
        || site.n < min_n
        || site.m.div_ceil(64) * site.n.div_ceil(128) < 32
    {
        return None;
    }
    site.rebind(tree, MmKind::Bf16Wide, 1);
    Some(site)
}

pub(crate) fn propose_mm_bf128(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_site_io(tree, at, bf128_site)?;
    Some(site.draft(epi))
}

pub(crate) fn propose_mm_r64_fallback(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (mut site, epi) = match_site_io(tree, at, mm_site)?;
    let kind = site.kind.fallback_r64()?;
    if has_bias2(epi.mode) && (!kind.takes_bias2() || !matches!(site.form.name(), "bf16" | "f16")) {
        return None;
    }
    site.rebind(tree, kind, site.ks);
    Some(site.draft(epi))
}

fn why_mm(tree: &Tree, at: T) -> Option<String> {
    check_mm(tree, at, false)?.err()
}

crate::cuda_rule!("fast_mm", propose_mm, why = why_mm);
crate::cuda_rule!("fast_mm_r64_fallback", propose_mm_r64_fallback);
crate::cuda_rule!("fast_mm_multi", multi::propose_mm_multi);
crate::cuda_rule!("fast_mm_multi_fallback", multi::propose_mm_multi_fallback);
crate::cuda_rule!("fast_mm_multi_mx8", multi::propose_mm_multi_mx8);
crate::cuda_rule!("fast_mm_multi_mx8_wide", multi::propose_multi_mx8_wide);
crate::cuda_rule!("fast_mm_bf128", propose_mm_bf128);
crate::cuda_rule!("fast_mm_mx8", propose_mm_mx8);
crate::cuda_rule!("fast_mm_mx8_wide", mx8::propose_mm_mx8_wide);
crate::cuda_rule!("fast_mm_mx8_r64", mx8::propose_r64_mx8);
crate::cuda_rule!("fast_mm_mx8_r64_wide", mx8::propose_r64_mx8_wide);
