//! Fused MXFP8 HyperConn up-mix and K%32 linear CUDA rules.

use crate::{flag, match_matmul_with, plain_bf16};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{DimName, Order};
use tessera_linear::io::{mx8_code, mx8_weight, weight_x_accepts, x_accepts};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Step, T, Tree, load_key,
};

#[cfg(test)]
pub(crate) const SRC: &str = include_str!("mxfp8_k32.cu");

const STR_WARPS: usize = 4;
const STR_THREADS: usize = STR_WARPS * 32;
const SHORT_THREADS: usize = 64;
const M16_THREADS: usize = 64;
const TC_THREADS: usize = 128;
const MM_TC_THREADS: usize = 256;
const MAX_HC: usize = 8;
const TC_MIN_M: usize = 17;
/// Max rows using BF16 activations in HyperConn mix.
const A16_MAX_M: usize = 32;

pub(crate) const MAX_M: usize = (u32::MAX as usize) - 128;
pub(crate) const MAX_N: usize = (u32::MAX as usize) - 128;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 256;

const FLAG_X_BF16: u32 = 1 << 0;
const FLAG_HN_BF16: u32 = 1 << 1;
const FLAG_Y_BF16: u32 = 1 << 2;
const FLAG_R_MM: u32 = 1 << 3;
const FLAG_R_SIG: u32 = 1 << 4;
const FLAG_R_MUL: u32 = 1 << 5;
const FLAG_EARLY: u32 = 1 << 6;

mod base {
    use super::*;

    tessera_kernel_registry::kernel_base! {
        kernel "mxfp8_k32";
        abstract {}
        concrete {
            str_min: MK_STR_MIN = 8, knob 1..=9;
            m16_min: MK_M16_MIN = 2, knob 1..=8;
            tc_min: MK_TC_MIN = 2, knob 1..=2;
            n16_min: MK_N16_MIN = 5, knob 1..=6;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["str_min", "m16_min", "tc_min", "n16_min"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        let drafts = propose_hc_up(tree, at, port)?;
        Some(Ok(drafts))
    }
}

tessera_kernel_registry::knob_table! {
    kernel "mxfp8_k32" as DispatchTune;
    m128_min_rows = 65, knob 33..=4096;
    hc4_n16_max_m = 64, knob 0..=64;
    hc4_n16_max_m = 32, chip "sm_121";
    mm_m16_min_ctas = 0, knob 0..=512;
    mm_m16_min_ctas = 48, chip "sm_121";
    mm_tc_min_ctas = 0, knob 0..=512;
    mm_tc_min_ctas = 32, chip "sm_121";
    mm_128_min_ctas = 0, knob 0..=512;
    mm_128_min_ctas = 48, chip "sm_121";
    a16_max_m = A16_MAX_M, knob 0..=32;
}

fn plan_target<'a>(tree: &'a Tree<'_>, fallback: usize) -> Target<'a> {
    Target {
        rows: tree.size(DimName::Rows).unwrap_or(fallback as u64),
        chip: &tree.chip,
    }
}

fn mx_native(tree: &Tree, form: &dyn Stored) -> bool {
    form.name() == "mxfp8" && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120)
}

fn has_bf16_mma(tree: &Tree) -> bool {
    tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 80)
}

tessera_lower::kernel_module! {
    file = "mxfp8_k32.cu",
    base = base,
    rule = "cuda_hc_up_mix_mxfp8",
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ExecMode {
    M1,
    M4,
    ShortM1,
    ShortM4,
    M8,
    M16,
    Tc,
    Hc4M16Tc,
    Hc4M32Tc,
    Hc4M64Tc,
    Hc4Tc,
    /// `Hc4Tc` with BF16 activations: the weights widen exactly.
    Hc4Bf16,
    Hc4128Tc,
    Mm128Tc,
}

impl ExecMode {
    fn pick(
        [m, out_cols, k]: [usize; 3],
        hc: usize,
        allow_tc: bool,
        allow_a16: bool,
        hc_mix: bool,
        d: DispatchTune,
    ) -> Self {
        if !hc_mix && k <= 512 && m == 1 {
            Self::ShortM1
        } else if !hc_mix && k <= 512 && m <= 4 {
            Self::ShortM4
        } else if m == 1 {
            Self::M1
        } else if m <= 4 {
            Self::M4
        } else if !hc_mix
            && m <= 16
            && (!allow_tc
                || d.mm_m16_min_ctas() == 0
                || out_cols.div_ceil(16) < d.mm_m16_min_ctas())
        {
            Self::M8
        } else if allow_a16 && hc_mix && hc == 4 && m <= d.a16_max_m() {
            Self::Hc4Bf16
        } else if allow_tc && hc_mix && hc == 4 && m >= d.m128_min_rows() {
            Self::Hc4128Tc
        } else if allow_tc && hc_mix && hc == 4 && m <= d.hc4_n16_max_m() {
            if m <= 16 {
                Self::Hc4M16Tc
            } else if m <= 32 {
                Self::Hc4M32Tc
            } else {
                Self::Hc4M64Tc
            }
        } else if allow_tc && hc_mix && hc == 4 {
            Self::Hc4Tc
        } else if allow_tc && m < if hc_mix { TC_MIN_M } else { 33 } {
            if !hc_mix
                && d.mm_tc_min_ctas() > 0
                && m >= 17
                && out_cols.div_ceil(128) >= d.mm_tc_min_ctas()
            {
                Self::Tc
            } else {
                Self::M16
            }
        } else if allow_tc && !hc_mix && m >= d.m128_min_rows() {
            let ctas128 = out_cols.div_ceil(128).saturating_mul(m.div_ceil(128));
            if d.mm_128_min_ctas() > 0 && ctas128 < d.mm_128_min_ctas() {
                Self::Tc
            } else {
                Self::Mm128Tc
            }
        } else if allow_tc {
            Self::Tc
        } else {
            Self::M8
        }
    }

    fn threads(self, hc_mix: bool) -> usize {
        match self {
            Self::Hc4Tc | Self::Hc4Bf16 | Self::Hc4128Tc | Self::Mm128Tc => MM_TC_THREADS,
            Self::Tc if !hc_mix => MM_TC_THREADS,
            Self::Tc | Self::Hc4M16Tc | Self::Hc4M32Tc | Self::Hc4M64Tc => TC_THREADS,
            Self::M16 => M16_THREADS,
            Self::ShortM1 | Self::ShortM4 => SHORT_THREADS,
            Self::M1 | Self::M4 | Self::M8 => STR_THREADS,
        }
    }

    fn smem(self, hc_mix: bool, bw: bool) -> usize {
        match (self, hc_mix) {
            (Self::M1, false) => 4_864,
            (Self::M1, true) | (Self::M4 | Self::M8, _) => 2_176,
            (Self::ShortM1 | Self::ShortM4, _) => 4_320,
            (Self::M16, true) => [6_048, 11_232][usize::from(bw)],
            (Self::M16, false) => [6_048, 8_032][usize::from(bw)],
            (Self::Hc4M16Tc, _) => [14_720, 13_984][usize::from(bw)],
            (Self::Hc4M32Tc, _) => [17_024, 18_208][usize::from(bw)],
            (Self::Hc4M64Tc, _) => [21_632, 26_656][usize::from(bw)],
            (Self::Hc4Bf16, _) => 38_208,
            (Self::Hc4Tc, _) | (Self::Tc, false) => [38_144, 37_632][usize::from(bw)],
            (Self::Hc4128Tc | Self::Mm128Tc, _) => [47_360, 46_336][usize::from(bw)],
            (Self::Tc, true) => [24_192, 44_928][usize::from(bw)],
        }
    }

    fn entry(self, hc_mix: bool) -> &'static str {
        match (self, hc_mix) {
            (Self::M1, true) => "mk_hc_m1",
            (Self::M4, true) => "mk_hc_m4",
            (Self::M8, true) => "mk_hc_m8",
            (Self::M16, true) => "mk_hc_m16",
            (Self::Hc4M16Tc, _) => "mk_hc4_m16_tc",
            (Self::Hc4M32Tc, _) => "mk_hc4_m32_tc",
            (Self::Hc4M64Tc, _) => "mk_hc4_m64_tc",
            (Self::Hc4Tc, _) => "mk_hc4_tc",
            (Self::Hc4Bf16, _) => "mk_hc4_bf16_tc",
            (Self::Hc4128Tc, _) => "mk_hc4_128_tc",
            (Self::Tc, true) => "mk_hc_tc",
            (Self::M1, false) => "mk_mm_m1",
            (Self::M4, false) => "mk_mm_m4",
            (Self::ShortM1, _) => "mk_mm_s1",
            (Self::ShortM4, _) => "mk_mm_s4",
            (Self::M8, false) => "mk_mm_m8",
            (Self::M16, false) => "mk_mm_m16",
            (Self::Tc, false) => "mk_mm_tc",
            (Self::Mm128Tc, _) => "mk_mm128_tc",
        }
    }

    fn grid(self, m: usize, out_cols: usize, hc_mix: bool) -> Shape {
        match self {
            Self::M1 if !hc_mix => Shape::grid((out_cols.div_ceil(STR_WARPS * 2), m), STR_THREADS),
            Self::M1 => Shape::grid((out_cols.div_ceil(STR_WARPS), m), STR_THREADS),
            Self::M4 => Shape::grid((out_cols.div_ceil(STR_WARPS), m.div_ceil(4)), STR_THREADS),
            Self::ShortM1 => Shape::grid((out_cols.div_ceil(8), m), SHORT_THREADS),
            Self::ShortM4 => Shape::grid((out_cols.div_ceil(8), m.div_ceil(4)), SHORT_THREADS),
            Self::M8 => Shape::grid((out_cols.div_ceil(STR_WARPS), m.div_ceil(8)), STR_THREADS),
            Self::M16 => Shape::grid((out_cols.div_ceil(16), m.div_ceil(16)), M16_THREADS),
            Self::Hc4M16Tc => Shape::grid((out_cols.div_ceil(16), m.div_ceil(16)), TC_THREADS),
            Self::Hc4M32Tc => Shape::grid((out_cols.div_ceil(16), m.div_ceil(32)), TC_THREADS),
            Self::Hc4M64Tc => Shape::grid((out_cols.div_ceil(16), m.div_ceil(64)), TC_THREADS),
            Self::Hc4Bf16 => Shape::grid((out_cols.div_ceil(32), m.div_ceil(32)), MM_TC_THREADS),
            Self::Hc4Tc => Shape::grid((out_cols.div_ceil(32), m.div_ceil(64)), MM_TC_THREADS),
            Self::Hc4128Tc => Shape::grid((out_cols.div_ceil(32), m.div_ceil(128)), MM_TC_THREADS),
            Self::Mm128Tc => Shape::grid((out_cols.div_ceil(128), m.div_ceil(128)), MM_TC_THREADS),
            Self::Tc if hc_mix => Shape::grid((out_cols.div_ceil(64), m.div_ceil(64)), TC_THREADS),
            Self::Tc => Shape::grid((out_cols.div_ceil(128), m.div_ceil(64)), MM_TC_THREADS),
        }
    }
}

fn elem_bytes(bf16: bool, elems: usize) -> f64 {
    (if bf16 { 2 } else { 4 } * elems) as f64
}

pub(crate) fn check_bounds(m: usize, out_cols: usize, k: usize, hc: usize) -> Option<()> {
    let ok = (1..=MAX_M).contains(&m)
        && (1..=MAX_N).contains(&out_cols)
        && (1..=MAX_K).contains(&k)
        && (1..=MAX_HC).contains(&hc)
        && k.is_multiple_of(32)
        && out_cols.is_multiple_of(16);
    if !ok {
        return None;
    }
    let total_w = out_cols.checked_mul(hc)?;
    if total_w > MAX_N {
        return None;
    }
    u32::try_from(m).ok()?;
    u32::try_from(out_cols).ok()?;
    u32::try_from(k).ok()?;
    u32::try_from(total_w).ok()?;
    u32::try_from(out_cols.div_ceil(STR_WARPS)).ok()?;
    let row_bytes = (k / 32).checked_mul(33)?;
    total_w.checked_mul(row_bytes)?;
    m.checked_mul(k)?.checked_mul(4)?;
    m.checked_mul(total_w)?.checked_mul(4)?;
    Some(())
}

pub(crate) fn check_grid(grid: Shape) -> Option<()> {
    let Shape::Grid { across, down, .. } = grid else {
        return None;
    };
    i32::try_from(across).ok()?;
    u16::try_from(down).ok()?;
    u32::try_from(across.checked_mul(down)?).ok()?;
    Some(())
}

/// Fused MXFP8 HyperConn up-projection, sigmoid gate, and stream mean.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_hc_up_mix_mxfp8",
    sizes = [self.m, self.hc, self.h, self.k],
    work = (self.m as f64) * (self.hc as f64) * (self.h as f64) * (self.k as f64),
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = Needs {
        fp16_tile: true,
        bf16_tile: self.mode == ExecMode::Hc4Bf16,
        ..needs(Backend::Cuda, self.mode.smem(true, self.blackwell), self.mode.threads(true))
    },
    accepts = match input { 0 => plain_bf16(form) == Some((self.flags & FLAG_X_BF16) != 0), 1 => form.name() == self.form.name(), 2 => plain_bf16(form) == Some((self.flags & FLAG_HN_BF16) != 0), _ => false },
    emits = x_accepts(self.flags & FLAG_Y_BF16 != 0, form),
    source = PORT.source((self.tune, mx8_code(self.form)), self.mode.entry(true)),
    launches = hc_launches,
    shape = self.mode.grid(self.m, self.h, true),
    load = hc_load,
    load_key = load_key((
        self.m,
        self.hc,
        self.h,
        self.k,
        self.flags,
        self.mode,
        self.blackwell,
        self.tune,
        self.form.name(),
    )),
    row_slice = (m, 1, 1, 5, 0, 0),
    pdl,
)]
struct HcUpMixMx8 {
    m: usize,
    hc: usize,
    h: usize,
    k: usize,
    flags: u32,
    mode: ExecMode,
    blackwell: bool,
    form: &'static dyn Stored,
    tune: base::Tune,
}

fn hc_launches(k: &HcUpMixMx8, step: &Step) -> Vec<Launch> {
    let mut launch = Launch::plain(step, &[k.m, k.h, k.k, k.hc], k.shape().expect("a grid"));
    launch.args.push(Arg::value(&k.flags));
    vec![launch]
}

fn shared_load(
    mode: ExecMode,
    grid: Shape,
    (m, k, hc): (usize, usize, usize),
    (hc_mix, blackwell, x_bf16): (bool, bool, bool),
    reads: Vec<f64>,
    written: f64,
) -> Option<Load> {
    let Shape::Grid {
        across,
        down,
        threads,
    } = grid
    else {
        return None;
    };
    let tc_ops = |flops: usize, w: usize, force_bf16: bool| {
        let mut o = Ops {
            loads: 1.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        };
        if blackwell && !force_bf16 {
            o.fp8_flops = (flops / threads) as f64;
        } else {
            (o.bf16_flops, o.e4m3) = ((flops / threads) as f64, (w / threads) as f64);
        }
        o
    };
    let (trips, trip) = match mode {
        ExecMode::Hc4128Tc | ExecMode::Mm128Tc => {
            let mut o = tc_ops(2 * 128 * 128 * 64, 128 * 64, false);
            let fl = if blackwell { 72.0 } else { 328.0 };
            (o.float, o.int, o.loads, o.shared, o.held) = (fl, 48.0, 7.0, 13.0, 128.0);
            ((k / 32) as f64 * 0.5, o)
        }
        ExecMode::Hc4Bf16 => {
            let passes = if x_bf16 { 1 } else { 2 };
            (
                (k / 32) as f64 * 0.5,
                tc_ops(2 * 32 * 128 * 64 * passes, 128 * 64, true),
            )
        }
        ExecMode::Hc4M16Tc | ExecMode::Hc4M32Tc | ExecMode::Hc4M64Tc => {
            let (bm, held) = match mode {
                ExecMode::Hc4M16Tc => (16, 72.0),
                ExecMode::Hc4M32Tc => (32, 96.0),
                _ => (64, 126.0),
            };
            let mut o = tc_ops(2 * bm * 64 * 64, 64 * 64, false);
            let fl = (if blackwell { 36.0 } else { 164.0 }) * (bm as f64 / 64.0);
            (o.float, o.int, o.loads, o.shared, o.held) = (fl, 24.0, 4.0, 7.0, held);
            ((k / 32) as f64 * 0.5, o)
        }
        ExecMode::Hc4Tc | ExecMode::Tc if !hc_mix || mode == ExecMode::Hc4Tc => {
            let mut o = tc_ops(2 * 64 * 128 * 64, 128 * 64, false);
            let fl = if blackwell { 36.0 } else { 164.0 };
            (o.float, o.int, o.loads, o.shared, o.held) = (fl, 24.0, 4.0, 7.0, 126.0);
            ((k / 32) as f64 * 0.5, o)
        }
        ExecMode::Tc => {
            let k_chunk = if blackwell { 128 } else { 64 };
            let n_chunks = k.div_ceil(k_chunk);
            let kt = k as f64 / (n_chunks * k_chunk) as f64;
            let mut o = tc_ops(2 * 64 * 64 * k_chunk, 64 * k_chunk, false);
            o.fp8_flops *= kt;
            o.bf16_flops *= kt;
            o.e4m3 *= kt;
            ((hc * n_chunks) as f64, o)
        }
        ExecMode::M16 => {
            let k_chunk = if blackwell { 128 } else { 64 };
            let n_chunks = k.div_ceil(k_chunk);
            let kt = k as f64 / (n_chunks * k_chunk) as f64;
            let mut o = tc_ops(2 * 16 * 16 * k_chunk, 16 * k_chunk, false);
            o.fp8_flops *= kt;
            o.bf16_flops *= kt;
            o.e4m3 *= kt;
            (o.float, o.int, o.loads, o.shared, o.held) = (32.0, 24.0, 4.0, 6.0, 72.0);
            if hc_mix {
                o.float += 8.0;
            }
            ((hc * n_chunks) as f64, o)
        }
        _ => {
            let mut o = Ops {
                width: 16.0,
                ..Ops::default()
            };
            (o.float, o.int, o.loads, o.fresh) = (8.0, 4.0, 1.0, 1.0);
            if mode == ExecMode::M8 {
                let rm = (m as f64 / down as f64).min(8.0);
                let l = 1.0 + 0.5 * rm;
                (o.float, o.int, o.loads, o.fresh) = (33.0 * rm, 8.0 + 4.0 * rm, l, 1.0 / l);
                (o.held, o.e4m3) = (64.0, 16.0);
            }
            ((hc as f64) * (k as f64 / 512.0).max(1.0), o)
        }
    };
    Some(Load {
        threads: across * down * threads,
        group: threads,
        group_bytes: mode.smem(hc_mix, blackwell) as f64,
        trips,
        trip,
        reads,
        written,
        flight: 512.0,
    })
}

fn hc_load(k: &HcUpMixMx8, _: usize) -> Option<Load> {
    let w_bytes = k.form.bytes(k.hc * k.h * k.k) as f64;
    let x_bytes = elem_bytes((k.flags & FLAG_X_BF16) != 0, k.m * k.k);
    let hn_bytes = elem_bytes((k.flags & FLAG_HN_BF16) != 0, k.m * k.hc * k.h);
    let y_bytes = elem_bytes((k.flags & FLAG_Y_BF16) != 0, k.m * k.h);
    shared_load(
        k.mode,
        k.mode.grid(k.m, k.h, true),
        (k.m, k.k, k.hc),
        (true, k.blackwell, (k.flags & FLAG_X_BF16) != 0),
        vec![w_bytes, x_bytes, hn_bytes],
        y_bytes,
    )
}

/// Non-256-aligned `K % 32 == 0` MXFP8 matmul kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mm_mxfp8_k32",
    sizes = [self.m, self.n, self.k],
    work = (self.m as f64) * (self.n as f64) * (self.k as f64),
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = Needs {
        fp16_tile: true,
        ..needs(Backend::Cuda, self.mode.smem(false, self.blackwell), self.mode.threads(false))
    },
    accepts = weight_x_accepts(input, self.flags & FLAG_X_BF16 != 0, self.form, form),
    emits = x_accepts(self.flags & FLAG_Y_BF16 != 0, form),
    source = PORT.source((self.tune, mx8_code(self.form)), self.mode.entry(false)),
    launches = mm_launches,
    shape = self.mode.grid(self.m, self.n, false),
    load = mm_load,
    load_key = load_key((
        self.m,
        self.n,
        self.k,
        self.flags,
        self.mode,
        self.blackwell,
        self.tune,
        self.form.name(),
    )),
    pdl,
)]
struct MmMx8K32 {
    m: usize,
    n: usize,
    k: usize,
    flags: u32,
    mode: ExecMode,
    blackwell: bool,
    form: &'static dyn Stored,
    tune: base::Tune,
}

fn mm_launches(k: &MmMx8K32, step: &Step) -> Vec<Launch> {
    let mut launch = Launch::plain(step, &[k.m, k.n, k.k], k.shape().expect("a grid"));
    launch.args.push(Arg::value(&k.flags));
    vec![launch]
}

fn mm_load(k: &MmMx8K32, _: usize) -> Option<Load> {
    let w_bytes = k.form.bytes(k.n * k.k) as f64;
    let x_bytes = elem_bytes((k.flags & FLAG_X_BF16) != 0, k.m * k.k);
    let y_bytes = elem_bytes((k.flags & FLAG_Y_BF16) != 0, k.m * k.n);
    shared_load(
        k.mode,
        k.mode.grid(k.m, k.n, false),
        (k.m, k.k, 1),
        (false, k.blackwell, (k.flags & FLAG_X_BF16) != 0),
        vec![w_bytes, x_bytes],
        y_bytes,
    )
}

tessera_composites::want! {
    /// The gated mean of HyperConn streams, with its inside forms.
    const UP_MIX = "cuda_hc_up_mix_mxfp8" reads "hc_up_mix" {
        inputs: ["down", "up", "x"],
        outputs: ["mix"],
        values: [],
        taps: ["gate", "mix_w", "gated", "streams"],
        bodies: [0x0dc2_72b6_2fbf_eb5a, 0x8425_74fb_4c54_a4d4],
    }
}

fn propose_hc_up(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let tessera_composites::Named {
        inputs: [down_t, up_t, hn_t],
        outputs: [_],
        taps: [gate, mix_w, gated, streams],
        compute,
        ..
    } = tessera_composites::Named::<3, 1, 0, 0, 4>::find(tree, at, &UP_MIX)?;
    let [.., hc, h] = streams.shape[..] else {
        return None;
    };
    let up_node = tree.node(up_t);
    let [n, k] = up_node.shape[..] else {
        return None;
    };
    let m = tree.elements(at).checked_div(h)?;
    if !tree.leaf(up_t)
        || !mx8_weight(up_node.form)
        || !(2..=MAX_HC).contains(&hc)
        || !k.is_multiple_of(32)
        || n != hc * h
        || tree.elements(down_t) != m * k
        || tree.elements(hn_t) != m * n
        || tree.elements(at) != m * h
    {
        return None;
    }
    let y_bf16 = plain_bf16(writable(tree.node(at).form))?;
    let x_bf16 = plain_bf16(tree.node(down_t).form)?;
    let hn_bf16 = plain_bf16(tree.node(hn_t).form)?;
    let (mm_bf16, sig_bf16) = (plain_bf16(gate.form)?, plain_bf16(mix_w.form)?);
    let (mul_bf16, r_bf16) = (plain_bf16(gated.form)?, plain_bf16(streams.form)?);
    check_bounds(m, h, k, hc)?;
    let flags = flag(x_bf16, FLAG_X_BF16)
        | flag(hn_bf16, FLAG_HN_BF16)
        | flag(y_bf16, FLAG_Y_BF16)
        | flag(mm_bf16, FLAG_R_MM)
        | flag(sig_bf16, FLAG_R_SIG)
        | flag(mul_bf16 || r_bf16, FLAG_R_MUL)
        | flag(tree.weighed(up_t), FLAG_EARLY);
    let allow_tc = compute == Some(Compute::Bf16);
    let allow_a16 = allow_tc && has_bf16_mma(tree);
    let target = plan_target(tree, m);
    let dispatch = DispatchTune::at(&tree.knobs, target);
    let mode = ExecMode::pick([m, h, k], hc, allow_tc, allow_a16, true, dispatch);
    check_grid(mode.grid(m, h, true))?;
    let kernel = HcUpMixMx8 {
        m,
        hc,
        h,
        k,
        flags,
        mode,
        blackwell: mx_native(tree, up_node.form),
        form: up_node.form,
        tune: port.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(kernel, [down_t, up_t, hn_t], m * h)])
}

fn propose_mm_k32(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = match_matmul_with(tree, at, mx8_weight, 32)?;
    if site.k.is_multiple_of(256) || (site.m == 1 && site.k >= 640 && site.k.is_multiple_of(128)) {
        return None;
    }
    check_bounds(site.m, site.n, site.k, 1)?;
    let flags = flag(site.x_bf16, FLAG_X_BF16)
        | flag(site.y_bf16, FLAG_Y_BF16)
        | flag(tree.weighed(site.w_t), FLAG_EARLY);
    let allow_tc = tree.compute_at(at) == Compute::Bf16;
    let allow_a16 = allow_tc && has_bf16_mma(tree);
    let target = plan_target(tree, site.m);
    let dispatch = DispatchTune::at(&tree.knobs, target);
    let mode = ExecMode::pick([site.m, site.n, site.k], 1, allow_tc, allow_a16, false, dispatch);
    check_grid(mode.grid(site.m, site.n, false))?;
    let kernel = MmMx8K32 {
        m: site.m,
        n: site.n,
        k: site.k,
        flags,
        mode,
        blackwell: mx_native(tree, site.form),
        form: site.form,
        tune: PORT.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(
        kernel,
        [site.x_t, site.w_t],
        site.m * site.n,
    )])
}

cuda_rule!("cuda_mm_mxfp8_k32", propose_mm_k32);
