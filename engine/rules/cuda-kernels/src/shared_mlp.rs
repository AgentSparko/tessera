//! Fused CUDA SharedMlp SwiGLU, SiTU, and down+residual GEMV rules.

use crate::kit::{form_bf16, kernel_file, plan_target, with_cuda_define};
use tessera_device::{cuda_rule, f32_only};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Knobs, Launch, Load, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

mod site;

pub use site::{PLAIN_BODIES, SITU_BODIES};

const WARPS: usize = 2;
const THREADS: usize = WARPS * 32;
const WIDE_WARPS: usize = 4;
const WIDE_THREADS: usize = WIDE_WARPS * 32;
const MXFP8_WARP_SMEM: usize = 136 * 4;
pub(crate) const MAX_SITU_M: usize = 8;
pub(crate) const MAX_ROWS: usize = (u32::MAX as usize) - WARPS;
const MAX_WIDE_ROWS: usize = (u32::MAX as usize) - WIDE_WARPS;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 256;
const STEP_K: f64 = 256.0;

kernel_file! {
    kernel = "shared_mlp",
    file = "shared_mlp.cu",
    rule = "shared_swiglu_cuda",
    check = propose_swiglu,
    concrete {
        min_groups: SMLP_MIN_GROUPS = 8, knob 1..=16;
        situ_m1_blk: SMLP_SITU_M1_BLK = 4, knob 1..=8;
        situ_m4_blk: SMLP_SITU_M4_BLK = 4, knob 1..=8;
        situ_b_m4_blk: SMLP_SITU_B_M4_BLK = 4, knob 1..=8;
        situ_m8_blk: SMLP_SITU_M8_BLK = 2, knob 1..=4;
        down_add_blk: SMLP_DOWN_ADD_BLK = 4, knob 1..=8;
    }
    entries {
        situ_m1_blk = 6, chip "sm_121";
        situ_b_m4_blk = 6, chip "sm_121";
    }
}

tessera_lower::knob_table! {
    kernel "shared_situ_cuda" as SituTune;
    max_rows = MAX_SITU_M, knob 0..=8;
}

tessera_lower::knob_table! {
    kernel "shared_mlp" as DownTune;
    down_min_groups = 8, knob 1..=16;
    evict, knob 0..=1, unset;
}

fn smlp_evict(knobs: &Knobs, target: Target<'_>) -> bool {
    let default = usize::from(target.chip.starts_with("sm_121"));
    DownTune::at(knobs, target).evict().unwrap_or(default) != 0
}

fn smlp_source(
    tune: base::Tune,
    form: &dyn Stored,
    entry: &'static str,
    evict: bool,
    early: bool,
) -> Source {
    let mut src = PORT.source((tune, tessera_device::mx8_code(form)), entry);
    if early {
        src = with_cuda_define(src, "SMLP_EARLY", 1);
    }
    match evict {
        true => with_cuda_define(src, "SMLP_EVICT", 1),
        false => src,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum WeightKind {
    Bf16,
    Mxfp8,
    Mxfp8p,
    Mxint8,
    Int4,
}

impl WeightKind {
    pub(crate) fn is_mx8(self) -> bool {
        matches!(self, Self::Mxfp8 | Self::Mxint8)
    }

    fn from_form(form: &dyn Stored) -> Option<Self> {
        match form.name() {
            "bf16" => Some(Self::Bf16),
            "mxfp8" => Some(Self::Mxfp8),
            "mxfp8p" => Some(Self::Mxfp8p),
            "mxint8" => Some(Self::Mxint8),
            "int4_g32" => Some(Self::Int4),
            _ => None,
        }
    }

    fn row_bytes(self, k: usize) -> Option<usize> {
        match self {
            Self::Bf16 => k.checked_mul(2),
            Self::Mxfp8 | Self::Mxfp8p | Self::Mxint8 => (k / 32).checked_mul(33),
            Self::Int4 => (k / 32).checked_mul(18),
        }
    }

    fn trip_ops(self, dual: bool) -> Ops {
        let m = if dual { 1.5 } else { 1.0 };
        match self {
            Self::Bf16 => Ops {
                float: 8.0 * m,
                int: 8.0 * m,
                loads: if dual { 3.0 } else { 2.0 },
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
            Self::Mxfp8 | Self::Mxfp8p | Self::Mxint8 => Ops {
                float: 12.0 * m,
                int: 8.0 * m,
                e4m3: 8.0 * m,
                loads: if dual { 3.0 } else { 2.0 },
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
            Self::Int4 => Ops {
                float: 12.0 * m,
                int: 12.0 * m,
                loads: if dual { 3.0 } else { 2.0 },
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
        }
    }
}

macro_rules! smlp_entry {
    ($kind:expr, $op:literal) => {
        match $kind {
            WeightKind::Bf16 => concat!("smlp_", $op, "_bf16"),
            WeightKind::Mxfp8 | WeightKind::Mxint8 => concat!("smlp_", $op, "_mxfp8"),
            WeightKind::Mxfp8p => concat!("smlp_", $op, "_mxfp8p"),
            WeightKind::Int4 => concat!("smlp_", $op, "_int4"),
        }
    };
}

fn situ_entry(kind: WeightKind, m: usize, k: usize, x_bf16: bool) -> &'static str {
    match (kind, k.is_multiple_of(512), x_bf16, m) {
        (WeightKind::Mxfp8 | WeightKind::Mxint8, true, false, 1) => "smlp_situ_mxfp8_m1",
        (WeightKind::Mxfp8 | WeightKind::Mxint8, true, false, 2) => "smlp_situ_mxfp8_m2",
        (WeightKind::Mxfp8 | WeightKind::Mxint8, true, false, 3..=4) => "smlp_situ_mxfp8_m4",
        (WeightKind::Mxfp8 | WeightKind::Mxint8, true, false, _) => "smlp_situ_mxfp8_m8",
        (WeightKind::Mxfp8 | WeightKind::Mxint8, true, true, 1) => "smlp_situ_mxfp8_b_m1",
        (WeightKind::Mxfp8 | WeightKind::Mxint8, true, true, 2) => "smlp_situ_mxfp8_b_m2",
        (WeightKind::Mxfp8 | WeightKind::Mxint8, true, true, 3..=4) => "smlp_situ_mxfp8_b_m4",
        (WeightKind::Mxfp8 | WeightKind::Mxint8, true, true, _) => "smlp_situ_mxfp8_b_m8",
        (WeightKind::Mxfp8 | WeightKind::Mxint8, false, _, 1) => "smlp_situ_mxfp8_g_m1",
        (WeightKind::Mxfp8 | WeightKind::Mxint8, false, _, 2..=4) => "smlp_situ_mxfp8_g_m4",
        (WeightKind::Mxfp8 | WeightKind::Mxint8, false, _, _) => "smlp_situ_mxfp8_g_m8",
        (WeightKind::Bf16, _, _, 1) => "smlp_situ_bf16_m1",
        (WeightKind::Bf16, _, _, 2..=4) => "smlp_situ_bf16_m4",
        (WeightKind::Bf16, _, _, _) => "smlp_situ_bf16_m8",
        (WeightKind::Int4, _, _, 1) => "smlp_situ_int4_m1",
        (WeightKind::Int4, _, _, 2..=4) => "smlp_situ_int4_m4",
        (WeightKind::Int4, _, _, _) => "smlp_situ_int4_m8",
        (WeightKind::Mxfp8p, _, _, _) => unreachable!("mxfp8p declined in situ bounds"),
    }
}

fn down_add_entry(m: usize, k: usize, io_flags: u32) -> &'static str {
    match (k.is_multiple_of(512), (io_flags & 1) != 0, m) {
        (true, false, 1) => "smlp_down_add_mxfp8",
        (true, false, 2) => "smlp_down_add_mxfp8_m2",
        (true, false, 3..=4) => "smlp_down_add_mxfp8_m4",
        (true, false, _) => "smlp_down_add_mxfp8_m8",
        (true, true, 1) => "smlp_down_add_mxfp8_b",
        (true, true, 2) => "smlp_down_add_mxfp8_m2_b",
        (true, true, 3..=4) => "smlp_down_add_mxfp8_m4_b",
        (true, true, _) => "smlp_down_add_mxfp8_m8_b",
        (false, _, 1) => "smlp_down_add_mxfp8_g",
        (false, _, 2..=4) => "smlp_down_add_mxfp8_g_m4",
        (false, _, _) => "smlp_down_add_mxfp8_g_m8",
    }
}

fn situ_smem(kind: WeightKind, k: usize) -> usize {
    if kind.is_mx8() && k.is_multiple_of(512) {
        WIDE_WARPS * 2 * MXFP8_WARP_SMEM
    } else {
        0
    }
}

fn down_add_smem(k: usize) -> usize {
    if k.is_multiple_of(512) {
        WIDE_WARPS * MXFP8_WARP_SMEM
    } else {
        0
    }
}

fn elem_bytes(bf16: bool) -> usize {
    if bf16 { 2 } else { 4 }
}

fn smlp_load(n: usize, k: usize, kind: WeightKind, dual: bool, reads: Vec<f64>) -> Option<Load> {
    Some(Load {
        threads: n.div_ceil(WARPS) * THREADS,
        group: THREADS,
        trips: (k as f64 / STEP_K).max(1.0),
        trip: kind.trip_ops(dual),
        reads,
        written: (4 * n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("shared_swiglu_cuda"),
    sizes = [1, self.n, self.k],
    work = 2 * self.n * self.k,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = PORT.module.needs(0, THREADS),
    accepts = swiglu_accepts,
    emits = f32_only,
    source = PORT.source((self.tune, tessera_device::mx8_code(self.form)), smlp_entry!(self.kind, "swiglu")),
    launches = swiglu_launches,
    shape = Shape::grid((self.n.div_ceil(WARPS), 1), THREADS),
    load = swiglu_load,
    load_key = load_key((self.n, self.k, self.kind, self.tune, self.form.name())),
    pdl,
)]
struct SharedSwigluCuda {
    n: usize,
    k: usize,
    kind: WeightKind,
    form: &'static dyn Stored,
    tune: base::Tune,
}

fn swiglu_accepts(k: &SharedSwigluCuda, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 | 2 => form.name() == k.form.name(),
        _ => false,
    }
}

fn swiglu_load(k: &SharedSwigluCuda, _: usize) -> Option<Load> {
    let w_bytes = k.form.bytes(k.n * k.k) as f64;
    let reads = vec![w_bytes, w_bytes, (4 * k.k) as f64];
    smlp_load(k.n, k.k, k.kind, true, reads)
}

fn one_launch(shape: Option<Shape>, args: Vec<Arg>) -> Vec<Launch> {
    vec![Launch {
        args,
        shape: shape.expect("a grid"),
    }]
}

fn swiglu_launches(k: &SharedSwigluCuda, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::count(k.n),
        Arg::count(k.k),
    ];
    one_launch(k.shape(), args)
}

pub(crate) fn situ_work(m: usize, n: usize, k: usize) -> f64 {
    2.0 * (m as f64) * (n as f64) * (k as f64)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("shared_situ_cuda"),
    order = Order::PerConfig,
    sizes = [self.m, self.n, self.k],
    work = situ_work(self.m, self.n, self.k),
    guess = GUESS * 0.1,
    shape = Shape::grid((self.n.div_ceil(WIDE_WARPS), 1), WIDE_THREADS),
    needs = PORT.module.needs(situ_smem(self.kind, self.k), WIDE_THREADS),
    launches = situ_launches,
    accepts = situ_accepts,
    emits = form_bf16(form) == Some((self.io_flags & 2) != 0),
    source = situ_source(self),
    load = situ_load,
    load_key = load_key((
        (
            self.m,
            self.n,
            self.k,
            self.kind,
            self.evict,
            self.early,
            self.form.name(),
        ),
        (
            self.io_flags,
            self.g_inv.to_bits(),
            self.g_half.to_bits(),
            self.u_inv.to_bits(),
            self.u_cap.to_bits(),
            self.tune,
        ),
    )),
    pdl,
)]
struct SharedSituCuda {
    m: usize,
    n: usize,
    k: usize,
    kind: WeightKind,
    /// Bits: 0=x, 1=y, 2=gate, 3=up, 4=half bf16, 5=split, 6=up_cap, 7=gate_out.
    io_flags: u32,
    g_inv: f32,
    g_half: f32,
    u_inv: f32,
    u_cap: f32,
    early: bool,
    form: &'static dyn Stored,
    tune: base::Tune,
    evict: bool,
}

fn situ_source(k: &SharedSituCuda) -> Source {
    let early = k.early && k.kind.is_mx8() && k.k.is_multiple_of(512);
    smlp_source(
        k.tune,
        k.form,
        situ_entry(k.kind, k.m, k.k, (k.io_flags & 1) != 0),
        k.evict,
        early,
    )
}

fn situ_accepts(k: &SharedSituCuda, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some((k.io_flags & 1) != 0),
        1 | 2 => form.name() == k.form.name(),
        _ => false,
    }
}

fn situ_mcap(kind: WeightKind, m: usize, k: usize) -> f64 {
    match (kind, k.is_multiple_of(512), m) {
        (_, _, 1) => 1.0,
        (WeightKind::Mxfp8 | WeightKind::Mxint8, true, 2) => 2.0,
        (_, _, 2..=4) => 4.0,
        _ => 8.0,
    }
}

fn mx8_wide_ops(
    k: usize,
    m: f64,
    mcap: f64,
    dual: bool,
    held_fast: f64,
    held_slow: f64,
) -> (f64, Ops) {
    let base_f = if dual { 16.0 } else { 4.0 };
    let n_w = if dual { 2.0 } else { 1.0 };
    if k.is_multiple_of(512) {
        (
            (k as f64 / 512.0).max(1.0),
            Ops {
                float: base_f + 16.0 * mcap,
                int: 16.0,
                e4m3: 16.0,
                loads: n_w * 1.03125 + 0.03125 * mcap,
                width: 16.0,
                fresh: 1.0,
                shared: n_w,
                held: held_fast,
                ..Ops::default()
            },
        )
    } else {
        (
            (k as f64 / STEP_K).max(1.0),
            Ops {
                float: base_f + 8.0 * m,
                int: 12.0,
                e4m3: 8.0,
                loads: n_w * 4.0 + 0.03125 * m,
                width: 8.0,
                fresh: 1.0,
                held: held_slow,
                ..Ops::default()
            },
        )
    }
}

fn situ_load(k: &SharedSituCuda, _: usize) -> Option<Load> {
    let x_bf16 = (k.io_flags & 1) != 0;
    let y_bf16 = (k.io_flags & 2) != 0;
    let w_bytes = k.form.bytes(k.n * k.k) as f64;
    let x_bytes = (elem_bytes(x_bf16) * k.m * k.k) as f64;
    let y_bytes = (elem_bytes(y_bf16) * k.m * k.n) as f64;
    let reads = vec![w_bytes, w_bytes, x_bytes];
    let groups = k.n.div_ceil(WIDE_WARPS);
    let m = k.m as f64;
    let mcap = situ_mcap(k.kind, k.m, k.k);
    let (trips, trip) = if k.kind.is_mx8() {
        let held = match (x_bf16, k.m) {
            (false, 1) => 63.0,
            (false, 2) => 80.0,
            (false, 3..=4) => 113.0,
            (false, _) => 151.0,
            (true, 1) => 59.0,
            (true, 2) => 72.0,
            (true, 3..=4) => 91.0,
            (true, _) => 112.0,
        };
        mx8_wide_ops(k.k, m, mcap, true, held, 64.0)
    } else {
        let mut op = k.kind.trip_ops(true);
        op.float += 4.0 * (m - 1.0);
        op.loads += 0.25 * (m - 1.0);
        ((k.k as f64 / STEP_K).max(1.0), op)
    };
    Some(Load {
        threads: groups * WIDE_THREADS,
        group: WIDE_THREADS,
        trips,
        trip,
        reads,
        written: y_bytes,
        flight: 1024.0,
        group_bytes: situ_smem(k.kind, k.k) as f64,
    })
}

fn situ_launches(k: &SharedSituCuda, step: &Step) -> Vec<Launch> {
    one_launch(
        k.shape(),
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(k.m),
            Arg::count(k.n),
            Arg::count(k.k),
            Arg::value(&k.g_inv),
            Arg::value(&k.g_half),
            Arg::value(&k.u_inv),
            Arg::value(&k.u_cap),
            Arg::value(&k.io_flags),
        ],
    )
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed(if self.has_residual {
        "shared_down_scaled_add_cuda"
    } else {
        "shared_down_scaled_cuda"
    }),
    sizes = [1, self.n, self.k],
    work = self.n * self.k,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = PORT.module.needs(0, THREADS),
    accepts = down_accepts,
    emits = f32_only,
    source = down_source(self),
    launches = down_launches,
    shape = Shape::grid((self.n.div_ceil(WARPS), 1), THREADS),
    load = down_load,
    load_key = load_key((
        self.n,
        self.k,
        self.kind,
        self.has_residual,
        self.down_min_groups,
        self.form.name(),
    )),
    pdl,
)]
struct SharedDownScaledCuda {
    n: usize,
    k: usize,
    kind: WeightKind,
    has_residual: bool,
    form: &'static dyn Stored,
    down_min_groups: usize,
}

fn down_source(k: &SharedDownScaledCuda) -> Source {
    let base = PORT.source(
        (
            PORT.tune(&Knobs::default(), &Target::NONE),
            tessera_device::mx8_code(k.form),
        ),
        smlp_entry!(k.kind, "down"),
    );
    with_cuda_define(base, "SMLP_DOWN_MIN_GROUPS", k.down_min_groups)
}

fn down_accepts(k: &SharedDownScaledCuda, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == k.form.name(),
        0 | 2 => form.name() == "f32",
        3 if k.has_residual => form.name() == "f32",
        _ => false,
    }
}

fn down_load(k: &SharedDownScaledCuda, _: usize) -> Option<Load> {
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, (4 * k.k) as f64, 4.0];
    if k.has_residual {
        reads.push((4 * k.n) as f64);
    }
    smlp_load(k.n, k.k, k.kind, false, reads)
}

fn down_launches(k: &SharedDownScaledCuda, step: &Step) -> Vec<Launch> {
    let has_res = u32::from(k.has_residual);
    let residual = step.read(if k.has_residual { 3 } else { 0 });
    one_launch(
        k.shape(),
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            residual,
            step.out(),
            Arg::count(k.n),
            Arg::count(k.k),
            Arg::value(&has_res),
        ],
    )
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("shared_down_add_cuda"),
    source = down_add_source(self),
    shape = Shape::grid((self.n.div_ceil(WIDE_WARPS), 1), WIDE_THREADS),
    launches = down_add_launches,
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    needs = PORT.module.needs(down_add_smem(self.k), WIDE_THREADS),
    accepts = down_add_accepts,
    emits = form_bf16(form) == Some((self.io_flags & 2) != 0),
    load = down_add_load,
    load_key = load_key((
        (self.m, self.n, self.k, self.io_flags),
        (self.tune, self.evict, self.early, self.form.name()),
    )),
    pdl,
)]
struct SharedDownAddCuda {
    m: usize,
    n: usize,
    k: usize,
    /// Bits: 0=x, 1=y, 2=res, 3=mid bf16.
    io_flags: u32,
    early: bool,
    form: &'static dyn Stored,
    tune: base::Tune,
    evict: bool,
}

fn down_add_source(k: &SharedDownAddCuda) -> Source {
    smlp_source(
        k.tune,
        k.form,
        down_add_entry(k.m, k.k, k.io_flags),
        k.evict,
        k.early && k.k.is_multiple_of(512),
    )
}

fn down_add_accepts(k: &SharedDownAddCuda, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some((k.io_flags & 1) != 0),
        1 => form.name() == k.form.name(),
        2 => form_bf16(form) == Some((k.io_flags & 4) != 0),
        _ => false,
    }
}

fn down_add_load(k: &SharedDownAddCuda, _: usize) -> Option<Load> {
    let x_bf16 = (k.io_flags & 1) != 0;
    let x_e = elem_bytes(x_bf16);
    let y_e = elem_bytes((k.io_flags & 2) != 0);
    let o_e = elem_bytes((k.io_flags & 4) != 0);
    let reads = vec![
        k.form.bytes(k.n * k.k) as f64,
        (x_e * k.m * k.k) as f64,
        (o_e * k.m * k.n) as f64,
    ];
    let groups = k.n.div_ceil(WIDE_WARPS);
    let m = k.m as f64;
    let mcap = situ_mcap(WeightKind::Mxfp8, k.m, k.k);
    let held = match (x_bf16, k.m) {
        (true, 1) => 38.0,
        (true, 2) => 44.0,
        (true, 3..=4) => 56.0,
        (true, _) => 72.0,
        (false, 1) => 43.0,
        (false, 2) => 50.0,
        (false, 3..=4) => 64.0,
        (false, _) => 80.0,
    };
    let (trips, trip) = mx8_wide_ops(k.k, m, mcap, false, held, 46.0);
    Some(Load {
        threads: groups * WIDE_THREADS,
        group: WIDE_THREADS,
        trips,
        trip,
        reads,
        written: (y_e * k.m * k.n) as f64,
        flight: 512.0,
        group_bytes: down_add_smem(k.k) as f64,
    })
}

fn down_add_launches(k: &SharedDownAddCuda, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::value(&k.io_flags),
    ];
    one_launch(k.shape(), args)
}

pub(crate) fn check_single_row_bounds(kind: WeightKind, n: usize, k: usize) -> Option<()> {
    if n == 0 || k == 0 || n > MAX_ROWS || k > MAX_K || !k.is_multiple_of(32) {
        return None;
    }
    let groups = n.div_ceil(WARPS);
    u32::try_from(n).ok()?;
    u32::try_from(k).ok()?;
    u32::try_from(groups).ok()?;
    let row_bytes = kind.row_bytes(k)?;
    n.checked_mul(row_bytes)?;
    Some(())
}

pub(crate) fn check_situ_bounds(kind: WeightKind, m: usize, n: usize, k: usize) -> Option<()> {
    if kind == WeightKind::Mxfp8p || m == 0 || m > MAX_SITU_M || n > MAX_WIDE_ROWS {
        return None;
    }
    check_single_row_bounds(kind, n, k)?;
    let groups = n.div_ceil(WIDE_WARPS);
    if groups > i32::MAX as usize {
        return None;
    }
    u32::try_from(m).ok()?;
    m.checked_mul(k)?.checked_mul(4)?;
    m.checked_mul(n)?.checked_mul(4)?;
    Some(())
}

/// Peels unshared views down to a 1-element `f32` scalar.
fn peel_scalar_scale(tree: &Tree, mut t: T) -> Option<T> {
    while !tree.root(t) {
        let node = tree.node(t);
        if node.form.name() != "f32" {
            return None;
        }
        match node.term {
            Term::Op(Op::View(View::Expand { .. } | View::Reshape(_))) => {
                t = *node.args.first()?;
            }
            _ => break,
        }
    }
    (tree.elements(t) == 1 && tree.node(t).form.name() == "f32").then_some(t)
}

fn propose_situ(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let probe = site::match_situ(tree, at, MAX_SITU_M)?;
    let tgt = plan_target(tree, probe.m);
    let max_rows = SituTune::at(&tree.knobs, tgt).max_rows().min(MAX_SITU_M);
    if probe.m > max_rows {
        return None;
    }
    let kernel = SharedSituCuda {
        m: probe.m,
        n: probe.n,
        k: probe.k,
        kind: probe.kind,
        io_flags: probe.io_flags,
        g_inv: probe.g_inv,
        g_half: probe.g_half,
        u_inv: probe.u_inv,
        u_cap: probe.u_cap,
        early: tree.weighed(probe.w_gate) && tree.weighed(probe.w_up),
        form: probe.form,
        tune: port.tune(&tree.knobs, &tgt),
        evict: probe.kind.is_mx8() && probe.k.is_multiple_of(512) && smlp_evict(&tree.knobs, tgt),
    };
    Some(vec![Draft::new(
        kernel,
        [probe.x, probe.w_gate, probe.w_up],
        probe.m * probe.n,
    )])
}

fn propose_swiglu(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    if let Some(drafts) = propose_situ(tree, at, port) {
        return Some(Ok(drafts));
    }
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) || node.form.name() != "f32" {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    if a == b {
        return None;
    }
    for (silu_t, up_t) in [(a, b), (b, a)] {
        if tree.root(silu_t) || tree.root(up_t) {
            continue;
        }
        let s_node = tree.node(silu_t);
        let u_node = tree.node(up_t);
        if s_node.term != Term::Stage(Stage::Act(Act::Silu))
            || s_node.form.name() != "f32"
            || u_node.term != Term::Op(Op::Matmul)
            || u_node.form.name() != "f32"
        {
            continue;
        }
        let [gate_t] = s_node.args[..] else {
            continue;
        };
        if tree.root(gate_t) || tree.node(gate_t).form.name() != "f32" {
            continue;
        }
        let Some(dm) = site::match_dual_mats(tree, gate_t, up_t) else {
            continue;
        };
        if dm.x_bf16 || tree.elements(dm.x) != dm.k || tree.elements(at) != dm.n {
            continue;
        }
        check_single_row_bounds(dm.kind, dm.n, dm.k)?;
        let kernel = SharedSwigluCuda {
            n: dm.n,
            k: dm.k,
            kind: dm.kind,
            form: dm.form,
            tune: port.tune(&tree.knobs, &plan_target(tree, 1)),
        };
        return Some(Ok(vec![Draft::new(
            kernel,
            [dm.x, dm.w_gate, dm.w_up],
            dm.n,
        )]));
    }
    None
}

struct ScaledDownSite {
    x: T,
    w: T,
    scale: T,
    n: usize,
    k: usize,
    kind: WeightKind,
    form: &'static dyn Stored,
}

fn match_scaled_matmul(tree: &Tree, mul_t: T) -> Option<ScaledDownSite> {
    let m_node = tree.node(mul_t);
    if m_node.term != Term::Stage(Stage::Mul) || m_node.form.name() != "f32" {
        return None;
    }
    let [u, v] = m_node.args[..] else {
        return None;
    };
    if u == v {
        return None;
    }
    for (mat_t, scale_t) in [(u, v), (v, u)] {
        if tree.root(mat_t) {
            continue;
        }
        let mat_node = tree.node(mat_t);
        if mat_node.term != Term::Op(Op::Matmul) || mat_node.form.name() != "f32" {
            continue;
        }
        let Some(scale) = peel_scalar_scale(tree, scale_t) else {
            continue;
        };
        if scale == mat_t {
            continue;
        }
        let [x, w] = mat_node.args[..] else {
            continue;
        };
        if !tree.leaf(w) || tree.node(x).form.name() != "f32" {
            continue;
        }
        let w_node = tree.node(w);
        let [n, k] = w_node.shape[..] else {
            continue;
        };
        if tree.elements(x) != k || tree.elements(mul_t) != n {
            continue;
        }
        let Some(kind) = WeightKind::from_form(w_node.form) else {
            continue;
        };
        check_single_row_bounds(kind, n, k)?;
        return Some(ScaledDownSite {
            x,
            w,
            scale,
            n,
            k,
            kind,
            form: w_node.form,
        });
    }
    None
}

/// Matches a scaled matmul plus an `f32` residual.
fn match_down_add(tree: &Tree, at: T) -> Option<(ScaledDownSite, T)> {
    let [a, b] = tree.node(at).args[..] else {
        return None;
    };
    if a == b {
        return None;
    }
    for (mul_t, residual) in [(a, b), (b, a)] {
        if tree.root(mul_t) || tree.node(residual).form.name() != "f32" {
            continue;
        }
        let Some(site) = match_scaled_matmul(tree, mul_t) else {
            continue;
        };
        if tree.elements(residual) != site.n || tree.elements(at) != site.n {
            continue;
        }
        return Some((site, residual));
    }
    None
}

fn propose_down_scaled(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let mut drafts = Vec::new();
    let node = tree.node(at);
    if node.form.name() == "f32" {
        let matched = match node.term {
            Term::Stage(Stage::Add) => match_down_add(tree, at).map(|(s, r)| (s, Some(r))),
            Term::Stage(Stage::Mul) => match_scaled_matmul(tree, at).map(|s| (s, None)),
            _ => None,
        };
        if let Some((site, residual)) = matched {
            let kernel = SharedDownScaledCuda {
                n: site.n,
                k: site.k,
                kind: site.kind,
                has_residual: residual.is_some(),
                form: site.form,
                down_min_groups: DownTune::at(&tree.knobs, plan_target(tree, 1)).down_min_groups(),
            };
            let reads = [site.x, site.w, site.scale].into_iter().chain(residual);
            drafts.push(Draft::new(kernel, reads, site.n));
        }
    }
    let unscaled = site::match_down_adds(tree, at);
    if !unscaled.is_empty() {
        for s in unscaled {
            let tgt = plan_target(tree, s.m);
            let tune = PORT.tune(&tree.knobs, &tgt);
            let evict = smlp_evict(&tree.knobs, tgt);
            let kernel = SharedDownAddCuda {
                m: s.m,
                n: s.n,
                k: s.k,
                io_flags: s.io_flags,
                early: tree.weighed(s.w),
                form: s.form,
                tune,
                evict: s.k.is_multiple_of(512) && evict,
            };
            drafts.push(Draft::new(kernel, [s.x, s.w, s.res], s.m * s.n));
        }
    }
    if drafts.is_empty() {
        return None;
    }
    if drafts.len() > 1 {
        for (i, d) in drafts.iter_mut().enumerate() {
            *d = d.clone().choice(i);
        }
    }
    Some(drafts)
}

cuda_rule!("shared_down_scaled_cuda", propose_down_scaled);
