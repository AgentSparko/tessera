//! CUDA int8 and fp8 group matmuls, and grouped MXFP4 MoE.

mod fp8_g128;
mod grouped_mx4;
mod grouped_mx4_prep;

pub use grouped_mx4::match_swiglu_pair;
pub use grouped_mx4_prep::{MixMatch, PickSite, match_mix, match_mx4_pick_any};

use tessera_device::{Backend, cuda_rule, f32_only, needs};
use tessera_device::{form_bf16 as plain_bf16, match_matmul};
use tessera_graph::Order;
use tessera_lower::form::{ActDtype, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
};
use tessera_lower::{GUESS, load_key};

const SRC: &str = include_str!("int8_g.cu");

tessera_device::device_module!(
    cuda_text,
    cuda_source_with = Cuda(
        "int8_g.kernel",
        SRC,
        &[
            (
                "linear_util.cuh",
                include_str!("../../cuda-linear/src/linear_util.cuh")
            ),
            (
                "prefill_util.cuh",
                include_str!("../../cuda-linear/src/prefill_util.cuh")
            ),
            ("int8_g_a8.cuh", include_str!("int8_g_a8.cuh"))
        ]
    )
);

tessera_lower::knob_table! {
    kernel "cuda_int8_g" as Tune;
    warps = 4, knob 1..=8;
    warps = 8, rows 1..=1, chip "sm_121";
    rn = 4, knob 1..=8;
    mv_wave_ctas = 128, knob 0..=4096;
    mv_wave_ctas = 640, chip "sm_120";
    mv_splits = 0, knob 0..=16;
    mv_sk_wave_ctas = 0, knob 0..=4096;
    mv_sk_wave_ctas = 1536, rows 1..=1, chip "sm_120";
    mv_sk_wave_ctas = 1024, rows 2..=8, chip "sm_120";
    mv_max_splits = 8, knob 1..=16;
    mv_stream, knob 0..=1, unset;
    g128_rn, knob 1..=8, unset;
    g128_rn = 2, rows 7..=8, chip "sm_121";
    min_rows = 9, knob 2..=4096;
    min_rows = 2, chip "sm_120";
    min_rows = 5, chip "sm_121";
    small_max_rows = 64, knob 0..=4096;
    small_max_rows = 512, chip "sm_120";
    tall_min_ctas = 0, knob 0..=4096;
    tall_min_ctas = 96, chip "sm_120";
    small_warps = 4, knob 1..=4;
    small_narrow_n, knob 0..=8192, unset;
    small_splits = 0, knob 0..=16;
    small_wave_ctas = 96, knob 0..=2048;
    small_wave_ctas = 144, rows 17..=48, chip "sm_121";
    small_wave_ctas = 384, chip "sm_120";
    small_wave_ctas = 564, rows 2..=16, chip "sm_120";
    small_max_splits = 4, knob 1..=16;
    small_max_splits = 8, chip "sm_120";
    small_blk = 1, knob 1..=8;
    small_blk = 3, chip "sm_121";
    small_stream = 0, knob 0..=2;
    small_stream = 2, chip "sm_121";
    small_mt48 = 0, knob 0..=1;
    small_mt48 = 1, chip "sm_121";
    small_half_x = 0, knob 0..=2;
    small_half_x = 2, rows 49..=64, chip "sm_121";
    swizzle = 8, knob 1..=64;
    swizzle = 4, rows 65..=4096, chip "sm_121";
    swizzle = 16, chip "sm_120";
    fast_pipe = 1, knob 0..=1;
    pipe_min_rows = 129, knob 1..=4096;
    pipe_min_rows = 1, chip "sm_121";
    a8, knob 0..=1, unset;
    a8_min_rows = 17, knob 1..=4096;
}

/// Each int8 group form and its group size.
const FORMS: [(&str, usize); 4] = [
    ("int8_g16", 16),
    ("q8_0", 32),
    ("int8_g64", 64),
    ("int8_g128", 128),
];

/// Rows one matmul tile covers, and the outputs.
const TILE: [usize; 2] = [128, 128];

/// Inputs one matmul stage reads.
const STAGE: usize = 128;

/// Kernel execution path for one matmul shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Mode {
    Mv,
    Small,
    Tall,
}

/// Row tile size for small-M Tensor-Core kernels.
fn small_mt(m: usize, mt48: bool) -> usize {
    if m <= 16 {
        16
    } else if m <= 32 {
        32
    } else if mt48 && m <= 48 {
        48
    } else {
        64
    }
}

/// The entry point for `m` rows, `mode`, and split-K count.
fn entry_for(m: usize, mode: Mode, ks: usize, mt48: bool) -> &'static str {
    match mode {
        Mode::Tall => "tessera_i8g_mm",
        Mode::Small => match (small_mt(m, mt48), ks > 1) {
            (16, false) => "tessera_i8g_sm16",
            (16, true) => "tessera_i8g_sm16_sk",
            (32, false) => "tessera_i8g_sm32",
            (32, true) => "tessera_i8g_sm32_sk",
            (48, false) => "tessera_i8g_sm48",
            (48, true) => "tessera_i8g_sm48_sk",
            (_, false) => "tessera_i8g_sm64",
            (_, true) => "tessera_i8g_sm64_sk",
        },
        Mode::Mv => match (m, ks > 1) {
            (1, false) => "tessera_i8g_mv_r1",
            (1, true) => "tessera_i8g_mv_r1_sk",
            (2, false) => "tessera_i8g_mv_r2",
            (2, true) => "tessera_i8g_mv_r2_sk",
            (3..=4, false) => "tessera_i8g_mv_r4",
            (3..=4, true) => "tessera_i8g_mv_r4_sk",
            (_, false) => "tessera_i8g_mv_r8",
            (_, true) => "tessera_i8g_mv_r8_sk",
        },
    }
}

/// An int8 group matmul: decode GEMV or tiled matmul.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_int8_g",
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = kernel_needs(self),
    accepts = kernel_accepts,
    emits = kernel_emits,
    source = kernel_source(self),
    launches = kernel_launches,
    shape = kernel_shape(self),
    load = kernel_load,
    load_key = load_key((self.m, self.n, self.k, self.group, self.io, self.warps, self.rn, self.swizzle, self.mode, self.fast_pipe, self.ks, (self.small_blk, self.sm_cs, self.sm_mt48, self.sm_half_x, self.mv_stream, self.a8))),
)]
struct Int8G {
    m: usize,
    n: usize,
    k: usize,
    group: usize,
    /// Whether x and y are bf16.
    io: [bool; 2],
    warps: usize,
    rn: usize,
    /// Output tiles in one band the matmul walks down.
    swizzle: usize,
    mode: Mode,
    fast_pipe: bool,
    ks: usize,
    small_blk: usize,
    sm_cs: usize,
    sm_mt48: bool,
    sm_half_x: bool,
    mv_stream: bool,
    a8: bool,
    form: &'static dyn Stored,
}

impl Int8G {
    /// Bytes of one weight block: a scale and its codes.
    fn block(&self) -> usize {
        self.group + 2
    }

    /// Padded bytes of one weight row stage.
    fn stage_row(&self) -> usize {
        let cb = STAGE + 2 * STAGE / self.group;
        if cb.is_multiple_of(8) && self.k.is_multiple_of(STAGE) {
            cb
        } else {
            (cb + 11) / 8 * 8
        }
    }
}

fn kernel_needs(k: &Int8G) -> Needs {
    match k.mode {
        Mode::Tall => {
            let row = k.stage_row();
            let stages = if k.fast_pipe { 2 } else { 1 };
            let x_bytes = if k.a8 {
                TILE[0] * STAGE
            } else {
                let sx_cols = if k.fast_pipe { STAGE / 2 } else { STAGE };
                TILE[0] * sx_cols * 2
            };
            let stage = stages * TILE[1] * row + x_bytes;
            Needs {
                dynamic_shared: stage.max(64 * 132 * 4),
                ..needs(Backend::Cuda, 0, 256)
            }
        }
        Mode::Small => {
            let mt = small_mt(k.m, k.sm_mt48);
            let rk_w = if mt == 16 { 2 } else { 1 };
            let sm_n = k.warps * 16;
            let sw_bytes = match k.sm_cs {
                0 => 2 * sm_n * k.stage_row(),
                1 => sm_n * k.stage_row(),
                _ => sm_n * 2 * (STAGE + 2 * STAGE / k.group),
            };
            let x_bytes = if k.a8 {
                mt * STAGE
            } else {
                let sx_cols = if k.sm_half_x { STAGE / 2 } else { STAGE };
                mt * sx_cols * 2
            };
            let stage = sw_bytes + x_bytes;
            let out = rk_w * mt * (sm_n + 4) * 4;
            needs(Backend::Cuda, stage.max(out), k.warps * 64)
        }
        Mode::Mv => needs(Backend::Cuda, k.warps * k.rn * 8 * k.block(), k.warps * 32),
    }
}

fn kernel_accepts(k: &Int8G, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 if k.a8 => f32_only(k, form),
        0 => plain_bf16(form) == Some(k.io[0]),
        1 => form.name() == k.form.name(),
        _ => false,
    }
}

fn kernel_emits(k: &Int8G, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.io[1])
}

fn kernel_source(k: &Int8G) -> Source {
    let mut defs = vec![
        ("I8G_G", k.group),
        ("I8G_WARPS", k.warps),
        ("I8G_RN", k.rn),
        ("I8G_SW", k.swizzle),
        ("I8G_FAST_PIPE", usize::from(k.fast_pipe)),
    ];
    if k.mode == Mode::Small {
        defs.push(("I8G_SM_WARPS", k.warps));
        defs.push(("I8G_SM_BLK", k.small_blk));
        if k.sm_cs > 0 {
            defs.push(("I8G_SM_CS", k.sm_cs));
        }
        if k.sm_half_x {
            defs.push(("I8G_SM_HALF_X", 1));
        }
    } else if k.mode == Mode::Mv && k.mv_stream {
        defs.push(("I8G_MV_STREAM", 1));
    }
    let tail_align = if k.mode == Mode::Mv {
        8 * k.group
    } else {
        STAGE
    };
    if k.a8 {
        defs.push(("I8G_A8", 1));
    }
    if !k.k.is_multiple_of(tail_align) {
        defs.push(("I8G_TAIL", 1));
    }
    if k.io[0] && !k.a8 {
        defs.push(("X_BF16", 1));
    }
    if k.io[1] {
        defs.push(("Y_BF16", 1));
    }
    cuda_source_with(entry_for(k.m, k.mode, k.ks, k.sm_mt48), defs)
}

fn kernel_shape(k: &Int8G) -> Shape {
    match k.mode {
        Mode::Tall => Shape::Grid {
            across: k.n.div_ceil(TILE[1]),
            down: k.m.div_ceil(TILE[0]),
            threads: 256,
        },
        Mode::Small => Shape::Grid {
            across: k.n.div_ceil(k.warps * 16) * k.ks,
            down: k.m.div_ceil(small_mt(k.m, k.sm_mt48)),
            threads: k.warps * 64,
        },
        Mode::Mv => Shape::Grid {
            across: k.n.div_ceil(k.warps * k.rn) * k.ks,
            down: 1,
            threads: k.warps * 32,
        },
    }
}

fn kernel_launches(k: &Int8G, step: &Step) -> Vec<Launch> {
    let counts = [k.m, k.n, k.k].map(Arg::count);
    let mut args: Vec<Arg> = [step.read(0), step.read(1), step.out()]
        .into_iter()
        .chain(counts)
        .collect();
    if matches!(k.mode, Mode::Small | Mode::Mv) && k.ks > 1 {
        args.extend([Arg::count(k.ks), step.out_at(1), step.out_at(2)]);
    }
    vec![Launch {
        args,
        shape: kernel_shape(k),
    }]
}

fn kernel_load(k: &Int8G, _: usize) -> Option<Load> {
    let [x_w, y_w] = k.io.map(|b| if b { 2 } else { 4 });
    let w_bytes = k.form.bytes(k.n * k.k) as f64;
    let (x_bytes, y_bytes) = ((k.m * k.k * x_w) as f64, (k.m * k.n * y_w) as f64);
    let Shape::Grid {
        across,
        down,
        threads,
    } = kernel_shape(k)
    else {
        return None;
    };
    // Tiles re-read x per output tile, w per row tile.
    let (reads, trips, trip) = match k.mode {
        Mode::Tall | Mode::Small => {
            let (tm, tn, ks) = match k.mode {
                Mode::Tall => (TILE[0], TILE[1], 1usize),
                Mode::Small => (small_mt(k.m, k.sm_mt48), k.warps * 16, k.ks),
                Mode::Mv => unreachable!(),
            };
            (
                vec![
                    w_bytes * (down as f64).sqrt(),
                    x_bytes * ((across / ks) as f64).sqrt(),
                ],
                (k.k / 16) as f64 / ks as f64,
                Ops {
                    bf16_flops: (2 * tm * tn * 16 / threads) as f64,
                    int: (3 * tn * 16 / threads) as f64,
                    held: (tm * tn / threads) as f64,
                    loads: match k.mode {
                        Mode::Small => 2.0 / (STAGE / 16) as f64,
                        _ => 2.0,
                    },
                    ..Ops::default()
                },
            )
        }
        Mode::Mv => (
            vec![w_bytes, x_bytes],
            k.k.div_ceil(8 * k.group) as f64 / k.ks as f64,
            Ops {
                float: (k.m * k.rn * k.group / 4) as f64,
                int: (k.rn * k.group / 2) as f64,
                loads: (k.rn * k.block()).div_ceil(64) as f64,
                ..Ops::default()
            },
        ),
    };
    Some(Load {
        threads: across * down * threads,
        group: threads,
        trips,
        trip: Ops {
            width: 16.0,
            fresh: 1.0,
            ..trip
        },
        reads,
        written: y_bytes,
        flight: 512.0,
        ..Load::default()
    })
}

/// Whether each weight stage starts 4-byte aligned.
fn stage_aligned(group: usize) -> bool {
    (STAGE + 2 * STAGE / group).is_multiple_of(4)
}

/// Picks split-K count for small-M tiles to fill GPU waves.
fn pick_small_splits(
    m: usize,
    n: usize,
    k: usize,
    warps: usize,
    stage: usize,
    mt: usize,
    tune: Tune,
) -> usize {
    let chunks = k.div_ceil(stage);
    if chunks <= 1 {
        return 1;
    }
    let forced = tune.small_splits();
    if forced > 0 {
        return forced.min(chunks);
    }
    let wave = tune.small_wave_ctas();
    if wave == 0 {
        return 1;
    }
    let base = n.div_ceil(warps * 16) * m.div_ceil(mt);
    (wave / base).clamp(1, tune.small_max_splits().min(chunks))
}

/// Picks streaming weight-load mode for small-M tiles.
fn pick_small_cs(k: usize, group: usize, mode: Mode, tune: Tune) -> usize {
    let want = tune.small_stream();
    if mode != Mode::Small || want == 0 || !k.is_multiple_of(STAGE) {
        return 0;
    }
    let cb = STAGE + 2 * STAGE / group;
    if !cb.is_multiple_of(8) {
        return 0;
    }
    if want >= 2 && k.is_multiple_of(2 * STAGE) && (2 * cb).is_multiple_of(16) {
        2
    } else {
        1
    }
}

/// Picks split-K count for decode GEMV to fill GPU waves.
fn pick_mv_splits(n: usize, k: usize, group: usize, warps: usize, rn: usize, tune: Tune) -> usize {
    let chunks = k / (8 * group);
    if chunks <= 1 {
        return 1;
    }
    let forced = tune.mv_splits();
    if forced > 0 {
        return forced.min(chunks);
    }
    let wave = tune.mv_sk_wave_ctas();
    if wave == 0 {
        return 1;
    }
    let nblk = n.div_ceil(warps * rn);
    (wave / nblk).clamp(1, tune.mv_max_splits().min(chunks))
}

/// Row-wise dynamic int8 activation quantizer shared across sibling matmuls.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_int8_g_prep_a8",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    guess = GUESS * 0.01,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, 32, 256),
    accepts = prep_a8_accepts,
    emits = f32_only,
    source = prep_a8_source(self),
    launches = prep_a8_launches,
    load = prep_a8_load,
    load_key = load_key((self.m, self.k, self.x_bf16)),
    shared,
)]
struct I8gA8Prep {
    m: usize,
    k: usize,
    x_bf16: bool,
}

fn prep_a8_accepts(p: &I8gA8Prep, input: usize, form: &dyn Stored) -> bool {
    input == 0 && plain_bf16(form) == Some(p.x_bf16)
}

fn prep_a8_source(p: &I8gA8Prep) -> Source {
    let mut defs = Vec::new();
    if p.x_bf16 {
        defs.push(("X_BF16", 1));
    }
    cuda_source_with("tessera_i8g_a8_prep", defs)
}

fn prep_a8_launches(p: &I8gA8Prep, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![step.read(0), step.out(), Arg::count(p.m), Arg::count(p.k)],
        shape: Shape::Grid {
            across: p.m,
            down: 1,
            threads: 256,
        },
    }]
}

fn prep_a8_load(p: &I8gA8Prep, _: usize) -> Option<Load> {
    let x_w = if p.x_bf16 { 2 } else { 4 };
    let k_pad = p.k.next_multiple_of(STAGE);
    Some(Load {
        threads: p.m * 256,
        group: 256,
        trips: p.k.div_ceil(256 * 8) as f64,
        trip: Ops {
            float: 16.0,
            loads: 1.0,
            width: 16.0,
            ..Ops::default()
        },
        reads: vec![(p.m * p.k * x_w) as f64],
        written: (p.m * (k_pad + 4)) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    for (name, group) in FORMS {
        let Some(site) = match_matmul(tree, at, name, group) else {
            continue;
        };
        let target = Target {
            rows: site.m as u64,
            chip: &tree.chip,
        };
        let tune = Tune::at(&tree.knobs, target);
        let mm_fits =
            site.k.is_multiple_of(group) && site.n.is_multiple_of(4) && stage_aligned(group);
        let tall_ctas = site.m.div_ceil(TILE[0]) * site.n.div_ceil(TILE[1]);
        let tall_enough = tune.tall_min_ctas() > 0 && tall_ctas >= tune.tall_min_ctas();
        let mode = if site.m >= tune.min_rows() && mm_fits {
            if site.m <= tune.small_max_rows() && !tall_enough {
                Mode::Small
            } else {
                Mode::Tall
            }
        } else {
            Mode::Mv
        };
        let fits = match mode {
            Mode::Tall | Mode::Small => mm_fits,
            Mode::Mv => site.k.is_multiple_of(group) && (1..=8).contains(&site.m),
        };
        if !fits {
            return None;
        }
        let sm_cs = pick_small_cs(site.k, group, mode, tune);
        let sm121 = tree.chip.starts_with("sm_121");
        let narrow_n =
            tune.small_narrow_n()
                .unwrap_or(if sm121 && sm_cs == 2 && (5..=8).contains(&site.m) {
                    3072
                } else {
                    0
                });
        let warps = match mode {
            Mode::Small => {
                if narrow_n > 0 && site.n <= narrow_n {
                    2
                } else {
                    tune.small_warps()
                }
            }
            Mode::Tall | Mode::Mv => tune.warps(),
        };
        let base_rn = if group == 128 {
            tune.g128_rn().unwrap_or(tune.rn())
        } else {
            tune.rn()
        };
        let rn = if mode == Mode::Mv && tune.mv_wave_ctas() > 0 {
            (site.n / (warps * tune.mv_wave_ctas())).clamp(1, base_rn)
        } else {
            base_rn
        };
        let sm_stage = if sm_cs == 2 { 2 * STAGE } else { STAGE };
        let sm_mt48 = mode == Mode::Small && tune.small_mt48() != 0;
        let mt = small_mt(site.m, sm_mt48);
        let ks = match mode {
            Mode::Small => pick_small_splits(site.m, site.n, site.k, warps, sm_stage, mt, tune),
            Mode::Mv => pick_mv_splits(site.n, site.k, group, warps, rn, tune),
            Mode::Tall => 1,
        };
        let sm_ctas = site.n.div_ceil(warps * 16) * site.m.div_ceil(mt) * ks;
        let a8_want = tune
            .a8()
            .unwrap_or(usize::from(tree.act_dtypes.dense == ActDtype::Int8));
        let a8 = a8_want != 0
            && mode != Mode::Mv
            && site.m >= tune.a8_min_rows()
            && matches!(group, 32 | 64);
        let half_mode = tune.small_half_x();
        let sm_half_x = mode == Mode::Small
            && !a8
            && mt >= 32
            && match half_mode {
                1 => true,
                2 => {
                    sm_cs == 2
                        && mt == 64
                        && tune.small_wave_ctas() > 0
                        && sm_ctas > tune.small_wave_ctas()
                }
                _ => false,
            };
        let fast_pipe =
            tune.fast_pipe() != 0 && (mode != Mode::Tall || site.m >= tune.pipe_min_rows());
        let small_blk = if a8 && mode == Mode::Small && sm_cs == 0 && mt == 64 {
            tune.small_blk().min(2)
        } else {
            tune.small_blk()
        };
        let kernel = Int8G {
            m: site.m,
            n: site.n,
            k: site.k,
            group,
            io: [site.x_bf16, site.y_bf16],
            warps,
            rn,
            swizzle: tune.swizzle(),
            mode,
            fast_pipe,
            ks,
            small_blk,
            sm_cs,
            sm_mt48,
            sm_half_x,
            mv_stream: tune.mv_stream().unwrap_or(usize::from(sm121)) != 0,
            a8,
            form: site.form,
        };
        let mut draft = if a8 {
            Draft::new(
                kernel,
                [Read::Draft(0), Read::Node(site.w_t)],
                site.m * site.n,
            )
        } else {
            Draft::new(kernel, [site.x_t, site.w_t], site.m * site.n)
        };
        if mode == Mode::Small && ks > 1 {
            let cnt = site.n.div_ceil(warps * 16) * site.m.div_ceil(mt);
            draft = draft.scratch(ks * site.m * site.n).counters(cnt);
        } else if mode == Mode::Mv && ks > 1 {
            let cnt = site.n.div_ceil(warps * rn);
            draft = draft.scratch(ks * site.m * site.n).counters(cnt);
        }
        if a8 {
            let k_pad = site.k.next_multiple_of(STAGE);
            let prep = I8gA8Prep {
                m: site.m,
                k: site.k,
                x_bf16: site.x_bf16,
            };
            let prep_draft = Draft::new(prep, [site.x_t], site.m * (k_pad / 4) + site.m);
            return Some(vec![prep_draft, draft]);
        }
        return Some(vec![draft]);
    }
    None
}

cuda_rule!("cuda_int8_g", propose);
