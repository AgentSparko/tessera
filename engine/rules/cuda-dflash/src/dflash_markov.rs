//! Fused CUDA DSpark Markov and confidence head rules.

use crate::kit::{flag_bf16, flag_bytes, form_bf16, plan_target};
use crate::markov_match::{
    match_anchor, match_argmax, match_argmax_pair, match_conf, match_pack, match_winner,
};
use tessera_graph::{Act, DType, Op, Order, Select, Stage, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Step, T, Term, Tree, load_key,
};

pub const MARKOV_RULE: &str = "cuda_dspark_markov";

pub(crate) const DM_THREADS: usize = 128;
pub(crate) const DM_WARPS: usize = DM_THREADS / 32;
pub(crate) const ANCHOR_THREADS: usize = DM_THREADS;
pub(crate) const PACK_THREADS: usize = DM_THREADS;
pub(crate) const WINNER_THREADS: usize = DM_THREADS;
pub(crate) const MAX_STEPS: usize = 16;
pub(crate) const MAX_WIDTH: usize = (u32::MAX as usize) - DM_THREADS * 4;

pub const MARKOV_ENTRIES: [&str; 10] = [
    "cuda_dspark_anchor",
    "cuda_dspark_argmax",
    "cuda_dspark_argmax_pair",
    "cuda_dspark_peaks",
    "cuda_dspark_reduce",
    "cuda_dspark_reduce_pair",
    "cuda_dspark_winner",
    "cuda_dspark_pack",
    "cuda_dspark_conf",
    "cuda_dspark_step_peaks",
];

tessera_lower::knob_table! {
    kernel "dspark_markov" as MarkovTune;
    single_max = 4096, knob 1..=1_048_576;
    single_max = 16384, chip "sm_121";
    peaks_parts = 128, knob 1..=1024;
    peaks_parts = 48, chip "sm_121";
    step_parts = 512, knob 1..=1024;
    step_parts = 480, chip "sm_121";
    step_p_tile = 8, knob 1..=16;
    step_p_tile = 16, chip "sm_121";
    step_fuse = 1, knob 0..=1;
    enabled = 1, knob 0..=1;
}

pub(crate) mod base {
    use tessera_lower::{Draft, T, Tree};

    tessera_lower::kernel_base! {
        kernel "dflash_markov";
        abstract {}
        concrete { dm_threads: DM_THREADS = 128; }
    }
    const fn required(_: &Port) -> &'static [&'static str] {
        &["dm_threads"]
    }
    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        super::check_markov(tree, at, port)
    }
}

tessera_lower::kernel_module! {
    file = "dflash_markov.cu",
    base = base,
    rule = "cuda_dspark_markov",
}

#[derive(Clone, Copy)]
pub(crate) struct MarkovCfg {
    pub single_max: usize,
    pub peaks_parts: usize,
    pub step_parts: usize,
    pub step_p_tile: usize,
    pub step_fuse: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Anchor,
    Argmax,
    ArgmaxPair,
    Peaks,
    Reduce,
    ReducePair,
    Winner,
    Pack,
    Conf,
    StepPeaks,
}

impl Kind {
    pub(crate) fn entry(self) -> &'static str {
        MARKOV_ENTRIES[self as usize]
    }

    pub(crate) fn threads(self) -> usize {
        match self {
            Self::Anchor => ANCHOR_THREADS,
            Self::Pack => PACK_THREADS,
            Self::Winner => WINNER_THREADS,
            _ => DM_THREADS,
        }
    }

    pub(crate) fn smem_bytes(self) -> usize {
        match self {
            Self::Argmax | Self::ArgmaxPair | Self::Peaks | Self::Reduce | Self::ReducePair => {
                DM_WARPS * 8
            }
            Self::Conf => DM_WARPS * 4,
            Self::StepPeaks => DM_WARPS * 16 * 8,
            _ => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.entry(),
    sizes = [self.dims[0], self.dims[1], self.dims[2], self.dims[3]],
    work = self.work_elems(),
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = dm_accepts,
    emits = dm_emits,
    needs = dm_needs(self),
    source = PORT.source(self.tune, self.kind.entry()),
    launches = dm_launches,
    load = dm_load,
    load_key = load_key((
        self.kind,
        self.dims,
        self.first,
        self.whole,
        self.n_reads,
        self.flags,
        self.p_tile,
        self.tune,
    )),
)]
pub(crate) struct DSparkMarkov {
    pub kind: Kind,
    pub dims: [usize; 4],
    pub first: usize,
    pub whole: usize,
    pub n_reads: u8,
    pub flags: u8,
    pub p_tile: u8,
    pub tune: base::Tune,
}

impl DSparkMarkov {
    fn step_p_tile(&self) -> usize {
        usize::from(self.p_tile.max(1)).min(self.dims[0].max(1))
    }

    fn step_dyn_smem(&self) -> usize {
        if self.kind == Kind::StepPeaks {
            let pt = self.step_p_tile();
            let rank = self.dims[2];
            if pt == 1 {
                return (rank * 2).next_multiple_of(16);
            }
            let p_pad = if pt <= 8 { 8 } else { 16 };
            let sm_x = (p_pad * ((rank >> 1) + 1) * 4).next_multiple_of(16);
            let w_stride = if rank.is_multiple_of(64) {
                64
            } else if rank.is_multiple_of(32) {
                32
            } else {
                24
            };
            let sm_w = DM_WARPS * 16 * w_stride * 2;
            sm_w + sm_x
        } else {
            0
        }
    }

    fn work_elems(&self) -> usize {
        let [d0, d1, d2, d3] = self.dims;
        match self.kind {
            Kind::Anchor => d0 * d2,
            Kind::Argmax | Kind::ArgmaxPair | Kind::Peaks => d0 * d1,
            Kind::Reduce | Kind::ReducePair => d0 * d2,
            Kind::Winner | Kind::Pack => d0 * d1,
            Kind::Conf => d0 * d1 * (d2 + d3),
            Kind::StepPeaks => d0 * d1 * d2,
        }
    }

    pub(crate) fn grid_x(&self) -> usize {
        let [d0, d1, d2, d3] = self.dims;
        match self.kind {
            Kind::Anchor => (d0 * (d2 / 4)).div_ceil(ANCHOR_THREADS),
            Kind::Argmax | Kind::ArgmaxPair | Kind::Reduce | Kind::ReducePair => d0,
            Kind::Peaks => d0 * d2,
            Kind::Winner => d0.div_ceil(WINNER_THREADS),
            Kind::Pack => (d0 * d1).div_ceil(PACK_THREADS),
            Kind::Conf => d0 * d1,
            Kind::StepPeaks => d0.div_ceil(self.step_p_tile()) * d3,
        }
    }
}

fn dm_needs(k: &DSparkMarkov) -> Needs {
    Needs {
        dynamic_shared: k.step_dyn_smem(),
        ..PORT.module.needs(k.kind.smem_bytes(), k.kind.threads())
    }
}

fn dm_accepts(k: &DSparkMarkov, i: usize, f: &dyn Stored) -> bool {
    match k.kind {
        Kind::Anchor => match i {
            0 => form_bf16(f) == Some(flag_bf16(k.flags, 0)),
            1 => f.name() == "u32",
            _ => false,
        },
        Kind::Argmax | Kind::ArgmaxPair | Kind::Peaks => {
            i == 0 && form_bf16(f) == Some(flag_bf16(k.flags, 0))
        }
        Kind::Reduce | Kind::ReducePair | Kind::Winner => i == 0 && f.name() == "f32",
        Kind::Pack => i < usize::from(k.n_reads) && f.name() == "u32",
        Kind::Conf => match i {
            0 => form_bf16(f) == Some(flag_bf16(k.flags, 0)),
            1 => form_bf16(f) == Some(flag_bf16(k.flags, 2)),
            2 => form_bf16(f) == Some(flag_bf16(k.flags, 3)),
            j if j < usize::from(k.n_reads) => form_bf16(f) == Some(flag_bf16(k.flags, 1)),
            _ => false,
        },
        Kind::StepPeaks => match i {
            0 => form_bf16(f) == Some(flag_bf16(k.flags, 0)),
            1 => f.name() == "bf16",
            2 => form_bf16(f) == Some(flag_bf16(k.flags, 1)),
            _ => false,
        },
    }
}

fn dm_emits(k: &DSparkMarkov, f: &dyn Stored) -> bool {
    match k.kind {
        Kind::Anchor => form_bf16(f) == Some(flag_bf16(k.flags, 1)),
        Kind::Argmax | Kind::Reduce | Kind::Winner | Kind::Pack => f.name() == "u32",
        Kind::ArgmaxPair | Kind::Peaks | Kind::ReducePair | Kind::StepPeaks => f.name() == "f32",
        Kind::Conf => form_bf16(f) == Some(flag_bf16(k.flags, 4)),
    }
}

fn dm_launches(k: &DSparkMarkov, step: &Step) -> Vec<Launch> {
    let [d0, d1, d2, d3] = k.dims;
    let mut args = Vec::new();
    match k.kind {
        Kind::Anchor => args.extend([
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(d2),
            Arg::count(k.whole),
            Arg::count(k.first),
            Arg::count(usize::from(k.flags)),
        ]),
        Kind::Argmax | Kind::ArgmaxPair => args.extend([
            step.read(0),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(k.first),
            Arg::count(k.whole),
            Arg::count(usize::from(k.flags)),
        ]),
        Kind::Peaks => args.extend([
            step.read(0),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(d2),
            Arg::count(usize::from(k.flags)),
        ]),
        Kind::Reduce => args.extend([
            step.read(0),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(d2),
            Arg::count(k.first),
            Arg::count(k.whole),
        ]),
        Kind::ReducePair => args.extend([
            step.read(0),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(d2),
            Arg::count(k.first),
            Arg::count(k.whole),
            Arg::count(usize::from(k.flags)),
        ]),
        Kind::Winner => args.extend([
            step.read(0),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(k.whole),
            Arg::count(usize::from(k.flags)),
        ]),
        Kind::Pack => {
            let n = usize::from(k.n_reads);
            for i in 0..MAX_STEPS {
                args.push(step.read(if i < n { i } else { 0 }));
            }
            args.extend([step.out(), Arg::count(d0), Arg::count(d1)]);
        }
        Kind::Conf => {
            args.extend([step.read(0), step.read(1), step.read(2)]);
            let n_emb = usize::from(k.n_reads).saturating_sub(3);
            for i in 0..MAX_STEPS {
                args.push(step.read(if i < n_emb { 3 + i } else { 0 }));
            }
            args.extend([
                step.out(),
                Arg::count(d0),
                Arg::count(d1),
                Arg::count(d2),
                Arg::count(d3),
                Arg::count(usize::from(k.flags)),
            ]);
        }
        Kind::StepPeaks => args.extend([
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(d0),
            Arg::count(d1),
            Arg::count(d2),
            Arg::count(k.whole),
            Arg::count(k.first),
            Arg::count(d3),
            Arg::count(k.step_p_tile()),
            Arg::count(usize::from(k.flags)),
        ]),
    }
    vec![Launch {
        args,
        shape: Shape::grid((k.grid_x(), 1), k.kind.threads()),
    }]
}

fn dm_load(k: &DSparkMarkov, _: usize) -> Option<Load> {
    let [d0, d1, d2, d3] = k.dims;
    let b = |bit, n| flag_bytes(k.flags, bit, n);
    let (reads, written, trips) = match k.kind {
        Kind::Anchor => (vec![b(0, d0 * d2), (d0 * 4) as f64], b(1, d0 * d2), 1.0),
        Kind::Argmax => (
            vec![b(0, d0 * d1)],
            (d0 * 4) as f64,
            d1.div_ceil(DM_THREADS * 4) as f64,
        ),
        Kind::ArgmaxPair => (
            vec![b(0, d0 * d1)],
            (d0 * 8) as f64,
            d1.div_ceil(DM_THREADS * 4) as f64,
        ),
        Kind::Peaks => (
            vec![b(0, d0 * d1)],
            (d0 * d2 * 8) as f64,
            d1.div_ceil(d2.max(1) * DM_THREADS * 4) as f64,
        ),
        Kind::Reduce => (
            vec![(d0 * d2 * 8) as f64],
            (d0 * 4) as f64,
            d2.div_ceil(DM_THREADS) as f64,
        ),
        Kind::ReducePair => (
            vec![(d0 * d2 * 8) as f64],
            (d0 * 8) as f64,
            d2.div_ceil(DM_THREADS) as f64,
        ),
        Kind::Winner => (vec![(d0 * d1 * 8) as f64], (d0 * 4) as f64, d1 as f64),
        Kind::Pack => (vec![(d0 * d1 * 4) as f64], (d0 * d1 * 4) as f64, 1.0),
        Kind::Conf => (
            vec![
                b(0, d0 * d1 * d2),
                b(2, d2 + d3),
                b(3, 1),
                b(1, d0 * d1 * d3),
            ],
            b(4, d0 * d1),
            (d2 + d3).div_ceil(DM_THREADS * 4) as f64,
        ),
        Kind::StepPeaks => {
            let p_blocks = d0.div_ceil(k.step_p_tile());
            let g = (d2 / 8).next_power_of_two().clamp(1, 32);
            let rows_per_warp = 32 / g;
            let rows_per_cta = (DM_THREADS / 32) * rows_per_warp;
            let iters = d1.div_ceil(d3.max(1)).div_ceil(rows_per_cta).max(1);
            (
                vec![
                    b(0, d0 * d2),
                    (p_blocks * d1 * d2 * 2) as f64,
                    b(1, d0 * d1),
                ],
                (d0 * d3 * 8) as f64,
                (iters * d2.div_ceil(g * 8)) as f64,
            )
        }
    };
    let trip = if k.kind == Kind::StepPeaks {
        Ops {
            float: 16.0,
            loads: 1.0,
            fresh: 1.0,
            width: 16.0,
            ..Ops::default()
        }
    } else {
        Ops::default()
    };
    let th = k.kind.threads();
    Some(Load {
        threads: k.grid_x() * th,
        group: th,
        group_bytes: k.kind.smem_bytes() as f64,
        trips,
        trip,
        reads,
        written,
        flight: if k.kind == Kind::StepPeaks {
            32.0
        } else {
            th as f64
        },
    })
}

fn check_markov(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    if !matches!(
        tree.node(at).term,
        Term::Op(
            Op::View(View::Slice { axis: 1, .. } | View::Concat)
                | Op::Select(Select::TopK { .. })
                | Op::Cast(DType::U32)
        ) | Term::Stage(Stage::Act(Act::Sigmoid))
    ) {
        return None;
    }
    let rows_hint = tree.node(at).shape.first().copied().unwrap_or(1).max(1);
    let target = plan_target(tree, rows_hint);
    let mt = MarkovTune::at(&tree.knobs, target);
    if mt.enabled() == 0 {
        return None;
    }
    let cfg = MarkovCfg {
        single_max: mt.single_max(),
        peaks_parts: mt.peaks_parts(),
        step_parts: mt.step_parts(),
        step_p_tile: mt.step_p_tile(),
        step_fuse: mt.step_fuse() != 0,
    };
    let tune = port.tune(&tree.knobs, &target);
    let drafts = match_anchor(tree, at, tune)
        .or_else(|| match_argmax_pair(tree, at, cfg, tune))
        .or_else(|| match_argmax(tree, at, cfg, tune))
        .or_else(|| match_winner(tree, at, tune))
        .or_else(|| match_pack(tree, at, tune))
        .or_else(|| match_conf(tree, at, tune))?;
    Some(Ok(drafts))
}
