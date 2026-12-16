//! Multi-output ROCm Q8_0 prefill WMMA GEMM sharing one activation matrix.

use super::{THREADS, rocm_text};
use crate::bf16_multi::{Site, find_group_for};
use tessera_device::{Backend, cuda_prefixed, needs, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::F32_FORM;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
    load_key,
};

const MAX_OUTS: usize = 6;
const BM: usize = 64;
const BN: usize = 128;
const BK: usize = 64;
const SMEM: usize = (BM + BN) * BK * 2;

tessera_lower::knob_table! {
    kernel "rocm_q8_multi_pf" as Q8MultiPfTune;
    min_m = 32, knob 16..=4096;
    min_total_n = 512, knob 128..=32768;
    group_m = 4, knob 1..=16;
    nt_min_mib = 16, knob 0..=1024;
    waves_per_eu, knob 1..=16, unset;
}

/// Fused sibling ROCm Q8_0 prefill WMMA GEMMs sharing one input.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_q8_multi_pf",
    sizes = [self.rows, self.total_n(), self.k],
    work = self.rows * self.total_n() * self.k,
    guess = GUESS * 0.10,
    order = Order::PerConfig,
    needs = Needs { tile: true, ..needs(Backend::Rocm, SMEM, THREADS) },
    accepts = match input {
        0 => form.name() == F32_FORM.name(),
        i if i <= self.count as usize => form.name() == "q8_0",
        _ => false,
    },
    emits = form.name() == F32_FORM.name(),
    emits_at = output < self.count as usize && form.name() == F32_FORM.name(),
    source = Source::rocm(
        cuda_prefixed(rocm_text(), self.waves.map(|v| ("Q8PF_WAVES", v))),
        "rocm_q8mpf_r64x128",
    ),
    launches = mpf_launches,
    shape = Shape::grid((self.total_tiles(), self.rows.div_ceil(BM)), THREADS),
    load = mpf_load,
    load_key = load_key((
        (self.rows, self.count, self.ns, self.k),
        (self.modes, self.group_m, self.use_nt, self.waves),
    )),
)]
struct Q8MultiPf {
    rows: usize,
    count: u8,
    ns: [usize; MAX_OUTS],
    modes: [u32; MAX_OUTS],
    a: [f32; MAX_OUTS],
    b: [f32; MAX_OUTS],
    k: usize,
    group_m: usize,
    use_nt: bool,
    waves: Option<usize>,
}

impl Q8MultiPf {
    fn total_n(self) -> usize {
        self.ns[..self.count as usize].iter().sum()
    }

    fn tile_ends(self) -> [usize; MAX_OUTS] {
        let mut ends = [0usize; MAX_OUTS];
        let mut acc = 0usize;
        for (end, n) in ends.iter_mut().zip(self.ns).take(self.count as usize) {
            acc += n.div_ceil(BN);
            *end = acc;
        }
        ends
    }

    fn total_tiles(self) -> usize {
        self.tile_ends()[self.count as usize - 1]
    }

    fn from_sites(
        group: &[Site],
        group_m: usize,
        use_nt: bool,
        waves: Option<usize>,
    ) -> (Self, Vec<Read>) {
        let (mut ns, mut modes, mut a, mut b) = (
            [0; MAX_OUTS],
            [0; MAX_OUTS],
            [1.0; MAX_OUTS],
            [1.0; MAX_OUTS],
        );
        let mut reads = Vec::with_capacity(1 + group.len());
        reads.push(Read::Node(group[0].x));
        for (idx, s) in group.iter().enumerate() {
            (ns[idx], modes[idx], a[idx], b[idx]) = (s.n, s.mode, s.a, s.b);
            reads.push(Read::Node(s.w));
        }
        let kernel = Self {
            rows: group[0].rows,
            count: group.len() as u8,
            ns,
            modes,
            a,
            b,
            k: group[0].k,
            group_m,
            use_nt,
            waves,
        };
        (kernel, reads)
    }
}

fn mpf_launches(k: &Q8MultiPf, step: &Step) -> Vec<Launch> {
    let count = k.count as usize;
    let ends = k.tile_ends();
    let mut args = vec![
        step.read(0),
        Arg::count(count),
        Arg::count(k.rows),
        Arg::count(k.k),
        Arg::count(k.group_m),
        Arg::count(usize::from(k.use_nt)),
    ];
    args.extend((0..MAX_OUTS).map(|i| step.read(1 + i.min(count - 1))));
    args.extend((0..MAX_OUTS).map(|i| step.out_at(i.min(count - 1))));
    args.extend(ends.into_iter().map(Arg::count));
    args.extend(k.ns.into_iter().map(Arg::count));
    args.extend(k.modes.iter().map(Arg::value));
    args.extend(k.a.iter().map(Arg::value));
    args.extend(k.b.iter().map(Arg::value));
    let shape = Shape::grid((k.total_tiles(), k.rows.div_ceil(BM)), THREADS);
    vec![Launch { args, shape }]
}

fn mpf_load(k: &Q8MultiPf, _: usize) -> Option<Load> {
    let total_n = k.total_n();
    let w_bytes = (total_n * (k.k / 32) * 34) as f64;
    let x_bytes = (4 * k.rows * k.k) as f64;
    Some(Load {
        threads: k.total_tiles() * k.rows.div_ceil(BM) * THREADS,
        group: THREADS,
        trips: (k.k / BK).max(1) as f64,
        reads: vec![w_bytes, x_bytes],
        written: (4 * k.rows * total_n) as f64,
        flight: 1024.0,
        group_bytes: SMEM as f64,
        trip: Ops {
            fresh: 1.0,
            ..Ops::default()
        },
    })
}

fn propose_q8_multi_pf(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !tree.chip.starts_with("gfx11") && !tree.chip.starts_with("gfx12") {
        return None;
    }
    let group = find_group_for(tree, at, "q8_0", BK, usize::MAX, true)?;
    if group.len() < 2 {
        return None;
    }
    let total_n: usize = group.iter().map(|s| s.n).sum();
    let rows = group[0].rows;
    let tune = Q8MultiPfTune::at(&tree.knobs, crate::plan_target(tree, rows));
    if rows < tune.min_m() || total_n < tune.min_total_n() {
        return None;
    }
    let nt_mib = tune.nt_min_mib();
    let use_nt = nt_mib > 0 && rows.saturating_mul(total_n).saturating_mul(4) >= nt_mib << 20;
    let (kernel, reads) =
        Q8MultiPf::from_sites(&group, tune.group_m(), use_nt, tune.waves_per_eu());
    let mut draft = Draft::new(kernel, reads, rows * kernel.ns[0]);
    for s in &group[1..] {
        draft = draft.also(s.out, rows * s.n);
    }
    Some(vec![draft])
}

rocm_rule!("rocm_q8_multi_pf", propose_q8_multi_pf);
