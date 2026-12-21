//! Zero-spill BF16 and F32 CUDA vector-decay gated delta rule.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, ByBackend, Compute, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops,
    Read, Shape, Source, Step, T, Tree, load_key, plan_target, sites,
};

const KERNEL_DELTA: &str = include_str!("fast_delta.cu");
const LOCAL: &[(&str, &str)] = &[("fast_delta_prep.cuh", include_str!("fast_delta_prep.cuh"))];
const CHUNK_WORDS: usize = 8836;

tessera_lower::knob_table! {
    kernel "fast_delta_rows";
    wy_min_rows = 64, knob 32..=512;
    scalar_wy = 0, knob 0..=1;
    scalar_wy = 1, chip "sm_86";
    scalar_wy = 1, chip "sm_89";
    scalar_wy = 1, chip "sm_120";
    scalar_wy = 1, chip "sm_121";
    prep_stream = 0, knob 0..=1;
    prep_stream = 1, chip "sm_121";
    rec_state_stream = 0, knob 0..=1;
    rec_state_stream = 1, chip "sm_121";
    rec_u_stream = 0, knob 0..=1;
    rec_u_stream = 1, chip "sm_121";
    wy_min_blocks, knob 1..=4, unset;
    rec_min_blocks, knob 1..=4, unset;
    rec_v_tile = 32, knob 16..=32;
    rec_v_tile = 16, chip "sm_89";
    rec_v_tile = 16, rows 1024..=u64::MAX, chip "sm_120";
    v_split, knob 1..=16, dynamic;
    small_v_split = 8, knob 1..=16;
    small_v_split = 4, chip "sm_121";
    dec_min_blocks, knob 1..=8, unset;
}

tessera_device::device_module!(delta_text = Cuda("fast_delta.cu", KERNEL_DELTA, LOCAL));

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DecCfg {
    v_tiles: usize,
    warps: usize,
    vec: usize,
    min_blocks: Option<usize>,
}

impl DecCfg {
    fn from_site(d: &sites::Delta, v_split: usize, min_blocks: Option<usize>) -> Self {
        let v_cols = d.width.div_ceil(v_split.clamp(1, d.width.max(1)));
        let (warps, vec, max_blk) = match v_cols {
            0..=8 => (1, 1, 8),
            9..=16 => (2, 1, 6),
            17..=32 => (2, 2, 4),
            33..=64 => (4, 2, 2),
            _ => (8, 2, 1),
        };
        Self {
            v_tiles: d.width.div_ceil(v_cols).max(1),
            warps,
            vec,
            min_blocks: min_blocks.map(|b| b.min(max_blk)),
        }
    }

    fn threads(self) -> usize {
        self.warps * 32
    }

    fn smem(self, commit: bool) -> usize {
        let base = if commit { 1056 } else { 1584 };
        if self.warps > 1 { base * 2 } else { base }
    }

    fn defs(self) -> Vec<(&'static str, usize)> {
        let mut out = Vec::new();
        if self.warps != 2 {
            out.push(("FAST_DELTA_DEC_WARPS", self.warps));
        }
        if self.vec != 1 {
            out.push(("FAST_DELTA_DEC_VEC", self.vec));
        }
        if let Some(blk) = self.min_blocks {
            out.push(("FAST_DELTA_DEC_BLK", blk));
        }
        out
    }
}

fn default_v_split(d: &sites::Delta, small: usize) -> usize {
    let want = match d.seqs.saturating_mul(d.heads) {
        0..=32 => small,
        33..=64 => 4,
        _ => 2,
    };
    want.min(d.width.div_ceil(8).max(1))
}

fn delta_source(
    entry: &'static str,
    defs: impl IntoIterator<Item = (&'static str, usize)>,
) -> Source {
    let text = tessera_device::cuda_prefixed(delta_text(), defs);
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn matches_io(bf16: bool, form: &dyn Stored) -> bool {
    form.name() == if bf16 { "bf16" } else { "f32" }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_delta_rows",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    accepts = delta_accepts,
    emits = delta_emits,
    needs = delta_needs(self.cfg.smem(self.keeping == Keeping::Commits), self.cfg.threads()),
    source = delta_source(if self.keeping == Keeping::Commits { "tessera_fast_delta_commit" } else { "tessera_fast_delta_rows" }, self.cfg.defs()),
    launches = delta_launches,
    commit = delta_commit,
    load = delta_load,
    load_key = rec_load_key(self.site.seqs, &self.site, self.keeping, self.bf16_mask, self.cfg),
    no_spare,
    pdl,
)]
struct FastDeltaRows {
    site: sites::Delta,
    keeping: Keeping,
    bf16_mask: u32,
    cfg: DecCfg,
}

fn io_accepts(mask: u32, f32_end: usize, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => matches_io(((mask >> input) & 1) != 0, form),
        5 | 6 => form.name() == "u32",
        i if i >= 7 && i <= f32_end => form.name() == "f32",
        _ => false,
    }
}

fn delta_needs(smem: usize, threads: usize) -> Needs {
    Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, smem, threads)
    }
}

fn wy_source(
    entry: &'static str,
    wy_min_blocks: Option<usize>,
    prep_stream: bool,
) -> Source {
    let defs = wy_min_blocks
        .map(|v| ("FAST_DELTA_WY_BLK", v))
        .into_iter()
        .chain(prep_stream.then_some(("FAST_DELTA_PREP_STREAM", 1)));
    delta_source(entry, defs)
}

fn delta_accepts(k: &FastDeltaRows, input: usize, form: &dyn Stored) -> bool {
    io_accepts(k.bf16_mask, 7, input, form)
}

fn delta_emits(k: &FastDeltaRows, form: &dyn Stored) -> bool {
    matches_io(((k.bf16_mask >> 5) & 1) != 0, form)
}

fn delta_commit(k: &FastDeltaRows) -> Option<KernelRef> {
    k.keeping.twin(|keeping| FastDeltaRows { keeping, ..*k })
}

fn delta_load(k: &FastDeltaRows, _: usize) -> Option<Load> {
    let (d, b) = (
        &k.site,
        |i: u32| if ((k.bf16_mask >> i) & 1) != 0 { 2 } else { 4 },
    );
    let (commit, store) = (k.keeping == Keeping::Commits, k.keeping != Keeping::Peeks);
    let active = d.seqs.min(d.rows.most().max(1));
    let state_bytes = (active * d.heads * d.key_width * d.width * 4) as f64;
    let rows = d.rows.most().max(1) as f64;
    let qkd_bytes = rows
        * (d.kv_heads * d.key_width * (if commit { 0 } else { b(0) } + b(1))
            + d.heads * d.key_width * b(3)) as f64
        * k.cfg.v_tiles as f64;
    let out_bytes = if commit {
        0.0
    } else {
        rows * (d.heads * d.width * b(5)) as f64
    };
    Some(Load {
        threads: d.seqs * d.heads * k.cfg.v_tiles * k.cfg.threads(),
        group: k.cfg.threads(),
        trips: rows,
        trip: Ops {
            float: (d.key_width * k.cfg.vec) as f64,
            special: (d.key_width as f64) / (k.cfg.threads() as f64),
            ..Ops::default()
        },
        reads: vec![state_bytes + rows * (d.heads * d.width * b(2)) as f64 + qkd_bytes],
        written: if store { state_bytes } else { 0.0 } + out_bytes,
        flight: 32.0,
        ..Load::default()
    })
}

fn rec_load_key<K: std::hash::Hash>(
    seqs: usize,
    d: &sites::Delta,
    keeping: Keeping,
    mask: u32,
    extra: K,
) -> u64 {
    load_key((
        seqs,
        d.rows,
        d.heads,
        d.kv_heads,
        d.key_width,
        d.width,
        d.vector_decay,
        keeping as u8,
        mask,
        extra,
    ))
}

fn common_reads(step: &Step) -> Vec<Arg> {
    (0..7).map(|i| step.read(i)).collect()
}

fn common_dims(d: &sites::Delta, keeping: Keeping) -> Vec<Arg> {
    let (ds, st) = if d.vector_decay {
        (d.key_width, 1)
    } else {
        (1, 0)
    };
    vec![
        Arg::count(d.seqs),
        Arg::size(keeping.rows(d.rows)),
        Arg::count(d.heads),
        Arg::count(d.kv_heads),
        Arg::count(d.key_width),
        Arg::count(d.width),
        Arg::count(ds),
        Arg::count(st),
    ]
}

fn rec_args(
    d: &sites::Delta,
    keeping: Keeping,
    step: &Step,
    scratch: Option<Arg>,
    kept: usize,
    mask: u32,
) -> Vec<Arg> {
    let mut args = common_reads(step);
    args.extend(scratch);
    args.extend([
        step.read(kept),
        step.out(),
        keeping.keep(step),
        Arg::value(&d.scale),
    ]);
    args.extend(common_dims(d, keeping));
    args.push(Arg::count(mask as usize));
    args
}

fn delta_launches(k: &FastDeltaRows, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    let mask = k.bf16_mask | (u32::from(k.keeping != Keeping::Peeks) << 6);
    vec![Launch {
        args: rec_args(d, k.keeping, step, None, 7, mask),
        shape: Shape::Grid {
            across: (d.seqs * d.heads).max(1),
            down: k.cfg.v_tiles,
            threads: k.cfg.threads(),
        },
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_delta_prep",
    sizes = [self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 2,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = prep_accepts,
    emits = prep_emits,
    needs = delta_needs(32768, 128),
    source = wy_source("tessera_fast_delta_prep", self.wy_min_blocks, self.prep_stream),
    launches = prep_launches,
    load = prep_load,
    load_key = rec_load_key(0, &self.site, self.keeping, self.bf16_mask, (self.wy_min_blocks, self.prep_stream)),
    pdl,
)]
struct FastDeltaPrep {
    site: sites::Delta,
    keeping: Keeping,
    bf16_mask: u32,
    wy_min_blocks: Option<usize>,
    prep_stream: bool,
}

fn prep_accepts(k: &FastDeltaPrep, input: usize, form: &dyn Stored) -> bool {
    io_accepts(k.bf16_mask, 6, input, form)
}

fn prep_emits(_: &FastDeltaPrep, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn prep_load(k: &FastDeltaPrep, _: usize) -> Option<Load> {
    let d = &k.site;
    let n_chunks = d.rows.most().div_ceil(32).max(1);
    let bytes = (n_chunks * d.heads * CHUNK_WORDS * 4) as f64;
    Some(Load {
        threads: n_chunks * d.heads * 128,
        group: 128,
        trips: 32.0,
        reads: vec![bytes * 0.5],
        written: bytes,
        flight: 64.0,
        ..Load::default()
    })
}

fn prep_launches(k: &FastDeltaPrep, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    let n_chunks = d.rows.most().div_ceil(32).max(1);
    let mut args = common_reads(step);
    args.push(step.out());
    args.extend(common_dims(d, k.keeping).into_iter().skip(1));
    args.push(Arg::count(k.bf16_mask as usize));
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: n_chunks,
            down: d.heads.max(1),
            threads: 128,
        },
    }]
}

fn rec_defs(
    v_tile: usize,
    bound: Option<(&'static str, usize)>,
    state_stream: bool,
    u_stream: bool,
) -> Vec<(&'static str, usize)> {
    bound
        .into_iter()
        .chain((v_tile == 16).then_some(("FAST_DELTA_REC_V", 16)))
        .chain(state_stream.then_some(("FAST_DELTA_REC_STATE", 1)))
        .chain(u_stream.then_some(("FAST_DELTA_U_STREAM", 1)))
        .collect()
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_delta_rec",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = rec_accepts,
    emits = rec_emits,
    needs = delta_needs(if self.v_tile == 16 { 21120 } else { 29312 }, 128),
    source = delta_source("tessera_fast_delta_rec", rec_defs(self.v_tile, self.bound, self.state_stream, self.u_stream)),
    launches = rec_launches,
    load = rec_load,
    load_key = rec_load_key(self.site.seqs, &self.site, self.keeping, self.bf16_mask, (self.v_tile, self.bound, self.state_stream, self.u_stream)),
    pdl,
)]
struct FastDeltaRec {
    site: sites::Delta,
    keeping: Keeping,
    bf16_mask: u32,
    v_tile: usize,
    bound: Option<(&'static str, usize)>,
    state_stream: bool,
    u_stream: bool,
}

fn rec_accepts(k: &FastDeltaRec, input: usize, form: &dyn Stored) -> bool {
    io_accepts(k.bf16_mask, 8, input, form)
}

fn rec_emits(k: &FastDeltaRec, form: &dyn Stored) -> bool {
    matches_io(((k.bf16_mask >> 5) & 1) != 0, form)
}

fn rec_load(k: &FastDeltaRec, _: usize) -> Option<Load> {
    let d = &k.site;
    let n_chunks = d.rows.most().div_ceil(32).max(1) as f64;
    let scratch_bytes = (n_chunks as usize * d.heads * CHUNK_WORDS * 4) as f64;
    let active = d.seqs.min(d.rows.most().max(1));
    let state_bytes = (active * d.heads * d.key_width * d.width * 4) as f64;
    Some(Load {
        threads: d.seqs * d.heads * d.width.div_ceil(k.v_tile).max(1) * 128,
        group: 128,
        trips: n_chunks,
        reads: vec![state_bytes + scratch_bytes],
        written: state_bytes,
        flight: 64.0,
        ..Load::default()
    })
}

fn rec_launches(k: &FastDeltaRec, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    vec![Launch {
        args: rec_args(d, k.keeping, step, Some(step.read(8)), 7, k.bf16_mask),
        shape: Shape::Grid {
            across: d.width.div_ceil(k.v_tile).max(1),
            down: (d.seqs * d.heads).max(1),
            threads: 128,
        },
    }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Delta = tree.site(at)?;
    let (idx, [slots, positions]) = site.state?;
    if site.householder != 1
        || site.key_width == 0
        || site.key_width > 128
        || site.width == 0
        || site.width > 128
    {
        return None;
    }
    let tune = Tune::at(&tree.knobs, plan_target(tree, site.rows.most()));
    let keeping = tree.keeping();
    let want_wy = site.rows.most() >= tune.wy_min_rows()
        && matches!(keeping, Keeping::Stores)
        && tree.compute_at(at) == Compute::Bf16;
    if !site.vector_decay && !(want_wy && tune.scalar_wy() != 0) {
        return None;
    }
    let mut bf16_mask = 0u32;
    for (i, &r) in site.reads.iter().enumerate() {
        if plain_bf16(tree.node(r).form)? {
            bf16_mask |= 1u32 << i;
        }
    }
    if plain_bf16(writable(tree.node(at).form))? {
        bf16_mask |= 1u32 << 5;
    }
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions)]);
    if want_wy {
        let wy_min_blocks = tune.wy_min_blocks();
        let rec_bound = tune
            .rec_min_blocks()
            .map(|v| ("FAST_DELTA_REC_BLK", v))
            .or_else(|| wy_min_blocks.map(|v| ("FAST_DELTA_WY_BLK", v)));
        let scratch = site.rows.most().div_ceil(32).max(1) * site.heads * CHUNK_WORDS;
        let prep = FastDeltaPrep {
            site,
            keeping,
            bf16_mask,
            wy_min_blocks,
            prep_stream: tune.prep_stream() != 0,
        };
        let d0 = Draft::new(prep, reads.clone(), scratch);
        reads.extend([Read::Draft(0), Read::Kept(idx)]);
        let v_tile = if tune.rec_v_tile() <= 16 { 16 } else { 32 };
        let rec = FastDeltaRec {
            site,
            keeping,
            bf16_mask,
            v_tile,
            bound: rec_bound,
            state_stream: tune.rec_state_stream() != 0,
            u_stream: tune.rec_u_stream() != 0,
        };
        return Some(vec![d0, Draft::new(rec, reads, site.out())]);
    }
    reads.push(Read::Kept(idx));
    let v_split = tune.v_split(|| default_v_split(&site, tune.small_v_split()));
    let cfg = DecCfg::from_site(&site, v_split, tune.dec_min_blocks());
    let kernel = FastDeltaRows {
        site,
        keeping,
        bf16_mask,
        cfg,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

cuda_rule!("fast_delta_rows", propose);
