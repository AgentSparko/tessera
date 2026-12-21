//! Fused multi-output and SwiGLU rotated CUDA trellis decode rule.

use tessera_device::{cuda_rule, io_defs};
use tessera_graph::{Act, DimName, Order, Stage};
use tessera_linear::Dense;
use tessera_linear::io::{BLOCK, THREADS, cuda_needs, pick_divisor, x_accepts};
use tessera_linear::trellis_form::{dense_pick, elem, find_matmul};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const SRC: &str = include_str!("multi.cu");
const MAX_OUTS: usize = 4;
const DIRECT_SMEM: usize = 2048 * 4;

tessera_device::device_module!(
    tm_source,
    tm_source_with = Cuda("trellis_multi.kernel", SRC)
);

tessera_lower::knob_table! {
    kernel "cuda_trellis_multi" as MultiTune;
    target_groups = 288, knob 1..=1024;
    target_groups = 96, chip "sm_121";
    target_groups = 188, rows 9..=16, chip "sm_120";
    deep_groups = 0, knob 0..=1024;
    deep_groups = 752, chip "sm_120";
    min_k_blocks = 4, knob 1..=64;
    max_rows = 16, knob 0..=64;
    max_rows = 24, chip "sm_121";
    splits, knob 1..=64, unset;
    max_splits = 16, knob 1..=64;
    max_splits = 28, chip "sm_120";
    min_blocks, knob 1..=16, unset;
    min_blocks = 4, rows 9..=16, chip "sm_121";
    min_blocks = 2, rows 17..=40, chip "sm_121";
    evict, knob 0..=1, unset;
    db = 0, knob 0..=1;
    db = 1, rows 9..=40, chip "sm_121";
    chunk, knob 1..=8, unset;
    dual_stage = 0, knob 0..=1;
    dual_stage = 1, rows 17..=40, chip "sm_121";
}

/// Fused sibling or SwiGLU rotated trellis decode kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed(if self.swiglu { "cuda_trellis_swiglu" } else { "cuda_trellis_multi" }),
    sizes = [self.m, self.total_n(), self.k],
    work = self.m * self.total_n() * self.k * if self.swiglu { 2 } else { 1 },
    accepts = tm_accepts,
    emits = x_accepts(self.y_bf16, form),
    emits_at = tm_emits_at,
    needs = tm_needs(self),
    order = Order::PerConfig,
    source = tm_kernel_source(self),
    launches = tm_launches,
    load = tm_load,
    load_key = load_key((
        (self.swiglu, self.count, self.m, self.ns, self.k, self.ks),
        (
            self.tile,
            self.k2,
            self.book,
            self.x_bf16,
            self.y_bf16,
            self.min_blocks,
            self.evict,
            self.db,
            self.chunk,
            self.dual_stage,
        ),
        self.form.name(),
    )),
    pdl,
    unproven,
)]
struct TrellisMulti {
    swiglu: bool,
    count: u8,
    m: usize,
    ns: [usize; MAX_OUTS],
    k: usize,
    ks: usize,
    tile: usize,
    k2: u32,
    book: u32,
    x_bf16: bool,
    y_bf16: bool,
    min_blocks: Option<u32>,
    evict: Option<u32>,
    db: bool,
    chunk: u32,
    dual_stage: bool,
    form: &'static dyn Stored,
}

impl TrellisMulti {
    fn total_n(self) -> usize {
        if self.swiglu {
            self.ns[0]
        } else {
            self.ns[..self.count as usize].iter().sum()
        }
    }

    fn direct(self) -> bool {
        self.tile <= 16 && self.k2 == 8 && self.k / BLOCK == self.ks
    }
}

fn pick_tile(m: usize, swiglu: bool) -> usize {
    if m <= 8 {
        8
    } else if m <= 16 || swiglu {
        16
    } else if m <= 24 {
        24
    } else if m <= 32 {
        32
    } else if m <= 40 {
        40
    } else {
        48
    }
}

fn default_chunk(nt: usize, db: bool) -> u32 {
    if db && matches!(nt, 3 | 4) {
        2
    } else if nt >= 4 {
        1
    } else {
        (4 / nt) as u32
    }
}

fn tm_needs(k: &TrellisMulti) -> Needs {
    let smem = if k.direct() {
        DIRECT_SMEM
    } else {
        let btab = ((k.tile / 8) * k.chunk as usize).max(4) * 512;
        let wt = if k.db { 2 } else { 1 } * 256 * k.k2 as usize;
        let k_bytes = (btab + wt) * 4;
        let out_bytes = k.tile * 128 * 4;
        k_bytes.max(out_bytes)
    };
    Needs {
        fp16_tile: true,
        ..cuda_needs(smem)
    }
}

fn tm_accepts(k: &TrellisMulti, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        return x_accepts(k.x_bf16, form);
    }
    let idx = input - 1;
    let pairs = if k.swiglu { 2 } else { k.count as usize };
    if idx / 3 >= pairs {
        return false;
    }
    match idx % 3 {
        0 => form.name() == k.form.name(),
        _ => form.name() == "f32",
    }
}

fn tm_emits_at(k: &TrellisMulti, output: usize, form: &dyn Stored) -> bool {
    let outs = if k.swiglu { 1 } else { k.count as usize };
    if output < outs {
        x_accepts(k.y_bf16, form)
    } else {
        true
    }
}

fn tm_kernel_source(k: &TrellisMulti) -> Source {
    let entry = if k.swiglu { "tm_swiglu" } else { "tm_multi" };
    let mut defs = vec![
        ("TM_K2", k.k2 as usize),
        ("TM_BOOK", k.book as usize),
        ("TM_NT", k.tile / 8),
        ("TM_SPLIT", usize::from(k.ks > 1)),
        ("TM_DIRECT", usize::from(k.direct())),
        ("TM_SWIGLU", usize::from(k.swiglu)),
        ("TM_DB", usize::from(k.db)),
        ("TM_CHUNK", k.chunk as usize),
        ("TM_DUAL_STAGE", usize::from(k.dual_stage)),
    ];
    defs.extend(k.min_blocks.map(|v| ("TM_MIN_BLK", v as usize)));
    defs.extend(k.evict.map(|v| ("TM_EVICT", v as usize)));
    tm_source_with(entry, io_defs(defs, k.x_bf16, k.y_bf16, false))
}

fn tm_launches(k: &TrellisMulti, step: &Step) -> Vec<Launch> {
    let pair = if k.swiglu && k.ks > 1 { 2 } else { 1 };
    let shape = Shape::Grid {
        across: (k.total_n() / BLOCK) * k.ks * pair,
        down: k.m.div_ceil(k.tile),
        threads: THREADS,
    };
    if k.swiglu {
        let (part, cnt) = if k.ks > 1 {
            (step.out_at(1), step.out_at(2))
        } else {
            (step.out(), step.out())
        };
        let args = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.read(5),
            step.read(6),
            step.out(),
            part,
            cnt,
            Arg::count(k.m),
            Arg::count(k.ns[0]),
            Arg::count(k.k),
            Arg::count(k.ks),
        ];
        return vec![Launch { args, shape }];
    }
    let c = k.count as usize;
    let (part, cnt) = if k.ks > 1 {
        (step.out_at(c), step.out_at(c + 1))
    } else {
        (step.out(), step.out())
    };
    let mut args = Vec::with_capacity(6 + 5 * MAX_OUTS);
    args.push(step.read(0));
    for i in 0..MAX_OUTS {
        let j = i.min(c - 1);
        args.extend([
            step.read(1 + 3 * j),
            step.read(2 + 3 * j),
            step.read(3 + 3 * j),
            step.out_at(j),
            Arg::count(if i < c { k.ns[i] } else { 0 }),
        ]);
    }
    args.extend([
        part,
        cnt,
        Arg::count(k.m),
        Arg::count(k.k),
        Arg::count(k.ks),
    ]);
    vec![Launch { args, shape }]
}

fn tm_load(k: &TrellisMulti, _: usize) -> Option<Load> {
    let total_n = k.total_n();
    let pair = if k.swiglu && k.ks > 1 { 2 } else { 1 };
    let groups = (total_n / BLOCK) * k.ks * pair * k.m.div_ceil(k.tile);
    let (xe, ye) = (elem(k.x_bf16), elem(k.y_bf16));
    let w_mult = if k.swiglu { 2 } else { 1 };
    let su_cnt = if k.swiglu { 2 } else { k.count as usize };
    let reads = vec![
        k.form.bytes(w_mult * total_n * k.k) as f64,
        (xe * k.m * k.k) as f64,
        (4 * su_cnt * k.k) as f64,
        (4 * w_mult * total_n) as f64,
    ];
    let written = (ye * k.ks * k.m * total_n) as f64;
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: ((w_mult / pair) * (k.k / BLOCK / k.ks)) as f64,
        trip: Ops {
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written,
        flight: 1024.0,
        ..Load::default()
    })
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "bf16" => Some(true),
        "f32" => Some(false),
        _ => None,
    }
}

fn sole_reader(tree: &Tree, t: T) -> Option<T> {
    if tree.outputs.iter().any(|(o, _)| *o == t) {
        return None;
    }
    match tree.readers_of(t)[..] {
        [u] => Some(u),
        _ => None,
    }
}

fn trellis_site(tree: &Tree, at: T, max_rows: usize) -> Option<(Dense, [T; 2], T)> {
    let d = dense_pick(tree, at)?;
    let turn = d.turn?;
    if !matches!(d.k2, 3 | 4 | 5 | 6 | 8)
        || !matches!(d.book, 0 | 1 | 2 | 4)
        || d.m == 0
        || d.m > max_rows
    {
        return None;
    }
    let mat = find_matmul(tree, at, None, 8)?;
    Some((d, turn, mat))
}

fn pick_ks(n_total: usize, k: usize, swiglu: bool, tune: MultiTune<'_>) -> usize {
    let ibs = k / BLOCK;
    if ibs <= 1 {
        return 1;
    }
    if let Some(want) = tune.splits() {
        return pick_divisor(ibs, want.clamp(1, ibs), ibs);
    }
    let cap = ibs.min(tune.max_splits());
    let ob = n_total / BLOCK;
    let want = tune.target_groups().div_ceil(ob).clamp(1, cap);
    let base = pick_divisor(ibs, want, cap);
    let deep_cap = (ibs / tune.min_k_blocks()).min(cap);
    if tune.deep_groups() <= tune.target_groups() || deep_cap <= base {
        return base;
    }
    let deep_want = tune.deep_groups().div_ceil(ob).clamp(base, deep_cap);
    let deep = pick_divisor(ibs, deep_want, deep_cap);
    let sm = tune.deep_groups().div_ceil(4);
    let peak = |ks: usize| {
        let (groups, work) = if swiglu && ks == 1 {
            (ob / 2, 2 * ibs)
        } else {
            (ob * ks, ibs / ks)
        };
        groups.div_ceil(sm) * work
    };
    let (mut best, mut best_peak) = (base, peak(base));
    for d in (base + 1)..=deep {
        if ibs.is_multiple_of(d) {
            let p = peak(d);
            if p < best_peak {
                best = d;
                best_peak = p;
            }
        }
    }
    best
}

fn match_swiglu(tree: &Tree, at: T, tune: MultiTune<'_>, max_rows: usize) -> Option<Draft> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let y_bf16 = plain_bf16(node.form)?;
    let [a, b] = node.args[..] else {
        return None;
    };
    for (cand, other) in [(a, b), (b, a)] {
        if cand == other
            || sole_reader(tree, cand) != Some(at)
            || sole_reader(tree, other) != Some(at)
        {
            continue;
        }
        let cn = tree.node(cand);
        if cn.term != Term::Stage(Stage::Act(Act::Silu)) {
            continue;
        }
        let g_out = cn.args[0];
        if sole_reader(tree, g_out) != Some(cand) {
            continue;
        }
        let Some((gd, [sug, svg], gmat)) = trellis_site(tree, g_out, max_rows) else {
            continue;
        };
        let Some((ud, [suu, svu], umat)) = trellis_site(tree, other, max_rows) else {
            continue;
        };
        if gd.x != ud.x
            || gd.m != ud.m
            || gd.n != ud.n
            || gd.k != ud.k
            || gd.k2 != ud.k2
            || gd.x_bf16 != ud.x_bf16
            || gd.book != ud.book
            || gd.form.name() != ud.form.name()
            || tree.compute_at(gmat) != tree.compute_at(umat)
        {
            continue;
        }
        let tile = pick_tile(gd.m, true);
        let ks = pick_ks(2 * gd.n, gd.k, true, tune);
        let db = tune.db() != 0;
        let chunk = tune
            .chunk()
            .map(|v| v as u32)
            .unwrap_or_else(|| default_chunk(tile / 8, db));
        let kernel = TrellisMulti {
            swiglu: true,
            count: 2,
            m: gd.m,
            ns: [gd.n, 0, 0, 0],
            k: gd.k,
            ks,
            tile,
            k2: gd.k2,
            book: gd.book,
            x_bf16: gd.x_bf16,
            y_bf16,
            min_blocks: tune.min_blocks().map(|v| v as u32),
            evict: tune.evict().map(|v| v as u32),
            db,
            chunk,
            dual_stage: tune.dual_stage() != 0,
            form: gd.form,
        };
        let reads = [gd.x, gd.w, sug, svg, ud.w, suu, svu].map(Read::Node);
        let mut draft = Draft::new(kernel, reads, gd.m * gd.n);
        if ks > 1 {
            draft = draft
                .scratch(2 * ks * gd.m * gd.n)
                .counters((gd.n / BLOCK) * gd.m.div_ceil(tile));
        }
        return Some(draft);
    }
    None
}

type Member = (T, Dense, [T; 2], T);

fn find_group(tree: &Tree, at: T, max_rows: usize) -> Option<Vec<Member>> {
    let (first, fturn, fmat) = trellis_site(tree, at, max_rows)?;
    let want_c = tree.compute_at(fmat);
    let mut group = Vec::with_capacity(MAX_OUTS);
    group.push((at, first, fturn, fmat));
    let floor = (first.x.0 + 1).max(at.0.saturating_sub(256));
    for i in (floor..at.0).rev() {
        let t = T(i);
        let Some((s, sturn, smat)) = trellis_site(tree, t, max_rows) else {
            continue;
        };
        if s.x != first.x
            || s.m != first.m
            || s.k != first.k
            || s.k2 != first.k2
            || s.x_bf16 != first.x_bf16
            || s.y_bf16 != first.y_bf16
            || s.book != first.book
            || s.form.name() != first.form.name()
            || group.iter().any(|(_, _, _, gm)| *gm == smat)
            || tree.compute_at(smat) != want_c
            || tree.outputs.iter().any(|(o, _)| *o == t)
            || ((t.0 + 1)..at.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&t))
        {
            continue;
        }
        group.push((t, s, sturn, smat));
        if group.len() == MAX_OUTS {
            break;
        }
    }
    (group.len() >= 2).then_some(group)
}

fn propose_multi(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let target = Target {
        rows: tree.size(DimName::Rows).unwrap_or(1),
        chip: &tree.chip,
    };
    let tune = MultiTune::at(&tree.knobs, target);
    let max_rows = tune.max_rows();
    if max_rows == 0 {
        return None;
    }
    if let Some(d) = match_swiglu(tree, at, tune, max_rows.min(16)) {
        return Some(vec![d]);
    }
    let group = find_group(tree, at, max_rows)?;
    let total_n: usize = group.iter().map(|(_, d, _, _)| d.n).sum();
    let (_, first, _, _) = group[0];
    let tile = pick_tile(first.m, false);
    let ks = pick_ks(total_n, first.k, false, tune);
    let db = tune.db() != 0;
    let chunk = tune
        .chunk()
        .map(|v| v as u32)
        .unwrap_or_else(|| default_chunk(tile / 8, db));
    let mut ns = [0; MAX_OUTS];
    let mut reads = Vec::with_capacity(1 + 3 * group.len());
    reads.push(Read::Node(first.x));
    for (idx, (_, d, [su, sv], _)) in group.iter().enumerate() {
        ns[idx] = d.n;
        reads.extend([Read::Node(d.w), Read::Node(*su), Read::Node(*sv)]);
    }
    let kernel = TrellisMulti {
        swiglu: false,
        count: group.len() as u8,
        m: first.m,
        ns,
        k: first.k,
        ks,
        tile,
        k2: first.k2,
        book: first.book,
        x_bf16: first.x_bf16,
        y_bf16: first.y_bf16,
        min_blocks: tune.min_blocks().map(|v| v as u32),
        evict: tune.evict().map(|v| v as u32),
        db,
        chunk,
        dual_stage: tune.dual_stage() != 0,
        form: first.form,
    };
    let mut draft = Draft::new(kernel, reads, first.m * ns[0]);
    for &(out, d, _, _) in &group[1..] {
        draft = draft.also(out, d.m * d.n);
    }
    if ks > 1 {
        draft = draft
            .scratch(ks * first.m * total_n)
            .counters((total_n / BLOCK) * first.m.div_ceil(tile));
    }
    Some(vec![draft])
}

cuda_rule!("cuda_trellis_multi", propose_multi);
