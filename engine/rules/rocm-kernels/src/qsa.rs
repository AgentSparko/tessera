//! Native ROCm QSA keys, scores, and radix top-k expand.

use tessera_device::ROCM_LACKS;
use tessera_graph::{DType, DimName, Op, Order, Qsa};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain};
use tessera_lower::kept::{Dense, Layout};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Home, Kernel, Launch, Load, Needs, Ops, Read, Shape, Step, T, Term,
    Tree, load_key,
};

const KEY_THREADS: usize = 128;
const SCORE_VEC_THREADS: usize = 128;
const SCORE_TILE_THREADS: usize = 256;
const TOP_THREADS: usize = 256;
const MAX_KEY_DIM: usize = 512;
const MAX_TOPK: usize = 2048;
const KEY_SMEM: usize = MAX_KEY_DIM * 4 + 32;
const SCORE_TILE_SMEM: usize = (32 + 64) * 17 * 4 + 64 * 8 + 64 * 4;
const TOP_SMEM: usize = 4096 * 4 + 64;

tessera_kernel_registry::knob_table! {
    kernel "rocm_qsa_score" as QsaTune;
    tile_min_rows = 8, knob 1..=64;
}

mod base {
    use tessera_lower::{Draft, T, Tree};

    tessera_kernel_registry::kernel_base! {
        kernel "qsa";
        abstract {}
        concrete {
            key_threads: RQ_KEY_THREADS = 128;
            score_vec_threads: RQ_SCORE_VEC_THREADS = 128;
            score_tile_threads: RQ_SCORE_TILE_THREADS = 256;
            top_threads: RQ_TOP_THREADS = 256;
            key_min_groups: RQ_KEY_MIN_GROUPS = 4;
            top_min_groups: RQ_TOP_MIN_GROUPS = 2;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &[
            "key_threads",
            "score_vec_threads",
            "score_tile_threads",
            "top_threads",
            "key_min_groups",
            "top_min_groups",
        ]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        super::check_rocm_qsa(tree, at, port)
    }
}

tessera_lower::kernel_module! {
    file = "qsa.cu",
    base = base,
    rule = "rocm_qsa",
}

fn kept_mode(layout: &'static dyn Layout, context: usize) -> Option<(usize, usize, usize, usize)> {
    if let Some(page) = layout.page() {
        page.is_power_of_two().then(|| {
            (
                2,
                context.div_ceil(page),
                page.trailing_zeros() as usize,
                page - 1,
            )
        })
    } else if layout.name() == "dense" {
        Some((0, context, 0, 0))
    } else if layout.name() == "ring" {
        Some((1, context, 0, 0))
    } else {
        None
    }
}

fn k_fmt_code(form: &dyn Stored) -> Option<usize> {
    match form.name() {
        "f32" => Some(0),
        "bf16" => Some(1),
        "fp8" => Some(2),
        _ => None,
    }
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn rocm_needs(smem: usize, threads: usize) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: smem,
        group_threads: threads,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

#[derive(Clone, Copy, Debug)]
struct QsaSpec {
    op: Qsa,
    rows: Extent,
    seqs: usize,
    queries: usize,
    keys: Extent,
    context: usize,
    kept: &'static dyn Layout,
    is_index: bool,
    heads: usize,
    dim: usize,
    axes: usize,
    mrope_stride: usize,
    cached: bool,
    contig: bool,
    forms: [&'static dyn Stored; 4],
}

impl QsaSpec {
    fn compress(&self) -> usize {
        self.op.compress as usize
    }

    fn blocks(&self) -> usize {
        self.keys.most() / self.compress()
    }

    fn topk(&self) -> usize {
        (self.op.budget / self.op.compress) as usize
    }

    fn picks(&self) -> usize {
        self.op.picks() as usize
    }

    fn has_mrope(&self) -> bool {
        self.op.mrope.is_some()
    }

    fn mrope_meta(&self) -> (usize, usize, [usize; 3]) {
        match self.op.mrope {
            Some(mr) => (
                1,
                usize::from(mr.interleaved),
                mr.sections.map(|v| v as usize),
            ),
            None => (0, 0, [0, 0, 0]),
        }
    }

    fn kept_args(&self, lay: &'static dyn Layout, ctx: usize) -> [Arg; 4] {
        let (mode, param, shift, mask) = kept_mode(lay, ctx).expect("checked kept");
        [mode, param, shift, mask].map(Arg::count)
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_qsa_keys",
    sizes = [self.s.rows.most(), self.s.blocks(), self.s.dim],
    work = self.s.blocks().max(1) * self.s.dim * self.s.compress(),
    guess = GUESS * 0.2,
    accepts = keys_accepts,
    emits = true,
    needs = rocm_needs(KEY_SMEM, KEY_THREADS),
    order = Order::PerConfig,
    source = PORT.source(self.tune, if self.s.cached { "rocm_qsa_keys_inc" } else { "rocm_qsa_keys" }),
    launches = keys_launches,
    load = keys_load,
    load_key = load_key((
        self.s.rows,
        self.s.seqs,
        self.s.keys,
        self.s.dim,
        self.s.op.compress,
        self.s.cached,
        self.s.forms[1].name(),
        self.s.forms[3].name(),
    )),
)]
struct RocmQsaKeys {
    s: QsaSpec,
    tune: base::Tune,
}

fn keys_accepts(k: &RocmQsaKeys, input: usize, form: &dyn Stored) -> bool {
    let s = &k.s;
    match (s.cached, input) {
        (_, 0) => form.name() == s.forms[1].name(),
        (_, 1) => form.name() == s.forms[2].name(),
        (true, 2 | 3) => form.dtype() == DType::U32,
        (true, 4) => form.name() == s.forms[3].name(),
        (true, 5) | (false, 2) if s.has_mrope() => form.dtype() == DType::U32,
        _ => false,
    }
}

fn keys_load(k: &RocmQsaKeys, _: usize) -> Option<Load> {
    let s = &k.s;
    let jobs = if s.cached {
        s.rows.most().max(1)
    } else {
        (s.seqs * s.blocks()).max(1)
    };
    let read_k = s.forms[1].bytes(jobs * s.compress() * s.dim) as f64;
    let out_b = s.forms[3].bytes(jobs * s.dim) as f64;
    Some(Load {
        threads: jobs * KEY_THREADS,
        group: KEY_THREADS,
        trips: s.compress().max(1) as f64,
        trip: Ops {
            loads: 1.0,
            stores: 1.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![read_k],
        written: out_b,
        flight: 256.0,
        group_bytes: KEY_SMEM as f64,
    })
}

fn keys_launches(k: &RocmQsaKeys, step: &Step) -> Vec<Launch> {
    let s = &k.s;
    let (has_mr, inter, sec) = s.mrope_meta();
    let k_fmt = k_fmt_code(s.forms[1]).expect("checked k_form");
    let kn_bf16 = usize::from(plain_bf16(s.forms[2]).expect("checked kn_form"));
    let table = step
        .kept_for(s.kept, s.is_index)
        .unwrap_or_else(|| step.read(0));
    let (mut args, shape) = if s.cached {
        let mr = if s.has_mrope() {
            step.read(5)
        } else {
            step.read(2)
        };
        (
            vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(3),
                mr,
                table,
                step.read(4),
            ],
            Shape::Grid {
                across: s.rows.most(),
                down: 1,
                threads: KEY_THREADS,
            },
        )
    } else {
        let mr = if s.has_mrope() {
            step.read(2)
        } else {
            step.read(0)
        };
        (
            vec![step.read(0), step.read(1), mr, table, step.out()],
            Shape::Grid {
                across: s.blocks(),
                down: s.seqs,
                threads: KEY_THREADS,
            },
        )
    };
    args.extend([
        Arg::value(&s.op.theta),
        Arg::value(&s.op.eps),
        Arg::count(s.seqs),
        Arg::count(s.blocks()),
        Arg::size(s.keys),
    ]);
    if s.cached {
        args.push(Arg::size(s.rows));
    }
    args.extend([
        Arg::count(s.dim),
        Arg::count(s.compress()),
        Arg::count(s.op.rotary as usize),
        Arg::count(k_fmt),
        Arg::count(kn_bf16),
    ]);
    if s.cached {
        let bk_bf16 = usize::from(plain_bf16(s.forms[3]).expect("checked bk_form"));
        args.push(Arg::count(bk_bf16));
    }
    args.extend([
        Arg::count(has_mr),
        Arg::count(inter),
        Arg::count(s.axes),
        Arg::count(sec[0]),
        Arg::count(sec[1]),
        Arg::count(sec[2]),
        Arg::count(s.mrope_stride),
    ]);
    if s.cached {
        args.push(Arg::count(usize::from(s.contig)));
    }
    args.extend(s.kept_args(s.kept, s.context));
    vec![Launch { args, shape }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_qsa_score",
    sizes = [self.s.rows.most(), self.s.blocks(), self.s.heads, self.s.dim],
    work = self.s.rows.most() * self.s.blocks() * self.s.heads * self.s.dim,
    guess = GUESS * 0.2,
    accepts = score_accepts,
    emits = form.name() == "f32",
    needs = if self.tiled {
        rocm_needs(SCORE_TILE_SMEM, SCORE_TILE_THREADS)
    } else {
        rocm_needs(0, SCORE_VEC_THREADS)
    },
    order = Order::PerConfig,
    source = PORT.source(self.tune, if self.tiled { "rocm_qsa_score_tile" } else { "rocm_qsa_score_vec" }),
    launches = score_launches,
    load = score_load,
    load_key = load_key((
        self.s.rows,
        self.s.keys,
        self.s.heads,
        self.s.dim,
        self.s.op.compress,
        self.s.cached,
        self.tiled,
        self.s.forms[0].name(),
        self.s.forms[3].name(),
    )),
)]
struct RocmQsaScore {
    s: QsaSpec,
    tiled: bool,
    tune: base::Tune,
}

fn score_accepts(k: &RocmQsaScore, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.s.forms[0].name(),
        1 => form.name() == k.s.forms[3].name(),
        2 | 3 if !k.s.op.ragged => true,
        2 | 3 => form.dtype() == DType::U32,
        4 if k.s.cached => true,
        _ => false,
    }
}

fn score_load(k: &RocmQsaScore, _: usize) -> Option<Load> {
    let s = &k.s;
    let rows = s.rows.most().max(1);
    let blocks = s.blocks().max(1);
    let q_b = s.forms[0].bytes(rows * s.heads * s.dim) as f64;
    let (groups, threads, trips, bk_b, smem) = if k.tiled {
        let rt = rows.div_ceil(32);
        let bt = blocks.div_ceil(64);
        (
            rt * bt,
            SCORE_TILE_THREADS,
            s.heads * s.dim.div_ceil(16),
            (s.forms[3].bytes(blocks * s.dim) * rt) as f64,
            SCORE_TILE_SMEM as f64,
        )
    } else {
        (
            rows * blocks.div_ceil(4),
            SCORE_VEC_THREADS,
            s.heads,
            (s.forms[3].bytes(blocks * s.dim) * rows) as f64,
            0.0,
        )
    };
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: trips.max(1) as f64,
        trip: Ops {
            float: if k.tiled {
                256.0
            } else {
                (s.dim * 2) as f64 / 32.0
            },
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![q_b, bk_b],
        written: (rows * blocks * 4) as f64,
        flight: 512.0,
        group_bytes: smem,
    })
}

fn score_launches(k: &RocmQsaScore, step: &Step) -> Vec<Launch> {
    let s = &k.s;
    let lay: &'static dyn Layout = if s.cached { s.kept } else { &Dense };
    let ctx = if s.cached { s.context } else { s.keys.most() };
    let table = step
        .kept_for(lay, s.is_index)
        .unwrap_or_else(|| step.read(0));
    let q_bf16 = usize::from(plain_bf16(s.forms[0]).expect("checked q_form"));
    let bk_bf16 = usize::from(plain_bf16(s.forms[3]).expect("checked bk_form"));
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        table,
        step.out(),
        Arg::size(s.rows),
        Arg::count(s.queries),
        Arg::count(s.blocks()),
        Arg::count(s.heads),
        Arg::count(s.dim),
        Arg::count(s.compress()),
        Arg::count(usize::from(s.op.ragged)),
        Arg::count(usize::from(s.cached)),
        Arg::count(q_bf16),
        Arg::count(bk_bf16),
    ];
    args.extend(s.kept_args(lay, ctx));
    let shape = if k.tiled {
        Shape::Grid {
            across: s.blocks().div_ceil(64),
            down: s.rows.most().div_ceil(32),
            threads: SCORE_TILE_THREADS,
        }
    } else {
        Shape::Grid {
            across: s.blocks().div_ceil(4),
            down: s.rows.most(),
            threads: SCORE_VEC_THREADS,
        }
    };
    vec![Launch { args, shape }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_qsa_top",
    sizes = [self.s.rows.most(), self.s.blocks(), self.s.topk(), self.s.picks()],
    work = self.s.rows.most() * (self.s.blocks() + self.s.picks()),
    guess = GUESS * 0.2,
    accepts = top_accepts,
    emits = form.dtype() == DType::U32,
    needs = rocm_needs(TOP_SMEM, TOP_THREADS),
    order = Order::PerConfig,
    source = PORT.source(self.tune, "rocm_qsa_top_expand"),
    launches = top_launches,
    load = top_load,
    load_key = load_key((self.s.rows, self.s.keys, self.s.op.compress, self.s.op.budget, self.all)),
)]
struct RocmQsaTop {
    s: QsaSpec,
    all: bool,
    tune: base::Tune,
}

fn top_accepts(k: &RocmQsaTop, input: usize, form: &dyn Stored) -> bool {
    match (k.all, input) {
        (false, 0) => form.name() == "f32",
        (false, 1) => !k.s.op.ragged || form.dtype() == DType::U32,
        (true, 0..=2) => form.name() == k.s.forms[input].name(),
        (true, 3 | 4) => !k.s.op.ragged || form.dtype() == DType::U32,
        (true, 5) if k.s.has_mrope() => form.dtype() == DType::U32,
        (true, _) => true,
        _ => false,
    }
}

fn top_load(k: &RocmQsaTop, _: usize) -> Option<Load> {
    let s = &k.s;
    let rows = s.rows.most().max(1);
    let blocks = s.blocks().max(1);
    let read_b = if k.all {
        0.0
    } else {
        (rows * blocks * 4) as f64
    };
    Some(Load {
        threads: rows * TOP_THREADS,
        group: TOP_THREADS,
        trips: if k.all {
            1.0
        } else {
            blocks.div_ceil(TOP_THREADS) as f64 * 4.0
        },
        reads: vec![read_b],
        written: (rows * s.picks() * 4) as f64,
        flight: 512.0,
        group_bytes: TOP_SMEM as f64,
        ..Load::default()
    })
}

fn top_launches(k: &RocmQsaTop, step: &Step) -> Vec<Launch> {
    let s = &k.s;
    let (sc, pos) = if k.all {
        (step.read(0), step.read(4))
    } else {
        (step.read(0), step.read(1))
    };
    let args = vec![
        sc,
        pos,
        step.out(),
        Arg::size(s.rows),
        Arg::count(s.queries),
        Arg::count(s.blocks()),
        Arg::count(s.picks()),
        Arg::count(s.topk()),
        Arg::count(s.compress()),
        Arg::count(usize::from(s.op.ragged)),
    ];
    let shape = Shape::Grid {
        across: s.rows.most(),
        down: 1,
        threads: TOP_THREADS,
    };
    vec![Launch { args, shape }]
}

fn check_rocm_qsa(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    use Read::{Draft as Rd, Kept as Rk, Node as Rn};
    let node = tree.node(at);
    let Term::Op(Op::Qsa(op)) = node.term else {
        return None;
    };
    let [q, k, kn] = [node.args[0], node.args[1], node.args[2]];
    let &[seqs, most, dim] = &tree.node(k).shape[..] else {
        return None;
    };
    let compress = op.compress as usize;
    let topk = (op.budget / op.compress) as usize;
    if compress == 0 || dim == 0 || dim > MAX_KEY_DIM || topk > MAX_TOPK {
        return None;
    }
    let [qf, kf, nf] = [q, k, kn].map(|n| plain(tree.node(n).form));
    if plain_bf16(qf).is_none() || k_fmt_code(kf).is_none() || plain_bf16(nf).is_none() {
        return None;
    }
    let mut kept: &'static dyn Layout = &Dense;
    let mut context = most;
    let mut is_index = false;
    let (rows_ext, queries, heads, keys_ext, sl, pos) = if op.ragged {
        let &[_, heads, _] = &tree.node(q).shape[..] else {
            return None;
        };
        if let Term::Op(Op::Append(ki)) = &tree.node(k).term {
            let (_, l, c) = tree.kept_layout(*ki)?;
            kept = l;
            context = c;
            is_index = !tree.is_sparse_kept(*ki);
        }
        (
            tree.node(q).extents[0],
            1usize,
            heads,
            tree.node(k).extents[1],
            node.args[3],
            node.args[4],
        )
    } else {
        let &[_, queries, heads, _] = &tree.node(q).shape[..] else {
            return None;
        };
        let ke = tree.node(k).extents[1];
        if ke.runtime() || tree.kept.run(ke.most()) < ke.most() {
            return None;
        }
        (Extent::Fixed(seqs * queries), queries, heads, ke, q, q)
    };
    kept_mode(kept, context)?;
    let (mrope_node, axes, mrope_stride) = if let Some(idx) = op.mrope_arg() {
        let mr = node.args[idx];
        let &[m_seqs, m_most, ax] = &tree.node(mr).shape[..] else {
            return None;
        };
        if tree.node(mr).form.dtype() != DType::U32 || m_seqs != seqs {
            return None;
        }
        let stride = if let Term::Op(Op::Append(mi)) = &tree.node(mr).term {
            let (_, ml, mc) = tree.kept_layout(*mi)?;
            if ml.name() != kept.name() || mc != context || tree.is_sparse_kept(*mi) {
                return None;
            }
            0
        } else {
            m_most
        };
        (Some(mr), ax, stride)
    } else {
        (None, 0, 0)
    };
    let direct_k = matches!(&tree.node(k).term, Term::Op(Op::Append(_)))
        && tree.node(k).args[1..3] == [sl, pos]
        && matches!(&tree.node(kn).term, Term::Leaf(Home::Weight(_)));
    let cached_bk = op.block_cache.filter(|&bk| {
        direct_k
            && dim.is_multiple_of(compress)
            && tree
                .kept_layout(bk)
                .is_some_and(|(_, l, c)| (l, c) == (kept, context))
            && kept
                .page()
                .is_none_or(|p| p >= compress && p.is_multiple_of(compress))
    });
    let contig = kept.run(context) >= compress;
    if cached_bk.is_some() && !contig {
        return None;
    }
    let bk_form = if cached_bk.is_some() && kf.name() != "f32" {
        BF16_FORM
    } else {
        F32_FORM
    };
    let s = QsaSpec {
        op,
        rows: rows_ext,
        seqs,
        queries,
        keys: keys_ext,
        context,
        kept,
        is_index,
        heads,
        dim,
        axes,
        mrope_stride,
        cached: cached_bk.is_some(),
        contig,
        forms: [qf, kf, nf, bk_form],
    };
    let target = Target {
        rows: tree.size(DimName::Rows).unwrap_or(s.rows.most() as u64),
        chip: &tree.chip,
    };
    let tune = port.tune(&tree.knobs, &target);
    let inc = |bk| {
        let rd: Vec<_> = [Rn(k), Rn(kn), Rn(sl), Rn(pos), Rk(bk)]
            .into_iter()
            .chain(mrope_node.map(Rn))
            .collect();
        Draft::new(RocmQsaKeys { s, tune }, rd, 1)
    };
    let blocks = s.blocks();
    let out = s.rows.most() * s.picks();
    if blocks <= topk {
        let mut drafts: Vec<_> = cached_bk.into_iter().map(inc).collect();
        let er: Vec<_> = [q, k, kn, sl, pos]
            .into_iter()
            .chain(mrope_node)
            .map(Rn)
            .chain(cached_bk.map(|_| Rd(0)))
            .collect();
        drafts.push(Draft::new(RocmQsaTop { s, all: true, tune }, er, out));
        return Some(Ok(drafts));
    }
    let (prep, sr) = match cached_bk {
        Some(bk) => (inc(bk), vec![Rn(q), Rk(bk), Rn(sl), Rn(pos), Rd(0)]),
        None => {
            let kr: Vec<_> = [Rn(k), Rn(kn)]
                .into_iter()
                .chain(mrope_node.map(Rn))
                .collect();
            (
                Draft::new(RocmQsaKeys { s, tune }, kr, seqs * blocks * dim),
                vec![Rn(q), Rd(0), Rn(sl), Rn(pos)],
            )
        }
    };
    let tiled = s.rows.most() >= QsaTune::at(&tree.knobs, target).tile_min_rows();
    Some(Ok(vec![
        prep,
        Draft::new(RocmQsaScore { s, tiled, tune }, sr, s.rows.most() * blocks),
        Draft::new(
            RocmQsaTop {
                s,
                all: false,
                tune,
            },
            [Rd(1), Rn(pos)],
            out,
        ),
    ]))
}
