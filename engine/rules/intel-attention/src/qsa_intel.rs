//! Intel Xe2 native QSA block scores and stable top-k selection.

use std::sync::OnceLock;
use tessera_codegen::kept::Layout;
use tessera_graph::{Op, Order};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Backend, Draft, Extent, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Term, Tree,
};

tessera_lower::knob_table! {
    kernel "qsa_intel";
    wide_rows = 4, knob 1..=64;
    on = 0, knob 0..=1;
    // Native QSA ships on the `0xe223` chip entry.
    on = 1, chip "0xe223";
}

const THREADS: usize = 256;
const SOURCE: &str = concat!(
    include_str!("qsa_intel_score.kernel"),
    include_str!("qsa_intel_select.kernel")
);
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
/// Bytes of v1 `qs_score_t` SLM.
const TILE_SMEM: usize = 13_856;
/// Exact `ocloc` `slm_size` of v2 XMX DPAS `qs_score_t`.
const TILE_XMX_SMEM: usize = 25_376;
/// Bytes of v1 `qs_select` SLM before keys.
const SELECT_SMEM: usize = 1_120;
/// `ocloc` `slm_size` base of v2 `qs_select` SLM.
const SELECT_V2_SMEM: usize = 8_288;
/// Runtime kill switch restoring the generic QSA kernels.
const QSA_KILL: &str = "TESSERA_DISABLE_QSA_INTEL";
/// Runtime kill switch restoring v1 QSA kernels.
const QSA_V2_KILL: &str = "TESSERA_DISABLE_QSA_V2";

/// True when the exact `"1"` kill switch is set.
#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for native QSA"
)]
fn kill_set(name: &str) -> bool {
    std::env::var_os(name).as_deref() == Some(std::ffi::OsStr::new("1"))
}

fn qsa_disabled() -> bool {
    kill_set(QSA_KILL)
}

fn qsa_v2_disabled() -> bool {
    kill_set(QSA_V2_KILL)
}

fn qsa_source(v2: bool, xmx: bool, entry: &'static str) -> Source {
    static CACHE: [OnceLock<&'static str>; 4] = [const { OnceLock::new() }; 4];
    let slot = usize::from(v2) | (usize::from(xmx) << 1);
    let text = *CACHE[slot].get_or_init(|| {
        let prefix = format!(
            "#define QS_V2 {}u\n#define QS_V2_XMX {}u\n",
            usize::from(v2),
            usize::from(xmx)
        );
        Box::leak(format!("{prefix}{SOURCE}").into_boxed_str())
    });
    Source::only(Backend::Intel, text, entry)
}
/// Low default guess so Intel prefers native QSA selection.
const GUESS: f64 = 1.0e-12;
/// Selection capacities: `qs_select_<cap>` sorts this many entries.
const CAPS: [(usize, &str); 5] = [
    (256, "qs_select_256"),
    (512, "qs_select_512"),
    (1024, "qs_select_1024"),
    (2048, "qs_select_2048"),
    (4096, "qs_select_4096"),
];

/// Row mapping of a kept block-key layout.
#[derive(Clone, Copy, Debug)]
struct Cache {
    layout: &'static dyn Layout,
    /// `0` dense, `1` paged, `2` ring.
    mode: usize,
    param: usize,
    shift: usize,
    mask: usize,
    bf16: bool,
}

#[derive(Clone, Copy, Debug)]
struct QsaSite {
    rows: usize,
    /// Live rows, read at launch.
    rows_ext: Extent,
    queries: usize,
    heads: usize,
    dim: usize,
    compress: usize,
    blocks: usize,
    block_topk: usize,
    picks: usize,
    ragged: bool,
    q_bf16: bool,
    wide: bool,
    v2: bool,
    xmx: bool,
    cache: Option<Cache>,
}

impl QsaSite {
    fn flags(&self) -> usize {
        let (mode, key_bf16) = self.cache.map_or((0, false), |c| (c.mode, c.bf16));
        mode | (usize::from(self.q_bf16) << 2)
            | (usize::from(key_bf16) << 3)
            | (usize::from(self.ragged) << 4)
            | (usize::from(self.cache.is_some()) << 5)
    }

    /// The smallest selection capacity holding `block_topk`.
    fn cap(&self) -> (usize, &'static str) {
        *CAPS
            .iter()
            .find(|(cap, _)| *cap >= self.block_topk)
            .expect("verified block_topk")
    }
}

fn intel_needs(bytes: usize, bf16_tile: bool) -> Needs {
    Needs {
        lanes: 0,
        group_bytes: bytes,
        group_threads: THREADS,
        compiler: true,
        bf16_tile,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

/// Scores every visible block of each row.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_intel_score",
    sizes = [self.0.rows, self.0.blocks, self.0.heads, self.0.dim],
    work = self.0.rows * self.0.blocks * self.0.heads * self.0.dim,
    guess = GUESS,
    accepts = score_accepts,
    emits = tessera_device::f32_only,
    needs = intel_needs(
        if self.0.wide {
            0
        } else if self.0.v2 && self.0.xmx {
            TILE_XMX_SMEM
        } else {
            TILE_SMEM
        },
        !self.0.wide && self.0.v2 && self.0.xmx
    ),
    order = Order::PerConfig,
    source = qsa_source(
        self.0.v2,
        self.0.xmx,
        if self.0.wide { "qs_score_w" } else { "qs_score_t" }
    ),
    launches = score_launches,
    load = score_load,
)]
struct IntelQsaScore(QsaSite);

fn score_accepts(k: &IntelQsaScore, input: usize, form: &dyn Stored) -> bool {
    let s = &k.0;
    match input {
        0 => matches!(form.name(), "f32" | "bf16") && (form.name() == "bf16") == s.q_bf16,
        1 => {
            form.name()
                == if s.cache.is_some_and(|c| c.bf16) {
                    "bf16"
                } else {
                    "f32"
                }
        }
        2 | 3 if !s.ragged => true,
        _ => !form.narrow(),
    }
}

fn score_load(k: &IntelQsaScore, _: usize) -> Option<Load> {
    let s = &k.0;
    let seen = s.blocks.div_ceil(2).max(1);
    let k_elem = if s.cache.is_some_and(|c| c.bf16) {
        2
    } else {
        4
    };
    let q_elem = if s.q_bf16 { 2 } else { 4 };
    let keys = (k_elem * seen * s.dim) as f64;
    let quads = (q_elem * s.rows * s.heads * s.dim) as f64;
    let (groups, shared) = if s.wide {
        (s.rows * s.blocks.div_ceil(THREADS), s.rows)
    } else {
        (
            s.rows.div_ceil(32) * s.blocks.div_ceil(64),
            s.rows.div_ceil(32),
        )
    };
    if !s.wide && s.v2 && s.xmx {
        let active_groups = (groups / 2).max(1);
        let k_tiles = s.dim.div_ceil(64).max(1);
        let h_tiles = s.heads.div_ceil(4).max(1);
        let flops = 2.0 * (32 * 64 * s.heads.min(4) * s.dim.min(64)) as f64 / THREADS as f64;
        return Some(Load {
            threads: active_groups * THREADS,
            group: THREADS,
            trips: (h_tiles * k_tiles) as f64,
            trip: Ops {
                float: 8.0,
                loads: 8.0,
                fresh: 0.25,
                bf16_flops: flops,
                ..Ops::default()
            },
            reads: vec![keys * shared as f64, quads],
            written: (4 * s.rows * seen) as f64,
            flight: 512.0,
            group_bytes: TILE_XMX_SMEM as f64,
        });
    }
    if !s.wide {
        let h_tiles = s.heads.div_ceil(4).max(1);
        let scalar_flops = 2.0 * (32 * 64 * s.heads.min(4)) as f64 / THREADS as f64;
        return Some(Load {
            threads: groups * THREADS,
            group: THREADS,
            trips: (h_tiles * s.dim) as f64,
            trip: Ops {
                float: scalar_flops,
                loads: 2.0,
                ..Ops::default()
            },
            reads: vec![keys * shared as f64, quads],
            written: (4 * s.rows * seen) as f64,
            flight: 512.0,
            group_bytes: TILE_SMEM as f64,
        });
    }
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (s.heads * s.dim) as f64,
        reads: vec![keys * shared as f64, quads],
        written: (4 * s.rows * seen) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn score_launches(k: &IntelQsaScore, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let (param, shift, mask, table) = match s.cache {
        Some(c) => {
            let table = step
                .kept_for(c.layout, true)
                .unwrap_or_else(|| step.read(0));
            (c.param, c.shift, c.mask, table)
        }
        None => (0, 0, 0, step.read(0)),
    };
    let mut args = Vec::with_capacity(17);
    for i in 0..4 {
        args.push(step.read(i));
    }
    args.push(table);
    args.push(step.out());
    args.push(Arg::size(s.rows_ext));
    let counts = [
        s.queries,
        s.blocks,
        s.heads,
        s.dim,
        s.compress,
        s.block_topk,
        param,
        shift,
        mask,
        s.flags(),
    ];
    args.extend(counts.map(Arg::count));
    let groups = if s.wide {
        s.rows * s.blocks.div_ceil(THREADS)
    } else {
        s.rows.div_ceil(32) * s.blocks.div_ceil(64)
    };
    vec![Launch {
        args,
        shape: Shape::grid((groups, 1), THREADS),
    }]
}

/// Top blocks of each row, expanded to token ids.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_intel_select",
    guess = GUESS,
    order = Order::PerConfig,
    source = qsa_source(self.0.v2, false, self.0.cap().1),
    needs = intel_needs(select_smem(self.0.v2, self.0.cap().0), false),
    sizes = [self.0.rows, self.0.blocks, self.0.block_topk],
    work = self.0.rows * self.0.blocks,
    accepts = select_accepts,
    emits = u32_out,
    launches = select_launches,
    load = select_load,
)]
struct IntelQsaSelect(QsaSite);

fn select_smem(v2: bool, cap: usize) -> usize {
    let base = if v2 && cap <= 2048 {
        SELECT_V2_SMEM
    } else {
        SELECT_SMEM
    };
    base + 8 * cap
}

fn select_accepts(k: &IntelQsaSelect, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 | 2 => !form.narrow() || !k.0.ragged,
        _ => !form.narrow(),
    }
}

fn u32_out<K>(_: &K, form: &dyn Stored) -> bool {
    matches!(form.name(), "u32")
}

fn select_load(k: &IntelQsaSelect, _: usize) -> Option<Load> {
    let s = &k.0;
    let seen = s.blocks.div_ceil(2).max(1);
    let passes = if s.v2 && s.cap().0 <= 2048 { 4 } else { 6 };
    let read = (4 * passes * s.rows * seen) as f64;
    let step = if s.v2 { THREADS * 4 } else { THREADS };
    let trips = passes as f64 * seen.div_ceil(step) as f64;
    Some(Load {
        threads: s.rows * THREADS,
        group: THREADS,
        trips,
        reads: vec![read],
        written: (4 * s.rows * s.picks) as f64,
        flight: 256.0,
        group_bytes: select_smem(s.v2, s.cap().0) as f64,
        ..Load::default()
    })
}

fn select_launches(k: &IntelQsaSelect, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let counts = [
        s.queries,
        s.blocks,
        s.picks,
        s.block_topk,
        s.compress,
        usize::from(s.ragged),
    ];
    let mut args: Vec<Arg> = (0..3).map(|i| step.read(i)).collect();
    args.push(step.out());
    args.push(Arg::size(s.rows_ext));
    args.extend(counts.map(Arg::count));
    let shape = Shape::grid((s.rows, 1), THREADS);
    vec![Launch { args, shape }]
}

/// The generic score draft's site, if Intel serves it.
fn site(tree: &Tree, at: T, score: &Draft, want_xmx: bool) -> Option<QsaSite> {
    let node = tree.node(at);
    let op = match node.term {
        Term::Op(Op::Qsa(op)) => op,
        _ => return None,
    };
    let (q, k) = (node.args[0], node.args[1]);
    let &[seqs, most, dim] = &tree.node(k).shape[..] else {
        return None;
    };
    let (q_dims, q_ext) = (&tree.node(q).shape, &tree.node(q).extents);
    let (rows, queries, heads);
    let rows_ext;
    let keys;
    if op.ragged {
        let &[r, h, _] = &q_dims[..] else {
            return None;
        };
        rows = r;
        rows_ext = q_ext[0];
        queries = 1;
        heads = h;
        keys = tree.node(k).extents[1];
    } else {
        let &[_, qd, hd, _] = &q_dims[..] else {
            return None;
        };
        queries = qd;
        heads = hd;
        rows = seqs * qd;
        rows_ext = Extent::Fixed(rows);
        keys = Extent::Fixed(most);
    }
    let compress = op.compress as usize;
    let block_topk = (op.budget / op.compress) as usize;
    if compress == 0 || block_topk > CAPS[CAPS.len() - 1].0 || heads == 0 || dim == 0 {
        return None;
    }
    // 32-bit loop counters step by up to one group.
    let room = u32::MAX as usize - THREADS;
    if heads.max(dim).max(op.picks() as usize) > room {
        return None;
    }
    let q_name = plain(tree.node(q).form).name();
    if !matches!(q_name, "f32" | "bf16") {
        return None;
    }
    let cache = match score.reads.get(1) {
        Some(Read::Kept(bk)) => {
            let (_, layout, context) = tree.kept_layout(*bk)?;
            if !dim.is_multiple_of(compress) || layout.run(context) < compress {
                return None;
            }
            let page = layout.page();
            let (mode, param, shift, mask) = match page {
                Some(page) if page.is_power_of_two() => (
                    1,
                    context.div_ceil(page),
                    page.trailing_zeros() as usize,
                    page - 1,
                ),
                Some(_) => return None,
                None if layout.name() == "dense" => (0, context, 0, 0),
                None if layout.name() == "ring" => (2, context, 0, 0),
                None => return None,
            };
            Some(Cache {
                layout,
                mode,
                param,
                shift,
                mask,
                bf16: plain(tree.node(k).form).name() != "f32",
            })
        }
        Some(Read::Draft(0)) => None,
        _ => return None,
    };
    let tune = Tune::at(
        &tree.knobs,
        Target {
            rows: rows as u64,
            chip: &tree.chip,
        },
    );
    if tune.on() != 1 {
        return None;
    }
    let limit = tune.wide_rows();
    let q_bf16 = q_name == "bf16";
    // Wide rows read keys four channels at a time.
    let quads = dim.is_multiple_of(4) && cache.is_none_or(|_| (dim / compress).is_multiple_of(4));
    let wide = rows <= limit * seqs && quads;
    let v2 = !qsa_v2_disabled();
    // XMX reads BF16 only, keeping score bits exact.
    let xmx = want_xmx
        && v2
        && q_bf16
        && cache.is_some_and(|c| c.bf16)
        && !wide
        && dim.is_multiple_of(16)
        && cache.is_none_or(|_| (dim / compress).is_multiple_of(4));
    if want_xmx && !xmx {
        return None;
    }
    let picks = op.picks() as usize;
    let site = QsaSite {
        ragged: op.ragged,
        q_bf16,
        cache,
        wide,
        v2,
        xmx,
        rows,
        rows_ext,
        queries,
        heads,
        dim,
        compress,
        blocks: keys.most() / compress,
        block_topk,
        picks,
    };
    Some(site)
}

fn propose_mode(tree: &Tree, at: T, want_xmx: bool) -> Option<Vec<Draft>> {
    if qsa_disabled() {
        return None;
    }
    let generic = tessera_attention::qsa::propose(tree, at)?;
    // Sites that pick every block keep the generic expansion.
    let [keys, score, _top, expand] = generic.as_slice() else {
        return None;
    };
    let s = site(tree, at, score, want_xmx)?;
    let positions = match expand.reads.get(1) {
        Some(&Read::Node(p)) => p,
        _ => return None,
    };
    let slots = match score.reads.get(2) {
        Some(&Read::Node(sl)) => sl,
        _ => return None,
    };
    // Keep Intel QSA keys on its Xe2 pooling kernel.
    let keys = crate::qsa_keys::propose(tree, at)
        .and_then(|d| d.into_iter().next())
        .unwrap_or_else(|| keys.clone());
    Some(vec![
        keys,
        Draft::new(IntelQsaScore(s), score.reads.clone(), s.rows * s.blocks),
        Draft::new(
            IntelQsaSelect(s),
            [Read::Draft(1), Read::Node(slots), Read::Node(positions)],
            s.rows * s.picks,
        ),
    ])
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_mode(tree, at, false)
}

fn propose_xmx(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_mode(tree, at, true)
}

tessera_device::device_rule!(INTEL_LACKS, "qsa_intel", propose);
tessera_device::device_rule!(INTEL_LACKS, "qsa_intel_xmx", propose_xmx);
