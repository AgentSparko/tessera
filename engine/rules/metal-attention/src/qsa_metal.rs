//! Native Metal QSA block scores and stable top-k selection.

use crate::indexer_metal::kept_params;
use crate::qsa_keys_metal::keys_draft;
use tessera_codegen::kept::Layout;
use tessera_graph::{Op, Order};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{
    Arg, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
};

tessera_kernel_registry::knob_table! {
    kernel "qsa_metal";
    wide_rows = 4, knob 1..=64;
}

const THREADS: usize = 256;
const SOURCE: &str = include_str!("qsa_metal.metal");
/// Bytes of `QsTileSmem` in qsa_metal.metal.
const TILE_SMEM: usize = 13_840;
/// Bytes of `QsSelectSmem` before its key and index arrays.
const SELECT_SMEM: usize = 1_168;
/// Low default guess so Metal prefers native QSA selection.
const GUESS: f64 = 1.0e-12;
/// Selection capacities: `qs_select_<cap>` sorts this many entries.
const CAPS: [(usize, &str); 4] = [
    (256, "qs_select_256"),
    (512, "qs_select_512"),
    (1024, "qs_select_1024"),
    (2048, "qs_select_2048"),
];

#[derive(Clone, Copy, Debug)]
struct Site {
    rows: usize,
    /// Live rows, read at launch.
    rows_ext: Extent,
    queries: usize,
    blocks: usize,
    heads: usize,
    dim: usize,
    compress: usize,
    block_topk: usize,
    picks: usize,
    ragged: bool,
    q_bf16: bool,
    /// Kept block keys: layout, context and bf16.
    cache: Option<(&'static dyn Layout, usize, bool)>,
    wide: bool,
}

impl Site {
    fn flags(&self) -> usize {
        let (mode, b_bf16) = match self.cache {
            Some((layout, context, bf16)) => {
                let (mode, ..) = kept_params(layout, context).expect("verified layout");
                (mode, bf16)
            }
            None => (0, false),
        };
        mode | (usize::from(self.q_bf16) << 2)
            | (usize::from(b_bf16) << 3)
            | (usize::from(self.ragged) << 4)
            | (usize::from(self.cache.is_some()) << 5)
    }

    fn key_bytes(&self) -> usize {
        match self.cache {
            Some((_, _, true)) => 2,
            _ => 4,
        }
    }

    /// The smallest selection capacity holding `block_topk`.
    fn cap(&self) -> (usize, &'static str) {
        *CAPS
            .iter()
            .find(|(cap, _)| *cap >= self.block_topk)
            .expect("verified block_topk")
    }
}

/// Scores every visible block of each row.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_metal_score",
    sizes = [self.0.rows, self.0.blocks, self.0.heads, self.0.dim],
    work = self.0.rows * self.0.blocks * self.0.heads * self.0.dim,
    guess = GUESS,
    accepts = score_accepts,
    emits = f32_out,
    needs = Needs::metal(THREADS, if self.0.wide { 0 } else { TILE_SMEM }),
    order = Order::PerConfig,
    source = Source::metal(SOURCE, if self.0.wide { "qs_score_w" } else { "qs_score_t" }),
    launches = score_launches,
    load = score_load,
)]
struct MetalQsaScore(Site);

fn score_accepts(k: &MetalQsaScore, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => (form.name() == "bf16") == k.0.q_bf16 && matches!(form.name(), "f32" | "bf16"),
        // Whole sequences pass the query again for slots and positions.
        2 | 3 if !k.0.ragged => true,
        1 => form.name() == if k.0.key_bytes() == 2 { "bf16" } else { "f32" },
        _ => !form.narrow(),
    }
}

fn f32_out<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn score_load(k: &MetalQsaScore, _: usize) -> Option<Load> {
    let s = &k.0;
    let seen = s.blocks.div_ceil(2).max(1);
    let keys = (s.key_bytes() * seen * s.dim) as f64;
    let (threads, key_reads) = if s.wide {
        (
            s.rows * s.blocks.div_ceil(THREADS) * THREADS,
            keys * s.rows as f64,
        )
    } else {
        let tiles = s.rows.div_ceil(32) * s.blocks.div_ceil(64);
        (tiles * THREADS, keys * s.rows.div_ceil(32) as f64)
    };
    Some(Load {
        threads,
        group: THREADS,
        trips: (s.heads * s.dim) as f64,
        reads: vec![key_reads, (4 * s.rows * s.heads * s.dim) as f64],
        written: (4 * s.rows * seen) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn score_launches(k: &MetalQsaScore, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let (kept_param, page_shift, page_mask, table) = match s.cache {
        Some((layout, context, _)) => {
            let (_, param, shift, mask) = kept_params(layout, context).expect("verified layout");
            let table = step.kept_for(layout, true).unwrap_or_else(|| step.read(0));
            (param, shift, mask, table)
        }
        None => (0, 0, 0, step.read(0)),
    };
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        table,
    ];
    args.push(step.out());
    args.push(Arg::size(s.rows_ext));
    let counts = [
        s.queries,
        s.blocks,
        s.heads,
        s.dim,
        s.compress,
        s.block_topk,
        kept_param,
        page_shift,
        page_mask,
        s.flags(),
    ];
    args.extend(counts.map(Arg::count));
    let shape = if s.wide {
        Shape::Grid {
            across: s.blocks.div_ceil(THREADS),
            down: s.rows,
            threads: THREADS,
        }
    } else {
        Shape::Grid {
            across: s.blocks.div_ceil(64),
            down: s.rows.div_ceil(32),
            threads: THREADS,
        }
    };
    vec![Launch { args, shape }]
}

/// Top blocks of each row, expanded to token ids.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "qsa_metal_select",
    sizes = [self.0.rows, self.0.blocks, self.0.block_topk],
    work = self.0.rows * self.0.blocks,
    guess = GUESS,
    accepts = select_accepts,
    emits = u32_out,
    needs = Needs::metal(THREADS, SELECT_SMEM + 8 * self.0.cap().0),
    order = Order::PerConfig,
    source = Source::metal(SOURCE, self.0.cap().1),
    launches = select_launches,
    load = select_load,
)]
struct MetalQsaSelect(Site);

fn select_accepts(k: &MetalQsaSelect, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 | 2 if !k.0.ragged => true,
        _ => !form.narrow(),
    }
}

fn u32_out<K>(_: &K, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn select_load(k: &MetalQsaSelect, _: usize) -> Option<Load> {
    let s = &k.0;
    let seen = s.blocks.div_ceil(2).max(1);
    Some(Load {
        threads: s.rows * THREADS,
        group: THREADS,
        trips: 6.0 * seen.div_ceil(THREADS) as f64,
        reads: vec![(6 * 4 * s.rows * seen) as f64],
        written: (4 * s.rows * s.picks) as f64,
        flight: 256.0,
        ..Load::default()
    })
}

fn select_launches(k: &MetalQsaSelect, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
    args.push(Arg::size(s.rows_ext));
    let counts = [
        s.queries,
        s.blocks,
        s.picks,
        s.block_topk,
        s.compress,
        usize::from(s.ragged),
    ];
    args.extend(counts.map(Arg::count));
    let shape = Shape::Grid {
        across: s.rows,
        down: 1,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}

/// The generic score draft's site, if Metal serves it.
fn site(tree: &Tree, at: T, score: &Draft) -> Option<Site> {
    let node = tree.node(at);
    let Term::Op(Op::Qsa(op)) = node.term else {
        return None;
    };
    let (q, k) = (node.args[0], node.args[1]);
    let &[seqs, most, dim] = &tree.node(k).shape[..] else {
        return None;
    };
    let (rows, rows_ext, queries, heads, keys) = if op.ragged {
        let &[rows, heads, _] = &tree.node(q).shape[..] else {
            return None;
        };
        let rows_ext = tree.node(q).extents[0];
        (rows, rows_ext, 1, heads, tree.node(k).extents[1])
    } else {
        let &[_, queries, heads, _] = &tree.node(q).shape[..] else {
            return None;
        };
        let rows = seqs * queries;
        (
            rows,
            Extent::Fixed(rows),
            queries,
            heads,
            Extent::Fixed(most),
        )
    };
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
    let q_form = plain(tree.node(q).form).name();
    if !matches!(q_form, "f32" | "bf16") {
        return None;
    }
    let cache = match score.reads.get(1) {
        Some(Read::Kept(bk)) => {
            let (_, layout, context) = tree.kept_layout(*bk)?;
            // The shader maps rows as the built-in layouts do.
            let known = match layout.name() {
                "dense" | "ring" => layout.page().is_none(),
                "paged" => layout.page() == Some(64),
                "paged16" => layout.page() == Some(16),
                _ => false,
            };
            if !known {
                return None;
            }
            kept_params(layout, context)?;
            if layout.run(context) < compress || !dim.is_multiple_of(compress) {
                return None;
            }
            Some((layout, context, plain(tree.node(k).form).name() != "f32"))
        }
        Some(Read::Draft(0)) => None,
        _ => return None,
    };
    let wide_rows = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, rows)).wide_rows();
    // Wide rows read keys four channels at a time.
    let rows_of_four = cache.is_none() || (dim / compress).is_multiple_of(4);
    let quads = dim.is_multiple_of(4) && rows_of_four;
    let wide = rows <= wide_rows * seqs && quads;
    Some(Site {
        rows,
        rows_ext,
        queries,
        blocks: keys.most() / compress,
        heads,
        dim,
        compress,
        block_topk,
        picks: op.picks() as usize,
        ragged: op.ragged,
        q_bf16: q_form == "bf16",
        cache,
        wide,
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let mut drafts = tessera_attention::qsa::propose(tree, at)?;
    let fast_keys = keys_draft(tree, at, &drafts[0]);
    if drafts.len() != 4 {
        let fast = fast_keys?;
        drafts[0] = fast;
        return Some(drafts);
    }
    let s = site(tree, at, &drafts[1])?;
    let score_reads = drafts[1].reads.clone();
    let positions = match drafts[3].reads.get(1) {
        Some(&Read::Node(p)) => p,
        _ => return None,
    };
    let slots = match score_reads.get(2) {
        Some(&Read::Node(sl)) => sl,
        _ => return None,
    };
    drafts.truncate(1);
    if let Some(fast) = fast_keys {
        drafts[0] = fast;
    }
    drafts.push(Draft::new(MetalQsaScore(s), score_reads, s.rows * s.blocks));
    drafts.push(Draft::new(
        MetalQsaSelect(s),
        [Read::Draft(1), Read::Node(slots), Read::Node(positions)],
        s.rows * s.picks,
    ));
    Some(drafts)
}

tessera_lower::rule!(
    "qsa_metal",
    propose,
    lacks = tessera_lower::Backend::Metal.others()
);
