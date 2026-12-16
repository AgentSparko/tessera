//! Native Metal grouped-query attention over listed keys.

use crate::attn_metal::MetalAttnCombine;
use crate::indexer_metal::{k_fmt_idx, kept_params, plain_fmt};
use tessera_attention::listed;
use tessera_codegen::kept::Layout;
use tessera_graph::{Op, Order};
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, Extent, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term, Tree,
};

tessera_kernel_registry::knob_table! {
    kernel "listed_metal";
    splits, knob 1..=65_535, unset;
    split_goal, knob 1..=4_294_967_295, dynamic;
}

const THREADS: usize = 256;
/// Most groups on a grid's second axis.
const GRID_DOWN: usize = 65_535;
/// Keys per tile, `LM_BK` in listed_metal.metal.
const TILE: usize = 8;
/// Query heads per threadgroup: one 8x8 matrix row each.
const GROUP: usize = 8;
const SOURCE: &str = concat!(
    include_str!("kv.metal"),
    include_str!("mla_metal.metal"),
    include_str!("listed_metal.metal")
);
/// Low default guess so Metal prefers native listed attention.
const GUESS: f64 = 1.0e-12;

const KV_FORMS: [&str; 4] = ["f32", "bf16", "f16", "fp8"];
const ENTRIES: [(usize, [&str; 4]); 4] = [
    (64, ["lm_64_f32", "lm_64_bf16", "lm_64_f16", "lm_64_fp8"]),
    (
        128,
        ["lm_128_f32", "lm_128_bf16", "lm_128_f16", "lm_128_fp8"],
    ),
    (
        192,
        ["lm_192_f32", "lm_192_bf16", "lm_192_f16", "lm_192_fp8"],
    ),
    (
        256,
        ["lm_256_f32", "lm_256_bf16", "lm_256_f16", "lm_256_fp8"],
    ),
];

fn entry(width: usize, kv_form: &dyn Stored) -> Option<&'static str> {
    let fi = KV_FORMS.iter().position(|f| *f == kv_form.name())?;
    Some(ENTRIES.iter().find(|(w, _)| *w == width)?.1[fi])
}

/// Bytes of `LmSmem<width>` in listed_metal.metal.
fn smem(width: usize) -> usize {
    let floats = 2 * TILE * (width + 4) + GROUP * GROUP * TILE + GROUP * TILE + 3 * GROUP;
    (4 * (floats + TILE + 1)).next_multiple_of(16)
}

#[derive(Clone, Copy, Debug)]
struct Spec {
    rows: usize,
    /// Live rows, read at launch.
    rows_ext: Extent,
    keys: Extent,
    context: usize,
    heads: usize,
    kv_heads: usize,
    width: usize,
    picks: usize,
    scale: f32,
    window: (usize, usize),
    splits: usize,
    kept: &'static dyn Layout,
    /// K and V append through the index pool's page table.
    index_pool: bool,
    q_form: &'static dyn Stored,
    kv_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
    entry: &'static str,
}

impl Spec {
    fn groups(&self) -> usize {
        self.rows * self.kv_heads * (self.heads / self.kv_heads).div_ceil(GROUP)
    }

    /// Picks a list walks, repeats included.
    fn seen(&self) -> usize {
        self.picks.max(1)
    }

    /// Partials are f32. One split writes the output form.
    fn written(&self) -> &'static dyn Stored {
        if self.splits > 1 {
            F32_FORM
        } else {
            self.out_form
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "listed_metal",
    source = Source::metal(SOURCE, self.0.entry),
    launches = listed_launches,
    load = listed_load,
    order = Order::PerConfig,
    needs = Needs { tile: true, msl_bfloat: true, ..Needs::metal(THREADS, smem(self.0.width)) },
    accepts = [self.0.q_form, self.0.kv_form, self.0.kv_form]
        .get(input)
        .map_or(!form.narrow(), |w| form.name() == w.name()),
    emits = form.name() == self.0.written().name(),
    guess = GUESS,
    work = self.0.seen() * self.0.rows * self.0.heads * self.0.width,
    sizes = [self.0.rows, self.0.heads, self.0.kv_heads, self.0.width, self.0.keys.most(), self.0.picks, self.0.splits],
)]
struct MetalListed(Spec);

fn listed_load(k: &MetalListed, _: usize) -> Option<Load> {
    let (s, lists) = (&k.0, k.0.rows * k.0.heads);
    let parts = if s.splits > 1 {
        s.splits * (s.width + 2)
    } else {
        s.width
    };
    let tile_flops = 4 * GROUP * TILE * s.width;
    let tile_floats = 2 * TILE * s.width + (THREADS / 32) * GROUP * TILE;
    Some(Load {
        reads: vec![
            2.0 * s.kv_form.bytes(s.groups() * s.seen() * s.width) as f64,
            s.q_form.bytes(lists * s.width * s.splits) as f64,
        ],
        written: s.written().bytes(lists * parts) as f64,
        threads: s.groups() * s.splits * THREADS,
        trips: s.seen().div_ceil(TILE * s.splits) as f64,
        trip: Ops {
            tile_flops: tile_flops as f64 / THREADS as f64,
            shared: tile_floats as f64 / THREADS as f64,
            ..Ops::default()
        },
        group: THREADS,
        group_bytes: smem(s.width) as f64,
        flight: 512.0,
    })
}

fn listed_launches(k: &MetalListed, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let (kept_mode, kept_param, page_shift, page_mask) =
        kept_params(s.kept, s.context).expect("verified layout");
    let page_table = step
        .kept_for(s.kept, s.index_pool)
        .unwrap_or_else(|| step.read(3));
    let q_fmt = plain_fmt(s.q_form).expect("verified q_form");
    let out_fmt = if s.splits == 1 {
        plain_fmt(s.out_form).expect("verified out_form")
    } else {
        0
    };
    let flags = kept_mode | (1 << 2) | (q_fmt << 4) | (out_fmt << 6);
    let mut args: Vec<Arg> = (0..6).map(|i| step.read(i)).collect();
    args.extend([
        page_table,
        step.out(),
        Arg::value(&s.scale),
        Arg::size(s.rows_ext),
        Arg::size(s.keys),
    ]);
    let [before, after] = [s.window.0, s.window.1].map(|w| w.min(u32::MAX as usize));
    let counts = [
        s.heads, s.kv_heads, s.picks, before, after, s.splits, kept_param, page_shift, page_mask,
        flags,
    ];
    args.extend(counts.map(Arg::count));
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: s.groups(),
            down: s.splits,
            threads: THREADS,
        },
    }]
}

fn split_keys(tree: &Tree, rows: usize, groups: usize, seen: usize) -> usize {
    let tune = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    // Splits take the grid's short axis.
    let tiles = seen.div_ceil(TILE);
    if let Some(s) = tune.splits() {
        return s.clamp(1, tiles.min(GRID_DOWN));
    }
    // Eight tiles a split keep the combine cheap.
    let goal = tune.split_goal(|| 512);
    let splits = goal
        .div_ceil(groups.max(1))
        .clamp(1, (tiles / 8).clamp(1, GRID_DOWN));
    // Even shares give every split some tiles.
    tiles.div_ceil(tiles.div_ceil(splits))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (s, [q, k, v, ids, slots, positions, ..]) = listed::site(tree, at)?;
    let Term::Op(Op::Attend(a)) = &tree.node(at).term else {
        return None;
    };
    let ok_heads = s.heads > 0 && s.kv_heads > 0 && s.heads.is_multiple_of(s.kv_heads);
    if !s.ragged
        || !s.from_list
        || s.sink_mode != 0
        || s.rel_win != 0
        || a.slot_bias
        || a.packed()
        || !ok_heads
        || s.width == 0
        || s.v_form.name() != s.k_form.name()
        || s.picks > u32::MAX as usize - (TILE - 1)
    {
        return None;
    }
    let fixed = |t: T, n: usize| {
        let e = &tree.node(t).extents;
        e[e.len().saturating_sub(n)..].iter().all(|x| !x.runtime())
    };
    if !(fixed(q, 2) && fixed(k, 2) && fixed(v, 2) && fixed(ids, 1)) {
        return None;
    }
    let sparse = |t: T| match tree.node(t).term {
        Term::Op(Op::Append(i)) => Some(tree.is_sparse_kept(i)),
        _ => None,
    };
    let (Some(k_sparse), Some(v_sparse)) = (sparse(k), sparse(v)) else {
        return None;
    };
    if k_sparse != v_sparse {
        return None;
    }
    plain_fmt(s.q_form)?;
    plain_fmt(s.out_form)?;
    k_fmt_idx(s.k_form)?;
    kept_params(s.kept, s.context)?;
    let mut spec = Spec {
        rows: s.len / (s.heads * s.width),
        rows_ext: tree.node(q).extents[0],
        keys: s.keys,
        context: s.context,
        heads: s.heads,
        kv_heads: s.kv_heads,
        width: s.width,
        picks: s.picks,
        scale: s.scale,
        window: s.window,
        splits: 1,
        kept: s.kept,
        index_pool: !k_sparse,
        q_form: s.q_form,
        kv_form: s.k_form,
        out_form: s.out_form,
        entry: entry(s.width, s.k_form)?,
    };
    if s.out_form.name() == F32_FORM.name() {
        spec.splits = split_keys(tree, spec.rows, spec.groups(), spec.seen());
    }
    let reads = [q, k, v, ids, slots, positions];
    if spec.splits == 1 {
        return Some(vec![Draft::new(MetalListed(spec), reads, s.len)]);
    }
    let lists = spec.rows * s.heads;
    let reduce = MetalAttnCombine {
        lists,
        splits: spec.splits,
        width: s.width,
    };
    Some(vec![
        Draft::new(
            MetalListed(spec),
            reads,
            lists * spec.splits * (s.width + 2),
        ),
        Draft::new(reduce, [Read::Draft(0)], s.len),
    ])
}

tessera_lower::rule!(
    "listed_metal",
    propose,
    lacks = tessera_lower::Backend::Metal.others()
);
