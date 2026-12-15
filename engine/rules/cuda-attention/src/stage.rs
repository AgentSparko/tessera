//! Transient VRAM staging of host-tier MLA KV rows.

use super::{LOCAL, MLA_WIDTH, RING_SHIFT};
use tessera_device::{Backend, needs};
use tessera_graph::{Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::{self, Layout};
use tessera_lower::{
    Arg, ByBackend, Extent, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree,
};

pub struct KeptSpan {
    pub rows: usize,
    pub queries: usize,
    pub heads: usize,
    pub keys: Extent,
    pub context: usize,
    pub kept: &'static dyn Layout,
    pub slots: T,
    pub positions: T,
}

pub fn parse_span(
    tree: &Tree,
    ragged: bool,
    args: &[T],
    seqs: usize,
    most: usize,
    width: Option<usize>,
    has_v: bool,
) -> Option<KeptSpan> {
    let (q, k) = (args[0], args[1]);
    if ragged {
        let &[rows, heads, w] = &tree.node(q).shape[..] else {
            return None;
        };
        if width.is_some_and(|want| w != want) {
            return None;
        }
        let (context, kept) = if has_v {
            kept_context(tree, k, args[2], most)?
        } else if let Term::Op(Op::Append(ki)) = &tree.node(k).term {
            let (_, layout, ctx) = tree.kept_layout(*ki)?;
            kept_stride(layout, ctx)?
        } else {
            (most, kept::DENSE)
        };
        return Some(KeptSpan {
            rows,
            queries: 1,
            heads,
            keys: tree.node(k).extents[1],
            context,
            kept,
            slots: args[3],
            positions: args[4],
        });
    }
    let &[_, queries, heads, w] = &tree.node(q).shape[..] else {
        return None;
    };
    if width.is_some_and(|want| w != want) {
        return None;
    }
    let ext = tree.node(k).extents[1];
    if ext.runtime() || tree.kept.run(ext.most()) < ext.most() {
        return None;
    }
    Some(KeptSpan {
        rows: seqs * queries,
        queries,
        heads,
        keys: Extent::Fixed(most),
        context: most,
        kept: kept::DENSE,
        slots: q,
        positions: q,
    })
}

pub fn page_shift(kept: &'static dyn Layout) -> usize {
    if kept.name() == "ring" {
        RING_SHIFT
    } else {
        kept.page().map_or(0, |p| p.trailing_zeros() as usize)
    }
}

/// Requires plain query and output, and matching key and value.
pub fn io_forms(rule: &str, [q, y, k, v]: [&dyn Stored; 4]) -> Result<(), String> {
    if !super::plain_io(q) || !super::plain_io(y) {
        return Err(format!("{rule} query and output require f32 or bf16"));
    }
    if k.name() != v.name() {
        return Err(format!(
            "key form {} and value form {} differ",
            k.name(),
            v.name()
        ));
    }
    Ok(())
}

pub(super) fn kept_stride(
    kept: &'static dyn Layout,
    context: usize,
) -> Option<(usize, &'static dyn Layout)> {
    if kept.name() == "dense" || kept.name() == "ring" {
        return Some((context, kept));
    }
    let page = kept.page()?;
    Some((context.div_ceil(page), kept))
}

pub(super) fn kept_context(
    tree: &Tree,
    k: T,
    v: T,
    most: usize,
) -> Option<(usize, &'static dyn Layout)> {
    match (&tree.node(k).term, &tree.node(v).term) {
        (Term::Op(Op::Append(ki)), Term::Op(Op::Append(vi))) => {
            let (_, layout, ctx) = tree.kept_layout(*ki)?;
            let (_, vlayout, vctx) = tree.kept_layout(*vi)?;
            if vlayout != layout || vctx != ctx {
                return None;
            }
            kept_stride(layout, ctx)
        }
        (Term::Op(Op::Append(_)), _) | (_, Term::Op(Op::Append(_))) => None,
        _ => Some((most, kept::DENSE)),
    }
}

pub(super) const STAGE_KERNEL: &str = include_str!("stage.cu");
pub(super) const STAGE_ENTRY: &str = "tessera_mla_stage";
const STAGE_THREADS: usize = 256;
const STAGE_HDR: usize = 4;
const STAGE_MIN_CAP: usize = 256;

tessera_device::device_module!(pub(super) stage_text = Cuda("stage.cu", STAGE_KERNEL, LOCAL));

fn stage_source(k: &StageHost) -> Source {
    let def = k.min_blocks.map(|v| ("MLA_STAGE_MIN_BLOCKS", v as usize));
    let text = tessera_device::cuda_prefixed(stage_text(), def);
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry: STAGE_ENTRY,
    }
}

/// Power-of-two staging slot count within `budget_bytes`.
pub(super) fn stage_cap(rows: usize, picks: usize, row_bytes: usize, budget_bytes: usize) -> usize {
    let max_slots = budget_bytes / row_bytes.max(1);
    if max_slots < STAGE_MIN_CAP {
        return 0;
    }
    let budget_pow2 = 1usize << (usize::BITS - 1 - max_slots.leading_zeros());
    let want = rows
        .saturating_mul(picks)
        .next_power_of_two()
        .max(STAGE_MIN_CAP);
    want.min(budget_pow2)
}

/// Deduplicates and copies host KV rows into VRAM scratch.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_mla_stage",
    sizes = [self.rows, self.picks, self.cap, self.row_bytes],
    work = self.rows * self.picks,
    accepts = stage_accepts,
    emits = stage_emits,
    needs = stage_needs(),
    order = Order::PerConfig,
    source = stage_source(self),
    launches = stage_launches,
    load = stage_load,
    load_key = tessera_lower::load_key((self.rows, self.picks, self.cap, self.row_bytes, self.context, self.kept.name(), self.min_blocks)),
    unproven,
)]
pub(super) struct StageHost {
    pub(super) rows: usize,
    pub(super) keys: Extent,
    pub(super) context: usize,
    pub(super) kept: &'static dyn Layout,
    pub(super) picks: usize,
    pub(super) window: (usize, usize),
    pub(super) cap: usize,
    pub(super) row_bytes: usize,
    pub(super) ids_off: usize,
    pub(super) kv_off: usize,
    pub(super) kv_form: &'static dyn Stored,
    pub(super) min_blocks: Option<u32>,
}

impl StageHost {
    /// Builds a staging kernel when knobs and layout enable it.
    #[allow(clippy::too_many_arguments, reason = "matches attention site fields")]
    pub(super) fn plan(
        tune: super::tune::AttendTune<'_>,
        rows: usize,
        keys: Extent,
        context: usize,
        kept: &'static dyn Layout,
        picks: usize,
        window: (usize, usize),
        kv_form: &'static dyn Stored,
    ) -> Option<(Self, usize)> {
        kept.page()?;
        let min_rows = tune.host_stage_min_rows();
        if min_rows == 0 || rows < min_rows || picks == 0 {
            return None;
        }
        let row_bytes = kv_form.bytes(MLA_WIDTH);
        if row_bytes == 0 || !row_bytes.is_multiple_of(16) {
            return None;
        }
        let budget_mb = tune.host_stage_mb();
        let cap = stage_cap(rows, picks, row_bytes, budget_mb << 20);
        if cap == 0 {
            return None;
        }
        let ids_off = STAGE_HDR + 2 * cap;
        let ids_words = rows.checked_mul(picks)?.next_multiple_of(4);
        let kv_off = ids_off.checked_add(ids_words)?;
        let total_words = kv_off.checked_add(cap.checked_mul(row_bytes / 4)?)?;
        let kernel = Self {
            rows,
            keys,
            context,
            kept,
            picks,
            window,
            cap,
            row_bytes,
            ids_off,
            kv_off,
            kv_form,
            min_blocks: tune.host_stage_min_blocks().map(|v| v as u32),
        };
        Some((kernel, total_words))
    }
}

fn stage_accepts(k: &StageHost, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == k.kv_form.name(),
        _ => form.name() == "u32",
    }
}

fn stage_emits(_: &StageHost, form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "u32")
}

fn stage_needs() -> Needs {
    needs(Backend::Cuda, 0, STAGE_THREADS)
}

fn stage_load(k: &StageHost, _: usize) -> Option<Load> {
    let ids_bytes = (4 * k.rows * k.picks) as f64;
    let blocks = k.rows * k.picks.div_ceil(STAGE_THREADS).clamp(1, 32);
    Some(Load {
        threads: blocks * STAGE_THREADS,
        group: STAGE_THREADS,
        trips: k.picks.div_ceil(STAGE_THREADS * 32).max(1) as f64,
        reads: vec![ids_bytes],
        written: ids_bytes,
        flight: 512.0,
        ..Load::default()
    })
}

fn stage_args(k: &StageHost, step: &Step, phase: usize) -> Vec<Arg> {
    let shift = page_shift(k.kept);
    let table = step.kept_for(k.kept, false).expect("paged table");
    vec![
        Arg::KeptHost(step.reads[0]),
        step.read(1),
        step.read(2),
        step.read(3),
        table,
        step.out(),
        Arg::count(phase),
        Arg::count(k.rows),
        Arg::size(k.keys),
        Arg::count(k.context),
        Arg::count(k.picks),
        Arg::count(k.window.0),
        Arg::count(k.window.1),
        Arg::count(shift),
        Arg::count(k.cap),
        Arg::count(k.row_bytes),
        Arg::count(k.ids_off),
        Arg::count(k.kv_off),
    ]
}

fn stage_launches(k: &StageHost, step: &Step) -> Vec<Launch> {
    let clear = Shape::Grid {
        across: (k.cap >> 2).div_ceil(STAGE_THREADS).clamp(1, 1024),
        down: 1,
        threads: STAGE_THREADS,
    };
    let map = Shape::Grid {
        across: k.picks.div_ceil(STAGE_THREADS).clamp(1, 32),
        down: k.rows,
        threads: STAGE_THREADS,
    };
    let copy = Shape::Grid {
        across: k.cap.div_ceil(8).clamp(1, 2048),
        down: 1,
        threads: STAGE_THREADS,
    };
    vec![
        Launch {
            args: stage_args(k, step, 0),
            shape: clear,
        },
        Launch {
            args: stage_args(k, step, 1),
            shape: map,
        },
        Launch {
            args: stage_args(k, step, 2),
            shape: copy,
        },
    ]
}
