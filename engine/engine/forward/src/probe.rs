//! Lowers an engine's graph under another recipe, without its runner.

use crate::add_frame_dim;
use crate::recipe::ring_chunk;
use crate::variants::{Buckets, Variant, Variants, buckets, graph_row_cap, pick_graph};
use serde::Deserialize;
use tessera_engine_hooks::{DraftProbe, Error, Row, context_bucket, resolve_engine};
use tessera_graph::DimName::{self, Context, EditWords, Picks, Rows, Segments, Seqs};
use tessera_graph::{Graph, Role};
use tessera_lower::{Cache, Device, Plan, Recipe, Report, Slot, Step, Wants};
use tessera_run::Held;

/// Single-row probe launch used when lowering a plan.
pub const FIRST: [Row; 1] = [Row {
    slot: 0,
    token: 0,
    position: 0,
}];

/// Sizes and padded counts for `rows` returning `picks`.
pub fn launch_of(
    rows: &[Row],
    picks: &[u32],
    slots: usize,
    max_context: usize,
    buckets: Buckets,
) -> (Vec<(DimName, u64)>, [usize; 2]) {
    let furthest = rows.iter().map(|r| r.position).max().unwrap_or(0);
    let mut seen: Vec<u32> = rows.iter().map(|r| r.slot).collect();
    seen.sort_unstable();
    seen.dedup();
    let filled = buckets.fill(rows.len(), picks.len());
    let in_slots = slots > 0 && picks.len() <= slots;
    // Collapse multi-slot prefill tail picks to power-of-two buckets.
    let raw_picks = if in_slots && picks.len() < rows.len() && picks.len() >= 2 {
        picks.len().next_power_of_two().max(4)
    } else {
        picks.len()
    };
    let bucket = buckets.rows(raw_picks).min(filled);
    // Keep padded picks within `slots` when inputs fit.
    let wanted = if in_slots { bucket.min(slots) } else { bucket };
    let sizes = vec![
        (Seqs, slots as u64),
        (Rows, filled as u64),
        (Context, context_bucket(furthest as usize + 1, max_context)),
        (Segments, seen.len() as u64),
        (Picks, wanted as u64),
        // No edit words, until a launch packs edits.
        (EditWords, 0),
    ];
    (sizes, [filled, wanted])
}

/// The launch a report lowers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Launch {
    /// One decode step of this many rows over the slots.
    Decode(usize),
    /// One prompt's prefill step of this many rows.
    Prefill(usize),
}

/// Rows and picks that stand for a launch of `rows`.
fn sample(rows: usize, prefill: bool, slots: usize, context: usize) -> (Vec<Row>, Vec<u32>) {
    let at = if prefill { rows } else { 1 };
    sample_at(rows, prefill, slots, context, at)
}

/// Rows and picks for `rows` reaching `at_context`.
pub fn sample_at(
    rows: usize,
    prefill: bool,
    slots: usize,
    max_context: usize,
    at_context: usize,
) -> (Vec<Row>, Vec<u32>) {
    let rows = match prefill {
        true => rows.clamp(1, max_context),
        false => rows.max(1),
    };
    let last = max_context.saturating_sub(1);
    let end = at_context.clamp(1, max_context);
    let base = match prefill {
        true => end.saturating_sub(rows),
        false => end.saturating_sub(1).saturating_sub((rows - 1) / slots),
    };
    let mut sample = Vec::with_capacity(rows);
    for i in 0..rows {
        sample.push(match prefill {
            true => Row {
                slot: 0,
                token: 0,
                position: (base + i).min(last) as u32,
            },
            false => Row {
                slot: (i % slots) as u32,
                token: 0,
                position: (base + i / slots).min(last) as u32,
            },
        });
    }
    let picks = match prefill {
        true => vec![rows as u32 - 1],
        false => (0..rows as u32).collect(),
    };
    (sample, picks)
}

/// Rows and picks for `rows` split across `segs` slots.
pub fn sample_segmented(rows: usize, segs: usize, max_context: usize) -> (Vec<Row>, Vec<u32>) {
    let last = max_context.saturating_sub(1);
    let mut sample = Vec::with_capacity(rows);
    let mut seg_ends = Vec::with_capacity(segs);
    for s in 0..segs {
        let start = s * rows / segs;
        let stop = (s + 1) * rows / segs;
        for j in start..stop {
            sample.push(Row {
                slot: s as u32,
                token: 0,
                position: (j - start).min(last) as u32,
            });
        }
        seg_ends.push((stop - 1) as u32);
    }
    (sample, seg_ends)
}

/// The engine fields that lowering reads.
pub struct Lowering<'a> {
    pub graphs: Variants<'a>,
    pub full: usize,
    pub taps: bool,
    pub slots: usize,
    pub context: usize,
    pub device: &'a Device,
}

impl Lowering<'_> {
    /// Lowers `launch` through `plans` for a report.
    pub fn explain(&self, plans: &mut Cache, launch: Launch) -> Result<Lowered, Error> {
        let (rows, prefill) = match launch {
            Launch::Decode(rows) => (rows, false),
            Launch::Prefill(rows) => (rows, true),
        };
        let (sample, picks) = sample(rows, prefill, self.slots, self.context);
        let (base, ..) = self.graphs;
        let cap = graph_row_cap(
            base,
            self.slots,
            self.context,
            ring_chunk(base, &self.device.knobs),
        );
        let bctx = buckets(self.device, cap);
        let (mut sizes, [filled, _]) = launch_of(&sample, &picks, self.slots, self.context, bctx);
        add_frame_dim(base, &mut sizes);
        let wants = match self.taps {
            true => Wants::roles(base, self.full, &[Role::Tokens, Role::Taps]),
            false => Wants::role(base, self.full, Role::Tokens),
        };
        let upto = &[Context, Segments];
        let device = self.device;
        let graph = pick_graph(self.graphs, device, true, filled, &mut sizes);
        let mut report = plans.explain(graph, self.full, wants, &sizes, upto, device)?;
        let plan = plans.wanting(graph, self.full, wants, &sizes, upto, device)?;
        report.label = format!("{}rows={filled}", if prefill { "prefill " } else { "" });
        let (_, owned, split, split_owned) = self.graphs;
        let is = |v: &Variant| v.as_ref().is_some_and(|(g, _)| std::ptr::eq(g, graph));
        let picked = match (is(owned), is(split), is(split_owned)) {
            (true, ..) => Picked::Owned,
            (_, true, _) => Picked::Split,
            (.., true) => Picked::SplitOwned,
            _ => Picked::Base,
        };
        Ok(Lowered {
            report,
            plan: plan.0.clone(),
            picked,
        })
    }
}

/// One launch lowered for a report.
pub struct Lowered {
    pub report: Report,
    pub plan: Plan,
    pub picked: Picked,
}

/// The graph a lowered plan's nodes belong to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Picked {
    Base,
    Owned,
    Split,
    SplitOwned,
}

/// An engine's graphs and device, held apart from its runner.
pub struct Probe {
    graph: Graph,
    owned: Variant,
    split: Variant,
    split_owned: Variant,
    full: usize,
    taps: bool,
    slots: usize,
    context: usize,
    pub cost: Device,
    name: String,
    /// Bytes the device reports, or zero when unknown.
    memory: u64,
    /// Drafter `(wants, block)` when probing a drafter.
    draft: Option<(Wants, usize)>,
}

impl Probe {
    /// An engine's graphs and device, to lower elsewhere.
    pub fn new(
        (graph, owned, split, split_owned): (Graph, Variant, Variant, Variant),
        (full, taps): (usize, bool),
        (slots, context): (usize, usize),
        cost: Device,
        (name, memory): (String, u64),
    ) -> Self {
        Self {
            graph,
            owned,
            split,
            split_owned,
            full,
            taps,
            slots,
            context,
            cost,
            name,
            memory,
            draft: None,
        }
    }

    /// A drafter's graph and device, to lower elsewhere.
    pub fn for_draft(p: DraftProbe<'_>) -> Self {
        Self {
            graph: p.graph.clone(),
            owned: None,
            split: None,
            split_owned: None,
            full: 0,
            taps: false,
            slots: p.slots,
            context: p.context,
            cost: p.cost.clone(),
            name: p.name,
            memory: p.cost.platform.host_memory,
            draft: Some((p.wants, p.block.max(1))),
        }
    }

    /// Draft block size when probing a drafter.
    pub fn draft_block(&self) -> Option<usize> {
        self.draft.map(|(_, block)| block)
    }

    /// Lowers `launch` as `recipe` would, on this device.
    pub fn explain(&self, recipe: &Recipe, launch: Launch) -> Result<Lowered, Error> {
        if let Some((wants, block)) = self.draft {
            return self.explain_draft(recipe, launch, wants, block);
        }
        let (mut sizes, _) = launch_of(&FIRST, &[0], self.slots, self.context, Buckets::PLAIN);
        add_frame_dim(&self.graph, &mut sizes);
        let device = self.cost.clone().with(recipe);
        let device = resolve_engine(&device, &self.graph, self.full, &sizes)?;
        let view = Lowering {
            graphs: (&self.graph, &self.owned, &self.split, &self.split_owned),
            full: self.full,
            taps: self.taps,
            slots: self.slots,
            context: self.context,
            device: &device,
        };
        view.explain(&mut Cache::default(), launch)
    }

    fn explain_draft(
        &self,
        recipe: &Recipe,
        launch: Launch,
        wants: Wants,
        block: usize,
    ) -> Result<Lowered, Error> {
        let (rows, prefill) = match launch {
            Launch::Decode(r) => (r, false),
            Launch::Prefill(r) => (r, true),
        };
        let max_rows = self.context.max(self.slots.saturating_mul(block));
        let filled = rows.max(block).min(max_rows.max(block));
        let c = context_bucket(filled.saturating_add(block), self.context);
        let mut sizes = vec![
            (Seqs, self.slots as u64),
            (Rows, filled as u64),
            (Context, c),
            (Segments, 1),
        ];
        if self.graph.dims.iter().any(|d| d.name == Picks) {
            sizes.push((Picks, 1));
        }
        let device = self.cost.clone().with(recipe);
        let device = resolve_engine(&device, &self.graph, 0, &sizes)?;
        let upto = &[Context, Segments];
        let mut plans = Cache::default();
        let mut report = plans.explain(&self.graph, 0, wants, &sizes, upto, &device)?;
        let plan = plans.wanting(&self.graph, 0, wants, &sizes, upto, &device)?;
        report.label = format!("{}rows={filled}", if prefill { "prefill " } else { "" });
        Ok(Lowered {
            report,
            plan: plan.0.clone(),
            picked: Picked::Base,
        })
    }

    /// The device's name.
    pub fn device(&self) -> &str {
        &self.name
    }

    /// The backend and architecture names, such as `cuda`, `sm_121`.
    pub fn chip(&self) -> (&str, &str) {
        let platform = &self.cost.platform;
        (&platform.backend, &platform.arch)
    }

    /// Bytes the device reports, or zero when unknown.
    pub fn memory(&self) -> u64 {
        self.memory
    }

    /// The graph lowering reads, before any row split.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// The graph `lowered`'s plan nodes belong to.
    pub fn graph_of(&self, lowered: &Lowered) -> &Graph {
        let variant = match lowered.picked {
            Picked::Base => &None,
            Picked::Owned => &self.owned,
            Picked::Split => &self.split,
            Picked::SplitOwned => &self.split_owned,
        };
        variant.as_ref().map_or(&self.graph, |(g, _)| g)
    }
}

/// True when every buffer touched by `steps` is queue-safe.
pub fn can_queue_commit(steps: &[Step], held: &Held) -> bool {
    !steps.iter().any(|s| {
        s.kernel.crosses()
            || s.reads
                .iter()
                .chain(std::iter::once(&s.write))
                .chain(s.also.iter())
                .chain(s.table.iter())
                .chain(s.index_table.iter())
                .any(|&slot| !held.get(slot).backing().queue_safe())
    })
}

/// Checks tap slot size and device f32 fit.
pub fn tap_fits(slot: Slot, rows: usize, width: usize) -> Result<(usize, bool), Error> {
    let need = rows.checked_mul(width).ok_or(Error::Rows)?;
    let bytes = need.checked_mul(4).ok_or(Error::Rows)?;
    (slot.len >= need)
        .then_some((need, slot.form.name() == "f32" && slot.bytes() >= bytes))
        .ok_or(Error::Rows)
}
