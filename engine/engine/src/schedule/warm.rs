//! Builds the kernels of every warm plan at once.

use crate::{Engine, Error, launch_of};
use std::ops::Range;
use std::sync::Arc;
use tessera_engine_forward::probe::sample_segmented;
use tessera_engine_hooks::EXACT_TAIL_SPLIT;
use tessera_graph::DimName::{self, Context, Segments};
use tessera_lower::{Plan, Wants};
use tessera_run::{PlanSpec, wanting_batch};

/// One plan request collected for parallel warm lowering.
pub(super) struct WarmEntry {
    pub sizes: Vec<(DimName, u64)>,
    pub filled: usize,
    pub wants: Wants,
    pub peek: bool,
}

/// Deferred prefill head-vs-headless step count check.
pub(super) struct HeadCheck {
    pub wants_idx: usize,
    pub headless_idx: usize,
    pub key: (usize, usize, usize, Wants, Wants, u64),
}

/// Maximum plans lowered per parallel prebuild chunk.
const PREBUILD_BATCH: usize = 32;

impl Engine {
    /// Max decode verify rows per slot warmed for sub-slot batches.
    pub(super) fn warm_per_slot(&self) -> usize {
        let knob = self.knob_reader();
        let suf_max = if knob("spec", "suffix_min").unwrap_or(4) > 0 {
            knob("spec", "suffix_max").unwrap_or(15)
        } else {
            0
        };
        suf_max.max(15).saturating_add(1).min(self.context.max(16))
    }

    /// Context checkpoints to warm for a `(rows, prefill, context)` bucket.
    pub(crate) fn warm_contexts(&self, rows: usize, prefill: bool, context: usize) -> Vec<usize> {
        let mut out = vec![context];
        let period = usize::from(self.recurrent) * self.zigzag_ratio;
        let chunk_b = prefill && rows == self.chunk(self.prefill_chunk);
        let yoco_b = self.yoco_tail > 0 && rows == self.launch_bucket(self.yoco_tail);
        let tail_b = rows == tessera_engine_hooks::EXACT_TAIL_SPLIT;
        let period_b = !prefill && period > 1 && rows == period;
        let expand = if prefill {
            (rows >= 1024 || chunk_b || yoco_b || tail_b) && context <= rows
        } else {
            context <= 2048
        };
        if expand {
            let cur =
                context.max(tessera_engine_hooks::context_bucket(context, self.context) as usize);
            let full = if prefill {
                rows >= 4096 || chunk_b || yoco_b || tail_b
            } else {
                rows == 1 || period_b
            };
            if full {
                let mut deep = 4096usize;
                while deep <= self.context {
                    if deep > cur && !out.contains(&deep) {
                        out.push(deep);
                    }
                    let Some(next) = deep.checked_mul(2) else {
                        break;
                    };
                    deep = next;
                }
                if self.context > cur.max(2048) && !out.contains(&self.context) {
                    out.push(self.context);
                }
            } else if prefill {
                for deep in [4096, 8192, 16384, 32768, 65536, 131072, 262144] {
                    if deep <= self.context && deep > cur && !out.contains(&deep) {
                        out.push(deep);
                    }
                }
                if self.context <= 262_144
                    && self.context > cur.max(2048)
                    && !out.contains(&self.context)
                {
                    out.push(self.context);
                }
            } else {
                for deep in [8192, 32768, 65536] {
                    if deep <= self.context && deep > cur && !out.contains(&deep) {
                        out.push(deep);
                    }
                }
            }
        }
        out
    }

    /// Builds the kernels of every `(rows, prefill, context)` at once.
    pub fn prebuild(
        &mut self,
        warms: impl IntoIterator<Item = (usize, bool, usize)>,
    ) -> Result<(), Error> {
        if let Some(steps) = self.runner.sync_cache_budget()? {
            self.plans.set_max_steps(steps);
        }
        let _trim = tessera_run::TrimGuard;
        let mut jobs = Vec::new();
        let (mut entries, mut checks, mut buckets) = (Vec::new(), Vec::new(), Vec::new());
        let mut flush = |this: &mut Self,
                         entries: &mut Vec<WarmEntry>,
                         checks: &mut Vec<HeadCheck>,
                         buckets: &mut Vec<Range<usize>>| {
            if entries.is_empty() {
                return;
            }
            let results = this.lower_warm_entries(entries);
            let mut by_headless = vec![None; entries.len()];
            for (ci, c) in checks.iter().enumerate() {
                by_headless[c.headless_idx] = Some(ci);
            }
            for range in buckets.drain(..) {
                for i in range {
                    let Ok(plan) = &results[i] else {
                        // `warm_at` reports the plans that fail to lower.
                        break;
                    };
                    if let Some(ci) = by_headless[i] {
                        let c = &checks[ci];
                        let Ok(wp) = &results[c.wants_idx] else {
                            break;
                        };
                        let pref = plan.steps.len() > wp.steps.len();
                        this.head_pref.insert(c.key, pref);
                        if pref {
                            continue;
                        }
                    }
                    this.runner.gather(plan, &mut jobs);
                }
            }
            entries.clear();
            checks.clear();
        };
        for (rows, prefill, context) in warms {
            for ctx in self.warm_contexts(rows, prefill, context) {
                if !entries.is_empty() && entries.len() >= PREBUILD_BATCH {
                    flush(self, &mut entries, &mut checks, &mut buckets);
                }
                let start = entries.len();
                self.warm_specs(rows, prefill, ctx, &mut entries, &mut checks);
                if prefill && rows > 1 {
                    self.warm_multi_prefill(rows, ctx, self.wants_full(), &mut entries);
                }
                buckets.push(start..entries.len());
            }
        }
        flush(self, &mut entries, &mut checks, &mut buckets);
        let res = self.runner.build(jobs);
        crate::trim_heap();
        Ok(res?)
    }

    /// Lowers and compiles plans for `rows` rows.
    pub fn warm(&mut self, rows: usize, prefill: bool) -> Result<(), Error> {
        let at = if prefill { rows } else { 1 };
        self.warm_at(rows, prefill, at)
    }

    /// Lowers and compiles plans for `rows` rows at `context`.
    pub fn warm_at(&mut self, rows: usize, prefill: bool, context: usize) -> Result<(), Error> {
        let _trim = tessera_run::TrimGuard;
        let res = (|| {
            let (mut entries, mut checks) = (Vec::new(), Vec::new());
            for ctx in self.warm_contexts(rows, prefill, context) {
                self.warm_specs(rows, prefill, ctx, &mut entries, &mut checks);
                if prefill && rows > 1 {
                    self.warm_multi_prefill(rows, ctx, self.wants_full(), &mut entries);
                }
            }
            let results = self.lower_warm_entries(&entries);
            let mut by_headless = vec![None; entries.len()];
            for (ci, c) in checks.iter().enumerate() {
                by_headless[c.headless_idx] = Some(ci);
            }
            let mut steps_by = vec![0usize; entries.len()];
            for (i, res) in results.into_iter().enumerate() {
                let plan = res?;
                steps_by[i] = plan.steps.len();
                if let Some(ci) = by_headless[i] {
                    let c = &checks[ci];
                    let pref = plan.steps.len() > steps_by[c.wants_idx];
                    if !pref {
                        self.runner.replan_shared(plan)?;
                    }
                    self.head_pref.insert(c.key, pref);
                    continue;
                }
                self.runner.replan_shared(plan)?;
            }
            Ok(())
        })();
        crate::trim_heap();
        res
    }

    /// Collects multi-slot batched prefill entries for `(Segments, Picks)`.
    fn warm_multi_prefill(
        &self,
        rows: usize,
        context: usize,
        wants: Wants,
        entries: &mut Vec<WarmEntry>,
    ) {
        let fold = self.fold_cap();
        let floor = EXACT_TAIL_SPLIT / 2;
        if self.slots <= 1 || rows < floor * 2 || rows > fold || context > fold {
            return;
        }
        let b = self.row_bucket_ctx();
        let max_segs = self.slots.min(rows / floor);
        let mut segs = 2usize;
        while segs <= max_segs {
            let (sample, seg_ends) = sample_segmented(rows, segs, self.context);
            let (sizes, [filled, _]) = launch_of(&sample, &seg_ends, self.slots, self.context, b);
            entries.push(WarmEntry {
                sizes,
                filled,
                wants,
                peek: false,
            });
            segs = segs.saturating_mul(2);
        }
    }

    fn lower_warm_entries(
        &mut self,
        entries: &[WarmEntry],
    ) -> Vec<Result<Arc<Plan>, tessera_lower::Error>> {
        let upto = &[Context, Segments];
        let graphs = (&self.graph, &self.owned, &self.split, &self.split_owned);
        let specs: Vec<PlanSpec<'_>> = entries
            .iter()
            .map(|e| {
                let mut sizes = e.sizes.clone();
                crate::bounded::add_frame_dim(&self.graph, &mut sizes);
                let graph =
                    crate::ranks::pick_graph(graphs, &self.device, !e.peek, e.filled, &mut sizes);
                PlanSpec {
                    graph,
                    entry: self.full,
                    wants: e.wants,
                    sizes,
                    upto,
                }
            })
            .collect();
        wanting_batch(&mut self.plans, &specs, &self.device)
    }
}
