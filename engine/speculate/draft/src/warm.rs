//! Startup plan warming and parallel kernel prebuild for DFlash drafters.

use crate::speculate::{Drafter, VARY};
use std::sync::Arc;
use tessera_engine_hooks::{Error, context_bucket};
use tessera_graph::DimName::{self, Context, Picks, Rows, Segments, Seqs};
use tessera_lower::module::Target;
use tessera_lower::{Plan, Wants};
use tessera_run::PlanSpec;

/// Deep context checkpoints warmed alongside the shallow bucket.
const DEEP_CONTEXTS: [usize; 3] = [8192, 32768, 65536];

/// Raw warm plan descriptor `(entry, wants, sizes)` before binding `&Graph`.
pub(crate) type WarmItem = (usize, Wants, Vec<(DimName, u64)>);

/// Unique `Context` buckets covering `base_end` plus deep checkpoints.
pub(crate) fn warm_contexts(base_end: usize, max_ctx: usize, deep: bool) -> Vec<u64> {
    let mut out = vec![context_bucket(base_end, max_ctx)];
    if deep {
        for pos in DEEP_CONTEXTS {
            if pos <= max_ctx {
                let b = context_bucket(pos, max_ctx);
                if !out.contains(&b) {
                    out.push(b);
                }
            }
        }
    }
    out
}

impl Drafter {
    /// Max tap rows per slot warmed for concurrent suffix-bypass flushes.
    pub(crate) fn warm_per_slot(&self, max_rows: usize) -> usize {
        let chip = self.core.device.platform.arch.as_str();
        let knob = |name| {
            self.core
                .device
                .knobs
                .at("spec", name, &Target { rows: 0, chip })
        };
        let suf_max = if knob("suffix_min").unwrap_or(4) > 0 {
            knob("suffix_max").unwrap_or(15)
        } else {
            0
        };
        suf_max
            .max(15)
            .saturating_add(1)
            .max(self.block)
            .min(max_rows)
    }

    /// Unique output-role masks needed for solo (`!multi`) or batched drafts.
    pub(crate) fn warm_wants(&self, multi: bool) -> Vec<Wants> {
        let mut out = Vec::with_capacity(4);
        let mut push = |w: Wants| {
            if !out.contains(&w) {
                out.push(w);
            }
        };
        push(self.draft_wants_for(false, false));
        push(self.draft_wants_for(true, false));
        if multi {
            push(self.draft_wants_for(true, true));
        } else if self.beam_enabled() {
            push(self.draft_wants_beam(true));
            push(self.draft_wants_beam(false));
        }
        out
    }

    /// Warms drafter plans across solo, batched, sampled, and deep-context buckets.
    pub fn warm(&mut self, max_prefill: usize) -> Result<(), Error> {
        if let Some(steps) = self.core.runner.sync_cache_budget()? {
            self.core.plans.set_max_steps(steps);
        }
        let _trim = tessera_run::TrimGuard;
        let (block, slots, max_ctx) = (self.block, self.core.slots, self.core.context);
        let max_rows = max_ctx.max(slots * block);
        let per_slot = self.warm_per_slot(max_rows);
        // Warm largest bucket first to allocate scratch once.
        let buckets_desc = |hi: usize| -> Vec<usize> {
            let cap = Self::tap_bucket(block, hi, max_rows);
            let (mut rows, mut r) = (vec![block], block.saturating_add(1).next_power_of_two());
            while r < cap {
                rows.push(r);
                r = r.saturating_mul(2);
            }
            if rows.last() != Some(&cap) {
                rows.push(cap);
            }
            rows.reverse();
            rows
        };
        let prefill_cap = max_prefill.clamp(block, max_rows);
        let prefill_buckets = buckets_desc(prefill_cap);
        let prefill_top = prefill_buckets.first().copied().unwrap_or(block);
        let solo_wants = self.warm_wants(false);
        let multi_wants = self.warm_wants(true);
        let mut items: Vec<WarmItem> = Vec::new();
        for j in 1..=slots {
            let decode_hi = j
                .saturating_mul(per_slot)
                .min(prefill_cap.max(j.saturating_mul(block)));
            let decode_cap = Self::tap_bucket(block, decode_hi, max_rows);
            let rows = if j == 1 {
                prefill_buckets.clone()
            } else {
                buckets_desc(decode_hi)
            };
            let wants_list = if j == 1 { &solo_wants } else { &multi_wants };
            for f in rows {
                let end = [block * 2, f.saturating_add(block)][usize::from(j == 1)];
                let deep = f <= decode_cap || (j == 1 && f == prefill_top && f >= 1024);
                let contexts = warm_contexts(end, max_ctx, deep);
                let (s, f_u, j_u) = (slots as u64, f as u64, j as u64);
                for &wants in wants_list {
                    for &c in &contexts {
                        let sz = vec![
                            (Seqs, s),
                            (Rows, f_u),
                            (Context, c),
                            (Segments, j_u),
                            (Picks, j_u),
                        ];
                        items.push((0, wants, sz));
                    }
                }
            }
        }
        self.push_ctx_pre_items(&prefill_buckets, &mut items);
        self.push_cached_warm_items(&mut items);
        self.push_overlap_warm_items(&solo_wants, &mut items);

        let graph = &self.core.graph;
        let specs: Vec<PlanSpec<'_>> = items
            .into_iter()
            .map(|(entry, wants, sz)| PlanSpec::new(graph, entry, wants, sz, &VARY))
            .collect();
        let mut built: Vec<Arc<Plan>> = Vec::with_capacity(specs.len());
        let mut jobs = Vec::new();
        for chunk in specs.chunks(16) {
            for plan in tessera_run::wanting_batch(&mut self.core.plans, chunk, &self.core.device) {
                let plan = plan?;
                self.core.runner.gather(&plan, &mut jobs);
                built.push(plan);
            }
        }
        self.core.runner.build(jobs)?;
        for plan in built {
            self.core.runner.replan_shared(plan)?;
        }
        Ok(())
    }
}
