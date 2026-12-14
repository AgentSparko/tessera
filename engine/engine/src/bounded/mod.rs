//! Thin `Engine` adapter over `tessera_engine_hooks::BoundedState`.

use crate::{Engine, Error, Head, Row, ends};
use tessera_engine_hooks::{
    BoundedKvConfig, BoundedKvPlan, BoundedStats, apply_bounded_kv, chunk_picks, global_kept_bytes,
};
pub(crate) use tessera_engine_hooks::{BoundedState, add_frame_dim};
use tessera_graph::{Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::{Recipe, Settings, Wants};
use tessera_run::open;

impl Engine {
    /// Opens an engine with bounded global KV cache rewriting.
    pub fn open_bounded(
        mut graph: Graph,
        context: usize,
        recipe: &Recipe,
        settings: &Settings,
        bounded: BoundedKvConfig,
    ) -> Result<Self, Error> {
        let plan = apply_bounded_kv(&mut graph, &bounded)?;
        let active = plan.active().then_some(plan);
        Self::placed_with(graph, context, recipe, settings, None, active, |p| {
            Ok(open(p, settings)?)
        })
    }

    /// Active bounded-KV plan, when opened via [`Engine::open_bounded`].
    pub fn bounded_plan(&self) -> Option<&BoundedKvPlan> {
        self.bounded.as_ref().map(|b| &b.plan)
    }

    pub(crate) fn bounded_c_max(&self) -> Option<usize> {
        self.bounded.as_ref().map(|b| b.plan.config.c_max())
    }

    /// Resets bounded-KV cursors, shadow pools, and bias for `slot`.
    pub fn reset_slot(&mut self, slot: u32) {
        if let Some(b) = &mut self.bounded {
            b.reset_slot(slot as usize);
        }
    }

    /// Resident bytes across owned global KV kept buffers.
    pub fn global_kv_bytes(&self) -> u64 {
        self.bounded.as_ref().map_or_else(
            || global_kept_bytes(&self.graph, self.runner.as_ref()),
            |b| b.global_bytes(self.runner.as_ref()),
        )
    }

    /// Compaction telemetry and cursors for `slot`, when active.
    pub fn bounded_stats(&self, slot: u32) -> Option<BoundedStats> {
        self.bounded
            .as_ref()?
            .stats(slot as usize, self.runner.as_ref())
    }

    /// Max rows `slot` accepts before compaction.
    pub fn bounded_chunk_cap(&self, slot: u32) -> Option<usize> {
        let cap = self.bounded.as_ref()?.chunk_cap(slot as usize)?;
        Some(if self.ring_chunk > 0 {
            cap.min(self.ring_chunk)
        } else {
            cap
        })
    }

    /// One launch of `rows`: the likeliest token after each.
    pub fn step(&mut self, rows: &[Row]) -> Result<Vec<u32>, Error> {
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        self.bounded_picks(rows, &all, 0, |e, c, l, _| e.launch(c, l, Head::Full(None)))
    }

    /// One launch: the likeliest token after each slot's last row.
    pub fn last(&mut self, rows: &[Row]) -> Result<Vec<u32>, Error> {
        let picks = ends(rows);
        self.bounded_picks(rows, &picks, 0, |e, c, l, _| {
            e.launch(c, l, Head::Full(None))
        })
    }

    /// One launch of `rows` that only appends kept state.
    pub fn fill(&mut self, rows: &[Row]) -> Result<(), Error> {
        if self.bounded.is_some() {
            self.bounded_picks(rows, &[], (), |_, _, _, _| Ok(Vec::new()))?;
            return Ok(());
        }
        self.fill_chunk(rows)
    }

    /// One launch: full logits after each slot's last row.
    pub fn last_logits(&mut self, rows: &[Row]) -> Result<(Vec<f32>, usize), Error> {
        self.logits_for(rows, &ends(rows))
    }

    /// One launch of `rows`: full F32 logits after every row.
    pub fn step_logits(&mut self, rows: &[Row]) -> Result<(Vec<f32>, usize), Error> {
        let picks: Vec<u32> = (0..rows.len() as u32).collect();
        self.logits_for(rows, &picks)
    }

    fn logits_for(&mut self, rows: &[Row], picks: &[u32]) -> Result<(Vec<f32>, usize), Error> {
        let vocab = self.vocab.ok_or(Error::Scores)?;
        let wants = Wants::role(&self.graph, self.full, Role::Logits);
        let mut out = vec![0.0f32; picks.len() * vocab];
        self.bounded_picks(rows, picks, (), |e, c, l, idx| {
            let outs = e.run(c, l, Head::Full(None), wants)?;
            let logits = e.read_floats(outs[0], l.len() * vocab)?;
            e.report();
            for (j, &k) in idx.iter().enumerate() {
                out[k * vocab..(k + 1) * vocab]
                    .copy_from_slice(&logits[j * vocab..(j + 1) * vocab]);
            }
            Ok(vec![(); l.len()])
        })?;
        Ok((out, vocab))
    }

    pub(crate) fn bounded_feed(
        &self,
        role: Role,
        filled: usize,
        order: Option<&[usize]>,
    ) -> Result<Tensor, Error> {
        let b = self.bounded.as_ref().ok_or(Error::Rows)?;
        b.feed_port(role, self.slots, filled, order)
    }

    pub(crate) fn bounded_mrope(&self, filled: usize, order: Option<&[usize]>) -> Option<Tensor> {
        self.bounded.as_ref()?.feed_mrope(filled, order)
    }

    fn fill_chunk(&mut self, chunk: &[Row]) -> Result<(), Error> {
        let tokens = Wants::role(&self.graph, self.full, Role::Tokens);
        // A whole-step kernel declines a step without the head.
        if self.prefer_head(chunk, &ends(chunk), Wants::NONE, tokens, false)? {
            let picks = ends(chunk);
            self.run(chunk, &picks, Head::Full(None), tokens)?;
        } else {
            self.run(chunk, &[], Head::Full(None), Wants::NONE)?;
        }
        self.report();
        Ok(())
    }

    /// Runs `rows`, chunking when bounded KV is active.
    pub(crate) fn bounded_picks<T: Clone>(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        default: T,
        mut pick: impl FnMut(&mut Self, &[Row], &[u32], &[usize]) -> Result<Vec<T>, Error>,
    ) -> Result<Vec<T>, Error> {
        if self.bounded.is_none() {
            let all: Vec<usize> = (0..picks.len()).collect();
            return pick(self, rows, picks, &all);
        }
        self.check_rows(rows)?;
        let (mut out, mut cur) = (vec![default; picks.len()], 0);
        while cur < rows.len() {
            let b = self.bounded.as_mut().ok_or(Error::Rows)?;
            let end = b.prepare_chunk(self.runner.as_mut(), rows, cur, self.ring_chunk)?;
            let (local, idx) = chunk_picks(picks, cur, end);
            if local.is_empty() {
                self.fill_chunk(&rows[cur..end])?;
            } else {
                for (k, val) in idx
                    .iter()
                    .copied()
                    .zip(pick(self, &rows[cur..end], &local, &idx)?)
                {
                    out[k] = val;
                }
            }
            if let Some(b) = &mut self.bounded {
                b.commit_chunk(&rows[cur..end]);
            }
            cur = end;
        }
        Ok(out)
    }
}
