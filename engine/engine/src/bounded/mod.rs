//! Thin `Engine` adapter over `tessera_engine_forward::BoundedState`.

use crate::ranks::BOUNDED_OPS;
use crate::{Engine, Error, Head, Place, Row, ends};
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_forward::{
    BoundedKvConfig, BoundedKvPlan, BoundedStats, apply_bounded_kv, chunk_picks, global_kept_bytes,
};
pub(crate) use tessera_engine_forward::{BoundedState, add_frame_dim};
use tessera_graph::{ErrorKind, Graph, Op, Placement, Role, TypeError, VerifyError};
use tessera_interp::Tensor;
use tessera_lower::{Recipe, Settings, Wants};
use tessera_run::open;

/// Reset word. Others rewind to that row count.
const RESET: u32 = u32::MAX;

/// Rewrites `graph` for `cfg`. None without global attention.
pub(crate) fn rewrite(
    graph: &mut Graph,
    cfg: Option<&BoundedKvConfig>,
) -> Result<Option<BoundedKvPlan>, Error> {
    let Some(cfg) = cfg else {
        return Ok(None);
    };
    let plan = apply_bounded_kv(graph, cfg)?;
    Ok(plan.active().then_some(plan))
}

/// Narrows layers to this rank's key heads.
pub(crate) fn localize(plan: &mut BoundedKvPlan, graph: &Graph, place: Option<&Place>) {
    let Some(place) = place else {
        return;
    };
    for l in &mut plan.layers {
        let Some(k) = graph.nodes.iter().find(|n| n.op == Op::Append(l.k_kept)) else {
            continue;
        };
        if let Placement::Split { groups, .. } = k.ty.placement
            && let Some((first, count)) =
                place
                    .parts
                    .split_part(l.kv_heads, groups, place.rank as usize)
        {
            l.bias_offset += first;
            l.kv_heads = count;
        }
    }
}

/// A placement error with `message`.
fn placement(message: String) -> Error {
    let error = TypeError {
        kind: ErrorKind::Placement,
        message,
    };
    Error::Graph(VerifyError { node: None, error })
}

/// Fails when `form` is not a float dtype.
fn check_float_kept(form: &str) -> Result<(), Error> {
    if tessera_graph::DType::float_named(form).is_some() {
        return Ok(());
    }
    Err(placement(format!(
        "bounded kv requires float kept cache (f32, bf16, fp8), not {form}"
    )))
}

/// Fails when `recipe` pins a non-float kept cache form.
pub(crate) fn check_recipe(recipe: &Recipe) -> Result<(), Error> {
    check_float_kept(recipe.pins.kept.name())?;
    for spot in &recipe.pins.spots {
        if let Some(form) = spot.kept {
            check_float_kept(form.name())?;
        }
    }
    Ok(())
}

impl Engine {
    /// Opens an engine with bounded global KV cache rewriting.
    pub fn open_bounded(
        mut graph: Graph,
        context: usize,
        recipe: &Recipe,
        settings: &Settings,
        bounded: BoundedKvConfig,
    ) -> Result<Self, Error> {
        let plan = rewrite(&mut graph, Some(&bounded))?;
        Self::placed_with(graph, context, recipe, settings, None, plan, |p| {
            Ok(open(p, settings)?)
        })
    }

    /// Fails when kept rows differ from planned heads.
    pub(crate) fn check_bounded_layout(&self) -> Result<(), Error> {
        let Some(b) = &self.bounded else {
            return Ok(());
        };
        let plan = self.runner.plan();
        for l in &b.plan.layers {
            for (id, dim) in [(l.k_kept, l.k_head_dim), (l.v_kept, l.v_head_dim)] {
                let Some(at) = plan.kept.iter().position(|&(k, _)| k == id) else {
                    continue;
                };
                check_float_kept(plan.kept[at].1.form.name())?;
                let width = plan.kept_info[at].width as usize;
                if width != l.kv_heads * dim {
                    let heads = l.kv_heads;
                    return Err(placement(format!(
                        "bounded kv: kept {id} is {width} wide, planned {heads} heads of {dim}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Active bounded-KV plan, when opened via [`Engine::open_bounded`].
    pub fn bounded_plan(&self) -> Option<&BoundedKvPlan> {
        self.bounded.as_ref().map(|b| &b.plan)
    }

    /// Spills idle bounded-KV shadow pools to NVMe inside `dir`.
    pub fn set_bounded_pool_dir(&mut self, dir: std::path::PathBuf) -> Result<(), Error> {
        let Some(b) = &mut self.bounded else {
            return Ok(());
        };
        b.set_pool_dir(dir)
    }

    pub(crate) fn bounded_c_max(&self) -> Option<usize> {
        self.bounded.as_ref().map(|b| b.plan.config.c_max())
    }

    /// Maps `rows` to their next physical bounded frame positions.
    pub(crate) fn bounded_frame_rows<'r>(&self, rows: &'r [Row]) -> std::borrow::Cow<'r, [Row]> {
        let Some(b) = &self.bounded else {
            return std::borrow::Cow::Borrowed(rows);
        };
        let cfg = b.plan.config;
        let mut next = vec![None; b.slots.len()];
        std::borrow::Cow::Owned(
            rows.iter()
                .map(|r| {
                    let at = next[r.slot as usize].get_or_insert_with(|| {
                        let t = b.slots[r.slot as usize].t_frame;
                        if t >= cfg.c_max() { cfg.c_keep() } else { t }
                    });
                    let position = (*at).min(cfg.c_max() - 1) as u32;
                    *at += 1;
                    Row { position, ..*r }
                })
                .collect(),
        )
    }

    /// Resets bounded-KV state of `slot` on every rank.
    pub fn reset_slot(&mut self, slot: u32) {
        let Some(b) = &mut self.bounded else {
            return;
        };
        let used = b.slots.get(slot as usize).is_some_and(|s| s.t_true > 0);
        if used {
            b.reset_slot(slot as usize);
            self.queue_bounded(slot, RESET);
        }
    }

    /// Rewinds `slot` to `rows` on all ranks. False: refused.
    pub fn rewind_bounded(&mut self, slot: u32, rows: usize) -> bool {
        let Some(b) = &mut self.bounded else {
            return false;
        };
        let Some(word) = u32::try_from(rows).ok().filter(|&w| w != RESET) else {
            return false;
        };
        let ok = b.rewind(slot as usize, rows);
        if ok {
            self.queue_bounded(slot, word);
        }
        ok
    }

    /// Queues a reset or rewind for the other ranks.
    fn queue_bounded(&mut self, slot: u32, word: u32) {
        if self.is_lead() && self.control.as_ref().is_some_and(|c| c.ranks() > 1) {
            self.pending_bounded.push([slot, word]);
        }
    }

    /// Hands queued resets and rewinds to the other ranks.
    pub(crate) fn flush_bounded(&mut self) -> Result<(), Error> {
        if self.pending_bounded.is_empty() {
            return Ok(());
        }
        let mut w = Writer(Vec::new());
        w.u32(BOUNDED_OPS).u32s(self.pending_bounded.as_flattened());
        self.pending_bounded.clear();
        self.round(&w.0).map(drop)
    }

    /// Applies the lead's queued resets and rewinds.
    pub(crate) fn apply_bounded(&mut self, bytes: &[u8]) -> Result<(), Error> {
        let flat = Reader(bytes).u32s().ok_or(Error::Wire)?;
        let b = self.bounded.as_mut().ok_or(Error::Wire)?;
        let (ops, []) = flat.as_chunks::<2>() else {
            return Err(Error::Wire);
        };
        for &[slot, word] in ops {
            let slot = slot as usize;
            let ok = match word {
                RESET => {
                    b.reset_slot(slot);
                    true
                }
                rows => b.rewind(slot, rows as usize),
            };
            ok.then_some(()).ok_or(Error::Wire)?;
        }
        Ok(())
    }

    /// Places a follower's launch as the lead did.
    pub(crate) fn follow_bounded(&mut self, rows: &[Row]) -> Result<(), Error> {
        let Some(b) = &mut self.bounded else {
            return Ok(());
        };
        let end = b.prepare_chunk(self.runner.as_mut(), rows, 0, self.ring_chunk)?;
        (end == rows.len()).then_some(()).ok_or(Error::Wire)
    }

    /// Advances a follower's cursors past `rows` it ran.
    pub(crate) fn commit_bounded(&mut self, rows: &[Row]) {
        if let Some(b) = &mut self.bounded {
            b.commit_chunk(rows);
        }
    }

    /// Prepares one local bounded chunk, deferring commit on peek.
    pub(crate) fn bounded_local_begin(&mut self, rows: &[Row], peek: bool) -> Result<(), Error> {
        let Some(b) = &mut self.bounded else {
            return Ok(());
        };
        let end = b.prepare_chunk(self.runner.as_mut(), rows, 0, self.ring_chunk)?;
        if end != rows.len() {
            return Err(Error::Rows);
        }
        self.bounded_verify = peek.then(|| rows.to_vec());
        Ok(())
    }

    /// Commits a non-peek local bounded chunk after launch.
    pub(crate) fn bounded_local_end(&mut self, rows: &[Row], peek: bool) {
        if !peek && let Some(b) = &mut self.bounded {
            b.commit_chunk(rows);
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
        Some(match self.ring_chunk {
            0 => cap,
            ring => cap.min(ring),
        })
    }

    /// One launch of `rows`: the likeliest token after each.
    pub fn step(&mut self, rows: &[Row]) -> Result<Vec<u32>, Error> {
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        self.bounded_picks(rows, &all, 0, |e, c, l, _| e.launch(c, l, Head::Full(None)))
    }

    /// One launch: the likeliest token after each slot's last row.
    pub fn last(&mut self, rows: &[Row]) -> Result<Vec<u32>, Error> {
        self.bounded_picks(rows, &ends(rows), 0, |e, c, l, _| {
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

    /// Appends only global kept state via `Wants::EARLY`.
    pub fn fill_early(&mut self, rows: &[Row]) -> Result<(), Error> {
        if self.bounded.is_some() || self.yoco_tail == 0 {
            return self.fill(rows);
        }
        self.run(rows, &[], Head::Full(None), Wants::EARLY)?;
        self.report();
        Ok(())
    }

    pub(crate) fn fill_early_local_impl(&mut self, rows: &[Row]) -> Result<(), Error> {
        self.require_synced()?;
        self.check_rows(rows)?;
        self.run_local(rows, &[], Head::Full(None), Wants::EARLY, false)?;
        self.report();
        Ok(())
    }

    /// One launch: full logits after each slot's last row.
    pub fn last_logits(&mut self, rows: &[Row]) -> Result<(Vec<f32>, usize), Error> {
        self.logits_for(rows, &ends(rows))
    }

    /// Full F32 logits for selected rows, in pick order.
    pub fn logits_for(&mut self, rows: &[Row], picks: &[u32]) -> Result<(Vec<f32>, usize), Error> {
        let vocab = self.vocab.ok_or(Error::Scores)?;
        let wants = Wants::role(&self.graph, self.full, Role::Logits);
        let mut out = Vec::new();
        self.bounded_picks(rows, picks, (), |e, c, l, idx| {
            let outs = e.run(c, l, Head::Full(None), wants)?;
            let logits = e.read_floats(outs[0], l.len() * vocab)?;
            e.report();
            let Some(idx) = idx else {
                out = logits;
                return Ok(Vec::new());
            };
            out.resize(picks.len() * vocab, 0.0);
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
        rows: usize,
        filled: usize,
        order: Option<&[usize]>,
    ) -> Result<Tensor, Error> {
        let b = self.bounded.as_ref().ok_or(Error::Rows)?;
        if role == Role::FramePositions && b.active_frame_pos.len() != rows {
            return Err(Error::Rows);
        }
        b.feed_port(role, self.slots, filled, order)
    }

    pub(crate) fn bounded_mrope(
        &self,
        rows: usize,
        filled: usize,
        order: Option<&[usize]>,
    ) -> Result<Option<Tensor>, Error> {
        let Some(b) = &self.bounded else {
            return Ok(None);
        };
        if b.plan.uses_mrope && b.active_frame_pos.len() != rows {
            return Err(Error::Rows);
        }
        Ok(b.feed_mrope(filled, order))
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
        mut pick: impl FnMut(&mut Self, &[Row], &[u32], Option<&[usize]>) -> Result<Vec<T>, Error>,
    ) -> Result<Vec<T>, Error> {
        if self.bounded.is_none() {
            return pick(self, rows, picks, None);
        }
        self.check_rows(rows)?;
        if picks.iter().any(|&p| p as usize >= rows.len()) {
            return Err(Error::Rows);
        }
        let (mut out, mut cur) = (vec![default; picks.len()], 0);
        while cur < rows.len() {
            let b = self.bounded.as_mut().ok_or(Error::Rows)?;
            let end = b.prepare_chunk(self.runner.as_mut(), rows, cur, self.ring_chunk)?;
            let (local, idx) = chunk_picks(picks, cur, end);
            let res = if local.is_empty() {
                self.fill_chunk(&rows[cur..end])
            } else {
                pick(self, &rows[cur..end], &local, Some(&idx)).map(|vals| {
                    for (&k, val) in idx.iter().zip(vals) {
                        out[k] = val;
                    }
                })
            };
            if let Err(err) = res {
                if let Some(b) = &mut self.bounded {
                    b.active_frame_pos.clear();
                }
                return Err(err);
            }
            if let Some(b) = &mut self.bounded {
                b.commit_chunk(&rows[cur..end]);
            }
            cur = end;
        }
        Ok(out)
    }
}
