//! Tree-mask speculative verification and snapshot KV compaction.

use crate::{Engine, Error, Row, launch_of, row_bucket};
use std::time::Instant;
use tessera_engine_hooks::{Pick, TapsBuf, VerifyOut, visual};
use tessera_graph::DimName::{self, Context, Rows, Segments, Seqs};
use tessera_graph::{EntryKind, Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::{PEEK, Slot, Wants};

/// Prepared unembed plan and slot bindings awaiting input upload.
pub(crate) struct UnembedPlan {
    pub(crate) replan: Result<(), Error>,
    pub(crate) width: usize,
    pub(crate) filled: usize,
    pub(crate) in_slot: Slot,
    pub(crate) out_slot: Slot,
    pub(crate) logits_slot: Option<Slot>,
    pub(crate) top_k: Option<usize>,
}

/// Top-k confidence width for unembed `Candidates` and `Picks`.
fn unembed_conf_k(graph: &Graph, entry: usize) -> Option<usize> {
    let outs = &graph.entries.get(entry)?.outputs;
    let cands = outs.iter().find(|o| o.role == Role::Candidates)?;
    let _picks = outs.iter().find(|o| o.role == Role::Picks)?;
    let k = graph
        .node(cands.node)
        .ty
        .shape
        .0
        .get(1)?
        .value(&graph.dims, &|_| None)? as usize;
    (k > 0).then_some(k)
}

/// Discovered step entries: full, sparse, tree-verify, and KV compact.
#[derive(Default)]
pub(crate) struct StepEntries {
    pub(crate) full: Option<usize>,
    pub(crate) sparse: Option<usize>,
    pub(crate) tree: Option<usize>,
    pub(crate) compact: Option<usize>,
}

fn tree_fillable(role: Role) -> bool {
    (visual::fillable(role) && role != Role::Candidates)
        || matches!(
            role,
            Role::RopePositions | Role::TreeMeta | Role::TreeParents
        )
}

fn compact_fillable(role: Role) -> bool {
    matches!(role, Role::Slots | Role::CompactSrc | Role::CompactDst)
}

/// Finds plain, candidate-scored, tree-verify, and compact step entries.
pub(crate) fn entries(g: &Graph) -> Result<StepEntries, Error> {
    let mut out = StepEntries::default();
    for (at, e) in g.entries.iter().enumerate() {
        if e.kind != EntryKind::Step {
            continue;
        }
        let has = |role| e.inputs.iter().any(|p| p.role == role);
        let (slot, ok): (&mut Option<usize>, fn(Role) -> bool) = if has(Role::CompactSrc) {
            (&mut out.compact, compact_fillable)
        } else if has(Role::TreeMeta) {
            (&mut out.tree, tree_fillable)
        } else if has(Role::Candidates) {
            (&mut out.sparse, visual::fillable)
        } else {
            (&mut out.full, visual::fillable)
        };
        if slot.is_some() {
            continue;
        }
        if let Some(p) = e.inputs.iter().find(|p| !ok(p.role)) {
            return Err(Error::Port {
                entry: at,
                role: p.role,
            });
        }
        *slot = Some(at);
    }
    Ok(out)
}

fn pad_u32(src: &[u32], filled: usize) -> Vec<u32> {
    let last = *src.last().unwrap_or(&0);
    let mut out = Vec::with_capacity(filled);
    out.extend_from_slice(src);
    out.resize(filled, last);
    out
}

fn pad_meta(src: &[u32], rows: usize, filled: usize) -> Vec<u32> {
    let tail = &src[(rows - 1) * 3..rows * 3];
    let mut out = Vec::with_capacity(filled * 3);
    out.extend_from_slice(src);
    for _ in rows..filled {
        out.extend_from_slice(tail);
    }
    out
}

/// Ancestor bitmask width in `TreeMeta` (`lo | (hi << 32)`).
const TREE_MASK_BITS: usize = u64::BITS as usize;

fn parents_from_meta(meta: &[u32], rows: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let lo = u64::from(meta[r * 3 + 1]);
        let hi = u64::from(meta[r * 3 + 2]);
        let anc = lo | (hi << 32);
        let strict = if r == 0 { 0 } else { anc & ((1u64 << r) - 1) };
        out.push(if strict == 0 {
            u32::MAX
        } else {
            63 - strict.leading_zeros()
        });
    }
    out
}

impl Engine {
    /// Plans an unembed pass and agrees plan/replan across ranks.
    pub(crate) fn plan_unembed(
        &mut self,
        rows: usize,
        vocab_limit: Option<usize>,
        want_lp: bool,
    ) -> Result<UnembedPlan, Error> {
        self.require_synced()?;
        let prep_plan = (|| -> Result<_, Error> {
            let entry = self.unembed.ok_or(Error::Taps)?;
            let width = self.graph.entries[entry]
                .inputs
                .first()
                .and_then(|p| p.ty.shape.0.last())
                .and_then(|d| d.value(&self.graph.dims, &|_| None))
                .map(|n| n as usize)
                .or(self.taps)
                .ok_or(Error::Taps)?;
            if rows == 0 {
                return Err(Error::Rows);
            }
            let filled = row_bucket(rows);
            let mut sizes = vec![(DimName::Rows, filled as u64)];
            let active_vocab = self
                .draft_vocab_cap
                .map(|cap| vocab_limit.unwrap_or(cap).clamp(1, cap));
            if let Some(v) = active_vocab {
                sizes.push((DimName::named("DraftVocab"), v as u64));
            }
            let top_k = want_lp
                .then(|| unembed_conf_k(&self.graph, entry))
                .flatten()
                .filter(|&k| active_vocab.is_none_or(|v| v >= k));
            let want_logits = want_lp
                && top_k.is_none()
                && self.graph.entries[entry]
                    .outputs
                    .iter()
                    .any(|o| o.role == Role::Logits);
            let roles: &[Role] = if top_k.is_some() {
                &[Role::Candidates, Role::Picks]
            } else if want_logits {
                &[Role::Tokens, Role::Logits]
            } else {
                &[Role::Tokens]
            };
            let wants = Wants::roles(&self.graph, entry, roles);
            let (plan, bound) =
                self.plans
                    .wanting_shared(&self.graph, entry, wants, &sizes, &[], &self.device)?;
            let kept: Vec<Role> = self.graph.entries[entry]
                .outputs
                .iter()
                .map(|o| o.role)
                .filter(|r| roles.contains(r))
                .collect();
            let slot_of = |role: Role| {
                kept.iter()
                    .position(|&r| r == role)
                    .map(|i| plan.outputs[i].slot)
            };
            let in_slot = plan.inputs[0];
            let (out_slot, logits_slot) = if top_k.is_some() {
                (
                    slot_of(Role::Candidates).ok_or(Error::Taps)?,
                    Some(slot_of(Role::Picks).ok_or(Error::Taps)?),
                )
            } else {
                (
                    slot_of(Role::Tokens).ok_or(Error::Taps)?,
                    want_logits.then(|| slot_of(Role::Logits)).flatten(),
                )
            };
            Ok((
                plan,
                bound,
                width,
                filled,
                in_slot,
                out_slot,
                logits_slot,
                top_k,
            ))
        })();
        let (plan, bound, width, filled, in_slot, out_slot, logits_slot, top_k) =
            self.agree_prep(prep_plan)?;
        let cur = self.runner.plan();
        let had_commit = !cur.commit().is_empty();
        let same = self.kept_plan.as_ref().is_some_and(|k| {
            cur.id != 0 && k.id == cur.id && k.buffers == cur.buffers && k.weights == cur.weights
        });
        if !cur.kept.is_empty() && !same {
            self.kept_plan = Some(cur.clone());
        }
        let replan = (|| -> Result<(), Error> {
            self.runner.replan_shared(plan)?;
            if had_commit && let Some(v) = &mut self.verified {
                v.stale = true;
            }
            self.runner.bind_all(&bound);
            Ok(())
        })();
        Ok(UnembedPlan {
            replan,
            width,
            filled,
            in_slot,
            out_slot,
            logits_slot,
            top_k,
        })
    }

    /// Whether this engine supports tree-mask verification and KV compaction.
    pub fn has_tree_verify(&self) -> bool {
        self.tree.is_some() && self.compact.is_some()
    }

    /// Runs rank-local tree-mask verification. Multi-rank callers must run lockstep.
    pub fn step_tree_verify(
        &mut self,
        rows: &[Row],
        rope_pos: &[u32],
        tree_meta: &[u32],
        picks: &[Pick],
        taps: bool,
    ) -> Result<(VerifyOut, Option<TapsBuf>), Error> {
        let entry = self.tree;
        let synced = self.require_synced().is_ok();
        let all_top = picks.iter().all(|p| *p == Pick::Top);
        let all_host = picks.iter().all(|p| *p == Pick::Host);
        let any_top = picks.contains(&Pick::Top);
        let rows_ok = self.check_rows(rows).is_ok()
            && rope_pos.len() == rows.len()
            && tree_meta.len() == rows.len() * 3
            && picks.len() == rows.len();
        let mode = u64::from(all_top)
            | (u64::from(all_host) << 1)
            | (u64::from(any_top) << 2)
            | (u64::from(taps) << 3);
        let (mlo, mhi) = self.runner.agree_range(mode)?;
        let base_err = if !synced {
            4u64
        } else if entry.is_none() || !rows_ok || mlo != mhi {
            1
        } else {
            0
        };
        let (_, bhi) = self.runner.agree_range(base_err)?;
        if bhi != 0 {
            return Err(match base_err.max(bhi) {
                4 => Error::Wire,
                _ => Error::Rows,
            });
        }
        let entry = entry.ok_or(Error::Rows)?;
        let top_ok = Wants::top_of_logits(&self.graph, entry);
        let host_only =
            all_host || (!all_top && any_top && self.runner.agree_range(u64::from(top_ok))?.0 == 0);
        let has_role = |r: Role| {
            self.graph.entries[entry]
                .outputs
                .iter()
                .any(|o| o.role == r)
        };
        let need_tok = all_top || (!host_only && any_top);
        let need_log = !all_top;
        let tree_vocab = crate::width(&self.graph, entry, Role::Logits);
        let tree_taps = crate::width(&self.graph, entry, Role::Taps);
        let role_err = if need_tok && !has_role(Role::Tokens) {
            1u64
        } else if taps && (tree_taps.is_none() || tree_taps != self.taps) {
            2
        } else if need_log && (tree_vocab.is_none() || tree_vocab != self.vocab) {
            3
        } else {
            0
        };
        let (_, rhi) = self.runner.agree_range(role_err)?;
        if rhi != 0 {
            return Err(match role_err.max(rhi) {
                2 => Error::Taps,
                3 => Error::Scores,
                _ => Error::Rows,
            });
        }
        let mut sync_dim = |need: bool, v: Option<usize>, err: Error| -> Result<usize, Error> {
            if !need {
                return Ok(0);
            }
            let x = v.ok_or(err)? as u64;
            let (lo, hi) = self.runner.agree_range(x)?;
            (lo == hi).then_some(x as usize).ok_or(Error::Rows)
        };
        let vocab = sync_dim(need_log, tree_vocab, Error::Scores)?;
        let tap_width = sync_dim(taps, tree_taps, Error::Taps)?;
        let first: &[Role] = if all_top {
            &[Role::Tokens]
        } else if host_only || !any_top {
            &[Role::Logits]
        } else {
            &[Role::Tokens, Role::Logits]
        };
        let mut roles = first.to_vec();
        if taps {
            roles.push(Role::Taps);
        }
        let outputs = self.run_tree_entry(entry, rows, rope_pos, tree_meta, &roles)?;
        let (tok_slot, log_slot, tap_slot) = {
            let order = &self.graph.entries[entry].outputs;
            let find = |role: Role| {
                order
                    .iter()
                    .filter(|o| roles.contains(&o.role))
                    .position(|o| o.role == role)
                    .map(|p| outputs[p])
            };
            (find(Role::Tokens), find(Role::Logits), find(Role::Taps))
        };
        let out = (|| -> Result<(VerifyOut, Option<TapsBuf>), Error> {
            let taps_buf = taps
                .then(|| self.taps_buf_local(tap_slot.ok_or(Error::Taps)?, rows.len(), tap_width))
                .transpose()?;
            let verify_out = if all_top {
                let mut ids = self.runner.ids(tok_slot.ok_or(Error::Rows)?)?;
                if ids.len() < rows.len() {
                    return Err(Error::Rows);
                }
                ids.truncate(rows.len());
                VerifyOut::Ids(ids)
            } else if host_only {
                let logits =
                    self.read_floats(log_slot.ok_or(Error::Scores)?, rows.len() * vocab)?;
                VerifyOut::Logits(logits, vocab)
            } else {
                let mut ids = match tok_slot {
                    Some(s) => self.runner.ids(s)?,
                    None => Vec::new(),
                };
                if tok_slot.is_some() && ids.len() < rows.len() {
                    return Err(Error::Rows);
                }
                ids.truncate(rows.len());
                let slot = log_slot.ok_or(Error::Scores)?;
                if rows.len().checked_mul(vocab).is_none_or(|n| slot.len < n) {
                    return Err(Error::Scores);
                }
                if any_top {
                    let top = |r: usize| picks[r] == Pick::Top;
                    crate::sample::check_top(&mut ids, top, vocab, |at| self.read_span(slot, at))?;
                }
                let drawn = self.runner.verify_rows(slot, vocab, &Pick::draws(picks))?;
                let span = Pick::span(picks, drawn.is_some());
                let logits = self.read_span(slot, span.start * vocab..span.end * vocab)?;
                VerifyOut::mixed((ids, logits), (vocab, span.start), picks, drawn)
            };
            Ok((verify_out, taps_buf))
        })();
        let (verify_out, taps_buf) = self.agree_prep(out)?;
        self.report();
        Ok((verify_out, taps_buf))
    }

    /// Lowers and launches the tree-verify entry for `roles`.
    fn run_tree_entry(
        &mut self,
        entry: usize,
        rows: &[Row],
        rope_pos: &[u32],
        tree_meta: &[u32],
        roles: &[Role],
    ) -> Result<Vec<Slot>, Error> {
        self.require_synced()?;
        self.pending_copies.clear();
        self.grow_solo_pool(rows)?;
        if rows.len() > TREE_MASK_BITS {
            return Err(Error::Rows);
        }
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        let mut b = self.row_bucket_ctx();
        b.cap = b.cap.min(TREE_MASK_BITS);
        let (mut sizes, [filled, wanted]) = launch_of(rows, &all, self.slots, self.context, b);
        let peek = self.stateful;
        let ins = &self.graph.entries[entry].inputs;
        let slots_port = ins.iter().position(|p| p.role == Role::Slots);
        if let Some(v) = &mut self.verified {
            v.stale = true;
        }
        if peek {
            sizes.push((PEEK, 1));
        }
        let parents = parents_from_meta(tree_meta, rows.len());
        let row_at = |i: usize| rows[i.min(rows.len() - 1)];
        let column = |of: fn(&Row) -> u32| {
            let data: Vec<u32> = (0..filled).map(|i| of(&row_at(i))).collect();
            Tensor::u32(vec![filled], data)
        };
        let feeds_res = (|| -> Result<(Vec<Tensor>, Vec<usize>), Error> {
            let mut feeds = Vec::new();
            let mut ple_feeds = Vec::new();
            for port in &self.graph.entries[entry].inputs {
                let feed = match port.role {
                    Role::Tokens => column(|r| r.token),
                    Role::Positions => column(|r| r.position),
                    Role::Slots => column(|r| r.slot),
                    Role::RopePositions => Tensor::u32(vec![filled], pad_u32(rope_pos, filled)),
                    Role::TreeMeta => {
                        Tensor::u32(vec![filled, 3], pad_meta(tree_meta, rows.len(), filled))
                    }
                    Role::TreeParents => Tensor::u32(vec![filled], pad_u32(&parents, filled)),
                    Role::Picks => {
                        let tail = (rows.len() - 1) as u32;
                        let picked = all.iter().copied().chain(std::iter::repeat(tail));
                        Tensor::u32(vec![wanted], picked.take(wanted).collect())
                    }
                    Role::Allowed => {
                        let words = self.words.ok_or(Error::Mask)?;
                        Tensor::u32(vec![wanted, words], vec![u32::MAX; wanted * words])
                    }
                    role @ Role::Ple => {
                        if self.ple.is_none() {
                            return Err(Error::Port { entry, role });
                        }
                        ple_feeds.push(feeds.len());
                        Tensor::f32(vec![], Vec::new())
                    }
                    Role::Mrope | Role::Visual | Role::VisualMask => {
                        visual::fill_port(&self.graph, port, &self.slot_visual, rows, filled, None)
                    }
                    role => return Err(Error::Port { entry, role }),
                };
                feeds.push(feed);
            }
            Ok((feeds, ple_feeds))
        })();
        let (mut feeds, ple_feeds) = self.agree_prep(feeds_res)?;
        let wants = Wants::roles(&self.graph, entry, roles);
        let start = Instant::now();
        let planned_res = self
            .plans
            .wanting_shared(
                &self.graph,
                entry,
                wants,
                &sizes,
                &[Context, Segments],
                &self.device,
            )
            .map_err(Error::from);
        let (plan, bound) = self.agree_prep(planned_res)?;
        let outputs: Vec<Slot> = plan.outputs.iter().map(|o| o.slot).collect();
        let tables = (plan.table, plan.index_table);
        let prep = (|| -> Result<(), Error> {
            self.runner.replan_shared(plan)?;
            self.upload_tables(tables)?;
            self.runner.bind_all(&bound);
            let _ = self.feed_with_ple(&ple_feeds, rows, filled, None, None, &mut feeds)?;
            Ok(())
        })();
        self.agree_prep(prep)?;
        let ran = tessera_run::slice::start_slice(&mut *self.runner, bound, outputs, 1);
        let out = match self.agree_prep(ran.map_err(Error::from))? {
            tessera_run::SliceOut::Done(out) => out,
            tessera_run::SliceOut::Pending(_) => unreachable!("single slice never suspends"),
        };
        self.verified = peek.then(|| crate::target::Verified {
            rows: rows.len(),
            filled,
            solo: rows.iter().all(|r| r.slot == 0),
            stale: false,
            slots_port,
            slots: rows.iter().map(|r| r.slot).collect(),
        });
        self.runner
            .note("engine: tree_verify", start.elapsed().as_secs_f64());
        Ok(out)
    }

    /// Compacts rank-local KV rows. Multi-rank callers must run lockstep.
    pub fn compact_kv(
        &mut self,
        slots: &[u32],
        src_pos: &[u32],
        dst_pos: &[u32],
    ) -> Result<(), Error> {
        self.require_synced()?;
        let entry = self.compact.ok_or(Error::Rows)?;
        if src_pos.len() != slots.len() || dst_pos.len() != slots.len() {
            return Err(Error::Rows);
        }
        if slots.is_empty() {
            return Ok(());
        }
        for i in 0..slots.len() {
            if slots[i] == u32::MAX {
                continue;
            }
            if slots[i] as usize >= self.slots
                || src_pos[i] as usize >= self.context
                || dst_pos[i] as usize >= self.context
            {
                return Err(Error::RowPlace);
            }
        }
        let filled = self.row_bucket_ctx().rows(slots.len()).max(slots.len());
        let pad = |src: &[u32], fill| {
            let mut out = Vec::with_capacity(filled);
            out.extend_from_slice(src);
            out.resize(filled, fill);
            Tensor::u32(vec![filled], out)
        };
        let mut feeds = Vec::with_capacity(3);
        for port in &self.graph.entries[entry].inputs {
            feeds.push(match port.role {
                Role::Slots => pad(slots, u32::MAX),
                Role::CompactSrc => pad(src_pos, 0),
                Role::CompactDst => pad(dst_pos, 0),
                role => return Err(Error::Port { entry, role }),
            });
        }
        let sizes = [
            (Seqs, self.slots as u64),
            (Rows, filled as u64),
            (Context, self.context as u64),
        ];
        let start = Instant::now();
        let planned = self
            .plans
            .wanting_shared(&self.graph, entry, Wants::NONE, &sizes, &[], &self.device)
            .map_err(Error::from);
        let (plan, bound) = self.agree_prep(planned)?;
        if let Some(v) = &mut self.verified {
            v.stale = true;
        }
        let tables = (plan.table, plan.index_table);
        let prep = (|| -> Result<(), Error> {
            self.runner.replan_shared(plan)?;
            self.upload_tables(tables)?;
            self.runner.bind_all(&bound);
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
            self.runner.feed(&views)?;
            let _ = tessera_run::slice::start_slice(&mut *self.runner, bound, Vec::new(), 1)?;
            Ok(())
        })();
        self.agree_prep(prep)?;
        self.runner
            .note("engine: compact_kv", start.elapsed().as_secs_f64());
        self.report();
        Ok(())
    }
}
