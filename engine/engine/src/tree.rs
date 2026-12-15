//! Tree-mask speculative verification and snapshot KV compaction.

use crate::{Engine, Error, Row, launch_of, ranks};
use std::time::Instant;
use tessera_engine_hooks::{Pick, TapsBuf, VerifyOut, visual};
use tessera_graph::DimName::{Context, Rows, Segments, Seqs};
use tessera_graph::{EntryKind, Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::{PEEK, Slot, Wants};

/// Discovered step entries: full, sparse, tree-verify, and KV compact.
pub(crate) struct StepEntries {
    pub(crate) full: Option<usize>,
    pub(crate) sparse: Option<usize>,
    pub(crate) tree: Option<usize>,
    pub(crate) compact: Option<usize>,
}

fn tree_fillable(role: Role) -> bool {
    visual::fillable(role)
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
    let mut out = StepEntries {
        full: None,
        sparse: None,
        tree: None,
        compact: None,
    };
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
        let entry = self.tree.ok_or(Error::Rows)?;
        self.check_rows(rows)?;
        if rope_pos.len() != rows.len()
            || tree_meta.len() != rows.len() * 3
            || picks.len() != rows.len()
        {
            return Err(Error::Rows);
        }
        let tap_width = if taps {
            self.taps.ok_or(Error::Taps)?
        } else {
            0
        };
        let all_top = picks.iter().all(|p| *p == Pick::Top);
        let all_host = picks.iter().all(|p| *p == Pick::Host);
        let any_top = picks.contains(&Pick::Top);
        let host_only = all_host || (any_top && !crate::pick::top_of_logits(&self.graph, entry));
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
        let taps_buf = taps
            .then(|| self.taps_buf(tap_slot.expect("taps slot"), rows.len(), tap_width))
            .transpose()?;
        let verify_out = if all_top {
            let mut ids = self.runner.ids(tok_slot.expect("tokens slot"))?;
            ids.truncate(rows.len());
            VerifyOut::Ids(ids)
        } else if host_only {
            let vocab = self.vocab.ok_or(Error::Scores)?;
            let logits = self.read_floats(log_slot.expect("logits slot"), rows.len() * vocab)?;
            VerifyOut::Logits(logits, vocab)
        } else {
            let vocab = self.vocab.ok_or(Error::Scores)?;
            let mut ids = match tok_slot {
                Some(s) => self.runner.ids(s)?,
                None => Vec::new(),
            };
            ids.truncate(rows.len());
            let slot = log_slot.expect("logits slot");
            if any_top {
                let top = |r: usize| picks[r] == Pick::Top;
                crate::sample::check_top(&mut ids, top, vocab, |at| self.read_span(slot, at))?;
            }
            let drawn = self.runner.verify_rows(slot, vocab, &Pick::draws(picks))?;
            let span = Pick::span(picks, drawn.is_some());
            let logits = self.read_span(slot, span.start * vocab..span.end * vocab)?;
            VerifyOut::mixed((ids, logits), (vocab, span.start), picks, drawn)
        };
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
        let (align, cap) = self.row_bucket_ctx();
        let (mut sizes, [filled, wanted]) = launch_of(
            rows,
            &all,
            self.slots,
            self.context,
            (align, cap.min(TREE_MASK_BITS)),
        );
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
        let wants = Wants::roles(&self.graph, entry, roles);
        let start = Instant::now();
        let (plan, bound) = self.plans.wanting_shared(
            &self.graph,
            entry,
            wants,
            &sizes,
            &[Context, Segments],
            &self.device,
        )?;
        let outputs: Vec<Slot> = plan.outputs.iter().map(|o| o.slot).collect();
        let tables = (plan.table, plan.index_table);
        self.runner.replan_shared(plan)?;
        self.upload_tables(tables)?;
        self.runner.bind_all(&bound);
        let _ = self.fill_ple_feeds(&ple_feeds, rows, filled, None, &mut feeds)?;
        let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
        self.runner.feed(&views)?;
        let out = match tessera_run::slice::start_slice(&mut *self.runner, bound, outputs, 1)? {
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
        let (align, cap) = self.row_bucket_ctx();
        let filled = ranks::row_bucket_capped(slots.len(), align, cap).max(slots.len());
        let mut s_pad = Vec::with_capacity(filled);
        s_pad.extend_from_slice(slots);
        s_pad.resize(filled, u32::MAX);
        let mut src_pad = Vec::with_capacity(filled);
        src_pad.extend_from_slice(src_pos);
        src_pad.resize(filled, 0);
        let mut dst_pad = Vec::with_capacity(filled);
        dst_pad.extend_from_slice(dst_pos);
        dst_pad.resize(filled, 0);
        let mut feeds = Vec::with_capacity(3);
        for port in &self.graph.entries[entry].inputs {
            let feed = match port.role {
                Role::Slots => Tensor::u32(vec![filled], s_pad.clone()),
                Role::CompactSrc => Tensor::u32(vec![filled], src_pad.clone()),
                Role::CompactDst => Tensor::u32(vec![filled], dst_pad.clone()),
                role => return Err(Error::Port { entry, role }),
            };
            feeds.push(feed);
        }
        let sizes = [
            (Seqs, self.slots as u64),
            (Rows, filled as u64),
            (Context, self.context as u64),
        ];
        let start = Instant::now();
        let (plan, bound) = self.plans.wanting_shared(
            &self.graph,
            entry,
            Wants::NONE,
            &sizes,
            &[],
            &self.device,
        )?;
        if let Some(v) = &mut self.verified {
            v.stale = true;
        }
        let tables = (plan.table, plan.index_table);
        self.runner.replan_shared(plan)?;
        self.upload_tables(tables)?;
        self.runner.bind_all(&bound);
        let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
        self.runner.feed(&views)?;
        let _ = tessera_run::slice::start_slice(&mut *self.runner, bound, Vec::new(), 1)?;
        self.runner
            .note("engine: compact_kv", start.elapsed().as_secs_f64());
        self.report();
        Ok(())
    }
}
