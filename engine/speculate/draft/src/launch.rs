//! Tap packing and TTT helpers for drafter launches.

use crate::speculate::D2dCopy;
use std::collections::HashMap;
use tessera_engine_hooks::Error;
use tessera_graph::{DimName, Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::Slot;
use tessera_run::{Error as RunError, Run};

/// Focused-vocab draft-to-target remap table and reverse anchor lookup.
#[derive(Default)]
pub(crate) struct D2tMap {
    d2t: Option<Vec<u32>>,
    t2d: Option<HashMap<u32, u32>>,
    want_anchors: bool,
}

impl D2tMap {
    pub(crate) fn new(graph: &Graph) -> Self {
        let want_anchors = graph
            .entries
            .first()
            .is_some_and(|e| e.inputs.iter().any(|p| p.role == Role::Picks));
        Self {
            d2t: None,
            t2d: None,
            want_anchors,
        }
    }

    pub(crate) fn set(&mut self, d2t: Vec<u32>, graph: &Graph) -> Result<(), Error> {
        let want = graph
            .dims
            .iter()
            .find(|d| d.name == DimName::named("DraftVocab"))
            .map(|d| d.size.max() as usize);
        if want.is_some_and(|w| d2t.len() != w) || d2t.is_empty() {
            return Err(Error::Rows);
        }
        self.t2d = self.want_anchors.then(|| {
            d2t.iter()
                .enumerate()
                .map(|(d, &t)| (t, d as u32))
                .collect()
        });
        self.d2t = Some(d2t);
        Ok(())
    }

    pub(crate) fn table(&self) -> Option<&[u32]> {
        self.d2t.as_deref()
    }

    pub(crate) fn remap(&self, ids: &mut [u32]) {
        if let Some(map) = &self.d2t {
            for id in ids {
                *id = map[*id as usize];
            }
        }
    }

    pub(crate) fn anchors(
        &self,
        targets: impl Iterator<Item = u32>,
    ) -> Result<Option<Tensor>, Error> {
        if !self.want_anchors {
            return Ok(None);
        }
        let oov = self.d2t.as_ref().ok_or(Error::Rows)?.len() as u32;
        let t2d = self.t2d.as_ref().ok_or(Error::Rows)?;
        let ids: Vec<u32> = targets
            .map(|t| t2d.get(&t).copied().unwrap_or(oov))
            .collect();
        Ok(Some(Tensor::u32(vec![ids.len()], ids)))
    }
}

pub(crate) fn pack_tap_jobs(
    jobs: &[crate::speculate::TapJob<'_>],
    filled: usize,
    tap_width: usize,
) -> Result<(Option<Tensor>, Vec<D2dCopy>), Error> {
    pack_tap_jobs_at(jobs, filled, tap_width, 4)
}

pub(crate) fn pack_tap_jobs_at(
    jobs: &[crate::speculate::TapJob<'_>],
    filled: usize,
    tap_width: usize,
    tap_input: usize,
) -> Result<(Option<Tensor>, Vec<D2dCopy>), Error> {
    let (mut host, mut d2d, mut dst_row) = (Vec::new(), Vec::new(), 0usize);
    let is_dev = matches!(jobs[0].taps, tessera_engine_hooks::TapsIn::Device { .. });
    if !is_dev {
        host.reserve(filled * tap_width);
    }
    for (idx, job) in jobs.iter().enumerate() {
        let n_new = job.start - job.ctx_pos;
        match job.taps {
            tessera_engine_hooks::TapsIn::Host(h) if !is_dev && h.len() == n_new * tap_width => {
                host.extend_from_slice(h);
            }
            tessera_engine_hooks::TapsIn::Device { addr, rows, stride }
                if is_dev && rows == n_new =>
            {
                let last = idx + 1 == jobs.len();
                let mut add = |src, dst, r, pad| {
                    d2d.push(D2dCopy {
                        input: tap_input,
                        src,
                        dst_row: dst,
                        rows: r,
                        pad_to: pad,
                        width: tap_width,
                    });
                };
                if stride > tap_width {
                    for r in 0..rows {
                        let pad = if last && r + 1 == rows { filled } else { 0 };
                        add(addr + (r * stride * 4) as u64, dst_row + r, 1, pad);
                    }
                } else {
                    add(addr, dst_row, rows, if last { filled } else { 0 });
                }
            }
            _ => return Err(Error::Rows),
        }
        dst_row += n_new;
    }
    if is_dev {
        return Ok((None, d2d));
    }
    let last = host[host.len() - tap_width..].to_vec();
    for _ in dst_row..filled {
        host.extend_from_slice(&last);
    }
    Ok((Some(Tensor::f32(vec![filled, tap_width], host)), d2d))
}

/// Records or clears TTT jobs for the launched output mask.
pub(crate) fn ttt_note_launch(
    ttt: &mut tessera_models::dflash_ttt::TttState,
    graph: &Graph,
    wants: tessera_lower::Wants,
    jobs: &[(u32, u32)],
) {
    let has_logits = graph
        .entries
        .first()
        .and_then(|e| e.outputs.iter().position(|o| o.role == Role::Logits))
        .is_some_and(|i| wants.has(i));
    if ttt.wants_bits().is_some_and(|b| (wants.0 & b) == b) || (ttt.active() && has_logits) {
        ttt.record_jobs(jobs.iter().copied());
    } else {
        ttt.clear_cached(jobs.iter().map(|&(s, _)| s));
    }
}

/// Reads top-K outputs and reranks via `ttt`.
pub(crate) fn ttt_read_batch(
    ttt: &mut tessera_models::dflash_ttt::TttState,
    runner: &mut dyn Run,
    outputs: &[Slot],
    (n, count): (usize, usize),
    d2t: Option<&[u32]>,
) -> Result<Option<Vec<crate::speculate::DraftOut>>, Error> {
    let Some(o) = ttt.output_order() else {
        return Ok(None);
    };
    let mut base = o.base.map(|b| runner.ids(outputs[b])).transpose()?;
    let (mut ids, raw) = (runner.ids(outputs[o.ids])?, runner.read(outputs[o.vals])?);
    if let Some(map) = d2t {
        for id in &mut ids {
            *id = map[*id as usize];
        }
        if let Some(ref mut b) = base {
            for id in b {
                *id = map[*id as usize];
            }
        }
    }
    let vals = raw.floats().map_err(RunError::from)?;
    let conf = o
        .conf
        .map(|c| {
            Ok::<_, Error>(
                runner
                    .read(outputs[c])?
                    .floats()
                    .map_err(RunError::from)?
                    .to_vec(),
            )
        })
        .transpose()?;
    Ok(Some(ttt.rerank_batch(
        (n, o.k),
        (&ids, vals),
        base.as_deref(),
        conf.as_deref(),
        count,
    )))
}

/// Raw logits `(vocab, logits, conf, backbone)` for solo slot 0.
pub type DraftLogits = (usize, Vec<f32>, Option<Vec<f32>>, Option<Vec<u32>>);

impl crate::Drafter {
    /// Whether this drafter exposes raw per-position logits.
    pub fn has_logits(&self) -> bool {
        self.has_logits
    }

    /// Whether this drafter uses a Markov greedy backbone head.
    pub fn has_markov(&self) -> bool {
        self.has_markov
    }

    /// Optional draft-to-target token map for focused vocabularies.
    pub fn d2t_table(&self) -> Option<&[u32]> {
        self.d2t.table()
    }

    /// Output roles required for solo speculative tree construction.
    pub fn draft_wants_tree(&self) -> tessera_lower::Wants {
        self.draft_wants_for(true, false)
    }

    /// Reads raw logits, confidence, and backbone for solo slot 0.
    pub fn read_draft_logits(&mut self, outputs: &[Slot]) -> Result<Option<DraftLogits>, Error> {
        let Some(l_slot) = self.slot_by_role(outputs, Role::Logits) else {
            return Ok(None);
        };
        let n = self.draft_k;
        let logits = self
            .core
            .runner
            .read(l_slot)?
            .floats()
            .map_err(RunError::from)?
            .to_vec();
        if n == 0 || logits.is_empty() || !logits.len().is_multiple_of(n) {
            return Err(Error::Rows);
        }
        let vocab = logits.len() / n;
        let conf = if self.has_conf
            && let Some(s) = self.slot_by_role(outputs, Role::Taps)
        {
            let r = self.core.runner.read(s)?;
            let v = r.floats().map_err(RunError::from)?;
            (v.len() >= n).then(|| v[..n].to_vec())
        } else {
            None
        };
        let backbone = if self.has_markov
            && let Some(t_slot) = self.slot_by_role(outputs, Role::Tokens)
        {
            let mut ids = self.core.runner.ids(t_slot)?;
            self.d2t.remap(&mut ids);
            (ids.len() >= n).then(|| ids[..n].to_vec())
        } else {
            None
        };
        Ok(Some((vocab, logits, conf, backbone)))
    }
}
