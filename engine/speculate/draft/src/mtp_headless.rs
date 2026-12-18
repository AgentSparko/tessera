//! Headless MTP drafting via target's shared unembed entry.

use crate::mtp_draft::{MtpDrafter, MtpJob, MtpSpan};
use crate::spec_len::SpecLen;
pub(crate) use crate::spec_len::{pad_tail, row_lp, take_cols};
use tessera_engine_hooks::{Error, Hooks, Row, TapsBuf, TapsIn};
pub(crate) use tessera_engine_hooks::{mtp_buckets, mtp_row_bucket};
use tessera_interp::Tensor;
use tessera_lower::{Slot, Wants};
use tessera_speculate_core::follow::{
    agree_batch_drafts, agree_sums_flag, agree_sums_u32s, sync_adopt,
};
use tessera_speculate_core::spec_len::{
    LoadDepth, ProbeHold, batch_should_chain, prune_batch_depths,
};

pub(crate) fn all_ranks(target: &mut dyn Hooks, cond: bool) -> Result<bool, Error> {
    if target.rank().is_some() {
        Ok(target.sync_min(usize::from(cond))? == 1)
    } else {
        Ok(cond)
    }
}

fn push_ple_rows(rows: &mut Vec<Row>, slot: u32, start: usize, anchor: u32, drafts: &[u32]) {
    let row = |(k, &token)| Row {
        slot,
        token,
        position: (start + k) as u32,
    };
    rows.extend(std::iter::once(&anchor).chain(drafts).enumerate().map(row));
}

/// Warms target PLE cache for solo verify rows (`anchor + drafts`).
pub fn warm_solo_ple(target: &mut dyn Hooks, slot: u32, start: usize, anchor: u32, drafts: &[u32]) {
    if !target.has_ple() {
        return;
    }
    let mut rows = Vec::with_capacity(1 + drafts.len());
    push_ple_rows(&mut rows, slot, start, anchor, drafts);
    target.warm_ple(rows);
}

/// Warms target PLE cache for batched verify rows (`anchor + drafts`).
pub fn warm_batch_ple(target: &mut dyn Hooks, jobs: &[MtpJob<'_>], out: Option<&[Vec<u32>]>) {
    if !target.has_ple() {
        return;
    }
    let extra = out.map_or(0, |o| o.iter().map(Vec::len).sum());
    let mut rows = Vec::with_capacity(jobs.len() + extra);
    for (i, j) in jobs.iter().enumerate() {
        let Some(&anchor) = j.tokens.last() else {
            continue;
        };
        let drafts = out.and_then(|o| o.get(i)).map_or(&[][..], Vec::as_slice);
        push_ple_rows(&mut rows, j.slot, j.new_start, anchor, drafts);
    }
    target.warm_ple(rows);
}

pub(crate) fn push_picks(
    has_head: bool,
    wants: Wants,
    feeds: &mut Vec<Option<Tensor>>,
    build: impl FnOnce() -> Vec<u32>,
) -> usize {
    if !has_head {
        return 1;
    }
    let mut picks = if wants == Wants::NONE {
        vec![0u32]
    } else {
        build()
    };
    let n = mtp_row_bucket(picks.len());
    pad_tail(&mut picks, n);
    feeds.push(Some(Tensor::u32(vec![n], picks)));
    n
}

pub(crate) fn rows_need(rows: &[usize], width: usize) -> Result<usize, Error> {
    let end = rows
        .iter()
        .copied()
        .max()
        .map_or(0, |r| r.saturating_add(1));
    end.checked_mul(width).ok_or(Error::Rows)
}

pub(crate) fn slot_fits_elems(slot: Slot, form: &str, need: usize) -> bool {
    slot.form.name() == form
        && slot.len >= need
        && need.checked_mul(4).is_some_and(|b| slot.bytes() >= b)
}

pub(crate) enum ChainHid {
    Dev(Vec<u64>),
    Host(Vec<Vec<f32>>),
}

impl ChainHid {
    pub(crate) fn read(
        drafter: &MtpDrafter,
        slot: Slot,
        rows: &[usize],
        hidden: usize,
    ) -> Result<Self, Error> {
        let need = rows_need(rows, hidden)?;
        if slot_fits_elems(slot, "f32", need)
            && let Some(base) = drafter.address(slot)
        {
            return Ok(Self::Dev(
                rows.iter()
                    .map(|&r| base + (r * hidden * 4) as u64)
                    .collect(),
            ));
        }
        if slot.len < need {
            return Err(Error::Rows);
        }
        let floats = drafter.read_floats(slot)?;
        if floats.len() < need {
            return Err(Error::Rows);
        }
        Ok(Self::Host(
            rows.iter()
                .map(|&r| floats[r * hidden..(r + 1) * hidden].to_vec())
                .collect(),
        ))
    }

    pub(crate) fn at(&self, i: usize) -> TapsIn<'_> {
        match self {
            Self::Dev(addrs) => TapsIn::Device {
                addr: addrs[i],
                rows: 1,
                stride: 0,
            },
            Self::Host(rows) => TapsIn::Host(&rows[i]),
        }
    }
}

/// Runs the first batched MTP pass across `jobs`.
pub fn run_first_batch(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    jobs: &[MtpJob<'_>],
    taps: &TapsBuf,
    dual_stride: Option<(usize, usize)>,
    wants: Wants,
    wait: bool,
) -> Result<(Vec<Slot>, Vec<usize>), Error> {
    let hidden = drafter.hidden();
    let (col_off, stride) = dual_stride.unwrap_or((0, hidden));
    let mut end_rows = Vec::with_capacity(jobs.len());
    let mut total_rows = 0usize;
    for j in jobs {
        total_rows += j.tokens.len();
        end_rows.push(total_rows - 1);
    }
    let host_slices: Vec<Vec<f32>> = match taps {
        TapsBuf::Host(v) if col_off > 0 => jobs
            .iter()
            .map(|j| {
                take_cols(
                    &v[j.tap_row_off * stride..],
                    j.tokens.len(),
                    stride,
                    col_off,
                    hidden,
                )
            })
            .collect(),
        _ => Vec::new(),
    };
    let spans: Vec<MtpSpan<'_>> = jobs
        .iter()
        .enumerate()
        .map(|(i, j)| {
            let h = match taps {
                TapsBuf::Device { addr, .. } => TapsIn::Device {
                    addr: *addr + ((j.tap_row_off * stride + col_off) * 4) as u64,
                    rows: j.tokens.len(),
                    stride: if col_off > 0 { stride } else { 0 },
                },
                TapsBuf::Host(_) if col_off > 0 => TapsIn::Host(&host_slices[i]),
                TapsBuf::Host(v) => {
                    let lo = j.tap_row_off * hidden;
                    let hi = lo + j.tokens.len() * hidden;
                    TapsIn::Host(&v[lo..hi])
                }
            };
            MtpSpan {
                slot: j.slot,
                start_pos: j.old_start,
                tokens: j.tokens,
                hidden: h,
            }
        })
        .collect();
    let outs = drafter.run_batch(target, &spans, wants, wait)?;
    Ok((outs, end_rows))
}

/// Flushes prompt prefix rows before drafting from the anchor.
pub fn split_tail_prefill(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    slot: u32,
    pos: usize,
    pending: Vec<u32>,
    taps: TapsBuf,
    hidden: usize,
) -> Result<(u32, Vec<u32>, TapsBuf), Error> {
    if pending.len() <= 1 {
        return Ok((pos as u32, pending, taps));
    }
    let prefix = pending.len() - 1;
    let prefix_in = match &taps {
        TapsBuf::Device { addr, .. } => TapsIn::Device {
            addr: *addr,
            rows: prefix,
            stride: 0,
        },
        TapsBuf::Host(v) => TapsIn::Host(&v[..prefix * hidden]),
    };
    let ran = drafter.run_taps(
        target,
        (slot, pos as u32),
        &pending[..prefix],
        prefix_in,
        Wants::NONE,
        true,
    );
    sync_adopt(target, ran)?;
    let last_taps = match taps {
        TapsBuf::Device { slot, addr, .. } => TapsBuf::Device {
            slot,
            addr: addr + (prefix * hidden * 4) as u64,
            rows: 1,
        },
        TapsBuf::Host(v) => TapsBuf::Host(v[prefix * hidden..].to_vec()),
    };
    let anchor = *pending.last().expect("anchor");
    Ok(((pos + prefix) as u32, vec![anchor], last_taps))
}

/// Unembeds the last headless MTP row on target.
fn prep_output_slots(
    target: &mut dyn Hooks,
    drafter: &MtpDrafter,
    outputs: &[Slot],
    need_s: Result<usize, Error>,
    need_c: Result<usize, Error>,
    keep_chain: bool,
) -> Result<(Slot, Slot, usize, usize, Option<u64>), Error> {
    let prep = (|| -> Result<(Slot, Slot, usize, usize), Error> {
        let sample_slot = *outputs.first().ok_or(Error::Rows)?;
        let chain_slot = outputs.get(1).copied().unwrap_or(sample_slot);
        let (ns, nc) = (need_s?, if keep_chain { need_c? } else { 0 });
        if sample_slot.len < ns || (keep_chain && chain_slot.len < nc) {
            return Err(Error::Rows);
        }
        Ok((sample_slot, chain_slot, ns, nc))
    })();
    let (sample_slot, chain_slot, need_s, need_c) = sync_adopt(target, prep)?;
    let base = drafter
        .address(sample_slot)
        .filter(|_| slot_fits_elems(sample_slot, "f32", need_s));
    Ok((sample_slot, chain_slot, need_s, need_c, base))
}

pub(crate) fn read_last_ext(
    target: &mut dyn Hooks,
    drafter: &MtpDrafter,
    outputs: &[Slot],
    rows: usize,
    keep_hidden: bool,
    vocab: Option<usize>,
    want_lp: bool,
) -> Result<(u32, Option<f32>, TapsBuf), Error> {
    let (sample_w, chain_w) = (drafter.unembed_width(), drafter.tap_width());
    let need_s = (rows > 0)
        .then(|| rows.checked_mul(sample_w))
        .flatten()
        .ok_or(Error::Rows);
    let need_c = rows.checked_mul(chain_w).ok_or(Error::Rows);
    let (sample_slot, chain_slot, need_s, need_c, base) =
        prep_output_slots(target, drafter, outputs, need_s, need_c, keep_hidden)?;
    let same = outputs.len() == 1;
    let mut host_sample = None;
    let (ids, lps) = if all_ranks(target, base.is_some())? {
        let addr = base.expect("device address") + ((rows - 1) * sample_w * 4) as u64;
        let res = target
            .pick_hidden_ext(Some(addr), None, 1, vocab, want_lp)
            .and_then(|(ids, lps)| (!ids.is_empty()).then_some((ids, lps)).ok_or(Error::Rows));
        sync_adopt(target, res)?
    } else {
        let floats = sync_adopt(
            target,
            drafter
                .read_floats(sample_slot)
                .and_then(|f| (f.len() >= need_s).then_some(f).ok_or(Error::Rows)),
        )?;
        let from = (rows - 1) * sample_w;
        let res = target
            .pick_hidden_ext(
                None,
                Some(&floats[from..from + sample_w]),
                1,
                vocab,
                want_lp,
            )
            .and_then(|(ids, lps)| (!ids.is_empty()).then_some((ids, lps)).ok_or(Error::Rows));
        let res = sync_adopt(target, res)?;
        if same && keep_hidden {
            host_sample = Some(floats);
        }
        res
    };
    let lp = lps.and_then(|v| v.first().copied());
    let taps: Result<TapsBuf, Error> = if !keep_hidden {
        Ok(TapsBuf::Host(Vec::new()))
    } else if slot_fits_elems(chain_slot, "f32", need_c)
        && let Some(base) = drafter.address(chain_slot)
    {
        Ok(TapsBuf::Device {
            slot: chain_slot,
            addr: base + ((rows - 1) * chain_w * 4) as u64,
            rows: 1,
        })
    } else {
        let floats = match host_sample {
            Some(f) => Ok(f),
            None => drafter.read_floats(chain_slot),
        };
        let from = (rows - 1) * chain_w;
        floats.and_then(|f| {
            if f.len() < need_c {
                return Err(Error::Rows);
            }
            Ok(TapsBuf::Host(f[from..from + chain_w].to_vec()))
        })
    };
    let taps = sync_adopt(target, taps)?;
    Ok((ids[0], lp, taps))
}

/// Runs solo headless MTP drafting with optional confidence-gated early stop.
pub(crate) fn draft_mtp_headless(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    spec: &SpecLen,
    (slot, start_pos, start, avail): (u32, u32, usize, usize),
    tokens: &[u32],
    (taps, dual_stride): (&TapsBuf, Option<(usize, usize)>),
    vocab: Option<usize>,
) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
    let wants = drafter.wants();
    let gpu = matches!(taps, TapsBuf::Device { .. });
    let adaptive = spec.is_adaptive();
    let chain_n = if adaptive { avail } else { spec.chain(avail) };
    if chain_n == 0 {
        return Ok((Vec::new(), None));
    }
    if let Some(&anchor) = tokens.last() {
        warm_solo_ple(target, slot, start, anchor, &[]);
    }
    let outs = crate::mtp_draft::run_solo_taps(
        target,
        drafter,
        (slot, start_pos),
        tokens,
        (taps, dual_stride),
        wants,
        !gpu,
    );
    let outs = sync_adopt(target, outs)?;
    let (tok0, lp0, mut hid) = read_last_ext(
        target,
        drafter,
        &outs,
        tokens.len(),
        chain_n > 1,
        vocab,
        adaptive,
    )?;
    let mut drafts = Vec::with_capacity(chain_n);
    let mut lps = Vec::with_capacity(chain_n);
    let mut prev_tok = tok0;
    drafts.push(prev_tok);
    if let Some(lp) = lp0 {
        lps.push(lp);
    }
    while drafts.len() < chain_n {
        if adaptive
            && !agree_sums_flag(
                target,
                spec.more((!lps.is_empty()).then_some(&lps), drafts.len()),
            )?
        {
            break;
        }
        if let Some(&anchor) = tokens.last() {
            warm_solo_ple(target, slot, start, anchor, &drafts);
        }
        let tok = [prev_tok];
        let pos = (start - 1 + drafts.len()) as u32;
        let step_out = drafter.run_taps(target, (slot, pos), &tok, hid.as_in(), wants, !gpu);
        let step_out = sync_adopt(target, step_out)?;
        let keep = drafts.len() + 1 < chain_n;
        let (next_tok, next_lp, next_hid) =
            read_last_ext(target, drafter, &step_out, 1, keep, vocab, adaptive)?;
        prev_tok = next_tok;
        drafts.push(prev_tok);
        if let Some(lp) = next_lp {
            lps.push(lp);
        }
        hid = next_hid;
    }
    let lp_slice = (!lps.is_empty()).then_some(lps.as_slice());
    let keep = spec.choose(lp_slice, drafts.len(), drafts.len());
    drafts.truncate(keep);
    lps.truncate(keep);
    if !drafts.is_empty()
        && let Some(&anchor) = tokens.last()
    {
        warm_solo_ple(target, slot, start, anchor, &drafts);
    }
    Ok((drafts, (!lps.is_empty()).then_some(lps)))
}

/// Per-stream drafted token lists, log-probs, and executed draft counts.
pub type BatchDrafts = (Vec<Vec<u32>>, Vec<Vec<f32>>, Vec<usize>);

type BatchStepOut = (Vec<u32>, Option<Vec<f32>>, Option<ChainHid>);

/// Unembeds headless batch rows and extracts optional chain states.
fn step_batch_ext(
    target: &mut dyn Hooks,
    drafter: &MtpDrafter,
    outputs: &[Slot],
    rows: &[usize],
    (keep_chain, contiguous, vocab, adaptive): (bool, bool, Option<usize>, bool),
) -> Result<BatchStepOut, Error> {
    let (sample_w, chain_w) = (drafter.unembed_width(), drafter.tap_width());
    let n = rows.len();
    let need_s = if contiguous {
        n.checked_mul(sample_w).ok_or(Error::Rows)
    } else {
        rows_need(rows, sample_w)
    };
    let need_c = rows_need(rows, chain_w);
    let (sample_slot, chain_slot, need_s, need_c, base) =
        prep_output_slots(target, drafter, outputs, need_s, need_c, keep_chain)?;
    let same = outputs.len() == 1;
    let mut host_sample = None;
    let (ids, lps) = if all_ranks(target, base.is_some())? {
        let base = base.expect("device address");
        let res = if contiguous {
            target.pick_hidden_ext(Some(base), None, n, vocab, adaptive)
        } else {
            let addrs: Vec<u64> = rows
                .iter()
                .map(|&r| base + (r * sample_w * 4) as u64)
                .collect();
            target.pick_hidden_rows(&addrs, vocab, adaptive)
        };
        let res = res.and_then(|(ids, lps)| {
            if ids.len() < n || lps.as_ref().is_some_and(|v| v.len() < n) {
                return Err(Error::Rows);
            }
            Ok((ids, lps))
        });
        sync_adopt(target, res)?
    } else {
        let floats = sync_adopt(
            target,
            drafter
                .read_floats(sample_slot)
                .and_then(|f| (f.len() >= need_s).then_some(f).ok_or(Error::Rows)),
        )?;
        let res = if contiguous {
            let r = target
                .pick_hidden_ext(None, Some(&floats[..n * sample_w]), n, vocab, adaptive)
                .and_then(|(ids, lps)| {
                    if ids.len() < n || lps.as_ref().is_some_and(|v| v.len() < n) {
                        return Err(Error::Rows);
                    }
                    Ok((ids, lps))
                });
            sync_adopt(target, r)?
        } else {
            let mut ids = Vec::with_capacity(n);
            let mut lps = adaptive.then(|| Vec::with_capacity(n));
            for &r in rows {
                let row = &floats[r * sample_w..(r + 1) * sample_w];
                let p = target
                    .pick_hidden_ext(None, Some(row), 1, vocab, adaptive)
                    .and_then(|(id, lp)| {
                        if id.is_empty() || lp.as_ref().is_some_and(Vec::is_empty) {
                            return Err(Error::Rows);
                        }
                        Ok((id, lp))
                    });
                let (id, lp) = sync_adopt(target, p)?;
                ids.push(id[0]);
                match (&mut lps, lp) {
                    (Some(dst), Some(src)) => dst.push(src[0]),
                    _ => lps = None,
                }
            }
            (ids, lps)
        };
        if same && keep_chain {
            host_sample = Some(floats);
        }
        res
    };
    let chain: Result<Option<ChainHid>, Error> = if !keep_chain {
        Ok(None)
    } else if let Some(floats) = host_sample {
        if floats.len() < need_c {
            Err(Error::Rows)
        } else {
            Ok(Some(ChainHid::Host(
                rows.iter()
                    .map(|&r| floats[r * chain_w..(r + 1) * chain_w].to_vec())
                    .collect(),
            )))
        }
    } else {
        ChainHid::read(drafter, chain_slot, rows, chain_w).map(Some)
    };
    let chain = sync_adopt(target, chain)?;
    Ok((ids, lps, chain))
}

/// Runs batched headless MTP drafting with per-slot caps and compaction.
pub fn draft_batch_headless(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    jobs: &[MtpJob<'_>],
    (taps, dual_stride): (&TapsBuf, Option<(usize, usize)>),
    (caps, specs, vocab): (&[usize], &[SpecLen], Option<usize>),
    (load, hold): (Option<&LoadDepth>, ProbeHold),
) -> Result<BatchDrafts, Error> {
    let n = jobs.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    let max_cap = caps.iter().take(n).copied().max().unwrap_or(0);
    let gpu = matches!(taps, TapsBuf::Device { .. });
    if max_cap == 0 {
        let r = run_first_batch(target, drafter, jobs, taps, dual_stride, Wants::NONE, true);
        let _ = sync_adopt(target, r)?;
        return Ok((vec![Vec::new(); n], vec![Vec::new(); n], vec![0; n]));
    }
    let wants = drafter.wants();
    let adaptive = specs.len() == n && specs.iter().all(SpecLen::is_adaptive);
    warm_batch_ple(target, jobs, None);
    let first = run_first_batch(target, drafter, jobs, taps, dual_stride, wants, !gpu);
    let (first_out, end_rows) = sync_adopt(target, first)?;
    let mut out: Vec<Vec<u32>> = (0..n).map(|i| Vec::with_capacity(caps[i])).collect();
    let mut lps: Vec<Vec<f32>> = (0..n).map(|i| Vec::with_capacity(caps[i])).collect();
    let mut active: Vec<usize> = (0..n).filter(|&i| caps[i] >= 1).collect();
    let active_rows: Vec<usize> = active.iter().map(|&i| end_rows[i]).collect();
    let need_chain = active.iter().any(|&i| caps[i] >= 2);
    let (ids, lp_opt, mut cur_hid) = step_batch_ext(
        target,
        drafter,
        &first_out,
        &active_rows,
        (need_chain, false, vocab, adaptive),
    )?;
    for (pos, &i) in active.iter().enumerate() {
        out[i].push(ids[pos]);
        if let Some(v) = lp_opt.as_ref() {
            lps[i].push(v[pos]);
        }
    }
    for step in 1..max_cap {
        let mut next: Vec<(usize, usize)> = if adaptive
            && n == 1
            && !specs[0].more((!lps[0].is_empty()).then_some(&lps[0]), step)
        {
            Vec::new()
        } else {
            active
                .iter()
                .enumerate()
                .filter(|&(_, &i)| {
                    step < caps[i]
                        && (!adaptive
                            || n == 1
                            || hold == ProbeHold::All
                            || specs[i].cond(step, lps[i].last().copied()) >= 0.25)
                })
                .map(|(pos, &i)| (pos, i))
                .collect()
        };
        if adaptive && n > 1 && hold != ProbeHold::All && !next.is_empty() {
            let cur_d: Vec<usize> = out.iter().map(Vec::len).collect();
            let next_ids: Vec<usize> = next.iter().map(|&(_, i)| i).collect();
            if !batch_should_chain(specs, &cur_d, &lps, &next_ids, load) {
                next.clear();
            }
        }
        if adaptive {
            let ids: Vec<u32> = next.iter().map(|&(_, i)| i as u32).collect();
            agree_sums_u32s(target, &ids)?;
        }
        if next.is_empty() {
            break;
        }
        warm_batch_ple(target, jobs, Some(&out));
        let hid = cur_hid.as_ref().expect("chained hidden state");
        let toks: Vec<[u32; 1]> = next.iter().map(|&(_, i)| [out[i][step - 1]]).collect();
        let step_spans: Vec<MtpSpan<'_>> = next
            .iter()
            .enumerate()
            .map(|(k, &(pos, i))| MtpSpan {
                slot: jobs[i].slot,
                start_pos: (jobs[i].new_start - 1 + step) as u32,
                tokens: &toks[k],
                hidden: hid.at(pos),
            })
            .collect();
        let outs = drafter.run_batch(target, &step_spans, wants, !gpu);
        let outs = sync_adopt(target, outs)?;
        let seq_rows: Vec<usize> = (0..next.len()).collect();
        let need_more = next.iter().any(|&(_, i)| step + 1 < caps[i]);
        let (ids, lp_opt, next_hid) = step_batch_ext(
            target,
            drafter,
            &outs,
            &seq_rows,
            (need_more, true, vocab, adaptive),
        )?;
        for (k, &(_, i)) in next.iter().enumerate() {
            out[i].push(ids[k]);
            if let Some(v) = lp_opt.as_ref() {
                lps[i].push(v[k]);
            }
        }
        active = next.into_iter().map(|(_, i)| i).collect();
        cur_hid = next_hid;
    }
    let executed: Vec<usize> = out.iter().map(Vec::len).collect();
    if adaptive {
        for (i, k) in prune_batch_depths(specs, &executed, &lps, load, hold)
            .into_iter()
            .enumerate()
        {
            out[i].truncate(k);
            lps[i].truncate(k);
        }
    }
    agree_batch_drafts(target, out.iter().map(Vec::as_slice))?;
    if out.iter().any(|v| !v.is_empty()) {
        warm_batch_ple(target, jobs, Some(&out));
    }
    Ok((out, lps, executed))
}

/// Feeds deferred `(tokens, taps)` chunks into `drafter` for `slot`.
pub fn flush_mtp(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    (slot, mut pos0): (u32, u32),
    (tokens, taps): (&[u32], &[f32]),
    chunk: usize,
    want_tok: bool,
) -> Result<Option<u32>, Error> {
    if tokens.is_empty() {
        return Ok(None);
    }
    let width = drafter.hidden();
    let wants = if want_tok {
        drafter.wants()
    } else {
        Wants::NONE
    };
    let mut off = 0usize;
    let mut last_tok = None;
    while off < tokens.len() {
        let len = (tokens.len() - off).min(chunk);
        let last = off + len == tokens.len();
        let h = &taps[off * width..(off + len) * width];
        let outs = drafter.run_taps(
            target,
            (slot, pos0),
            &tokens[off..off + len],
            TapsIn::Host(h),
            if last { wants } else { Wants::NONE },
            true,
        );
        let outs = sync_adopt(target, outs)?;
        if want_tok && last {
            last_tok = Some(if drafter.has_head() {
                let ids = sync_adopt(
                    target,
                    outs.first()
                        .copied()
                        .ok_or(Error::Rows)
                        .and_then(|s| drafter.ids(s))
                        .and_then(|v| (!v.is_empty()).then_some(v).ok_or(Error::Rows)),
                )?;
                ids[0]
            } else {
                read_last_ext(target, drafter, &outs, len, false, None, false)?.0
            });
        }
        pos0 += len as u32;
        off += len;
    }
    Ok(last_tok)
}
