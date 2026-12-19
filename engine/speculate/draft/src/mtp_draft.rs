//! Native MTP drafter: one-layer MLA runner and draft steps.

mod kv;

use crate::DraftProbe;
pub(crate) use crate::mtp_headless::take_cols;
use crate::mtp_headless::{
    ChainHid, all_ranks, draft_batch_headless, draft_mtp_headless, mtp_buckets, mtp_row_bucket,
    pad_tail, push_picks, row_lp, run_first_batch,
};
use crate::spec_len::SpecLen;
use crate::speculate::D2dCopy;
use crate::speculate::{DraftCore, draft_methods};
use tessera_engine_comm::Transport;
use tessera_engine_hooks::{
    Error, Hooks, Lanes, Place, TapsBuf, TapsIn, context_bucket, open_rank,
};
use tessera_graph::DimName::{Context, Hidden, Picks, Rows, Segments, Seqs};
use tessera_graph::{Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::{Recipe, Settings, Slot, Wants, Weight};
use tessera_models::mtp;
use tessera_run::{Run, open};
use tessera_speculate_core::follow::sync_adopt;

/// One session's rows fed to a batched MTP launch.
pub struct MtpSpan<'a> {
    pub slot: u32,
    pub start_pos: u32,
    pub tokens: &'a [u32],
    pub hidden: TapsIn<'a>,
}

/// One sequence job handed to batched MTP drafting.
pub struct MtpJob<'a> {
    pub slot: u32,
    pub old_start: u32,
    pub new_start: usize,
    pub tokens: &'a [u32],
    pub tap_row_off: usize,
}

/// Top-k confidence width when the MTP graph exposes it.
fn mtp_conf_k(graph: &Graph) -> Option<usize> {
    let entry = graph.entries.first()?;
    let cands = entry.outputs.iter().find(|o| o.role == Role::Candidates)?;
    let _picks = entry.outputs.iter().find(|o| o.role == Role::Picks)?;
    let k = graph
        .node(cands.node)
        .ty
        .shape
        .0
        .get(1)?
        .value(&graph.dims, &|_| None)? as usize;
    (k > 0).then_some(k)
}

/// Runs an MTP one-layer drafter with kept KV caches.
pub struct MtpDrafter {
    pub(crate) core: DraftCore,
    hidden: usize,
    unembed: usize,
    has_head: bool,
    has_ple: bool,
    conf_k: Option<usize>,
}

draft_methods!(MtpDrafter, full, solo);

impl MtpDrafter {
    /// Opens a compiled runner for an MTP stepper graph.
    pub fn open(
        graph: Graph,
        context: usize,
        recipe: &Recipe,
        settings: &Settings,
    ) -> Result<Self, Error> {
        let run = |plan| Ok(open(plan, settings)?);
        Self::placed(graph, context, recipe, settings, None, run)
    }

    /// Opens one rank of a TP-sharded MTP drafter.
    pub fn open_ranked<T: Transport + 'static>(
        graph: Graph,
        context: usize,
        (recipe, settings): (&Recipe, &Settings),
        mut place: Place,
        sums: T,
    ) -> Result<Self, Error> {
        place.rank = sums.rank();
        let grid = place.grid.take();
        place.settle(grid.as_deref(), &recipe.pins);
        let [run_sums, mut gate] = crate::Drafter::share_transport(Box::new(sums));
        let run = |plan| open_rank(plan, settings, run_sums, grid);
        let res = Self::placed(graph, context, recipe, settings, Some(&place), run);
        crate::launch::agree_open_rank(Some(&mut gate), res, Self::open_sig)
    }

    pub(crate) fn open_sig(&self) -> (&DraftCore, [u64; 4]) {
        let flags = u64::from(self.has_head) | (u64::from(self.has_ple) << 1);
        (
            &self.core,
            [
                self.hidden as u64,
                self.unembed as u64,
                flags,
                self.conf_k.map_or(0, |k| k as u64 + 1),
            ],
        )
    }

    /// Maps slot zero linearly and agrees solo context and config.
    pub fn map_solo_cap(
        &mut self,
        target: &mut dyn Hooks,
        limit: usize,
        bad: bool,
        depth: usize,
    ) -> Result<usize, Error> {
        let s = self.open_sig().1;
        self.core
            .map_solo_cap(target, limit, bad, &[s[0], s[1], s[2], s[3], depth as u64])
    }

    fn placed(
        graph: Graph,
        context: usize,
        recipe: &Recipe,
        settings: &Settings,
        place: Option<&Place>,
        run: impl FnOnce(tessera_lower::Plan) -> Result<Box<dyn Run>, Error>,
    ) -> Result<Self, Error> {
        if context < 2 {
            return Err(Error::Rows);
        }
        tessera_run::configure(settings);
        let has_head = graph.entries[0]
            .outputs
            .iter()
            .any(|o| o.role == Role::Tokens);
        let graph = if has_head {
            tessera_graph::trim(&graph, 0)?
        } else {
            graph
        };
        let graph = match place {
            Some(place) => {
                let shares = recipe.pins.shares(&graph);
                let sharded = mtp::shard(&graph, &place.parts, &shares, place.moe)?;
                place.log_whole(&graph, "mtp ", &sharded.whole);
                place.resolve(sharded.graph, &recipe.sums)
            }
            None => graph,
        };
        let port_width = |ty: &tessera_graph::TensorType| {
            ty.shape
                .0
                .last()
                .and_then(|d| d.value(&graph.dims, &|_| None))
                .map(|n| n as usize)
        };
        let hidden = graph.entries[0]
            .inputs
            .iter()
            .find(|p| p.role == Role::Taps)
            .and_then(|p| port_width(&p.ty))
            .ok_or(Error::Taps)?;
        let unembed = graph.entries[0]
            .outputs
            .iter()
            .find(|o| o.role == Role::Taps)
            .and_then(|o| port_width(&graph.node(o.node).ty))
            .or_else(|| {
                graph
                    .dims
                    .iter()
                    .find(|d| d.name == Hidden)
                    .map(|d| d.size.max() as usize)
            })
            .ok_or(Error::Taps)?;
        let has_ple = graph.entries[0].inputs.iter().any(|p| p.role == Role::Ple);
        let conf_k = mtp_conf_k(&graph);
        let wants = if has_head {
            Wants::roles(&graph, 0, &[Role::Tokens, Role::Taps])
        } else {
            Wants::role(&graph, 0, Role::Taps)
        };
        let core = DraftCore::open(
            graph, context, 1, wants, recipe, settings, place, "mtp", run,
        )?;
        Ok(Self {
            core,
            hidden,
            unembed,
            has_head,
            has_ple,
            conf_k,
        })
    }

    pub fn has_head(&self) -> bool {
        self.has_head
    }

    /// Whether the MTP drafter graph consumes PLE rows.
    pub fn has_ple(&self) -> bool {
        self.has_ple
    }

    /// Top-k confidence width when the MTP graph exposes it.
    pub fn conf_k(&self) -> Option<usize> {
        self.conf_k
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    /// Input and chained tap row width of this drafter.
    pub fn tap_width(&self) -> usize {
        self.hidden
    }

    /// Sample hidden row width passed to target unembed.
    pub fn unembed_width(&self) -> usize {
        self.unembed
    }

    /// Read-only access to the drafter's paged KV map.
    pub fn lanes(&self) -> Option<&Lanes> {
        self.core.lanes.as_ref()
    }

    pub fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        self.core.lanes.as_mut()
    }

    pub fn min_pool_pages(&self) -> usize {
        self.core.min_pool_pages
    }

    pub fn max_pool_pages(&self) -> usize {
        self.core.max_pool_pages
    }

    pub fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        self.core.resize_kv_pool(target_pages)
    }

    /// Number of cached plan hits in the MTP drafter.
    pub fn plan_hits(&self) -> usize {
        self.core.plans.hits
    }

    /// Monotonic count of cold plan, compile, alloc, and capture events.
    pub fn cold_events(&self) -> u64 {
        self.core.runner.cold_events()
    }

    /// Whether the active plan runs a step on `lane`.
    pub fn has_lane(&self, lane: u8) -> bool {
        self.core.runner.plan().steps.iter().any(|s| s.lane == lane)
    }

    /// Runs one tapped step and returns every tap output tensor.
    pub fn step_taps(
        &mut self,
        target: &mut dyn Hooks,
        pos: u32,
        tokens: &[u32],
        hidden: &[f32],
    ) -> Result<Vec<Vec<f32>>, Error> {
        let w = Wants::role(&self.core.graph, 0, Role::Taps);
        let o = self.run_taps(target, (0, pos), tokens, TapsIn::Host(hidden), w, true)?;
        o.into_iter().map(|s| self.read_floats(s)).collect()
    }

    /// Takes the accumulated kernel profile from the MTP drafter.
    pub fn take_profile(&mut self) -> Option<tessera_run::Profile> {
        self.core.runner.take_profile()
    }

    /// Warms MTP drafter plans across decode and catchup row buckets.
    pub fn warm(&mut self, max_rows: usize) -> Result<(), Error> {
        let _trim = tessera_run::TrimGuard;
        let cap = mtp_row_bucket(max_rows.min(self.core.context)).min(self.core.context);
        let mut want_list = vec![Wants::NONE, self.wants()];
        want_list.extend(self.wants_conf().map(|(w, _)| w));
        let (mut plans, mut jobs) = (Vec::new(), Vec::new());
        let c = &mut self.core;
        for filled in mtp_buckets(cap).into_iter().rev() {
            for &wants in &want_list {
                let cap_p = match self.has_head && wants != Wants::NONE {
                    true => mtp_row_bucket(c.slots.min(filled)).min(filled),
                    false => 1,
                };
                for picks in mtp_buckets(cap_p) {
                    let sizes = [
                        (Seqs, c.slots as u64),
                        (Rows, filled as u64),
                        (Context, context_bucket(filled, c.context)),
                        (Segments, 1),
                        (Picks, picks as u64),
                    ];
                    let sz = &sizes[..if self.has_head { 5 } else { 4 }];
                    let (p, _) = c.plans.wanting_shared(
                        &c.graph,
                        0,
                        wants,
                        sz,
                        &[Context, Segments],
                        &c.device,
                    )?;
                    c.runner.gather(&p, &mut jobs);
                    plans.push(p);
                }
            }
        }
        c.runner.build(jobs)?;
        for plan in plans {
            c.runner.replan_shared(plan)?;
        }
        Ok(())
    }

    /// Peak bytes this MTP drafter needs across launches.
    pub fn peak_bytes(&self, depth: usize, pre: Option<usize>) -> u64 {
        let p = self.core.peak_bytes(self.wants(), depth + 1, pre);
        self.wants_conf()
            .map_or(p, |(w, _)| p.max(self.core.peak_bytes(w, depth + 1, pre)))
    }

    /// Graph, wants, dimensions and device for offline lowering probes.
    pub fn probe_parts(&self) -> DraftProbe<'_> {
        DraftProbe {
            graph: &self.core.graph,
            wants: self.wants(),
            slots: self.core.slots,
            context: self.core.context,
            block: 1,
            cost: &self.core.device,
            name: self.core.runner.device(),
        }
    }

    pub fn wants(&self) -> Wants {
        if self.has_head {
            Wants::roles(&self.core.graph, 0, &[Role::Tokens, Role::Taps])
        } else {
            Wants::role(&self.core.graph, 0, Role::Taps)
        }
    }

    pub(crate) fn wants_conf(&self) -> Option<(Wants, usize)> {
        let k = self.conf_k?;
        let wants = Wants::roles(
            &self.core.graph,
            0,
            &[Role::Taps, Role::Candidates, Role::Picks],
        );
        Some((wants, k))
    }

    fn exec_mtp(
        &mut self,
        target: &mut dyn Hooks,
        dims: [usize; 4],
        feeds: &[Option<Tensor>],
        d2d: &[D2dCopy],
        wants: Wants,
        wait: bool,
    ) -> Result<Vec<Slot>, Error> {
        let [filled, max_end, segments, picks] = dims;
        let sizes = [
            (Seqs, self.core.slots as u64),
            (Rows, filled as u64),
            (Context, context_bucket(max_end, self.core.effective_ctx())),
            (Segments, segments as u64),
            (Picks, picks as u64),
        ];
        let n_dim = if self.has_head { 5 } else { 4 };
        self.core
            .exec_tap_synced(Some(target), feeds, d2d, &sizes[..n_dim], wants, wait)
    }

    pub fn run_taps(
        &mut self,
        target: &mut dyn Hooks,
        (slot, start_pos): (u32, u32),
        tokens: &[u32],
        hidden: TapsIn<'_>,
        wants: Wants,
        wait: bool,
    ) -> Result<Vec<Slot>, Error> {
        let span = MtpSpan {
            slot,
            start_pos,
            tokens,
            hidden,
        };
        self.run_batch(target, &[span], wants, wait)
    }

    /// Runs one batched MTP pass across session spans.
    pub fn run_batch(
        &mut self,
        target: &mut dyn Hooks,
        spans: &[MtpSpan<'_>],
        wants: Wants,
        wait: bool,
    ) -> Result<Vec<Slot>, Error> {
        let m: usize = spans.iter().map(|s| s.tokens.len()).sum();
        if m == 0 {
            return Err(Error::Rows);
        }
        let ctx = self.core.effective_ctx();
        let mut max_end = 0usize;
        for s in spans {
            if s.tokens.is_empty() {
                return Err(Error::Rows);
            }
            let end = s.start_pos as usize + s.tokens.len();
            if s.slot as usize >= self.core.slots || end > ctx {
                return Err(Error::RowPlace);
            }
            max_end = max_end.max(end);
        }
        let filled = mtp_row_bucket(m).min(ctx);
        let mut tok_buf = Vec::with_capacity(filled);
        let mut pos_buf = Vec::with_capacity(filled);
        let mut slot_buf = Vec::with_capacity(filled);
        let mut scale_buf = Vec::with_capacity(filled);
        for s in spans {
            for (i, &t) in s.tokens.iter().enumerate() {
                let p = s.start_pos + i as u32;
                tok_buf.push(t);
                pos_buf.push(p);
                slot_buf.push(s.slot);
                scale_buf.push(if p == 0 { 0.0 } else { 1.0 });
            }
        }
        pad_tail(&mut tok_buf, filled);
        pad_tail(&mut pos_buf, filled);
        pad_tail(&mut slot_buf, filled);
        pad_tail(&mut scale_buf, filled);
        let all_dev = spans
            .iter()
            .all(|s| matches!(s.hidden, TapsIn::Device { .. }));
        let mut d2d = Vec::new();
        let hid_tensor = if all_dev {
            let mut off = 0usize;
            for (idx, s) in spans.iter().enumerate() {
                let TapsIn::Device { addr, rows, stride } = s.hidden else {
                    unreachable!();
                };
                if rows != s.tokens.len() {
                    return Err(Error::Rows);
                }
                let is_last_span = idx + 1 == spans.len();
                if stride > self.hidden {
                    for r in 0..rows {
                        d2d.push(D2dCopy {
                            input: 3,
                            src: addr + (r * stride * 4) as u64,
                            dst_row: off + r,
                            rows: 1,
                            pad_to: if is_last_span && r + 1 == rows {
                                filled
                            } else {
                                0
                            },
                            width: self.hidden,
                        });
                    }
                } else {
                    d2d.push(D2dCopy {
                        input: 3,
                        src: addr,
                        dst_row: off,
                        rows,
                        pad_to: if is_last_span { filled } else { 0 },
                        width: self.hidden,
                    });
                }
                off += rows;
            }
            None
        } else {
            let mut hid_buf = Vec::with_capacity(filled * self.hidden);
            for s in spans {
                let TapsIn::Host(h) = s.hidden else {
                    return Err(Error::Rows);
                };
                if h.len() != s.tokens.len() * self.hidden {
                    return Err(Error::Rows);
                }
                hid_buf.extend_from_slice(h);
            }
            let last_start = (m - 1) * self.hidden;
            let last_hid = hid_buf[last_start..last_start + self.hidden].to_vec();
            for _ in m..filled {
                hid_buf.extend_from_slice(&last_hid);
            }
            Some(Tensor::f32(vec![filled, self.hidden], hid_buf))
        };
        let ple = if self.has_ple {
            let got = target
                .fill_ple_tokens(&tok_buf[..m], filled)
                .and_then(|o| o.ok_or(Error::Rows));
            Some(sync_adopt(target, got)?)
        } else {
            None
        };
        let mut feeds = vec![
            Some(Tensor::u32(vec![filled], tok_buf)),
            Some(Tensor::u32(vec![filled], pos_buf)),
            Some(Tensor::u32(vec![filled], slot_buf)),
            hid_tensor,
            Some(Tensor::f32(vec![filled, 1], scale_buf)),
        ];
        if let Some(ple) = ple {
            feeds.push(Some(ple));
        }
        let picks_n = push_picks(self.has_head, wants, &mut feeds, || {
            let mut off = 0usize;
            spans
                .iter()
                .map(|s| {
                    off += s.tokens.len();
                    (off - 1) as u32
                })
                .collect()
        });
        self.exec_mtp(
            target,
            [filled, max_end, spans.len(), picks_n],
            &feeds,
            &d2d,
            wants,
            wait,
        )
    }

    /// Runs one chained MTP step from device buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_chain_batch(
        &mut self,
        target: &mut dyn Hooks,
        slots: &[u32],
        positions: &[u32],
        tok_addrs: &[u64],
        hid_addrs: &[u64],
        wants: Wants,
        wait: bool,
    ) -> Result<Vec<Slot>, Error> {
        let m = slots.len();
        if m == 0 || positions.len() != m || tok_addrs.len() != m || hid_addrs.len() != m {
            return Err(Error::Rows);
        }
        let ctx = self.core.effective_ctx();
        let mut max_end = 0usize;
        for (&slot, &pos) in slots.iter().zip(positions) {
            if slot as usize >= self.core.slots || pos as usize + 1 > ctx {
                return Err(Error::RowPlace);
            }
            max_end = max_end.max(pos as usize + 1);
        }
        let filled = mtp_row_bucket(m).min(ctx);
        let mut pos_buf = Vec::with_capacity(filled);
        let mut slot_buf = Vec::with_capacity(filled);
        let mut scale_buf = Vec::with_capacity(filled);
        let mut d2d = Vec::with_capacity(m * 2);
        for i in 0..m {
            let p = positions[i];
            pos_buf.push(p);
            slot_buf.push(slots[i]);
            scale_buf.push(if p == 0 { 0.0f32 } else { 1.0f32 });
            let pad = if i + 1 == m { filled } else { 0 };
            d2d.push(D2dCopy {
                input: 3,
                src: hid_addrs[i],
                dst_row: i,
                rows: 1,
                pad_to: pad,
                width: self.hidden,
            });
            d2d.push(D2dCopy {
                input: 0,
                src: tok_addrs[i],
                dst_row: i,
                rows: 1,
                pad_to: pad,
                width: 1,
            });
        }
        pad_tail(&mut pos_buf, filled);
        pad_tail(&mut slot_buf, filled);
        pad_tail(&mut scale_buf, filled);
        let mut feeds = vec![
            None,
            Some(Tensor::u32(vec![filled], pos_buf)),
            Some(Tensor::u32(vec![filled], slot_buf)),
            None,
            Some(Tensor::f32(vec![filled, 1], scale_buf)),
        ];
        let picks_n = push_picks(self.has_head, wants, &mut feeds, || (0..m as u32).collect());
        self.exec_mtp(
            target,
            [filled, max_end, m, picks_n],
            &feeds,
            &d2d,
            wants,
            wait,
        )
    }

    pub(crate) fn ids(&self, slot: Slot) -> Result<Vec<u32>, Error> {
        Ok(self.core.runner.ids(slot)?)
    }

    pub(crate) fn read_floats(&self, slot: Slot) -> Result<Vec<f32>, Error> {
        let raw = self.core.runner.read(slot)?;
        Ok(raw.floats().map_err(tessera_run::Error::from)?.to_vec())
    }

    pub(crate) fn address(&self, slot: Slot) -> Option<u64> {
        self.core.runner.address(slot)
    }
}

/// Runs batched first-form MTP plus shared chain steps for `jobs`.
pub fn draft_mtp_batch(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    jobs: &[MtpJob<'_>],
    taps: &TapsBuf,
    dual_stride: Option<(usize, usize)>,
    chain_n: usize,
) -> Result<Vec<Vec<u32>>, Error> {
    let n = jobs.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if !drafter.has_head() {
        let (caps, hold) = (
            vec![chain_n; n],
            tessera_speculate_core::spec_len::ProbeHold::None,
        );
        return draft_batch_headless(
            target,
            drafter,
            jobs,
            (taps, dual_stride),
            (&caps, &[], None),
            (None, hold),
        )
        .map(|(out, _, _)| out);
    }
    if chain_n == 0 {
        let r = run_first_batch(target, drafter, jobs, taps, dual_stride, Wants::NONE, true);
        let _ = sync_adopt(target, r)?;
        return Ok(vec![Vec::new(); n]);
    }
    let (hidden, wants) = (drafter.hidden(), drafter.wants());
    let dev_taps = match *taps {
        TapsBuf::Device { slot, .. } => target.runner().address(slot).map(|base| (slot, base)),
        TapsBuf::Host(_) => None,
    };
    let can_gpu_chain = all_ranks(
        target,
        chain_n >= 2
            && !drafter.has_ple()
            && dev_taps.is_some_and(|(slot, _)| {
                n.checked_mul(chain_n - 1)
                    .and_then(|x| x.checked_mul(4))
                    .is_some_and(|b| slot.bytes() >= b)
            }),
    )?;
    let first = run_first_batch(
        target,
        drafter,
        jobs,
        taps,
        dual_stride,
        wants,
        !can_gpu_chain,
    );
    let (first_out, end_rows) = sync_adopt(target, first)?;
    let gpu_addrs = dev_taps.and_then(|tap| {
        let (&s0, &s1) = (first_out.first()?, first_out.get(1)?);
        let need_hid = crate::mtp_headless::rows_need(&end_rows, hidden).ok()?;
        if !crate::mtp_headless::slot_fits_elems(s0, "u32", n)
            || !crate::mtp_headless::slot_fits_elems(s1, "f32", need_hid)
        {
            return None;
        }
        Some((tap, (drafter.address(s0)?, drafter.address(s1)?)))
    });
    if all_ranks(target, can_gpu_chain && gpu_addrs.is_some())? {
        let ((tap_slot, tap_addr), (o0, o1)) = gpu_addrs.expect("gpu chain addrs");
        let slots: Vec<u32> = jobs.iter().map(|j| j.slot).collect();
        let mut tok_addrs: Vec<u64> = (0..n).map(|i| o0 + (i * 4) as u64).collect();
        let mut hid_addrs: Vec<u64> = end_rows
            .iter()
            .map(|&r| o1 + (r * hidden * 4) as u64)
            .collect();
        let mut last_out = first_out[0];
        for step in 1..chain_n {
            let copied = (|| -> Result<(Vec<u64>, Vec<u32>), Error> {
                let (mut saved, mut pos) = (Vec::with_capacity(n), Vec::with_capacity(n));
                for (i, j) in jobs.iter().enumerate() {
                    let off = ((step - 1) * n + i) * 4;
                    target.copy_from(tap_slot, off, tok_addrs[i], 4)?;
                    saved.push(tap_addr + off as u64);
                    pos.push((j.new_start - 1 + step) as u32);
                }
                Ok((saved, pos))
            })();
            let (saved_addrs, positions) = sync_adopt(target, copied)?;
            let wait = step + 1 == chain_n;
            let outs = drafter.run_chain_batch(
                target,
                &slots,
                &positions,
                &saved_addrs,
                &hid_addrs,
                wants,
                wait,
            );
            let outs = sync_adopt(target, outs)?;
            last_out = sync_adopt(target, outs.first().copied().ok_or(Error::Rows))?;
            if !wait {
                let next = (|| -> Result<(u64, u64), Error> {
                    let need_step = n.checked_mul(hidden).ok_or(Error::Rows)?;
                    let (&s0, &s1) = (
                        outs.first().ok_or(Error::Rows)?,
                        outs.get(1).ok_or(Error::Rows)?,
                    );
                    if !crate::mtp_headless::slot_fits_elems(s0, "u32", n)
                        || !crate::mtp_headless::slot_fits_elems(s1, "f32", need_step)
                    {
                        return Err(Error::Rows);
                    }
                    let a0 = drafter
                        .address(s0)
                        .ok_or(tessera_run::Error::Unaddressed(0))?;
                    let a1 = drafter
                        .address(s1)
                        .ok_or(tessera_run::Error::Unaddressed(0))?;
                    Ok((a0, a1))
                })();
                let (next0, next1) = sync_adopt(target, next)?;
                for i in 0..n {
                    tok_addrs[i] = next0 + (i * 4) as u64;
                    hid_addrs[i] = next1 + (i * hidden * 4) as u64;
                }
            }
        }
        let read = target
            .runner()
            .held()
            .read_u32s(tap_slot, (chain_n - 1) * n)
            .map_err(Error::from)
            .and_then(|s| {
                let f = drafter.ids(last_out)?;
                if s.len() < (chain_n - 1) * n || f.len() < n {
                    return Err(Error::Rows);
                }
                Ok((s, f))
            });
        let (saved, final_ids) = sync_adopt(target, read)?;
        let out: Vec<Vec<u32>> = (0..n)
            .map(|i| {
                (0..chain_n - 1)
                    .map(|s| saved[s * n + i])
                    .chain([final_ids[i]])
                    .collect()
            })
            .collect();
        return Ok(out);
    }
    let ids = sync_adopt(
        target,
        first_out
            .first()
            .copied()
            .ok_or(Error::Rows)
            .and_then(|s| drafter.ids(s))
            .and_then(|v| (v.len() >= n).then_some(v).ok_or(Error::Rows)),
    )?;
    let mut out: Vec<Vec<u32>> = (0..n).map(|i| vec![ids[i]]).collect();
    if chain_n == 1 {
        return Ok(out);
    }
    let seq_rows: Vec<usize> = (0..n).collect();
    let hid = first_out
        .get(1)
        .copied()
        .ok_or(Error::Rows)
        .and_then(|s| ChainHid::read(drafter, s, &end_rows, hidden));
    let mut hid = sync_adopt(target, hid)?;
    for step in 1..chain_n {
        let toks: Vec<[u32; 1]> = out.iter().map(|v| [*v.last().unwrap()]).collect();
        let span = |(i, j): (usize, &MtpJob<'_>)| MtpSpan {
            slot: j.slot,
            start_pos: (j.new_start - 1 + step) as u32,
            tokens: &toks[i],
            hidden: hid.at(i),
        };
        let step_spans: Vec<MtpSpan<'_>> = jobs.iter().enumerate().map(span).collect();
        let outs = drafter.run_batch(target, &step_spans, wants, true);
        let outs = sync_adopt(target, outs)?;
        let step_ids = sync_adopt(
            target,
            outs.first()
                .copied()
                .ok_or(Error::Rows)
                .and_then(|s| drafter.ids(s))
                .and_then(|v| (v.len() >= n).then_some(v).ok_or(Error::Rows)),
        )?;
        for (dst, id) in out.iter_mut().zip(step_ids) {
            dst.push(id);
        }
        if step + 1 < chain_n {
            let next_hid = outs
                .get(1)
                .copied()
                .ok_or(Error::Rows)
                .and_then(|s| ChainHid::read(drafter, s, &seq_rows, hidden));
            hid = sync_adopt(target, next_hid)?;
        }
    }
    Ok(out)
}

/// Runs an MTP first-form pass plus adaptive chain steps.
#[allow(clippy::too_many_arguments)]
pub fn draft_mtp(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    spec: &SpecLen,
    slot: u32,
    start_pos: u32,
    tokens: &[u32],
    taps: &TapsBuf,
    dual_stride: Option<(usize, usize)>,
    start: usize,
    avail: usize,
    vocab: Option<usize>,
) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
    if avail == 0 {
        return Ok((Vec::new(), None));
    }
    if !drafter.has_head() {
        return draft_mtp_headless(
            target,
            drafter,
            spec,
            (slot, start_pos, start, avail),
            tokens,
            (taps, dual_stride),
            vocab,
        );
    }
    if spec.is_adaptive()
        && let Some((wants, k)) = drafter.wants_conf()
    {
        return draft_mtp_conf(
            target,
            drafter,
            spec,
            (slot, start_pos, start, avail),
            tokens,
            (taps, dual_stride),
            (wants, k),
        );
    }
    let chain_n = spec.chain(avail);
    let job = MtpJob {
        slot,
        old_start: start_pos,
        new_start: start,
        tokens,
        tap_row_off: 0,
    };
    let mut drafts = draft_mtp_batch(target, drafter, &[job], taps, dual_stride, chain_n)?
        .pop()
        .unwrap_or_default();
    let keep = spec.choose(None, drafts.len(), drafts.len());
    drafts.truncate(keep);
    Ok((drafts, None))
}

/// Slices optional dual-stride `taps` and runs one solo MTP pass.
pub(crate) fn run_solo_taps(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    (slot, start_pos): (u32, u32),
    tokens: &[u32],
    (taps, dual_stride): (&TapsBuf, Option<(usize, usize)>),
    wants: Wants,
    wait: bool,
) -> Result<Vec<Slot>, Error> {
    let hidden = drafter.hidden();
    let (col_off, stride) = dual_stride.unwrap_or((0, hidden));
    let host_slice = match taps {
        TapsBuf::Host(v) if col_off > 0 => {
            Some(take_cols(v, tokens.len(), stride, col_off, hidden))
        }
        _ => None,
    };
    let h = match (taps, host_slice.as_deref()) {
        (TapsBuf::Device { addr, .. }, _) => TapsIn::Device {
            addr: *addr + (col_off * 4) as u64,
            rows: tokens.len(),
            stride: if col_off > 0 { stride } else { 0 },
        },
        (TapsBuf::Host(_), Some(s)) => TapsIn::Host(s),
        (TapsBuf::Host(v), None) => TapsIn::Host(&v[..tokens.len() * hidden]),
    };
    drafter.run_taps(target, (slot, start_pos), tokens, h, wants, wait)
}

/// Confidence-gated adaptive MTP drafting with per-step early stop.
fn draft_mtp_conf(
    target: &mut dyn Hooks,
    drafter: &mut MtpDrafter,
    spec: &SpecLen,
    (slot, start_pos, start, avail): (u32, u32, usize, usize),
    tokens: &[u32],
    (taps, dual_stride): (&TapsBuf, Option<(usize, usize)>),
    (wants, k): (Wants, usize),
) -> Result<(Vec<u32>, Option<Vec<f32>>), Error> {
    let hidden = drafter.hidden();
    let outs = run_solo_taps(
        target,
        drafter,
        (slot, start_pos),
        tokens,
        (taps, dual_stride),
        wants,
        true,
    );
    let mut outs = sync_adopt(target, outs)?;
    let mut last_row = tokens.len() - 1;
    let cv = (|| -> Result<_, Error> {
        let (&s1, &s2) = (
            outs.get(1).ok_or(Error::Rows)?,
            outs.get(2).ok_or(Error::Rows)?,
        );
        let (c, v) = (drafter.ids(s1)?, drafter.read_floats(s2)?);
        if c.is_empty() || k == 0 || v.len() < k {
            return Err(Error::Rows);
        }
        Ok((c, v))
    })();
    let (cands, vals) = sync_adopt(target, cv)?;
    let mut drafts = Vec::with_capacity(avail);
    let mut lps = Vec::with_capacity(avail);
    let mut prev_tok = cands[0];
    drafts.push(prev_tok);
    lps.push(row_lp(&vals, 0, k));
    while drafts.len() < avail {
        let more = spec.more(Some(&lps), drafts.len());
        if !tessera_speculate_core::follow::agree_sums_flag(target, more)? {
            break;
        }
        let hid = outs
            .first()
            .copied()
            .ok_or(Error::Rows)
            .and_then(|s| ChainHid::read(drafter, s, &[last_row], hidden));
        let hid = sync_adopt(target, hid)?;
        let tok = [prev_tok];
        let pos = (start - 1 + drafts.len()) as u32;
        let step = drafter.run_taps(target, (slot, pos), &tok, hid.at(0), wants, true);
        outs = sync_adopt(target, step)?;
        last_row = 0;
        let cv = (|| -> Result<_, Error> {
            let (&s1, &s2) = (
                outs.get(1).ok_or(Error::Rows)?,
                outs.get(2).ok_or(Error::Rows)?,
            );
            let (c, v) = (drafter.ids(s1)?, drafter.read_floats(s2)?);
            if c.is_empty() || k == 0 || v.len() < k {
                return Err(Error::Rows);
            }
            Ok((c, v))
        })();
        let (cands, vals) = sync_adopt(target, cv)?;
        prev_tok = cands[0];
        drafts.push(prev_tok);
        lps.push(row_lp(&vals, 0, k));
    }
    let keep = spec.choose(Some(&lps), drafts.len(), drafts.len());
    drafts.truncate(keep);
    Ok((drafts, Some(lps)))
}
