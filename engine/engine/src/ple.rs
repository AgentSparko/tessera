//! Engine glue for host PLE embedding stores.

use crate::{PleStore, Row, ranks};
pub(crate) use tessera_engine_hooks::ple::owned_slice;
use tessera_engine_hooks::ple::{pack_f32_bytes, ple_is_owned, scatter_head_shards};
use tessera_graph::{DType, Role};
use tessera_mem::Tensor;

/// This rank's rows of an even `nf` split, if partial.
fn even_own_range(dev: &tessera_lower::Device, nf: usize) -> Option<(usize, usize)> {
    let p = dev.division();
    let each = p.rows(nf, 0).1;
    if each == 0 || !(1..p.ranks()).all(|r| p.rows(nf, r).1 == each) {
        return None;
    }
    let (first, count) = p.rows(nf, dev.rank as usize);
    (first > 0 || first + count < nf).then_some((first, first + count))
}

impl crate::Engine {
    /// Attaches a host PLE store for `Role::Ple` graphs.
    pub fn set_ple(&mut self, mut store: PleStore) {
        self.stateful |= store.is_stateful();
        let rank = self.device.rank as usize;
        let world = self.device.ranks();
        let sizing = self.runner.device().contains("sizing");
        if world > 1 && !sizing {
            store.set_rank_shard(rank, world);
        }
        self.ple_guard = None;
        if tessera_run::sizer::counting() {
            self.ple_guard = tessera_run::sizer::track_ple(store.host_bytes());
        }
        self.ple = Some(store);
    }

    /// Whether a host PLE store is attached.
    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }

    pub(crate) fn hint_next_ple_at(&mut self, rows: Vec<Row>, queue: bool) {
        if self.ple.is_none() {
            return;
        }
        if queue
            && self.is_lead()
            && let Some(ops) = &mut self.pending_state_ops
        {
            ops.retain(|op| !matches!(op, tessera_engine_hooks::StateOp::HintPle(..)));
            if let Some(first) = rows.first()
                && (first.slot as usize) < self.slots
            {
                let (slot, pos0) = (first.slot, first.position);
                let ok = u32::try_from(rows.len()).is_ok_and(|n| {
                    pos0.checked_add(n)
                        .is_some_and(|e| e as usize <= self.context)
                }) && rows
                    .iter()
                    .enumerate()
                    .all(|(i, r)| r.slot == slot && r.position == pos0 + i as u32);
                if ok {
                    let tokens = rows.iter().map(|r| r.token).collect();
                    ops.push(tessera_engine_hooks::StateOp::HintPle(slot, pos0, tokens));
                }
            }
        }
        if let Some(ple) = &mut self.ple {
            ple.set_hint(rows);
        }
    }

    /// Hints the next prefill chunk for background PLE prefetch.
    pub fn hint_next_ple(&mut self, rows: Vec<Row>) {
        self.hint_next_ple_at(rows, true);
    }

    fn owned_ple_range(
        &self,
        entry: usize,
        ple_feeds: &[usize],
        nf: usize,
    ) -> Option<(usize, usize)> {
        let (og, own_min) = self.owned.as_ref()?;
        if self.device.ranks() <= 1
            || *own_min == 0
            || nf < *own_min
            || ple_feeds.is_empty()
            || !ple_feeds.iter().all(|&p| ple_is_owned(og, entry, p))
        {
            return None;
        }
        even_own_range(&self.device, nf)
    }

    /// Warms the attached PLE cache for upcoming rows in background.
    pub fn warm_ple(&mut self, rows: Vec<crate::Row>) {
        if self.ple.is_none() || rows.is_empty() {
            return;
        }
        let filled = self.row_bucket_ctx().prompt(rows.len());
        let ple_ports: Vec<usize> = self.graph.entries[self.full]
            .inputs
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p.role == Role::Ple).then_some(i))
            .collect();
        let own = self.owned_ple_range(self.full, &ple_ports, filled);
        if let Some(ple) = &mut self.ple {
            ple.warm_rows_owned(&rows, own);
        }
    }

    /// Starts background prefetch for any queued prefill hint.
    pub(crate) fn start_ple_hint(
        &mut self,
        entry: usize,
        ple_feeds: &[usize],
        wants: tessera_lower::Wants,
        peek: bool,
    ) {
        if self.ple.is_none() {
            return;
        }
        let buckets = self.row_bucket_ctx();
        let hint_owned = self.device.ranks() > 1
            && self.owned.as_ref().is_some_and(|(og, _)| {
                !ple_feeds.is_empty() && ple_feeds.iter().all(|&p| ple_is_owned(og, entry, p))
            });
        let own_min = self.owned.as_ref().map_or(usize::MAX, |&(_, m)| m);
        let allow_split = entry == self.full && !peek;
        let can_zz = self.can_zigzag() && !peek;
        let zz_ratio = self.zigzag_ratio;
        let page = self.lanes.as_ref().map_or(8, |l| l.page);
        let (base, owned, split, split_owned) =
            (&self.graph, &self.owned, &self.split, &self.split_owned);
        let dev = &self.device;
        if let Some(ple) = &mut self.ple {
            ple.start_hint_inv(
                |n| buckets.prompt(n),
                |rows, nf| {
                    let own = (hint_owned && own_min != 0 && nf >= own_min)
                        .then(|| even_own_range(dev, nf))
                        .flatten();
                    let inv = if can_zz && nf == rows.len() && ranks::pool_aligned(rows, zz_ratio) {
                        let mut dummy = Vec::new();
                        let g = ranks::pick_graph(
                            (base, owned, split, split_owned),
                            dev,
                            allow_split,
                            nf,
                            &mut dummy,
                        );
                        let chunks = if split_owned
                            .as_ref()
                            .is_some_and(|(sg, _)| std::ptr::eq(g, sg))
                        {
                            2
                        } else if owned.as_ref().is_some_and(|(og, _)| std::ptr::eq(g, og)) {
                            1
                        } else {
                            0
                        };
                        if chunks > 0 && ranks::order_free(g, entry, wants) {
                            ranks::zigzag_order(nf, chunks, dev.division().ranks(), page, zz_ratio)
                                .map(|(_, inv)| inv)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    (own, inv)
                },
            );
        }
    }

    /// Completes `Role::Ple` feeds and uploads every entry input.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn feed_with_ple(
        &mut self,
        ple_feeds: &[usize],
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        feeds: &mut [Tensor],
    ) -> Result<std::time::Duration, crate::Error> {
        if ple_feeds.is_empty() {
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
            self.runner.feed(&views)?;
            return Ok(std::time::Duration::ZERO);
        }
        let slice_own = own.filter(|&(lo, hi)| lo < hi && hi <= filled).filter(|_| {
            let ins = &self.runner.plan().inputs;
            ple_feeds.iter().all(|&i| {
                ins.get(i).is_some_and(|s| {
                    s.form.block() == 1
                        && s.form.dtype() == DType::F32
                        && s.form.bytes(1) == 4
                        && filled > 0
                        && s.len.is_multiple_of(filled)
                })
            })
        });
        let world = self.device.ranks();
        let rank = self.device.rank as usize;
        let use_shard = slice_own.is_none()
            && inv.is_none()
            && self.control.is_some()
            && filled <= tessera_engine_hooks::ple::HEAD_SHARD_MAX_ROWS
            && self.ple.as_ref().is_some_and(|p| p.can_head_shard(world));
        let t0 = std::time::Instant::now();
        let out = if use_shard {
            let ple = self.ple.as_mut().expect("ple store checked");
            match ple.fill_head_shard(rows, filled, rank, world) {
                Ok(mine) => {
                    let bytes = pack_f32_bytes(&mine);
                    let parts = self.exchange(&bytes)?;
                    let (meta, embed_dim) =
                        self.ple.as_ref().expect("ple store checked").shard_layout();
                    scatter_head_shards(meta, &parts, filled, embed_dim, world)?
                }
                Err(e) => {
                    let _ = self.exchange(&[]);
                    return Err(e.into());
                }
            }
        } else {
            let ple = self.ple.as_mut().expect("ple store checked");
            ple.fill_owned_inv(rows, filled, slice_own, inv)?
        };
        let dt = t0.elapsed();
        self.runner.note("engine: ple", dt.as_secs_f64());
        if let Some((lo, hi)) = slice_own {
            let mut skip = vec![false; feeds.len()];
            for &idx in ple_feeds {
                skip[idx] = true;
            }
            let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
            self.runner.feed_skip(&views, &skip)?;
            let raw = out.view().packed().map_err(tessera_run::Error::from)?;
            let slots: Vec<_> = ple_feeds
                .iter()
                .map(|&i| self.runner.plan().inputs[i])
                .collect();
            for (&idx, slot) in ple_feeds.iter().zip(slots) {
                let width = slot.len / filled;
                if out.len() != (hi - lo) * width {
                    return Err(tessera_run::Error::InputShape(idx).into());
                }
                self.runner
                    .held_mut()
                    .upload_at(slot, lo * width * 4, &raw)?;
            }
            return Ok(dt);
        }
        for &idx in &ple_feeds[1..] {
            feeds[idx] = out.clone();
        }
        feeds[ple_feeds[0]] = out;
        let views: Vec<_> = feeds.iter().map(Tensor::view).collect();
        self.runner.feed(&views)?;
        Ok(dt)
    }
}
