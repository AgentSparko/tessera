//! Owned attention graphs and their staged weights.

use crate::ranks::{bucket_ranks, graph_row_cap, row_bucket_capped};
use crate::{Engine, Error, Row, launch_of, ranks};
use tessera_engine_settings::FAST_MAX_ROWS;
use tessera_graph::DimName::{Context, Picks, Rows, Segments};
use tessera_graph::{DimName, Graph, Role};
use tessera_lower::module::Target;
use tessera_lower::{Cache, Device, Knobs, Plan, Wants, WeightShare};
use tessera_run::{Run, sizer};

/// Parses hardware-independent live `spec:*` defaults for a drafter bundle.
pub fn parse_spec_defaults(raw: &[String]) -> Result<Knobs, String> {
    let mut out = Knobs::default();
    for entry in raw {
        if entry.contains(',') {
            return Err(format!(
                "dflash_config.knobs cannot scope chip or rows: {entry}"
            ));
        }
        let (kernel, name, _) = Knobs::split_flag(entry)?;
        if kernel != "spec" || !crate::is_live_spec(name) {
            return Err(format!(
                "dflash_config.knobs only accepts live spec:* knobs: {entry}"
            ));
        }
        out.parse(entry)?;
    }
    Ok(out)
}

/// Prefill/verify row bounds and reserve bytes for staging admission.
fn probe_shapes(
    g: &Graph,
    full: usize,
    (slots, context): (usize, usize),
    device: &Device,
) -> ((usize, usize), (u64, u64)) {
    let chip = &device.platform.arch;
    let at = |r, name| {
        device.knobs.at(
            "batch",
            name,
            &Target {
                rows: r as u64,
                chip,
            },
        )
    };
    let max_k = |name| (0..=slots).filter_map(|r| at(r, name)).max().unwrap_or(0);
    let batch = (0..=slots)
        .map(|r| {
            let rows = at(r, "rows").unwrap_or(FAST_MAX_ROWS);
            let fold = at(r, "tail_fold").unwrap_or(25);
            let hi = rows.saturating_add(rows.saturating_mul(fold) / 100);
            rows.max(hi.min(FAST_MAX_ROWS))
        })
        .max()
        .unwrap_or(FAST_MAX_ROWS);
    let tapped = g.entries[full].outputs.iter().any(|o| o.role == Role::Taps);
    let verify = match max_k("verify_rows") {
        0 if tapped => slots.saturating_mul(65),
        0 => slots,
        kv => kv,
    };
    let reserve = (max_k("reserve_mib") as u64).saturating_mul(1 << 20);
    let held_reserve = (max_k("held_mib") as u64).saturating_mul(1 << 20);
    let ranks = bucket_ranks(device);
    let cap = graph_row_cap(
        g,
        slots,
        context,
        crate::schedule::ring_chunk(g, &device.knobs),
    );
    let bucket_clamped = |raw: usize| {
        let clamped = raw.clamp(1, cap.max(1));
        let bucket = row_bucket_capped(clamped, ranks, cap);
        if bucket <= cap { bucket } else { clamped }
    };
    let prefill = bucket_clamped(batch.max(max_k("probe_rows")));
    ((prefill, bucket_clamped(verify)), (reserve, held_reserve))
}

/// Builds owned graph and stages (or defers) whole attention weights.
pub(crate) fn stage_owned(
    (runtime_base, base, split): (&Graph, &Graph, &ranks::Variant),
    full: usize,
    (slots, context, min): (usize, usize, usize),
    device: &Device,
    runner: &mut dyn Run,
    defer: bool,
) -> Result<(ranks::Variant, bool, Option<Plan>, u64), Error> {
    let max_unshard = tessera_engine_hooks::own_unshard_elems(&device.knobs);
    let fb = || Ok((ranks::build_owned(base, min, false, 0), false, None, 0));
    let p = device.division();
    let ranks = p.ranks();
    let is_even = |r: usize| {
        let e = if ranks > 1 { p.rows(r, 0).1 } else { 0 };
        e > 0 && (1..ranks).all(|k| p.rows(r, k).1 == e)
    };
    let r0 = min.max(ranks).next_multiple_of(ranks.max(1));
    if min == 0 || !is_even(r0) {
        return fb();
    }
    let Some((g, min)) = ranks::build_owned(base, min, true, max_unshard) else {
        return fb();
    };
    if !g
        .weights
        .iter()
        .zip(&base.weights)
        .any(|(w, b)| w.ty.placement != b.ty.placement)
    {
        return Ok((Some((g, min)), false, None, 0));
    }
    let split_own = split
        .as_ref()
        .and_then(|(sg, smin)| ranks::build_owned(sg, *smin, true, max_unshard));
    // Probe full KV capacity without initial dynamic-pool capping.
    let probe_dev = device.clone().with_kept_alloc(None);
    let stateful = g.nodes.iter().any(|n| n.op.recurrent())
        || crate::schedule::ring_chunk(&g, &device.knobs) > 0;
    let ((prefill, verify), reserve) = probe_shapes(&g, full, (slots, context), device);
    let hi = prefill.max(verify);
    if hi < r0 {
        return fb();
    }
    let pos = context.saturating_sub(1) as u32;
    let make_rows = |n: usize| -> Vec<Row> {
        let m = slots.max(1);
        (0..n)
            .map(|i| Row {
                slot: (i % m) as u32,
                token: 0,
                position: pos,
            })
            .collect()
    };
    let upto = &[Context, Segments];
    let bctx = (
        bucket_ranks(device),
        graph_row_cap(
            &g,
            slots,
            context,
            crate::schedule::ring_chunk(&g, &device.knobs),
        ),
    );
    let sizes_for = |rows: &[Row], picks: &[u32]| {
        let (mut sizes, _) = launch_of(rows, picks, slots, context, bctx);
        crate::bounded::add_frame_dim(base, &mut sizes);
        sizes
    };
    let mut seed_sz = sizes_for(&make_rows(r0), &[0]);
    seed_sz.iter_mut().for_each(|(k, v)| match *k {
        Rows => *v = r0 as u64,
        Picks => *v = (*v).min(r0 as u64),
        _ => {}
    });
    let Ok(plan) = Cache::default()
        .wanting(&g, full, Wants::ALL, &seed_sz, upto, &probe_dev)
        .map(|(p, _)| p.clone())
    else {
        return fb();
    };
    let delta = if runner.held().total() > 0 {
        runner.held().stage_delta(&plan)
    } else {
        sizer::stage_plan_delta(runner.plan(), &plan)
    };
    let stats = (
        delta,
        sizer::largest_full_weight(base, runner.plan(), &plan, ranks),
    );
    let (mut high, mut need) = ([0u64; 5], 0u64);
    let mut admit = |p: &Plan| {
        let pp = sizer::plan_parts(p);
        high = std::array::from_fn(|i| high[i].max(pp[i + 1]));
        let Some(n) = sizer::stage_fits(runner, stats, high, reserve) else {
            return false;
        };
        need = need.max(n);
        true
    };
    if !admit(&plan) {
        return fb();
    }
    let owned_var = Some((g, min));
    let variants = (runtime_base, &owned_var, split, &split_own);
    let fb_variants = (runtime_base, &None, split, &None);
    let mut check = |gr: &Graph, sz: &[(DimName, u64)]| {
        Cache::default()
            .wanting(gr, full, Wants::ALL, sz, upto, &probe_dev)
            .is_ok_and(|(p, _)| admit(p))
    };
    let mut r = 1usize;
    while r <= hi {
        let filled = row_bucket_capped(r, bctx.0, bctx.1);
        r = filled.saturating_add(1);
        let picks: Vec<u32> = (0..filled.min(verify.max(slots).max(1)) as u32).collect();
        let rows = make_rows(filled);
        let peeks = stateful && filled <= row_bucket_capped(verify, bctx.0, bctx.1);
        for peek in [false, true].into_iter().filter(|&p| !p || peeks) {
            let sized = || {
                let mut sizes = sizes_for(&rows, &picks);
                sizes.extend(peek.then_some((tessera_lower::PEEK, 1)));
                sizes
            };
            let mut sizes = sized();
            let gr = ranks::pick_graph(variants, device, !peek, filled, &mut sizes);
            if !check(gr, &sizes) {
                return fb();
            }
            // Agreed threshold can rise, falling back to base or split.
            let mut fb_sz = sized();
            let fb_gr = ranks::pick_graph(fb_variants, device, !peek, filled, &mut fb_sz);
            if !std::ptr::eq(fb_gr, gr) && !check(fb_gr, &fb_sz) {
                return fb();
            }
        }
    }
    let staged = match defer {
        true => runner.base().validate_stage(&plan),
        false => runner.stage_weights(&plan),
    };
    match staged {
        Ok(()) => {
            let host_need = need.saturating_sub(runner.held().total());
            Ok((owned_var, true, defer.then_some(plan), host_need))
        }
        Err(tessera_run::Error::OverBudget { .. } | tessera_run::Error::Gpu(_)) => fb(),
        Err(e) => Err(e.into()),
    }
}

/// Builds non-attention fallbacks when extra weights exist.
pub(crate) fn fallback_pair(
    own_src: &Graph,
    split: &ranks::Variant,
    (own_rows, max_unshard): (usize, usize),
    used_attn: bool,
    pending: Option<Plan>,
    host_need: u64,
) -> Option<(ranks::Variant, ranks::Variant, Option<Plan>, u64)> {
    let has_extra =
        ranks::build_owned(own_src, own_rows.max(1), true, max_unshard).is_some_and(|(g, _)| {
            g.weights
                .iter()
                .zip(&own_src.weights)
                .any(|(w, b)| w.ty.placement != b.ty.placement)
        });
    if !has_extra {
        return None;
    }
    let ofb = used_attn
        .then(|| ranks::build_owned(own_src, own_rows, false, 0))
        .flatten();
    let sfb = split
        .as_ref()
        .zip(ofb.as_ref())
        .and_then(|((sg, smin), _)| ranks::build_owned(sg, *smin, false, 0));
    Some((ofb, sfb, pending, host_need))
}

impl Engine {
    /// This rank's slice of `at`, if split.
    pub fn share(&self, at: u32) -> Option<WeightShare> {
        let extra = self.runner.base().has_extra_weight(at)
            || self
                .owned_sync
                .as_ref()
                .and_then(|s| s.2.as_ref())
                .is_some_and(|p| {
                    p.weights
                        .iter()
                        .any(|l| l.weight == at && l.share.is_none())
                });
        (!extra).then(|| self.runner.plan().share(at)).flatten()
    }

    /// Drops staged extra weights back to the base plan.
    fn drop_staged_weights(&mut self) -> Result<(), Error> {
        let (sizes, _) = self.sized(&crate::FIRST, &[0]);
        let (base, _) = self.plans.wanting(
            &self.graph,
            self.full,
            Wants::ALL,
            &sizes,
            &[Context, Segments],
            &self.device,
        )?;
        Ok(self.runner.drop_extra_weights(base)?)
    }

    /// Declines deferred staging if weights load before `ready()`.
    pub(crate) fn cancel_pending_stage(&mut self) {
        if let Some((owned_fb, split_fb, pending, host_need)) = self.owned_sync.as_mut()
            && pending.take().is_some()
        {
            self.used_attn = false;
            self.owned = owned_fb.take();
            self.split_owned = split_fb.take();
            *host_need = 0;
            self.plans.clear();
        }
    }

    /// Agrees across ranks on owned-attention variant and row threshold.
    pub(crate) fn sync_owned_attn(&mut self) -> Result<(), Error> {
        self.sync_owned_attn_inner()
            .inspect_err(|_| self.control_broken = true)
    }

    fn sync_owned_attn_inner(&mut self) -> Result<(), Error> {
        let Some((owned_fb, split_fb, pending, host_need)) = self.owned_sync.take() else {
            return Ok(());
        };
        self.check_control()?;
        let Some(control) = self.control.as_mut() else {
            return Ok(());
        };
        let min = self.owned.as_ref().map_or(0, |(_, m)| *m);
        let host = sizer::host_id();
        let msg = encode_owned_vote(self.used_attn, min, host, host_need);
        let votes = exchange_or_abort(&mut **control, &msg)?;
        let (mut all_attn, agreed_min, any_shared, fit) = merge_owned_votes(&votes, host);
        if all_attn && any_shared {
            all_attn = self.all_ok(fit)?;
        }
        let fail = |why| {
            Error::from(tessera_run::Error::fatal(
                why,
                tessera_run::Error::Inconsistent,
            ))
        };
        let (mut drop_staged, mut any_drop) = (false, false);
        if all_attn {
            let mut fatal = None;
            let status = match pending.map(|p| self.runner.stage_weights(&p)) {
                None | Some(Ok(())) => 1u8,
                Some(Err(tessera_run::Error::OverBudget { .. } | tessera_run::Error::Gpu(_))) => 0,
                Some(Err(e)) => {
                    fatal = Some(e.into());
                    2
                }
            };
            let ok = self.exchange(&[status])?;
            if let Some(err) = fatal {
                return Err(err);
            }
            if ok.iter().any(|v| v.first().copied() == Some(2)) {
                return Err(fail("peer failed staging"));
            }
            all_attn = ok.iter().all(|v| v.first().copied() == Some(1));
            any_drop = !all_attn && ok.iter().any(|v| v.first().copied() == Some(1));
            drop_staged = !all_attn && !self.runner.base().extra_weights.is_empty();
        } else if self.used_attn {
            drop_staged = !self.runner.base().extra_weights.is_empty();
        }
        let mut drop_err = None;
        if self.used_attn && !all_attn {
            (self.used_attn, self.owned, self.split_owned) = (false, owned_fb, split_fb);
            self.plans.clear();
            if drop_staged {
                drop_err = self.drop_staged_weights().err();
            }
        }
        if any_drop {
            let ok = self.all_ok(drop_err.is_none())?;
            if let Some(err) = drop_err {
                return Err(err);
            }
            if !ok {
                return Err(fail("peer failed cleanup"));
            }
        } else if let Some(err) = drop_err {
            return Err(err);
        }
        if let Some((_, m)) = &mut self.owned
            && *m != agreed_min
        {
            *m = agreed_min;
            self.plans.clear();
        }
        Ok(())
    }
}

/// Exchanges `part`, sending `[0]` on `Fit` so peers abort.
pub(crate) fn exchange_or_abort(
    control: &mut dyn tessera_engine_comm::Transport,
    part: &[u8],
) -> Result<Vec<Vec<u8>>, Error> {
    let res = control.exchange(part);
    if matches!(res, Err(tessera_engine_comm::Error::Fit(_))) {
        let _ = control.exchange(&[0]);
    }
    let parts = res.map_err(tessera_run::Error::from)?;
    (!parts.iter().any(|p| p.as_slice() == [0]))
        .then_some(parts)
        .ok_or(Error::Wire)
}

/// Encodes one rank's owned-attention vote and unified-RAM need.
fn encode_owned_vote(used: bool, min: usize, host: u64, need: u64) -> [u8; 21] {
    let mut msg = [0u8; 21];
    msg[0] = u8::from(used);
    msg[1..5].copy_from_slice(&u32::try_from(min).unwrap_or(u32::MAX).to_le_bytes());
    msg[5..13].copy_from_slice(&host.to_le_bytes());
    msg[13..21].copy_from_slice(&need.to_le_bytes());
    msg
}

/// Reduces owned-attention votes into `(all_attn, agreed_min, any_shared, fit)`.
fn merge_owned_votes(votes: &[Vec<u8>], host: u64) -> (bool, usize, bool, bool) {
    let all_attn = votes.iter().all(|v| v.first().copied() == Some(1));
    let (mut agreed, mut zero_min) = (0usize, false);
    let (mut shared, mut peers, mut sum) = (false, 0usize, 0u64);
    let mut seen = std::collections::HashSet::new();
    let u64_at = |v: &[u8], r: std::ops::Range<usize>| {
        v.get(r)
            .and_then(|s| s.try_into().ok())
            .map_or(0, u64::from_le_bytes)
    };
    for v in votes {
        let m = v
            .get(1..5)
            .and_then(|s| s.try_into().ok())
            .map_or(0, u32::from_le_bytes) as usize;
        zero_min |= m == 0;
        agreed = agreed.max(m);
        let (h, n) = (u64_at(v, 5..13), u64_at(v, 13..21));
        if n > 0 && !seen.insert(h) {
            shared = true;
        }
        if h == host && n > 0 {
            peers += 1;
            sum = sum.saturating_add(n);
        }
    }
    if zero_min {
        agreed = 0;
    }
    let total = sizer::host()[0];
    let fit = if peers > 1 && total > 0 {
        let avail = sizer::host_headroom();
        sum <= avail.saturating_sub((total / 10).min(avail / 10))
    } else {
        true
    };
    (all_attn, agreed, shared, fit)
}
