//! Owned attention graphs and their staged weights.

use crate::{Engine, Error};
use tessera_engine_hooks::rank_wire::{encode_owned_vote, exchange_or_abort, merge_owned_votes};
use tessera_graph::DimName::{Context, Segments};
use tessera_lower::{Knobs, Wants, WeightShare};
use tessera_run::sizer;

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
