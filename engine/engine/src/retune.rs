//! In-place recipe switching without weight reloads.

use crate::{Engine, Error};
use tessera_engine_forward::probe::{FIRST, Probe};
use tessera_engine_forward::retune::{has_resident, knobs_differ, same_kept};
use tessera_lower::{Cache, Device, Plan, Recipe};

type Planned = (Device, Cache, Plan, usize, usize);

impl Engine {
    /// A copy of the graphs and device, to lower elsewhere.
    pub fn probe(&self) -> Probe {
        let (owned, split) = (self.owned.clone(), self.split.clone());
        Probe::new(
            (self.graph.clone(), owned, split, self.split_owned.clone()),
            (self.full, self.taps.is_some()),
            (self.slots, self.context),
            self.device.clone(),
            (self.device(), self.memory()),
        )
    }

    fn plan_retune(
        &self,
        settled: &Recipe,
        ranked: bool,
        active: &Plan,
        (old_own, old_split): (usize, usize),
    ) -> Result<Option<Planned>, Error> {
        let (sizes, _) = self.sized(&FIRST, &[0]);
        let next_device = self.device.clone().with(settled);
        let (new_own, new_split) = next_device.knobs.rank_thresholds();
        let owned_attn = self.used_attn || !self.runner.base().extra_weights.is_empty();
        let (old, new) = (&self.device.knobs, &next_device.knobs);
        let owned_bucket_changed = owned_attn
            && ((new_own, new_split) != (old_own, old_split)
                || knobs_differ(old, new, |k| k == "batch"));
        let sums_changed = ranked
            && (self.sums != settled.sums
                || knobs_differ(old, new, |k| {
                    matches!(k, "arx_sum" | "grid_sum" | "p2p_sum")
                })
                || knobs_differ(old, new, |k| k == "shard")
                || (old_own == 0) != (new_own == 0)
                || (old_split == 0) != (new_split == 0)
                || owned_bucket_changed);
        if sums_changed {
            return Ok(None);
        }
        let next_device =
            tessera_engine_hooks::resolve_engine(&next_device, &self.graph, self.full, &sizes)?;
        if self.device.pins.kept.name() != next_device.pins.kept.name()
            || self.ring_chunk != crate::schedule::ring_chunk(&self.graph, &next_device.knobs)
        {
            return Ok(None);
        }
        let mut next_plans = Cache::default();
        let new_plan = next_plans.lower(&self.graph, self.full, &sizes, &next_device)?;
        if has_resident(&new_plan)
            || !self.loaded.covers(&new_plan)
            || !same_kept(&new_plan, active)
        {
            return Ok(None);
        }
        Ok(Some((
            next_device,
            next_plans,
            new_plan,
            new_own,
            new_split,
        )))
    }

    /// Swaps runtime knobs without relowering plans.
    pub fn set_knobs(&mut self, knobs: &tessera_lower::Knobs) {
        self.device.set_knobs(knobs);
        self.runner
            .knobs(&self.device.knobs, &self.device.platform.arch);
    }

    /// Relowers for `recipe` in place when weights stay compatible.
    pub fn retune(&mut self, recipe: &Recipe) -> Result<bool, Error> {
        let mut settled = recipe.clone();
        settled.settle();
        let ranked =
            self.control.is_some() || self.device.division().ranks() > 1 || self.device.ranks() > 1;
        let staged = self.runner.base().streams
            || self.runner.base().beside > 0
            || self.owned_sync.is_some()
            || (!ranked && !self.runner.base().extra_weights.is_empty());
        let pins_changed = self.device.pins.mixed != settled.pins.mixed
            || self.device.pins.input_scales != settled.pins.input_scales
            || self.device.pins.share_align != settled.pins.share_align
            || self.graph.weights.iter().any(|w| {
                self.device.pins.form(&w.path).name() != settled.pins.form(&w.path).name()
            });
        let kept_changed = self.device.kept.name() != settled.kept.name()
            || self.device.kept_rows != settled.kept_rows
            || self.device.index_rows != settled.index_rows
            || (!settled.pins.is_native_kept()
                && self.device.pins.kept.name() != settled.pins.kept.name());
        let active = self
            .kept_plan
            .as_ref()
            .unwrap_or_else(|| self.runner.plan());
        let local_ready = !(staged
            || self.disk.is_some()
            || pins_changed
            || kept_changed
            || has_resident(active)
            || self.require_synced().is_err());
        let (knob_own, knob_split) = self.device.knobs.rank_thresholds();
        let old_own = self.owned.as_ref().map_or(knob_own, |(_, r)| *r);
        let old_split = self.split.as_ref().map_or(knob_split, |(_, r)| *r);
        let tried = if local_ready {
            self.plan_retune(&settled, ranked, active, (old_own, old_split))
        } else {
            Ok(None)
        };
        let candidate = if self.control.is_some() {
            let verdict = match &tried {
                Ok(Some(_)) => Ok(()),
                Ok(None) => Err("reload".into()),
                Err(e) => Err(e.to_string()),
            };
            self.agree(verdict)?
                .ok()
                .and_then(|()| tried.ok().flatten())
        } else {
            tried?
        };
        let Some((next_device, next_plans, new_plan, new_own, new_split)) = candidate else {
            return Ok(false);
        };
        let replanned = self.runner.replan(&new_plan);
        if self.control.is_some() {
            let verdict = replanned.as_ref().map(drop).map_err(ToString::to_string);
            if self.agree(verdict)?.is_err() {
                return Ok(false);
            }
        } else {
            replanned?;
        }
        self.runner.launching(settled.launch);
        self.runner
            .knobs(&next_device.knobs, &next_device.platform.arch);
        self.runner.base_mut().state_snaps.clear();
        // No kept tail reads host snapshots past a retune.
        for slot in 0..self.slots as u32 {
            self.runner.clear_state_snaps(slot, &[]);
        }
        if let Some(lanes) = &mut self.lanes {
            lanes.reset();
        }
        if ranked {
            if new_own != old_own {
                self.set_own_rows(new_own);
            }
            if new_split != old_split {
                self.set_split_rows(new_split);
            }
        }
        self.device = next_device;
        self.plans = next_plans;
        self.kept_plan = None;
        self.head_pref.clear();
        self.verified = None;
        self.pending_copies.clear();
        self.pending_state_ops = Some(Vec::new());
        self.slot_visual.fill(None);
        Ok(true)
    }
}
