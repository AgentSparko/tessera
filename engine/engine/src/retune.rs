//! In-place recipe switching without weight reloads.

use crate::{Engine, Error, Row, launch_of};
use std::collections::{BTreeMap, HashMap};
use tessera_lower::{Cache, Device, KeptInfo, Knobs, Plan, Recipe, Share, Slot};

/// Single-row probe launch used when lowering a plan.
pub(crate) const FIRST: [Row; 1] = [Row {
    slot: 0,
    token: 0,
    position: 0,
}];

#[derive(Clone, Debug, PartialEq, Eq)]
struct WeightSpec {
    arena: u32,
    start: usize,
    form: &'static str,
    len: usize,
    bytes: usize,
    share: Option<Share>,
    zone: u32,
}

/// Weight layouts held by the runner since initial open.
#[derive(Clone, Debug, Default)]
pub(crate) struct Loaded {
    arenas: HashMap<u32, usize>,
    weights: HashMap<(u32, Option<u8>), Vec<WeightSpec>>,
}

impl Loaded {
    /// Records every weight slot of `plan`.
    pub(crate) fn from_plan(plan: &Plan) -> Self {
        let mut arenas = HashMap::new();
        let mut weights: HashMap<(u32, Option<u8>), Vec<WeightSpec>> = HashMap::new();
        for l in &plan.weights {
            let arena = l.slot.buffer;
            arenas
                .entry(arena)
                .or_insert_with(|| plan.buffers[arena as usize]);
            let spec = WeightSpec {
                arena,
                start: l.slot.start(),
                form: l.slot.form.name(),
                len: l.slot.len,
                bytes: l.bytes(),
                share: l.share,
                zone: plan.zone(arena),
            };
            let list = weights.entry((l.weight, l.part)).or_default();
            if !list.contains(&spec) {
                list.push(spec);
            }
        }
        Self { arenas, weights }
    }

    /// Whether every weight arena of `plan` fits a loaded arena.
    pub(crate) fn covers(&self, plan: &Plan) -> bool {
        let mut by_buf: HashMap<u32, Vec<&tessera_lower::Loaded>> = HashMap::new();
        for l in &plan.weights {
            by_buf.entry(l.slot.buffer).or_default().push(l);
        }
        by_buf.into_iter().all(|(buf, entries)| {
            let zone = plan.zone(buf);
            let need = plan.buffers[buf as usize];
            let first = entries[0];
            let Some(places) = self.weights.get(&(first.weight, first.part)) else {
                return false;
            };
            places.iter().any(|p| {
                self.arenas.get(&p.arena).is_some_and(|&held| need <= held)
                    && entries.iter().all(|l| {
                        let want = WeightSpec {
                            arena: p.arena,
                            start: l.slot.start(),
                            form: l.slot.form.name(),
                            len: l.slot.len,
                            bytes: l.bytes(),
                            share: l.share,
                            zone,
                        };
                        self.weights
                            .get(&(l.weight, l.part))
                            .is_some_and(|list| list.contains(&want))
                    })
            })
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct KeptSlot {
    index: u32,
    offset: usize,
    span: usize,
    form: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct KeptArena {
    zone: u32,
    total: usize,
    slots: Vec<KeptSlot>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TableSpec {
    zone: u32,
    form: &'static str,
    len: usize,
    bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct KeptLayout {
    arenas: Vec<KeptArena>,
    info: Vec<(u32, KeptInfo)>,
    table: Option<TableSpec>,
    index_table: Option<TableSpec>,
    pool_pages: usize,
    index_pool_pages: usize,
}

fn table_spec(plan: &Plan, slot: Option<Slot>) -> Option<TableSpec> {
    slot.map(|s| TableSpec {
        zone: plan.zone(s.buffer),
        form: s.form.name(),
        len: s.len,
        bytes: s.bytes(),
    })
}

impl KeptLayout {
    /// Captures buffer grouping, spans, forms and table specs.
    fn of(plan: &Plan) -> Self {
        let mut by_buf: BTreeMap<u32, Vec<(u32, usize, &'static str)>> = BTreeMap::new();
        for &(index, slot) in &plan.kept {
            by_buf
                .entry(slot.buffer)
                .or_default()
                .push((index, slot.start(), slot.form.name()));
        }
        let mut arenas = Vec::with_capacity(by_buf.len());
        for (buf, mut items) in by_buf {
            items.sort_unstable_by_key(|&(index, offset, _)| (offset, index));
            let total = plan.buffers[buf as usize];
            let mut slots = Vec::with_capacity(items.len());
            for i in 0..items.len() {
                let (index, offset, form) = items[i];
                let end = if i + 1 < items.len() {
                    items[i + 1].1
                } else {
                    total
                };
                slots.push(KeptSlot {
                    index,
                    offset,
                    span: end.saturating_sub(offset),
                    form,
                });
            }
            arenas.push(KeptArena {
                zone: plan.zone(buf),
                total,
                slots,
            });
        }
        arenas.sort_unstable_by_key(|a| (a.slots.first().map_or(0, |s| s.index), a.zone));
        let mut info: Vec<(u32, KeptInfo)> = plan
            .kept
            .iter()
            .zip(&plan.kept_info)
            .map(|(&(index, _), &meta)| (index, meta))
            .collect();
        info.sort_unstable_by_key(|&(index, _)| index);
        Self {
            arenas,
            info,
            table: table_spec(plan, plan.table),
            index_table: table_spec(plan, plan.index_table),
            pool_pages: plan.pool_pages,
            index_pool_pages: plan.index_pool_pages,
        }
    }
}

fn has_resident(plan: &Plan) -> bool {
    plan.steps.iter().any(|s| s.kernel.resident().is_some())
}

fn kernel_knob_entries(knobs: &Knobs, keep: impl Fn(&str) -> bool) -> Vec<(String, u64)> {
    Vec::<(String, u64)>::from(knobs.clone())
        .into_iter()
        .filter(|(spot, _)| spot.split_once(':').is_some_and(|(k, _)| keep(k)))
        .collect()
}

fn sum_knob_entries(knobs: &Knobs) -> Vec<(String, u64)> {
    kernel_knob_entries(knobs, |k| matches!(k, "arx_sum" | "grid_sum" | "p2p_sum"))
}

fn shard_knob_entries(knobs: &Knobs) -> Vec<(String, u64)> {
    kernel_knob_entries(knobs, |k| k == "shard")
}

fn batch_knob_entries(knobs: &Knobs) -> Vec<(String, u64)> {
    kernel_knob_entries(knobs, |k| k == "batch")
}

type Planned = (Device, Cache, Plan, usize, usize);

impl Engine {
    fn plan_retune(
        &self,
        settled: &Recipe,
        ranked: bool,
        active: &Plan,
        (old_own, old_split): (usize, usize),
    ) -> Result<Option<Planned>, Error> {
        let (mut sizes, _) = launch_of(
            &FIRST,
            &[0],
            self.slots,
            self.context,
            self.row_bucket_ctx(),
        );
        crate::bounded::add_frame_dim(&self.graph, &mut sizes);
        let next_device = self.device.clone().with(settled);
        let (new_own, new_split) = next_device.knobs.rank_thresholds();
        let owned_attn = self.used_attn || !self.runner.base().extra_weights.is_empty();
        let owned_bucket_changed = owned_attn
            && ((new_own, new_split) != (old_own, old_split)
                || batch_knob_entries(&self.device.knobs)
                    != batch_knob_entries(&next_device.knobs));
        let sums_changed = ranked
            && (self.sums != settled.sums
                || sum_knob_entries(&self.device.knobs) != sum_knob_entries(&next_device.knobs)
                || shard_knob_entries(&self.device.knobs)
                    != shard_knob_entries(&next_device.knobs)
                || (old_own == 0) != (new_own == 0)
                || (old_split == 0) != (new_split == 0)
                || owned_bucket_changed);
        if sums_changed {
            return Ok(None);
        }
        let next_device =
            tessera_engine_hooks::resolve_engine(&next_device, &self.graph, self.full, &sizes)?;
        if self.device.pins.kept.name() != next_device.pins.kept.name() {
            return Ok(None);
        }
        let mut next_plans = Cache::default();
        let new_plan = next_plans.lower(&self.graph, self.full, &sizes, &next_device)?;
        if has_resident(&new_plan)
            || !self.loaded.covers(&new_plan)
            || KeptLayout::of(&new_plan) != KeptLayout::of(active)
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
            if self.agree(verdict)?.is_ok() {
                tried.ok().flatten()
            } else {
                None
            }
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
