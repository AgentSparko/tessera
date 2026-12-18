//! Plan checks for in-place recipe switching.

use std::collections::{BTreeMap, HashMap};
use tessera_lower::{KeptInfo, Knobs, Plan, Share, Slot};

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
pub struct Loaded {
    arenas: HashMap<u32, usize>,
    weights: HashMap<(u32, Option<u8>), Vec<WeightSpec>>,
}

impl Loaded {
    /// Records every weight slot of `plan`.
    pub fn from_plan(plan: &Plan) -> Self {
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
    pub fn covers(&self, plan: &Plan) -> bool {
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
                let end = items.get(i + 1).map_or(total, |next| next.1);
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

/// Whether any step of `plan` keeps a resident kernel.
pub fn has_resident(plan: &Plan) -> bool {
    plan.steps.iter().any(|s| s.kernel.resident().is_some())
}

/// Whether `a` and `b` differ on the kernels `keep` names.
pub fn knobs_differ(a: &Knobs, b: &Knobs, keep: fn(&str) -> bool) -> bool {
    let of = |knobs: &Knobs| -> Vec<(String, u64)> {
        let all = Vec::<(String, u64)>::from(knobs.clone()).into_iter();
        all.filter(|(spot, _)| spot.split_once(':').is_some_and(|(k, _)| keep(k)))
            .collect()
    };
    of(a) != of(b)
}

/// Whether `a` and `b` lay out kept buffers alike.
pub fn same_kept(a: &Plan, b: &Plan) -> bool {
    KeptLayout::of(a) == KeptLayout::of(b)
}
