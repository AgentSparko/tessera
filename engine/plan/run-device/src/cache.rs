//! Cached plans and bounded least-recently-used map for recorded graphs.

use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::sync::Arc;
use tessera_gpukit::device::KernelAttrs;
use tessera_graph::DimName;
use tessera_lower::Plan;

/// Most `(plan, bound)` graph sets kept alive at once.
pub(crate) const MAX_GRAPHS: usize = 256;
/// Expanded graph cap on discrete devices with >= 64 GiB memory.
pub(crate) const LARGE_MAX_GRAPHS: usize = 512;
/// Graph cap on unified-memory devices sharing host RAM.
pub(crate) const UNIFIED_MAX_GRAPHS: usize = 128;
/// Step budget for live graphs (~512 MiB at ~2 KiB/step).
pub(crate) const MAX_GRAPH_STEPS: usize = (512 * 1024 * 1024) / 2048;
/// Expanded live graph step budget (~2 GiB at ~2 KiB/step).
pub(crate) const LARGE_GRAPH_STEPS: usize = (2 * 1024 * 1024 * 1024) / 2048;
/// Unified-memory live graph step budget (~256 MiB at ~2 KiB/step).
pub(crate) const UNIFIED_GRAPH_STEPS: usize = (256 * 1024 * 1024) / 2048;
/// Device memory floor for expanded graph budgets (64 GiB).
pub(crate) const LARGE_MEM_BYTES: u64 = 64 * 1024 * 1024 * 1024;
/// Step budget for prepared plans (~512 MiB at ~2 KiB/step).
pub(crate) const MAX_PREPARED_STEPS: usize = (512 * 1024 * 1024) / 2048;
/// Tighter prepared-plan budget on unified-memory devices (~256 MiB).
pub(crate) const UNIFIED_PREPARED_STEPS: usize = (256 * 1024 * 1024) / 2048;
/// Upper headroom-scaled plan step budget when host RAM permits.
pub(crate) const MAX_UNIFIED_PLAN_STEPS: usize = 4 * 1024 * 1024;
/// Max host headroom floor triggering unified-memory cache eviction (2 GiB).
pub(crate) const PRESSURE_FLOOR_MAX: u64 = 2 << 30;
/// Critical host headroom floor for full cache wipe (1 GiB).
pub(crate) const CRITICAL_FLOOR_MAX: u64 = 1 << 30;

/// Graph cache `(cap, max_steps)` scaled for device memory.
pub(crate) fn graph_budget(memory: u64, unified: bool) -> (usize, usize) {
    if unified {
        (UNIFIED_MAX_GRAPHS, UNIFIED_GRAPH_STEPS)
    } else if memory >= LARGE_MEM_BYTES {
        (LARGE_MAX_GRAPHS, LARGE_GRAPH_STEPS)
    } else {
        (MAX_GRAPHS, MAX_GRAPH_STEPS)
    }
}

/// Prepared-plan step budget scaled for discrete or unified memory.
pub(crate) fn prepared_budget(unified: bool) -> usize {
    if unified {
        UNIFIED_PREPARED_STEPS
    } else {
        MAX_PREPARED_STEPS
    }
}

/// Host headroom floor triggering unified-memory cache eviction.
pub(crate) fn pressure_floor(total: u64) -> u64 {
    (total / 64).min(PRESSURE_FLOOR_MAX)
}

/// Unified host headroom above the pressure floor.
pub(crate) fn unified_excess(total: u64, avail: Option<u64>) -> u64 {
    if total == 0 {
        return 0;
    }
    avail.unwrap_or(0).saturating_sub(pressure_floor(total))
}

/// Host headroom above the floor, `None` when discrete telemetry misses.
pub(crate) fn host_excess(total: u64, avail: Option<u64>, unified: bool) -> Option<u64> {
    if unified {
        Some(unified_excess(total, avail))
    } else if total == 0 {
        None
    } else {
        avail.map(|a| unified_excess(total, Some(a)))
    }
}

/// Discrete plan-step budget scaled from host headroom above the floor.
pub(crate) fn discrete_plan_budget(excess: u64) -> usize {
    ((excess / 4) / 2048).clamp(MAX_PREPARED_STEPS as u64, MAX_UNIFIED_PLAN_STEPS as u64) as usize
}

/// Unified `(max_graphs, graph_steps, plan_steps)` scaled from headroom.
pub(crate) fn unified_budget(excess: u64) -> (usize, usize, usize) {
    let plan_steps = ((excess / 4).saturating_mul(3) / 2048)
        .clamp(UNIFIED_PREPARED_STEPS as u64, MAX_UNIFIED_PLAN_STEPS as u64)
        as usize;
    let graph_steps =
        ((excess / 8) / 2048).clamp(UNIFIED_GRAPH_STEPS as u64, MAX_GRAPH_STEPS as u64) as usize;
    let per_graph = UNIFIED_GRAPH_STEPS / UNIFIED_MAX_GRAPHS;
    let graphs = (graph_steps / per_graph).clamp(UNIFIED_MAX_GRAPHS, MAX_GRAPHS);
    (graphs, graph_steps, plan_steps)
}

/// Host headroom floor triggering full unified-memory cache wipe.
pub(crate) fn critical_floor(total: u64) -> u64 {
    (total / 128).min(CRITICAL_FLOOR_MAX)
}

/// Unified-memory cache trim level from current host headroom.
pub(crate) fn unified_pressure_level(total: u64, avail: Option<u64>) -> tessera_run::CacheTrim {
    let Some(avail) = avail else {
        return tessera_run::CacheTrim::None;
    };
    if total == 0 || avail >= pressure_floor(total) {
        tessera_run::CacheTrim::None
    } else if avail < critical_floor(total) {
        tessera_run::CacheTrim::Full
    } else {
        tessera_run::CacheTrim::Partial
    }
}

/// Plan id and bound dims sharing one graph set.
pub(crate) type GraphKey = (u64, Vec<(DimName, u32)>);

/// Recorded step range plus L2 window policy.
pub(crate) type GraphRange = (usize, usize, bool, usize, usize);

/// Recorded step ranges for one binding and its addresses.
pub(crate) struct GraphSet<G> {
    pub(crate) ptrs: Vec<u64>,
    pub(crate) ranges: HashMap<GraphRange, G>,
    order: VecDeque<GraphRange>,
    pub(crate) steps: usize,
}

/// Inserts `graph` into `graphs`, returning every evicted graph handle.
pub(crate) fn store_graph<G>(
    graphs: &mut Lru<GraphKey, GraphSet<G>>,
    key: GraphKey,
    range: GraphRange,
    ptrs: &[u64],
    graph: G,
) -> Vec<G> {
    let range_steps = range.1.saturating_sub(range.0);
    let mut evicted = Vec::new();
    let max_weight = graphs.max_weight();
    if let Some(set) = graphs.get_mut(&key) {
        if set.ptrs != ptrs {
            set.ptrs = ptrs.to_vec();
            evicted.extend(std::mem::take(&mut set.ranges).into_values());
            set.order.clear();
            set.steps = 0;
        }
        if let Some(old) = set.ranges.insert(range, graph) {
            evicted.push(old);
            if let Some(pos) = set.order.iter().position(|r| *r == range) {
                set.order.remove(pos);
            }
        } else {
            set.steps = set.steps.saturating_add(range_steps);
        }
        set.order.push_back(range);
        while set.ranges.len() > 1 && set.steps > max_weight {
            let Some(old_range) = set.order.pop_front() else {
                break;
            };
            if old_range == range {
                set.order.push_back(old_range);
                break;
            }
            if let Some(old) = set.ranges.remove(&old_range) {
                set.steps = set
                    .steps
                    .saturating_sub(old_range.1.saturating_sub(old_range.0));
                evicted.push(old);
            }
        }
        let new_steps = set.steps;
        for old_set in graphs.set_weight(&key, new_steps) {
            evicted.extend(old_set.ranges.into_values());
        }
        return evicted;
    }
    let set = GraphSet {
        ptrs: ptrs.to_vec(),
        ranges: HashMap::from([(range, graph)]),
        order: VecDeque::from([range]),
        steps: range_steps,
    };
    for old_set in graphs.insert_weighted(key, set, range_steps) {
        evicted.extend(old_set.ranges.into_values());
    }
    evicted
}

/// Compiled kernel and dispatch tables for one inactive plan.
pub(crate) struct Prepared<K> {
    pub(crate) plan: Arc<Plan>,
    pub(crate) kernels: Vec<K>,
    pub(crate) planned: Vec<K>,
    pub(crate) entries: Vec<(String, usize)>,
    pub(crate) uses: Vec<usize>,
    pub(crate) planned_waits: Vec<bool>,
    pub(crate) waits: Vec<bool>,
    pub(crate) resident: Vec<bool>,
    pub(crate) planned_marked: Vec<bool>,
    pub(crate) step_marked: Vec<bool>,
    /// The runner's `swaps` when `kernels` and `attrs` were current.
    pub(crate) swaps: u64,
    pub(crate) attrs: Vec<Option<KernelAttrs>>,
    pub(crate) range_dims: HashMap<(usize, usize), Vec<DimName>>,
    pub(crate) bound: Vec<usize>,
    pub(crate) ptrs: Vec<u64>,
    pub(crate) bound_gen: Option<u64>,
    pub(crate) beside: u64,
}

/// Bounded map evicting least recently used entries by weight.
pub(crate) struct Lru<K, V> {
    cap: usize,
    max_weight: usize,
    total_weight: usize,
    entries: HashMap<K, (V, usize)>,
    order: VecDeque<K>,
}

impl<K: Eq + Hash + Clone, V> Lru<K, V> {
    pub(crate) fn new(cap: usize) -> Self {
        Self::bounded(cap, usize::MAX)
    }

    pub(crate) fn bounded(cap: usize, max_weight: usize) -> Self {
        Self {
            cap,
            max_weight,
            total_weight: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn max_weight(&self) -> usize {
        self.max_weight
    }

    pub(crate) fn total_weight(&self) -> usize {
        self.total_weight
    }

    pub(crate) fn set_budget(&mut self, cap: usize, max_weight: usize) {
        self.cap = cap;
        self.max_weight = max_weight;
    }

    pub(crate) fn get(&self, key: &K) -> Option<&V> {
        self.entries.get(key).map(|(v, _)| v)
    }

    pub(crate) fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        if self.entries.contains_key(key) {
            self.touch(key);
        }
        self.entries.get_mut(key).map(|(v, _)| v)
    }

    pub(crate) fn remove(&mut self, key: &K) -> Option<V> {
        let (value, weight) = self.entries.remove(key)?;
        self.total_weight = self.total_weight.saturating_sub(weight);
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        Some(value)
    }

    /// Inserts `value` with `weight`, returning evicted entries.
    pub(crate) fn insert_weighted(&mut self, key: K, value: V, weight: usize) -> Vec<V> {
        if let Some((_, old_w)) = self.entries.insert(key.clone(), (value, weight)) {
            self.total_weight = self.total_weight.saturating_sub(old_w);
        }
        self.total_weight = self.total_weight.saturating_add(weight);
        self.touch(&key);
        self.evict_preserving(&key)
    }

    /// Updates `key`'s weight and returns evicted entries.
    pub(crate) fn set_weight(&mut self, key: &K, weight: usize) -> Vec<V> {
        if let Some((_, w)) = self.entries.get_mut(key) {
            self.total_weight = self.total_weight.saturating_sub(*w).saturating_add(weight);
            *w = weight;
            self.touch(key);
        }
        self.evict_preserving(key)
    }

    fn evict_preserving(&mut self, keep: &K) -> Vec<V> {
        let mut evicted = Vec::new();
        while self.entries.len() > 1
            && (self.entries.len() > self.cap || self.total_weight > self.max_weight)
        {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if &old == keep {
                self.order.push_back(old);
                break;
            }
            if let Some((value, weight)) = self.entries.remove(&old) {
                self.total_weight = self.total_weight.saturating_sub(weight);
                evicted.push(value);
            }
        }
        evicted
    }

    /// Evicts oldest entries until at most `max_len` and `max_weight` remain.
    pub(crate) fn trim_to(&mut self, max_len: usize, max_weight: usize) -> Vec<V> {
        let mut evicted = Vec::new();
        let keep_min = usize::from(max_len > 0 && max_weight > 0);
        while self.entries.len() > keep_min
            && (self.entries.len() > max_len || self.total_weight > max_weight)
        {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if let Some((value, weight)) = self.entries.remove(&old) {
                self.total_weight = self.total_weight.saturating_sub(weight);
                evicted.push(value);
            }
        }
        evicted
    }

    /// Removes entries whose key matches `drop_when` and returns them.
    pub(crate) fn drain_if_key(&mut self, mut drop_when: impl FnMut(&K) -> bool) -> Vec<V> {
        let mut dropped = Vec::new();
        let mut kept = VecDeque::with_capacity(self.order.len());
        for key in std::mem::take(&mut self.order) {
            if drop_when(&key) {
                if let Some((value, weight)) = self.entries.remove(&key) {
                    self.total_weight = self.total_weight.saturating_sub(weight);
                    dropped.push(value);
                }
            } else {
                kept.push_back(key);
            }
        }
        self.order = kept;
        dropped
    }

    /// Removes entries matching `drop_when` and returns them.
    pub(crate) fn drain_if(&mut self, mut drop_when: impl FnMut(&V) -> bool) -> Vec<V> {
        let mut dropped = Vec::new();
        let mut kept = VecDeque::with_capacity(self.order.len());
        for key in std::mem::take(&mut self.order) {
            if self.entries.get(&key).is_some_and(|(v, _)| drop_when(v)) {
                if let Some((value, weight)) = self.entries.remove(&key) {
                    self.total_weight = self.total_weight.saturating_sub(weight);
                    dropped.push(value);
                }
            } else {
                kept.push_back(key);
            }
        }
        self.order = kept;
        dropped
    }

    pub(crate) fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.total_weight = 0;
    }

    fn touch(&mut self, key: &K) {
        if self.order.back() == Some(key) {
            return;
        }
        if let Some(pos) = self.order.iter().position(|k| k == key)
            && let Some(moved) = self.order.remove(pos)
        {
            self.order.push_back(moved);
            return;
        }
        self.order.push_back(key.clone());
    }
}
