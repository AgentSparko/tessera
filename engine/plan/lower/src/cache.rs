//! Plans kept by their sizes, for launches that repeat.

use crate::Plan;
use crate::cost::Device;
use crate::{Error, Report, Wants, explain_upto, lower_upto};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use tessera_graph::{DimName, Graph, Op, Size};

/// Whether `g` has an attention op reading `Segments`.
fn uses_segments(g: &Graph) -> bool {
    g.nodes.iter().any(|n| match &n.op {
        Op::Attend(a) if a.sinks => true,
        Op::Attend(a) if !a.ragged => false,
        Op::Attend(a) if !a.picked => true,
        Op::Attend(_) => {
            let q_w = n
                .args
                .first()
                .and_then(|id| g.nodes[id.0 as usize].ty.shape.0.last());
            let v_w = n
                .args
                .get(2)
                .and_then(|id| g.nodes[id.0 as usize].ty.shape.0.last());
            q_w == v_w
        }
        _ => false,
    })
}

/// Whether any node in `g` depends on bounded `Context`.
fn uses_context(g: &Graph) -> bool {
    g.nodes.iter().any(|n| {
        n.ty.shape.0.iter().any(|e| {
            e.value(&g.dims, &|d| (d != DimName::Context).then_some(1))
                .is_none()
        })
    })
}

/// A plan holds while its graph and device stay unchanged.
pub type CacheKey = (u64, usize, Wants, Vec<(DimName, u64)>, Vec<DimName>, u64);
type Key = CacheKey;

/// Runtime dimensions are lowered at the next power of two.
const LEAST: u64 = 16;
/// Minimum Context bucket, capped to the graph's bound.
const LEAST_CONTEXT: u64 = 256;
/// Byte budget for cached plans (~2 KiB per step).
const MAX_PLAN_BYTES: usize = 512 * 1024 * 1024;
/// Step budget derived from `MAX_PLAN_BYTES` (~2 KiB per step).
const MAX_STEPS: usize = MAX_PLAN_BYTES / 2048;
/// Tighter plan step budget on unified-memory hosts (~256 MiB).
const UNIFIED_STEPS: usize = (256 * 1024 * 1024) / 2048;

/// Each runtime dimension's bucket, bound at launch.
pub type Bound = Vec<(DimName, u32)>;

/// Lowered plans by graph, entry and sizes, bounded by LRU.
pub struct Cache {
    plans: HashMap<Key, Arc<Plan>>,
    order: VecDeque<Key>,
    steps: usize,
    max_plans: usize,
    max_steps: usize,
    /// Each graph seen: address, hash, and dim usage flags.
    graphs: Vec<(*const Graph, u64, bool, bool)>,
    pub hits: usize,
}

impl Default for Cache {
    fn default() -> Self {
        Self::bounded(usize::MAX, MAX_STEPS)
    }
}

impl Cache {
    /// Creates a cache bounded by plan and step counts.
    pub(crate) fn bounded(max_plans: usize, max_steps: usize) -> Self {
        Self {
            plans: HashMap::new(),
            order: VecDeque::new(),
            steps: 0,
            max_plans,
            max_steps,
            graphs: Vec::new(),
            hits: 0,
        }
    }
    /// The graph's hash and lowering dim flags, cached once.
    fn graph(&mut self, g: &Graph) -> (u64, bool, bool) {
        let at = std::ptr::from_ref(g);
        match self.graphs.iter().find(|(seen, _, _, _)| *seen == at) {
            Some(&(_, hash, segs, ctx)) => (hash, segs, ctx),
            None => {
                let (hash, segs, ctx) = (g.hash(), uses_segments(g), uses_context(g));
                self.graphs.push((at, hash, segs, ctx));
                (hash, segs, ctx)
            }
        }
    }

    fn touch(&mut self, key: &Key) {
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(key.clone());
    }

    fn insert(&mut self, key: Key, plan: Plan) -> Arc<Plan> {
        self.insert_arc(key, Arc::new(plan))
    }

    fn insert_arc(&mut self, key: Key, arc: Arc<Plan>) -> Arc<Plan> {
        let added = arc.steps.len().max(1);
        if let Some(prev) = self.plans.insert(key.clone(), Arc::clone(&arc)) {
            self.steps = self.steps.saturating_sub(prev.steps.len().max(1));
        }
        self.steps = self.steps.saturating_add(added);
        self.touch(&key);
        while self.plans.len() > 1
            && (self.plans.len() > self.max_plans || self.steps > self.max_steps)
        {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if old == key {
                self.order.push_back(old);
                break;
            }
            if let Some(removed) = self.plans.remove(&old) {
                self.steps = self.steps.saturating_sub(removed.steps.len().max(1));
            }
        }
        arc
    }

    /// The plan for these sizes, lowered once per device state.
    pub fn lower(
        &mut self,
        g: &Graph,
        entry: usize,
        sizes: &[(DimName, u64)],
        device: &Device,
    ) -> Result<Plan, Error> {
        Ok(self.upto(g, entry, sizes, &[], device)?.0.clone())
    }

    /// A plan reading `upto` at launch, bound at their buckets.
    pub fn upto(
        &mut self,
        g: &Graph,
        entry: usize,
        sizes: &[(DimName, u64)],
        upto: &[DimName],
        device: &Device,
    ) -> Result<(&Plan, Bound), Error> {
        self.wanting(g, entry, Wants::ALL, sizes, upto, device)
    }

    /// Shared `Arc<Plan>` reading `upto` at launch, bound at their buckets.
    pub fn upto_shared(
        &mut self,
        g: &Graph,
        entry: usize,
        sizes: &[(DimName, u64)],
        upto: &[DimName],
        device: &Device,
    ) -> Result<(Arc<Plan>, Bound), Error> {
        self.wanting_shared(g, entry, Wants::ALL, sizes, upto, device)
    }

    /// Bucketed cache key and launch bindings for `sizes`.
    fn key_for(
        &mut self,
        g: &Graph,
        entry: usize,
        wants: Wants,
        sizes: &[(DimName, u64)],
        upto: &[DimName],
        device: &Device,
    ) -> (Key, Bound) {
        let mut bound = Vec::with_capacity(upto.len());
        // A bucket never passes its dimension's bound.
        let most = |name: DimName| match g.dims.iter().find(|d| d.name == name)?.size {
            Size::Bounded(m) => Some(m),
            _ => None,
        };
        let capped = |name: DimName, n: u64| most(name).map_or(n, |m| n.min(m));
        let bucket = |(name, n): &(DimName, u64)| match upto.contains(name) {
            // Segment counts start at one, contexts at their floor.
            true if *name == DimName::Segments => (*name, capped(*name, n.next_power_of_two())),
            true if *name == DimName::Context => (
                *name,
                capped(*name, n.next_power_of_two().max(LEAST_CONTEXT)),
            ),
            true => (*name, capped(*name, n.next_power_of_two().max(LEAST))),
            false => (*name, *n),
        };
        let (hash, seg_used, ctx_used) = self.graph(g);
        let mut rounded: Vec<(DimName, u64)> = sizes.iter().map(bucket).collect();
        for (name, n) in rounded.iter().filter(|(name, _)| upto.contains(name)) {
            bound.push((*name, *n as u32));
        }
        // Canonicalize upto dims that lowering never reads.
        for (name, n) in &mut rounded {
            if !upto.contains(name) {
                continue;
            }
            if *name == DimName::Segments && !seg_used {
                *n = 1;
            } else if *name == DimName::Context && !ctx_used {
                *n = capped(DimName::Context, LEAST_CONTEXT);
            }
        }
        let key = (
            hash,
            entry,
            wants,
            rounded,
            upto.to_vec(),
            device.generation(),
        );
        (key, bound)
    }

    /// As `upto`, with only the `wants` outputs.
    pub fn wanting(
        &mut self,
        g: &Graph,
        entry: usize,
        wants: Wants,
        sizes: &[(DimName, u64)],
        upto: &[DimName],
        device: &Device,
    ) -> Result<(&Plan, Bound), Error> {
        let (key, bound) = self.key_for(g, entry, wants, sizes, upto, device);
        if !self.plans.contains_key(&key) {
            let plan = lower_upto(g, entry, wants, &key.3, upto, device)?;
            self.insert(key.clone(), plan);
        } else {
            self.hits += 1;
            self.touch(&key);
        }
        Ok((&self.plans[&key], bound))
    }

    /// As `wanting`, returning a shared `Arc<Plan>` to avoid deep clones.
    pub fn wanting_shared(
        &mut self,
        g: &Graph,
        entry: usize,
        wants: Wants,
        sizes: &[(DimName, u64)],
        upto: &[DimName],
        device: &Device,
    ) -> Result<(Arc<Plan>, Bound), Error> {
        let (key, bound) = self.key_for(g, entry, wants, sizes, upto, device);
        if let Some(plan) = self.plans.get(&key).cloned() {
            self.hits += 1;
            self.touch(&key);
            return Ok((plan, bound));
        }
        let plan = lower_upto(g, entry, wants, &key.3, upto, device)?;
        let arc = self.insert(key, plan);
        Ok((arc, bound))
    }

    /// Computes the canonical cache key for one plan request.
    pub fn plan_key(
        &mut self,
        g: &Graph,
        entry: usize,
        wants: Wants,
        sizes: &[(DimName, u64)],
        upto: &[DimName],
        device: &Device,
    ) -> CacheKey {
        self.key_for(g, entry, wants, sizes, upto, device).0
    }
    pub fn peek_plan(&self, key: &CacheKey) -> Option<Arc<Plan>> {
        self.plans.get(key).cloned()
    }
    pub fn commit_plan(&mut self, key: CacheKey, plan: Plan) -> Arc<Plan> {
        self.insert(key, plan)
    }
    pub fn touch_cached(&mut self, key: CacheKey, plan: Arc<Plan>) -> Arc<Plan> {
        if self.plans.contains_key(&key) {
            self.hits += 1;
            self.touch(&key);
            plan
        } else {
            self.insert_arc(key, plan)
        }
    }

    /// Lowers and caches the plan while returning a fast-path report.
    pub fn explain(
        &mut self,
        g: &Graph,
        entry: usize,
        wants: Wants,
        sizes: &[(DimName, u64)],
        upto: &[DimName],
        device: &Device,
    ) -> Result<Report, Error> {
        let (key, _) = self.key_for(g, entry, wants, sizes, upto, device);
        let (plan, report) = explain_upto(g, entry, wants, &key.3, upto, device)?;
        if !self.plans.contains_key(&key) {
            self.insert(key, plan);
        } else {
            self.touch(&key);
        }
        Ok(report)
    }

    /// Scales the step budget for discrete or unified host memory.
    pub fn set_unified(&mut self, unified: bool) {
        self.max_steps = if unified { UNIFIED_STEPS } else { MAX_STEPS };
    }

    /// Sets the step budget, keeping at least `UNIFIED_STEPS`.
    pub fn set_max_steps(&mut self, max_steps: usize) {
        self.max_steps = max_steps.max(UNIFIED_STEPS);
    }

    pub fn len(&self) -> usize {
        self.plans.len()
    }

    /// Evicts least-recently-used plans until at most `max_plans` and `max_steps` remain.
    pub fn trim_to(&mut self, max_plans: usize, max_steps: usize) -> usize {
        let mut evicted = 0;
        let keep_min = usize::from(max_plans > 0 && max_steps > 0);
        while self.plans.len() > keep_min
            && (self.plans.len() > max_plans || self.steps > max_steps)
        {
            let Some(old) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.plans.remove(&old) {
                self.steps = self.steps.saturating_sub(removed.steps.len().max(1));
                evicted += 1;
            }
        }
        evicted
    }

    pub fn clear(&mut self) {
        self.plans.clear();
        self.order.clear();
        self.steps = 0;
    }

    pub fn total_steps(&self) -> usize {
        self.steps
    }
}
