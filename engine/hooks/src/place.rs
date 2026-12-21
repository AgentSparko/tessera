//! Where a rank sits among several, and its runner.

use crate::Error;
use tessera_engine_comm::Transport;
use tessera_graph::{DType, DimName, Graph, Parts};
use tessera_graph_passes::{DEFAULT_MIN_GATHER_ELEMS, MoeShard, Whole, shard_with};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{
    Cluster, Compute, Device, Knobs, Pins, Recipe, Settings, Site, Tag, Wires, ZoneKind, lower,
};
use tessera_run::{Rank, Run, Sum, sum_wire};

tessera_lower::knob_table! {
    kernel "shard" as ShardKnobs;
    min_gather_elems = DEFAULT_MIN_GATHER_ELEMS, knob 0..=usize::MAX as u64;
    own_unshard_elems = 0, knob 0..=usize::MAX as u64;
}

/// Max elements unsharded in owned graphs (`0` disables).
pub fn own_unshard_elems(knobs: &Knobs) -> usize {
    ShardKnobs::of(knobs).own_unshard_elems()
}

/// Accuracy-sensitive sites kept in f32 under native narrow activations.
const SAFE_SITES: [Site; 4] = [Site::Residual, Site::Router, Site::Logits, Site::Softmax];

/// A rank's zones and each rank's share of split weights.
pub struct Place {
    pub cluster: Cluster,
    pub parts: Parts,
    pub rank: u32,
    /// A persistent grid for the sums, if any.
    pub grid: Option<Box<dyn Sum>>,
    /// How routed experts split across ranks.
    pub moe: MoeShard,
    /// The wire dtype for sums the model leaves unpinned.
    pub wire: Option<DType>,
}

impl Place {
    /// One zone per rank, in rank order.
    pub fn new(cluster: Cluster, parts: Parts) -> Self {
        let rank = 0;
        Self {
            cluster,
            parts,
            rank,
            grid: None,
            moe: MoeShard::Ep,
            wire: None,
        }
    }

    /// Runs the sums through `grid`.
    pub fn with_grid(mut self, grid: Option<Box<dyn Sum>>) -> Self {
        self.grid = grid;
        self
    }

    /// Sends unpinned sums' parts as `wire`. `None`: the transport's dtype.
    pub fn with_wire(mut self, wire: Option<DType>) -> Self {
        self.wire = wire;
        self
    }

    /// Sets each cluster link's physical latency, rate and tag.
    pub fn with_link(mut self, latency: f64, rate: f64, tag: Tag) -> Self {
        self.cluster.relink(latency, rate, tag);
        self
    }

    /// Settles the wire dtype from transport and activation form.
    pub fn settle(&mut self, grid: Option<&dyn Sum>, pins: &Pins) {
        if self.wire.is_none() && grid.is_none() && pins.activations.name() == "bf16" {
            self.wire = Some(DType::Bf16);
        } else {
            self.wire = Some(sum_wire(self.wire, grid));
        }
    }

    /// Pins `g`'s sums: model pins, then `wires`, then setup.
    pub fn resolve(&self, g: Graph, wires: &Wires) -> Graph {
        let g = wires.pin(g);
        match self.wire {
            Some(wire) => g.wired(wire),
            None => g,
        }
    }

    /// Splits wide routed experts along inner width when `on`.
    pub fn with_moe_tp(mut self, on: bool) -> Self {
        self.moe = if on { MoeShard::Tp } else { MoeShard::Ep };
        self
    }

    /// Sets how routed experts split across ranks.
    pub fn with_moe(mut self, moe: MoeShard) -> Self {
        self.moe = moe;
        self
    }

    /// A zone per rank, all linked. No `parts`: even shares.
    pub fn mesh(ranks: usize, parts: Vec<u32>, gpu: bool) -> Self {
        let kind = match gpu {
            true => ZoneKind::Gpu,
            false => ZoneKind::Cpu,
        };
        let parts = match parts.is_empty() {
            true => Parts::even(ranks),
            false => Parts(parts),
        };
        Self::new(Cluster::mesh(ranks, kind), parts)
    }

    /// Logs unsharded weights on rank 0.
    pub fn log_whole(&self, g: &Graph, tag: &str, whole: &[Whole]) {
        if self.rank != 0 {
            return;
        }
        for w in whole {
            let path = &g.weights[w.weight as usize].path;
            eprintln!("tessera: {tag}{path:?} stays whole: {}", w.why);
        }
    }

    pub fn split(
        &self,
        g: &Graph,
        (pins, wires, knobs): (&Pins, &Wires, &Knobs),
    ) -> Result<Graph, Error> {
        let min_gather = ShardKnobs::of(knobs).min_gather_elems();
        let sharded = shard_with(g, &self.parts, &pins.shares(g), self.moe, min_gather)?;
        self.log_whole(g, "", &sharded.whole);
        Ok(self.resolve(sharded.graph, wires))
    }

    /// `device`, lowering this rank's copy of the plan.
    pub fn device(&self, device: Device) -> Device {
        let ranks = self.parts.ranks() as u32;
        let device = device.zoned(self.cluster.clone());
        let device = device.ranked((0..ranks).collect());
        device.uneven(self.parts.0.clone()).as_rank(self.rank)
    }
}

/// Opens a ranked runner with an optional persistent sum grid.
pub fn open_rank<T: Transport + 'static>(
    plan: tessera_lower::Plan,
    settings: &Settings,
    sums: T,
    grid: Option<Box<dyn Sum>>,
) -> Result<Box<dyn Run>, Error> {
    Ok(Box::new(Rank::open(plan, settings, sums)?.with_grid(grid)?))
}

/// Configures `runner` and loads its stored device model.
pub fn stored_device(
    runner: &mut dyn Run,
    recipe: &Recipe,
    settings: &Settings,
    place: Option<&Place>,
    profile: bool,
) -> Result<Device, Error> {
    runner.launching(recipe.launch);
    if profile {
        runner.profiling(settings.profile.is_some());
    }
    let mut device = Device::stored(runner.platform(), settings)
        .map_err(tessera_lower::Error::from)?
        .with(recipe);
    if let Some(place) = place {
        device = place.device(device);
    }
    runner.knobs(&device.knobs, &device.platform.arch);
    Ok(device)
}

/// Candidate devices `(f32, bf16)` when native activations apply.
fn native_candidates(device: &Device) -> (Device, Option<Device>) {
    let mut f32_pins = device.pins.clone().activations(F32_FORM);
    f32_pins.sites.retain(|_, f| f.name() != BF16_FORM.name());
    let f32_dev = device.clone().pinned(f32_pins);
    if !device.platform.native_bf16() {
        return (f32_dev, None);
    }
    let mut bf16_pins = device.pins.clone().activations(BF16_FORM);
    for site in SAFE_SITES {
        bf16_pins.sites.entry(site).or_insert(F32_FORM);
    }
    let exact_pinned = device
        .recipe()
        .scoped
        .iter()
        .rev()
        .find(|s| s.at == "*" && s.compute.is_some())
        .is_some_and(|s| s.compute == Some(Compute::Exact));
    let mut bf16_dev = device.clone().pinned(bf16_pins);
    if !exact_pinned {
        bf16_dev = bf16_dev.with_compute(Compute::Bf16);
    }
    (f32_dev, Some(bf16_dev))
}

/// Picks the cheaper device between `base` and `cand` across `probes`.
fn prefer_cheaper(
    base: Device,
    cand: Device,
    g: &Graph,
    entry: usize,
    probes: &[&[(DimName, u64)]],
) -> Result<Device, Error> {
    let mut ratio = 1.0f64;
    let mut compared = false;
    for sizes in probes {
        let base_plan = lower(g, entry, sizes, &base)?;
        let Ok(cand_plan) = lower(g, entry, sizes, &cand) else {
            return Ok(base);
        };
        let base_s = base.cost(&base_plan).seconds;
        let cand_s = cand.cost(&cand_plan).seconds;
        if base_s > 0.0 {
            ratio *= cand_s / base_s;
            compared = true;
        }
    }
    match compared && ratio < 1.0 {
        true => Ok(cand),
        false => Ok(base),
    }
}

/// Resolves native KV cache and activations by costing hardware forms.
pub fn resolve_activations(
    device: &Device,
    g: &Graph,
    entry: usize,
    sizes: &[(DimName, u64)],
) -> Result<Device, Error> {
    resolve_for(device, g, entry, &[sizes])
}

/// Resolves native KV cache and activations across probe launch shapes.
fn resolve_for(
    device: &Device,
    g: &Graph,
    entry: usize,
    probes: &[&[(DimName, u64)]],
) -> Result<Device, Error> {
    if !device.pins.needs_resolve() {
        return Ok(device.clone());
    }
    let mut cur = device.clone();
    if cur.pins.is_native_kept() {
        let f32_kv = cur.clone().pinned(cur.pins.clone().kept(F32_FORM));
        cur = if g.kept.is_empty() || !cur.platform.native_bf16() {
            f32_kv
        } else {
            let bf16_kv = cur.clone().pinned(cur.pins.clone().kept(BF16_FORM));
            prefer_cheaper(f32_kv, bf16_kv, g, entry, probes)?
        };
    }
    if cur.pins.is_native() {
        cur = match native_candidates(&cur) {
            (f32_dev, Some(bf16_dev)) => prefer_cheaper(f32_dev, bf16_dev, g, entry, probes)?,
            (f32_dev, None) => f32_dev,
        };
    }
    Ok(cur)
}

/// Resolves native KV and activations across decode and prefill shapes.
pub fn resolve_engine(
    device: &Device,
    g: &Graph,
    entry: usize,
    decode: &[(DimName, u64)],
) -> Result<Device, Error> {
    if !device.pins.needs_resolve() {
        return Ok(device.clone());
    }
    let dim_max = |name| {
        g.dims
            .iter()
            .find(|d| d.name == name)
            .map_or(0, |d| d.size.max())
    };
    let max_rows = dim_max(DimName::Rows).max(1);
    let experts = dim_max(DimName::Experts);
    let top_k = dim_max(DimName::TopK);
    let moe_scale = if experts > 0 && top_k > 0 {
        experts.div_ceil(top_k)
    } else {
        1
    };
    let cap_ctx = decode
        .iter()
        .find(|(d, _)| *d == DimName::Context)
        .map_or(u64::MAX, |(_, n)| *n);
    let tile_m = device
        .platform
        .bf16_tile()
        .or_else(|| device.platform.tile())
        .map_or(16, |t| t[0] as u64);
    // Scale probe rows so MoE experts hit MMA tiles.
    let prefill_rows = (tile_m * 4)
        .saturating_mul(moe_scale)
        .min(tessera_engine_settings::FAST_MAX_ROWS as u64)
        .min(max_rows)
        .min(cap_ctx);
    let cur_rows = decode
        .iter()
        .find(|(d, _)| *d == DimName::Rows)
        .map_or(1, |(_, n)| *n);
    if prefill_rows > cur_rows {
        let mut prefill = decode.to_vec();
        for (d, n) in &mut prefill {
            if *d == DimName::Rows {
                *n = prefill_rows;
            }
        }
        resolve_for(device, g, entry, &[decode, &prefill])
    } else {
        resolve_activations(device, g, entry, decode)
    }
}
