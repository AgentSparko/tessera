//! A forward graph with its weights, launched as a whole.

use std::borrow::Cow;
use std::sync::Arc;
use tessera_engine_hooks::{Error, resolve_activations, stored_device};
use tessera_engine_settings::progress::{Progress, Unit};
use tessera_engine_settings::{Memory, Reads};
use tessera_graph::{DimExpr, DimName, Graph, Shape, Size};
use tessera_interp::Tensor;
use tessera_lower::{Cache, Device, Plan, Recipe, Settings, Weight};
use tessera_run::slice::{OVERLAP_EV_DONE, OVERLAP_EV_TAPS, OVERLAP_LANE};
use tessera_run::{Run, open, trim_heap};

/// Plans on a runner, lowered once per launch sizes.
struct Planned {
    runner: Box<dyn Run>,
    device: Device,
    plans: Cache,
    /// Single-threaded device and plan cache for concurrent host waves.
    wave_plans: Option<(Device, Cache)>,
    /// Entry that last recorded `static_ports`.
    static_entry: Option<usize>,
    /// Last uploaded `(held_gen, buf_idx, byte_off, byte_len)` per static input port.
    static_ports: Vec<Option<(u64, usize, usize, usize)>>,
}

/// The graph's runner.
enum Executor {
    Planned(Box<Planned>),
    /// The interpreter, for graphs without a lowering rule yet.
    Interpreted(Vec<Tensor>, tessera_interp::Store),
}

/// Planned shape metadata shared between feed and readback.
struct Layout {
    entry: usize,
    plan: Arc<Plan>,
    sizes: Vec<(DimName, u64)>,
    planned: Vec<(DimName, u64)>,
    bucketed: bool,
}

/// In-flight overlapped forward pass queued on `OVERLAP_LANE`.
enum PendingRun {
    Queued(Layout),
    Ready(Vec<Tensor>),
}

pub struct Model {
    graph: Graph,
    executor: Executor,
    /// How filed weights are read on the interpreter path.
    reads: Reads,
    /// Dimensions each launch sizes from its inputs.
    bounded: Vec<DimName>,
    /// Dimensions planned at power-of-two buckets.
    buckets: Vec<DimName>,
    /// Active overlapped forward pass awaiting `finish_overlap`.
    pending: Option<PendingRun>,
}

impl Drop for Model {
    fn drop(&mut self) {
        if self.pending.is_some() {
            let _ = self.finish_overlap();
        }
    }
}

/// Whether `name` appears bare on `entry` inputs.
fn ported(g: &Graph, entry: usize, name: DimName) -> bool {
    g.entries[entry].inputs.iter().any(|p| {
        p.ty.shape
            .0
            .iter()
            .any(|e| matches!(e, DimExpr::Dim(d) if *d == name))
    })
}

/// Input tensor source for a [`Model`] launch.
pub enum ModelInput<'a> {
    /// Host tensor uploaded to device before launch.
    Host(&'a Tensor),
    /// Device F32 `[rows, width]` matrix tail-padded to `[filled, width]`.
    DeviceRows {
        addr: u64,
        rows: usize,
        filled: usize,
        width: usize,
    },
}

impl ModelInput<'_> {
    fn shape(&self) -> Cow<'_, [usize]> {
        match *self {
            Self::Host(t) => Cow::Borrowed(&t.shape),
            Self::DeviceRows { filled, width, .. } => Cow::Owned(vec![filled, width]),
        }
    }
}

/// Each bounded dimension's size, read off `entry` inputs' shapes.
fn sizes_of(
    g: &Graph,
    entry: usize,
    bounded: &[DimName],
    inputs: &[&Tensor],
) -> Result<Vec<(DimName, u64)>, Error> {
    let shapes: Vec<&[usize]> = inputs.iter().map(|t| t.shape.as_slice()).collect();
    sizes_from_shapes(g, entry, bounded, &shapes)
}

fn sizes_from_shapes(
    g: &Graph,
    entry: usize,
    bounded: &[DimName],
    shapes: &[&[usize]],
) -> Result<Vec<(DimName, u64)>, Error> {
    let mut sizes: Vec<(DimName, u64)> = Vec::new();
    for (port, shape) in g.entries[entry].inputs.iter().zip(shapes) {
        for (axis, n) in port.ty.shape.0.iter().zip(*shape) {
            if let DimExpr::Dim(name) = axis
                && bounded.contains(name)
                && !sizes.iter().any(|(d, _)| d == name)
            {
                sizes.push((*name, *n as u64));
            }
        }
    }
    for d in &g.dims {
        if let Size::Bounded(max) = d.size
            && !ported(g, entry, d.name)
            && !sizes.iter().any(|(n, _)| *n == d.name)
        {
            sizes.push((d.name, max));
        }
    }
    if sizes.len() != bounded.len() {
        return Err(Error::InputAxis);
    }
    Ok(sizes)
}

/// `shape` at `sizes`.
fn extents(g: &Graph, shape: &Shape, sizes: &[(DimName, u64)]) -> Vec<usize> {
    let size = |name| sizes.iter().find(|(d, _)| *d == name).map(|(_, n)| *n);
    let axis = |e: &DimExpr| e.value(&g.dims, &size).unwrap_or(1) as usize;
    shape.0.iter().map(axis).collect()
}

/// `t` at `want`, a bucketed axis cut or zero filled.
fn fitted(t: &Tensor, axes: &Shape, want: &[usize], buckets: &[DimName]) -> Result<Tensor, Error> {
    for (i, e) in axes.0.iter().enumerate() {
        let whole = matches!(e, DimExpr::Dim(d) if buckets.contains(d));
        if t.shape[i] != want[i] && !whole {
            return Err(Error::BucketAxis);
        }
    }
    let width = t.bytes().len() / t.len().max(1);
    let mut out = Tensor::zeros(want.to_vec(), t.dtype());
    copy(t.bytes(), &t.shape, out.bytes_mut(), want, width);
    Ok(out)
}

/// The rows both shapes hold, from `from` into `to`.
fn copy(from: &[u8], have: &[usize], to: &mut [u8], want: &[usize], width: usize) {
    if have == want {
        return to.copy_from_slice(from);
    }
    let (Some((&n, have)), Some((&m, want))) = (have.split_first(), want.split_first()) else {
        return to.copy_from_slice(from);
    };
    let (a, b) = (
        have.iter().product::<usize>(),
        want.iter().product::<usize>(),
    );
    for i in 0..n.min(m) {
        let (src, dst) = (
            &from[i * a * width..][..a * width],
            &mut to[i * b * width..],
        );
        copy(src, have, &mut dst[..b * width], want, width);
    }
}

/// `w` as floats in the graph's shape.
fn floats(g: &Graph, at: usize, w: &Weight) -> Tensor {
    let axis = |e: &DimExpr| e.value(&g.dims, &|_| None).unwrap_or(1) as usize;
    let shape: Vec<usize> = g.weights[at].ty.shape.0.iter().map(axis).collect();
    match w {
        Weight::Floats(t) => Tensor::f32(shape, t.floats().unwrap_or_default().to_vec()),
        Weight::Packed(f, bytes) => Tensor::f32(shape, f.unpack_all(bytes)),
        Weight::Filed(..) => unreachable!("read before it gets here"),
    }
}

/// Maximum size of every bounded dimension in `g`.
fn max_bounds(g: &Graph) -> Vec<(DimName, u64)> {
    g.dims
        .iter()
        .filter_map(|d| match d.size {
            Size::Bounded(max) => Some((d.name, max)),
            Size::Fixed(_) => None,
        })
        .collect()
}

/// Minimum launch size of every bounded dimension in `g`.
fn min_bounds(g: &Graph) -> Vec<(DimName, u64)> {
    g.dims
        .iter()
        .filter_map(|d| match d.size {
            Size::Bounded(max) => Some((d.name, if ported(g, 0, d.name) { 1 } else { max })),
            Size::Fixed(_) => None,
        })
        .collect()
}

impl Model {
    /// A runner for `graph`, else the interpreter.
    pub fn open(graph: Graph, recipe: &Recipe, settings: &Settings) -> Result<Self, Error> {
        Self::open_with(graph, recipe, settings, true)
    }

    /// As `open`, without warming maximum bounds (for sparse-growth graphs).
    pub(crate) fn open_lazy(
        graph: Graph,
        recipe: &Recipe,
        settings: &Settings,
    ) -> Result<Self, Error> {
        Self::open_with(graph, recipe, settings, false)
    }

    fn open_with(
        graph: Graph,
        recipe: &Recipe,
        settings: &Settings,
        warm: bool,
    ) -> Result<Self, Error> {
        let device = Device::guess(settings).with(recipe);
        let bounded: Vec<DimName> = (graph.dims.iter())
            .filter(|d| matches!(d.size, Size::Bounded(_)))
            .map(|d| d.name)
            .collect();
        let least = min_bounds(&graph);
        let probe = max_bounds(&graph);
        let mut plans = Cache::default();
        let planned = match resolve_activations(&device, &graph, 0, &probe) {
            Ok(dev) => plans.lower(&graph, 0, &least, &dev).map_err(Error::from),
            Err(e) => Err(e),
        };
        let executor = match planned {
            Err(Error::Lower(tessera_lower::Error::Unsupported(_))) => {
                Executor::Interpreted(Vec::new(), tessera_interp::Store::default())
            }
            planned => {
                let mut runner = open(planned?, settings)?;
                runner.profiling(settings.profile.is_some());
                let device = stored_device(runner.as_mut(), recipe, settings, None, false)?;
                let device = resolve_activations(&device, &graph, 0, &probe)?;
                if recipe.pins.needs_resolve() {
                    plans = Cache::default();
                    let plan = plans.lower(&graph, 0, &least, &device)?;
                    runner.replan(&plan)?;
                }
                if warm
                    && probe != least
                    && (tessera_run::sizer::counting()
                        || tessera_run::check::active()
                        || matches!(settings.memory, Memory::Bytes(_)))
                {
                    let (full, _) = plans.upto_shared(&graph, 0, &probe, &[], &device)?;
                    runner.replan_shared(full)?;
                }
                Executor::Planned(Box::new(Planned {
                    runner,
                    device,
                    plans,
                    wave_plans: None,
                    static_entry: None,
                    static_ports: Vec::new(),
                }))
            }
        };
        Ok(Self {
            graph,
            executor,
            reads: settings.reads,
            bounded,
            buckets: Vec::new(),
            pending: None,
        })
    }

    /// Plans per bucket of `dims`. Pads with zeros: causal only.
    pub fn bucketed(mut self, dims: &[DimName]) -> Self {
        self.buckets = dims.to_vec();
        self
    }

    /// Opens `graph` and loads `weights`, reporting both as steps.
    pub fn open_loaded(
        graph: Graph,
        recipe: &Recipe,
        settings: &Settings,
        weights: &[Weight],
        progress: &Progress,
    ) -> Result<Self, Error> {
        Self::open_loaded_with(graph, recipe, settings, weights, progress, true)
    }

    /// Opens `graph` lazily and loads `weights`, skipping max-bound warming.
    pub fn open_loaded_lazy(
        graph: Graph,
        recipe: &Recipe,
        settings: &Settings,
        weights: &[Weight],
        progress: &Progress,
    ) -> Result<Self, Error> {
        Self::open_loaded_with(graph, recipe, settings, weights, progress, false)
    }

    fn open_loaded_with(
        graph: Graph,
        recipe: &Recipe,
        settings: &Settings,
        weights: &[Weight],
        progress: &Progress,
        warm: bool,
    ) -> Result<Self, Error> {
        let compiling = progress.step("compile", Unit::Items, None);
        let mut model = Self::open_with(graph, recipe, settings, warm)?;
        compiling.finish();
        let step = progress.step("weights", Unit::Items, Some(weights.len() as u64));
        for (at, w) in weights.iter().enumerate() {
            model.load_one(at as u32, w)?;
            step.add(1);
        }
        step.finish();
        trim_heap();
        Ok(model)
    }

    /// Takes the graph's weights, in its order.
    pub fn load(&mut self, weights: &[Weight]) -> Result<(), Error> {
        for (at, w) in weights.iter().enumerate() {
            self.load_one(at as u32, w)?;
        }
        trim_heap();
        Ok(())
    }

    /// Takes the weight at `at`, so weights can stream in.
    pub fn load_one(&mut self, at: u32, w: &Weight) -> Result<(), Error> {
        match &mut self.executor {
            Executor::Planned(p) => p.runner.load_weight(at, w)?,
            Executor::Interpreted(kept, _) => {
                let read = w.held(self.reads);
                let read = read.map_err(|e| tessera_run::Error::WeightRead(at, e))?;
                let w = read.as_ref().unwrap_or(w);
                let at = at as usize;
                if kept.len() <= at {
                    kept.resize(at + 1, Tensor::f32(vec![0], Vec::new()));
                }
                kept[at] = floats(&self.graph, at, w);
            }
        }
        Ok(())
    }

    /// Whether the interpreter runs the graph.
    pub fn interpreted(&self) -> bool {
        matches!(self.executor, Executor::Interpreted(..))
    }

    /// The backend and hardware under the runner, or the interpreter.
    pub fn device(&self) -> String {
        match &self.executor {
            Executor::Planned(p) => p.runner.device(),
            Executor::Interpreted(..) => "interpreter".into(),
        }
    }

    /// Whether the underlying runner supports side-lane overlap.
    pub fn supports_overlap(&self) -> bool {
        matches!(&self.executor, Executor::Planned(p) if p.runner.supports_overlap())
    }

    /// Lowers and replans the graph at maximum bounded dimensions.
    pub fn warm_bounds(&mut self) -> Result<(), Error> {
        if self.pending.is_some() {
            let _ = self.finish_overlap()?;
        }
        let Executor::Planned(p) = &mut self.executor else {
            return Ok(());
        };
        let probe = max_bounds(&self.graph);
        if probe.is_empty() || probe == min_bounds(&self.graph) {
            return Ok(());
        }
        let (plan, _) = p
            .plans
            .upto_shared(&self.graph, 0, &probe, &self.buckets, &p.device)?;
        p.runner.replan_shared(plan)?;
        Ok(())
    }

    /// Plans a launch on `inputs` without running it.
    pub fn plan_for(&mut self, inputs: &[Tensor]) -> Result<(), Error> {
        let refs: Vec<&Tensor> = inputs.iter().collect();
        self.plan_for_refs(&refs)
    }

    /// Plans a launch on borrowed `inputs` without running it.
    pub fn plan_for_refs(&mut self, inputs: &[&Tensor]) -> Result<(), Error> {
        if self.pending.is_some() {
            let _ = self.finish_overlap()?;
        }
        let Executor::Planned(p) = &mut self.executor else {
            return Ok(());
        };
        let g = &self.graph;
        let sizes = sizes_of(g, 0, &self.bounded, inputs)?;
        let (plan, _) = p
            .plans
            .upto_shared(g, 0, &sizes, &self.buckets, &p.device)?;
        p.runner.replan_shared(plan)?;
        Ok(())
    }

    /// One launch of the forward entry: every output, in order.
    pub fn run(&mut self, inputs: &[Tensor]) -> Result<Vec<Tensor>, Error> {
        let refs: Vec<&Tensor> = inputs.iter().collect();
        self.run_refs(&refs)
    }

    /// One launch of the forward entry from borrowed input tensors.
    pub fn run_refs(&mut self, inputs: &[&Tensor]) -> Result<Vec<Tensor>, Error> {
        self.run_refs_static(inputs, 0)
    }

    /// Runs multiple independent forward inputs concurrently when supported.
    pub fn run_batch(&mut self, batches: &[Vec<Tensor>]) -> Result<Vec<Vec<Tensor>>, Error> {
        if batches.len() <= 1 || !self.buckets.is_empty() {
            let mut out = Vec::with_capacity(batches.len());
            for inputs in batches {
                out.push(self.run(inputs)?);
            }
            return Ok(out);
        }
        if self.pending.is_some() {
            let _ = self.finish_overlap()?;
        }
        if let Executor::Planned(p) = &mut self.executor {
            let g = &self.graph;
            let (wave_dev, wave_cache) = p.wave_plans.get_or_insert_with(|| {
                let mut dev = p.device.clone();
                let _ = dev.knobs.set("cpu_trellis_a8:target_groups", 1);
                (dev, Cache::default())
            });
            let mut plans = Vec::with_capacity(batches.len());
            let mut can_batch = true;
            for inputs in batches {
                let refs: Vec<&Tensor> = inputs.iter().collect();
                let sizes = sizes_of(g, 0, &self.bounded, &refs)?;
                let (plan, bound) = wave_cache.upto_shared(g, 0, &sizes, &[], wave_dev)?;
                if !bound.is_empty() {
                    can_batch = false;
                    break;
                }
                plans.push(plan);
            }
            if can_batch {
                let refs: Vec<Vec<&Tensor>> = batches.iter().map(|b| b.iter().collect()).collect();
                let jobs: Vec<(&Plan, &[&Tensor])> = plans
                    .iter()
                    .zip(&refs)
                    .map(|(plan, r)| (plan.as_ref(), r.as_slice()))
                    .collect();
                if let Some(outs) = p.runner.run_many(&jobs)? {
                    return Ok(outs);
                }
            }
        }
        let mut out = Vec::with_capacity(batches.len());
        for inputs in batches {
            out.push(self.run(inputs)?);
        }
        Ok(out)
    }

    /// Launches the forward entry from host or device inputs.
    pub fn run_inputs(&mut self, inputs: &[ModelInput<'_>]) -> Result<Vec<Tensor>, Error> {
        if inputs.iter().all(|i| matches!(i, ModelInput::Host(_))) {
            let refs: Vec<&Tensor> = inputs
                .iter()
                .map(|i| match i {
                    ModelInput::Host(t) => *t,
                    ModelInput::DeviceRows { .. } => unreachable!(),
                })
                .collect();
            return self.run_refs(&refs);
        }
        if self.pending.is_some() {
            let _ = self.finish_overlap()?;
        }
        let g = &self.graph;
        let owned: Vec<Cow<'_, [usize]>> = inputs.iter().map(ModelInput::shape).collect();
        let shapes: Vec<&[usize]> = owned.iter().map(|s| s.as_ref()).collect();
        let sizes = sizes_from_shapes(g, 0, &self.bounded, &shapes)?;
        let Executor::Planned(p) = &mut self.executor else {
            return Err(tessera_run::Error::Unaddressed(0).into());
        };
        let (plan, bound) = p
            .plans
            .upto_shared(g, 0, &sizes, &self.buckets, &p.device)?;
        if !bound.is_empty() {
            return Err(Error::BucketAxis);
        }
        p.runner.replan_shared(plan.clone())?;
        p.runner.bind_all(&bound);
        p.static_entry = None;
        p.static_ports.clear();
        if inputs.len() != plan.inputs.len() {
            return Err(tessera_run::Error::InputCount.into());
        }
        for (at, (&slot, inp)) in plan.inputs.iter().zip(inputs).enumerate() {
            if let ModelInput::Host(t) = *inp {
                if t.dtype() != slot.form.dtype() || t.len() != slot.len {
                    return Err(tessera_run::Error::InputShape(at).into());
                }
                p.runner.write(slot, t.view())?;
            }
        }
        for (at, (&slot, inp)) in plan.inputs.iter().zip(inputs).enumerate() {
            if let ModelInput::DeviceRows {
                addr,
                rows,
                filled,
                width,
            } = *inp
            {
                if !crate::plain_f32(slot)
                    || rows == 0
                    || rows > filled
                    || slot.len != filled * width
                {
                    return Err(tessera_run::Error::InputShape(at).into());
                }
                crate::fill_d2d(&mut *p.runner, slot, addr, width, rows, filled)?;
            }
        }
        p.runner.submit(0..plan.steps.len())?;
        let layout = Layout {
            entry: 0,
            plan,
            sizes,
            planned: Vec::new(),
            bucketed: false,
        };
        read_outputs(p, g, &self.buckets, &layout)
    }

    /// Forward launch treating ports `0..static_prefix` as invariant across calls.
    pub fn run_refs_static(
        &mut self,
        inputs: &[&Tensor],
        static_prefix: usize,
    ) -> Result<Vec<Tensor>, Error> {
        self.run_entry_static(0, inputs, static_prefix)
    }

    /// Launches `entry`, keeping ports `0..static_prefix` cached on device.
    pub fn run_entry_static(
        &mut self,
        entry: usize,
        inputs: &[&Tensor],
        static_prefix: usize,
    ) -> Result<Vec<Tensor>, Error> {
        if self.pending.is_some() {
            let _ = self.finish_overlap()?;
        }
        let g = &self.graph;
        let sizes = sizes_of(g, entry, &self.bounded, inputs)?;
        match &mut self.executor {
            Executor::Interpreted(weights, store) => {
                let owned: Vec<Tensor> = inputs.iter().map(|t| (*t).clone()).collect();
                tessera_interp::run_kept(g, weights, store, entry, &owned).map_err(Error::from)
            }
            Executor::Planned(p) => {
                let layout =
                    prepare_and_feed(p, g, entry, &self.buckets, sizes, inputs, static_prefix)?;
                p.runner.submit(0..layout.plan.steps.len())?;
                read_outputs(p, g, &self.buckets, &layout)
            }
        }
    }

    /// Clears cached static-port upload keys before new inputs.
    pub fn clear_static(&mut self) {
        if let Executor::Planned(p) = &mut self.executor {
            p.static_entry = None;
            p.static_ports.clear();
        }
    }

    /// Queues a forward launch on `OVERLAP_LANE` without blocking the host.
    pub fn launch_overlap(&mut self, inputs: &[&Tensor]) -> Result<(), Error> {
        if self.pending.is_some() {
            let _ = self.finish_overlap()?;
        }
        if !self.supports_overlap() {
            let outs = self.run_refs(inputs)?;
            self.pending = Some(PendingRun::Ready(outs));
            return Ok(());
        }
        let g = &self.graph;
        let sizes = sizes_of(g, 0, &self.bounded, inputs)?;
        let Executor::Planned(p) = &mut self.executor else {
            unreachable!("supports_overlap requires a planned runner");
        };
        let layout = prepare_and_feed(p, g, 0, &self.buckets, sizes, inputs, 0)?;
        p.runner.record_lane(0, OVERLAP_EV_TAPS)?;
        p.runner.set_lane(OVERLAP_LANE);
        let res = (|| -> Result<(), Error> {
            p.runner.wait_lane(OVERLAP_LANE, OVERLAP_EV_TAPS)?;
            p.runner.queue(0..layout.plan.steps.len())?;
            p.runner.record_lane(OVERLAP_LANE, OVERLAP_EV_DONE)?;
            Ok(())
        })();
        p.runner.set_lane(0);
        res?;
        self.pending = Some(PendingRun::Queued(layout));
        Ok(())
    }

    /// Toggles per-step kernel profiling on the runner.
    pub fn set_profiling(&mut self, on: bool) {
        if let Executor::Planned(p) = &mut self.executor {
            p.runner.profiling(on);
        }
    }

    /// Takes the accumulated kernel profile from the runner.
    pub fn take_profile(&mut self) -> Option<tessera_run::Profile> {
        let Executor::Planned(p) = &mut self.executor else {
            return None;
        };
        p.runner.take_profile()
    }

    /// Returns lowering diagnostics and the lowered plan.
    pub fn explain_launch(
        &mut self,
        sizes: &[(DimName, u64)],
    ) -> Result<Option<(tessera_lower::Report, Arc<Plan>)>, Error> {
        self.explain_entry(0, sizes)
    }

    /// Returns lowering diagnostics and plan for `entry`.
    pub fn explain_entry(
        &mut self,
        entry: usize,
        sizes: &[(DimName, u64)],
    ) -> Result<Option<(tessera_lower::Report, Arc<Plan>)>, Error> {
        let Executor::Planned(p) = &mut self.executor else {
            return Ok(None);
        };
        let wants = tessera_lower::Wants::ALL;
        let report = p
            .plans
            .explain(&self.graph, entry, wants, sizes, &[], &p.device)?;
        let (plan, _) = p
            .plans
            .upto_shared(&self.graph, entry, sizes, &self.buckets, &p.device)?;
        Ok(Some((report, plan)))
    }

    /// Returns lowering diagnostics at maximum bounded graph sizes.
    pub fn explain_max(&mut self) -> Result<Option<(tessera_lower::Report, Arc<Plan>)>, Error> {
        let probe = max_bounds(&self.graph);
        self.explain_launch(&probe)
    }

    /// Waits for and reads outputs from the active overlapped launch.
    pub fn finish_overlap(&mut self) -> Result<Option<Vec<Tensor>>, Error> {
        let Some(pending) = self.pending.take() else {
            return Ok(None);
        };
        match pending {
            PendingRun::Ready(outs) => Ok(Some(outs)),
            PendingRun::Queued(layout) => {
                let Executor::Planned(p) = &mut self.executor else {
                    unreachable!("queued overlap requires a planned runner");
                };
                p.runner.wait_lane(0, OVERLAP_EV_DONE)?;
                let outs = read_outputs(p, &self.graph, &self.buckets, &layout)?;
                Ok(Some(outs))
            }
        }
    }
}

/// Lowers, binds, pads if bucketed, and feeds inputs into `p.runner`.
fn prepare_and_feed(
    p: &mut Planned,
    g: &Graph,
    entry: usize,
    buckets: &[DimName],
    sizes: Vec<(DimName, u64)>,
    inputs: &[&Tensor],
    static_prefix: usize,
) -> Result<Layout, Error> {
    let (plan, bound) = p.plans.upto_shared(g, entry, &sizes, buckets, &p.device)?;
    p.runner.replan_shared(plan.clone())?;
    p.runner.bind_all(&bound);
    if bound.is_empty() {
        let views: Vec<_> = inputs.iter().map(|t| t.view()).collect();
        if static_prefix == 0 {
            p.static_entry = None;
            p.static_ports.clear();
            p.runner.feed(&views)?;
        } else {
            if p.static_entry != Some(entry) {
                p.static_ports.clear();
                p.static_entry = Some(entry);
            }
            let keep = static_prefix.min(plan.inputs.len());
            p.static_ports.resize(keep, None);
            let held_gen = p.runner.held().generation();
            let mut skip = vec![false; inputs.len()];
            let mut next = vec![None; keep];
            for i in 0..keep {
                let (buf, off, len) = p.runner.held().slot_id(plan.inputs[i]);
                let key = (held_gen, buf, off, len);
                skip[i] = p.static_ports[i] == Some(key);
                next[i] = Some(key);
            }
            p.runner.feed_skip(&views, &skip)?;
            p.static_ports = next;
        }
        return Ok(Layout {
            entry,
            plan,
            sizes,
            planned: Vec::new(),
            bucketed: false,
        });
    }
    p.static_entry = None;
    p.static_ports.clear();
    let mut planned = sizes.clone();
    for (name, n) in &bound {
        let at = planned.iter_mut().find(|(d, _)| d == name);
        at.expect("a bounded dimension").1 = u64::from(*n);
    }
    // Inputs pad with zeros to the bucket.
    let entry_def = &g.entries[entry];
    let mut fed = Vec::with_capacity(inputs.len());
    for (at, (t, port)) in inputs.iter().zip(&entry_def.inputs).enumerate() {
        let axes = &port.ty.shape;
        if !t.filled() || t.shape != extents(g, axes, &sizes) {
            return Err(tessera_run::Error::InputShape(at).into());
        }
        let want = extents(g, axes, &planned);
        fed.push(match t.shape == want {
            true => Cow::Borrowed(*t),
            false => Cow::Owned(fitted(t, axes, &want, buckets)?),
        });
    }
    let views: Vec<_> = fed.iter().map(|t| t.view()).collect();
    p.runner.feed(&views)?;
    Ok(Layout {
        entry,
        plan,
        sizes,
        planned,
        bucketed: true,
    })
}

/// Reads and unpads outputs from `p.runner` after execution completes.
fn read_outputs(
    p: &Planned,
    g: &Graph,
    buckets: &[DimName],
    layout: &Layout,
) -> Result<Vec<Tensor>, Error> {
    if !layout.bucketed {
        let slots: Vec<_> = layout.plan.outputs.iter().map(|o| o.slot).collect();
        return Ok(p.runner.read_many(&slots)?);
    }
    let entry = &g.entries[layout.entry];
    let mut out = Vec::with_capacity(layout.plan.outputs.len());
    for (o, at) in layout.plan.outputs.iter().zip(&entry.outputs) {
        let axes = &g.nodes[at.node.0 as usize].ty.shape;
        let view = p.runner.held().view(o.slot);
        let view = view.reshape(extents(g, axes, &layout.planned));
        let full = view.and_then(|v| v.to_tensor());
        let full = full.map_err(tessera_run::Error::from)?;
        let want = extents(g, axes, &layout.sizes);
        out.push(match full.shape == want {
            true => full,
            false => fitted(&full, axes, &want, buckets)?,
        });
    }
    Ok(out)
}
