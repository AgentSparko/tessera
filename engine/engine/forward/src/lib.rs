//! Multi-slot runner for step graphs with kept state.

pub mod bounded_compact;
#[cfg(test)]
mod bounded_compact_test;
mod bounded_io;
#[cfg(test)]
mod bounded_io_test;
pub mod bounded_kv;
#[cfg(test)]
mod bounded_kv_test;
mod bounded_pool;
mod live;
mod lower;
#[cfg(test)]
mod lower_test;
mod model;
mod offload;
#[cfg(test)]
mod offload_test;
pub mod owned;
pub mod probe;
pub mod recipe;
#[cfg(test)]
mod recipe_test;
pub mod retune;
mod scorer;
#[cfg(test)]
mod scorer_test;
mod split;
#[cfg(test)]
mod step_graph_test;
pub mod variants;

pub use bounded_compact::{BoundedState, BoundedStats, add_frame_dim};
pub use bounded_io::{chunk_picks, global_kept_bytes};
pub use bounded_kv::{BoundedKvConfig, BoundedKvMode, BoundedKvPlan};
pub use live::{Live, LiveMark};
pub use lower::Lower;
pub use model::{Model, ModelInput};
pub use offload::diffusers_offload;
pub use scorer::DenseScorer;
pub use split::{HALF_ROWS, split_batch};
use tessera_engine_hooks::{
    Error, context_bucket, lanes, resolve_engine, row_bucket, stored_device,
};
use tessera_graph::DimName::{Context, Picks, Rows, Segments, Seqs};
use tessera_graph::{DType, DimName, EntryKind, Graph};
use tessera_interp::Tensor;
use tessera_lower::{Cache, Device, Recipe, Settings, Slot, Wants, Weight};
use tessera_run::{Error as RunError, Run, SampleRow, TapStageOp, TapStageOut, open};

const VARY: [DimName; 2] = [Context, Segments];
type PlanSizes = (Vec<(DimName, u64)>, &'static [DimName], usize);

/// Input tensor source for a [`StepRunner`] launch.
pub enum StepInput<'a> {
    /// Host tensor uploaded to device before launch.
    Host(&'a Tensor),
    /// Device-resident F32 buffer copied D2D (`[rows, width]`).
    Device { addr: u64, width: usize },
    /// Device-resident U32 vector copied D2D (`[rows]`).
    DeviceU32 { addr: u64 },
    /// Host F32 prefix rows followed by device F32 tail.
    Prepend {
        head: &'a [f32],
        tail_addr: u64,
        width: usize,
    },
}

fn init_sizes(graph: &Graph, slots: usize) -> Vec<(DimName, u64)> {
    let mut s = vec![(Seqs, slots as u64), (Rows, 1), (Context, 1), (Segments, 1)];
    if graph.dims.iter().any(|d| d.name == Picks) {
        s.push((Picks, 1));
    }
    s
}

fn pad_host(tensor: &Tensor, rows: usize, filled: usize, at: usize) -> Result<Tensor, Error> {
    if rows == 0 || !tensor.len().is_multiple_of(rows) {
        return Err(RunError::InputShape(at).into());
    }
    let stride = tensor.len() / rows;
    let row_bytes = stride * tensor.dtype().bytes();
    let src = tensor.bytes();
    let tail = &src[(rows - 1) * row_bytes..rows * row_bytes];
    let mut out = Vec::with_capacity(filled * row_bytes);
    out.extend_from_slice(&src[..rows * row_bytes]);
    for _ in rows..filled {
        out.extend_from_slice(tail);
    }
    let mut shape = tensor.shape.clone();
    if let Some(first) = shape.first_mut()
        && *first == rows
    {
        *first = filled;
    } else {
        shape = vec![filled * stride];
    }
    Ok(Tensor::from_bytes(shape, tensor.dtype(), &out))
}

pub(crate) fn plain_f32(slot: Slot) -> bool {
    slot.form.dtype() == DType::F32 && slot.form.block() == 1 && slot.form.bytes(1) == 4
}

fn pad_d2d_tail(
    runner: &mut dyn Run,
    slot: Slot,
    width: usize,
    rows: usize,
    filled: usize,
) -> Result<(), Error> {
    if filled <= rows {
        return Ok(());
    }
    let row_bytes = width * 4;
    let base = runner.address(slot).ok_or(RunError::Unaddressed(0))?;
    let (tail, mut have) = (rows - 1, 1usize);
    let tail_addr = base + (tail * row_bytes) as u64;
    while tail + have < filled {
        let chunk = have.min(filled - (tail + have));
        runner.copy_from(
            slot,
            (tail + have) * row_bytes,
            tail_addr,
            chunk * row_bytes,
        )?;
        have += chunk;
    }
    Ok(())
}

pub(crate) fn fill_d2d(
    runner: &mut dyn Run,
    slot: Slot,
    addr: u64,
    width: usize,
    rows: usize,
    filled: usize,
) -> Result<(), Error> {
    runner.copy_from(slot, 0, addr, rows * width * 4)?;
    pad_d2d_tail(runner, slot, width, rows, filled)
}

#[allow(clippy::too_many_arguments)]
fn fill_prepend(
    runner: &mut dyn Run,
    slot: Slot,
    head: &[f32],
    tail_addr: u64,
    width: usize,
    rows: usize,
    filled: usize,
    at: usize,
) -> Result<(), Error> {
    if !plain_f32(slot) || rows == 0 || width == 0 || slot.len != filled * width {
        return Err(RunError::InputShape(at).into());
    }
    if !head.len().is_multiple_of(width) {
        return Err(RunError::InputShape(at).into());
    }
    let head_rows = head.len() / width;
    if head_rows > rows {
        return Err(RunError::InputShape(at).into());
    }
    let row_bytes = width * 4;
    if head_rows > 0 {
        let mut bytes = Vec::with_capacity(head.len() * 4);
        for &v in head {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        runner.held_mut().upload_at(slot, 0, &bytes)?;
    }
    let tail_rows = rows - head_rows;
    if tail_rows > 0 {
        runner.copy_from(
            slot,
            head_rows * row_bytes,
            tail_addr,
            tail_rows * row_bytes,
        )?;
    }
    pad_d2d_tail(runner, slot, width, rows, filled)
}

macro_rules! delegate_runner {
    ($(#[doc = $doc:literal] $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty;)*) => {
        $(
            #[doc = $doc]
            pub fn $name(&mut self, $($arg: $ty),*) -> Result<$ret, Error> {
                Ok(self.runner.$name($($arg),*)?)
            }
        )*
    };
}

/// Runs arbitrary multi-slot step graphs while keeping KV/recurrent state.
pub struct StepRunner {
    graph: Graph,
    runner: Box<dyn Run>,
    device: Device,
    plans: Cache,
    context: usize,
    slots: usize,
    max_rows: usize,
    lanes: Option<lanes::Lanes>,
    min_pool_pages: usize,
    max_pool_pages: usize,
}

impl StepRunner {
    /// Opens `graph` with kept state up to `context` positions.
    pub fn open(
        graph: Graph,
        context: usize,
        recipe: &Recipe,
        settings: &Settings,
    ) -> Result<Self, Error> {
        tessera_run::configure(settings);
        let slots = graph
            .dims
            .iter()
            .find(|d| d.name == Seqs)
            .map_or(1, |d| d.size.max() as usize);
        let max_rows = graph
            .dims
            .iter()
            .find(|d| d.name == Rows)
            .map_or(context, |d| (d.size.max() as usize).min(context))
            .max(1);
        let device = Device::guess(settings).with(recipe);
        let (alloc_rows, min_pool_pages, max_pool_pages) = match slots {
            1 => lanes::dynamic_kv_bounds(recipe, slots, context, &device),
            _ => (None, 0, 0),
        };
        let device = match alloc_rows {
            Some(r) => device.with_kept_alloc(Some(r)),
            None => device,
        };
        let mut plans = Cache::default();
        let first = init_sizes(&graph, slots);
        let mut probe = first.clone();
        for (d, n) in &mut probe {
            if *d == Context {
                *n = context_bucket(1, context);
            }
        }
        let device = resolve_engine(&device, &graph, 0, &probe)?;
        let (plan, _) = plans.wanting_shared(&graph, 0, Wants::ALL, &first, &VARY, &device)?;
        let pool = plan.pool_pages;
        let lanes = plan.table.zip(recipe.kept.page()).map(|(t, page)| {
            lanes::Lanes::new(page, t.len, slots, if pool > 0 { pool } else { t.len })
        });
        let mut runner = open((*plan).clone(), settings)?;
        let device = stored_device(runner.as_mut(), recipe, settings, None, true)?
            .with_kept_alloc(alloc_rows);
        let device = resolve_engine(&device, &graph, 0, &probe)?;
        Ok(Self {
            graph,
            runner,
            device,
            plans,
            context,
            slots,
            max_rows,
            lanes,
            min_pool_pages,
            max_pool_pages,
        })
    }

    /// Loads weight `w` at index `at`.
    pub fn load_one(&mut self, at: u32, w: &Weight) -> Result<(), Error> {
        self.runner.load_weight(at, w).map_err(Error::from)
    }

    /// The underlying traced graph.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Bucketed launch row count for `rows`.
    pub fn bucket_rows(&self, rows: usize) -> usize {
        row_bucket(rows).min(self.max_rows).max(rows)
    }

    /// Device address of `slot`, when GPU F32-backed.
    pub fn output_addr(&self, slot: Slot) -> Option<u64> {
        plain_f32(slot).then(|| self.runner.address(slot)).flatten()
    }

    /// Resizes single-slot paged KV pool when context grows.
    fn ensure_pool(&mut self, ctx: usize) -> Result<(), Error> {
        let Some(lanes) = &self.lanes else {
            return Ok(());
        };
        let (cur, page) = (lanes.pages(), lanes.page);
        if self.slots != 1 || cur >= self.max_pool_pages {
            return Ok(());
        }
        let need = ctx.div_ceil(page);
        if need <= cur {
            return Ok(());
        }
        let target = (cur * 2)
            .max(need)
            .clamp(self.min_pool_pages, self.max_pool_pages);
        let old = self.device.clone();
        self.device = old.clone().with_kept_alloc(Some(target * page));
        self.plans.clear();
        let first = init_sizes(&self.graph, self.slots);
        let res = self
            .plans
            .wanting_shared(&self.graph, 0, Wants::ALL, &first, &VARY, &self.device)
            .map(|(p, _)| p)
            .map_err(Error::from)
            .and_then(|p| Ok(self.runner.replan_shared(p)?));
        if let Err(e) = res {
            self.device = old;
            self.plans.clear();
            return Err(e);
        }
        if let Some(lanes) = &mut self.lanes {
            lanes.set_pool(target);
        }
        Ok(())
    }

    fn plan_sizes(
        &mut self,
        entry: usize,
        rows: usize,
        furthest_pos: usize,
        segments: usize,
    ) -> Result<PlanSizes, Error> {
        if self.graph.entries[entry].kind == EntryKind::Forward {
            return Ok((vec![(Rows, rows as u64)], &[], rows));
        }
        let filled = self.bucket_rows(rows);
        let ctx = context_bucket(furthest_pos.saturating_add(1), self.context);
        self.ensure_pool(ctx as usize)?;
        Ok((
            vec![
                (Seqs, self.slots as u64),
                (Rows, filled as u64),
                (Context, ctx),
                (Segments, segments.max(1) as u64),
            ],
            &VARY,
            filled,
        ))
    }

    /// Lowers and compiles a bucketed step plan without running it.
    pub fn warm_step(
        &mut self,
        entry: usize,
        rows: usize,
        segments: usize,
        wants: Wants,
    ) -> Result<(), Error> {
        self.warm_step_at(entry, rows, 0, segments, wants)
    }

    /// Lowers and compiles a bucketed step plan at `furthest_pos`.
    pub fn warm_step_at(
        &mut self,
        entry: usize,
        rows: usize,
        furthest_pos: usize,
        segments: usize,
        wants: Wants,
    ) -> Result<(), Error> {
        let (sizes, vary, _) = self.plan_sizes(entry, rows, furthest_pos, segments)?;
        let (plan, _) =
            self.plans
                .wanting_shared(&self.graph, entry, wants, &sizes, vary, &self.device)?;
        self.runner.replan_shared(plan)?;
        Ok(())
    }

    /// Launches `entry` on host or device inputs, returning output slots.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_step(
        &mut self,
        entry: usize,
        inputs: &[StepInput<'_>],
        rows: usize,
        furthest_pos: usize,
        segments: usize,
        wants: Wants,
        wait: bool,
    ) -> Result<(Vec<Slot>, usize), Error> {
        let (sizes, vary, filled) = self.plan_sizes(entry, rows, furthest_pos, segments)?;
        let (plan, bound) =
            self.plans
                .wanting_shared(&self.graph, entry, wants, &sizes, vary, &self.device)?;
        let outputs: Vec<Slot> = plan.outputs.iter().map(|o| o.slot).collect();
        let plan_in = plan.inputs.clone();
        let table = plan.table;
        self.runner.replan_shared(plan)?;
        if let (Some(table), Some(lanes)) = (table, self.lanes.as_mut()) {
            for (offset, bytes) in lanes.take_dirty() {
                self.runner.held_mut().upload_at(table, offset, &bytes)?;
            }
        }
        self.runner.bind_all(&bound);
        if inputs.len() != plan_in.len() {
            return Err(RunError::InputCount.into());
        }
        // Upload host inputs before queuing device copies.
        for (at, (slot, inp)) in plan_in.iter().copied().zip(inputs).enumerate() {
            if let StepInput::Host(tensor) = *inp {
                if tensor.dtype() != slot.form.dtype() {
                    return Err(RunError::InputShape(at).into());
                }
                if filled == rows {
                    if tensor.len() != slot.len {
                        return Err(RunError::InputShape(at).into());
                    }
                    self.runner.write(slot, tensor.view())?;
                } else {
                    let padded = pad_host(tensor, rows, filled, at)?;
                    if padded.len() != slot.len {
                        return Err(RunError::InputShape(at).into());
                    }
                    self.runner.write(slot, padded.view())?;
                }
            }
        }
        for (at, (slot, inp)) in plan_in.iter().copied().zip(inputs).enumerate() {
            match *inp {
                StepInput::Host(_) => {}
                StepInput::Device { addr, width } => {
                    if !plain_f32(slot) || rows == 0 || slot.len != filled * width {
                        return Err(RunError::InputShape(at).into());
                    }
                    fill_d2d(&mut *self.runner, slot, addr, width, rows, filled)?;
                }
                StepInput::DeviceU32 { addr } => {
                    let plain_u32 = slot.form.dtype() == DType::U32
                        && slot.form.block() == 1
                        && slot.form.bytes(1) == 4;
                    if !plain_u32 || rows == 0 || slot.len != filled {
                        return Err(RunError::InputShape(at).into());
                    }
                    fill_d2d(&mut *self.runner, slot, addr, 1, rows, filled)?;
                }
                StepInput::Prepend {
                    head,
                    tail_addr,
                    width,
                } => {
                    fill_prepend(
                        &mut *self.runner,
                        slot,
                        head,
                        tail_addr,
                        width,
                        rows,
                        filled,
                        at,
                    )?;
                }
            }
        }
        let steps = self.runner.plan().steps.len();
        if wait {
            self.runner.submit(0..steps)?;
        } else {
            self.runner.queue(0..steps)?;
        }
        Ok((outputs, filled))
    }

    /// Reads `rows` leading rows from output `slot` padded to `filled`.
    pub fn read_rows(&self, slot: Slot, rows: usize, filled: usize) -> Result<Tensor, Error> {
        let raw = self.runner.read(slot)?;
        if filled == rows {
            return Ok(raw);
        }
        if filled == 0 || !raw.len().is_multiple_of(filled) {
            return Err(RunError::InputShape(0).into());
        }
        let take = rows * (raw.len() / filled);
        let bytes = take * raw.dtype().bytes();
        Ok(Tensor::from_bytes(
            vec![take],
            raw.dtype(),
            &raw.bytes()[..bytes],
        ))
    }

    /// Reads one F32 row `row` from padded output `slot`.
    pub fn read_row(&self, slot: Slot, row: usize, filled: usize) -> Result<Vec<f32>, Error> {
        if filled == 0 || row >= filled || !slot.len.is_multiple_of(filled) {
            return Err(RunError::InputShape(0).into());
        }
        let width = slot.len / filled;
        if plain_f32(slot) {
            let mut bytes = vec![0u8; width * 4];
            self.runner
                .held()
                .download(slot, row * width * 4, &mut bytes)?;
            return Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect());
        }
        let raw = self.runner.read(slot)?;
        let slice = raw.floats().map_err(|_| RunError::InputShape(0))?;
        Ok(slice[row * width..(row + 1) * width].to_vec())
    }

    /// Copies dense KV prefix and recurrent state between slots.
    pub fn copy_slot_prefix(
        &mut self,
        src_slot: usize,
        dst_slot: usize,
        prefix_rows: usize,
    ) -> Result<bool, Error> {
        if src_slot >= self.slots || dst_slot >= self.slots {
            return Err(RunError::InputShape(0).into());
        }
        if src_slot == dst_slot {
            return Ok(true);
        }
        if self.runner.plan().kept.len() < self.graph.kept.len() {
            self.warm_step(0, 1, 1, Wants::NONE)?;
        }
        let plan = self.runner.plan();
        if plan.table.is_some() || plan.kept.len() < self.graph.kept.len() {
            return Ok(false);
        }
        let mut copies = Vec::with_capacity(plan.kept.len());
        for (&(_, slot), info) in plan.kept.iter().zip(&plan.kept_info) {
            if info.interleaved
                || src_slot as u32 >= info.slots
                || dst_slot as u32 >= info.slots
                || !(info.width as usize).is_multiple_of(slot.form.block())
            {
                return Ok(false);
            }
            let (stride, elems) = if info.context > 1 {
                if info.page_rows != info.context {
                    return Ok(false);
                }
                let rows = prefix_rows.min(info.context as usize);
                (
                    info.context as usize * info.width as usize,
                    rows * info.width as usize,
                )
            } else {
                (info.width as usize, info.width as usize)
            };
            let bytes = slot.form.bytes(elems);
            if bytes > 0 {
                copies.push((
                    slot,
                    slot.form.offset(src_slot * stride),
                    slot.form.offset(dst_slot * stride),
                    bytes,
                ));
            }
        }
        let mut scratch = Vec::new();
        for (slot, src_off, dst_off, bytes) in copies {
            if let Some(base) = self.runner.address(slot) {
                self.runner
                    .copy_from(slot, dst_off, base + src_off as u64, bytes)?;
            } else {
                scratch.resize(bytes, 0);
                self.runner.held().download(slot, src_off, &mut scratch)?;
                self.runner.held_mut().upload_at(slot, dst_off, &scratch)?;
            }
        }
        Ok(true)
    }

    /// Stages `rows` leading F32 rows of `slot` on device.
    pub fn stage_rows(
        &mut self,
        slot: Slot,
        stage_id: u32,
        rows: usize,
        filled: usize,
    ) -> Result<Option<(u64, usize)>, Error> {
        if !plain_f32(slot) || rows == 0 || filled == 0 || !slot.len.is_multiple_of(filled) {
            return Ok(None);
        }
        let Some(src_addr) = self.runner.address(slot) else {
            return Ok(None);
        };
        let width = slot.len / filled;
        let bytes = rows * width * 4;
        let TapStageOut::Addr { ptr, epoch } = self.runner.tap_stage(TapStageOp::Alloc {
            slot: stage_id,
            bytes,
        })?
        else {
            return Ok(None);
        };
        self.runner.tap_stage(TapStageOp::Copy {
            slot: stage_id,
            epoch,
            dst_off: 0,
            src_addr,
            bytes,
        })?;
        Ok(Some((ptr, width)))
    }

    /// Stages `rows` leading U32 elements of active plan `inputs`.
    pub fn stage_inputs_u32(
        &mut self,
        stage_id: u32,
        inputs: &[usize],
        rows: usize,
    ) -> Result<Option<Vec<u64>>, Error> {
        if rows == 0 || inputs.is_empty() {
            return Ok(None);
        }
        let mut src_addrs = Vec::with_capacity(inputs.len());
        let plan_in = &self.runner.plan().inputs;
        for &idx in inputs {
            let Some(&slot) = plan_in.get(idx) else {
                return Ok(None);
            };
            let plain_u32 = slot.form.dtype() == DType::U32
                && slot.form.block() == 1
                && slot.form.bytes(1) == 4;
            if !plain_u32 || slot.len < rows {
                return Ok(None);
            }
            let Some(addr) = self.runner.address(slot) else {
                return Ok(None);
            };
            src_addrs.push(addr);
        }
        let chunk = rows * 4;
        let Some((base, epoch)) = self.alloc_stage(stage_id, inputs.len() * chunk)? else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(inputs.len());
        for (i, src_addr) in src_addrs.into_iter().enumerate() {
            let dst_off = i * chunk;
            self.runner.tap_stage(TapStageOp::Copy {
                slot: stage_id,
                epoch,
                dst_off,
                src_addr,
                bytes: chunk,
            })?;
            out.push(base + dst_off as u64);
        }
        Ok(Some(out))
    }

    /// Allocates a device staging buffer of `bytes` under `stage_id`.
    pub fn alloc_stage(
        &mut self,
        stage_id: u32,
        bytes: usize,
    ) -> Result<Option<(u64, u64)>, Error> {
        let TapStageOut::Addr { ptr, epoch } = self.runner.tap_stage(TapStageOp::Alloc {
            slot: stage_id,
            bytes,
        })?
        else {
            return Ok(None);
        };
        Ok(Some((ptr, epoch)))
    }

    /// Uploads `u32` elements into stage `stage_id`, returning its address.
    pub fn upload_stage_u32(&mut self, stage_id: u32, data: &[u32]) -> Result<Option<u64>, Error> {
        if data.is_empty() {
            return Ok(None);
        }
        let Some((ptr, epoch)) = self.alloc_stage(stage_id, data.len() * 4)? else {
            return Ok(None);
        };
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.runner.tap_stage(TapStageOp::Write {
            slot: stage_id,
            epoch,
            dst_off: 0,
            src: &bytes,
        })?;
        Ok(Some(ptr))
    }

    /// Reads `count` little-endian `u32` values from stage `stage_id`.
    pub fn read_stage_u32(
        &mut self,
        stage_id: u32,
        epoch: u64,
        count: usize,
    ) -> Result<Vec<u32>, Error> {
        let mut raw = vec![0u8; count * 4];
        self.runner.tap_stage(TapStageOp::Read {
            slot: stage_id,
            epoch,
            dst: &mut raw,
        })?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect())
    }

    delegate_runner! {
        /// Draws one token per row from F32 logits on device.
        sample_rows(slot: Slot, vocab: usize, rows: &[SampleRow]) -> Option<Vec<u32>>;
        /// Queues row sampling into device pointer `dst` without sync.
        sample_rows_into(
            slot: Slot,
            vocab: usize,
            rows: &[SampleRow],
            dst: u64,
            param_slot: (usize, usize),
        ) -> bool;
    }

    /// Executes `entry` on `inputs`, returning every output in `wants`.
    pub fn run_step(
        &mut self,
        entry: usize,
        inputs: &[Tensor],
        rows: usize,
        furthest_pos: usize,
        segments: usize,
        wants: Wants,
    ) -> Result<Vec<Tensor>, Error> {
        let feeds: Vec<StepInput<'_>> = inputs.iter().map(StepInput::Host).collect();
        let (outputs, filled) =
            self.launch_step(entry, &feeds, rows, furthest_pos, segments, wants, true)?;
        outputs
            .into_iter()
            .map(|slot| self.read_rows(slot, rows, filled))
            .collect()
    }
}
