//! Device runners that sum across ranks.

use std::ops::Range;
use std::sync::Arc;
use tessera_engine_settings::Settings;
use tessera_gpukit::backend::OnGpu;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::{Plan, Slot};
use tessera_mem::{Tensor, View};
use tessera_run::{Error, KvBulkOp, RankRun, Sum};

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> RankRun for crate::device::Runner<D> {
    fn can_graph(&self, steps: Range<usize>) -> bool {
        self.can_record(&steps)
    }

    fn has_pager(&self) -> bool {
        self.pager.is_some()
    }

    fn write_with(&mut self, slot: Slot, src: View, sum: crate::Grid<'_>) -> Result<(), Error> {
        self.write_staged(slot, src, sum)
    }

    fn read_with(&self, slot: Slot, sum: crate::Grid<'_>) -> Result<Tensor, Error> {
        self.read_staged(slot, sum)
    }

    fn read_many_with(&self, slots: &[Slot], sum: crate::Grid<'_>) -> Result<Vec<Tensor>, Error> {
        self.read_many_staged(slots, sum)
    }

    fn kv_bulk_with(&mut self, op: KvBulkOp<'_, '_>, sum: crate::Grid<'_>) -> Result<bool, Error> {
        self.run_kv_bulk(op, sum)
    }

    /// Uploads weight bytes, pausing the grid before MX4 invalidation.
    fn upload_weight_with(
        &mut self,
        weight: u32,
        slot: Slot,
        bytes: &[u8],
        sum: crate::Grid<'_>,
    ) -> Result<(), Error> {
        self.upload_weight_impl(weight, slot, bytes, sum)
    }

    /// Uploads held weight bytes, pausing the grid before MX4 invalidation.
    fn upload_held_weight_with(
        &mut self,
        weight: u32,
        part: Option<u8>,
        slot: Slot,
        slot_bytes: usize,
        bytes: &[u8],
        sum: crate::Grid<'_>,
    ) -> Result<(), Error> {
        self.upload_held_weight_impl(weight, part, slot, slot_bytes, bytes, sum)
    }

    fn refresh_with(&mut self, sum: Option<&mut (dyn Sum + 'static)>) -> Result<(), Error> {
        self.reread_with(sum)
    }

    /// Copies device bytes, pausing the grid before MX4 invalidation.
    fn copy_from_with(
        &mut self,
        dst: Slot,
        dst_byte_off: usize,
        src_addr: u64,
        bytes: usize,
        sum: crate::Grid<'_>,
    ) -> Result<(), Error> {
        self.copy_from_impl(dst, dst_byte_off, src_addr, bytes, sum)
    }

    fn replan_with(
        &mut self,
        plan: &Plan,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        self.replan_with(plan, sum)
    }

    fn replan_shared_with(
        &mut self,
        plan: Arc<Plan>,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), Error> {
        self.replan_shared_with(plan, sum)
    }

    fn run_with(
        &mut self,
        steps: Range<usize>,
        wait: bool,
        cross: bool,
        sum: &mut (dyn Sum + 'static),
    ) -> Result<Option<usize>, Error> {
        self.run(steps, false, (wait, wait), cross, Some(sum))
            .map(|(_, split)| split)
    }

    fn run_span_with(
        &mut self,
        steps: Range<usize>,
        (wait, maintain): (bool, bool),
        cross: bool,
        sum: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<Option<usize>, Error> {
        self.run(steps, false, (wait, maintain), cross, sum)
            .map(|(_, split)| split)
    }

    fn finish_device(&self) -> Result<(), Error> {
        self.finish_ctx()
    }

    fn cache_pressure(&self, plans: usize, steps: usize) -> tessera_run::CacheTrim {
        crate::device::Runner::cache_pressure(self, plans, steps)
    }

    fn trim_caches_with(
        &mut self,
        sum: Option<&mut (dyn Sum + 'static)>,
        trim: tessera_run::CacheTrim,
    ) -> Result<(), Error> {
        crate::device::Runner::trim_caches_with(self, sum, trim)
    }

    fn unified_excess(&self) -> Option<u64> {
        crate::device::Runner::unified_excess(self)
    }

    fn apply_unified_excess(&mut self, excess: u64) -> Option<usize> {
        crate::device::Runner::apply_unified_excess(self, excess)
    }

    fn retain(&mut self) {
        crate::device::Runner::retain(self);
    }
}

pub(crate) struct OpenRank<'a>(pub(crate) Plan, pub(crate) &'a Settings);

impl OnGpu for OpenRank<'_> {
    type Out = Result<Box<dyn RankRun>, Error>;

    fn on<D: Device + Launch<Kernel = <D as Device>::Kernel>>(self) -> Self::Out {
        Ok(Box::new(crate::device::Runner::<D>::new(self.0, self.1)?))
    }
}
