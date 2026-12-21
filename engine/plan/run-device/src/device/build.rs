//! Kernel overrides, compiled attributes and grid opening for `Runner`.

use super::Runner;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::{Dialect, Plan};
use tessera_run::{Error, kernels};

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Gives each step its file's kernel, else the plan's.
    pub(super) fn apply(&mut self) {
        self.waits.clone_from(&self.planned_waits);
        self.step_marked.clone_from(&self.planned_marked);
        let Some(files) = &self.overrides else {
            return;
        };
        let can_mark = Dialect::of(D::BACKEND) == Dialect::Cuda;
        for (i, kernel) in self.kernels.iter_mut().enumerate() {
            let entry = &self.entries[self.uses[i]].0;
            let overridden = files.kernel(entry);
            *kernel = overridden.unwrap_or(&self.planned[i]).clone();
            if overridden.is_some() {
                self.waits[i] = false;
            }
            if can_mark
                && !self.resident[i]
                && let Some(text) = files.text(entry)
            {
                self.step_marked[i] = text.contains("TS_MARK");
            }
        }
    }

    /// Reads each step's compiled resource counts.
    pub(super) fn read_attrs(&mut self, plan: &Plan, ids: Option<&[usize]>) {
        self.attrs = kernels::step_attrs(
            self.ctx,
            plan,
            &self.kernels,
            &self.resident,
            self.overrides.as_ref(),
            ids,
        );
    }

    /// Opens the grid for each resident step of `plan`.
    pub(super) fn ready(&mut self, plan: &Plan) -> Result<(), Error> {
        let Some(grid) = self.grid.get_mut().as_mut() else {
            return Ok(());
        };
        if !self.resident.contains(&true) {
            return Ok(());
        }
        let key = (plan.id, self.swaps, self.base.profile.is_some());
        if plan.id != 0 && self.grid_plan == Some(key) {
            return Ok(());
        }
        // Invalidate before mutating grid state on multi-step opens.
        self.grid_plan = None;
        for (i, step) in plan.steps.iter().enumerate() {
            if self.resident[i] {
                grid.open(&step.kernel, tessera_run::grid::step_layout(plan, step))?;
            }
        }
        self.grid_plan = (plan.id != 0).then_some(key);
        Ok(())
    }
}
