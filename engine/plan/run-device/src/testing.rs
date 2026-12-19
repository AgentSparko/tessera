//! The settings tests run under: host, then a ready GPU.

use tessera_engine_settings::{Backend, Pick, Settings};
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::Plan;
use tessera_run::{Error, Rank, Run, Transport, gpu};

pub use tessera_run::testing::{host, lockstep};

/// A device runner on any `Device`, for tests.
pub fn device<D>(plan: Plan, settings: &Settings) -> Result<Box<dyn Run>, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    Ok(Box::new(crate::device::Runner::<D>::new(plan, settings)?))
}

/// A ranked device runner on any `Device`, for tests.
pub fn rank<D, T: Transport>(
    plan: Plan,
    settings: &Settings,
    transport: T,
) -> Result<Rank<T>, Error>
where
    D: Device + Launch<Kernel = <D as Device>::Kernel>,
{
    Rank::with_runner(
        Box::new(crate::device::Runner::<D>::new(plan, settings)?),
        transport,
    )
}

/// The host, then this build's GPU when one is ready.
pub fn runs() -> Vec<Settings> {
    tessera_gpukit::testing::require_gpu();
    let mut runs = vec![host()];
    let backend = tessera_gpukit::testing::intel_requested()
        .then_some(Backend::Intel)
        .or_else(gpu);
    if let Some(b) = backend {
        runs.push(Settings {
            backend: Pick::Gpu(b),
            ..host()
        });
    }
    runs
}

/// `runs`, then the host imitating each GPU's rounding.
pub fn emulations() -> Vec<Settings> {
    let imitated = Backend::ALL.iter().map(|b| Settings {
        emulate: Some(*b),
        ..host()
    });
    runs().into_iter().chain(imitated).collect()
}
