//! Runs lowered plans on a live GPU.

mod cache;
#[cfg(test)]
mod cache_test;
mod device;
mod frame;
#[cfg(test)]
mod graphs_test;
mod kv;
#[cfg(test)]
mod kv_test;
mod lanes;
#[cfg(test)]
mod lanes_test;
mod mx4_kn;
mod paged;
#[cfg(test)]
mod paged_test;
mod rank;
#[cfg(test)]
mod router_lane_test;
#[cfg(test)]
mod runtime_test;
mod tap_stage;
#[cfg(test)]
mod tap_stage_test;
pub mod testing;
#[cfg(test)]
mod tiny_test;

use tessera_engine_settings::Settings;
use tessera_gpukit::backend::dispatch;
use tessera_lower::Plan;
use tessera_lower::rule::scatter;
use tessera_run::open::{GPU, Opened, Opener};
use tessera_run::{RankRun, Run};

fn plain(plan: Plan, settings: &Settings) -> Opened<Box<dyn Run>> {
    dispatch(settings.gpu(), device::Open(plan, settings))
        .map_err(|device::Open(plan, _)| Box::new(plan))
}

fn ranked(plan: Plan, settings: &Settings) -> Opened<Box<dyn RankRun>> {
    dispatch(settings.gpu(), rank::OpenRank(plan, settings))
        .map_err(|rank::OpenRank(plan, _)| Box::new(plan))
}

scatter! {
    #[scatter(tessera_run::open::OPENERS)]
    static GPUS: Opener = Opener { order: GPU, gpu: true, reads: true, plain, ranked: Some(ranked) };
}
