//! Runs lowered plans on a live GPU.

tessera_automod::dir!("src", private, skip = ["testing"]);
pub mod testing;

pub(crate) type Grid<'a> = Option<&'a mut (dyn tessera_run::Sum + 'static)>;
pub(crate) fn pause_grid(sum: &mut Grid<'_>) -> Result<(), tessera_run::Error> {
    sum.as_deref_mut().map_or(Ok(()), tessera_run::Sum::pause)
}

use tessera_engine_settings::Settings;
use tessera_gpukit::backend::dispatch;
use tessera_lower::Plan;
use tessera_lower::rule::scatter;
use tessera_run::RankRun;
use tessera_run::open::{GPU, Opened, Opener};
pub use tessera_run::{Run, open};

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
