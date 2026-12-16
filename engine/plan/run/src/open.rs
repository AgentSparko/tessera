//! The runners a binary links, tried in order.

use crate::rank::RankRun;
use crate::{Error, Run};
use tessera_codegen::Precision;
use tessera_engine_settings::Settings;
use tessera_lower::Plan;
use tessera_lower::rule::{adopt, scatter};

/// A runner, or the plan back when declined.
pub type Opened<T> = Result<Result<T, Error>, Box<Plan>>;
/// Opens a runner for a plan.
pub type OpenPlain = fn(Plan, &Settings) -> Opened<Box<dyn Run>>;
/// Opens a runner that sums across ranks on its device.
pub type OpenRanked = fn(Plan, &Settings) -> Opened<Box<dyn RankRun>>;

/// One way to open a runner for a plan.
pub struct Opener {
    /// Openers with a lower order go first.
    pub order: u8,
    /// True when its runners use a GPU.
    pub gpu: bool,
    /// True when its runners read weights as `Settings::reads` says.
    pub reads: bool,
    pub plain: OpenPlain,
    /// A runner that also sums across ranks on the device.
    pub ranked: Option<OpenRanked>,
}

/// Offline compile checks take the plan before anything else.
pub const CHECK: u8 = 0;
/// Sizing scopes count bytes and run nothing.
pub const SIZE: u8 = 1;
/// A GPU, when one is linked and ready.
pub const GPU: u8 = 2;
/// The host takes every plan the others decline.
pub const HOST: u8 = 3;

adopt! {
    /// Every opener linked into this binary.
    pub static OPENERS: Ordered<Opener>, rank |o| o.order;
}

/// The linked openers in the order they are tried.
pub(crate) fn sorted() -> Vec<&'static Opener> {
    let mut openers: Vec<&'static Opener> = OPENERS.iter().collect();
    openers.sort_by_key(|o| o.order);
    openers
}

/// Fails at the host when a picked GPU is unlinked.
pub(crate) fn admit(opener: &Opener, settings: &Settings) -> Result<(), Error> {
    match settings.gpu() {
        Some(backend) if opener.order == HOST && !OPENERS.iter().any(|o| o.gpu) => {
            Err(Error::Unlinked(backend))
        }
        _ => Ok(()),
    }
}

fn check(plan: Plan, _: &Settings) -> Opened<Box<dyn Run>> {
    match crate::check::open(&plan) {
        Some(checker) => Ok(Ok(checker)),
        None => Err(Box::new(plan)),
    }
}

fn size(plan: Plan, settings: &Settings) -> Opened<Box<dyn Run>> {
    match crate::sizer::Sizer::open(&plan, settings) {
        Some(sizer) => Ok(Ok(sizer)),
        None => Err(Box::new(plan)),
    }
}

fn host(plan: Plan, settings: &Settings) -> Opened<Box<dyn Run>> {
    let precision = settings.emulate.map_or(Precision::EXACT, Precision::of);
    let runner =
        crate::cpu::Runner::new(plan, settings.host_lanes, precision, settings.memory, true);
    Ok(runner.map(|r| Box::new(r) as Box<dyn Run>))
}

scatter! {
    #[scatter(OPENERS)]
    static CHECKS: Opener = Opener { order: CHECK, gpu: false, reads: false, plain: check, ranked: None };
}

scatter! {
    #[scatter(OPENERS)]
    static SIZES: Opener = Opener { order: SIZE, gpu: false, reads: false, plain: size, ranked: None };
}

scatter! {
    #[scatter(OPENERS)]
    static HOSTS: Opener = Opener { order: HOST, gpu: false, reads: true, plain: host, ranked: None };
}
