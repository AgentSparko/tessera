//! A plan of kernel launches, with its slots and hazards.

#![allow(
    clippy::len_without_is_empty,
    reason = "the workspace dead code check removes unused is_empty"
)]

mod abi;
mod body;
mod extent;
tessera_automod::dir!("src", skip = ["abi", "body", "extent", "kernel", "plan"]);
mod kernel;
mod plan;

pub use abi::{Arg, Launch, Shape, Source, ToArg, define_prefix, prefixed};
pub use body::{GUESS, small, source};
pub use extent::Extent;
pub use kernel::{
    COMMIT, Collective, Crossing, Keeping, Kernel, KernelRef, KeyPart, Needs, PEEK, Resident, Ring,
    RowPlan, SourceKey, kernel_identity, load_key, source_key,
};
pub use order::{peak, schedule, schedule_waves, strip_l2};
pub use plan::{
    KeptInfo, Loaded, Output, Plan, Scratch, Share, Slot, Step, WeightShare, pack_shape, slot_span,
};
pub use selected::{Home, Op, QSA_SCREEN_TAG, Selected, Val, Value, qsa_screen_kept};
pub use tessera_codegen::{form, guards, prelude};
