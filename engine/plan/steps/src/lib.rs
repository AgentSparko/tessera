//! A plan of kernel launches, with its slots and hazards.

#![allow(
    clippy::len_without_is_empty,
    reason = "the workspace dead code check removes unused is_empty"
)]

mod abi;
mod body;
mod extent;
pub mod hazard;
mod kernel;
pub mod mx4_kn;
pub mod paging;
#[cfg(test)]
mod paging_test;
mod plan;
pub mod schedule;
pub mod strip;
#[cfg(test)]
mod strip_test;

pub use abi::{Arg, Launch, Shape, Source, ToArg, define_prefix, prefixed};
pub use body::{GUESS, small, source};
pub use extent::Extent;
pub use kernel::{
    COMMIT, Collective, Crossing, Keeping, Kernel, KernelRef, KeyPart, Needs, PEEK, Resident, Ring,
    RowPlan, SourceKey, kernel_identity, load_key, source_key,
};
pub use plan::{
    KeptInfo, Loaded, Output, Plan, Scratch, Share, Slot, Step, WeightShare, pack_shape, slot_span,
};
pub use schedule::OpMeta;
pub use strip::{StripOp, StripVal, build_strip_plan};
pub use tessera_codegen::{form, guards};
