//! The kernels lowering itself launches: maps, copies, sums and appends.

use crate::Kernel;

tessera_automod::dir!("src/kernels", private);

pub use collective::{AllGather, AllReduce, GatherRows, ReduceScatter};
pub use map::{
    Map, MapStage, add_operand_forms, add_operands, finish, hash_stages, operands, write_stages,
};
pub(crate) use scatter::Scatter;
pub use stage::{Batches, Ring, Stage, place};
pub use tessera_kernel_registry::join::Join;
pub(crate) use widen::Narrow;
pub use widen::Widen;

/// Copies a value into the step's zone.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = crate,
    name = "move",
    sizes = [],
    // The runner copies, so nothing compiles.
    source = Map::plain(Vec::new()).source(),
    launches = Vec::new(),
)]
pub(crate) struct Move;
