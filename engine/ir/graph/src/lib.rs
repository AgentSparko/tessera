//! The model graph: typed nodes, symbolic shapes, a JSON form.

tessera_automod::dir!("src", private, skip = ["stages", "testing"]);
mod stages;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use chain::layers;
pub use dims::{Dim, DimExpr, DimName, Shape, Size, same_text};
pub use infer::{ErrorKind, TypeError, infer, keeps_zero, poly, same};
pub use json::{FormatError, VERSION};
pub use node::{
    Act, Attend, CacheComp, CalibTap, Composite, Conv, Delta, DualAttend, Entry, EntryKind, Graph,
    GroupIndex, Hca, Mask, Node, NodeId, Op, Output, Pairs, PathSeg, PoolKv, Port, Qsa, QsaMrope,
    Region, Role, Row, Select, SparseIndex, Ssm, View, Weight, erf,
};
pub use numerics::{Math, Numerics, Order, sums_ranks};
pub use parts::Parts;
pub use regions::{Number, body_hash, cut, cut_region, name_region, tap, value};
pub use scalar::{Bf16, E2M1, E4M3, E8M0, F16};
pub use stages::{Lower, Pin, STAGES, Stage, Takes};
pub use trim::trim;
pub use types::{DType, EpPart, Outer, Placement, TensorType, ZoneKind};
pub use verify::{VerifyError, check_routes, verify};
