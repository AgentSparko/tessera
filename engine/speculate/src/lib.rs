//! Speculative decoders that draft tokens for a target to verify.

mod batch_dfly;
mod batch_dual;
mod batch_spec;
mod dfly_draft;
mod dual;
mod mtp_draft;
mod spec_loop;
mod speculate;

pub use batch_dfly::BatchDfly;
pub use batch_dual::BatchDFlash;
pub use batch_spec::BatchMtp;
pub use batch_spec::tuned::{is_live_spec, served_knob};
pub use dfly_draft::{DflySpeculate, dfly_ring_slack};
pub use dual::{DualSelector, DualSpeculate};
pub use mtp_draft::MtpSpeculate;
pub use spec_len::{CostModel, SpecLen, SpecStats};
pub use speculate::Speculate;
pub use tessera_speculate_core::adaptive::ModeTokens;
use tessera_speculate_core::{draft_vocab, guided_wire, spec_len, suffix};
use tessera_speculate_draft::solo;
pub use tessera_speculate_draft::{DflyDrafter, DraftProbe, Drafter, MtpDrafter};
pub use tessera_speculate_tree::{MAX_TREE_NODES, parents_from_meta};

#[doc(hidden)]
pub use batch_dual::round::SlotDraft;
pub(crate) use tessera_speculate_core::is_lead;

#[doc(hidden)]
pub use batch_dual::{
    KeptPeer, check_ranked_pool, dual_grow_kv_pool, dual_shrink_pool, finish_admit_grow,
    grow_admit_pool,
};
#[doc(hidden)]
pub use batch_spec::BatchCore;
