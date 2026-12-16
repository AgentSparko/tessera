//! Speculative decoders that draft tokens for a target to verify.

mod batch_dfly;
mod batch_dual;
mod batch_spec;
mod dfly_draft;
mod dual;
mod guided_wire;
mod mtp_draft;
mod solo;
mod spec_loop;
mod speculate;

pub use batch_dfly::BatchDfly;
pub use batch_dual::BatchDFlash;
pub use batch_spec::BatchMtp;
pub use batch_spec::tuned::is_live_spec;
pub use dfly_draft::{DflySpeculate, dfly_ring_slack};
pub use dual::{DualSelector, DualSpeculate};
pub use mtp_draft::MtpSpeculate;
pub use spec_len::{CostModel, SpecLen, SpecStats};
pub use speculate::Speculate;
pub use tessera_speculate_core::adaptive::ModeTokens;
use tessera_speculate_core::{draft_vocab, spec_len, suffix};
pub use tessera_speculate_draft::{DflyDrafter, DraftProbe, Drafter, MtpDrafter};

#[doc(hidden)]
pub use batch_dual::round::SlotDraft;

/// Whether `target` is rank 0 or unranked (owns metric recording).
pub(crate) fn is_lead(target: &dyn tessera_engine_hooks::Hooks) -> bool {
    target.rank().is_none_or(|r| r == 0)
}
