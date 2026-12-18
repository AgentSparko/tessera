//! Draft model runners for speculative decoders.

mod beam;
mod dfly_draft;
mod launch;
mod mtp_draft;
mod mtp_headless;
#[cfg(test)]
mod mtp_headless_test;
mod overlap;
#[cfg(test)]
mod overlap_test;
mod peak;
mod speculate;
#[cfg(test)]
mod speculate_test;
mod warm;
#[cfg(test)]
mod warm_test;

pub use dfly_draft::DflyDrafter;
pub use mtp_draft::{MtpDrafter, MtpJob, MtpSpan, draft_mtp, draft_mtp_batch};
pub use mtp_headless::{
    BatchDrafts, draft_batch_headless, flush_mtp, run_first_batch, split_tail_prefill,
    warm_batch_ple, warm_solo_ple,
};
pub use speculate::{Drafter, TapJob};
pub use tessera_engine_forward::probe::DraftProbe;
use tessera_speculate_core::spec_len;
