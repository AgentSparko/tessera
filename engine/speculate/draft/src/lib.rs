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
use tessera_graph::Graph;
use tessera_lower::{Device, Wants};
use tessera_speculate_core::spec_len;

/// Drafter graph, wants, dimensions and device for offline probes.
pub struct DraftProbe<'a> {
    pub graph: &'a Graph,
    pub wants: Wants,
    pub slots: usize,
    pub context: usize,
    pub block: usize,
    pub cost: &'a Device,
    pub name: String,
}
