//! When a dual batch drafts one answer alone.

use super::BatchMtp;
use super::preempt::ResumeState;
use crate::batch_dual::BatchDfSeq;
use crate::dual::DualState;
pub(crate) use tessera_speculate_core::mode::{Flight, Lone, Mode, SeqEvent, SeqStep, next};

/// Suspended multi-slice prefill state carried across decode rounds.
pub(crate) struct SlicedPrefill {
    pub(crate) state: Box<tessera_run::SlicedPlan>,
    pub(crate) pos0: usize,
    pub(crate) len: usize,
    pub(crate) rows_len: usize,
}

/// Decode mode of one active answer, with its draft state.
pub(crate) enum SeqMode {
    Shared,
    Solo(Box<DualState>),
    BatchDf(Box<BatchDfSeq>),
}

/// Prefill phase of one admitted answer, with its state.
pub(crate) enum PrefillPhase {
    Fresh,
    Sliced(SlicedPrefill),
    Resumed(Box<ResumeState>),
    SoloDual,
}

impl SeqMode {
    pub(crate) fn step(&self) -> SeqStep {
        match self {
            Self::Shared => SeqStep::Shared,
            Self::Solo(_) => SeqStep::Solo,
            Self::BatchDf(_) => SeqStep::BatchDf,
        }
    }

    /// Moves to `to` on `event`. Returns the old mode.
    pub(crate) fn go(&mut self, event: SeqEvent, to: Self) -> Self {
        assert_eq!(next(self.step(), event), to.step(), "decode mode move");
        std::mem::replace(self, to)
    }

    pub(crate) fn solo(&mut self) -> &mut DualState {
        match self {
            Self::Solo(s) => s,
            _ => panic!("answer is not in solo mode"),
        }
    }

    pub(crate) fn df(&self) -> &BatchDfSeq {
        match self {
            Self::BatchDf(d) => d,
            _ => panic!("answer is not in batched DFlash mode"),
        }
    }

    pub(crate) fn df_mut(&mut self) -> &mut BatchDfSeq {
        match self {
            Self::BatchDf(d) => d,
            _ => panic!("answer is not in batched DFlash mode"),
        }
    }
}

impl PrefillPhase {
    pub(crate) fn step(&self) -> SeqStep {
        match self {
            Self::Fresh => SeqStep::Fresh,
            Self::Sliced(_) => SeqStep::Sliced,
            Self::Resumed(_) => SeqStep::Resumed,
            Self::SoloDual => SeqStep::SoloDual,
        }
    }

    /// Moves to `to` on `event`. Returns the old phase.
    pub(crate) fn go(&mut self, event: SeqEvent, to: Self) -> Self {
        assert_eq!(next(self.step(), event), to.step(), "prefill phase move");
        std::mem::replace(self, to)
    }

    /// The decode mode `to` when prefill ends. Checks the move.
    pub(crate) fn decode(&self, to: SeqMode) -> SeqMode {
        let want = next(self.step(), SeqEvent::Decode(to.step() == SeqStep::BatchDf));
        assert_eq!(want, to.step(), "decode start");
        to
    }
}

impl BatchMtp<'_> {
    pub(super) fn flight(&self) -> Flight {
        Flight {
            active: self.active.len(),
            prefilling: self.prefilling.len(),
        }
    }
}
