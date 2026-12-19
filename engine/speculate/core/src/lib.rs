//! Draft length, guided verify and admission for speculative decoders.

pub mod adaptive;
pub mod admit;
pub use admit::mode;
pub mod dflash_beam;
#[cfg(test)]
mod dflash_beam_test;
pub mod dflash_ttt;
pub mod dfly;
pub mod draft_vocab;
pub mod dual_selector;
pub mod follow;

/// Whether `target` is rank 0 or unranked (owns metric recording).
pub fn is_lead(target: &dyn tessera_engine_hooks::Hooks) -> bool {
    target.rank().is_none_or(|r| r == 0)
}

#[cfg(test)]
mod adaptive_test;
#[cfg(test)]
mod admit_test;
#[cfg(test)]
mod draft_vocab_test;

pub mod guided;
pub mod guided_wire;
pub mod interleave;
pub mod ple;
pub mod pool;
pub mod spec_len;
pub mod suffix;

#[cfg(test)]
mod follow_test;
#[cfg(test)]
mod guided_test;
#[cfg(test)]
mod interleave_test;
