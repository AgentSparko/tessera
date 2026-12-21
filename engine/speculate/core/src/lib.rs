//! Draft length, guided verify and admission for speculative decoders.

tessera_automod::dir!("src");
pub use admit::mode;

/// Whether `target` is rank 0 or unranked (owns metric recording).
pub fn is_lead(target: &dyn tessera_engine_hooks::Hooks) -> bool {
    target.rank().is_none_or(|r| r == 0)
}
