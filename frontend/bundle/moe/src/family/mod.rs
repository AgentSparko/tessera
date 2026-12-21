//! Routed-expert families, each registered with `arch!`.

tessera_automod::dir!("src/family", skip = ["ds41_vision", "inkling2"]);
mod ds41_vision;
pub(crate) mod inkling2;
