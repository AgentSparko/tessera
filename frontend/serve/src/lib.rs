//! Loads tasks over ranks, then serves them on HTTP.

tessera_automod::dir!("src", skip = ["lower", "recall"]);
pub(crate) mod lower;
pub(crate) mod recall;

pub(crate) use tessera_frontend_registry::{adopt, scatter};
