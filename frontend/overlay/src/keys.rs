//! Registry of model key mappers for overlay stems.

use crate::merge::SliceOp;
use tessera_frontend_registry::adopt;
pub use tessera_frontend_registry::scatter;

/// Targets for a stem it owns, else `None`.
pub type KeyMapper = fn(&str) -> Option<Vec<(String, SliceOp)>>;

adopt! {
    /// Every registered key mapper.
    pub static KEY_MAPPERS: All<KeyMapper>;
}

/// Registers a key mapper function.
#[macro_export]
macro_rules! key_mapper {
    ($map:path) => {
        const _: () = {
            $crate::scatter! {
                #[scatter($crate::KEY_MAPPERS)]
                static MAPPER: $crate::KeyMapper = $map;
            }
        };
    };
}

/// Targets from owning mappers, else the stem's own name.
pub fn mapped_targets(stem: &str) -> Vec<(String, SliceOp)> {
    let mut out = Vec::new();
    let mut owned = false;
    for map in KEY_MAPPERS.iter() {
        if let Some(targets) = map(stem) {
            out.extend(targets);
            owned = true;
        }
    }
    if owned {
        return out;
    }
    let name = match stem.ends_with(".bias") {
        true => stem.to_string(),
        false => format!("{stem}.weight"),
    };
    vec![(name, SliceOp::Full)]
}
