//! Named model sizes. Each model file registers its own.

use tessera_trace::Graph;

#[cfg(not(target_family = "wasm"))]
use tessera_registry::Fault;

#[cfg(not(target_family = "wasm"))]
#[doc(hidden)]
pub use tessera_registry::register;

/// A model's graphs by name.
pub struct Preset {
    /// Test sizes: the step graph, or the forward graph.
    pub small: Option<fn() -> Graph>,
    /// Released sizes, one sequence of `context` rows.
    pub step: Option<fn(u64) -> Graph>,
    pub forward: Option<fn(u64) -> Graph>,
}

impl Preset {
    pub const NONE: Self = Self {
        small: None,
        step: None,
        forward: None,
    };
}

// Wasm has no link sections, so no registry there.
#[cfg(not(target_family = "wasm"))]
tessera_registry::registry! {
    pub static PRESETS: ByName<Preset>;
}

/// The preset value from `field: value` pairs.
#[macro_export]
macro_rules! preset_value {
    ($($field:ident: $value:expr),*) => {{
        let mut p = $crate::preset::Preset::NONE;
        $(p.$field = Some($value);)*
        p
    }};
}

/// Registers a preset: name, then `field: value` pairs.
#[macro_export]
macro_rules! model_preset {
    ($name:literal $(, $field:ident: $value:expr)* $(,)?) => {
        #[cfg(not(target_family = "wasm"))]
        $crate::preset::register! {
            [$crate::preset::PRESETS]: ByName<$crate::preset::Preset>,
            $name => $crate::preset_value!($($field: $value),*)
        }
        #[cfg(target_family = "wasm")]
        const _: $crate::preset::Preset = $crate::preset_value!($($field: $value),*);
    };
}

/// Registers all three graphs from `stepper` and `program` in scope.
#[macro_export]
macro_rules! traced {
    ($name:literal, $small:path, $full:path, [$($kind:ty),+]) => {
        $crate::model_preset!(
            $name,
            small: || stepper::<$($kind),+>(&$small()),
            step: |n| stepper::<$($kind),+>(&$full(1, n)),
            forward: |n| program::<$($kind),+>(&$full(1, n)),
        );
    };
}

/// The `name` preset, or an error listing known names.
#[cfg(not(target_family = "wasm"))]
pub fn named(name: &str) -> Result<&'static Preset, String> {
    tessera_registry::by_name(&PRESETS, name).map_err(|fault| match fault {
        Fault::Unknown { known, .. } => format!("no model `{name}`. Known: {}", known.join(", ")),
        fault => fault.to_string(),
    })
}
