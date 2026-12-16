//! Named model sizes. Each model file registers its own.

use tessera_trace::Graph;

#[cfg(not(target_family = "wasm"))]
pub use tessera_registry::scatter;

/// A model's graphs by name.
pub struct Preset {
    pub name: &'static str,
    /// Test sizes: the step graph, or the forward graph.
    pub small: Option<fn() -> Graph>,
    /// Released sizes, one sequence of `context` rows.
    pub step: Option<fn(u64) -> Graph>,
    pub forward: Option<fn(u64) -> Graph>,
}

impl Preset {
    pub const NONE: Self = Self {
        name: "",
        small: None,
        step: None,
        forward: None,
    };
}

// Wasm has no link sections, so no registry there.
#[cfg(not(target_family = "wasm"))]
tessera_registry::adopt! {
    pub static PRESETS: ByName<Preset>, key |p| p.name;
}

/// The preset value: name, then `field: value` pairs.
#[macro_export]
macro_rules! preset_value {
    ($name:literal $(, $field:ident: $value:expr)*) => {{
        let mut p = $crate::preset::Preset::NONE;
        p.name = $name;
        $(p.$field = Some($value);)*
        p
    }};
}

/// Registers a preset: name, then `field: value` pairs.
#[macro_export]
macro_rules! model_preset {
    ($name:literal $(, $field:ident: $value:expr)* $(,)?) => {
        #[cfg(not(target_family = "wasm"))]
        const _: () = {
            $crate::preset::scatter! {
                #[scatter($crate::preset::PRESETS)]
                static PRESET: $crate::preset::Preset =
                    $crate::preset_value!($name $(, $field: $value)*);
            }
        };
        #[cfg(target_family = "wasm")]
        const _: $crate::preset::Preset = $crate::preset_value!($name $(, $field: $value)*);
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
    if let Some(p) = PRESETS.iter().find(|p| p.name == name) {
        return Ok(p);
    }
    let mut names: Vec<&str> = PRESETS.iter().map(|p| p.name).collect();
    names.sort_unstable();
    Err(format!("no model `{name}`. Known: {}", names.join(", ")))
}
