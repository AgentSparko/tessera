//! Link-time registries: declaration, selection and faults.

#[cfg(test)]
mod lib_test;

pub use scattered_collect::ScatteredSlice;
pub use scattered_collect::declarative::{gather, scatter};

use std::collections::BTreeSet;
use std::collections::btree_map::{BTreeMap, Entry as Slot};
use std::fmt::{Debug, Display};
use std::ops::Deref;

/// How callers select from a registry.
pub trait Mode {
    /// The place in the order, if the mode has one.
    fn rank(&self) -> Option<i32> {
        None
    }
}

/// Selected by key.
pub struct ByName;
/// Selected by a test that exactly one entry passes.
pub struct Detect;
/// Tried by rank, lowest first.
pub struct Ordered(pub i32);
/// Every entry applies.
pub struct All;

impl Mode for ByName {}
impl Mode for Detect {}
impl Mode for All {}
impl Mode for Ordered {
    fn rank(&self) -> Option<i32> {
        Some(self.0)
    }
}

/// A mode with no rank.
pub trait Unranked: Mode {}

impl Unranked for ByName {}
impl Unranked for Detect {}
impl Unranked for All {}

/// Compiles only for a mode with no rank.
#[doc(hidden)]
pub const fn unranked<M: Unranked>() {}

/// A registered value. It dereferences to the value.
pub struct Entry<M, T> {
    /// The key, then its aliases.
    pub keys: &'static [&'static str],
    pub mode: M,
    pub value: T,
}

impl<M, T> Deref for Entry<M, T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.value
    }
}

/// A selection that did not find one entry.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum Fault {
    #[error("`{key}` is not registered. Known: {}", .known.join(", "))]
    Unknown {
        key: String,
        known: Vec<&'static str>,
    },
    #[error("`{key}` is registered {count} times")]
    Duplicate { key: String, count: usize },
    #[error("no entry matches. Known: {}", .known.join(", "))]
    Unmatched { known: Vec<&'static str> },
    #[error("several entries match: {}", .found.join(", "))]
    Several { found: Vec<&'static str> },
}

/// The value registered as `key`.
pub fn by_name<T>(entries: &'static [Entry<ByName, T>], key: &str) -> Result<&'static T, Fault> {
    let found: Vec<_> = entries.iter().filter(|e| e.keys.contains(&key)).collect();
    match found.as_slice() {
        [one] => Ok(&one.value),
        [] => Err(Fault::Unknown {
            key: key.into(),
            known: keys(entries),
        }),
        many => Err(Fault::Duplicate {
            key: key.into(),
            count: many.len(),
        }),
    }
}

/// The value registered as `key`, if any. Other faults panic.
#[track_caller]
pub fn find<T>(entries: &'static [Entry<ByName, T>], key: &str) -> Option<&'static T> {
    match by_name(entries, key) {
        Ok(value) => Some(value),
        Err(Fault::Unknown { .. }) => None,
        Err(fault) => panic!("{fault}"),
    }
}

/// The one value that passes `test`.
pub fn detect<T, E: From<Fault>>(
    entries: &'static [Entry<Detect, T>],
    test: impl Fn(&T) -> Result<bool, E>,
) -> Result<&'static T, E> {
    let mut found = Vec::new();
    for e in entries {
        if test(&e.value)? {
            found.push(e);
        }
    }
    let fault = match found.as_slice() {
        [one] => return Ok(&one.value),
        [] => Fault::Unmatched {
            known: keys(entries),
        },
        many => Fault::Several {
            found: many.iter().map(|e| e.keys[0]).collect(),
        },
    };
    Err(fault.into())
}

/// The first answer from `ask`, from the lowest rank up.
pub fn ordered<T, R>(
    entries: &'static [Entry<Ordered, T>],
    ask: impl FnMut(&'static T) -> Option<R>,
) -> Result<R, Fault> {
    let mut sorted: Vec<_> = entries.iter().collect();
    sorted.sort_by_key(|e| e.mode.0);
    let known = || sorted.iter().map(|e| e.keys[0]).collect();
    let mut values = sorted.iter().map(|e| &e.value);
    values
        .find_map(ask)
        .ok_or_else(|| Fault::Unmatched { known: known() })
}

/// Every key and alias, sorted.
pub fn keys<M, T>(entries: &[Entry<M, T>]) -> Vec<&'static str> {
    let mut all: Vec<_> = entries.iter().flat_map(|e| e.keys).copied().collect();
    all.sort_unstable();
    all
}

/// Each repeated key and each shared rank in `entries`.
pub fn entry_faults<M: Mode, T>(entries: &[Entry<M, T>]) -> Vec<String> {
    let ranked = entries
        .iter()
        .filter_map(|e| Some((e.mode.rank()?, e.keys[0])));
    let mut out = key_faults(keys(entries));
    out.extend(rank_faults(ranked));
    out
}

/// Each key that `keys` repeats.
fn key_faults<K: Ord + Display>(mut keys: Vec<K>) -> Vec<String> {
    keys.sort_unstable();
    let twice = repeats(&keys).map(|key| format!("`{key}` is registered twice"));
    twice.collect()
}

/// Each pair of keys that shares a rank.
fn rank_faults<R: Ord + Debug, K: Display>(
    ranked: impl IntoIterator<Item = (R, K)>,
) -> Vec<String> {
    let mut out = Vec::new();
    let mut ranks = BTreeMap::new();
    for (rank, key) in ranked {
        match ranks.entry(rank) {
            Slot::Vacant(slot) => {
                slot.insert(key);
            }
            Slot::Occupied(mut slot) => {
                let shared = format!("`{}` and `{key}` share rank {:?}", slot.get(), slot.key());
                out.push(shared);
                slot.insert(key);
            }
        }
    }
    out
}

/// Each value that `sorted` repeats, once.
fn repeats<K: Ord>(sorted: &[K]) -> impl Iterator<Item = &K> {
    let pairs = sorted.windows(2).filter(|w| w[0] == w[1]);
    pairs.map(|w| &w[0]).collect::<BTreeSet<_>>().into_iter()
}

/// The keys `key` gives `values`, sorted.
#[doc(hidden)]
pub fn adopted_keys<T, K: Display>(
    values: &'static [T],
    key: Option<fn(&'static T) -> K>,
) -> Vec<String> {
    let mut all: Vec<_> = key.map_or_else(Vec::new, |key| {
        values.iter().map(|v| key(v).to_string()).collect()
    });
    all.sort_unstable();
    all
}

/// Repeated keys, and shared ranks named by key or rank.
#[doc(hidden)]
pub fn adopted_faults<T, K: Display, R: Ord + Debug>(
    values: &'static [T],
    key: Option<fn(&'static T) -> K>,
    rank: Option<fn(&'static T) -> R>,
) -> Vec<String> {
    let name = |v, r: &R| key.map_or_else(|| format!("{r:?}"), |k| k(v).to_string());
    let mut out = key_faults(adopted_keys(values, key));
    if let Some(rank) = rank {
        let ranked = values.iter().map(|v| {
            let r = rank(v);
            let named = name(v, &r);
            (r, named)
        });
        out.extend(rank_faults(ranked));
    }
    out
}

/// A declared registry.
pub struct Registry {
    /// The name of its static.
    pub name: &'static str,
    pub module: &'static str,
    /// The name of its `Mode`.
    pub mode: &'static str,
    pub keys: fn() -> Vec<String>,
    pub faults: fn() -> Vec<String>,
}

gather! {
    /// Every registry in this binary.
    #[gather]
    pub static REGISTRIES: ScatteredSlice<Registry>;
}

/// Each fault of each registry in this binary.
pub fn faults() -> Vec<String> {
    let mut names: Vec<_> = REGISTRIES.iter().map(|r| r.name).collect();
    names.sort_unstable();
    let mut out: Vec<_> = repeats(&names)
        .map(|name| format!("registry {name} is declared twice"))
        .collect();
    for r in REGISTRIES.iter() {
        let each = (r.faults)().into_iter();
        out.extend(each.map(|f| format!("{}::{}: {f}", r.module, r.name)));
    }
    out
}

/// Declares a registry. A repeated name fails to link.
#[macro_export]
macro_rules! registry {
    ($(#[$meta:meta])* $vis:vis static $name:ident: $mode:ident<$ty:ty>;) => {
        $crate::gather! {
            $(#[$meta])*
            #[gather]
            $vis static $name: $crate::ScatteredSlice<$crate::Entry<$crate::$mode, $ty>>;
        }
        const _: () = {
            $crate::scatter! {
                #[scatter($crate::REGISTRIES)]
                static REGISTRY: $crate::Registry = $crate::Registry {
                    name: stringify!($name),
                    module: module_path!(),
                    mode: stringify!($mode),
                    keys: || $crate::keys(&$name).into_iter().map(String::from).collect(),
                    faults: || $crate::entry_faults(&$name),
                };
            }
        };
        $crate::symbol!(stringify!($name));
    };
}

/// Registers a value. A repeated literal key fails to link.
#[macro_export]
macro_rules! register {
    ([$($name:tt)+]: $mode:ident $(($rank:expr))? <$ty:ty>, $($key:expr),+ => $value:expr) => {
        const _: () = {
            $crate::scatter! {
                #[scatter($($name)+)]
                static ENTRY: $crate::Entry<$crate::$mode, $ty> = $crate::Entry {
                    keys: &[$($key),+],
                    mode: $crate::$mode $(($rank))?,
                    value: $value,
                };
            }
        };
        $crate::register!(@symbols [$($key),+] $($name)+);
    };
    (@symbols $keys:tt $part:ident :: $($rest:tt)+) => {
        $crate::register!(@symbols $keys $($rest)+);
    };
    (@symbols [$($key:expr),+] $name:ident) => {
        $($crate::symbol!(concat!(stringify!($name), "$", $key));)+
    };
}

/// Declares a registry of plain values, with keys and ranks.
#[macro_export]
macro_rules! adopt {
    (@some $ty:ty,) => {
        None::<fn(&'static $ty) -> &'static str>
    };
    (@some $ty:ty, $f:expr) => {
        Some::<fn(&'static $ty) -> _>($f)
    };
    (@mode $mode:ident) => {
        const _: () = $crate::unranked::<$crate::$mode>();
    };
    (@mode $mode:ident $rank:expr) => {
        const _: fn($crate::$mode) -> $crate::Ordered = |mode| mode;
    };
    (
        $(#[$meta:meta])*
        $vis:vis static $name:ident: $mode:ident<$ty:ty> $(, key $key:expr)? $(, rank $rank:expr)?;
    ) => {
        $crate::gather! {
            $(#[$meta])*
            #[gather]
            $vis static $name: $crate::ScatteredSlice<$ty>;
        }
        $crate::adopt!(@mode $mode $($rank)?);
        const _: () = {
            $crate::scatter! {
                #[scatter($crate::REGISTRIES)]
                static REGISTRY: $crate::Registry = $crate::Registry {
                    name: stringify!($name),
                    module: module_path!(),
                    mode: stringify!($mode),
                    keys: || $crate::adopted_keys(&$name, $crate::adopt!(@some $ty, $($key)?)),
                    faults: || $crate::adopted_faults(
                        &$name,
                        $crate::adopt!(@some $ty, $($key)?),
                        $crate::adopt!(@some $ty, $($rank)?),
                    ),
                };
            }
        };
        $crate::symbol!(stringify!($name));
    };
}

/// Exports a symbol that the linker accepts once.
#[doc(hidden)]
#[macro_export]
macro_rules! symbol {
    ($name:expr) => {
        // A unit test binary can link its crate twice.
        #[cfg(not(test))]
        const _: () = {
            #[used]
            #[unsafe(export_name = concat!("tessera_registry$", $name))]
            static SYMBOL: u8 = 0;
        };
    };
}
