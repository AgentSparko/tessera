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
    (@symbols $keys:tt $part:tt :: $($rest:tt)+) => {
        $crate::register!(@symbols $keys $($rest)+);
    };
    (@symbols [$($key:expr),+] $name:ident) => {
        $($crate::symbol!(concat!(stringify!($name), "$", $key));)+
    };
    (
        $(#[$meta:meta])*
        $vis:vis $entry:ident in [$($name:tt)+]: $mode:ident $(($rank:expr))? <$ty:ty>,
        $($key:expr),+ => $value:expr
    ) => {
        $crate::scatter! {
            $(#[$meta])*
            #[scatter($($name)+)]
            $vis static $entry: $crate::Entry<$crate::$mode, $ty> = $crate::Entry {
                keys: &[$($key),+],
                mode: $crate::$mode $(($rank))?,
                value: $value,
            };
        }
        $crate::register!(@symbols [$($key),+] $($name)+);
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
