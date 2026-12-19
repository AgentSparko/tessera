//! Kernel bases and their backend files, keyed by path.

mod include;
#[cfg(test)]
mod include_test;
#[cfg(test)]
mod path_test;
pub use crate::table::{self, Entry, Target};
pub use tessera_codegen::guards::bare_bounds;
pub use tessera_steps::Source;

use crate::Knobs;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use tessera_codegen::guards;
use tessera_engine_settings::Backend;
#[doc(hidden)]
pub use tessera_graph::same_text;
use tessera_steps::{Needs, define_prefix, prefixed};

/// Lanes in one group of a kernel file's threads.
pub const LANES: usize = 32;

/// The define that carries `LANES` into a text.
const LANES_DEFINE: &str = "TESSERA_LANES";

/// A base value that reaches kernel text as a `#define`.
#[derive(Clone, Copy, Debug)]
pub struct Define {
    /// Names the value and its knob.
    pub name: &'static str,
    pub define: &'static str,
    pub base: usize,
    /// The least and most a recipe may set.
    pub knob: Option<(u64, u64)>,
    /// The base value is outside the range and sets nothing.
    pub unset: bool,
    /// The base's own code reads the value.
    pub need: bool,
}

/// Where `name` is in `defines`.
pub const fn at(defines: &[Define], name: &str) -> usize {
    let mut i = 0;
    while i < defines.len() {
        if same_text(defines[i].name, name) {
            return i;
        }
        i += 1;
    }
    panic!("no such value")
}

/// The fault of the first `upper` entry that changes nothing.
pub const fn idle(
    defines: &[Define],
    under: &[Entry],
    upper: &[Entry<'static>],
) -> Option<&'static str> {
    let mut i = 0;
    while i < upper.len() {
        let base = defines[at(defines, upper[i].name)].base;
        if !table::acts(Some(base), [under, upper], i) {
            return Some(upper[i].fault);
        }
        i += 1;
    }
    None
}

/// `defines` with each of `names` marked as needed.
pub const fn need<const N: usize>(mut defines: [Define; N], names: &[&str]) -> [Define; N] {
    let mut i = 0;
    while i < names.len() {
        defines[at(&defines, names[i])].need = true;
        i += 1;
    }
    defines
}

/// Each define's value, or `None` where the text omits it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tune<const N: usize>(pub [Option<usize>; N]);

/// A kernel spec with its port and tune.
#[derive(Debug)]
pub struct Ported<S, P: 'static, T> {
    pub spec: S,
    pub port: &'static P,
    pub tune: T,
}

impl<S: Clone, P: 'static, T: Clone> Clone for Ported<S, P, T> {
    fn clone(&self) -> Self {
        Self {
            spec: self.spec.clone(),
            port: self.port,
            tune: self.tune.clone(),
        }
    }
}

impl<S: Copy, P: 'static, T: Copy> Copy for Ported<S, P, T> {}

impl<S, P: 'static, T> Ported<S, P, T> {
    pub fn new(spec: S, port: &'static P, tune: T) -> Self {
        Self { spec, port, tune }
    }
}

/// The backend-neutral definition of one kernel module.
#[derive(Clone, Copy, Debug)]
pub struct Base {
    /// The crate's directory name.
    pub krate: &'static str,
    /// The Rust file that holds the definition.
    pub file: &'static str,
    pub defines: &'static [Define],
    /// Values of concrete names for some plans.
    pub entries: &'static [Entry<'static>],
}

/// One backend's source file for a base.
#[derive(Clone, Copy, Debug)]
pub struct Module {
    /// The crate's directory name.
    pub krate: &'static str,
    /// The source file name in the crate's `src`.
    pub file: &'static str,
    /// The rule that drafts its kernels.
    pub rule: &'static str,
    /// The file as written.
    pub raw: &'static str,
    /// Gives the text the backend compiles.
    pub flat: fn(&'static Module) -> &'static str,
    /// Needs beside the group's size.
    pub needs: Needs,
    pub defines: &'static [Define],
    /// The base's entries, then this file's.
    pub entries: [&'static [Entry<'static>]; 2],
}

/// A text that kernel files of its crate include.
#[derive(Clone, Copy, Debug)]
pub struct Header {
    /// The crate's directory name.
    pub krate: &'static str,
    /// The file name in the crate's `src`.
    pub file: &'static str,
    pub raw: &'static str,
}

impl Header {
    /// Whether `text` has an include line for this file.
    fn read_by(&self, text: &str) -> bool {
        let quoted = format!("\"{}\"", self.file);
        let names = |l: &str| l.trim_start().starts_with("#include") && l.contains(&quoted);
        text.lines().any(names)
    }
}

tessera_registry::registry! {
    /// Every kernel header, by `krate/file`.
    pub static HEADERS: ByName<Header>;
}

tessera_registry::registry! {
    /// Every kernel base, by kernel name.
    pub static BASES: ByName<Base>;
}

tessera_registry::registry! {
    /// Every backend kernel file, by rule name.
    pub static MODULES: ByName<Module>;
}

/// The end of `lead` then `-` or `_` in `bytes` from `at`.
const fn after(bytes: &[u8], at: usize, lead: &str) -> Option<usize> {
    let lead = lead.as_bytes();
    let end = at + lead.len();
    if end >= bytes.len() || !matches!(bytes[end], b'-' | b'_') {
        return None;
    }
    let mut i = 0;
    while i < lead.len() {
        if bytes[at + i] != lead[i] {
            return None;
        }
        i += 1;
    }
    Some(end + 1)
}

/// The backend a one-backend crate name gives.
pub const fn backend_of(krate: &str) -> Option<Backend> {
    let bytes = krate.as_bytes();
    let from = match after(bytes, 0, "tessera") {
        Some(from) => from,
        None => 0,
    };
    let mut i = 0;
    while i < Backend::ALL.len() {
        if let Some(family) = after(bytes, from, Backend::ALL[i].name()) {
            let mut j = 0;
            while j < Backend::ALL.len() {
                if after(bytes, family, Backend::ALL[j].name()).is_some() {
                    return None;
                }
                j += 1;
            }
            return Some(Backend::ALL[i]);
        }
        i += 1;
    }
    None
}

/// The backends a one-backend crate's rules skip.
pub const fn lacks(krate: &str) -> &'static [Backend] {
    match backend_of(krate) {
        Some(backend) => backend.others(),
        None => panic!("the crate name must name one backend"),
    }
}

/// Whether `b` is a path separator on any OS.
const fn sep(b: u8) -> bool {
    b == b'/' || b == b'\\'
}

/// Whether two crate names agree, with `-` equal to `_`.
pub const fn same_crate(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        let dash = matches!(a[i], b'-' | b'_') && matches!(b[i], b'-' | b'_');
        if a[i] != b[i] && !dash {
            return false;
        }
        i += 1;
    }
    true
}

/// The crate directory of `file`, which is in its `src`.
pub const fn home(file: &str) -> &str {
    let bytes = file.as_bytes();
    let mut ends = [0, 0, 0];
    let mut i = bytes.len();
    let mut found = 0;
    while i > 0 && found < 3 {
        i -= 1;
        if sep(bytes[i]) {
            ends[found] = i;
            found += 1;
        }
    }
    assert!(found >= 2, "a kernel file is in a crate's src");
    let from = if found == 3 { ends[2] + 1 } else { 0 };
    let (head, _) = bytes.split_at(ends[1]);
    let (_, name) = head.split_at(from);
    match std::str::from_utf8(name) {
        Ok(name) => name,
        Err(_) => panic!("a UTF-8 path"),
    }
}

/// The file name of `file` up to its first `.`.
pub const fn stem(file: &str) -> &str {
    let bytes = file.as_bytes();
    let mut from = 0;
    let mut i = 0;
    while i < bytes.len() {
        if sep(bytes[i]) {
            from = i + 1;
        }
        i += 1;
    }
    let mut to = from;
    while to < bytes.len() && bytes[to] != b'.' {
        to += 1;
    }
    let (head, _) = bytes.split_at(to);
    let (_, name) = head.split_at(from);
    match std::str::from_utf8(name) {
        Ok(name) => name,
        Err(_) => panic!("a UTF-8 file name"),
    }
}

/// The family of a crate, such as `kernels`.
fn family(krate: &str) -> &str {
    let name = krate.strip_prefix("tessera-").unwrap_or(krate);
    match backend_of(krate) {
        Some(backend) => &name[backend.name().len() + 1..],
        None => name,
    }
}

/// The family and file stem, such as `kernels/attn_res`.
fn key(krate: &str, file: &str) -> String {
    format!("{}/{}", family(krate), stem(file))
}

/// The text of file `name` that `krate` registers.
fn local(krate: &str, name: &str) -> Option<&'static str> {
    let texts = MODULES.iter().filter(|m| m.krate == krate);
    let heads = HEADERS.iter().filter(|h| h.krate == krate);
    let mut files = texts
        .map(|m| (m.file, m.raw))
        .chain(heads.map(|h| (h.file, h.raw)));
    files.find(|f| f.0 == name).map(|f| f.1)
}

/// The module's text with its include lines resolved.
pub fn included_text(m: &'static Module) -> &'static str {
    type Texts = BTreeMap<(&'static str, &'static str), &'static str>;
    static TEXTS: Mutex<Texts> = Mutex::new(BTreeMap::new());
    let mut texts = TEXTS.lock().unwrap();
    texts.entry((m.krate, m.file)).or_insert_with(|| {
        let local = |name: &str| local(m.krate, name);
        match include::resolve(m.raw, &local, &mut vec![m.file.into()]) {
            Ok(Some(text)) => Box::leak(text.into_boxed_str()),
            Ok(None) => m.raw,
            Err(fault) => panic!("{}: {}: {fault}", m.krate, m.file),
        }
    })
}

impl Base {
    pub fn key(&self) -> String {
        key(self.krate, self.file)
    }

    /// The name knobs use for this kernel, such as `attn_res`.
    pub const fn kernel(&self) -> &'static str {
        stem(self.file)
    }
}

impl Module {
    /// The key of the base this file implements.
    pub fn key(&self) -> String {
        key(self.krate, self.file)
    }

    /// The name knobs use for this kernel.
    pub const fn kernel(&self) -> &'static str {
        stem(self.file)
    }

    /// The backend the crate name gives.
    pub const fn backend(&self) -> Option<Backend> {
        backend_of(self.krate)
    }

    /// The text the backend compiles, before any defines.
    pub fn text(&'static self) -> &'static str {
        (self.flat)(self)
    }

    /// Whether the backend compiles a line that names `define`.
    pub fn uses(&'static self, define: &'static str) -> bool {
        type Seen = BTreeMap<(&'static str, &'static str, &'static str), bool>;
        static SEEN: Mutex<Seen> = Mutex::new(BTreeMap::new());
        let key = (self.krate, self.file, define);
        if let Some(&hit) = SEEN.lock().unwrap().get(&key) {
            return hit;
        }
        let backend = self.backend();
        let hit = backend.is_some_and(|b| guards::reads(self.text(), b, define));
        SEEN.lock().unwrap().insert(key, hit);
        hit
    }

    /// Needs of a compiled kernel in this file.
    pub fn needs(&self, group_bytes: usize, group_threads: usize) -> Needs {
        Needs {
            lanes: LANES,
            group_bytes,
            group_threads,
            compiler: true,
            lacks: lacks(self.krate),
            ..self.needs
        }
    }

    /// The value of `d` at `target`, before knobs.
    fn fixed(&self, d: &Define, target: &Target) -> Option<usize> {
        table::value(d.name, Some(d.base), self.entries, None, target)
    }

    /// Base entries, file entries, then knobs. The last match wins.
    pub fn tune<const N: usize>(
        &'static self,
        defines: &[Define; N],
        knobs: &Knobs,
        target: &Target,
    ) -> Tune<N> {
        let mut out = [None; N];
        for (value, d) in out.iter_mut().zip(defines) {
            *value = self.value(d, knobs, target).map(|(v, _)| v);
        }
        Tune(out)
    }

    /// The value of `d`, and whether a knob set it.
    pub fn value(
        &'static self,
        d: &Define,
        knobs: &Knobs,
        target: &Target,
    ) -> Option<(usize, bool)> {
        if !self.uses(d.define) {
            return None;
        }
        let set = d
            .knob
            .and_then(|_| knobs.lookup_at(self.kernel(), d.name, target));
        match set {
            Some(v) => Some((v, true)),
            None => self.fixed(d, target).map(|v| (v, false)),
        }
    }

    /// The text after a `#define` per value, then per `extra`.
    fn prefixed(
        &'static self,
        values: &[Option<usize>],
        extra: &[(&'static str, usize)],
    ) -> &'static str {
        let mut defs = Vec::new();
        if self.uses(LANES_DEFINE) {
            defs.push((LANES_DEFINE, LANES.to_string()));
        }
        for (d, value) in self.defines.iter().zip(values) {
            if let Some(v) = value {
                defs.push((d.define, v.to_string()));
            }
        }
        for &(name, v) in extra {
            defs.push((name, v.to_string()));
        }
        let prefix = define_prefix(defs.iter().map(|(k, v)| (*k, v.as_str())));
        prefixed(&prefix.expect("valid define"), self.text())
    }

    /// The text for `entry` after each value and `extra` define.
    pub fn source<const N: usize>(
        &'static self,
        tune: Tune<N>,
        entry: &'static str,
        extra: &[(&'static str, usize)],
    ) -> Source {
        let text = self.prefixed(&tune.0, extra);
        Source::only(self.backend().expect("a backend crate"), text, entry)
    }

    /// Knob ends and row values of each define read.
    fn takes(&'static self) -> Vec<(usize, &'static Define, usize)> {
        let mut out = Vec::new();
        for (at, d) in self.defines.iter().enumerate() {
            if !self.uses(d.define) {
                continue;
            }
            let mut values = Vec::new();
            if let Some((least, most)) = d.knob {
                values.extend([least as usize, most as usize]);
            }
            for e in self.entries.iter().copied().flatten() {
                if e.name == d.name && !values.contains(&e.value) {
                    values.push(e.value);
                }
            }
            for value in values {
                out.push((at, d, value));
            }
        }
        out
    }

    /// The text with one define at each such value.
    pub fn ends(&'static self) -> Vec<(String, &'static str)> {
        let mut fixed = Vec::new();
        for d in self.defines {
            let value = self.fixed(d, &Target::NONE);
            fixed.push(value.filter(|_| self.uses(d.define)));
        }
        let mut out = Vec::new();
        for (at, d, value) in self.takes() {
            let mut values = fixed.clone();
            values[at] = Some(value);
            out.push((format!("{}={value}", d.name), self.prefixed(&values, &[])));
        }
        out
    }

    /// No flags, then one `kernel:knob=value` for each knob value.
    pub fn sweep(&'static self) -> Vec<Vec<String>> {
        let kernel = self.kernel();
        let mut out = vec![Vec::new()];
        for (_, d, value) in self.takes() {
            if d.knob.is_some() {
                out.push(vec![format!("{kernel}:{}={value}", d.name)]);
            }
        }
        out
    }
}

/// The file that implements `key` on `backend`.
pub fn module(key: &str, backend: Backend) -> Option<&'static Module> {
    MODULES
        .iter()
        .find(|m| m.backend() == Some(backend) && m.key() == key)
        .map(|m| &m.value)
}

/// Each way the linked bases and modules disagree.
pub fn faults() -> Vec<String> {
    let mut out = Vec::new();
    let texts = MODULES.iter().map(|m| (m.krate, m.file, m.raw));
    let heads = HEADERS.iter().map(|h| (h.krate, h.file, h.raw));
    for (krate, file, raw) in texts.chain(heads) {
        for name in include::quoted(raw) {
            if local(krate, name).is_none() {
                out.push(format!("{krate}: {file} includes {name}, unregistered"));
            }
        }
    }
    // A text function stops on such a file.
    if !out.is_empty() {
        return out;
    }
    out.extend(tessera_registry::entry_faults(&BASES));
    let mut bases = Vec::new();
    for b in BASES.iter() {
        let key = b.key();
        for d in b.defines {
            if !MODULES.iter().any(|m| m.key() == key && m.uses(d.define)) {
                out.push(format!("{key}: every text omits {}", d.define));
            }
            let Some((least, most)) = d.knob else {
                continue;
            };
            if least >= most {
                out.push(format!("{key}: knob {} has one value", d.name));
            }
            let inside = (least..=most).contains(&(d.base as u64));
            if inside && d.unset {
                out.push(format!("{key}: {} is unset, with a base in range", d.name));
            }
            if !inside && !d.unset {
                out.push(format!("{key}: base {} is outside its range", d.name));
            }
        }
        bases.push(key);
    }
    let mut seen = Vec::new();
    for m in MODULES.iter() {
        let key = m.key();
        let Some(backend) = m.backend() else {
            out.push(format!("{}: {} names no backend", m.krate, m.file));
            continue;
        };
        if !bases.contains(&key) {
            out.push(format!("{}: {} has no base {key}", m.krate, m.file));
        }
        if seen.contains(&(key.clone(), backend)) {
            out.push(format!("{key} has two {} files", backend.name()));
        }
        let file = m.file;
        for d in m.defines {
            if d.need && !m.uses(d.define) {
                out.push(format!("{}: {file} must read {}", m.krate, d.define));
            }
            let sets = |e: &Entry| e.name == d.name;
            if m.entries[1].iter().any(sets) && !m.uses(d.define) {
                out.push(format!("{}: {file} sets {}, unread", m.krate, d.define));
            }
        }
        for (layer, on) in [(0, None), (1, Some(backend))] {
            for e in m.entries[layer] {
                let fault = format!("{key}: chip {:?} is outside the platform tables", e.chip);
                let known = e
                    .chip
                    .is_none_or(|chip| table::tabled(chip, on.map(Backend::name)));
                if !known && !out.contains(&fault) {
                    out.push(fault);
                }
            }
        }
        if guards::bare_bounds(m.text(), backend) > 0 {
            out.push(format!("{}: {} has a bare launch bound", m.krate, m.file));
        }
        seen.push((key, backend));
    }
    for h in HEADERS.iter() {
        let texts = MODULES.iter().filter(|m| m.krate == h.krate);
        let heads = HEADERS.iter().filter(|x| x.krate == h.krate);
        let mut raws = texts.map(|m| m.raw).chain(heads.map(|x| x.raw));
        if !raws.any(|raw| h.read_by(raw)) {
            out.push(format!("{}: {} has no include line", h.krate, h.file));
        }
    }
    out
}

/// Paths under `dir`, below `at`, of each kernel text.
fn texts(dir: &Path, at: &str, out: &mut Vec<String>) {
    let Ok(read) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in read.flatten() {
        let name = format!("{at}{}", entry.file_name().to_string_lossy());
        if entry.path().is_dir() {
            texts(&entry.path(), &format!("{name}/"), out);
        } else if [".cu", ".cuh", ".metal"].iter().any(|e| name.ends_with(e)) {
            out.push(name);
        }
    }
}

/// Kernel files in `rules/<crate>/src` that nothing linked names.
pub fn orphans(rules: &Path, crates: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for krate in crates {
        let src = rules.join(krate).join("src");
        if !src.is_dir() {
            out.push(format!("{krate}: no src directory"));
            continue;
        }
        let mut names = Vec::new();
        texts(&src, "", &mut names);
        for name in names {
            let text = MODULES.iter().any(|m| m.krate == *krate && m.file == name);
            let head = HEADERS.iter().any(|h| h.krate == *krate && h.file == name);
            if !text && !head {
                out.push(format!("{krate}/src/{name}"));
            }
        }
    }
    out.sort();
    out
}

/// Registers a kernel base. Concrete values become defines.
#[macro_export]
macro_rules! kernel_base {
    (@knob) => {
        None
    };
    (@knob $range:expr) => {
        Some((*$range.start(), *$range.end()))
    };
    (@unset) => {
        false
    };
    (@unset unset) => {
        true
    };
    (@getter $cname:ident, $define:ident, unset) => {
        pub fn $cname(&self) -> Option<usize> {
            const SLOT: usize = $crate::module::at(&DEFINES, stringify!($cname));
            self.0.0[SLOT]
        }
    };
    (@getter $cname:ident, $define:ident,) => {
        pub fn $cname(&self) -> usize {
            const SLOT: usize = $crate::module::at(&DEFINES, stringify!($cname));
            self.0.0[SLOT].expect(concat!("the text reads `", stringify!($define), "`"))
        }
    };
    (kernel $kernel:literal; abstract $abstract:tt concrete { $($lines:tt)* }) => {
        $crate::kernel_base!(@split [$kernel $abstract {}] [] [] $($lines)*);
    };
    (
        kernel $kernel:literal;
        abstract $abstract:tt default $default:tt concrete { $($lines:tt)* }
    ) => {
        $crate::kernel_base!(@split [$kernel $abstract $default] [] [] $($lines)*);
    };
    // A line with `:` declares a value.
    (
        @split $head:tt [$($decl:tt)*] $entries:tt
        $name:ident : $define:ident = $default:expr
        $(, knob $range:expr $(, $unset:ident)?)? ; $($rest:tt)*
    ) => {
        $crate::kernel_base!(
            @split $head
            [$($decl)* { $name : $define = $default $(, knob $range $(, $unset)?)? }]
            $entries $($rest)*
        );
    };
    // A line without `:` is an entry for a declared name.
    (
        @split $head:tt $decl:tt [$($entry:tt)*]
        $name:ident = $value:expr $(, rows $rows:expr)? $(, chip $chip:expr)? ; $($rest:tt)*
    ) => {
        $crate::kernel_base!(
            @split $head $decl
            [$($entry)* { $name = $value, [$($rows)?], [$($chip)?] }] $($rest)*
        );
    };
    (@split [$kernel:literal $abstract:tt $default:tt] [$($decl:tt)*] [$($entry:tt)*]) => {
        $crate::kernel_base! {
            @emit
            kernel $kernel
            abstract $abstract
            default $default
            concrete { $($decl)* }
            entries { $($entry)* }
        }
    };
    (
        @emit
        kernel $kernel:literal
        abstract { $($aname:ident : $aty:ty),* $(,)? }
        default { $($dname:ident : $dty:ty = $dbase:expr ;)* }
        concrete {
            $({
                $cname:ident : $define:ident = $default:expr
                $(, knob $range:expr $(, $unset:ident)?)?
            })*
        }
        entries { $({ $($entry:tt)* })* }
    ) => {
        $crate::register! {
            [$crate::module::BASES]: ByName<$crate::module::Base>,
            $kernel => $crate::module::Base {
                krate: $crate::module::home(file!()),
                file: file!(),
                defines: &DEFINES,
                entries: ENTRIES,
            }
        }
        const _: () = assert!(
            $crate::module::same_text($kernel, $crate::module::stem(file!())),
            concat!("kernel \"", $kernel, "\" is not the file stem"),
        );
        $($(
            $crate::register! {
                [$crate::KNOBS]: ByName<$crate::Knob>,
                concat!($kernel, ":", stringify!($cname)) => $crate::Knob {
                    kernel: $kernel,
                    name: stringify!($cname),
                    least: *$range.start(),
                    most: *$range.end(),
                    default: match $crate::kernel_base!(@unset $($unset)?) {
                        true => None,
                        false => Some($default as u64),
                    },
                    legacy_env: None,
                }
            }
        )?)*

        /// The number of concrete values.
        pub const COUNT: usize = <[&str]>::len(&[$(stringify!($cname)),*]);

        /// Each concrete value, at its base value.
        pub const DEFINES: [$crate::module::Define; COUNT] = [$(
            $crate::module::Define {
                name: stringify!($cname),
                define: stringify!($define),
                base: $default,
                knob: $crate::kernel_base!(@knob $($range)?),
                unset: $crate::kernel_base!(@unset $($($unset)?)?),
                need: false,
            },
        )*];

        /// Values of concrete names for some plans.
        pub const ENTRIES: &[$crate::module::Entry<'static>] =
            &[$($crate::knob_table!(@entry $($entry)*)),*];

        const _: () = {
            if let Some(fault) = $crate::module::idle(&DEFINES, &[], ENTRIES) {
                panic!("{}", fault);
            }
        };

        /// One backend file's values.
        #[derive(Debug)]
        pub struct Port {
            pub module: &'static $crate::module::Module,
            $(pub $aname: $aty,)*
            $(pub $dname: $dty,)*
            pub defines: [$crate::module::Define; COUNT],
        }

        /// Collects one backend file's values.
        pub struct Builder {
            module: &'static $crate::module::Module,
            $($aname: Option<$aty>,)*
            $($dname: $dty,)*
            defines: [$crate::module::Define; COUNT],
        }

        impl Builder {
            pub const fn new(module: &'static $crate::module::Module) -> Self {
                Self {
                    module,
                    $($aname: None,)*
                    $($dname: $dbase,)*
                    defines: DEFINES,
                }
            }

            $(
                pub const fn $dname(mut self, value: $dty) -> Self {
                    const BASE: $dty = $dbase;
                    assert!(
                        !matches!(&value, &BASE),
                        concat!("`", stringify!($dname), "` repeats the base value"),
                    );
                    self.$dname = value;
                    self
                }
            )*

            $(
                pub const fn $aname(mut self, value: $aty) -> Self {
                    self.$aname = Some(value);
                    self
                }
            )*

            /// Checks the file's entries for concrete names.
            pub const fn over(self, own: &[$crate::module::Entry<'static>]) -> Self {
                if let Some(fault) = $crate::module::idle(&DEFINES, ENTRIES, own) {
                    panic!("{}", fault);
                }
                self
            }

            /// Marks each define `required` names for these values.
            pub const fn build(self) -> Port {
                let mut port = Port {
                    module: self.module,
                    $($aname: match self.$aname {
                        Some(value) => value,
                        None => panic!(concat!("no value for `", stringify!($aname), "`")),
                    },)*
                    $($dname: self.$dname,)*
                    defines: self.defines,
                };
                port.defines = $crate::module::need(port.defines, required(&port));
                port
            }
        }

        /// Each define the file's text reads, after knobs.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct Tune($crate::module::Tune<COUNT>);

        #[allow(dead_code)]
        impl Tune {
            $($crate::kernel_base!(@getter $cname, $define, $($($unset)?)?);)*
        }

        impl Port {
            /// Each define's value for a plan at `target`.
            pub fn tune(&self, knobs: &$crate::Knobs, target: &$crate::module::Target) -> Tune {
                Tune(self.module.tune(&self.defines, knobs, target))
            }

            /// The file's text for `entry`, after its defines.
            pub fn source(
                &self,
                tune: impl Into<Tuned>,
                entry: &'static str,
            ) -> $crate::module::Source {
                let (tune, extra) = tune.into();
                self.module.source(tune.0, entry, extra.as_slice())
            }
        }

        /// A tune with a define that no knob sets.
        pub type Tuned = (Tune, Option<(&'static str, usize)>);

        impl From<Tune> for Tuned {
            fn from(tune: Tune) -> Self {
                (tune, None)
            }
        }
    };
}

/// Registers a text that the crate's kernel files include.
#[macro_export]
macro_rules! kernel_header {
    ($krate:literal, $file:literal) => {
        const _: () = assert!(
            $crate::module::same_crate($krate, $crate::module::home(file!())),
            concat!("crate \"", $krate, "\" is not the crate directory"),
        );
        $crate::register! {
            [$crate::module::HEADERS]: ByName<$crate::module::Header>,
            concat!($krate, "/", $file) => $crate::module::Header {
                krate: $crate::module::home(file!()),
                file: $file,
                raw: include_str!($file),
            }
        }
    };
}

/// The includes a Metal text with the table starts with.
pub const METAL_HEAD: &str = "#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

";

/// The e4m3 decode table, in Metal.
pub const E4M3_TABLE: &str = r#"constant float FP8_LUT[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f, 0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f, 0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f, 0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f, 0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f, 0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f, 1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f, 4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f, 64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f, 128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f, 256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, NAN,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f, -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f, -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f, -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f, -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f, -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f, -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f, -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f, -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f, -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f, -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f, -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f, -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, -NAN,
};
"#;
