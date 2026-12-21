//! The kernel trait: what a plan step launches.

use crate::abi::{Arg, Launch, Shape, Source};
use crate::extent::Extent;
use crate::plan::Step;
use std::any::TypeId;
use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Deref;
use std::sync::{Arc, OnceLock, RwLock};
use tessera_graph::ZoneKind;
use tessera_graph::{DType, DimName, Order};
use tessera_mem::Backend;
use tessera_platform::platform::LowerPlatform;
use tessera_work::Load;

/// Canonical `source()` key. Each kernel type encodes a fixed schema.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct SourceKey(Vec<u8>);

impl SourceKey {
    /// Creates an empty canonical key buffer.
    pub fn new() -> Self {
        Self(Vec::with_capacity(64))
    }

    /// Appends one canonical part to this key.
    pub fn push(&mut self, part: impl KeyPart) {
        part.write_key(&mut self.0);
    }
}

/// Encodes values losslessly into a `SourceKey`.
pub trait KeyPart {
    fn write_key(&self, out: &mut Vec<u8>);
}

/// Builds a collision-free `SourceKey` from `parts`.
pub fn source_key(parts: impl KeyPart) -> SourceKey {
    let mut key = SourceKey::new();
    parts.write_key(&mut key.0);
    key
}

impl KeyPart for bool {
    fn write_key(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }
}
impl KeyPart for u8 {
    fn write_key(&self, out: &mut Vec<u8>) {
        out.push(*self);
    }
}
impl KeyPart for u32 {
    fn write_key(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}
impl KeyPart for u64 {
    fn write_key(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}
impl KeyPart for usize {
    fn write_key(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(*self as u64).to_le_bytes());
    }
}
impl KeyPart for str {
    fn write_key(&self, out: &mut Vec<u8>) {
        (self.len() as u32).write_key(out);
        out.extend_from_slice(self.as_bytes());
    }
}
impl<T: KeyPart + ?Sized> KeyPart for &T {
    fn write_key(&self, out: &mut Vec<u8>) {
        (**self).write_key(out);
    }
}
impl<T: KeyPart> KeyPart for Option<T> {
    fn write_key(&self, out: &mut Vec<u8>) {
        match self {
            None => out.push(0),
            Some(v) => {
                out.push(1);
                v.write_key(out);
            }
        }
    }
}
impl<T: KeyPart> KeyPart for [T] {
    fn write_key(&self, out: &mut Vec<u8>) {
        (self.len() as u32).write_key(out);
        for item in self {
            item.write_key(out);
        }
    }
}
impl<T: KeyPart, const N: usize> KeyPart for [T; N] {
    fn write_key(&self, out: &mut Vec<u8>) {
        for item in self {
            item.write_key(out);
        }
    }
}
macro_rules! impl_key_tuple {
    ($($t:ident : $i:tt),+) => {
        impl<$($t: KeyPart),+> KeyPart for ($($t,)+) {
            fn write_key(&self, out: &mut Vec<u8>) {
                $(self.$i.write_key(out);)+
            }
        }
    };
}
impl KeyPart for () {
    fn write_key(&self, _: &mut Vec<u8>) {}
}
impl_key_tuple!(A: 0, B: 1);
impl_key_tuple!(A: 0, B: 1, C: 2);
impl_key_tuple!(A: 0, B: 1, C: 2, D: 3);
impl_key_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4);
impl_key_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5);
impl_key_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5, G: 6);
impl_key_tuple!(A: 0, B: 1, C: 2, D: 3, E: 4, F: 5, G: 6, H: 7);

/// Hashes explicit `load()` inputs into a cache key.
pub fn load_key(inputs: impl Hash) -> u64 {
    let mut h = DefaultHasher::new();
    inputs.hash(&mut h);
    h.finish()
}

/// One kernel with its sizes. Any crate may add one.
pub trait Kernel: fmt::Debug + Send + Sync {
    /// Names its cost curve, so it must be unique.
    fn name(&self) -> &'static str;
    fn source(&self) -> Source;
    /// The launches that run `step`, usually one.
    fn launches(&self, step: &Step) -> Vec<Launch>;
    /// Its one launch shape, when known without a step.
    fn shape(&self) -> Option<Shape> {
        None
    }
    /// Multiply-adds, or elements touched, writing `len` elements.
    fn work(&self, len: usize) -> f64 {
        len as f64
    }
    /// Sizes its time depends on. Near sizes cost alike.
    fn sizes(&self) -> Vec<usize> {
        Vec::new()
    }
    /// Seconds per unit of work, until it is measured.
    fn guess(&self) -> f64 {
        1e-10
    }
    /// How firmly it orders its sums.
    fn order(&self) -> Order {
        Order::Fixed
    }
    /// Its ring and moved elements, when it crosses ranks.
    fn crossing(&self) -> Option<Crossing> {
        None
    }
    /// Whether a step of this kernel crosses ranks.
    fn crosses(&self) -> bool {
        self.crossing().is_some()
    }
    /// A cross-rank sum's part dtype on the wire.
    fn wire(&self) -> Option<DType> {
        None
    }
    /// Its work and traffic when writing `len` elements.
    fn load(&self, _: usize) -> Option<Load> {
        None
    }
    /// Key over `load()` inputs, allowing unmeasured estimate caching.
    fn load_key(&self) -> Option<u64> {
        None
    }
    /// Key over `source()` inputs, allowing generated identity caching.
    fn source_key(&self) -> Option<SourceKey> {
        None
    }
    /// Whether it writes over its first input.
    fn overwrites(&self) -> bool {
        false
    }
    /// Whether equal launches on equal inputs may share a result.
    fn shared(&self) -> bool {
        false
    }
    /// The hardware it runs on.
    fn runs_on(&self) -> ZoneKind {
        ZoneKind::Gpu
    }
    /// Whether it reads input `input` stored as `form`.
    fn accepts(&self, input: usize, form: &dyn tessera_codegen::form::Load) -> bool {
        let _ = input;
        !form.narrow()
    }
    /// Whether it writes its output stored as `form`.
    fn emits(&self, form: &dyn tessera_codegen::form::Load) -> bool {
        !form.narrow()
    }
    /// Whether it writes output `output` as `form`.
    fn emits_at(&self, output: usize, form: &dyn tessera_codegen::form::Load) -> bool {
        match output {
            0 => self.emits(form),
            _ => !form.narrow(),
        }
    }
    /// Its needs from a thread group. Zero needs nothing.
    fn needs(&self) -> Needs {
        Needs::default()
    }
    /// Set when one persistent grid runs the step.
    fn resident(&self) -> Option<Resident> {
        None
    }
    /// The runner's copy list, when the step copies host bytes.
    fn staged(&self) -> Option<u32> {
        None
    }
    /// The twin that stores state this kernel leaves unchanged.
    fn commit(&self) -> Option<KernelRef> {
        None
    }
    /// Whether peeking leaves kept state untouched.
    fn no_spare(&self) -> bool {
        false
    }
    /// Whether its fixed text opens with `TESSERA_PDL_WAIT`.
    fn pdl(&self) -> bool {
        false
    }
    /// Whether this MoE router runs on the side lane.
    fn side_route(&self) -> bool {
        false
    }
    /// Row-stripping metadata when this kernel is row-independent.
    fn row_plan(&self) -> Option<RowPlan> {
        None
    }
    /// Rebuilds this kernel for `rows` rows, returning packed output lengths.
    fn slice_rows(&self, rows: usize) -> Option<(KernelRef, Vec<usize>)> {
        let _ = rows;
        None
    }
}

/// Row-stripping metadata for a row-independent kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowPlan {
    /// Outer row count (`0` means flexible: adopts region row count).
    pub rows: usize,
    /// Required alignment of strip row count.
    pub align: usize,
    /// Minimum strip row count preserving dispatch tier.
    pub min_rows: usize,
    /// Bitmask of `reads[i]` sliced linearly across rows.
    pub row_reads: u16,
    /// Bitmask of `reads[i]` with non-linear packed layout (must stay internal).
    pub packed_reads: u16,
    /// Bitmask of outputs (`0` = `write`, `1+j` = `also[j]`) with packed layout.
    pub packed_writes: u16,
    /// Bitmask of `reads[i]` using evict-first loads, zero-charged as a heuristic.
    pub stream_reads: u16,
    /// Bitmask of outputs using evict-first stores, zero-charged as a heuristic.
    pub stream_writes: u16,
}

/// Chooses an aligned strip row count fitting `budget_bytes`.
pub(crate) fn pick_strip_rows(
    rows: usize,
    start_align: usize,
    tail_align: usize,
    min_rows: usize,
    budget_bytes: usize,
    peak_at: impl Fn(usize) -> Option<usize>,
) -> Option<usize> {
    if rows == 0
        || start_align == 0
        || tail_align == 0
        || min_rows == 0
        || !start_align.is_multiple_of(tail_align)
        || peak_at(rows).is_none_or(|p| p <= budget_bytes)
    {
        return None;
    }
    let lo = min_rows.next_multiple_of(start_align);
    if lo == 0 || lo >= rows {
        return None;
    }
    let fits = |s: usize| -> bool {
        let rem = rows % s;
        if rem != 0 && (rem < min_rows || !rem.is_multiple_of(tail_align)) {
            return false;
        }
        peak_at(s).is_some_and(|p| p <= budget_bytes)
            && (rem == 0 || peak_at(rem).is_some_and(|p| p <= budget_bytes))
    };
    // Prefer the largest exact divisor of `rows` fitting `budget_bytes`.
    for k in 2..=rows / lo {
        if rows.is_multiple_of(k) {
            let s = rows / k;
            if s >= lo && s.is_multiple_of(start_align) && fits(s) {
                return (s < rows).then_some(s);
            }
        }
    }
    let mut s = ((rows - min_rows) / start_align) * start_align;
    while s >= lo {
        if fits(s) {
            return (s < rows).then_some(s);
        }
        s = s.saturating_sub(start_align);
    }
    None
}

/// A ragged kernel's treatment of its kept state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keeping {
    /// Stores the state after its last row.
    Stores,
    /// Leaves the state unchanged and stores to a spare.
    Peeks,
    /// Replays the first `COMMIT` rows, then stores.
    Commits,
}

/// Sized when a launch leaves recurrent state unchanged.
pub const PEEK: DimName = DimName::named("Peek");

/// Rows a commit replays, bound at launch.
pub const COMMIT: DimName = DimName::named("Commit");

impl Keeping {
    /// The rows to scan, out of a launch's `rows`.
    pub fn rows(self, rows: Extent) -> Extent {
        match self {
            Keeping::Commits => Extent::Dim {
                name: COMMIT,
                mul: 1,
                add: 0,
                most: rows.most(),
            },
            _ => rows,
        }
    }

    /// Where a scan stores: its state, or the spare.
    pub fn keep(self, step: &Step) -> Arg {
        match self {
            Keeping::Peeks => step.out_at(1),
            _ => step.read(step.reads.len() - 1),
        }
    }

    /// The committing twin `make` builds, for a peeking kernel.
    pub fn twin<K: Kernel + 'static>(self, make: impl FnOnce(Keeping) -> K) -> Option<KernelRef> {
        (self == Keeping::Peeks).then(|| KernelRef::new(make(Keeping::Commits)))
    }
}

/// A persistent grid. Buffers become table items, u32s values.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Resident {
    pub threads: u32,
    /// Bytes of dynamic shared memory per block.
    pub shared: u32,
    /// Bytes of scratch the grid adds as its last item.
    pub scratch: usize,
    pub lanes: Vec<Collective>,
}

/// One collective lane's operation and element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Collective {
    Sum,
    SumBf16,
}

/// How a crossing step's bytes go round the ranks' ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ring {
    /// Round twice: a sum every rank keeps.
    Full,
    /// Round once: a scatter or a gather.
    Half,
}

/// A crossing step's ring and the elements it moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crossing {
    pub ring: Ring,
    pub len: usize,
}

/// A kernel's needs from the device to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Needs {
    /// Exactly this many lanes together, or zero for any.
    pub lanes: usize,
    pub group_bytes: usize,
    /// Dynamic shared memory opted in per block.
    pub dynamic_shared: usize,
    pub group_threads: usize,
    /// Hand-written text, for a backend with a compiler.
    pub compiler: bool,
    /// Platform backends the hand-written text leaves out.
    pub lacks: &'static [Backend],
    /// Tiles on a matrix unit.
    pub tile: bool,
    /// fp16 tiles with f32 sums.
    pub fp16_tile: bool,
    /// bf16 tiles with f32 sums.
    pub bf16_tile: bool,
    /// Block-scaled mxfp8 tiles with f32 sums.
    pub mxfp8_tile: bool,
    /// Metal MSL 3.1 bfloat matrix tiles.
    pub msl_bfloat: bool,
    /// Metal MSL 4.0 tensor ops on matrix units.
    pub tensor_ops: bool,
}

impl Default for Needs {
    fn default() -> Self {
        Self::NONE
    }
}

impl Needs {
    /// Nothing asked of the device.
    pub const NONE: Self = Needs {
        lanes: 0,
        group_bytes: 0,
        dynamic_shared: 0,
        group_threads: 0,
        compiler: false,
        lacks: &[],
        tile: false,
        fp16_tile: false,
        bf16_tile: false,
        mxfp8_tile: false,
        msl_bfloat: false,
        tensor_ops: false,
    };

    /// Hand-written Metal text in 32-lane SIMD groups.
    pub fn metal(group_threads: usize, group_bytes: usize) -> Self {
        Needs {
            lanes: 32,
            group_bytes,
            group_threads,
            compiler: true,
            lacks: Backend::Metal.others(),
            ..Needs::default()
        }
    }

    /// SIMD groups of `lanes`, in groups of 256 threads.
    pub fn lanes(lanes: usize) -> Self {
        Needs {
            lanes,
            group_threads: 256,
            ..Needs::default()
        }
    }

    /// Hand-written kernels ask for a compiler, nothing else.
    pub fn text() -> Self {
        Needs {
            compiler: true,
            ..Needs::default()
        }
    }

    pub fn fits(&self, platform: &LowerPlatform) -> bool {
        let limits = &platform.limits;
        let max_dyn = limits.dynamic_group_bytes.max(limits.group_bytes);
        (self.lanes == 0 || self.lanes == limits.lanes)
            && self.group_bytes <= limits.group_bytes
            && (self.dynamic_shared == 0 || self.dynamic_shared <= max_dyn)
            && self.group_threads <= limits.group_threads
            && (!self.compiler || limits.compiler)
            && !Backend::named(&platform.backend).is_some_and(|b| self.lacks.contains(&b))
            && (!self.tile || platform.tile().is_some())
            && (!self.fp16_tile || platform.fp16_tile().is_some())
            && (!self.bf16_tile || platform.bf16_tile().is_some())
            && (!self.mxfp8_tile || platform.mxfp8_tile().is_some())
            && (!self.msl_bfloat || limits.msl_bfloat)
            && (!self.tensor_ops || limits.tensor_ops)
    }

    /// First unmet hardware requirement for `platform`, if any.
    pub fn mismatch(&self, platform: &LowerPlatform) -> Option<String> {
        let limits = &platform.limits;
        if let Some(b) = Backend::named(&platform.backend)
            && self.lacks.contains(&b)
        {
            return Some(format!("backend {} not supported", platform.backend));
        }
        if self.compiler && !limits.compiler {
            return Some("requires kernel compiler".into());
        }
        if self.msl_bfloat && !limits.msl_bfloat {
            return Some("requires MSL 3.1 bfloat tiles".into());
        }
        if self.tensor_ops && !limits.tensor_ops {
            return Some("requires MSL 4.0 tensor ops".into());
        }
        if self.mxfp8_tile && platform.mxfp8_tile().is_none() {
            return Some("requires mxfp8 tensor tiles".into());
        }
        if self.bf16_tile && platform.bf16_tile().is_none() {
            return Some("requires bf16 tensor tiles".into());
        }
        if self.fp16_tile && platform.fp16_tile().is_none() {
            return Some("requires fp16 tensor tiles".into());
        }
        if self.tile && platform.tile().is_none() {
            return Some("requires matrix tiles".into());
        }
        if self.lanes != 0 && self.lanes != limits.lanes {
            return Some(format!(
                "requires {} lanes, device has {}",
                self.lanes, limits.lanes
            ));
        }
        if self.group_bytes > limits.group_bytes {
            return Some(format!(
                "shared memory {} B exceeds {} B limit",
                self.group_bytes, limits.group_bytes
            ));
        }
        let max_dyn = limits.dynamic_group_bytes.max(limits.group_bytes);
        if self.dynamic_shared > max_dyn {
            return Some(format!(
                "dynamic shared {} B exceeds {} B limit",
                self.dynamic_shared, max_dyn
            ));
        }
        if self.group_threads > limits.group_threads {
            return Some(format!(
                "group threads {} exceeds {} limit",
                self.group_threads, limits.group_threads
            ));
        }
        None
    }
}

struct CachedKernel {
    type_id: TypeId,
    kernel: Box<dyn Kernel>,
    entry: OnceLock<Arc<str>>,
    identity: OnceLock<(Arc<str>, u64, bool)>,
}

/// A kernel a plan can hold, share and compare.
#[derive(Clone)]
pub struct KernelRef(Arc<CachedKernel>);

impl KernelRef {
    pub fn new<K: Kernel + 'static>(kernel: K) -> Self {
        Self(Arc::new(CachedKernel {
            type_id: TypeId::of::<K>(),
            kernel: Box::new(kernel),
            entry: OnceLock::new(),
            identity: OnceLock::new(),
        }))
    }

    /// Cached `(entry, source_hash, is_generated)` for this kernel.
    pub fn identity_info(&self) -> (Arc<str>, u64, bool) {
        self.0
            .identity
            .get_or_init(|| kernel_identity_for(self.0.type_id, &*self.0.kernel))
            .clone()
    }

    /// Cached entry and source hash for this kernel.
    pub fn identity(&self) -> (Arc<str>, u64) {
        let (entry, hash, _) = self.identity_info();
        (entry, hash)
    }

    /// Cached entry symbol name without hashing generated source.
    pub fn entry(&self) -> Arc<str> {
        if let Some((entry, _, _)) = self.0.identity.get() {
            return Arc::clone(entry);
        }
        if self.0.kernel.source_key().is_some() {
            return self.identity_info().0;
        }
        self.0
            .entry
            .get_or_init(|| kernel_entry(&*self.0.kernel))
            .clone()
    }
}

impl Deref for KernelRef {
    type Target = dyn Kernel;

    fn deref(&self) -> &Self::Target {
        &*self.0.kernel
    }
}

impl fmt::Debug for KernelRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&*self.0.kernel, f)
    }
}

/// Equal when they print the same: name and every size.
impl PartialEq for KernelRef {
    fn eq(&self, other: &Self) -> bool {
        format!("{self:?}") == format!("{other:?}")
    }
}

type FixedKey = (usize, usize, [(usize, usize); Backend::ALL.len()]);
type FixedIds = HashMap<FixedKey, (Arc<str>, u64)>;
type MadeIds = HashMap<(TypeId, SourceKey), (Arc<str>, u64, bool)>;

/// Cached `(entry, source_hash)` for `k`, distinguishing variants and sources.
pub fn kernel_identity(k: &dyn Kernel) -> (Arc<str>, u64) {
    let (entry, hash, _) = kernel_identity_uncached(k);
    (entry, hash)
}

fn kernel_identity_for(type_id: TypeId, k: &dyn Kernel) -> (Arc<str>, u64, bool) {
    static MADE_IDS: OnceLock<RwLock<MadeIds>> = OnceLock::new();
    if let Some(sk) = k.source_key() {
        let key = (type_id, sk);
        let cache = MADE_IDS.get_or_init(RwLock::default);
        if let Some(id) = cache.read().expect("made ids").get(&key) {
            return id.clone();
        }
        let id = kernel_identity_uncached(k);
        cache.write().expect("made ids").insert(key, id.clone());
        return id;
    }
    kernel_identity_uncached(k)
}

fn kernel_identity_uncached(k: &dyn Kernel) -> (Arc<str>, u64, bool) {
    static FIXED_IDS: OnceLock<RwLock<FixedIds>> = OnceLock::new();
    let source = k.source();
    match &source {
        Source::Fixed { text, entry } => {
            let fk = (
                entry.as_ptr() as usize,
                entry.len(),
                text.0.map(|s| (s.as_ptr() as usize, s.len())),
            );
            let cache = FIXED_IDS.get_or_init(RwLock::default);
            if let Some((e, h)) = cache.read().expect("kernel ids").get(&fk) {
                return (Arc::clone(e), *h, false);
            }
            let id: (Arc<str>, u64) = (Arc::from(*entry), source.hash());
            cache.write().expect("kernel ids").insert(fk, id.clone());
            (id.0, id.1, false)
        }
        Source::Made(body) => (Arc::from(body.entry.as_str()), source.hash(), true),
    }
}

/// Entry symbol name for `k` without hashing generated source.
fn kernel_entry(k: &dyn Kernel) -> Arc<str> {
    match k.source() {
        Source::Fixed { entry, .. } => Arc::from(entry),
        Source::Made(body) => Arc::from(body.entry),
    }
}
