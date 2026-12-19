//! A Hugging Face model directory: graph, weights, tokenizer, chat config.

pub mod arch;
pub mod family;
pub mod names;
#[cfg(test)]
mod names_test;
mod overlay;
#[cfg(test)]
mod overrides_test;
pub mod parts;
pub mod repack;
#[cfg(test)]
mod repack_test;
pub mod rope;
pub mod stream;
#[cfg(test)]
mod stream_test;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use arch::architectures;
pub use overlay::{apply_overlays, overlays_touch_embed};
pub use repack::{prepare_bundle, repack_head, repack_hidden};
pub use stream::{Loaded, Pager, streamed};
pub use tessera_overlay::{LoraSpec, OverlayConfig};

use names::Rule;
use serde::Deserialize;
use std::error::Error;
use std::path::{Path, PathBuf};
use tessera_checkpoint::{Offer, Stored};
use tessera_engine::decoder::Config;
use tessera_engine::form::{F32_FORM, Load, named};
use tessera_engine::hf::MODEL_TYPE;
use tessera_engine::keys::{At, Keys, Offered};
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::wasm::Module;
use tessera_engine::{DimName, Graph, Pins, PleConfig, Steps, Weight, WeightShare};
use tessera_tokenize::hf::Hf;

/// One id or a list, the `generation_config.json` shape.
#[derive(Deserialize)]
#[serde(untagged)]
enum Ids {
    One(u32),
    Many(Vec<u32>),
}

#[derive(Deserialize)]
struct Generation {
    eos_token_id: Option<Ids>,
}

type Failure = Box<dyn Error + Send + Sync>;

/// Weights read one at a time as they load.
pub trait Stream: Send + Sync {
    /// Each weight in graph order, cut to `shares` where possible.
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
    ) -> Result<(), Failure>;

    /// The integer tensor `name`, read whole.
    fn i64s(&self, name: &str) -> Result<Vec<i64>, Failure> {
        Err(format!("{name}: integer tensors need an open release").into())
    }

    /// Underlying checkpoint offer, when streamed from one.
    fn offer(&self) -> Option<&dyn Offer> {
        None
    }
    /// Graph weights decoded from quantized slices.
    fn decoded_float(&self) -> Vec<bool> {
        Vec::new()
    }
}

/// A model's weights: held, or read as they load.
pub enum Weights {
    Held(Vec<Weight>),
    Streamed(Box<dyn Stream>),
}

impl Weights {
    /// Underlying stream when weights are not held in memory.
    pub fn stream_ref(&self) -> Option<&dyn Stream> {
        match self {
            Weights::Streamed(stream) => Some(stream.as_ref()),
            Weights::Held(_) => None,
        }
    }

    /// Underlying checkpoint offer, when streamed from one.
    pub fn offer(&self) -> Option<&dyn Offer> {
        match self {
            Weights::Held(_) => None,
            Weights::Streamed(s) => s.offer(),
        }
    }
    /// Each weight in graph order, one held at a time.
    pub fn each<E: Into<Box<dyn Error + Send + Sync>>>(
        &self,
        take: impl FnMut(u32, &Weight) -> Result<(), E>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.each_share(|_| None, take)
    }

    /// As `each`. Streams read only the kept share slice.
    pub fn each_share<E: Into<Box<dyn Error + Send + Sync>>>(
        &self,
        shares: impl Fn(u32) -> Option<WeightShare>,
        mut take: impl FnMut(u32, &Weight) -> Result<(), E>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let res = match self {
            Weights::Held(all) => all
                .iter()
                .enumerate()
                .try_for_each(|(at, w)| take(at as u32, w).map_err(Into::into)),
            Weights::Streamed(stream) => {
                stream.stream(&shares, &mut |at, w| take(at, &w).map_err(Into::into))
            }
        };
        tessera_checkpoint::trim_read_buffers();
        tessera_engine::trim_heap();
        res
    }

    /// As `each_share`, as a step that counts `count` weights.
    pub fn each_counted<E: Into<Box<dyn Error + Send + Sync>>>(
        &self,
        progress: &Progress,
        count: u32,
        shares: impl Fn(u32) -> Option<WeightShare>,
        mut take: impl FnMut(u32, &Weight) -> Result<(), E>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let step = progress.step("weights", Unit::Items, Some(count.into()));
        // Sizing runners only count bytes, so skip the reads.
        if tessera_engine::sizer::counting() {
            step.finish();
            return Ok(());
        }
        let read = std::sync::Arc::new(step.progress().step("read", Unit::Bytes, None));
        let _track = tessera_engine::progress::track_reads(read.clone());
        self.each_share(shares, |at, w| {
            take(at, w)?;
            step.add(1);
            Ok::<_, E>(())
        })?;
        read.done();
        step.finish();
        Ok(())
    }
}

/// Vision tower descriptor paired with a multimodal decoder bundle.
#[derive(Clone, Debug)]
pub struct DecoderVision {
    pub kind: &'static str,
    pub dir: std::path::PathBuf,
    pub vision_path: Option<std::path::PathBuf>,
    pub manifest: Option<String>,
    pub json: String,
    pub pos_grid: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub image_token: u32,
    pub max_merged: usize,
    /// Image canvas `[height, width]` bound, when the codec needs one.
    pub max_hw: Option<[usize; 2]>,
}

/// Vision tower graph, weights, pins, and optional newline.
pub struct LoadedVision {
    pub graph: Graph,
    pub weights: Vec<Weight>,
    pub pins: Pins,
    pub newline: Option<Vec<f32>>,
    pub pos_embed: Option<Vec<f32>>,
}

/// A multimodal vision tower weight loader.
pub type VisionLoader = fn(&DecoderVision) -> Result<LoadedVision, Failure>;

tessera_frontend_registry::registry! {
    /// Every vision tower loader linked into this binary, by kind.
    pub static VISION_LOADERS: ByName<VisionLoader>;
}

/// Registers a vision tower weight loader by kind name.
#[macro_export]
macro_rules! vision {
    ($kind:literal, $load:expr $(,)?) => {
        $crate::arch::register! {
            [$crate::VISION_LOADERS]: ByName<$crate::VisionLoader>,
            $kind => $load
        }
    };
}

/// Loads vision tower weights from a `DecoderVision` descriptor.
pub fn load_vision(vis: &DecoderVision) -> Result<LoadedVision, Failure> {
    let load = tessera_frontend_registry::find(&VISION_LOADERS, vis.kind)
        .ok_or_else(|| format!("unknown vision kind `{}`", vis.kind))?;
    load(vis)
}

/// Audio encoder descriptor paired with a speech-to-text decoder bundle.
#[derive(Clone, Debug)]
pub struct DecoderAudio {
    pub kind: &'static str,
    pub dir: std::path::PathBuf,
    pub manifest: Option<String>,
    pub json: String,
    pub audio_token: u32,
    pub d_model: usize,
    pub n_window: usize,
    pub n_window_infer: usize,
    pub max_frames: usize,
}

/// Audio encoder stage(s) and optional host tensors.
pub struct LoadedAudio {
    pub stages: Vec<LoadedVision>,
    pub tensors: Vec<(String, Vec<f32>)>,
}

/// An audio encoder weight loader.
pub type AudioLoader = fn(&DecoderAudio) -> Result<LoadedAudio, Failure>;

tessera_frontend_registry::registry! {
    /// Every audio encoder loader linked into this binary, by kind.
    pub static AUDIO_LOADERS: ByName<AudioLoader>;
}

/// Registers an audio encoder weight loader by kind name.
#[macro_export]
macro_rules! audio {
    ($kind:literal, $load:expr $(,)?) => {
        $crate::arch::register! {
            [$crate::AUDIO_LOADERS]: ByName<$crate::AudioLoader>,
            $kind => $load
        }
    };
}

/// Loads audio encoder weights from a `DecoderAudio` descriptor.
pub fn load_audio(aud: &DecoderAudio) -> Result<LoadedAudio, Failure> {
    let load = tessera_frontend_registry::find(&AUDIO_LOADERS, aud.kind)
        .ok_or_else(|| format!("unknown audio kind `{}`", aud.kind))?;
    load(aud)
}

pub struct Bundle {
    pub graph: Graph,
    pub weights: Weights,
    /// Forms packed in the file, when any are.
    pub pins: Option<Pins>,
    pub tokenizer: Hf,
    pub chat: Option<ChatConfig>,
    /// Ids that end an answer.
    pub stop: Vec<u32>,
    /// Model `config.json` with recipe overrides applied.
    pub config: Option<String>,
    /// Host PLE table config, when needed.
    pub ple: Option<PleConfig>,
    /// Loaded vision tower for multimodal chat models.
    pub vision: Option<DecoderVision>,
    /// Loaded audio encoder for speech-to-text models.
    pub audio: Option<DecoderAudio>,
}

/// `tokenizer_config.json` text and its folder.
pub struct ChatConfig {
    pub dir: PathBuf,
    pub text: String,
}

/// Config values a recipe sets, by the file they override.
#[derive(Clone, Debug, Default)]
pub struct Overrides {
    files: serde_json::Map<String, serde_json::Value>,
    trust_template: bool,
    device_embed: bool,
    tree_verify: bool,
    vision_path: Option<PathBuf>,
    target_vocab: Option<PathBuf>,
    dense_overlay: Option<PathBuf>,
    embed_shape: Option<arch::Shape>,
    draft_head: Option<String>,
}

impl Overrides {
    pub fn new(files: serde_json::Map<String, serde_json::Value>) -> Self {
        Self {
            files,
            ..Self::default()
        }
    }

    /// Allows an unverified GGUF chat template to load.
    pub fn trust_template(&mut self) {
        self.trust_template = true;
    }

    /// Keeps untied token embeddings on device.
    pub fn device_embed(&mut self) {
        self.device_embed = true;
    }

    /// Enables tree-mask verification entries on supported target graphs.
    pub fn enable_tree_verify(&mut self) {
        self.tree_verify = true;
    }

    /// Sets an explicit sidecar vision checkpoint path override.
    pub fn set_vision_path(&mut self, path: PathBuf) {
        self.vision_path = Some(path);
    }

    /// Launch sizes for an embedding model, over the arch's own.
    pub fn set_embed_shape(&mut self, shape: arch::Shape) {
        self.embed_shape = Some(shape);
    }

    pub fn embed_shape(&self) -> Option<arch::Shape> {
        self.embed_shape
    }

    /// Explicit sidecar vision checkpoint path, when set.
    pub fn vision_path(&self) -> Option<&Path> {
        self.vision_path.as_deref()
    }

    /// Sets an explicit target vocabulary shard override path.
    pub fn set_target_vocab(&mut self, path: PathBuf) {
        self.target_vocab = Some(path);
    }

    /// Explicit target vocabulary shard override path, when set.
    pub fn target_vocab(&self) -> Option<&Path> {
        self.target_vocab.as_deref()
    }

    /// Sets an external exlr8 dense overlay directory path.
    pub fn set_dense_overlay(&mut self, path: PathBuf) {
        self.dense_overlay = Some(path);
    }

    /// External exlr8 dense overlay directory path, when set.
    pub fn dense_overlay(&self) -> Option<&Path> {
        self.dense_overlay.as_deref()
    }

    /// Sets an explicit draft output head form override.
    pub fn set_draft_head(&mut self, form: String) {
        self.draft_head = Some(form);
    }

    /// Explicit draft output head form override, when set.
    pub fn draft_head(&self) -> Option<&str> {
        self.draft_head.as_deref()
    }

    pub fn trusts_template(&self) -> bool {
        self.trust_template
    }

    pub fn uses_device_embed(&self) -> bool {
        self.device_embed
    }

    pub fn uses_tree_verify(&self) -> bool {
        self.tree_verify
    }

    /// Overridden chat template from `tokenizer_config.json`, if set.
    pub fn chat_template(&self) -> Option<&str> {
        let cfg = self.files.get("tokenizer_config.json")?;
        cfg.get("chat_template")?.as_str()
    }

    /// Sets `key` in `file`'s table, over any value there.
    pub fn set(&mut self, file: &str, key: &str, value: serde_json::Value) {
        let table = self
            .files
            .entry(file)
            .or_insert_with(|| serde_json::json!({}));
        if let Some(table) = table.as_object_mut() {
            table.insert(key.into(), value);
        }
    }

    /// The tables for files in `folder`, keyed from inside it.
    pub fn under(&self, folder: &str) -> Self {
        let prefix = format!("{folder}/");
        let keep = |(k, t): (&String, &serde_json::Value)| {
            k.strip_prefix(&prefix).map(|s| (s.into(), t.clone()))
        };
        Self {
            files: self.files.iter().filter_map(keep).collect(),
            ..self.clone()
        }
    }

    /// The config `build` reads: the recipe's `key` table, then `path`.
    pub fn read<T>(
        &self,
        key: &str,
        path: Option<&Path>,
        build: impl FnOnce(&mut Keys) -> T,
    ) -> Result<T, Box<dyn Error + Send + Sync>> {
        let mut offers = Vec::new();
        if let Some(table) = self.files.get(key) {
            let (name, root) = (format!("recipe [config.\"{key}\"]"), table.clone());
            offers.push(Offered { name, root });
        }
        if let Some(path) = path {
            match std::fs::read_to_string(path) {
                Ok(text) => offers.push(Offered::parse(&path.display().to_string(), &text)?),
                // The recipe table alone can carry the config.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound && !offers.is_empty() => {}
                Err(e) => return Err(read_error(key, path, &e).into()),
            }
        }
        let mut keys = Keys::new(&offers);
        let config = build(&mut keys);
        keys.finish()?;
        Ok(config)
    }

    /// The config `build` reads from `dir/config.json` or `params.json`.
    pub fn config<T>(
        &self,
        dir: &Path,
        build: impl FnOnce(&mut Keys) -> T,
    ) -> Result<T, Box<dyn Error + Send + Sync>> {
        let (key, path) = arch::config_file(dir);
        self.read(key, Some(&path), build)
    }

    /// Optional JSON object with recipe values applied.
    pub fn object(&self, key: &str, path: &Path) -> Result<Option<serde_json::Value>, Failure> {
        let over = self.files.get(key);
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(over.cloned()),
            Err(e) => return Err(e.into()),
        };
        let object: serde_json::Map<_, _> = serde_json::from_str(&text)?;
        let mut base = object.into();
        if let Some(over) = over {
            overlay(&mut base, over);
        }
        Ok(Some(base))
    }

    /// `path`'s JSON with the recipe's `key` table overlaid on top.
    pub fn merged(&self, key: &str, path: &Path) -> Result<String, Box<dyn Error + Send + Sync>> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            // The recipe table alone can carry the config.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && self.files.contains_key(key) => {
                "{}".into()
            }
            Err(e) => return Err(read_error(key, path, &e).into()),
        };
        let Some(over) = self.files.get(key) else {
            return Ok(text);
        };
        let mut base: serde_json::Value = serde_json::from_str(&text)?;
        overlay(&mut base, over);
        Ok(serde_json::to_string(&base)?)
    }
}

/// Why `path` could not be read, with the fix.
fn read_error(key: &str, path: &Path, error: &std::io::Error) -> String {
    if error.kind() == std::io::ErrorKind::NotFound {
        return format!(
            "{} is missing: write it or set the recipe [config.\"{key}\"] table",
            path.display()
        );
    }
    format!("{}: {error}", path.display())
}

/// Overlays JSON object keys from `over` onto `base`.
fn overlay(base: &mut serde_json::Value, over: &serde_json::Value) {
    if let (serde_json::Value::Object(dst), serde_json::Value::Object(src)) = (&mut *base, over) {
        for (k, v) in src {
            match dst.get_mut(k) {
                Some(existing) => overlay(existing, v),
                None => {
                    dst.insert(k.clone(), v.clone());
                }
            }
        }
    } else {
        *base = over.clone();
    }
}

/// The weights and their forms, in `offer`'s layout.
pub fn pull(
    graph: &Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[&[Rule]],
) -> Result<(Vec<Weight>, Pins), Box<dyn Error + Send + Sync>> {
    pull_shared(graph, offer, layers, rules, &|_| None)
}

/// Reads one claimed weight from `offer`.
fn load_claim(
    graph: &Graph,
    offer: &dyn Offer,
    by_name: &std::collections::HashMap<&str, &tessera_checkpoint::Slice>,
    c: &names::Claim,
    at: usize,
    share: Option<WeightShare>,
) -> Result<Loaded, Failure> {
    let slice = by_name[c.name.as_str()];
    let w = &graph.weights[at];
    let axis = |e: &tessera_engine::DimExpr| e.value(&graph.dims, &|_| None).map(|n| n as usize);
    let shape: Option<Vec<usize>> = w.ty.shape.0.iter().map(axis).collect();
    let form = form(slice.stored, !c.parts.is_empty())?;
    let packed = matches!(slice.stored, Stored::Form(src) if src.name() != "f32");
    let same_shape = shape.as_deref().is_none_or(|d| slice.shape == d);
    let same_axis0 = shape
        .as_deref()
        .is_none_or(|d| !d.is_empty() && slice.shape.first() == d.first());
    let data = match (packed, c.rows) {
        _ if !c.parts.is_empty() => {
            parts::stacked_raw(offer, by_name, slice.stored, form, &c.parts, shape, share)?
        }
        (true, Some((base, len))) => {
            let rows = match share {
                Some(s) if s.axis == 0 && s.outer.is_none() => (base + s.first, s.count),
                _ => (base, len),
            };
            Weight::Packed(form, offer.packed_rows(&c.name, rows)?)
        }
        (true, None) => match (share, offer.filed(&c.name)) {
            (Some(s), Some(file))
                if s.axis == 0
                    && s.outer.is_none()
                    && same_axis0
                    && matches!(slice.stored, Stored::Form(src) if matches!(src.name(), "bf16" | "f16")) =>
            {
                match offer.packed_rows(&c.name, (s.first, s.count)) {
                    Ok(bytes) => Weight::Packed(form, bytes),
                    Err(tessera_checkpoint::Error::DType(_)) => Weight::Filed(form, file),
                    Err(e) => return Err(e.into()),
                }
            }
            (Some(s), None) if same_shape || (s.axis == 0 && s.outer.is_none() && same_axis0) => {
                Weight::Packed(
                    form,
                    match s.outer {
                        Some(outer) => {
                            offer.packed_axes(&c.name, outer, (s.axis, s.first, s.count))?
                        }
                        None => offer.packed_axis(&c.name, s.axis, (s.first, s.count))?,
                    },
                )
            }
            (_, Some(file)) => Weight::Filed(form, file),
            (_, None) => Weight::Packed(form, offer.packed(&c.name)?),
        },
        (false, _) => parts::floats_raw(offer, slice, c.rows, shape, share, same_axis0)?,
    };
    Ok(Loaded(data))
}

/// Runs `f` over `0..count`, fanning out past `min`.
pub(crate) fn parallel_map<T: Send, E: Send>(
    count: usize,
    min: usize,
    f: impl Fn(usize) -> Result<T, E> + Sync,
) -> Result<Vec<T>, E> {
    let threads = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .clamp(1, 8)
        .min(count);
    if threads <= 1 || count < min {
        return (0..count).map(f).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<_> = (0..count).map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                while let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                    && at < count
                {
                    *slots[at].lock().expect("slot") = Some(f(at));
                }
            });
        }
    });
    slots
        .into_iter()
        .map(|s| s.into_inner().expect("slot").expect("filled"))
        .collect()
}

/// Send-safe variant of `pull` for concurrent multi-graph loading.
pub fn pull_raw(
    graph: &Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[&[Rule]],
    shares: &dyn Fn(u32) -> Option<WeightShare>,
) -> Result<(Vec<Loaded>, Pins), Failure> {
    if tessera_engine::sizer::counting() {
        return Ok((Vec::new(), pins(graph, offer, layers, rules)?));
    }
    let slices = offer.slices();
    let claims = names::resolve_offer(graph, offer, &slices, rules)?;
    let by_name: std::collections::HashMap<_, _> =
        slices.iter().map(|s| (s.name.as_str(), s)).collect();
    let wanted: Vec<_> = (0..claims.len()).map(|i| shares(i as u32)).collect();
    let loaded = parallel_map(claims.len(), 8, |at| {
        load_claim(graph, offer, &by_name, &claims[at], at, wanted[at])
    })?;
    let forms: Vec<_> = loaded.iter().map(Loaded::form).collect();
    let pins = attach_mixed(names::pins(graph, &forms, layers), graph, offer, &claims);
    Ok((loaded, pins))
}

/// As `pull`, reading only each rank's slice when `shares` says.
pub fn pull_shared(
    graph: &Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[&[Rule]],
    shares: &dyn Fn(u32) -> Option<WeightShare>,
) -> Result<(Vec<Weight>, Pins), Box<dyn Error + Send + Sync>> {
    let (loaded, pins) = pull_raw(graph, offer, layers, rules, shares)?;
    let weights = loaded.into_iter().map(Loaded::into_weight).collect();
    Ok((weights, pins))
}

/// The forms `offer` stores. No weight bytes are read.
pub fn pins(
    graph: &Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[&[Rule]],
) -> Result<Pins, Box<dyn Error + Send + Sync>> {
    let slices = offer.slices();
    let claims = names::resolve_offer(graph, offer, &slices, rules)?;
    let by_name: std::collections::HashMap<&str, &tessera_checkpoint::Slice> =
        slices.iter().map(|s| (s.name.as_str(), s)).collect();
    let mut forms: Vec<&'static dyn Load> = Vec::with_capacity(claims.len());
    for c in &claims {
        let slice = by_name[c.name.as_str()];
        forms.push(form(slice.stored, !c.parts.is_empty())?);
    }
    Ok(attach_mixed(
        names::pins(graph, &forms, layers),
        graph,
        offer,
        &claims,
    ))
}

pub(crate) fn attach_mixed(
    mut pins: Pins,
    graph: &Graph,
    offer: &dyn Offer,
    claims: &[names::Claim],
) -> Pins {
    for (at, c) in claims.iter().enumerate() {
        let key = || tessera_engine::PathSeg::dotted(&graph.weights[at].path);
        if let Some(v) = offer.input_scale(&c.name) {
            std::sync::Arc::make_mut(&mut pins.input_scales).insert(key(), v);
        }
        if let Some(widths) = offer.mixed_widths(&c.name) {
            pins.mixed.insert(key(), widths);
        }
    }
    pins
}

/// A slice's form. A `set` joins many slices.
pub fn form(stored: Stored, set: bool) -> Result<&'static dyn Load, Box<dyn Error + Send + Sync>> {
    match stored {
        Stored::Form(f) if f.name() == "f32" => Ok(F32_FORM),
        // Headerless forms and nvfp4 join a set.
        Stored::Form(f) if set && f.bytes(0) != 0 && f.name() != "nvfp4" => {
            Err(format!("a set of {} matrices, each with a header", f.name()).into())
        }
        Stored::Form(f) => {
            named(f.name()).ok_or_else(|| format!("no loads for {}", f.name()).into())
        }
        _ => Ok(F32_FORM),
    }
}

/// As `each`, with each weight's place in graph order.
pub fn numbered(
    graph: &Graph,
    offer: &dyn Offer,
    rules: &[&[Rule]],
    shares: &dyn Fn(u32) -> Option<WeightShare>,
    take: &mut dyn FnMut(u32, Weight) -> Result<(), Failure>,
) -> Result<(), Failure> {
    let mut at = 0;
    each(graph, offer, rules, shares, |weight, _| {
        at += 1;
        take(at - 1, weight)
    })
}

/// Each weight in graph order, cut to `shares` where possible.
pub fn each(
    graph: &Graph,
    offer: &dyn Offer,
    rules: &[&[Rule]],
    shares: &dyn Fn(u32) -> Option<WeightShare>,
    mut take: impl FnMut(Weight, &'static dyn Load) -> Result<(), Box<dyn Error + Send + Sync>>,
) -> Result<(), Box<dyn Error + Send + Sync>> {
    let slices = offer.slices();
    let claims = names::resolve_offer(graph, offer, &slices, rules)?;
    let by_name: std::collections::HashMap<&str, &tessera_checkpoint::Slice> =
        slices.iter().map(|s| (s.name.as_str(), s)).collect();
    let wanted: Vec<_> = (0..claims.len()).map(|at| shares(at as u32)).collect();
    let workers = offer.max_readers();
    stream::each_parallel(
        claims.len(),
        workers,
        |at| load_claim(graph, offer, &by_name, &claims[at], at, wanted[at]),
        |_, item| {
            let f = item.form();
            take(item.into_weight(), f)
        },
    )
}

/// The architecture and graph sizes `dir/config.json` gives.
pub fn config(
    dir: &Path,
    [slots, context]: [u64; 2],
    overrides: &Overrides,
) -> Result<(String, Config), Box<dyn Error + Send + Sync>> {
    overrides.config(dir, |k| {
        (
            k.read(&At::top(), MODEL_TYPE),
            Config::read(k, slots, context),
        )
    })
}

/// Opens `dir`'s weights through the checkpoint format registry.
pub fn offer(
    dir: &Path,
    manifest: Option<&str>,
) -> Result<Box<dyn Offer>, Box<dyn Error + Send + Sync>> {
    Ok(tessera_checkpoint::open(dir, manifest)?)
}

/// As `offer`, honoring `overrides.target_vocab()` and `overrides.dense_overlay()`.
pub fn offer_for(
    dir: &Path,
    manifest: Option<&str>,
    overrides: &Overrides,
) -> Result<Box<dyn Offer>, Box<dyn Error + Send + Sync>> {
    let base = tessera_exlr8::open_with_vocab(dir, manifest, overrides.target_vocab())?;
    match overrides.dense_overlay() {
        Some(overlay) => Ok(tessera_exlr8::overlay_dense(base, overlay, manifest)?),
        None => Ok(base),
    }
}

/// Reads a model directory: `slots` sequences of `context` rows.
pub fn load(dir: &Path, slots: u64, context: u64) -> Result<Bundle, Box<dyn Error + Send + Sync>> {
    load_named(
        dir,
        [slots, context],
        &[],
        Steps::Plain,
        &Overrides::default(),
        None,
    )
}

/// User rules go last. `manifest` picks exlr8 widths.
pub fn load_named(
    dir: &Path,
    sizes: [u64; 2],
    user: &[Rule],
    steps: Steps,
    overrides: &Overrides,
    manifest: Option<&str>,
) -> Result<Bundle, Box<dyn Error + Send + Sync>> {
    load_tapped(dir, sizes, user, steps, overrides, manifest, &[])
}

/// As `load_named`, with 1-based layer `taps` on stepping.
pub fn load_tapped(
    dir: &Path,
    sizes: [u64; 2],
    user: &[Rule],
    steps: Steps,
    overrides: &Overrides,
    manifest: Option<&str>,
    taps: &[u64],
) -> Result<Bundle, Box<dyn Error + Send + Sync>> {
    if dir.is_file() {
        return arch::open_file(dir, sizes, user, steps, overrides, taps);
    }
    let (json, arch) = arch::read(dir, overrides)?;
    let step = arch
        .step
        .ok_or_else(|| format!("{} has no step graph yet", arch.name))?;
    let ask = arch::Ask {
        user,
        steps,
        manifest,
        taps,
        ..arch::Ask::plain(dir, sizes, overrides, &json)
    };
    let built = step(arch, &ask).map_err(|e| names::context(e, arch.name, None))?;
    let ple = arch.ple.map(|p| p(&ask, &built.1)).transpose()?.flatten();
    let vision = arch.vision.map(|v| v(&ask)).transpose()?.flatten();
    let audio = arch.audio.map(|a| a(&ask)).transpose()?.flatten();
    dressed(dir, built, Some(json), ple, vision, audio, overrides)
}

/// `graph`'s weights streamed from `ask`'s folder, `rules` first.
pub fn held(
    ask: &arch::Ask,
    graph: Graph,
    layers: u64,
    rules: &[Rule],
) -> Result<arch::Built, Box<dyn Error + Send + Sync>> {
    let offer = offer_for(ask.dir, ask.manifest, ask.overrides)?;
    let mut combined = rules.to_vec();
    combined.extend_from_slice(ask.user);
    streamed(graph, offer, layers, combined)
}

/// Builds the weight request used by `load_module`.
pub(crate) fn module_ask<'a>(
    dir: &'a Path,
    sizes: [u64; 2],
    user: &'a [Rule],
    overrides: &'a Overrides,
    json: &'a str,
    manifest: Option<&'a str>,
) -> arch::Ask<'a> {
    arch::Ask {
        user,
        manifest,
        ..arch::Ask::plain(dir, sizes, overrides, json)
    }
}

/// A module's step graph over `dir`'s weights, if built.
pub fn load_module(
    dir: &Path,
    sizes: [u64; 2],
    user: &[Rule],
    overrides: &Overrides,
    manifest: Option<&str>,
    module: &Module,
) -> Result<Option<Bundle>, Box<dyn Error + Send + Sync>> {
    if !module.builds() || dir.is_file() {
        return Ok(None);
    }
    let (key, path) = arch::config_file(dir);
    let json = overrides.merged(key, &path)?;
    let Some(graph) = module.graph(&json, sizes[0], Some(sizes[1]))? else {
        return Ok(None);
    };
    let layers = layer_count(&graph);
    let ask = module_ask(dir, sizes, user, overrides, &json, manifest);
    let built = held(&ask, graph, layers, &[])?;
    dressed(dir, built, Some(json), None, None, None, overrides).map(Some)
}

/// The top of `graph`'s layers dim, or zero without one.
pub(crate) fn layer_count(graph: &Graph) -> u64 {
    let layers = graph.dims.iter().find(|d| d.name == DimName::Layers);
    layers.map_or(0, |d| d.size.max())
}

/// `dir`'s whole-prompt graph, its weights and their forms.
pub fn forward(
    dir: &Path,
    sizes: [u64; 2],
    overrides: &Overrides,
) -> Result<(Graph, Weights, Pins), Failure> {
    let (json, arch) = arch::read(dir, overrides)?;
    let forward = arch
        .forward
        .ok_or_else(|| format!("{} has no forward graph yet", arch.name))?;
    forward(arch, &arch::Ask::plain(dir, sizes, overrides, &json))
}

/// A hidden-state graph and what feeds it.
pub struct Hidden {
    pub graph: Graph,
    pub weights: Weights,
    pub pins: Pins,
    /// The host n-gram table the graph reads, if any.
    pub ple: Option<PleConfig>,
}

/// `dir`'s whole-prompt hidden-state graph.
pub fn hidden(dir: &Path, sizes: [u64; 2], overrides: &Overrides) -> Result<Hidden, Failure> {
    arch::open_hidden(dir, sizes, overrides, None, false)?
        .ok_or_else(|| "model has no hidden-state graph".into())
}

/// `dir`'s ragged hidden-state step graph, when supported.
pub fn hidden_step(
    dir: &Path,
    sizes: [u64; 2],
    overrides: &Overrides,
    manifest: Option<&str>,
) -> Result<Option<Hidden>, Failure> {
    arch::open_hidden(dir, sizes, overrides, manifest, true)
}

/// End ids from `generation_config.json` and its recipe table.
fn generation_stops(dir: &Path, overrides: &Overrides) -> Result<Vec<u32>, Failure> {
    const FILE: &str = "generation_config.json";
    let path = dir.join(FILE);
    if !path.is_file() && !overrides.files.contains_key(FILE) {
        return Ok(Vec::new());
    }
    let text = overrides.merged(FILE, &path)?;
    Ok(
        match serde_json::from_str::<Generation>(&text)?.eos_token_id {
            Some(Ids::One(id)) => vec![id],
            Some(Ids::Many(ids)) => ids,
            None => Vec::new(),
        },
    )
}

/// The graph and weights with `dir`'s tokenizer, template, stops.
fn dressed(
    dir: &Path,
    (graph, weights, pins): arch::Built,
    config: Option<String>,
    ple: Option<PleConfig>,
    vision: Option<DecoderVision>,
    audio: Option<DecoderAudio>,
    overrides: &Overrides,
) -> Result<Bundle, Box<dyn Error + Send + Sync>> {
    let tokenizer = Hf::open_dir(dir)?;
    let tok_path = dir.join("tokenizer_config.json");
    let tekken = dir.join("tekken.json").is_file();
    let tok_cfg = if tok_path.is_file() || overrides.files.contains_key("tokenizer_config.json") {
        overrides.merged("tokenizer_config.json", &tok_path)?
    } else if tekken {
        "{}".into()
    } else {
        overrides.merged("tokenizer_config.json", &tok_path)?
    };
    let chat = ChatConfig {
        dir: dir.to_owned(),
        text: tok_cfg,
    };
    let mut stop = generation_stops(dir, overrides)?;
    // Without `generation_config.json`, stop on the config's end token.
    if stop.is_empty()
        && let Some(id) = tessera_chat::ChatSettings::read(dir, &chat.text)?
            .templated_eos()
            .and_then(|t| tokenizer.id(t))
    {
        stop.push(id);
    }
    if stop.is_empty()
        && tekken
        && let Some(id) = tokenizer.id("</s>")
    {
        stop.push(id);
    }
    Ok(Bundle {
        graph,
        weights,
        pins: Some(pins),
        tokenizer,
        chat: Some(chat),
        stop,
        config,
        ple,
        vision,
        audio,
    })
}
