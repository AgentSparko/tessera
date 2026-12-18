//! Model architectures, one record each, registered in their own files.

use crate::names::Rule;
use crate::parts::{Cut, Part};
use crate::{Overrides, Stream, Weights, numbered, pins};
use std::collections::HashSet;
use std::error::Error;
use std::path::Path;
use tessera_checkpoint::{Offer, Slice};
use tessera_engine::Weight;
use tessera_engine::hf::MODEL_TYPE;
use tessera_engine::{Graph, Pins, PleConfig, Steps};
use tessera_tokenize::hf::Hf;

use tessera_frontend_registry::adopt;
pub use tessera_frontend_registry::scatter;

#[doc(hidden)]
pub use tessera_frontend_registry::register;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// How a `config.json` names an architecture.
pub enum Spot {
    /// Its `model_type`.
    Type(&'static str),
    /// Its `architectures[0]` or `_class_name`.
    Class(&'static str),
    /// A test on the config text, and its subject.
    Probe(&'static str, fn(&str) -> bool),
}

/// The inputs of a graph load.
pub struct Ask<'a> {
    pub dir: &'a Path,
    pub sizes: [u64; 2],
    pub user: &'a [Rule],
    pub steps: Steps,
    pub overrides: &'a Overrides,
    pub manifest: Option<&'a str>,
    /// 1-based layers whose rows the graph also gives.
    pub taps: &'a [u64],
    /// `config.json` with the overrides applied.
    pub json: &'a str,
}

impl<'a> Ask<'a> {
    /// A graph load with no rules, steps, taps or manifest.
    pub fn plain(dir: &'a Path, sizes: [u64; 2], overrides: &'a Overrides, json: &'a str) -> Self {
        Ask {
            dir,
            sizes,
            user: &[],
            steps: Steps::Plain,
            overrides,
            manifest: None,
            taps: &[],
            json,
        }
    }
}

/// A graph with its weights and their forms.
pub type Built = (Graph, Weights, Pins);

/// Builds a graph for an `Ask`.
type Build = fn(&Arch, &Ask) -> Result<Built>;

/// The host n-gram table a step graph reads, if any.
type Table = fn(&Ask, &Weights) -> Result<Option<PleConfig>>;
type VisionFn = fn(&Ask) -> Result<Option<crate::DecoderVision>>;
type AudioFn = fn(&Ask) -> Result<Option<crate::DecoderAudio>>;

pub struct Arch {
    pub name: &'static str,
    pub spot: &'static [Spot],
    /// The weight name rules, as JSON.
    pub rules: Option<&'static str>,
    /// Shipped reference chat templates for this architecture.
    pub templates: Option<&'static [&'static str]>,
    pub step: Option<Build>,
    /// The whole-prompt logits graph.
    pub forward: Option<Build>,
    /// The whole-prompt graph giving each row's last hidden state.
    pub hidden: Option<Build>,
    /// The ragged step graph giving each row's last hidden state.
    pub hidden_step: Option<Build>,
    pub part: Option<fn(&Arch, &Cut) -> Result<Part>>,
    pub embed: Option<Embeds>,
    pub ple: Option<Table>,
    pub vision: Option<VisionFn>,
    pub audio: Option<AudioFn>,
}

impl Arch {
    pub const NONE: Arch = Arch {
        name: "",
        spot: &[],
        rules: None,
        templates: None,
        step: None,
        forward: None,
        hidden: None,
        hidden_step: None,
        part: None,
        embed: None,
        ple: None,
        vision: None,
        audio: None,
    };

    /// The weight name rules, or none.
    pub fn rules(&self) -> Vec<Rule> {
        let json = self.rules.unwrap_or("{}");
        crate::names::rules(json).expect("the repository's rules parse")
    }

    /// Reference chat templates for this architecture.
    pub fn templates(&self) -> &'static [&'static str] {
        self.templates.unwrap_or(&[])
    }

    fn spots(&self, v: &serde_json::Value, json: &str) -> bool {
        let class = [&v["_class_name"], &v["architectures"][0]];
        for spot in self.spot {
            let hit = match spot {
                Spot::Type(t) => v[MODEL_TYPE.name].as_str() == Some(t),
                Spot::Class(c) => class.iter().any(|s| s.as_str() == Some(c)),
                Spot::Probe(_, probe) => probe(json),
            };
            if hit {
                return true;
            }
        }
        false
    }
}

adopt! {
    pub static ARCHES: Detect<Arch>, key |a| a.name;
}

/// Loads a one-file model: path, sizes, rules, steps, overrides, taps.
type OpenFile = fn(&Path, [u64; 2], &[Rule], Steps, &Overrides, &[u64]) -> Result<crate::Bundle>;

/// A loader for a model stored as one file.
pub struct FileOpener {
    /// True if this opener reads the file at the path.
    pub reads: fn(&Path) -> bool,
    pub load: OpenFile,
}

adopt! {
    pub static FILE_OPENERS: Detect<FileOpener>;
}

/// Loads the one-file model at `path`.
pub(crate) fn open_file(
    path: &Path,
    sizes: [u64; 2],
    user: &[Rule],
    steps: Steps,
    overrides: &Overrides,
    taps: &[u64],
) -> Result<crate::Bundle> {
    for opener in FILE_OPENERS.iter() {
        if (opener.reads)(path) {
            return (opener.load)(path, sizes, user, steps, overrides, taps);
        }
    }
    Err(format!("{} is not a model file tessera reads", path.display()).into())
}

/// Registers an architecture: name, spots, then `field: value` pairs.
#[macro_export]
macro_rules! arch {
    ($name:literal, [$($spot:expr),* $(,)?] $(, $field:ident: $value:expr)* $(,)?) => {
        const _: () = {
            $crate::arch::scatter! {
                #[scatter($crate::arch::ARCHES)]
                static ARCH: $crate::arch::Arch = $crate::arch::Arch {
                    name: $name,
                    spot: &[$($spot),*],
                    $($field: Some($value),)*
                    ..$crate::arch::Arch::NONE
                };
            }
        };
    };
}
/// The registered names, sorted, for error text.
pub fn known() -> String {
    let mut names: Vec<&str> = ARCHES.iter().map(|a| a.name).collect();
    names.sort_unstable();
    names.join(", ")
}

/// A registered architecture and its `config.json` selectors.
pub struct Known {
    pub name: &'static str,
    /// `model_type` values.
    pub types: Vec<&'static str>,
    /// `architectures[0]` or `_class_name` values.
    pub classes: Vec<&'static str>,
    /// Subjects of config text tests.
    pub probes: Vec<&'static str>,
}

/// Every registered architecture, sorted by name.
pub fn architectures() -> Vec<Known> {
    let mut out = Vec::new();
    for arch in ARCHES.iter() {
        let mut known = Known {
            name: arch.name,
            types: Vec::new(),
            classes: Vec::new(),
            probes: Vec::new(),
        };
        for spot in arch.spot {
            match spot {
                Spot::Type(t) => known.types.push(*t),
                Spot::Class(c) => known.classes.push(*c),
                Spot::Probe(what, _) => known.probes.push(*what),
            }
        }
        out.push(known);
    }
    out.sort_unstable_by_key(|k| k.name);
    out
}

/// The error text for an unregistered `what`.
pub fn unknown(what: &str) -> String {
    format!(
        "{what} is not a model this engine traces. Known: {}",
        known()
    )
}

/// Loads `dir`'s whole-prompt or ragged-step hidden-state graph.
pub(crate) fn open_hidden(
    dir: &Path,
    sizes: [u64; 2],
    overrides: &Overrides,
    manifest: Option<&str>,
    step: bool,
) -> Result<Option<crate::Hidden>> {
    let (json, arch) = read(dir, overrides)?;
    let Some(build) = (if step { arch.hidden_step } else { arch.hidden }) else {
        return Ok(None);
    };
    let mut ov = overrides.clone();
    if !step {
        ov.device_embed();
    }
    let mut ask = Ask::plain(dir, sizes, &ov, &json);
    ask.manifest = manifest;
    let (graph, weights, pins) = build(arch, &ask)?;
    let ple = arch.ple.map(|p| p(&ask, &weights)).transpose()?.flatten();
    Ok(Some(crate::Hidden {
        graph,
        weights,
        pins,
        ple,
    }))
}

/// The architecture registered as `name`.
pub fn find(name: &str) -> Option<&'static Arch> {
    ARCHES.iter().find(|a| a.name == name)
}

/// The one architecture `json` describes.
pub fn spot(json: &str) -> Result<&'static Arch> {
    let v: serde_json::Value = serde_json::from_str(json)?;
    let mut hits = Vec::new();
    for arch in ARCHES.iter() {
        if arch.spots(&v, json) {
            hits.push(arch);
        }
    }
    match hits.as_slice() {
        [one] => Ok(one),
        [] => Err(unknown(v[MODEL_TYPE.name].as_str().unwrap_or("the config")).into()),
        many => {
            let names: Vec<&str> = many.iter().map(|a| a.name).collect();
            Err(format!("the config matches {}", names.join(" and ")).into())
        }
    }
}

/// Model config file name and path, preferring `config.json`.
pub(crate) fn config_file(dir: &Path) -> (&'static str, std::path::PathBuf) {
    let cfg = dir.join("config.json");
    if cfg.is_file() {
        return ("config.json", cfg);
    }
    let params = dir.join("params.json");
    if params.is_file() {
        return ("params.json", params);
    }
    ("config.json", cfg)
}

/// `dir/config.json` or `params.json` with overrides, and its architecture.
pub fn read(dir: &Path, overrides: &Overrides) -> Result<(String, &'static Arch)> {
    let (key, path) = config_file(dir);
    let json = overrides.merged(key, &path)?;
    let arch = spot(&json)?;
    Ok((json, arch))
}

/// Streamed checkpoint release backed by an `Offer` and weight rules.
pub struct Streamed {
    pub graph: Graph,
    pub(crate) offer: Box<dyn Offer>,
    pub(crate) rules: Vec<Rule>,
}

/// Streamed checkpoint release with its graph, pins, offer, and rules.
pub struct Pinned {
    pub graph: Graph,
    pub pins: Pins,
    offer: Box<dyn Offer>,
    rules: Vec<Rule>,
}

impl Pinned {
    pub fn new(graph: Graph, pins: Pins, offer: Box<dyn Offer>, rules: Vec<Rule>) -> Self {
        Self {
            graph,
            pins,
            offer,
            rules,
        }
    }

    /// Each weight in graph order, one read at a time.
    pub fn each(&self, mut take: impl FnMut(u32, Weight) -> Result<()>) -> Result<()> {
        self.stream(&|_| None, &mut take)
    }
}

impl Stream for Pinned {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<()>,
    ) -> Result<()> {
        numbered(&self.graph, &*self.offer, &[&self.rules], shares, take)
    }

    fn decoded_float(&self) -> Vec<bool> {
        crate::names::decoded_float(&self.graph, &*self.offer, &[&self.rules])
    }
}

impl Stream for Streamed {
    fn stream(
        &self,
        shares: &dyn Fn(u32) -> Option<tessera_engine::WeightShare>,
        take: &mut dyn FnMut(u32, Weight) -> Result<()>,
    ) -> Result<()> {
        numbered(&self.graph, &*self.offer, &[&self.rules], shares, take)
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>> {
        Ok(self.offer.i64s(name)?)
    }

    fn offer(&self) -> Option<&dyn Offer> {
        Some(self.offer.as_ref())
    }

    fn decoded_float(&self) -> Vec<bool> {
        crate::names::decoded_float(&self.graph, &*self.offer, &[&self.rules])
    }
}

/// Parses `config.json` through `Keys` and checks reads.
pub fn parse_keys<C>(
    json: &str,
    read: impl FnOnce(&mut tessera_engine::keys::Keys) -> C,
) -> Result<C> {
    let offered = [tessera_engine::keys::Offered::parse("config.json", json)?];
    let mut keys = tessera_engine::keys::Keys::new(&offered);
    let cfg = read(&mut keys);
    keys.finish()?;
    Ok(cfg)
}

/// Opens a streamed release with optional rotated-expert dispatch.
pub fn open_streamed<C>(
    ask: &Ask,
    is_step: bool,
    cfg: C,
    stack: impl FnOnce(&mut C) -> &mut tessera_engine::Stack,
    make_rules: impl FnOnce(&C, bool) -> Vec<Rule>,
    traces: [fn(&C) -> Graph; 4],
) -> Result<Built> {
    let offer = crate::offer_for(ask.dir, ask.manifest, ask.overrides)?;
    streamed(offer, ask, is_step, cfg, stack, make_rules, traces)
}

/// `open_streamed` over an offer already open.
pub fn streamed<C>(
    offer: Box<dyn Offer>,
    ask: &Ask,
    is_step: bool,
    mut cfg: C,
    stack: impl FnOnce(&mut C) -> &mut tessera_engine::Stack,
    make_rules: impl FnOnce(&C, bool) -> Vec<Rule>,
    traces: [fn(&C) -> Graph; 4],
) -> Result<Built> {
    let rotated = crate::names::has_rotated_experts(&offer.slices());
    let mut rules = make_rules(&cfg, rotated);
    let st = stack(&mut cfg);
    let layers = st.layers;
    if is_step {
        st.steps = ask.steps;
        st.taps = ask.taps.to_vec();
        rules.extend(ask.user.iter().cloned());
    }
    let pick = usize::from(rotated) * 2 + usize::from(is_step);
    let graph = traces[pick](&cfg);
    let pins = pins(&graph, &*offer, layers, &[&rules])?;
    let r = Streamed {
        graph: graph.clone(),
        offer,
        rules,
    };
    Ok((graph, Weights::Streamed(Box::new(r)), pins))
}

/// Appends `dst.field -> src.stem` rules from space-separated `field[=stem]` tokens.
pub fn push_rules(rules: &mut Vec<Rule>, dst: &str, src: &str, spec: &str) {
    for tok in spec.split_whitespace() {
        let (f, s) = tok.split_once('=').unwrap_or((tok, tok));
        let lhs = if dst.is_empty() {
            f.into()
        } else {
            format!("{dst}.{f}")
        };
        rules.push((lhs, format!("{src}.{s}")));
    }
}

/// Shared and routed SwiGLU expert rules for one layer.
pub fn push_routed_mlp(
    rules: &mut Vec<(String, String)>,
    shared: (&str, &str),
    routed: (&str, &str, &str),
    rotated: bool,
) {
    let (shared_dst, shared_src) = shared;
    for (f, s) in MLP {
        rules.push((format!("{shared_dst}.{f}"), format!("{shared_src}.{s}")));
    }
    push_routed(rules, routed, rotated);
}

const MLP: [(&str, &str); 3] = [
    ("gate", "gate_proj"),
    ("up", "up_proj"),
    ("down", "down_proj"),
];

/// Routed SwiGLU expert rules for one layer.
pub fn push_routed(
    rules: &mut Vec<(String, String)>,
    (routed_dst, routed_pfx, experts_src): (&str, &str, &str),
    rotated: bool,
) {
    if rotated {
        for side in ["signs_in", "signs_out"] {
            rules.push((
                format!("{routed_dst}.{side}"),
                format!("{experts_src}.{side}"),
            ));
        }
    }
    for (f, s) in MLP {
        if rotated {
            let set = format!("{experts_src}.{f}");
            for end in ["su", "sv"] {
                rules.push((
                    format!("{routed_dst}.{routed_pfx}{f}_{end}"),
                    format!("{set}.{end}"),
                ));
            }
            rules.push((format!("{routed_dst}.{routed_pfx}{f}"), set));
        } else {
            rules.push((
                format!("{routed_dst}.{routed_pfx}{f}"),
                format!("{experts_src}.{{}}.{s}"),
            ));
        }
    }
}

/// The launch sizes an embedder plans for.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    /// Tokens per text, `<bos>` and `<eos>` included.
    pub max_tokens: usize,
    /// The most texts in one launch.
    pub seqs: usize,
    /// The most padded rows in one launch.
    pub rows: usize,
}

/// Opens an embedding tower at `[seqs, max_tokens]`, plain or padded.
pub type OpenEmbed = fn(&Path, [u64; 2], bool, Option<&str>, &Overrides) -> Result<Encoder>;

/// An embedding model's launch sizes and text tower.
pub struct Embeds {
    pub shape: Shape,
    /// The tower at `[seqs, max_tokens]`, plain or padded.
    pub open: OpenEmbed,
}

/// Vision tower graph, weights, and preprocessing bounds.
pub struct Vision {
    pub graph: Graph,
    pub weights: Vec<Weight>,
    pub pins: Pins,
    pub pos_grid: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub image_token: u32,
    pub deepstack: usize,
    pub max_merged: usize,
}

pub struct Encoder {
    pub graph: Graph,
    pub weights: Vec<Weight>,
    pub pins: Pins,
    pub tokenizer: Hf,
    /// Present for multimodal packed causal embedders.
    pub vision: Option<Vision>,
    /// Output embedding width when known statically.
    pub hidden: usize,
}

/// Layers whose shared experts live under `mlp.shared_experts` (EXLR8 layout).
pub fn mlp_shared_layers(slices: &[Slice], lm: &str) -> HashSet<usize> {
    let prefix = format!("{lm}.layers.");
    slices
        .iter()
        .filter_map(|s| {
            let rest = s.name.strip_prefix(&prefix)?;
            let (layer, tail) = rest.split_once('.')?;
            tail.starts_with("mlp.shared_experts.")
                .then(|| layer.parse().ok())?
        })
        .collect()
}
