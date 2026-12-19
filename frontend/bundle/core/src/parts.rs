//! The parts of a model directory, by name.

use crate::Overrides;
use crate::arch::{self, Arch, Ask, Built};
use crate::names::Rule;
use std::error::Error;
use std::path::{Path, PathBuf};
use tessera_checkpoint::{Offer, Slice};
use tessera_engine::DimName::{self, Context, Seqs};
use tessera_engine::wasm::Module;
use tessera_engine::{Graph, Pins, Stack, Weight, WeightShare};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// The name of a directory that holds one model.
const WHOLE: &str = "model";

/// Rank slice selector for one weight index.
pub(crate) type Shares<'a> = &'a dyn Fn(u32) -> Option<WeightShare>;

/// Reads the weights a graph cut from a part needs.
type Load = Box<dyn Fn(&Graph, Shares<'_>) -> Result<(Vec<Weight>, Pins)> + Send + Sync>;

/// A graph whose weights load later, for any cut.
pub struct Part {
    pub graph: Graph,
    /// Header-only weight forms, when known ahead of loading.
    pub pins: Option<Pins>,
    /// Merged `config.json` with recipe overrides applied.
    pub config: Option<String>,
    load: Load,
}

impl Part {
    pub fn new(
        graph: Graph,
        load: impl Fn(&Graph) -> Result<(Vec<Weight>, Pins)> + Send + Sync + 'static,
    ) -> Self {
        Self {
            graph,
            pins: None,
            config: None,
            load: Box::new(move |g, _| load(g)),
        }
    }

    pub(crate) fn with_meta(
        graph: Graph,
        pins: Option<Pins>,
        config: Option<String>,
        load: impl Fn(&Graph, Shares<'_>) -> Result<(Vec<Weight>, Pins)> + Send + Sync + 'static,
    ) -> Self {
        Self {
            graph,
            pins,
            config,
            load: Box::new(load),
        }
    }

    /// Applies `f` to the header pins and the loaded pins.
    pub fn map_pins(mut self, f: fn(Pins) -> Pins) -> Self {
        self.pins = self.pins.map(f);
        let load = self.load;
        self.load = Box::new(move |g, shares| load(g, shares).map(|(w, p)| (w, f(p))));
        self
    }

    /// The weights `graph` reads, and their forms.
    pub fn weights(&self, graph: &Graph) -> Result<(Vec<Weight>, Pins)> {
        self.weights_shared(graph, &|_| None)
    }

    /// The weights `graph` reads, sliced by `shares` where split.
    pub fn weights_shared(
        &self,
        graph: &Graph,
        shares: &dyn Fn(u32) -> Option<WeightShare>,
    ) -> Result<(Vec<Weight>, Pins)> {
        (self.load)(graph, shares)
    }
}

/// Builds a `Part` backed by a checkpoint `Offer`.
pub fn from_offer(
    graph: Graph,
    dir: PathBuf,
    manifest: Option<&str>,
    layers: u64,
    rules: Vec<Rule>,
    user: Vec<Rule>,
    config: String,
) -> Result<Part> {
    let offer = crate::offer(&dir, manifest)?;
    let pins = crate::pins(&graph, offer.as_ref(), layers, &[&rules, &user])?;
    let manifest = manifest.map(str::to_string);
    Ok(Part::with_meta(
        graph,
        Some(pins),
        Some(config),
        move |g, shares| {
            let offer = crate::offer(&dir, manifest.as_deref())?;
            crate::pull_shared(g, offer.as_ref(), layers, &[&rules, &user], shares)
        },
    ))
}

/// Builds a `Part` for an architecture with optional rotated experts.
pub fn from_streamed<C>(
    cut: &Cut,
    cfg: C,
    layers: u64,
    make_rules: impl FnOnce(&C, bool) -> Vec<Rule>,
    traces: [fn(&C) -> Graph; 2],
) -> Result<Part> {
    from_opened(cut, cfg, layers, make_rules, traces, crate::offer)
}

/// `from_streamed`, its checkpoint opened by `open`.
pub fn from_opened<C>(
    cut: &Cut,
    cfg: C,
    layers: u64,
    make_rules: impl FnOnce(&C, bool) -> Vec<Rule>,
    traces: [fn(&C) -> Graph; 2],
    open: impl Fn(&Path, Option<&str>) -> Result<Box<dyn Offer>> + Send + Sync + 'static,
) -> Result<Part> {
    let offer = open(&cut.dir, cut.manifest)?;
    let rotated = crate::names::has_rotated_experts(&offer.slices());
    let rules = make_rules(&cfg, rotated);
    let graph = traces[usize::from(rotated)](&cfg);
    let pins = crate::pins(&graph, offer.as_ref(), layers, &[&rules, cut.user])?;
    let (dir, manifest, user) = (
        cut.dir.clone(),
        cut.manifest.map(str::to_string),
        cut.user.to_vec(),
    );
    Ok(Part::with_meta(
        graph,
        Some(pins),
        Some(cut.json.to_string()),
        move |g, shares| {
            let offer = open(&dir, manifest.as_deref())?;
            crate::pull_shared(g, offer.as_ref(), layers, &[&rules, &user], shares)
        },
    ))
}

/// Weight rules for a config, plain or rotated.
pub type RulesFor<C> = Box<dyn Fn(&C, bool) -> Vec<Rule>>;

/// Opens a family's offer: folder, manifest, config.
pub type OpenFor<C> = fn(&Path, Option<&str>, &C) -> Result<Box<dyn Offer>>;

/// How one streamed family reads, opens and traces its model.
pub struct Family<C> {
    pub config: fn(&str, [u64; 2]) -> Result<C>,
    pub open: OpenFor<C>,
    /// Weight rules from the offered slices.
    pub rules: fn(&[Slice]) -> RulesFor<C>,
    pub stack: fn(&mut C) -> &mut Stack,
    /// Forward, step, rotated forward, rotated step.
    pub traces: [fn(&C) -> Graph; 4],
    /// Context rows of a part with no given size.
    pub part_context: u64,
}

impl<C: Clone + Send + Sync + 'static> Family<C> {
    /// The step or forward graph with streamed weights.
    pub fn build(&self, ask: &Ask, is_step: bool) -> Result<Built> {
        let cfg = (self.config)(ask.json, ask.sizes)?;
        let offer = (self.open)(ask.dir, ask.manifest, &cfg)?;
        let offer = match ask.overrides.dense_overlay() {
            Some(overlay) => tessera_exlr8::overlay_dense(offer, overlay, ask.manifest)?,
            None => offer,
        };
        let make = (self.rules)(&offer.slices());
        arch::streamed(offer, ask, is_step, cfg, self.stack, make, self.traces)
    }

    /// The step graph as a model part.
    pub fn part(&self, cut: &Cut) -> Result<Part> {
        let cfg = (self.config)(cut.json, cut.sized(self.part_context))?;
        let layers = (self.stack)(&mut cfg.clone()).layers;
        let probe = (self.open)(&cut.dir, cut.manifest, &cfg)?;
        let make = (self.rules)(&probe.slices());
        let (open, held) = (self.open, cfg.clone());
        let steps = [self.traces[1], self.traces[3]];
        from_opened(cut, cfg, layers, make, steps, move |dir, manifest| {
            open(dir, manifest, &held)
        })
    }
}

/// Options for opening one model part with recipe settings.
pub struct Spec<'a> {
    pub overrides: &'a Overrides,
    pub user: &'a [Rule],
    pub manifest: Option<&'a str>,
    pub module: Option<&'a Module>,
    pub size: &'a dyn Fn(DimName) -> Option<u64>,
}

/// A part's folder, recipe overrides and graph bounds.
pub struct Cut<'a> {
    pub dir: PathBuf,
    pub overrides: &'a Overrides,
    pub user: &'a [Rule],
    pub manifest: Option<&'a str>,
    pub json: &'a str,
    size: &'a dyn Fn(DimName) -> Option<u64>,
}

impl Cut<'_> {
    /// The pipeline folder. Diffusers loaders find their own folder.
    pub fn root(&self) -> PathBuf {
        self.dir.parent().unwrap_or(&self.dir).to_path_buf()
    }

    /// Bound `name`, or `or` when the caller leaves it open.
    pub fn at(&self, name: DimName, or: u64) -> u64 {
        (self.size)(name).unwrap_or(or)
    }

    /// One sequence unless set, of `context` rows unless set.
    pub fn sized(&self, context: u64) -> [u64; 2] {
        [self.at(Seqs, 1), self.at(Context, context)]
    }
}

/// The architecture in `dir`, when one has part graphs.
fn kind(dir: &Path, overrides: &Overrides) -> Option<&'static Arch> {
    let (key, path) = arch::config_file(dir);
    let text = overrides.merged(key, &path).ok()?;
    arch::spot(&text).ok().filter(|a| a.part.is_some())
}

/// As `names`, honoring recipe config overrides and graph modules.
pub fn names_with(
    dir: &Path,
    overrides: &Overrides,
    module: Option<&Module>,
) -> Result<Vec<String>> {
    let index = dir.join("model_index.json");
    let Ok(text) = std::fs::read_to_string(&index) else {
        if module.is_some_and(Module::builds) && arch::config_file(dir).1.exists() {
            return Ok(vec![WHOLE.into()]);
        }
        return match kind(dir, overrides) {
            Some(_) => Ok(vec![WHOLE.into()]),
            None => Err(format!("no model the bundle loads in {}", dir.display()).into()),
        };
    };
    let map: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&text)?;
    let mut names = Vec::new();
    for key in map.keys() {
        let sub = overrides.under(key);
        if kind(&dir.join(key), &sub).is_some() {
            names.push(key.clone());
        }
    }
    Ok(names)
}

/// Part `name` of `dir`, honoring recipe overrides and modules.
pub fn open_with(dir: &Path, name: &str, spec: &Spec<'_>) -> Result<Part> {
    let whole = name == WHOLE && !dir.join("model_index.json").exists();
    let part_dir = if whole { dir.into() } else { dir.join(name) };
    let scoped = (!whole).then(|| spec.overrides.under(name));
    let overrides = scoped.as_ref().unwrap_or(spec.overrides);
    let (key, path) = arch::config_file(&part_dir);
    let json = overrides
        .merged(key, &path)
        .map_err(|_| format!("no model the bundle loads in {name}"))?;
    if whole
        && let Some(module) = spec.module
        && module.builds()
    {
        let seqs = (spec.size)(Seqs).unwrap_or(1);
        let context = (spec.size)(Context).unwrap_or(256);
        if let Some(graph) = module.graph(&json, seqs, Some(context))? {
            let layers = crate::layer_count(&graph);
            return from_offer(
                graph,
                part_dir,
                spec.manifest,
                layers,
                Vec::new(),
                spec.user.to_vec(),
                json,
            );
        }
    }
    let arch = arch::spot(&json)?;
    let build = arch
        .part
        .ok_or_else(|| format!("{} has no part graph", arch.name))?;
    build(
        arch,
        &Cut {
            dir: part_dir,
            overrides,
            user: spec.user,
            manifest: spec.manifest,
            json: &json,
            size: spec.size,
        },
    )
}

/// A set's matrices, one slice each, joined in order.
pub(crate) fn stacked_raw(
    offer: &dyn tessera_checkpoint::Offer,
    by_name: &std::collections::HashMap<&str, &tessera_checkpoint::Slice>,
    stored: tessera_checkpoint::Stored,
    form: &'static dyn tessera_engine::form::Load,
    parts: &[String],
    shape: Option<Vec<usize>>,
    share: Option<tessera_engine::WeightShare>,
) -> Result<crate::stream::RawWeight> {
    let outer = shape.as_deref().and_then(|d| d.first()) == Some(&parts.len());
    let member = shape.as_deref().map(|d| &d[1..]);
    let can_inner = |slice: &[String]| {
        member.is_some_and(|m| {
            slice
                .iter()
                .all(|p| by_name.get(p.as_str()).is_some_and(|s| s.shape == m))
        })
    };
    let (sub, inner) = match share.filter(|_| outer) {
        Some(s) if s.axis == 0 && s.outer.is_none() && s.first + s.count <= parts.len() => {
            (&parts[s.first..s.first + s.count], None)
        }
        Some(s) if s.axis > 0 && s.outer.is_none() && can_inner(parts) => {
            (parts, Some((s.axis - 1, s.first, s.count)))
        }
        Some(s) if s.axis > 0 => match s.outer.filter(|&(f, c)| f + c <= parts.len()) {
            Some((f, c)) if can_inner(&parts[f..f + c]) => {
                (&parts[f..f + c], Some((s.axis - 1, s.first, s.count)))
            }
            _ => (parts, None),
        },
        _ => (parts, None),
    };
    if let tessera_checkpoint::Stored::Form(src) = stored
        && src.name() != "f32"
    {
        let each = crate::parallel_map(sub.len(), 4, |at| match inner {
            Some((ax, f, c)) => offer.packed_axis(&sub[at], ax, (f, c)),
            None => offer.packed(&sub[at]),
        })?;
        let bytes = if src.name() == "nvfp4" {
            tessera_engine::block::join_nvfp4(&each)
        } else {
            let mut all = Vec::with_capacity(each.iter().map(Vec::len).sum());
            each.iter().for_each(|c| all.extend_from_slice(c));
            all
        };
        return Ok(Weight::Packed(form, bytes));
    }
    let (read, cut) = if inner.is_none() && sub.len() != parts.len() {
        (sub, true)
    } else {
        (parts, false)
    };
    let mut floats = Vec::new();
    for p in read {
        floats.extend(offer.floats(p)?);
    }
    let mut dims = shape.unwrap_or_else(|| vec![floats.len()]);
    if cut && !dims.is_empty() {
        dims[0] = read.len();
    }
    Ok(Weight::Floats((dims, floats)))
}

/// Reads a slice's floats, optionally cut to rows or share.
pub(crate) fn floats_raw(
    offer: &dyn tessera_checkpoint::Offer,
    slice: &tessera_checkpoint::Slice,
    rows: Option<(usize, usize)>,
    mut shape: Option<Vec<usize>>,
    share: Option<tessera_engine::WeightShare>,
    same_axis0: bool,
) -> std::result::Result<crate::stream::RawWeight, tessera_checkpoint::Error> {
    let axis0 = share.filter(|s| s.axis == 0 && s.outer.is_none());
    let (want, cut_share) = match (rows, axis0) {
        (Some((base, _)), Some(s)) => (Some((base + s.first, s.count)), true),
        (Some(r), None) => (Some(r), false),
        (None, Some(s)) if same_axis0 => (Some((s.first, s.count)), true),
        (None, _) => (None, false),
    };
    let v = match want {
        Some((first, count)) => match offer.float_rows(&slice.name, (first, count)) {
            Ok(v) => v,
            Err(tessera_checkpoint::Error::DType(_)) => {
                let mut all = offer.floats(&slice.name)?;
                let stride = slice.elements() / slice.shape[0];
                all.copy_within(first * stride..(first + count) * stride, 0);
                all.truncate(count * stride);
                all.shrink_to_fit();
                all
            }
            Err(e) => return Err(e),
        },
        None => offer.floats(&slice.name)?,
    };
    if cut_share
        && let Some((_, count)) = want
        && let Some(dims) = shape.as_mut()
        && !dims.is_empty()
    {
        dims[0] = count;
    }
    let shape = shape.unwrap_or_else(|| vec![v.len()]);
    Ok(Weight::Floats((shape, v)))
}
