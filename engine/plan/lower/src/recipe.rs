//! The choices lowering takes, as data a search can edit.

use crate::form::{
    Load, Pins, Site, Spot, float_store as store, in_scope, kept_store as plain_store, matches,
};
use crate::rule::Rule;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;
use std::path::Path;
use tessera_codegen::kept::{self, Layout};
use tessera_graph::{Composite, DType, Graph, NodeId, Op, PathSeg, Region, layers, sums_ranks};
pub use tessera_kernel_registry::{
    KNOB_TABLES, KNOBS, Knob, KnobRead, KnobTable, Knobs, find_knob, knob_faults, knobs,
    register_knob,
};

/// Operand precision a matrix unit may round to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Compute {
    /// Keep f32 precision through multi-pass splits.
    #[default]
    Exact,
    /// Native 1-pass bf16 MMA with f32 accumulation.
    Bf16,
}

/// Choices to favor, bar and pin when lowering a model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    /// The form each weight, activation, kept row and output uses.
    #[serde(default)]
    pub pins: Pins,
    /// The dtype each cross-rank sum's parts cross as.
    #[serde(default)]
    pub sums: Wires,
    /// Operand precision for matrix-unit kernels.
    #[serde(default)]
    pub compute: Compute,
    /// Dtype overrides by spot. `settle` folds them in.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub dtype: Vec<Dtype>,
    /// Kernel shape values by `kernel:knob`.
    #[serde(default, skip_serializing_if = "Knobs::is_empty")]
    pub shape: Knobs,
    /// A rule to pick wherever it applies, whatever it costs.
    #[serde(default)]
    pub favor: Option<String>,
    /// Fail lowering unless `favor` covers at least one step.
    #[serde(default)]
    pub require_favored: bool,
    /// Kernels never to choose, by name.
    #[serde(default)]
    pub barred: Vec<String>,
    /// Choices for the nodes of some regions only.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scoped: Vec<Scoped>,
    /// How launches go to the device.
    #[serde(default)]
    pub launch: Launching,
    /// Where kept rows lie, by slot and position.
    #[serde(default = "dense", with = "by_name")]
    pub kept: &'static dyn Layout,
    /// Shared paged KV row capacity across all slots.
    #[serde(default)]
    pub kept_rows: Option<usize>,
    /// Split `(kv_vram_rows, index_vram_rows)` for sparse MLA models.
    #[serde(default)]
    pub index_rows: Option<(usize, usize)>,
    /// Rules made at run time, beside the linked ones.
    #[serde(skip)]
    pub rules: Vec<&'static Rule>,
    /// Model config JSON passed to runtime rules.
    #[serde(skip)]
    pub config: Option<String>,
}

/// Kernel choices for the nodes of the regions `at` names.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scoped {
    /// A pattern over labels such as `layer.3.attention`. `*` is any run.
    pub at: String,
    /// A rule that wins here wherever it applies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub favor: Option<String>,
    /// Rules and kernels never chosen here, by name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub barred: Vec<String>,
    /// A kernel whose way wins here wherever it is offered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pick: Option<String>,
    /// Matrix-unit operand precision here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute: Option<Compute>,
}

/// Each node's label: `head`, `layer.<k>[.<kind>]` or `tail`.
pub fn labels(g: &Graph) -> Vec<String> {
    let layers = layers(g);
    let first = layers
        .iter()
        .map(|(_, i)| g.regions[*i].start.0 as usize)
        .min()
        .unwrap_or(0);
    let mut out: Vec<String> = (0..g.nodes.len())
        .map(|i| if i < first { "head" } else { "tail" }.into())
        .collect();
    let mut set = |r: &Region, label: String| {
        for at in &mut out[r.start.0 as usize..r.end.0 as usize] {
            at.clone_from(&label);
        }
    };
    let kind = |r: &Region| format!("{:?}", r.kind).to_lowercase();
    let inside = |r: &Region, o: &Region| o.start <= r.start && r.end <= o.end && r != o;
    for (k, i) in &layers {
        let layer = &g.regions[*i];
        set(layer, format!("layer.{k}"));
        // Named composites keep their layer's label.
        let named = |r: &Region| r.kind == Composite::Named;
        for r in g.regions.iter().filter(|r| !named(r) && inside(r, layer)) {
            set(r, format!("layer.{k}.{}", kind(r)));
        }
    }
    // A trimmed picking layer keeps only its blocks.
    for r in g.regions.iter().filter(|r| r.kind.block()) {
        let held = layers.iter().any(|(_, i)| inside(r, &g.regions[*i]));
        let before = layers.iter().filter(|(_, i)| g.regions[*i].end <= r.start);
        let last = before
            .max_by_key(|(_, i)| g.regions[*i].end)
            .map(|(k, _)| k + 1);
        if let Some(k) = last.filter(|_| !held) {
            set(r, format!("layer.{k}.{}", kind(r)));
        }
    }
    out
}

/// Wire dtypes for cross-rank sums, below model pins.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Wires {
    /// The wire of sums no pattern names, else setup's.
    #[serde(default)]
    pub all: Option<DType>,
    /// Patterns over each sum's weight path. The last match wins.
    #[serde(default)]
    pub named: Vec<(String, DType)>,
    /// Scopes over each sum's region label, above `named`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spots: Vec<(String, DType)>,
}

impl Wires {
    /// Pins the sums of `g` the model left unpinned.
    pub fn pin(&self, mut g: Graph) -> Graph {
        let labels = (!self.spots.is_empty()).then(|| labels(&g));
        for at in 0..g.nodes.len() {
            let n = &g.nodes[at];
            if !sums_ranks(&n.op) || n.numerics.is_some_and(|m| m.wire.is_some()) {
                continue;
            }
            let name = source(&g, n.args[0]).map(PathSeg::dotted);
            let named =
                name.and_then(|name| self.named.iter().rev().find(|(p, _)| matches(p, &name)));
            let label = labels.as_ref().map(|l| l[at].as_str());
            let spot = label.and_then(|l| self.spots.iter().rev().find(|(p, _)| in_scope(p, l)));
            let wire = spot.or(named).map(|(_, w)| *w).or(self.all);
            if let (Some(wire), Some(num)) = (wire, &mut g.nodes[at].numerics) {
                num.wire = Some(wire);
            }
        }
        g
    }
}

/// The weight path of the first matmul below `id`.
fn source(g: &Graph, mut id: NodeId) -> Option<&[PathSeg]> {
    loop {
        let n = g.node(id);
        id = match &n.op {
            Op::Weight(w) => return Some(&g.weights[*w as usize].path),
            Op::Matmul => n.args[1],
            _ => *n.args.first()?,
        };
    }
}

fn dense() -> &'static dyn Layout {
    kept::DENSE
}

/// A layout in a recipe is its name.
mod by_name {
    use super::*;

    pub fn serialize<S: Serializer>(l: &&'static dyn Layout, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(l.name())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<&'static dyn Layout, D::Error> {
        let name = String::deserialize(d)?;
        kept::named(&name).ok_or_else(|| serde::de::Error::custom(format!("no layout {name}")))
    }
}

/// Launch-time choices, each taken where the device allows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Launching {
    /// Record a whole plan once and replay it.
    pub graphs: bool,
    /// Let each generated kernel start before the last one ends.
    pub pdl: bool,
}

impl Default for Launching {
    fn default() -> Self {
        Self {
            graphs: true,
            pdl: true,
        }
    }
}

impl Default for Recipe {
    fn default() -> Self {
        Self {
            pins: Pins::default(),
            sums: Wires::default(),
            compute: Compute::default(),
            dtype: Vec::new(),
            shape: Knobs::default(),
            favor: None,
            require_favored: false,
            barred: Vec::new(),
            scoped: Vec::new(),
            launch: Launching::default(),
            kept: dense(),
            kept_rows: None,
            index_rows: None,
            rules: Vec::new(),
            config: None,
        }
    }
}

impl Recipe {
    /// Shares a paged KV pool of `rows` rows across slots.
    pub fn share_kept(&mut self, rows: usize) {
        self.kept_rows = Some(rows);
        if self.kept.page().is_none() {
            self.kept = kept::named("paged").expect("paged layout");
        }
    }

    /// Sizes sparse KV and dense index VRAM pools separately.
    pub fn share_index(&mut self, kv_rows: usize, index_rows: usize) {
        self.index_rows = Some((kv_rows, index_rows));
    }

    /// Folds the dtype rules into the pins, sums and compute.
    pub fn settle(&mut self) {
        for rule in std::mem::take(&mut self.dtype) {
            rule.apply(self);
        }
    }

    pub fn load(path: &Path) -> Result<Self, std::io::Error> {
        let text = std::fs::read_to_string(path)?;
        let mut recipe: Self = serde_json::from_str(&text).map_err(std::io::Error::other)?;
        recipe.settle();
        Ok(recipe)
    }
}

/// Each site a dtype rule can name, by its name.
pub const SITES: [(&str, Site); 7] = [
    ("norm", Site::Norm),
    ("softmax", Site::Softmax),
    ("logits", Site::Logits),
    ("router", Site::Router),
    ("residual", Site::Residual),
    ("attention", Site::Attention),
    ("matmul", Site::Matmul),
];

/// The setting one rule changes.
#[derive(Clone, Debug, PartialEq)]
enum Set {
    Activations(&'static dyn Load),
    NativeActivations,
    Site(Site, &'static dyn Load),
    Kept(&'static dyn Load),
    NativeKept,
    Outputs(&'static dyn Load),
    Wire(DType),
    Operand(Compute),
}

/// One `[scope][@spot][:property]=dtype` override.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "(String, String)", into = "(String, String)")]
pub struct Dtype {
    spot: String,
    value: String,
    /// A region scope or weight path pattern. Empty fits all.
    path: String,
    set: Set,
}

fn is_region_label(pat: &str) -> bool {
    matches!(pat, "head" | "tail" | "layer") || pat.starts_with("layer.")
}

fn is_region_scope(pat: &str) -> bool {
    pat == "*" || pat.starts_with("*.") || is_region_label(pat)
}

fn push_spot(pins: &mut Pins, at: &str, set: Set) {
    let mut spot = Spot {
        at: at.into(),
        activations: None,
        kept: None,
        sites: BTreeMap::new(),
    };
    match set {
        Set::Activations(form) => spot.activations = Some(form),
        Set::Site(site, form) => {
            spot.sites.insert(site, form);
        }
        Set::Kept(form) => spot.kept = Some(form),
        _ => return,
    }
    pins.spots.push(spot);
}

fn wire(value: &str) -> Result<DType, String> {
    DType::float_named(value).ok_or_else(|| format!("no wire dtype called {value}"))
}

fn operand(value: &str) -> Result<Compute, String> {
    match value {
        "f32" => Ok(Compute::Exact),
        "bf16" => Ok(Compute::Bf16),
        _ => Err(format!("no operand dtype called {value}")),
    }
}

impl Dtype {
    /// Parses a spot and its dtype.
    pub fn new(spot: &str, value: &str) -> Result<Self, String> {
        let (rest, property) = spot
            .rsplit_once(':')
            .map_or((spot, None), |(r, p)| (r, Some(p)));
        let (path, kind) = rest
            .rsplit_once('@')
            .map_or((rest, None), |(p, k)| (p, Some(k)));
        let site = |kind: &str| SITES.iter().find(|(name, _)| *name == kind).map(|s| s.1);
        let set = match (kind, property) {
            (Some("sum") | None, Some("wire")) | (Some("sum"), None) => Set::Wire(wire(value)?),
            (Some("matmul") | None, Some("operand")) => Set::Operand(operand(value)?),
            (Some("activation"), Some("store") | None) | (None, Some("store")) => match value {
                "native" => Set::NativeActivations,
                _ => Set::Activations(store(value)?),
            },
            (Some("kept"), Some("store") | None) => match value {
                "native" => Set::NativeKept,
                _ => Set::Kept(plain_store(value)?),
            },
            (Some("output"), Some("store") | None) => Set::Outputs(store(value)?),
            (Some(kind), Some("store") | None) => match site(kind) {
                Some(site) => Set::Site(site, store(value)?),
                None => return Err(format!("no spot called {kind} in `{spot}`")),
            },
            _ => return Err(format!("`{spot}` names no dtype a rule can set")),
        };
        if !path.is_empty() {
            match set {
                Set::Outputs(_) => {
                    return Err(format!("`{spot}`: output dtype cannot take a scope"));
                }
                Set::NativeActivations | Set::NativeKept => {
                    return Err(format!("`{spot}`: native dtype cannot take a scope"));
                }
                Set::Wire(_) => {}
                _ if !is_region_scope(path) => {
                    return Err(format!("`{spot}`: invalid region scope `{path}`"));
                }
                _ => {}
            }
        }
        Ok(Self {
            spot: spot.into(),
            value: value.into(),
            path: path.into(),
            set,
        })
    }

    /// Parses `spot=dtype`, the flag form.
    pub fn parse(text: &str) -> Result<Self, String> {
        match text.rsplit_once('=') {
            Some((spot, value)) => Self::new(spot, value),
            None => Err(format!("`{text}` is not spot=dtype")),
        }
    }

    /// Sets this rule's dtype in `recipe`.
    fn apply(&self, recipe: &mut Recipe) {
        if self.path.is_empty() {
            let pins = std::mem::take(&mut recipe.pins);
            let has_spots = !pins.spots.is_empty();
            recipe.pins = match self.set {
                Set::Activations(form) => pins.activations(form),
                Set::NativeActivations => pins.native_activations(),
                Set::Site(site, form) => pins.site(site, form),
                Set::Kept(form) => pins.kept(form),
                Set::NativeKept => pins.native_kept(),
                Set::Outputs(form) => pins.outputs(form),
                Set::Wire(_) | Set::Operand(_) => pins,
            };
            if has_spots {
                push_spot(&mut recipe.pins, "*", self.set.clone());
            }
            match self.set {
                Set::Wire(wire) => {
                    recipe.sums.all = Some(wire);
                    recipe.sums.named.push(("*".into(), wire));
                    if !recipe.sums.spots.is_empty() {
                        recipe.sums.spots.push(("*".into(), wire));
                    }
                }
                Set::Operand(compute) => {
                    recipe.compute = compute;
                    let pin_exact = compute == Compute::Exact && recipe.pins.is_native();
                    if pin_exact || recipe.scoped.iter().any(|s| s.compute.is_some()) {
                        recipe.scoped.push(Scoped {
                            at: "*".into(),
                            compute: Some(compute),
                            ..Default::default()
                        });
                    }
                }
                _ => {}
            }
            return;
        }
        match self.set {
            Set::Activations(_) | Set::Site(_, _) | Set::Kept(_) => {
                push_spot(&mut recipe.pins, &self.path, self.set.clone());
            }
            Set::Wire(wire) if is_region_label(&self.path) => {
                recipe.sums.spots.push((self.path.clone(), wire));
            }
            Set::Wire(wire) => recipe.sums.named.push((self.path.clone(), wire)),
            Set::Operand(compute) => recipe.scoped.push(Scoped {
                at: self.path.clone(),
                compute: Some(compute),
                ..Default::default()
            }),
            Set::Outputs(_) | Set::NativeActivations | Set::NativeKept => {}
        }
    }
}

impl TryFrom<(String, String)> for Dtype {
    type Error = String;

    fn try_from((spot, value): (String, String)) -> Result<Self, String> {
        Self::new(&spot, &value)
    }
}

impl From<Dtype> for (String, String) {
    fn from(d: Dtype) -> Self {
        (d.spot, d.value)
    }
}
