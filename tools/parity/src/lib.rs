//! The per-model suite: what every model test runs alike.

// Linking these registers their lowering rules.
use tessera_rules as _;

mod bounded;
mod col_scale;
mod composite;
pub mod ds41_vision;
mod golden;
mod gpu;
mod live;
pub mod plain;
mod resident;
mod shard;
mod step;
pub mod yolo26;

pub use bounded::{bounded_compact_batch, bounded_reuse_prefix, frame};
pub use col_scale::check_col_scale;
pub use composite::{fused, fused_mxfp8, steppers_fuse, swapped};
pub use golden::{Case, Check, Compare, Golden, LOGITS, Reference, Tolerance, golden};
pub use golden::{pulled, tensor, turn, unit};
pub use gpu::gpu;
pub use live::live_sequences;
pub use resident::{check_l2_strip, check_l2_strip_live, launches, rank_plan, taken};
pub use shard::{pair, shards, step_ranks, step_ranks_moe};
pub use step::steps;

use tessera_bundle::names::{repo, resolve};
use tessera_checkpoint::{Slice, Stored};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{F32_FORM, Load, named};
use tessera_lower::{Device, Pick, Pins, Plan, Settings, View, lower, rules, select};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, cosine_f32, fill, max_abs_diff};
use tessera_trace::DimName::{Context, Seqs};
use tessera_trace::{Composite, DimName, Graph, PathSeg, TensorType};

/// One model, from the suite's side.
pub struct Spec {
    pub name: &'static str,
    /// The graph at its released sizes.
    pub release: fn() -> Graph,
    pub parameters: u64,
    /// Regions of each kind the release graph marks.
    pub regions: &'static [(Composite, usize)],
    /// A graph small enough for the host executor.
    pub small: Option<fn() -> Graph>,
    /// The step entries of a model that decodes.
    pub stepper: Option<Stepper>,
    /// Real files' slices, each with the graph it feeds.
    pub files: &'static [Manifest],
    /// Outputs a reference recorded.
    pub golden: Option<Golden>,
}

/// Step graphs: one beside `small`, one at release sizes.
pub struct Stepper {
    pub small: fn() -> Graph,
    pub release: fn() -> Graph,
    /// How far steps may drift from the forward pass.
    pub drift: f32,
}

/// Steps and the forward pass sum in the same order.
pub const DRIFT: f32 = 1e-5;

/// Absorbed MLA attention sums in another order.
pub const MLA_DRIFT: f32 = 1e-4;

/// Tokens and positions, `[seqs, len]` each.
pub fn inputs(seqs: usize, tokens: &[u32]) -> [Tensor; 2] {
    let len = tokens.len() / seqs;
    let shape = vec![seqs, len];
    let positions = (0..seqs).flat_map(|_| 0..len as u32).collect();
    let ids = |data| Tensor::u32(shape.clone(), data);
    [ids(tokens.to_vec()), ids(positions)]
}

/// A runner for `plan` with every weight loaded.
pub fn loaded(plan: Plan, g: &Graph, weights: &[Tensor], settings: &Settings) -> Box<dyn Run> {
    let mut runner = open(plan, settings).unwrap();
    for (at, w) in weights.iter().enumerate() {
        let path = &g.weights[at].path;
        (runner.load(at as u32, w.view())).unwrap_or_else(|e| panic!("weight {at} {path:?}: {e}"));
    }
    runner
}

/// The interpreter's first output.
pub fn interpreted(g: &Graph, weights: &[Tensor], seqs: usize, tokens: &[u32]) -> Vec<f32> {
    let out = run(g, weights, 0, &inputs(seqs, tokens)).unwrap();
    out[0].floats().unwrap().to_vec()
}

/// A manifest's text and the graph its file feeds.
pub type Manifest = (&'static str, fn() -> Graph);

/// A decoder's graphs: `decoder!(HeadNorm, Mlp, small config, release config fn)`.
#[macro_export]
macro_rules! decoder {
    ($norm:ty, $mlp:ty, $small:expr, $release:expr) => {
        fn small() -> Graph {
            program::<$norm, $mlp>(&$small)
        }

        fn release() -> Graph {
            program::<$norm, $mlp>(&$release(8, 40_960))
        }

        const STEPPER: Stepper = Stepper {
            small: || stepper::<$norm, $mlp>(&$small),
            release: || stepper::<$norm, $mlp>(&$release(1, 1024)),
            drift: $crate::DRIFT,
        };
    };
}

#[doc(hidden)]
pub use tessera_lower::rule::scatter;

tessera_lower::rule::gather! {
    /// Every spec a `suite!` links into this binary.
    #[gather]
    pub static SPECS: scattered_collect::ScatteredSlice<&'static Spec>;
}

/// A trace of a config outside the releases.
pub struct Source {
    pub name: &'static str,
    pub graph: fn() -> Graph,
}

tessera_lower::rule::gather! {
    /// Every source a `source!` links into this binary.
    #[gather]
    pub static SOURCES: scattered_collect::ScatteredSlice<Source>;
}

/// Registers the trace a want's `source` names: `source!("name", graph_fn)`.
#[macro_export]
macro_rules! source {
    ($name:literal, $graph:expr) => {
        const _: () = {
            $crate::scatter! {
                #[scatter($crate::SOURCES)]
                static LISTED: $crate::Source = $crate::Source {
                    name: $name,
                    graph: $graph,
                };
            }
        };
    };
}

// A link section must hold one entry.
crate::source!("", || unreachable!("the placeholder has no trace"));

/// Checks every linked want against releases, or its source.
pub fn wants_met() {
    let mut graphs = Vec::new();
    for spec in SPECS.iter() {
        graphs.push((spec.release)());
        if let Some(stepper) = &spec.stepper {
            graphs.push((stepper.release)());
        }
    }
    let graphs: Vec<&Graph> = graphs.iter().collect();
    let listed = SOURCES.iter().filter(|s| !s.name.is_empty());
    let sources: Vec<(&str, Graph)> = listed.map(|s| (s.name, (s.graph)())).collect();
    let sources: Vec<(&str, &Graph)> = sources.iter().map(|(n, g)| (*n, g)).collect();
    for (at, (name, _)) in sources.iter().enumerate() {
        let twin = sources[..at].iter().any(|(known, _)| known == name);
        assert!(!twin, "two sources share the name `{name}`");
    }
    for want in tessera_composites::wants() {
        let lost = tessera_composites::undeclared(want, &graphs, &sources);
        assert_eq!(lost, None, "rule `{}`", want.rule);
    }
}

/// The tests every model runs: `suite!(SPEC)`.
#[macro_export]
macro_rules! suite {
    ($spec:expr) => {
        const _: () = {
            $crate::scatter! {
                #[scatter($crate::SPECS)]
                static LISTED: &$crate::Spec = &$spec;
            }
        };

        #[test]
        fn traces() {
            $crate::traces(&$spec);
        }

        #[test]
        fn files() {
            $crate::files(&$spec);
        }

        #[test]
        fn faux_weights() {
            $crate::faux(&$spec);
        }

        #[test]
        fn faux_rules() {
            $crate::faux_rules(&$spec);
        }

        #[test]
        fn golden() {
            $crate::golden(&$spec);
        }

        #[test]
        fn steps() {
            $crate::steps(&$spec);
        }

        #[test]
        fn gpu() {
            $crate::gpu(&$spec);
        }

        #[test]
        fn shards() {
            $crate::shards(&$spec);
        }

        #[test]
        fn native() {
            $crate::native(&$spec);
        }
    };
}

/// The release graph survives JSON, verifies and has its sizes.
pub fn traces(spec: &Spec) {
    let g = (spec.release)();
    let back = Graph::from_json(&g.to_json()).unwrap();
    assert_eq!(back, g);
    tessera_graph::verify(&back).unwrap();
    let marked = |kind| g.regions.iter().filter(|r| r.kind == kind).count();
    for &(kind, n) in spec.regions {
        assert_eq!(marked(kind), n, "{} {kind:?} regions", spec.name);
    }
    for want in tessera_composites::wants() {
        let named = g.regions.iter().filter_map(|r| r.named.as_ref());
        if named.clone().any(|n| n.name == want.name) {
            let lost = tessera_composites::unmet(want, &[&g]);
            assert_eq!(lost, None, "{} composites", spec.name);
        }
    }
    let all: usize = spec.regions.iter().map(|(_, n)| n).sum();
    assert_eq!(g.regions.len(), all, "{} regions", spec.name);
    let count =
        |w: &tessera_graph::Weight| w.ty.shape.elements(&g.dims).unwrap().as_const().unwrap();
    let parameters: u64 = g.weights.iter().map(count).sum();
    assert_eq!(parameters, spec.parameters, "{} parameters", spec.name);
}

/// A real file's slices, from `tessera-eval --slices` output.
pub fn slices(json: &str) -> Vec<Slice> {
    let entries: Vec<serde_json::Value> = serde_json::from_str(json).unwrap();
    let slice = |e: &serde_json::Value| Slice {
        name: e["name"].as_str().unwrap().to_string(),
        shape: (e["shape"].as_array().unwrap().iter())
            .map(|n| n.as_u64().unwrap() as usize)
            .collect(),
        stored: Stored::parse(e["stored"].as_str().unwrap()).unwrap(),
    };
    entries.iter().map(slice).collect()
}

/// Every weight claims a slice of each real file.
pub fn files(spec: &Spec) {
    let rules = repo(spec.name).unwrap_or_default();
    for (manifest, graph) in spec.files {
        let g = graph();
        match resolve(&g, &slices(manifest), &[&rules]) {
            Ok(claims) => assert_eq!(claims.len(), g.weights.len()),
            Err(e) => panic!("{}: {e}", spec.name),
        }
    }
}

/// Rows the faux run feeds.
const ROWS: u64 = 8;
const FAUX: [(DimName, u64); 2] = [(Seqs, 1), (Context, ROWS)];

/// Faux weights and inputs for `g`, at the faux sizes.
fn faux_data(g: &Graph) -> (Vec<Tensor>, Vec<Tensor>) {
    let mut noise = Noise(17);
    let mut draw = |ty: &TensorType| fill(g, ty, &FAUX, &mut noise).unwrap();
    let weights: Vec<Tensor> = g.weights.iter().map(|w| draw(&w.ty)).collect();
    let ports = &g.entries[0].inputs;
    let inputs = ports.iter().map(|p| draw(&p.ty));
    (weights, inputs.collect())
}

/// `form` where a weight's rows hold whole blocks, else f32.
fn fitted(g: &Graph, form: &'static dyn Load) -> Pins {
    let mut pins = Pins::all(form);
    for w in &g.weights {
        let axes = &w.ty.shape.0;
        let last = axes.last().and_then(|e| e.value(&g.dims, &|_| None));
        if !last.is_none_or(|k| k.is_multiple_of(form.align() as u64)) {
            pins = pins.pin(&PathSeg::dotted(&w.path), F32_FORM);
        }
    }
    pins
}

/// One plan on the faux data against the interpreter.
fn faux_check(
    label: &str,
    g: &Graph,
    data: &(Vec<Tensor>, Vec<Tensor>),
    settings: &Settings,
    pins: &Pins,
    plan: Plan,
) -> Box<dyn Run> {
    let (weights, inputs) = data;
    // The interpreter sees the weights after their form's round trip.
    let mut kept = Vec::with_capacity(weights.len());
    for (t, w) in weights.iter().zip(&g.weights) {
        let form = pins.form(&w.path);
        let floats = form.roundtrip(t.floats().unwrap());
        kept.push(Tensor::f32(t.shape.clone(), floats));
    }
    let want = run(g, &kept, 0, inputs).unwrap();
    let mut runner = loaded(plan, g, &kept, settings);
    let feeds: Vec<View> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&feeds).unwrap().remove(0);
    let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let (off, cos) = (max_abs_diff(got, want) / scale, cosine_f32(got, want));
    eprintln!(
        "{label} on {}: off {off:.2e}, cos {cos:.7}",
        runner.device()
    );
    assert!(off < 1e-3 && cos > 0.9999, "{label}: off {off:e} cos {cos}");
    runner
}

/// Random weights on native CPU kernels, against the interpreter.
pub fn native(spec: &Spec) {
    let Some(small) = spec.small else { return };
    let g = small();
    let data = faux_data(&g);
    let cpu = Settings {
        backend: Pick::Cpu,
        ..host()
    };
    for form in ["f32", "bf16", "q8_0", "q4_0", "nvfp4"] {
        let device = Device::guess(&cpu).pinned(fitted(&g, named(form).unwrap()));
        // A form native kernels cannot plan is skipped.
        let Ok(plan) = lower(&g, 0, &FAUX, &device) else {
            continue;
        };
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let native = names.iter().filter(|n| n.starts_with("cpu_")).count();
        assert!(native > 0, "{}: no native kernels in {names:?}", spec.name);
        let label = format!("{} native as {form}", spec.name);
        let runner = faux_check(&label, &g, &data, &cpu, &device.pins, plan);
        let (compiled, made) = runner.compiled();
        assert_eq!(compiled, made, "{label}: every tree compiles");
    }
}

/// Random weights in every form: device against interpreter.
pub fn faux(spec: &Spec) {
    let Some(small) = spec.small else { return };
    let g = small();
    let data = faux_data(&g);
    let forms = ["f32", "bf16", "q8_0", "q4_0", "nvfp4"];
    for (settings, form) in runs().iter().flat_map(|s| forms.map(|f| (s, f))) {
        let device = Device::guess(settings).pinned(fitted(&g, named(form).unwrap()));
        let plan = lower(&g, 0, &FAUX, &device).unwrap();
        let label = format!("{} as {form}", spec.name);
        faux_check(&label, &g, &data, settings, &device.pins, plan);
    }
}

/// Faux weights as f32 and bf16, favoring each offered rule.
pub fn faux_rules(spec: &Spec) {
    let Some(small) = spec.small else { return };
    let g = small();
    let data = faux_data(&g);
    for settings in &runs() {
        for form in ["f32", "bf16"] {
            let pins = Pins::all(named(form).unwrap());
            let device = Device::guess(settings).pinned(pins.clone());
            let offered = select(&g, 0, &FAUX, &device).unwrap().offered;
            let plan = lower(&g, 0, &FAUX, &device).unwrap();
            let mut seen: Vec<Plan> = vec![plan.clone()];
            let label = format!("{} plain as {form}", spec.name);
            faux_check(&label, &g, &data, settings, &device.pins, plan);
            for rule in rules() {
                if !offered.contains(rule.name) {
                    continue;
                }
                let device = Device::guess(settings)
                    .favoring(rule.name)
                    .pinned(pins.clone());
                let plan = lower(&g, 0, &FAUX, &device).unwrap();
                // Equal plans run once.
                if seen.contains(&plan) {
                    continue;
                }
                seen.push(plan.clone());
                let label = format!("{} favoring {} as {form}", spec.name, rule.name);
                faux_check(&label, &g, &data, settings, &device.pins, plan);
            }
        }
    }
}
