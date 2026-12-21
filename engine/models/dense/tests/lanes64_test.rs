//! Lowering and host runs at 64 lanes.

use std::collections::BTreeSet;
use tessera_graph::{DimName, Graph, Size};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::Recipe;
use tessera_lower::rule::Propose;
use tessera_lower::{
    ByBackend, Device, Draft, Kernel, Launch, Limits, Needs, Platform, Rule, Settings, Source,
    Step, T, Tree, lower,
};
use tessera_models_core::preset;
// Links the presets this test names.
use tessera_models_dense as _;
use tessera_models_encoders as _;
use tessera_models_moe as _;
use tessera_rules as _;
use tessera_run_device::testing::{host, lockstep};
use tessera_testkit::{Noise, weights};

const PRESETS: &[&str] = &[
    "qwen2",
    "qwen3",
    "smollm2",
    "granite",
    "qwen4_dense",
    "deepseek",
    "glm53",
    "hy4",
    "inkling2",
    "gemma4",
    "qwen35",
    "nanogpt",
    "eg2",
    "tagger",
    "qwen3_vl_vision",
    "qwen3_vl_text",
];

#[derive(Debug)]
struct Stub(&'static str);

impl Kernel for Stub {
    fn name(&self) -> &'static str {
        self.0
    }
    fn source(&self) -> Source {
        Source::Fixed {
            text: ByBackend::default(),
            entry: self.0,
        }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
    fn needs(&self) -> Needs {
        Needs::NONE
    }
    fn guess(&self) -> f64 {
        1e3
    }
}

/// Covers any inner node, so lowering goes on.
struct Cover;

impl Propose for Cover {
    fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        let node = tree.node(at);
        if node.args.is_empty() {
            return None;
        }
        let name: &'static str = Box::leak(format!("stop:{:?}", node.term).into());
        let len = tree.elements(at);
        Some(vec![Draft::new(Stub(name), node.args.clone(), len)])
    }
}

fn rocm(lanes: usize) -> Device {
    let mut plat = Platform::assumed(Limits {
        lanes,
        group_bytes: 64 * 1024,
        compiler: true,
        ..Limits::assumed()
    });
    plat.backend = "rocm".into();
    plat.arch = "gfx1151".into();
    plat.name = "Radeon 8060S Graphics".into();
    plat.units = 20;
    plat.bandwidth = 64e9;
    Device::guess(&Settings::default()).on(plat)
}

fn sizes(g: &Graph, rows: u64) -> Vec<(DimName, u64)> {
    let mut out = Vec::new();
    for d in &g.dims {
        let Size::Bounded(max) = d.size else {
            continue;
        };
        let size = match d.name {
            DimName::Seqs | DimName::Segments => 1,
            DimName::Rows => rows.min(max),
            DimName::Context => max.min(256),
            _ => max,
        };
        out.push((d.name, size));
    }
    out
}

#[test]
fn wide_stops() {
    let device = rocm(64).adding(Rule::made("stop_cover", "lanes64_test", Cover));
    let narrow = rocm(32);
    let mut stops = BTreeSet::new();
    for name in PRESETS {
        let p = preset::named(name).unwrap();
        let mut graphs = Vec::new();
        if let Some(f) = p.small {
            graphs.push(("small", f(), [1, 64]));
        }
        if let Some(f) = p.step {
            graphs.push(("step", f(512), [1, 256]));
        }
        if let Some(f) = p.forward {
            graphs.push(("forward", f(512), [64, 256]));
        }
        for (kind, g, rows) in graphs {
            for r in rows {
                let at = sizes(&g, r);
                // Lower on `narrow` only when needed: it is slow.
                let Ok(plan) = lower(&g, 0, &at, &device) else {
                    assert!(lower(&g, 0, &at, &narrow).is_err(), "{name} {kind} {r}");
                    continue;
                };
                let mut found = Vec::new();
                for step in &plan.steps {
                    if let Some(term) = step.kernel.name().strip_prefix("stop:") {
                        found.push(format!("{name} {kind} {term}"));
                    }
                }
                if !found.is_empty() && lower(&g, 0, &at, &narrow).is_ok() {
                    stops.extend(found);
                }
            }
        }
    }
    assert!(stops.is_empty(), "{stops:?}");
}

/// Token, position and sequence feeds for stepper rows.
fn step_feeds(rows: &[(u32, u32, u32)]) -> Vec<Tensor> {
    let n = rows.len();
    vec![
        Tensor::u32(vec![n], rows.iter().map(|r| r.1).collect()),
        Tensor::u32(vec![n], rows.iter().map(|r| r.2).collect()),
        Tensor::u32(vec![n], rows.iter().map(|r| r.0).collect()),
    ]
}

/// Fails unless `got` is near `want`, by the largest value.
fn close(got: &[f32], want: &[f32], name: &str, rule: &str) {
    let top = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-3 * top, "{name} {rule}: {g} vs {w}");
    }
    assert_eq!(got.len(), want.len());
}

/// Rules favored in turn, so their kernels run.
const WIDE_RULES: &[&str] = &[
    "",
    "hadamard",
    "tiled",
    "lane_norm",
    "add_rms_norm",
    "lane_softmax",
    "lanes",
    "stacked",
    "mla_kv_scatter",
    "kv_norm_scatter",
    "lane_l2_clip",
    "lane_sum",
    "indexer",
    "listed_fused",
    "rms_norm",
    "layer_norm",
    "pair_rms_concat",
];

/// The 64-lane kernels of `name` that match the interpreter.
fn wide_run(name: &str) -> Vec<&'static str> {
    let settings = Settings {
        host_lanes: 64,
        ..host()
    };
    let mut ran = BTreeSet::new();
    {
        let g = (preset::named(name).unwrap().small.unwrap())();
        let w = weights(&g, &mut Noise(19));
        let inputs = step_feeds(&[(0, 3, 0), (1, 7, 0)]);
        let want = run_kept(&g, &w, &mut Store::default(), 0, &inputs).unwrap();
        let sizes = [
            (DimName::Seqs, 4),
            (DimName::Rows, 2),
            (DimName::Context, 16),
        ];
        let feeds: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let mut seen = BTreeSet::new();
        for rule in WIDE_RULES {
            let recipe = Recipe {
                favor: (!rule.is_empty()).then(|| (*rule).into()),
                require_favored: !rule.is_empty(),
                ..Recipe::default()
            };
            let device = Device::guess(&settings).with(&recipe);
            let Ok(plan) = lower(&g, 0, &sizes, &device) else {
                continue;
            };
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            if !seen.insert(names.clone()) {
                continue;
            }
            for open in [tessera_run::open, lockstep] {
                let mut runner = open(plan.clone(), &settings).unwrap();
                for (at, weight) in w.iter().enumerate() {
                    runner.load(at as u32, weight.view()).unwrap();
                }
                let got = runner.run(&feeds).unwrap();
                assert_eq!(got.len(), want.len());
                for (got, want) in got.iter().zip(&want) {
                    match want.floats() {
                        Ok(want) => close(got.floats().unwrap(), want, name, rule),
                        Err(_) => assert_eq!(got.indices().unwrap(), want.indices().unwrap()),
                    }
                }
            }
            for step in &plan.steps {
                if step.kernel.needs().lanes == 64 {
                    ran.insert(step.kernel.name());
                }
            }
        }
    }
    ran.into_iter().collect()
}

/// A preset's 64-lane host run and the kernels it covers.
macro_rules! wide_host {
    ($($test:ident: $preset:literal => $ran:expr;)*) => {$(
        #[test]
        fn $test() {
            assert_eq!(wide_run($preset), $ran);
        }
    )*};
}

wide_host! {
    wide_glm53: "glm53" => ["hadamard", "indexer_warp", "lane_add3_norm", "lane_add3_norm_save", "lane_add_norm_save", "lane_center", "lane_layer_bias", "lane_norm", "lanes", "listed_attend", "mla_kv_scatter", "stacked_lanes", "tiled_64x64"];
    wide_qwen3: "qwen3" => ["lane_add_norm", "lane_add_norm_save", "lane_norm", "lanes", "listed_attend", "norm_rope", "tiled_64x64"];
    wide_granite: "granite" => ["lane_add_norm", "lane_add_norm_save", "lane_norm", "lane_softmax", "lanes", "listed_attend", "tiled_64x64"];
    wide_inkling2: "inkling2" => ["l2_clip_scatter", "lane_add_norm", "lane_add_rms", "lane_add_rms_save", "lane_norm", "lane_rms", "lane_softmax", "lanes", "listed_attend", "pair_lane_rms", "rms_scatter", "tiled_64x64"];
    wide_deepseek: "deepseek" => ["lane_add_norm", "lane_add_norm_save", "lane_norm", "lanes", "listed_attend", "mla_kv_scatter", "stacked_lanes", "tiled_64x64"];
    wide_gemma4: "gemma4" => ["lane_add_norm_save", "lane_norm", "lane_rms", "lanes", "listed_attend", "norm_rope", "post_norm_add", "post_norm_add_norm", "rms_scatter", "tiled_64x64"];
}
