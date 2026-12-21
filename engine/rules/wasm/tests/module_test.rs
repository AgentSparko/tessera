//! Modules from text: a matmul, regions, and bad modules.

// The linked rules the module's rules compete with.
use tessera_kernels as _;
use tessera_linear as _;

use serde_json::{Value, json};
use tessera_graph::DimName::{Context, Ffn, Hidden, Rows, Seqs};
use tessera_graph::Parts;
use tessera_graph::{Act, Composite};
use tessera_graph_passes::shard;
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{
    Arg, Backend, Cache, Cluster, Collective, Device, Extent, Limits, Plan, Platform, Rule, Shape,
    Source, lower,
};
use tessera_run::{Loopback, Run};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, graphs, max_abs_diff};
use tessera_trace::{DType, Dim, EntryKind, Graph, Linear, Model, Port, Role, TensorType, Weights};

#[derive(Weights)]
struct Layer {
    #[shape(Hidden, Ffn)]
    w: Linear,
}

/// `a = x w`, then `silu(a) * a` as a region.
fn graph(region: bool) -> Graph {
    sized(region, 64, 32)
}

/// A model of `hidden` by `ffn`, with weights and rows.
fn traced<W: Weights>(hidden: u64, ffn: u64) -> (Model, W, tessera_trace::Tensor) {
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Hidden, hidden),
        Dim::fixed(Ffn, ffn),
    ]);
    let w: W = tessera_trace::declare(&m);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let role = Role::Logits;
    let [x] = m.entry(EntryKind::Forward, [Port { role, ty }]);
    (m, w, x)
}

fn sized(region: bool, hidden: u64, ffn: u64) -> Graph {
    let (m, w, x) = traced::<Layer>(hidden, ffn);
    if !region {
        return m.finish([(Role::Logits, &x.matmul(&w.w))]);
    }
    let [y] = m.composite(Composite::Mlp, || {
        let a = x.matmul(&w.w);
        [a.act(Act::Silu).mul(&a)]
    });
    m.finish([(Role::Logits, &y)])
}

const GEMM_METAL: &str = concat!(
    "#include <metal_stdlib>\nusing namespace metal;\n",
    "kernel void gemm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], ",
    "device float* y [[buffer(2)]], constant uint& m [[buffer(3)]], constant uint& n [[buffer(4)]], ",
    "constant uint& k [[buffer(5)]], uint2 g [[threadgroup_position_in_grid]], ",
    "uint2 t [[thread_position_in_threadgroup]]) {\n  uint col = g.x * 32 + t.x, row = g.y;\n",
    "  if (row >= m || col >= n) return;\n  float s = 0;\n",
    "  for (uint i = 0; i < k; i++) s += x[row * k + i] * w[col * k + i];\n  y[row * n + col] = s;\n}",
);
const GEMM_CUDA: &str = concat!(
    "extern \"C\" __global__ void gemm(const float* x, const float* w, float* y, ",
    "unsigned m, unsigned n, unsigned k) {\n  unsigned col = blockIdx.x * 32 + threadIdx.x, row = blockIdx.y;\n",
    "  if (row >= m || col >= n) return;\n  float s = 0;\n",
    "  for (unsigned i = 0; i < k; i++) s += x[row * k + i] * w[col * k + i];\n  y[row * n + col] = s;\n}",
);
const ACT_METAL: &str = concat!(
    "#include <metal_stdlib>\nusing namespace metal;\n",
    "kernel void act(device const float* a [[buffer(0)]], device float* y [[buffer(1)]], ",
    "constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {\n",
    "  if (i >= n) return;\n  float v = a[i];\n  y[i] = v / (1.0f + exp(-v)) * v;\n}",
);
const ACT_CUDA: &str = concat!(
    "extern \"C\" __global__ void act(const float* a, float* y, unsigned n) {\n",
    "  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n",
    "  if (i >= n) return;\n  float v = a[i];\n  y[i] = v / (1.0f + expf(-v)) * v;\n}",
);

/// The version these modules speak.
const ABI: u32 = 6;

/// `kernels`, and one rule at `site`.
fn declare(abi: u32, site: &str, kernels: Value) -> Value {
    json!({"abi": abi, "kernels": kernels, "rules": [{"name": format!("wasm_{site}"), "site": site}]})
}

/// The matmul kernels, and one rule at `site`.
fn manifest(abi: u32, site: &str) -> Value {
    declare(
        abi,
        site,
        json!([
            {"name": "wasm_gemm", "entry": "gemm", "metal": GEMM_METAL, "cuda": GEMM_CUDA},
            {"name": "wasm_act", "entry": "act", "metal": ACT_METAL, "cuda": ACT_CUDA},
        ]),
    )
}

/// `x w` over 4 rows. Rows are read at launch.
fn gemm(reads: Value, n: usize, k: usize) -> Value {
    json!({"kernel": "wasm_gemm", "reads": reads, "len": 4 * n, "counts": [{"dim": "Rows"}, n, k],
        "shape": {"grid": {"across": n.div_ceil(32), "down": 4, "threads": 32}}, "work": 4 * n * k, "guess": 1e-15})
}

/// The plain `x w` of `graph`.
fn matmul() -> Value {
    gemm(json!([0, 1]), 32, 64)
}

/// `silu(a) * a` over 4 rows of `n`.
fn act(a: Value, n: usize) -> Value {
    json!({"kernel": "wasm_act", "reads": [a], "len": 4 * n, "counts": [{"dim": "Rows", "mul": n}],
        "shape": {"line": 4 * n}, "work": 4 * n, "guess": 1e-15})
}

/// A WAT string literal holding `text`.
fn quoted(text: &str) -> String {
    let text = text.replace('\\', "\\\\").replace('"', "\\\"");
    text.replace('\n', "\\n")
}

/// A module whose `manifest` and `propose` return fixed JSON.
fn module(manifest: &Value, offer: &Value, body: &str) -> Vec<u8> {
    counted(manifest, offer, body, "")
}

/// `module` with `propose` code. `$n` counts calls.
fn counted(manifest: &Value, offer: &Value, body: &str, propose: &str) -> Vec<u8> {
    let (manifest, offer) = (manifest.to_string(), offer.to_string());
    let packed = |at: u64, text: &str| (at << 32) | text.len() as u64;
    let wat = format!(
        "(module (memory (export \"memory\") 1) (global $n (mut i32) (i32.const 0)) \
        (data (i32.const 0) \"{}\") (data (i32.const 16384) \"{}\") \
        (func (export \"alloc\") (param i32) (result i32) (i32.const 32768)) \
        (func (export \"manifest\") (result i64) {body} (i64.const {})) \
        (func (export \"propose\") (param i32 i32) (result i64) \
        (global.set $n (i32.add (global.get $n) (i32.const 1))) {propose} (i64.const {})))",
        quoted(&manifest),
        quoted(&offer),
        packed(0, &manifest),
        packed(16384, &offer),
    );
    wat::parse_str(wat).unwrap()
}

fn load(site: &str, offer: Value) -> &'static Rule {
    tessera_wasm::load(&module(&manifest(ABI, site), &offer, "")).unwrap()[0]
}

/// A device with a compiler, so lowering runs on CPU.
fn compiling() -> Device {
    let mut device = Device::default();
    device.platform = Platform::assumed(Limits::assumed()).into();
    device
}

fn rules(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.rule).collect()
}

#[test]
fn module_matmul_wins() {
    let rule = load("matmul", json!([matmul()]));
    let plan = lower(&graph(false), 0, &[(Rows, 4)], &compiling().adding(rule)).unwrap();
    assert_eq!(rules(&plan), ["wasm_matmul"]);
    // The host lacks a compiler.
    let host = Device::guess(&host()).adding(rule);
    let plain = lower(&graph(false), 0, &[(Rows, 4)], &host).unwrap();
    assert!(!rules(&plain).contains(&"wasm_matmul"));
    let step = &plan.steps[0];
    let Source::Fixed { entry, text } = step.kernel.source() else {
        panic!("module kernels are fixed text");
    };
    assert!(entry == "gemm" && text[Backend::Cuda].contains("extern \"C\""));
    // CUDA text also serves HIP.
    assert_eq!(text[Backend::Rocm], text[Backend::Cuda]);
    // Rows are fixed here, so the count is plain.
    let launch = &step.kernel.launches(step)[0];
    let counts: Vec<u32> = launch.args[3..].iter().filter_map(Arg::u32).collect();
    assert_eq!(counts, [4, 32, 64]);
    let grid = Shape::Grid {
        across: 1,
        down: 4,
        threads: 32,
    };
    assert_eq!(launch.shape, grid);
}

/// A layer returns `silu(a) * a`, then `a = x w`.
fn layer() -> Graph {
    let (m, w, x) = traced::<Layer>(64, 32);
    let [y, a] = m.composite(Composite::Layer, || {
        let a = x.matmul(&w.w);
        let [y] = m.composite(Composite::Mlp, || [a.act(Act::Silu).mul(&a)]);
        [y, a]
    });
    m.finish([(Role::Logits, &y.add(&a))])
}

#[test]
fn module_layer_wins() {
    let g = layer();
    let mut offers = [matmul(), act(json!({"draft": 0}), 32)];
    (offers[0]["writes"], offers[1]["writes"]) = (json!(1), json!(0));
    let rule = load("layer", json!(offers));
    let mut cache = Cache::default();
    let device = compiling().adding(rule);
    let (plan, _) = cache.upto(&g, 0, &[(Rows, 4)], &[Rows], &device).unwrap();
    assert_eq!(&rules(plan)[..2], ["wasm_layer", "wasm_layer"]);
    // The act reads the draft. The add reads both outputs.
    let [a, y] = [0, 1].map(|i| plan.steps[i].write);
    assert_eq!(plan.steps[1].reads, [a]);
    assert!(plan.steps[2..].iter().any(|s| s.reads == [y, a]));
    // Rows read at launch stay sizes until then.
    let act = &plan.steps[1];
    let size = &act.kernel.launches(act)[0].args[2];
    assert!(
        matches!(size, Arg::Size(Extent::Dim { mul: 32, .. })),
        "{size:?}"
    );
}

const ADD_METAL: &str = concat!(
    "#include <metal_stdlib>\nusing namespace metal;\n",
    "kernel void add(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], ",
    "device float* y [[buffer(2)]], constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {\n",
    "  if (i < n) y[i] = a[i] + b[i];\n}",
);
const ADD_CUDA: &str = concat!(
    "extern \"C\" __global__ void add(const float* a, const float* b, float* y, unsigned n) {\n",
    "  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n  if (i < n) y[i] = a[i] + b[i];\n}",
);

#[derive(Weights)]
struct Split {
    #[shape(Hidden, Ffn)]
    up: Linear,
    #[shape(Ffn, Hidden)]
    down: Linear,
}

/// A residual MLP layer, to split over two ranks.
fn split_layer() -> Graph {
    let (m, w, x) = traced::<Split>(64, 32);
    let [y] = m.composite(Composite::Layer, || {
        let a = x.matmul(&w.up);
        [x.add(&a.act(Act::Silu).mul(&a).matmul(&w.down))]
    });
    m.finish([(Role::Logits, &y)])
}

/// The layer split over two ranks.
fn sharded() -> Graph {
    let split = shard(&split_layer(), &Parts::even(2)).unwrap();
    split.graph.wired(tessera_graph::DType::F32)
}

/// Each rank's half of the layer, summed by the engine.
fn halves_module(down: Value) -> (Value, Value) {
    let kernels = json!([
        {"name": "wasm_gemm", "entry": "gemm", "metal": GEMM_METAL, "cuda": GEMM_CUDA},
        {"name": "wasm_act", "entry": "act", "metal": ACT_METAL, "cuda": ACT_CUDA},
        {"name": "wasm_add", "entry": "add", "metal": ADD_METAL, "cuda": ADD_CUDA},
    ]);
    let add = json!({
        "kernel": "wasm_add", "reads": [0, {"draft": 3}], "len": 256,
        "counts": [{"dim": "Rows", "mul": 64}], "shape": {"line": 256},
        "work": 256, "guess": 1e-15,
    });
    let up = gemm(json!([0, 1]), 16, 64);
    let act = act(json!({"draft": 0}), 16);
    let offers = json!([up, act, down, {"all_reduce": 2}, add]);
    (declare(ABI, "layer", kernels), offers)
}

fn halves() -> &'static Rule {
    let (manifest, offers) = halves_module(gemm(json!([{"draft": 1}, 2]), 64, 16));
    tessera_wasm::load(&module(&manifest, &offers, "")).unwrap()[0]
}

/// Both ranks' plans of `g`, with `rule`.
fn ranks(g: &Graph, device: Device, rule: &'static Rule) -> [Plan; 2] {
    let device = device.adding(rule).zoned(Cluster::two("a", "b"));
    let device = device.ranked(vec![0, 1]);
    [0, 1].map(|r| lower(g, 0, &[(Rows, 4)], &device.clone().as_rank(r)).unwrap())
}

/// Noise of `shape`.
fn drawn(draws: &mut Noise, shape: Vec<usize>) -> Tensor {
    let len = shape.iter().product();
    Tensor::f32(shape, (0..len).map(|_| draws.draw()).collect())
}

#[test]
fn module_sums_shards() {
    let (g, sharded) = (split_layer(), sharded());
    let rule = halves();
    for plan in ranks(&sharded, compiling(), rule) {
        assert!(rules(&plan).iter().all(|r| *r == "wasm_layer"));
        assert_eq!(plan.steps[3].kernel.name(), "all_reduce");
    }
    let mut draws = Noise(7);
    let [up, down, x] = [vec![32, 64], vec![64, 32], vec![4, 64]].map(|s| drawn(&mut draws, s));
    let weights = [up, down];
    let want = tessera_interp::run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
    // Only a GPU runs fixed text.
    for settings in runs().iter().filter(|s| s.gpu().is_some()) {
        let plans = ranks(&sharded, Device::guess(settings), rule);
        let mut ranks = Loopback::open(&plans, settings).unwrap();
        for (at, w) in weights.iter().enumerate() {
            ranks.load(at as u32, w.view()).unwrap();
        }
        let got = ranks.run(&[x.view()]).unwrap().remove(0);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(off < 1e-4, "{:?}: off by {off:e}", settings.gpu());
    }
}

#[test]
fn module_runs_resident() {
    let sharded = sharded();
    let text = "extern \"C\" __global__ void whole(const void* t) {}";
    let kernels = json!([{"name": "wasm_whole", "entry": "whole", "cuda": text}]);
    let whole = json!({
        "kernel": "wasm_whole", "reads": [0, 1, 2], "len": 256,
        "counts": [{"dim": "Rows"}], "shape": {"line": 1}, "work": 256, "guess": 1e-15,
        "resident": {"threads": 128, "scratch": 1024, "lanes": ["sum", "sum_bf16"]},
    });
    let bytes = module(&declare(ABI, "layer", kernels), &json!([whole]), "");
    let rule = tessera_wasm::load(&bytes).unwrap()[0];
    for plan in ranks(&sharded, compiling(), rule) {
        // One grid, and the sum runs inside it.
        let [step] = &plan.steps[..] else {
            panic!("{:?}", rules(&plan));
        };
        let resident = step.kernel.resident().unwrap();
        assert_eq!((resident.threads, resident.scratch), (128, 1024));
        assert_eq!(resident.lanes, [Collective::Sum, Collective::SumBf16]);
        // Three reads and the output, then the row count.
        assert_eq!(step.launches()[0].args.len(), 5);
    }
}

#[test]
fn module_reads_parts() {
    let whole = json!({
        "kernel": "wasm_gemm", "len": 512,
        "reads": [0, {"part": [1, 0]}, {"part": [1, 1]}, {"part": [1, 2]}],
        "shape": {"line": 512}, "work": 512, "guess": 1e-15,
    });
    let rule = load("mlp", json!([whole]));
    let rotated = tessera_lower::form::named("trellis_k4_rot").unwrap();
    let device = Device::default()
        .adding(rule)
        .pinned(tessera_lower::Pins::all(rotated));
    let plan = lower(&sized(true, 128, 128), 0, &[(Rows, 4)], &device).unwrap();
    assert_eq!(rules(&plan), ["wasm_mlp"]);
    // Codes, `suh`, then `svh`, in the offer's order.
    let parts: Vec<_> = (0..3).map(|p| plan.weights[p].slot).collect();
    assert_eq!(
        plan.weights.iter().map(|w| w.part).collect::<Vec<_>>(),
        [Some(0), Some(1), Some(2)]
    );
    assert_eq!(plan.steps[0].reads[1..], parts);
}

#[test]
fn bad_modules_fail() {
    let offer = json!([matmul()]);
    let newer = module(&manifest(ABI + 1, "matmul"), &offer, "");
    assert!(matches!(
        tessera_wasm::load(&newer),
        Err(tessera_wasm::Error::Abi(7))
    ));
    // An endless loop runs out of fuel.
    let spin = module(&manifest(ABI, "matmul"), &offer, "(loop (br 0))");
    assert!(matches!(
        tessera_wasm::load(&spin),
        Err(tessera_wasm::Error::Wasm(_))
    ));
    let imports = r#"(module (import "env" "f" (func)) (memory (export "memory") 1))"#;
    let imports = wat::parse_str(imports).unwrap();
    assert!(matches!(
        tessera_wasm::load(&imports),
        Err(tessera_wasm::Error::Wasm(_))
    ));
}

/// An attention region appends K and V and sums them.
fn kept_graph() -> Graph {
    let bounded = [
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 16),
        Dim::bounded(Context, 16),
    ];
    graphs::appended(&bounded, 16)
}

/// Writes K and V rows at their slots and positions.
const PUT: &str = concat!(
    "KERNEL put(BUF(const float*, k, 0), BUF(const float*, v, 1), BUF(const uint*, slots, 2), ",
    "BUF(const uint*, positions, 3), BUF(float*, keys, 4), BUF(float*, values, 5), BUF(float*, done, 6), ",
    "ARG(rows, 7), ARG(width, 8), TAIL(9) INDEX) {\n  if (i >= rows * width) return;\n",
    "  uint r = i / width, j = i % width, at = ROW(slots[r], positions[r]);\n",
    "  keys[at * width + j] = k[i];\n  values[at * width + j] = v[i];\n}",
);

/// Sums K and V for every slot and position.
const SUM: &str = concat!(
    "KERNEL sum(BUF(const float*, keys, 0), BUF(const float*, values, 1), BUF(float*, out, 2), ",
    "ARG(seqs, 3), ARG(ctx, 4), ARG(width, 5), TAIL(6) INDEX) {\n  if (i >= seqs * ctx * width) return;\n",
    "  uint j = i % width, p = (i / width) % ctx, s = i / (width * ctx), at = ROW(s, p);\n",
    "  out[i] = keys[at * width + j] + values[at * width + j];\n}",
);

/// Metal and CUDA spellings of the macros the kernels use.
fn spelled(paged: bool) -> [String; 2] {
    let row = match paged {
        true => "#define ROW(s, p) ((table[(s) * kept + ((p) >> 4)] << 4) | ((p) & 15u))",
        false => "#define ROW(s, p) ((s) * kept + (p))",
    };
    let tail = match paged {
        true => "#define TAIL(b) BUF(const uint*, table, b), ARG(kept, b + 1)",
        false => "#define TAIL(b) ARG(kept, b)",
    };
    let metal = "#include <metal_stdlib>\nusing namespace metal;\n#define KERNEL kernel void\n\
#define BUF(t, n, b) device t n [[buffer(b)]]\n#define ARG(n, b) constant uint& n [[buffer(b)]]\n\
#define INDEX , uint i [[thread_position_in_grid]]\n#define START";
    let cuda = "typedef unsigned uint;\n#define KERNEL extern \"C\" __global__ void\n\
#define BUF(t, n, b) t n\n#define ARG(n, b) uint n\n#define INDEX\n\
#define START uint i = blockIdx.x * blockDim.x + threadIdx.x;";
    [metal, cuda].map(|head| format!("{head}\n{tail}\n{row}\n"))
}

fn kept_kernels(paged: bool) -> Value {
    let [metal, cuda] = spelled(paged);
    let start = |text: &str| text.replacen(") {\n", ") {\n  START\n", 1);
    json!([
        {"name": "wasm_put", "entry": "put", "metal": format!("{metal}{}", start(PUT)),
         "cuda": format!("{cuda}{}", start(PUT))},
        {"name": "wasm_sum", "entry": "sum", "metal": format!("{metal}{}", start(SUM)),
         "cuda": format!("{cuda}{}", start(SUM))},
    ])
}

/// Inputs 0, 3, 1 and 2: K, V, slots, positions.
fn put() -> Value {
    json!({"kernel": "wasm_put", "reads": [0, 3, 1, 2, {"kept": 0}, {"kept": 1}], "len": 1,
        "counts": [{"dim": "Rows"}, 16], "shape": {"line": 256}, "work": 64, "guess": 1e-15})
}

/// K plus V over `ctx` positions of all four slots.
fn sum(ctx: usize) -> Value {
    let len = 4 * ctx * 16;
    json!({"kernel": "wasm_sum", "reads": [{"kept": 0}, {"kept": 1}], "len": len,
        "counts": [{"dim": "Seqs"}, {"dim": "Context"}, 16], "shape": {"line": len}, "work": len, "guess": 1e-15})
}

/// The rule for `layout`, its offers sized for `ctx` positions.
fn attention(layout: &dyn Layout, ctx: usize) -> &'static Rule {
    let kernels = kept_kernels(layout.page().is_some());
    let offers = json!([put(), sum(ctx)]);
    let bytes = module(&declare(ABI, "attention", kernels), &offers, "");
    tessera_wasm::load(&bytes).unwrap()[0]
}

/// The plan for one launch of `ctx` positions.
fn kept_plan(device: Device, layout: &'static dyn Layout, ctx: usize) -> Plan {
    let mut device = device.adding(attention(layout, ctx));
    device.kept = layout;
    let sizes = [(Seqs, 4), (Rows, 4), (Context, ctx as u64)];
    lower(&kept_graph(), 0, &sizes, &device).unwrap()
}

#[test]
fn module_attention_writes_kept() {
    // Each launch fills two positions of both slots, in order.
    let launches: [[(u32, u32); 4]; 2] = [
        [(0, 0), (0, 1), (1, 0), (1, 1)],
        [(0, 2), (0, 3), (1, 2), (1, 3)],
    ];
    let layouts: [&'static dyn Layout; 2] = [kept::DENSE, &kept::PAGED16];
    for layout in layouts {
        let plan = kept_plan(compiling(), layout, 4);
        assert_eq!(rules(&plan), ["wasm_attention", "wasm_attention"]);
        assert_eq!(plan.kept.len(), 2);
        // Only a GPU runs fixed text.
        for settings in runs().iter().filter(|s| s.gpu().is_some()) {
            let (mut store, mut draws) = (Store::default(), Noise(9));
            let mut runner: Option<Box<dyn Run>> = None;
            for (i, rows) in launches.iter().enumerate() {
                let plan = kept_plan(Device::guess(settings), layout, 2 * i + 2);
                let table = plan.table;
                let r = match &mut runner {
                    Some(r) => {
                        r.replan(&plan).unwrap();
                        r
                    }
                    None => runner.insert(tessera_run::open(plan, settings).unwrap()),
                };
                // Reversed pages: every row lies away from its dense place.
                if let Some(table) = table {
                    let pages = (0..table.len as u32).rev().flat_map(u32::to_le_bytes);
                    r.held_mut()
                        .upload(table, &pages.collect::<Vec<u8>>())
                        .unwrap();
                }
                let noise = |draws: &mut Noise| (0..64).map(|_| draws.draw()).collect();
                let inputs = [
                    Tensor::f32(vec![4, 16], noise(&mut draws)),
                    Tensor::f32(vec![4, 16], noise(&mut draws)),
                    Tensor::u32(vec![4], rows.iter().map(|r| r.0).collect()),
                    Tensor::u32(vec![4], rows.iter().map(|r| r.1).collect()),
                ];
                let want = run_kept(&kept_graph(), &[], &mut store, 0, &inputs).unwrap();
                let views: Vec<_> = inputs.iter().map(|t| t.view()).collect();
                let got = r.run(&views).unwrap().remove(0);
                let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(
                    off < 1e-6,
                    "{layout:?} launch {i} on {}: off by {off:e}",
                    r.device()
                );
            }
        }
    }
}

/// A module of `kernel`, `files` and a matmul offer.
fn guest(
    kernel: tessera_guest::site::Kernel,
    files: Vec<tessera_guest::site::File>,
) -> Result<&'static Rule, tessera_wasm::Error> {
    use tessera_guest::site::{self, Count, Kind, Manifest, Offer, Place};
    let manifest = Manifest {
        abi: tessera_guest::ABI,
        kernels: vec![kernel],
        rules: vec![site::Rule {
            name: "wasm_matmul",
            site: Kind::Matmul,
        }],
        graph: false,
        files,
        knobs: vec![],
    };
    let rows = Count::Dim {
        dim: "Rows".into(),
        mul: 1,
    };
    let offer = Offer {
        kernel: "wasm_gemm",
        reads: vec![Place::Read(0), Place::Read(1)],
        len: 128,
        counts: vec![rows, Count::Fixed(32), Count::Fixed(64)],
        shape: site::Shape::Line(128),
        work: 8192.0,
        guess: 1e-15,
        writes: None,
        resident: None,
        defines: vec![],
    };
    Ok(tessera_wasm::load(&module(&json!(manifest), &json!([offer]), ""))?[0])
}

#[test]
fn module_flattens_imports() {
    use tessera_guest::site::{File, imports};
    let kernel = || imports("wasm_gemm", "gemm", "gemm.kernel");
    let main = || File {
        path: "gemm.kernel",
        text: "#include <tessera/1/grid>\n#include \"row.h\"\nint body;\n",
    };
    let row = |text| File {
        path: "row.h",
        text,
    };
    let rule = guest(kernel(), vec![main(), row("int row;\n")]).unwrap();
    let plan = lower(&graph(false), 0, &[(Rows, 4)], &compiling().adding(rule)).unwrap();
    let Source::Fixed { text, .. } = plan.steps[0].kernel.source() else {
        panic!("module kernels are fixed text");
    };
    // Metal has no grid barrier.
    assert!(text[Backend::Metal].is_empty());
    for (backend, define) in [
        (Backend::Cuda, "TESSERA_CUDA"),
        (Backend::Rocm, "TESSERA_HIP"),
    ] {
        let text = text[backend];
        assert!(text.starts_with(&format!("#define {define} 1\n")), "{text}");
        assert!(text.contains("int row;") && !text.contains("#include <tessera"));
    }
    let late = row("int row;\n#include \"x.h\"\n");
    let refused = guest(kernel(), vec![main(), late]).unwrap_err();
    assert_eq!(
        refused.to_string(),
        "row.h:2: includes belong in the block at the top"
    );
}

/// The first site record from lowering `g` over `rows`.
fn dumped(manifest: &Value, offers: &Value, g: &Graph, rows: u64, device: Device) -> Value {
    let dir = tessera_testkit::scratch(&format!("wasm-dump-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let dump = dir.join("sites.jsonl");
    let trace = tessera_wasm::Trace {
        dump: Some(dump.clone()),
        favor: None,
    };
    let loaded = tessera_wasm::Module::open_with(&module(manifest, offers, ""), trace).unwrap();
    let _ = lower(g, 0, &[(Rows, rows)], &device.adding(loaded.rules[0])).unwrap();
    let text = std::fs::read_to_string(&dump).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    serde_json::from_str(text.lines().next().unwrap()).unwrap()
}

#[test]
fn ask_carries_config() {
    let (man, offers) = (manifest(ABI, "matmul"), json!([matmul()]));
    let without = dumped(&man, &offers, &graph(false), 4, compiling());
    assert_eq!(without["ask"].get("config"), None);
    let cfg = compiling().configured(r#"{"hidden": 64}"#);
    let with = dumped(&man, &offers, &graph(false), 4, cfg);
    assert_eq!(with["ask"]["config"], json!({"hidden": 64}));
}

#[test]
fn bad_offers_pinpoint_reason() {
    let mut bad_kernel = matmul();
    bad_kernel["kernel"] = json!("missing_gemm");
    let mut bad_read = matmul();
    bad_read["reads"] = json!([0, 9]);
    let mut bad_draft = act(json!({"draft": 3}), 32);
    bad_draft["len"] = json!(128);
    let mut dup_a = matmul();
    let mut dup_b = act(json!({"draft": 0}), 32);
    (dup_a["writes"], dup_b["writes"]) = (json!(0), json!(0));
    let mut bad_down = gemm(json!([{"draft": 1}, 2]), 64, 16);
    bad_down["len"] = json!(128);
    let (halves, sum_offers) = halves_module(bad_down);
    let sharded = sharded();
    let rank = compiling()
        .zoned(Cluster::two("a", "b"))
        .ranked(vec![0, 1])
        .as_rank(0);
    let err = |site: &str, g: &Graph, offers: Value| {
        dumped(&manifest(ABI, site), &offers, g, 4, compiling())["error"]
            .as_str()
            .unwrap()
            .to_string()
    };
    assert!(err("matmul", &graph(false), json!([bad_kernel])).contains("missing_gemm"));
    assert!(err("matmul", &graph(false), json!([bad_read])).contains("read index 9"));
    assert!(err("mlp", &graph(true), json!([matmul(), bad_draft])).contains("draft index 3"));
    assert!(err("layer", &layer(), json!([dup_a, dup_b])).contains("written more than once"));
    let record = dumped(&halves, &sum_offers, &sharded, 4, rank);
    let err = record["error"].as_str().unwrap();
    assert!(err.contains("all_reduce #0 length 128"), "{err}");
}

#[test]
fn module_knob_defines() {
    let mut man = manifest(ABI, "matmul");
    man["knobs"] = json!([{"kernel": "wasm_matmul", "name": "tile", "least": 8, "most": 64}]);
    let (off0, mut off1) = (matmul(), matmul());
    off1["defines"] = json!([["TILE", "16"]]);
    let m0 = tessera_wasm::load(&module(&man, &json!([off0]), "")).unwrap()[0];
    let m1 = tessera_wasm::load(&module(&man, &json!([off1]), "")).unwrap()[0];
    let default = |name| {
        tessera_lower::find_knob("wasm_matmul", name)
            .unwrap()
            .default
    };
    assert_eq!(default("tile"), None);
    let (d0, mut d1) = (compiling().adding(m0), compiling().adding(m1));
    d1.knobs.parse("wasm_matmul:tile=16").unwrap();
    let p0 = lower(&graph(false), 0, &[(Rows, 4)], &d0).unwrap();
    let p1 = lower(&graph(false), 0, &[(Rows, 4)], &d1).unwrap();
    assert_ne!(p0.steps[0].kernel.identity(), p1.steps[0].kernel.identity());
    let Source::Fixed { text, .. } = p1.steps[0].kernel.source() else {
        panic!("expected fixed source");
    };
    assert!(text[Backend::Cuda].contains("#define TILE 16"));
    // The ask carries only knobs whose qualifiers match.
    for (rows, chip, want) in [
        (4, "sm_121", Some(json!([["wasm_matmul:tile", 16]]))),
        (4, "sm_120", None),
        (16, "sm_121", None),
    ] {
        let mut dev = compiling();
        dev.platform.arch = chip.into();
        dev.knobs
            .parse("wasm_matmul:tile=16,rows=1..8,chip=sm_121")
            .unwrap();
        let record = dumped(&man, &json!([matmul()]), &graph(false), rows, dev);
        assert_eq!(record["ask"]["site"]["matmul"].get("knobs").cloned(), want);
    }
    let mut def = manifest(ABI, "matmul");
    def["knobs"] =
        json!([{"kernel": "wasm_matmul", "name": "warps", "least": 1, "most": 16, "default": 4}]);
    let _ = tessera_wasm::load(&module(&def, &json!([matmul()]), "")).unwrap();
    assert_eq!(default("warps"), Some(4));
}

/// Declines on call 1, then traps if called again.
fn once_declining_rule() -> &'static Rule {
    let trap = "(if (i32.gt_u (global.get $n) (i32.const 1)) (then unreachable))";
    let bytes = counted(&manifest(ABI, "mlp"), &Value::Null, "", trap);
    let trace = tessera_wasm::Trace {
        dump: None,
        favor: Some("wasm_mlp".into()),
    };
    tessera_wasm::Module::open_with(&bytes, trace)
        .unwrap()
        .rules[0]
}

#[test]
fn caches_declined_propose() {
    let g = graph(true);
    let dev = compiling()
        .adding(once_declining_rule())
        .favoring("wasm_mlp")
        .configured(r#"{"hidden": 64}"#);
    // Repeated lowers and explains must reuse the cached answer.
    let _ = lower(&g, 0, &[(Rows, 4)], &dev).unwrap();
    let reasons = |d: &Device| {
        let r = tessera_lower::explain(&g, 0, &[(Rows, 4)], d).unwrap();
        assert_eq!(r.unused_favor.as_deref(), Some("wasm_mlp"));
        r.findings
            .into_iter()
            .flat_map(|f| f.rejections)
            .filter(|j| j.rule == "wasm_mlp")
            .map(|j| j.reason)
            .collect::<Vec<_>>()
    };
    assert_eq!(reasons(&dev), vec!["guest declined site"]);
    // Unrelated knobs must not invalidate the cached wasm response.
    let mut other = dev.clone();
    other.knobs.parse("tiled:band=4").unwrap();
    assert_eq!(reasons(&other), vec!["guest declined site"]);
}
