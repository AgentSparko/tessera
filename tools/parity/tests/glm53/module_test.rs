//! The glm53-moe recipe's kernel: its plan, and its numbers.

use std::path::Path;
use tessera_codegen::trellis::packed;
use tessera_engine::Engine;
use tessera_engine::wasm::Module;
use tessera_engine_settings::{Backend, Pick, Settings};
use tessera_graph::DimName::{Context, Hidden, Picks, Rows, Segments, Seqs};
use tessera_graph::{Composite, F16, Parts};
use tessera_graph_passes::MoeShard;
use tessera_interp::{Tensor, run};
use tessera_lower::form::{Load, named};
use tessera_lower::{Cluster, Device, Limits, Pins, Plan, Platform, Rule, Weight, lower};
use tessera_models::mla::{Config, RotatedMoe, Routed, stepper};
use tessera_recipe::Recipe;
use tessera_run::Loopback;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, weights};
use tessera_trace::{DType, Dim, EntryKind, Graph, Model, Port, Role, TensorType, Weights};

const NAME: &str = "glm53_moe";
const KERNELS: [&str; 5] = [
    "glm53_route",
    "glm53_fc1",
    "glm53_swiglu_pack",
    "glm53_fc2_pf",
    "glm53_finish",
];
const TEXT: &str = include_str!("../../../../examples/recipes/glm53-moe/model/src/moe.cu");
const ROWS: usize = 3;

fn small() -> Config {
    tessera_models::mla::Config::glm53_small()
}

fn recipe() -> Recipe {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/recipes/glm53-moe");
    Recipe::read(&dir).unwrap()
}

/// The recipe's rule, from its module built to wasm.
fn rule() -> &'static Rule {
    let recipe = recipe();
    let cache = tessera_testkit::scratch("recipes");
    let bytes = recipe.module_bytes(Some(&cache)).unwrap().unwrap();
    let module = Module::open(&bytes).unwrap();
    assert_eq!(module.rules.len(), 1);
    module.rules[0]
}

/// Experts in the release's layout, in codebook `book`.
fn pins(book: &str) -> Pins {
    let [codes, turned] = ["", "_rot"].map(|end| named(&format!("trellis_k4{book}{end}")).unwrap());
    Pins::default()
        .pin("*moe*.gate", codes)
        .pin("*moe*.up", codes)
        .pin("*moe*.down", codes)
        .pin("*shared*", turned)
}

/// The lowering choices serve hands a generate engine.
fn choices() -> tessera_lower::Recipe {
    let mut lower = recipe().lower.unwrap();
    lower.rules.push(rule());
    lower.pins = pins("");
    lower
}

#[derive(Weights)]
struct Block {
    moe: RotatedMoe,
}

/// One routed block of `c` alone, over rows.
fn block_of(c: &Config) -> Graph {
    let rows = Dim::bounded(Rows, 64);
    let m = Model::new(c.dims().into_iter().chain([rows]).collect());
    let w: Block = tessera_trace::declare(&m);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let role = Role::Logits;
    let [x] = m.entry(EntryKind::Forward, [Port { role, ty }]);
    let [y] = m.composite(Composite::Moe, || [w.moe.apply(&m, c, &x)]);
    m.finish([(Role::Logits, &y)])
}

/// Random codes for `[.., out, inp]`, with scales if rotated.
pub(super) fn codes(shape: &[usize], form: &dyn Load, draws: &mut Noise) -> Vec<u8> {
    codes_side(shape, form, draws, 1)
}

fn codes_side(shape: &[usize], form: &dyn Load, draws: &mut Noise, side: u32) -> Vec<u8> {
    let [.., out, inp] = *shape else {
        panic!("a matrix, or a set of matrices");
    };
    let count = form.bytes(shape.iter().product()) - form.bytes(0);
    let entries: Vec<u8> = (0..count)
        .map(|_| ((draws.draw() + 1.0) * 128.0) as u8)
        .collect();
    let mut bytes = packed(inp, out, side, &entries);
    if form.name().ends_with("_rot") {
        let scale = |i: usize| F16::from(1.0 + (i % 7) as f32 / 8.0).0.to_le_bytes();
        bytes.extend((0..inp + out).flat_map(scale));
    }
    bytes
}

/// Each weight as floats, and the pinned ones as stored.
fn stored(g: &Graph, draws: &mut Noise, book: &str) -> Vec<(Tensor, Option<Weight>)> {
    let pins = pins(book);
    let floats = weights(g, draws);
    let mut out = Vec::new();
    for (w, t) in g.weights.iter().zip(floats) {
        let form = pins.form(&w.path);
        if !form.name().starts_with("trellis") {
            out.push((t, None));
            continue;
        }
        let side = if matches!(w.path.last(), Some(tessera_graph::PathSeg::Field(f)) if f == "down")
            && t.shape.len() == 3
        {
            tessera_codegen::trellis::INPUT_SIDE
        } else {
            1
        };
        let bytes = codes_side(&t.shape, form, draws, side);
        let decoded = Tensor::f32(t.shape, form.unpack_all(&bytes));
        out.push((decoded, Some(Weight::Packed(form, bytes))));
    }
    out
}

/// Parameters of a kernel's entry, by its commas.
fn parameters(entry: &str) -> usize {
    let from = TEXT.find(&format!("void {entry}(")).unwrap();
    let upto = TEXT[from..].find(") {").unwrap();
    TEXT[from..from + upto].matches(',').count() + 1
}

#[test]
fn module_takes_routed() {
    for (book, id) in [("", 0), ("_mul1", 1)] {
        takes_routed(book, id);
    }
}

/// Each routed block takes the kernel, codebook in its counts.
fn takes_routed(book: &str, id: u32) {
    let c = small();
    let step = stepper::<RotatedMoe>(&c);
    // A compiler is assumed, so the CPU can plan.
    let mut device = Device::default()
        .adding(rule())
        .pinned(pins(book))
        .favoring(NAME);
    device.platform = Platform::assumed(Limits::assumed()).into();
    let sizes = [(Seqs, 2), (Rows, ROWS as u64), (Context, 16)];
    let plan = lower(&step, 0, &sizes, &device).unwrap();
    let taken: Vec<_> = plan.steps.iter().filter(|s| s.rule == NAME).collect();
    let kernels: Vec<&str> = taken.iter().map(|s| s.kernel.name()).collect();
    // The dense layer keeps the linked rules.
    let routed = (c.stack.layers - c.dense_layers) as usize;
    assert_eq!(kernels, KERNELS.repeat(routed));
    for step in &taken {
        let launches = step.launches();
        let [launch] = launches.as_slice() else {
            panic!("one launch a step");
        };
        assert_eq!(launch.args.len(), parameters(step.kernel.name()));
        if step.kernel.name() == KERNELS[1] {
            let counts: Vec<u32> = launch.args.iter().filter_map(|a| a.u32()).collect();
            let sizes = [ROWS as u32, 128, 128, 2, 4, 4, id, id, 0, 128, 1];
            assert_eq!(counts, sizes);
        }
    }
}

/// Each rank's plan takes its share of every routed block.
#[test]
fn module_takes_shards() {
    for (ffn, ranks, moe) in [
        (256, 2usize, MoeShard::Ep),
        (512, 2, MoeShard::Tp),
        (512, 4, MoeShard::Grid(2)),
        (512, 4, MoeShard::GridBal(2, 4)),
    ] {
        let mut c = small();
        c.stack.heads = ranks as u64;
        c.stack.ffn = ffn;
        let step = stepper::<RotatedMoe>(&c);
        let sharded =
            tessera_graph_passes::shard_mode(&step, &Parts::even(ranks), &|_, _, _, _| true, moe)
                .unwrap()
                .graph
                .wired(tessera_graph::DType::F32);
        let mut device = Device::default()
            .adding(rule())
            .pinned(pins("_mul1"))
            .favoring(NAME)
            .zoned(Cluster::mesh(ranks, tessera_lower::ZoneKind::Gpu))
            .ranked((0..ranks as u32).collect());
        device.platform = Platform::assumed(Limits::assumed()).into();
        let routed = (c.stack.layers - c.dense_layers) as usize;
        let sizes = [(Seqs, 2), (Rows, ROWS as u64), (Context, 16)];
        for rank in 0..ranks as u32 {
            let plan = lower(&sharded, 0, &sizes, &device.clone().as_rank(rank)).unwrap();
            let planned = plan.steps.iter().filter(|s| s.kernel.name() == KERNELS[0]);
            let mut taken = 0;
            for step in planned {
                let launches = step.launches();
                let counts: Vec<u32> = launches[0].args.iter().filter_map(|a| a.u32()).collect();
                let want = match moe {
                    MoeShard::Tp => [0, 32],
                    MoeShard::Ep => [16 * rank, 16],
                    MoeShard::Grid(tp) => [16 * (rank / tp), 16],
                    MoeShard::EpBal(extra) | MoeShard::GridBal(_, extra) => {
                        let (first, count) = match moe {
                            MoeShard::GridBal(tp, _) => {
                                Parts::even(ranks).group_overlap(32, tp, extra, rank as usize)
                            }
                            _ => Parts::even(ranks).overlap_part(32, extra, rank as usize),
                        }
                        .unwrap();
                        [first as u32, count as u32]
                    }
                };
                assert_eq!(counts[5..], want);
                taken += 1;
            }
            assert_eq!(taken, routed);
            assert!(plan.steps.iter().filter(|s| s.kernel.name() == "all_reduce").count() >= routed);
        }
    }
}

/// A generate engine plans the recipe's kernel.
#[test]
fn module_reaches_engine() {
    let c = small();
    let step = stepper::<RotatedMoe>(&c);
    let choices = choices();
    assert_eq!(choices.favor.as_deref(), Some(NAME));
    let routed = (c.stack.layers - c.dense_layers) as usize;
    // The engine's first launch, planned for an assumed GPU.
    let cuda = Settings {
        backend: Pick::Gpu(Backend::Cuda),
        ..host()
    };
    let device = Device::guess(&cuda).with(&choices);
    let trimmed = tessera_graph::trim(&step, 0).unwrap();
    let slots = trimmed.dims.iter().find(|d| d.name == Seqs).unwrap();
    let slots = slots.size.max();
    let sizes = [
        (Seqs, slots),
        (Rows, 1),
        (Context, 1),
        (Segments, 1),
        (Picks, 1),
    ];
    let plan = lower(&trimmed, 0, &sizes, &device).unwrap();
    let named = |s: &&tessera_lower::Step| s.kernel.name() == KERNELS[0];
    assert_eq!(plan.steps.iter().filter(named).count(), routed);
    // The host plans without it: the kernel is CUDA text.
    for settings in runs() {
        let engine = Engine::open(step.clone(), 16, &choices, &settings).unwrap();
        let wanted = (settings.gpu() == Some(Backend::Cuda)).then_some(&routed);
        let device = engine.device();
        assert_eq!(engine.kernels().get(KERNELS[0]), wanted, "{device}");
    }
}

const CASES: [(&str, bool, usize, MoeShard); 6] = [
    ("", false, 1, MoeShard::Ep),
    ("_mul1", false, 1, MoeShard::Ep),
    ("_mul1", true, 1, MoeShard::Ep),
    ("_mul1", false, 2, MoeShard::Tp),
    ("_mul1", true, 2, MoeShard::Tp),
    ("_mul1", true, 4, MoeShard::Grid(2)),
];

/// On a CUDA GPU alone: the kernel is CUDA text.
#[test]
fn module_matches_interp() {
    // The release stores its router as bf16.
    for (book, bf16, ranks, moe) in CASES {
        matches_interp(book, bf16, ranks, moe);
    }
}

/// `v` at bf16 precision, rounded to nearest even.
fn bf16(v: f32) -> f32 {
    let bits = v.to_bits();
    f32::from_bits((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000)
}

/// The kernel against the interpreter, with codes in codebook `book`.
fn matches_interp(book: &str, router_bf16: bool, ranks: usize, moe: MoeShard) {
    let mut c = small();
    let split = ranks > 1;
    if split {
        c.stack.hidden = 1024;
        c.stack.ffn = 512;
    }
    let g = block_of(&c);
    let mut draws = Noise(7);
    let mut stored = stored(&g, &mut draws, book);
    let mut pins = pins(book);
    if router_bf16 {
        pins = pins.pin("*moe*.router", named("bf16").unwrap());
        let at = g
            .weights
            .iter()
            .position(|w| pins.form(&w.path).name() == "bf16")
            .unwrap();
        let vals = stored[at]
            .0
            .floats()
            .unwrap()
            .iter()
            .map(|v| bf16(*v))
            .collect();
        stored[at].0 = Tensor::f32(stored[at].0.shape.clone(), vals);
    }
    let floats: Vec<Tensor> = stored.iter().map(|(t, _)| t.clone()).collect();
    let hidden = c.stack.hidden as usize;
    let sharded = split.then(|| {
        tessera_graph_passes::shard_mode(&g, &Parts::even(ranks), &|_, _, _, _| true, moe)
            .unwrap()
            .graph
            .wired(tessera_graph::DType::F32)
    });
    let row_counts: &[usize] = match moe {
        MoeShard::Grid(_) => &[1, 8, 64],
        MoeShard::Tp if split => &[1, 8, 12],
        _ => &[ROWS],
    };
    for &rows in row_counts {
        let gain = if split { 0.25 } else { 1.0 };
        let x = Tensor::f32(
            vec![rows, hidden],
            (0..rows * hidden).map(|_| draws.draw() * gain).collect(),
        );
        let want = run(&g, &floats, 0, std::slice::from_ref(&x)).unwrap();
        let want = want[0].floats().unwrap();
        for settings in runs().iter().filter(|s| s.gpu() == Some(Backend::Cuda)) {
            // The recipe favors its rule, so the test does too.
            let base = Device::guess(settings)
                .adding(rule())
                .pinned(pins.clone())
                .favoring(NAME);
            // The kernel rounds to MXFP8 where the platform has it.
            let lossy = base.platform.mxfp8_tile().is_some();
            let mut paths = vec![(None, if lossy { MX8 } else { EXACT })];
            // `route_cutoff_matches_interp` checks the exact unsharded path.
            if lossy && split {
                paths.push((Some("glm53_moe:use_mx8=0"), EXACT));
            }
            for (knob, bounds) in paths {
                let mut dev = base.clone();
                if let Some(knob) = knob {
                    dev.knobs.parse(knob).unwrap();
                }
                let mut plans = Vec::new();
                if let Some(ref sg) = sharded {
                    dev = dev
                        .zoned(Cluster::mesh(ranks, tessera_lower::ZoneKind::Gpu))
                        .ranked((0..ranks as u32).collect());
                    for r in 0..ranks as u32 {
                        plans.push(
                            lower(sg, 0, &[(Rows, rows as u64)], &dev.clone().as_rank(r)).unwrap(),
                        );
                    }
                    assert!(plans.iter().all(|p| p.steps.iter().any(|s| s.rule == NAME)));
                } else {
                    let p = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
                    assert_eq!(
                        p.steps.iter().map(|s| s.rule).collect::<Vec<_>>(),
                        [NAME; KERNELS.len()]
                    );
                    plans.push(p);
                }
                let tag = format!("{book} moe={moe:?} rows={rows} knob={knob:?}");
                check_parity(&plans, settings, &stored, &x, want, &tag, bounds);
            }
        }
    }
}

/// One E4M3 value rounds within this share of itself.
const E4M3_STEP: f32 = 1.0 / 16.0;

/// The most error and the least cosine.
type Bounds = (f32, f32);

const EXACT: Bounds = (1e-3, 0.9999);
/// Gate input, up input and activation each round once.
const MX8: Bounds = (3.0 * E4M3_STEP, 1.0 - E4M3_STEP * E4M3_STEP / 2.0);

/// Run `plans` on `settings` and compare with interpreter `want`.
fn check_parity(
    plans: &[Plan],
    settings: &Settings,
    stored: &[(Tensor, Option<Weight>)],
    x: &Tensor,
    want: &[f32],
    tag: &str,
    (most, least): Bounds,
) {
    let mut r = Loopback::open(plans, settings).unwrap();
    for (i, (f, p)) in stored.iter().enumerate() {
        match p {
            Some(p) => r.load_weight(i as u32, p).unwrap(),
            None => r.load(i as u32, f.view()).unwrap(),
        }
    }
    let got = r.run(&[x.view()]).unwrap().remove(0);
    let got = got.floats().unwrap();
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let (off, cos) = (max_abs_diff(got, want) / scale, cosine_f32(got, want));
    eprintln!("{tag}: off {off:e} cos {cos}");
    assert!(off < most && cos > least, "{tag}: off {off:e} cos {cos}");
}

/// Router cutoffs and 288-thread finish bounds match interpreter.
#[test]
fn route_cutoff_matches_interp() {
    check_route_cutoffs();
}

/// Exercise 256-expert bf16 router cutoffs and finish bounds.
fn check_route_cutoffs() {
    let mut c = small();
    c.stack.hidden = 512;
    c.stack.ffn = 256;
    c.experts = 256;
    c.top_k = 8;
    let g = block_of(&c);
    let mut draws = Noise(19);
    let mut stored = stored(&g, &mut draws, "_mul1");
    let pins = pins("_mul1").pin("*moe*.router", named("bf16").unwrap());
    let router_at = g
        .weights
        .iter()
        .position(|w| pins.form(&w.path).name() == "bf16")
        .unwrap();
    let rvals: Vec<f32> = stored[router_at]
        .0
        .floats()
        .unwrap()
        .iter()
        .map(|v| bf16(*v))
        .collect();
    stored[router_at].0 = Tensor::f32(stored[router_at].0.shape.clone(), rvals);
    let bias_at = g
        .weights
        .iter()
        .position(|w| matches!(w.path.last(), Some(tessera_graph::PathSeg::Field(f)) if f == "router_bias"))
        .unwrap();
    let bvals: Vec<f32> = (0..256)
        .map(|e| {
            if e < 64 {
                -8.0
            } else if e >= 248 {
                4.0 + (e - 248) as f32 * 0.25
            } else {
                0.0
            }
        })
        .collect();
    stored[bias_at].0 = Tensor::f32(stored[bias_at].0.shape.clone(), bvals);
    let floats: Vec<Tensor> = stored.iter().map(|(t, _)| t.clone()).collect();
    let hidden = c.stack.hidden as usize;

    let cases: &[(usize, &[&str], &str)] = &[
        (7, &["glm53_moe:use_mx8=0"], "glm53_route_tc_bf16"),
        (
            7,
            &["glm53_moe:use_mx8=0", "glm53_moe:route_tc_max_rows=0"],
            "glm53_route",
        ),
        (
            4,
            &[
                "glm53_moe:use_mx8=0",
                "glm53_moe:route_gemv_rows=2",
                "glm53_moe:route_tc_max_rows=0",
            ],
            "glm53_route",
        ),
        (
            4,
            &[
                "glm53_moe:use_mx8=0",
                "glm53_moe:use_fc2_pf=0",
                "glm53_moe:finish_min_blocks=4",
            ],
            "glm53_route_gemv",
        ),
    ];

    for &(rows, knob_specs, want_route) in cases {
        let x = Tensor::f32(
            vec![rows, hidden],
            (0..rows * hidden).map(|_| draws.draw() * 0.25).collect(),
        );
        let want = run(&g, &floats, 0, std::slice::from_ref(&x)).unwrap();
        let want = want[0].floats().unwrap();
        for settings in runs().iter().filter(|s| s.gpu() == Some(Backend::Cuda)) {
            let mut dev = Device::guess(settings)
                .adding(rule())
                .favoring(NAME)
                .pinned(pins.clone());
            for spec in knob_specs {
                dev.knobs.parse(spec).unwrap();
            }
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), want_route);
            let tag = format!("cutoff rows={rows} knobs={knob_specs:?}");
            check_parity(&[plan], settings, &stored, &x, want, &tag, EXACT);
        }
    }
}
