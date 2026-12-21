//! Shared CUDA test platforms, runners, graphs and step helpers.
#![allow(dead_code)]

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Composite, DType, Dim, DimExpr, Graph, NodeId, Op, PathSeg, Region, Row, Stage, TensorType,
};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{Compute, Device, Pins, Plan, Recipe, Scoped, Settings};
use tessera_run::open;
use tessera_testkit::graphs::push_node;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Act, EntryKind, Linear, Model, Port, Role};

use tessera_rule_cases::testing::cuda::{cuda_host, cuda_settings};

/// Epilogue after the matmul in `lin_graph`.
#[derive(Clone, Copy, Debug)]
pub enum Epi {
    Plain,
    Sigmoid,
    Relu2,
    Add,
    AddRms,
    SigMul,
    SiluMul,
}

/// Matmul with `w` `[n, k]`, bounded rows, then `epi`.
pub fn lin_graph(bound: u64, n: u64, k: u64, dt: DType, epi: Epi) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, bound)]);
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![n.into(), k.into()], dt),
    ));
    let pt = |d: u64| Port {
        role: Role::Logits,
        ty: TensorType::new(vec![Rows.into(), d.into()], dt),
    };
    if matches!(epi, Epi::Add | Epi::AddRms | Epi::SigMul | Epi::SiluMul) {
        let [x, r] = m.entry(EntryKind::Forward, [pt(k), pt(n)]);
        let mm = x.matmul(&w);
        return match epi {
            Epi::Add => m.finish([(Role::Logits, &mm.add(&r))]),
            Epi::AddRms => {
                let h = mm.add(&r);
                m.finish([(Role::Logits, &h.rms(1e-5)), (Role::Logits, &h)])
            }
            Epi::SiluMul => m.finish([(Role::Logits, &mm.act(Act::Silu).mul(&r))]),
            _ => m.finish([(Role::Logits, &mm.act(Act::Sigmoid).mul(&r))]),
        };
    }
    let [x] = m.entry(EntryKind::Forward, [pt(k)]);
    let mm = x.matmul(&w);
    let y = match epi {
        Epi::Sigmoid => mm.act(Act::Sigmoid),
        Epi::Relu2 => {
            let r = mm.act(Act::Relu);
            r.mul(&r)
        }
        _ => mm,
    };
    m.finish([(Role::Logits, &y)])
}

pub fn cuda_gb10(arch: &str) -> Platform {
    cuda_host(arch, "NVIDIA GB10", 99 * 1024, true, Some(true))
}

pub fn cuda_settings_strict() -> Option<Settings> {
    let set = cuda_settings();
    assert!(set.is_some() || picked() != Some(Backend::Cuda), "cuda");
    set
}

pub fn with_knobs(mut dev: Device, kernel: &str, kvs: &[&str]) -> Device {
    for kv in kvs {
        dev.knobs.parse(&format!("{kernel}:{kv}")).unwrap();
    }
    dev
}

/// True when no step's kernel name starts with `prefix`.
pub fn avoids(plan: &Plan, prefix: &str) -> bool {
    plan.steps
        .iter()
        .all(|s| !s.kernel.name().starts_with(prefix))
}

/// Wraps the first matmul in a `layer.0` region.
pub fn with_matmul_layer(mut g: Graph) -> Graph {
    let mm_idx = g
        .nodes
        .iter()
        .position(|n| n.op == Op::Matmul)
        .expect("missing Matmul");
    let id = NodeId(mm_idx as u32);
    g.regions.push(Region {
        kind: Composite::Layer,
        start: id,
        end: NodeId(id.0 + 1),
        inputs: g.nodes[mm_idx].args.clone(),
        outputs: vec![id],
        named: None,
    });
    g
}

/// BF16 compute with `Compute::Exact` scoped to `layer.0`.
pub fn exact_layer0(pins: Pins) -> Recipe {
    Recipe {
        pins,
        compute: Compute::Bf16,
        scoped: vec![Scoped {
            at: "layer.0".into(),
            compute: Some(Compute::Exact),
            ..Scoped::default()
        }],
        ..Recipe::default()
    }
}

/// `vals` as BF16 bytes when `bf16`, else as f32.
pub fn act_in(shape: Vec<usize>, vals: &[f32], bf16: bool) -> Tensor {
    if bf16 {
        Tensor::from_bytes(shape, DType::Bf16, &BF16_FORM.pack(vals))
    } else {
        Tensor::f32(shape, vals.to_vec())
    }
}

pub fn rand_tensor(rng: &mut Noise, shape: Vec<usize>, scale: f32, form: &dyn Stored) -> Tensor {
    let n: usize = shape.iter().product();
    let raw: Vec<f32> = (0..n).map(|_| rng.draw() * scale).collect();
    Tensor::f32(shape, form.roundtrip(&raw))
}

/// Runs `plan` with `weights` and returns the first output.
pub fn gpu_out(plan: Plan, set: &Settings, weights: &[&Tensor], ins: &[Tensor]) -> Vec<f32> {
    let mut rt = open(plan, set).expect("open");
    for (i, w) in weights.iter().enumerate() {
        rt.load(i as u32, w.view()).expect("load weight");
    }
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    rt.run(&views)
        .expect("run")
        .remove(0)
        .view()
        .to_f32()
        .expect("to_f32")
}

pub fn assert_close(want: &[f32], got: &[f32], cos_min: f32, tol: f32, label: &str) {
    assert!(got.iter().all(|v| v.is_finite()), "{label}: non-finite");
    let (cos, diff) = (cosine_f32(want, got), max_abs_diff(want, got));
    assert!(
        cos >= cos_min && diff <= tol,
        "{label}: cos={cos:.6} diff={diff:e}"
    );
}

/// Value of leading `#define <key> <val>` in `text`, rejecting duplicates.
pub fn prefix_def(text: &str, key: &str) -> Option<String> {
    let mut found = None;
    for line in text.lines().take_while(|l| l.starts_with("#define ")) {
        let p: Vec<_> = line.split_whitespace().collect();
        assert!(p.len() >= 2, "bad define: {line}");
        if p[1] == key {
            assert!(found.is_none(), "dup define {key}: {line}");
            found = Some(p.get(2).copied().unwrap_or("").to_string());
        }
    }
    found
}

pub fn proj_graph(ns: &[u64], k: u64, epi: u8) -> Graph {
    proj_graph_batch(ns, k, None, epi, DType::F32)
}

pub fn proj_graph_batch(ns: &[u64], k: u64, batch: Option<u64>, epi: u8, dt: DType) -> Graph {
    let mut dims = vec![DimExpr::from(Rows)];
    dims.extend(batch.map(DimExpr::from));
    dims.push(k.into());
    let (m, ty) = (
        Model::new(vec![Dim::bounded(Rows, 64)]),
        TensorType::new(dims, dt),
    );
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty,
        }],
    );
    let mk = |(i, &n): (usize, &u64)| {
        let nm = if ns.len() == 1 {
            "proj".into()
        } else {
            format!("proj_{i}")
        };
        let wt = TensorType::new(vec![n.into(), k.into()], dt);
        x.matmul(&Linear::of(m.weight(&[PathSeg::Field(nm)], wt)))
    };
    let outs: Vec<_> = ns.iter().enumerate().map(mk).collect();
    let out = outs.into_iter().reduce(|a, b| a.concat(&b)).unwrap();
    let mut g = m.finish([(Role::Logits, &out)]);
    let st: &[Stage] = match epi {
        1 => &[Stage::Scale(0.5), Stage::Act(Act::Silu)],
        2 => &[
            Stage::Scale(0.25),
            Stage::Act(Act::Sigmoid),
            Stage::Scale(2.0),
        ],
        3 => &[Stage::Scale(1.2), Stage::Act(Act::Silu)],
        _ => &[],
    };
    for stage in st.iter().cloned() {
        let prev = g.entries[0].outputs[0].node;
        let ty = g.nodes[prev.0 as usize].ty.clone();
        let id = push_node(&mut g, Op::Row(Row(vec![stage])), vec![prev], ty);
        g.entries[0].outputs[0].node = id;
    }
    g
}

pub fn pin_projs(count: usize, act: &'static dyn Stored, weight: &'static dyn Stored) -> Pins {
    if count == 1 {
        return Pins::all(act).pin("proj", weight);
    }
    (0..count).fold(Pins::all(act), |p, i| p.pin(&format!("proj_{i}"), weight))
}
