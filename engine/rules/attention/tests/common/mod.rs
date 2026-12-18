//! Shared helpers for attention rule tests.

use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, Graph, TensorType};
use tessera_interp::Tensor;
use tessera_lower::{Device, Limits, Plan, Platform, Settings};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::graphs::{self, ConvPost};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Mask, Model, Port, Role};

pub fn dev(be: &str, arch: &str, units: usize, bw: f64) -> Device {
    let base = Platform::assumed(Limits::assumed());
    Device::guess(&host()).on(Platform {
        backend: be.into(),
        arch: arch.into(),
        units: if units > 0 { units } else { base.units },
        bandwidth: if bw > 0.0 { bw } else { base.bandwidth },
        ..base
    })
}

pub fn cuda_settings() -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda))
}

pub fn run_step(
    runner: &mut Option<Box<dyn Run>>,
    plan: Plan,
    settings: &Settings,
    inputs: &[Tensor],
) -> Tensor {
    run_step_w(runner, plan, settings, None, inputs)
}

pub fn run_step_w(
    runner: &mut Option<Box<dyn Run>>,
    plan: Plan,
    settings: &Settings,
    weight: Option<&Tensor>,
    inputs: &[Tensor],
) -> Tensor {
    let r = match runner.as_mut() {
        Some(r) => {
            r.replan(&plan).unwrap();
            r
        }
        None => {
            let table = plan.table;
            let r = runner.insert(open(plan, settings).unwrap());
            if let Some(w) = weight {
                r.load(0, w.view()).unwrap();
            }
            if let Some(table) = table {
                let pages: Vec<u8> = (0..table.len as u32)
                    .rev()
                    .flat_map(u32::to_le_bytes)
                    .collect();
                r.held_mut().upload(table, &pages).unwrap();
            }
            r
        }
    };
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    r.run(&views).unwrap().remove(0)
}

pub fn ragged_kept(bounds: [u64; 3], mask: Mask, dims3: [u64; 3], sinks: bool) -> Graph {
    ragged_scaled(bounds, (mask, 0.125), dims3, sinks)
}

pub fn ragged_scaled(bounds: [u64; 3], mask: (Mask, f32), dims3: [u64; 3], sinks: bool) -> Graph {
    let ([seqs, rows, ctx], [heads, kv_heads, width]) = (bounds, dims3);
    let (mask, scale) = mask;
    let m = Model::new(vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Rows, rows),
        Dim::bounded(Context, ctx),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ]);
    let fl = |h| TensorType::new([Rows, h, HeadDim], DType::F32);
    let ids = TensorType::new([Rows], DType::U32);
    let p = |role, ty| Port { role, ty };
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (keys, values) = (m.kept(kept.clone()), m.kept(kept));
    let mut ports = vec![
        p(Role::Tokens, fl(Heads)),
        p(Role::Tokens, fl(KvHeads)),
        p(Role::Tokens, fl(KvHeads)),
        p(Role::Slots, ids.clone()),
        p(Role::Positions, ids),
    ];
    if sinks {
        ports.push(p(Role::Tokens, TensorType::new([Heads], DType::F32)));
    }
    let ins = m.entry_many(EntryKind::Step, &ports);
    let by = [&ins[3], &ins[4]];
    let (k, v) = (ins[1].append(&keys, by), ins[2].append(&values, by));
    let out = if sinks {
        m.attend_rows_sinks(mask, scale, [&ins[0], &k, &v], by, None, &ins[5])
    } else {
        m.attend_rows(mask, scale, [&ins[0], &k, &v], by, None)
    };
    m.finish([(Role::Logits, &out)])
}

pub fn noise(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| draws.draw()).collect();
    Tensor::f32(shape, data)
}

/// Rows for `runs` of (slot, first position, count).
pub fn rows(runs: &[(u32, u32, u32)]) -> (Vec<u32>, Vec<u32>) {
    let slots = runs.iter().flat_map(|(s, _, n)| (0..*n).map(move |_| *s));
    let positions = runs
        .iter()
        .flat_map(|(_, p, n)| (0..*n).map(move |i| p + i));
    (slots.collect(), positions.collect())
}

/// Noise rows of `widths`, then slots and positions, and sizes.
pub fn kept_feeds(
    runs: &[(u32, u32, u32)],
    widths: &[&[usize]],
    draws: &mut Noise,
) -> (Vec<Tensor>, Vec<(DimName, u64)>) {
    let (slots, positions) = rows(runs);
    let n = slots.len();
    let furthest = *positions.iter().max().unwrap() as u64 + 1;
    let mut feeds = Vec::new();
    for width in widths {
        feeds.push(noise([&[n], *width].concat(), draws));
    }
    feeds.push(Tensor::u32(vec![n], slots));
    feeds.push(Tensor::u32(vec![n], positions));
    (
        feeds,
        vec![(Seqs, 4), (Rows, n as u64), (Context, furthest)],
    )
}

/// Asserts `got` is within `tol` of `want`. Infinities must match.
pub fn close(got: &Tensor, want: &Tensor, tol: f32, label: &str) {
    let off = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
    assert!(off < tol, "{label}: off by {off:e}");
}

pub fn sizes(rows: usize) -> [(DimName, u64); 2] {
    [(Seqs, 4), (Rows, rows as u64)]
}

pub fn run_of(slot: u32, first: u32, count: u32) -> Vec<(u32, u32)> {
    (first..first + count).map(|p| (slot, p)).collect()
}

pub fn conv_graph(
    width: u64,
    max_rows: u64,
    taps: u64,
    dilation: u32,
    dynamic: bool,
    post: u8,
    weight: bool,
) -> Graph {
    let post = [
        ConvPost::Plain,
        ConvPost::Skip,
        ConvPost::Residual,
        ConvPost::Again,
    ][post as usize];
    graphs::conv_rows(&graphs::ConvRows {
        max_rows,
        width,
        taps,
        dilation,
        dynamic,
        weight,
        post,
    })
}
