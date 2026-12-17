//! Verifies native Metal half-MMA FlashAttention-2 over packed sequences.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;
use tessera_rule_cases::testing::has_step as has;
use tessera_rule_cases::testing::metal::{apple, metal};

use tessera_graph::DimName::{HeadDim, Heads, KvHeads, Rows};
use tessera_graph::{DType, Dim, Graph, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Pins, Settings, View, lower};
use tessera_run::open;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

fn packed_graph(causal: bool, [heads, kv_heads, width]: [u64; 3], max_rows: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ]);
    let q_port = Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![Rows.into(), Heads.into(), HeadDim.into()], DType::F32),
    };
    let kv_port = || Port {
        role: Role::Tokens,
        ty: TensorType::new(
            vec![Rows.into(), KvHeads.into(), HeadDim.into()],
            DType::F32,
        ),
    };
    let b_port = Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![Rows.into(), 2u64.into()], DType::U32),
    };
    let [q, k, v, b] = m.entry(EntryKind::Forward, [q_port, kv_port(), kv_port(), b_port]);
    let scale = 1.0f32 / (width as f32).sqrt();
    let out = m.attend_packed(causal, scale, [&q, &k, &v], &b);
    m.finish([(Role::Logits, &out)])
}

fn make_bounds(segs: &[(u32, u32, usize)]) -> Vec<u32> {
    segs.iter()
        .flat_map(|&(from, to, count)| [from, to].repeat(count))
        .collect()
}

type Seg = (u32, u32, usize);

/// Runs one packed graph on Metal and checks parity.
fn run_packed(
    settings: &Settings,
    g: &Graph,
    rows: usize,
    inputs: &[Tensor],
    pins: Pins,
    tol: f32,
) {
    let want = run(g, &[], 0, inputs).unwrap().remove(0);
    let device = Device::guess(settings).pinned(pins.clone());
    let plan = lower(g, 0, &[(Rows, rows as u64)], &device).unwrap();
    assert!(has(&plan, "packed_metal"), "rows={rows} {pins:?}");
    assert!(!has(&plan, "strided"), "rows={rows} {pins:?}");
    let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
    let got = open(plan, settings).unwrap().run(&views).unwrap().remove(0);
    let diff = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
    assert!(diff < tol, "rows={rows} {pins:?}: diff={diff}");
}

/// Checks one packed launch on Metal against the interpreter.
fn check(
    settings: &Settings,
    causal: bool,
    dims: [u64; 3],
    segs: &[Seg],
    pins: Pins,
    tol: f32,
    draws: &mut Noise,
) {
    let [heads, kv_heads, width] = dims.map(|d| d as usize);
    let rows: usize = segs.iter().map(|s| s.2).sum();
    let g = packed_graph(causal, dims, rows as u64);
    let inputs = [
        draws.tensor(vec![rows, heads, width]),
        draws.tensor(vec![rows, kv_heads, width]),
        draws.tensor(vec![rows, kv_heads, width]),
        Tensor::u32(vec![rows, 2], make_bounds(segs)),
    ];
    run_packed(settings, &g, rows, &inputs, pins, tol);
}

#[test]
fn packed_metal_matches() {
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(42);
    let cases: [([u64; 3], &[Seg]); 5] = [
        ([4, 4, 64], &[(0, 97, 97)]),
        ([4, 2, 72], &[(0, 35, 35), (35, 110, 75), (110, 141, 31)]),
        ([4, 2, 80], &[(0, 64, 64), (64, 130, 66)]),
        ([6, 2, 96], &[(0, 17, 17), (17, 73, 56)]),
        ([4, 1, 128], &[(0, 70, 70)]),
    ];
    for (dims, segs) in cases {
        for causal in [false, true] {
            check(
                &settings,
                causal,
                dims,
                segs,
                Pins::default(),
                4e-3,
                &mut draws,
            );
        }
    }
}

#[test]
fn packed_metal_edge_bounds() {
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(99);
    // Degenerate empty, reversed, clamped, and tiny single-row segments.
    let segs: &[Seg] = &[
        (0, 0, 3),
        (10, 5, 2),
        (5, 25, 20),
        (25, 999, 45),
        (70, 70, 5),
    ];
    for causal in [false, true] {
        let forms = [
            (Pins::default(), 4e-3),
            (Pins::default().kept(BF16_FORM), 2e-2),
        ];
        for (pins, tol) in forms {
            check(&settings, causal, [4, 2, 72], segs, pins, tol, &mut draws);
        }
    }
    // Single-row edge case (`rows = 1`, `D = 72`).
    check(
        &settings,
        false,
        [2, 2, 72],
        &[(0, 1, 1)],
        Pins::default(),
        3e-3,
        &mut draws,
    );
}

#[test]
fn packed_metal_routes() {
    let dev = Device::guess(&host()).on(apple("applegpu_g14s", "Apple M2 Max", 38, 400e9));
    for width in [64u64, 72, 80, 96, 128] {
        for causal in [false, true] {
            let g = packed_graph(causal, [16, 16, width], 256);
            let plan = lower(&g, 0, &[(Rows, 128)], &dev).unwrap();
            let kind = if causal { "causal" } else { "full" };
            let want_entry = format!("pm_{kind}_{width}_f32");
            assert!(
                plan.steps.iter().any(|s| s.kernel.name() == "packed_metal"
                    && s.kernel.source().entry() == want_entry),
                "expected {want_entry} for width={width} causal={causal}"
            );
        }
    }
    // Unsupported head widths fall back cleanly without matching packed_metal.
    let g48 = packed_graph(false, [8, 8, 48], 128);
    let plan48 = lower(&g48, 0, &[(Rows, 64)], &dev).unwrap();
    assert!(!has(&plan48, "packed_metal"));
}

#[test]
fn packed_metal_peels_qkv() {
    let Some(settings) = metal() else {
        return;
    };
    let mut draws = Noise(77);
    let (rows, heads, kv_heads, width) = (103usize, 4u64, 2u64, 72u64);
    let (qw, kvw) = (heads * width, kv_heads * width);
    let total = qw + 2 * kvw;
    for causal in [false, true] {
        let m = Model::new(vec![Dim::bounded(Rows, rows as u64)]);
        let [qkv, b] = m.entry(
            EntryKind::Forward,
            [
                Port {
                    role: Role::Tokens,
                    ty: TensorType::new(vec![Rows.into(), total.into()], DType::F32),
                },
                Port {
                    role: Role::Tokens,
                    ty: TensorType::new(vec![Rows.into(), 2u64.into()], DType::U32),
                },
            ],
        );
        let q = qkv
            .slice(1, 0u64, qw)
            .reshape(vec![Rows.into(), heads.into(), width.into()]);
        let k = qkv
            .slice(1, qw, kvw)
            .reshape(vec![Rows.into(), kv_heads.into(), width.into()]);
        let v =
            qkv.slice(1, qw + kvw, kvw)
                .reshape(vec![Rows.into(), kv_heads.into(), width.into()]);
        let out = m.attend_packed(causal, 1.0f32 / (width as f32).sqrt(), [&q, &k, &v], &b);
        let g = m.finish([(Role::Logits, &out)]);
        let inputs = [
            draws.tensor(vec![rows, total as usize]),
            Tensor::u32(vec![rows, 2], make_bounds(&[(0, 41, 41), (41, 103, 62)])),
        ];
        run_packed(&settings, &g, rows, &inputs, Pins::default(), 4e-3);
    }
}
