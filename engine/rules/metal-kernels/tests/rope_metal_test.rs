//! Metal RoPE and half-MMA FlashAttention-2 tests.

use tessera_kernels as _;
use tessera_metal_kernels as _;

use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, DimName, Graph, Mask, Pairs, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Backend, Compute, Device, Limits, Pins, Plan, Platform, Settings, explain, lower,
};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Act, EntryKind, Model, Norm, Port, Role, Weights, declare};

fn metal_settings() -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Metal))
}

#[derive(Weights)]
struct NormW {
    #[shape(HeadDim)]
    w: Norm,
}

fn norm_rope_graph(
    max_rows: u64,
    heads: usize,
    dim: usize,
    turned: Option<u32>,
    pairs: Pairs,
    weighted: bool,
    wrap_out: bool,
) -> Graph {
    let model = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Heads, heads as u64),
        Dim::fixed(HeadDim, dim as u64),
    ]);
    let w: Option<NormW> = weighted.then(|| declare(&model));
    let [x, pos] = model.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([Rows], DType::U32),
            },
        ],
    );
    let src = x.act(Act::Silu);
    let normed = match &w {
        Some(nw) => src.rms_norm(&nw.w, 1e-6),
        None => src.rms(1e-6),
    };
    let rotated = match turned {
        None => normed.rope(&pos, 1_000_000.0, pairs),
        Some(t) => normed.rope_part(&pos, 1_000_000.0, pairs, t),
    };
    let out = if wrap_out {
        rotated.act(Act::Silu)
    } else {
        rotated
    };
    model.finish([(Role::Logits, &out)])
}

fn rope_graph(
    heads: usize,
    dim: usize,
    theta: f32,
    turned: Option<u32>,
    pairs: Pairs,
    wrap_silu: bool,
    mrope: Option<(usize, [u32; 3], bool)>,
) -> Graph {
    use tessera_graph::Shape;
    let pos_ty = match mrope {
        Some((axes, _, _)) => {
            TensorType::new(Shape(vec![Rows.into(), (axes as u64).into()]), DType::U32)
        }
        None => TensorType::new([Rows], DType::U32),
    };
    let model = Model::new(vec![
        Dim::bounded(Rows, 128),
        Dim::fixed(Heads, heads as u64),
        Dim::fixed(HeadDim, dim as u64),
    ]);
    let [x, pos] = model.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Heads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Positions,
                ty: pos_ty,
            },
        ],
    );
    let src = if wrap_silu { x.act(Act::Silu) } else { x };
    let rotated = match (mrope, turned) {
        (Some((_, sec, inter)), _) => src.mrope(&pos, theta, sec, inter),
        (None, None) => src.rope(&pos, theta, pairs),
        (None, Some(t)) => src.rope_part(&pos, theta, pairs, t),
    };
    let out = if wrap_silu {
        rotated.act(Act::Silu)
    } else {
        rotated
    };
    model.finish([(Role::Logits, &out)])
}

fn assert_pair0_close(got: &[f32], want: &[f32], heads: usize, dim: usize, pairs: Pairs, tol: f32) {
    let b_off = if pairs == Pairs::Adjacent { 1 } else { dim / 2 };
    for h in 0..heads {
        let base = h * dim;
        assert!((got[base] - want[base]).abs() < tol, "head={h} a");
        assert!(
            (got[base + b_off] - want[base + b_off]).abs() < tol,
            "head={h} b"
        );
    }
}

fn assert_high_rows(
    got: &[f32],
    want: &[f32],
    heads: usize,
    dim: usize,
    pairs: Pairs,
    gpu: bool,
    tag: &str,
) {
    if !gpu {
        let off = max_abs_diff(got, want);
        assert!(off < 1e-5, "{tag}: cpu off={off:e}");
        return;
    }
    let stride = heads * dim;
    for (row, tol) in [(0, 1e-4), (1, 2.5e-2), (2, 0.2)] {
        let s = row * stride;
        let off = max_abs_diff(&got[s..s + stride], &want[s..s + stride]);
        assert!(off < tol, "{tag} row={row}: off={off:e}");
    }
    assert_pair0_close(
        &got[2 * stride..],
        &want[2 * stride..],
        heads,
        dim,
        pairs,
        1e-4,
    );
}

#[test]
fn rope_metal_matches_cpu() {
    assert!(include_str!("../src/rope.metal").contains("tessera:safe_math"));
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut noise = Noise(83);
    type Case = (
        usize,
        usize,
        usize,
        Option<u32>,
        Pairs,
        &'static dyn Stored,
        f32,
    );
    let cases: &[Case] = &[
        (1, 32, 128, None, Pairs::Halves, F32_FORM, 5e-4),
        (1, 32, 256, Some(32), Pairs::Halves, F32_FORM, 5e-4),
        (4, 16, 128, None, Pairs::Adjacent, F32_FORM, 5e-4),
        (33, 24, 64, Some(16), Pairs::Adjacent, F32_FORM, 1e-3),
        (16, 32, 256, Some(32), Pairs::Halves, BF16_FORM, 2e-2),
        (4, 8, 128, None, Pairs::Adjacent, BF16_FORM, 2e-2),
    ];

    for &(rows, heads, dim, turned, pairs, form, tol) in cases {
        let g = rope_graph(
            heads,
            dim,
            10_000.0,
            turned,
            pairs,
            form.name() != "f32",
            None,
        );

        let x_raw: Vec<f32> = (0..rows * heads * dim).map(|_| noise.draw()).collect();
        let x_in = Tensor::f32(vec![rows, heads, dim], form.roundtrip(&x_raw));
        let high = rows == 1 && heads == 32 && dim == 128;
        let pos_vals: Vec<u32> = (0..rows)
            .map(|r| {
                if r == 0 && high {
                    1_000_001
                } else {
                    (r as u32) * 13 + 5
                }
            })
            .collect();
        let pos_in = Tensor::u32(vec![rows], pos_vals);
        let want = run(&g, &[], 0, &[x_in.clone(), pos_in.clone()]).unwrap();

        let mut pins = Pins::default();
        if form.name() != "f32" {
            pins = pins.activations(form);
        }
        let device = Device::guess(&settings).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let want_name = form.suffixed(if pairs == Pairs::Adjacent {
            "rope_metal_adj"
        } else {
            "rope_metal"
        });
        assert!(
            names.contains(&want_name),
            "expected {want_name} in {names:?}"
        );

        let mut runner = open(plan, &settings).unwrap();
        let got = runner.run(&[x_in.view(), pos_in.view()]).unwrap().remove(0);
        let got_f = got.floats().unwrap();
        let want_f = want[0].floats().unwrap();
        let diff = max_abs_diff(got_f, want_f);
        let limit = if high { 0.2 } else { tol };
        assert!(
            diff < limit,
            "r={rows} h={heads} d={dim} {pairs:?} {turned:?} {}: diff={diff:e}",
            form.name()
        );
        if high {
            assert_pair0_close(got_f, want_f, heads, dim, pairs, tol);
        }
    }
}

struct NormCase {
    rows: usize,
    heads: usize,
    dim: usize,
    turned: Option<u32>,
    pairs: Pairs,
    weighted: bool,
    act: &'static dyn Stored,
    weight: &'static dyn Stored,
    tol: f32,
}

fn norm_case(
    [rows, heads, dim]: [usize; 3],
    turned: Option<u32>,
    pairs: Pairs,
    weighted: bool,
    forms: [&'static dyn Stored; 2],
    tol: f32,
) -> NormCase {
    NormCase {
        rows,
        heads,
        dim,
        turned,
        pairs,
        weighted,
        act: forms[0],
        weight: forms[1],
        tol,
    }
}

#[test]
fn norm_rope_matches() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut noise = Noise(197);
    let (h, a) = (Pairs::Halves, Pairs::Adjacent);
    let (f, b): (&'static dyn Stored, &'static dyn Stored) = (F32_FORM, BF16_FORM);
    let specs = [
        ([1, 16, 128], None, h, true, [f, b], 5e-4),
        ([32, 16, 128], None, h, true, [b, b], 2e-2),
        ([16, 8, 256], Some(32), h, true, [f, b], 1e-3),
        ([4, 1, 256], None, h, false, [f, f], 5e-4),
        ([17, 6, 128], Some(40), a, true, [f, f], 1e-3),
        ([16, 4, 512], None, h, true, [f, b], 1e-3),
        ([16, 1, 512], Some(160), h, true, [b, b], 2e-2),
        ([3, 2, 640], Some(64), h, true, [f, f], 1e-3),
    ];
    let cases: Vec<NormCase> = specs
        .iter()
        .map(|&(dims, turned, pairs, weighted, forms, tol)| {
            norm_case(dims, turned, pairs, weighted, forms, tol)
        })
        .collect();

    for c in &cases {
        let g = norm_rope_graph(
            128,
            c.heads,
            c.dim,
            c.turned,
            c.pairs,
            c.weighted,
            c.act.name() != "f32",
        );
        let x_raw: Vec<f32> = (0..c.rows * c.heads * c.dim)
            .map(|_| noise.draw())
            .collect();
        let x_in = Tensor::f32(vec![c.rows, c.heads, c.dim], c.act.roundtrip(&x_raw));
        let high = c.rows == 1 && c.heads == 16 && c.dim == 128;
        let pos_vals: Vec<u32> = (0..c.rows)
            .map(|r| {
                if r == 0 && high {
                    1_000_001
                } else {
                    (r as u32) * 17 + 3
                }
            })
            .collect();
        let pos_in = Tensor::u32(vec![c.rows], pos_vals);
        let weights: Vec<Tensor> = if c.weighted {
            let w_raw: Vec<f32> = (0..c.dim).map(|_| 0.5 + noise.draw()).collect();
            vec![Tensor::f32(vec![c.dim], c.weight.roundtrip(&w_raw))]
        } else {
            Vec::new()
        };
        let want = run(&g, &weights, 0, &[x_in.clone(), pos_in.clone()]).unwrap();

        let mut pins = Pins::all(c.weight);
        if c.act.name() != "f32" {
            pins = pins.activations(c.act);
        }
        let mut device = Device::guess(&settings).pinned(pins);
        if c.dim > 512 {
            device = device.favoring("norm_rope_metal");
        }
        let plan = lower(&g, 0, &[(Rows, c.rows as u64)], &device).unwrap();
        let base = match (c.weighted, c.pairs) {
            (true, Pairs::Halves) => "norm_rope_metal",
            (true, Pairs::Adjacent) => "norm_rope_metal_adj",
            (false, Pairs::Halves) => "rms_rope_metal",
            (false, Pairs::Adjacent) => "rms_rope_metal_adj",
        };
        let want_name = c.act.suffixed(base);
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&want_name),
            "expected {want_name} in {names:?}"
        );

        let mut runner = open(plan, &settings).unwrap();
        for (at, wt) in weights.iter().enumerate() {
            runner.load(at as u32, wt.view()).unwrap();
        }
        let got = runner.run(&[x_in.view(), pos_in.view()]).unwrap().remove(0);
        let got_f = got.floats().unwrap();
        let want_f = want[0].floats().unwrap();
        let diff = max_abs_diff(got_f, want_f);
        let limit = if high { 0.25 } else { c.tol };
        assert!(
            diff < limit,
            "r={} h={} d={} {:?} {:?} w={}: diff={diff:e}",
            c.rows,
            c.heads,
            c.dim,
            c.pairs,
            c.turned,
            c.weighted
        );
        if high {
            assert_pair0_close(got_f, want_f, c.heads, c.dim, c.pairs, c.tol);
        }
    }
}

#[test]
fn norm_rope_fast_path() {
    let mut metal = Platform {
        backend: "metal".into(),
        arch: "apple8".into(),
        name: "Apple M2 Max".into(),
        units: 38,
        bandwidth: 400e9,
        ..Platform::assumed(Limits::assumed())
    };
    metal.limits.msl_bfloat = true;
    let dev = Device::guess(&host())
        .on(metal)
        .pinned(Pins::all(BF16_FORM));
    for heads in [8usize, 16] {
        let g = norm_rope_graph(2048, heads, 128, None, Pairs::Halves, true, false);
        for rows in [1u64, 4, 2048] {
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name() == "norm_rope_metal"),
                "heads={heads} rows={rows}: {:?}",
                plan.steps
                    .iter()
                    .map(|s| s.kernel.name())
                    .collect::<Vec<_>>()
            );
            let report = explain(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert!(
                !report.has_fallbacks(),
                "heads={heads} rows={rows}: {}",
                report.format(10)
            );
        }
    }
    let g = tessera_testkit::freeze_local_rows(
        norm_rope_graph(2048, 8, 128, None, Pairs::Halves, true, false),
        16,
    );
    for (spec, want) in [
        ("norm_rope_metal:warps=8,rows=32,chip=apple8", 256),
        ("norm_rope_metal:warps=8,rows=16,chip=apple8", 128),
    ] {
        let mut d = dev.clone();
        d.knobs.parse(spec).unwrap();
        let plan = lower(&g, 0, &[(Rows, 32)], &d).unwrap();
        let s = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "norm_rope_metal")
            .unwrap();
        assert_eq!(s.kernel.needs().group_threads, want, "{spec}");
    }
}

/// Long-context RoPE phase matches FP64 on host and GPU.
#[test]
fn rope_high_position_phase() {
    let mut noise = Noise(47);
    let (rows, heads, dim) = (3usize, 4usize, 128usize);
    let x_val = Tensor::f32(
        vec![rows, heads, dim],
        (0..rows * heads * dim).map(|_| noise.draw()).collect(),
    );
    let p_val = Tensor::u32(vec![rows], vec![0, 131_072, 1_000_001]);
    let views = [x_val.view(), p_val.view()];
    for pairs in [Pairs::Halves, Pairs::Adjacent] {
        let g = rope_graph(heads, dim, 1e6, None, pairs, false, None);
        let want = run(&g, &[], 0, &[x_val.clone(), p_val.clone()]).unwrap();
        let want_f = want[0].floats().unwrap();
        for settings in runs() {
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &Device::guess(&settings)).unwrap();
            let got = open(plan, &settings).unwrap().run(&views).unwrap();
            assert_high_rows(
                got[0].floats().unwrap(),
                want_f,
                heads,
                dim,
                pairs,
                settings.gpu().is_some(),
                "rope",
            );
        }
    }
}

fn check_mrope_case(dim: usize, axes: usize, sec: [u32; 3], inter: bool, want_k: &str) {
    let mut noise = Noise(53);
    let rows = 3usize;
    let raw = [
        [0u32, 0, 0],
        [131_072, 131_075, 131_079],
        [1_000_001, 1_000_007, 1_000_013],
    ];
    let g = rope_graph(
        2,
        dim,
        1e6,
        None,
        Pairs::Halves,
        false,
        Some((axes, sec, inter)),
    );
    let x_val = Tensor::f32(
        vec![rows, 2, dim],
        (0..rows * 2 * dim).map(|_| noise.draw()).collect(),
    );
    let c_val = Tensor::u32(
        vec![rows, axes],
        raw.iter().flat_map(|r| &r[..axes]).copied().collect(),
    );
    let want = run(&g, &[], 0, &[x_val.clone(), c_val.clone()]).unwrap();
    let views = [x_val.view(), c_val.view()];
    for settings in runs() {
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &Device::guess(&settings)).unwrap();
        assert!(plan.steps.iter().any(|s| s.kernel.name() == want_k));
        let got = open(plan, &settings).unwrap().run(&views).unwrap();
        assert_high_rows(
            got[0].floats().unwrap(),
            want[0].floats().unwrap(),
            2,
            dim,
            Pairs::Halves,
            settings.gpu().is_some(),
            &format!("dim={dim} inter={inter}"),
        );
    }
}

/// Long-context MRoPE phase matches FP64 on host and GPU.
#[test]
fn mrope_high_pos() {
    check_mrope_case(128, 3, [24, 20, 20], true, "mrope_interleaved_angles");
    check_mrope_case(72, 2, [18, 18, 0], false, "mrope_angles");
}

fn has_rule(plan: &Plan, rule: &str) -> bool {
    plan.steps.iter().any(|s| s.rule == rule)
}

fn whole_graph(
    mask: Mask,
    [heads, kv_heads, width]: [u64; 3],
    max_s: u64,
    max_q: u64,
    max_k: u64,
    picks: Option<u64>,
) -> Graph {
    let mut dims = vec![
        Dim::bounded(Seqs, max_s),
        Dim::bounded(Rows, max_q),
        Dim::bounded(Context, max_k),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ];
    let q = Port {
        role: Role::Tokens,
        ty: TensorType::new([Seqs, Rows, Heads, HeadDim], DType::F32),
    };
    let kv = || Port {
        role: Role::Keys,
        ty: TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32),
    };
    let scale = 1.0f32 / (width as f32).sqrt();
    let (m, out) = if let Some(p) = picks {
        dims.push(Dim::fixed(DimName::Picks, p));
        let m = Model::new(dims);
        let ids = Port {
            role: Role::Keys,
            ty: TensorType::new([Seqs, Rows, DimName::Picks], DType::U32),
        };
        let [q, k, v, ids] = m.entry(EntryKind::Forward, [q, kv(), kv(), ids]);
        let (q, k, v) = (q.scale(1.0), k.scale(1.0), v.scale(1.0));
        let out = m.attend(mask, scale, [&q, &k, &v], Some(&ids));
        (m, out)
    } else {
        let m = Model::new(dims);
        let [q, k, v] = m.entry(EntryKind::Forward, [q, kv(), kv()]);
        let (q, k, v) = (q.scale(1.0), k.scale(1.0), v.scale(1.0));
        let out = m.attend(mask, scale, [&q, &k, &v], None);
        (m, out)
    };
    m.finish([(Role::Logits, &out)])
}

fn check_flash_runs(
    settings: &Settings,
    g: &Graph,
    inputs: &[Tensor],
    sizes: &[(DimName, u64)],
    label: &str,
) {
    let want = run(g, &[], 0, inputs).unwrap().remove(0);
    for (compute, pins, tol) in [
        (Compute::Exact, Pins::default(), 1e-4f32),
        (Compute::Bf16, Pins::default(), 5e-3f32),
        (
            Compute::Bf16,
            Pins::default().activations(BF16_FORM).outputs(BF16_FORM),
            2e-2,
        ),
    ] {
        let dev = Device::guess(settings)
            .with_compute(compute)
            .pinned(pins.clone());
        let plan = lower(g, 0, sizes, &dev).unwrap();
        assert!(
            has_rule(&plan, "flash_metal"),
            "{label} {compute:?} {pins:?}"
        );
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = open(plan, settings).unwrap().run(&views).unwrap().remove(0);
        let diff = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
        assert!(diff < tol, "{label} {compute:?} {pins:?}: diff={diff}");
    }
}

#[test]
fn flash_metal_matches() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut draws = Noise(123);
    let cases = [
        (
            Mask::Bidirectional,
            [4u64, 4, 128],
            1usize,
            97usize,
            97usize,
        ),
        (Mask::Bidirectional, [4, 4, 128], 1, 73, 130),
        (Mask::Bidirectional, [8, 4, 64], 1, 35, 141),
        (Mask::Causal, [4, 2, 128], 2, 70, 70),
        (Mask::Within(32), [4, 2, 64], 1, 64, 96),
        (Mask::Within(64), [4, 2, 256], 2, 73, 73),
        (Mask::Bidirectional, [4, 1, 512], 2, 41, 41),
    ];
    for (mask, dims, seqs, qn, kn) in cases {
        let [h, kvh, w] = dims.map(|d| d as usize);
        let g = whole_graph(mask, dims, seqs as u64, qn as u64, kn as u64, None);
        let inputs = [
            draws.tensor(vec![seqs, qn, h, w]),
            draws.tensor(vec![seqs, kn, kvh, w]),
            draws.tensor(vec![seqs, kn, kvh, w]),
        ];
        let sizes = [(Seqs, seqs as u64), (Rows, qn as u64), (Context, kn as u64)];
        check_flash_runs(
            &settings,
            &g,
            &inputs,
            &sizes,
            &format!("w={w} q={qn} k={kn}"),
        );
    }
    // Contiguous padded prefixes (MMA fast path) and sparse lists (fallback).
    let listed_cases: &[(Mask, [u64; 3], &[usize], bool)] = &[
        (Mask::Within(64), [4, 2, 256], &[19, 41, 73], true),
        (Mask::Bidirectional, [4, 1, 512], &[11, 41], true),
        (Mask::Causal, [4, 2, 128], &[7, 35], false),
        (Mask::Within(32), [4, 2, 256], &[29], false),
    ];
    for &(mask, dims, lens, contig) in listed_cases {
        let ([h, kvh, w], seqs, len) = (
            dims.map(|d| d as usize),
            lens.len(),
            *lens.iter().max().unwrap(),
        );
        let g = whole_graph(
            mask,
            dims,
            seqs as u64,
            len as u64,
            len as u64,
            Some(len as u64),
        );
        let mut ids = Vec::with_capacity(seqs * len * len);
        for &own in lens {
            for r in 0..len {
                for j in 0..len {
                    let v = if contig {
                        if j < own { j } else { len }
                    } else if r % 5 == 0 {
                        len
                    } else if j * 2 < own {
                        own - 1 - j * 2
                    } else {
                        len
                    };
                    ids.push(v as u32);
                }
            }
        }
        let inputs = [
            draws.tensor(vec![seqs, len, h, w]),
            draws.tensor(vec![seqs, len, kvh, w]),
            draws.tensor(vec![seqs, len, kvh, w]),
            Tensor::u32(vec![seqs, len, len], ids),
        ];
        let sizes = [
            (Seqs, seqs as u64),
            (Rows, len as u64),
            (Context, len as u64),
        ];
        check_flash_runs(
            &settings,
            &g,
            &inputs,
            &sizes,
            &format!("listed w={w} c={contig}"),
        );
    }
}
