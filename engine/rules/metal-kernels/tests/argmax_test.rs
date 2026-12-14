//! CPU parity tests for Metal argmax, top-k and batched matmul.

use tessera_kernels as _;
use tessera_metal_kernels as _;

use tessera_graph::DimName::{Context, Heads, Hidden, Rows, TopK};
use tessera_graph::{DType, Dim, DimName, Placement, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::module::module;
use tessera_lower::{Backend, Device, Pins, Settings, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{Bias, Gates, Route, route};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

fn metal_settings() -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Metal))
}

fn stress_data(rows: usize, width: usize) -> Vec<f32> {
    let mut noise = Noise(97);
    let mut out = Vec::with_capacity(rows * width);
    for r in 0..rows {
        match r % 6 {
            0 => out.extend((0..width).map(|_| noise.draw())),
            1 => out.extend(std::iter::repeat_n(f32::NEG_INFINITY, width)),
            2 => {
                for i in 0..width {
                    let v = match i % 7 {
                        0 => -0.0,
                        1 => 0.0,
                        2 => f32::NAN,
                        3 => f32::NEG_INFINITY,
                        _ => ((i % 13) as f32) - 6.0,
                    };
                    out.push(v);
                }
            }
            3 => out.extend(std::iter::repeat_n(2.5f32, width)),
            4 => {
                for i in 0..width {
                    out.push(if i % 97 == 5 {
                        f32::INFINITY
                    } else if i % 5 == 0 {
                        f32::NAN
                    } else {
                        -f32::MAX / ((i % 11 + 1) as f32)
                    });
                }
            }
            _ => out.extend((0..width).map(|i| (width - i) as f32 * 0.01)),
        }
    }
    out
}

#[test]
fn argmax_metal_matches_cpu() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let cases: &[(usize, usize, usize, &str)] = &[
        // Single-launch argmax (small width or many rows).
        (1, 1, 1, "argmax_row_metal"),
        (6, 7, 1, "argmax_row_metal"),
        (6, 513, 1, "argmax_row_metal"),
        (32, 16_384, 1, "argmax_row_metal"),
        // Split-width argmax (few rows, large vocab).
        (1, 32_771, 1, "argmax_fin_metal"),
        (4, 131_072, 1, "argmax_fin_metal"),
        (10, 16_384, 1, "argmax_fin_metal"),
        // Single-launch shared-memory small-k top-k.
        (6, 256, 8, "topk_small_metal"),
        (4, 513, 16, "topk_small_metal"),
        (6, 2048, 32, "topk_small_metal"),
        (3, 5, 8, "topk_small_metal"),
        // Two-stage lazy chunk-pop wide top-k.
        (6, 4_097, 8, "topk_select_metal"),
        (3, 65_539, 32, "topk_select_metal"),
        (1, 131_072, 8, "topk_select_metal"),
    ];
    for &(rows, width, k, expected) in cases {
        let model = Model::new(vec![
            Dim::fixed(TopK, k as u64),
            Dim::bounded(Context, width as u64),
            Dim::bounded(Rows, rows as u64),
        ]);
        let [x] = model.entry(
            EntryKind::Forward,
            [Port {
                role: Role::Tokens,
                ty: TensorType::new([Rows, Context], DType::F32),
            }],
        );
        let g = model.finish([(Role::Tokens, &x.top_k(TopK))]);
        let data = stress_data(rows, width);
        let input = Tensor::f32(vec![rows, width], data);
        let want = run(&g, &[], 0, std::slice::from_ref(&input)).unwrap();

        let sizes = [(Rows, rows as u64), (Context, width as u64)];
        let device = Device::guess(&settings);
        let plan = lower(&g, 0, &sizes, &device).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(
            names.contains(&expected),
            "rows={rows} width={width} k={k}: expected {expected} in {names:?}"
        );

        let mut runner = open(plan, &settings).unwrap();
        let got = runner.run(&[input.view()]).unwrap().remove(0);
        assert_eq!(
            got.indices().unwrap(),
            want[0].indices().unwrap(),
            "rows={rows} width={width} k={k}"
        );
    }

    // Split rank verifies nonzero `first` and `whole > width`.
    for &(width, k) in &[(512usize, 2usize), (512, 8), (16_384, 2), (16_384, 8)] {
        let model = Model::new(vec![
            Dim::fixed(TopK, k as u64),
            Dim::bounded(Context, width as u64),
            Dim::bounded(Rows, 2),
        ]);
        let mut ty = TensorType::new([Rows, Context], DType::F32);
        ty.placement = Placement::split(1);
        let [x] = model.entry(
            EntryKind::Forward,
            [Port {
                role: Role::Tokens,
                ty,
            }],
        );
        let g = model.finish([(Role::Tokens, &x.top_k(TopK))]);
        let device = Device::guess(&settings).ranked(vec![0, 1]).as_rank(1);
        let plan = lower(&g, 0, &[(Rows, 2), (Context, width as u64)], &device).unwrap();
        let half = width / 2;
        let local_k = k / 2;
        let mut data = vec![f32::NEG_INFINITY; 2 * width];
        for i in 0..local_k.min(4) {
            data[10 + i] = 100.0 - i as f32;
        }
        let input = Tensor::f32(vec![2, width], data);
        let mut runner = open(plan, &settings).unwrap();
        let got = runner.run(&[input.view()]).unwrap().remove(0);
        let idx: Vec<u32> = got
            .bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        assert_eq!(idx[0], (half + 10) as u32, "width={width} k={k}");
        assert_eq!(idx[local_k], width as u32, "row 1 all -inf should be whole");
    }
}

fn route_tensor(bf16: bool, shape: Vec<usize>, vals: Vec<f32>) -> Tensor {
    if bf16 {
        let bytes = BF16_FORM.pack(&vals);
        Tensor::from_bytes(shape, DType::Bf16, &bytes)
    } else {
        Tensor::f32(shape, vals)
    }
}

fn as_f32(t: &Tensor) -> Vec<f32> {
    if let Ok(fs) = t.floats() {
        return fs.to_vec();
    }
    let n: usize = t.shape.iter().product();
    (0..n).map(|i| BF16_FORM.unpack(t.bytes(), i)).collect()
}

#[test]
fn metal_route_parity() {
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut rng = Noise(0x2026_1206);
    // flags: bit0=bf16, bit1=input bias, bit2=softmax gates.
    let cases: &[(usize, u64, u64, u8, f32, &str)] = &[
        (1, 256, 8, 4, 1.0, "metal_route_wave"),
        (4, 256, 8, 4, 1.0, "metal_route_wave"),
        (2, 128, 8, 2, 2.5, "metal_route_wave"),
        (2, 256, 8, 5, 1.0, "metal_route_wave_bf16"),
        (4, 512, 10, 4, 1.0, "metal_route_wave512"),
        (40, 512, 10, 3, 1.0, "metal_route_wave512"),
        (2, 576, 8, 0, 1.0, "metal_route_wide"),
        (2, 576, 8, 3, 2.5, "metal_route_wide_bf16"),
    ];
    for &(rows, width, top_k, flags, scale, want_entry) in cases {
        let bf16 = (flags & 1) != 0;
        let bias = if (flags & 2) != 0 {
            Bias::Input
        } else {
            Bias::None
        };
        let gates = if (flags & 4) != 0 {
            Gates::Softmax
        } else {
            Gates::Picked
        };
        let spec = Route {
            width,
            top_k,
            max_rows: 64,
            bf16,
            bias,
            gates,
            scale,
        };
        let g = route(&spec);
        let pins = if bf16 {
            Pins::all(BF16_FORM)
                .activations(BF16_FORM)
                .outputs(BF16_FORM)
        } else {
            Pins::default()
        };
        let dev = Device::guess(&settings).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let entries: Vec<_> = plan
            .steps
            .iter()
            .filter_map(|s| match s.kernel.source() {
                Source::Fixed { entry, .. } => Some(entry),
                Source::Made(_) => None,
            })
            .collect();
        assert!(
            entries.contains(&want_entry),
            "{rows}x{width}x{top_k} bf16={bf16}: got {entries:?}"
        );
        let w = width as usize;
        let mut s_vals: Vec<f32> = (0..rows * w).map(|_| rng.draw() * 2.0).collect();
        if matches!(gates, Gates::Picked) {
            for v in &mut s_vals {
                *v = v.abs() + 0.05;
            }
        }
        let scores = route_tensor(bf16, vec![rows, w], s_vals);
        let wide_s = Tensor::f32(scores.shape.to_vec(), as_f32(&scores));
        let mut ins = vec![scores];
        let mut f32_ins = vec![wide_s];
        if !matches!(bias, Bias::None) {
            let b_vals: Vec<f32> = (0..w).map(|_| rng.draw() * 0.5).collect();
            let b = route_tensor(bf16, vec![w], b_vals);
            let wide_b = Tensor::f32(b.shape.to_vec(), as_f32(&b));
            ins.push(b);
            f32_ins.push(wide_b);
        }
        let f32_spec = Route {
            bf16: false,
            ..spec
        };
        let want = run(&route(&f32_spec), &[], 0, &f32_ins).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap();
        assert_eq!(got.len(), want.len());
        let tol = if bf16 { 2e-2 } else { 1e-4 };
        for (i, (g_t, w_t)) in got.iter().zip(&want).enumerate() {
            if let Ok(wu) = w_t.indices() {
                if !bf16 {
                    assert_eq!(
                        g_t.indices().unwrap(),
                        wu,
                        "ids[{i}] {rows}x{width}x{top_k}"
                    );
                }
            } else {
                let gf = as_f32(g_t);
                let off = max_abs_diff(&gf, w_t.floats().unwrap());
                assert!(
                    off < tol,
                    "gates[{i}] {rows}x{width}x{top_k} bf16={bf16}: off {off:e}"
                );
            }
        }
    }
    let dev = Device::guess(&settings);
    for width in [256u64, 512, 576] {
        let spec = Route {
            width,
            top_k: 8,
            max_rows: 4,
            bf16: false,
            bias: Bias::None,
            gates: Gates::Softmax,
            scale: 1.0,
        };
        let g = route(&spec);
        let plan = lower(&g, 0, &[(Rows, 2)], &dev).unwrap();
        let w = width as usize;
        let mut vals = vec![-1.0f32; 2 * w];
        for i in [5, 17, 33, 64, 128, 200, 210, 250] {
            vals[i] = 2.0;
        }
        vals[w + 3] = f32::NAN;
        let x = Tensor::f32(vec![2, w], vals);
        let want = run(&g, &[], 0, std::slice::from_ref(&x)).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        let got = runner.run(&[x.view()]).unwrap();
        let (gg, wg) = (as_f32(&got[0]), want[0].floats().unwrap());
        let (gi, wi) = (got[1].indices().unwrap(), want[1].indices().unwrap());
        for i in 0..wg.len() {
            assert_eq!(gg[i].is_nan(), wg[i].is_nan(), "w={width} slot {i}");
            assert!(
                wg[i].is_nan() || (gg[i] - wg[i]).abs() < 1e-5,
                "w={width} slot {i}: {} vs {}",
                gg[i],
                wg[i]
            );
            assert_eq!(gi[i], wi[i], "w={width} id {i}");
        }
    }
}

const OUT: DimName = DimName::named("Out");

fn batched_graph(batches: u64, n: u64, k: u64, act_in: bool) -> tessera_trace::Graph {
    let m = Model::new(vec![
        Dim::fixed(Heads, batches),
        Dim::bounded(Rows, 128),
        Dim::fixed(OUT, n),
        Dim::fixed(Hidden, k),
    ]);
    let [x, w] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Logits,
                ty: TensorType::new([Heads, Rows, Hidden], DType::F32),
            },
            Port {
                role: Role::Logits,
                ty: TensorType::new([Heads, OUT, Hidden], DType::F32),
            },
        ],
    );
    let y = if act_in {
        x.scale(1.0).matmul_rows(&w.scale(1.0))
    } else {
        x.matmul_rows(&w)
    };
    m.finish([(Role::Logits, &y)])
}

#[test]
fn batched_metal_matches_cpu() {
    let mut draws = Noise(97);
    // Decode (m=1..8), MMA prefill (m=17, 32, 65), and non-aligned edges.
    let cases = [
        (4usize, 1, 19, 128),
        (4, 4, 33, 256),
        (2, 8, 65, 512),
        (3, 17, 37, 67),
        (2, 32, 64, 128),
        (2, 65, 35, 132),
    ];
    for (batches, rows, n, k) in cases {
        let g = batched_graph(batches as u64, n as u64, k as u64, false);
        let x = Tensor::f32(
            vec![batches, rows, k],
            (0..batches * rows * k).map(|_| draws.draw()).collect(),
        );
        let w = Tensor::f32(
            vec![batches, n, k],
            (0..batches * n * k).map(|_| draws.draw()).collect(),
        );
        let want = run(&g, &[], 0, &[x.clone(), w.clone()]).unwrap();
        let file = module("kernels/batched", Backend::Metal).unwrap();
        let tunes = file.sweep();
        for (settings, tune) in runs()
            .iter()
            .flat_map(|s| tunes.iter().map(move |t| (s, t)))
        {
            let mut dev = Device::guess(settings);
            for knob in tune {
                dev.knobs.parse(knob).unwrap();
            }
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            let kname = plan.steps[0].kernel.name();
            if settings.gpu().is_some() {
                let want_name = if rows >= 16 {
                    "batched_metal_mma"
                } else {
                    "batched_metal"
                };
                assert_eq!(kname, want_name, "r={rows} k={k} picked {kname}");
            }
            let mut runner = open(plan, settings).unwrap();
            let got = runner.run(&[x.view(), w.view()]).unwrap().remove(0);
            let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
            let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            let off = max_abs_diff(got, want) / scale;
            let case = format!("{tune:?} b={batches} r={rows} n={n} k={k}");
            assert!(off < 1e-4, "{case}: off {off:e}");
        }
    }
}

#[test]
fn batched_metal_f16_parity() {
    use tessera_lower::form::F16_FORM;
    let Some(settings) = metal_settings() else {
        return;
    };
    let mut draws = Noise(197);
    for (batches, rows, n, k) in [(2usize, 64, 64, 64), (2, 37, 41, 50)] {
        let g = batched_graph(batches as u64, n as u64, k as u64, true);
        let x = Tensor::f32(
            vec![batches, rows, k],
            (0..batches * rows * k)
                .map(|_| draws.draw() * 0.5)
                .collect(),
        );
        let w = Tensor::f32(
            vec![batches, n, k],
            (0..batches * n * k).map(|_| draws.draw() * 0.5).collect(),
        );
        let want = run(&g, &[], 0, &[x.clone(), w.clone()]).unwrap();
        let dev = Device::guess(&settings)
            .pinned(Pins::default().activations(F16_FORM).outputs(F16_FORM));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        let bm = plan
            .steps
            .iter()
            .find(|s| s.rule == "batched_metal")
            .expect("batched_metal step");
        assert_eq!(bm.kernel.source().entry(), "bm_mma_f16");
        let mut runner = open(plan, &settings).unwrap();
        let got = runner.run(&[x.view(), w.view()]).unwrap().remove(0);
        let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
        let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        let off = max_abs_diff(got, want) / scale;
        assert!(off < 5e-3, "f16 {batches}x{rows}x{n}x{k}: off {off:e}");
    }
}
