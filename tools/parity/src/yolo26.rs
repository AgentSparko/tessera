//! YOLO26 interpreter, host CPU, GPU, and Ultralytics reference parity.

use std::path::Path;
use tessera_engine::form::F32_FORM;
use tessera_engine::progress::Progress;
use tessera_engine::yolo26::{Config, Scale, program, spatial_ids};
use tessera_engine::{Graph, Model, Pick, Pins, Recipe, Settings, Weight};
use tessera_interp::{Tensor, run};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn synthetic_weights(g: &Graph) -> Vec<Tensor> {
    let mut noise = Noise(0x26_00_26);
    g.weights
        .iter()
        .map(|w| {
            let shape: Vec<usize> =
                w.ty.shape
                    .0
                    .iter()
                    .map(|e| e.value(&g.dims, &|_| None).unwrap() as usize)
                    .collect();
            let count: usize = shape.iter().product();
            let scale = if shape.len() == 1 { 0.02 } else { 0.05 };
            let vals: Vec<f32> = (0..count).map(|_| noise.draw() * scale).collect();
            Tensor::f32(shape, vals)
        })
        .collect()
}

fn synthetic_inputs(imgsz: u64) -> Vec<Tensor> {
    let mut noise = Noise(0x51a7);
    let px = (imgsz * imgsz) as usize;
    let img: Vec<f32> = (0..px * 3).map(|_| (noise.draw() + 1.0) * 0.5).collect();
    let mut inputs = vec![Tensor::f32(vec![1, px, 3], img)];
    for (sh, data) in spatial_ids(imgsz, imgsz).tables {
        inputs.push(Tensor::u32(sh, data));
    }
    inputs
}

fn gpu_settings() -> Option<Settings> {
    crate::runs().into_iter().find(|s| s.gpu().is_some())
}

/// Verifies small 64x64 YOLO26n matches interpreter on CPU and GPU.
pub fn small_parity() {
    let g = program(&Config::preset(Scale::N, 64));
    let weights = synthetic_weights(&g);
    let inputs = synthetic_inputs(64);
    let want = run(&g, &weights, 0, &inputs).unwrap();
    let (want_boxes, want_scores) = (want[0].floats().unwrap(), want[1].floats().unwrap());
    let packed: Vec<Weight> = weights.into_iter().map(Weight::Floats).collect();
    let recipe = Recipe {
        pins: Pins::all(F32_FORM).activations(F32_FORM).kept(F32_FORM),
        ..Recipe::default()
    };

    for backend in [Pick::Cpu, Pick::Host] {
        let cpu_settings = Settings {
            backend,
            ..Settings::default()
        };
        let mut cpu = Model::open_loaded(
            g.clone(),
            &recipe,
            &cpu_settings,
            &packed,
            &Progress::default(),
        )
        .unwrap();
        assert!(!cpu.interpreted());
        let got_cpu = cpu.run(&inputs).unwrap();
        let diff_b = max_abs_diff(got_cpu[0].floats().unwrap(), want_boxes);
        let diff_s = max_abs_diff(got_cpu[1].floats().unwrap(), want_scores);
        eprintln!(
            "yolo26 small64 {} ({}): box={diff_b:.3e} score={diff_s:.3e}",
            backend.name(),
            cpu.device()
        );
        assert!(
            diff_b < 1e-4,
            "{} box max_abs_diff={diff_b}",
            backend.name()
        );
        assert!(
            diff_s < 1e-4,
            "{} score max_abs_diff={diff_s}",
            backend.name()
        );
    }

    if let Some(gs) = gpu_settings() {
        let mut gpu = Model::open_loaded(g, &recipe, &gs, &packed, &Progress::default()).unwrap();
        assert!(!gpu.interpreted());
        let got_gpu = gpu.run(&inputs).unwrap();
        let diff_b = max_abs_diff(got_gpu[0].floats().unwrap(), want_boxes);
        let diff_s = max_abs_diff(got_gpu[1].floats().unwrap(), want_scores);
        eprintln!(
            "yolo26 small64 gpu ({}): box={diff_b:.3e} score={diff_s:.3e}",
            gpu.device()
        );
        assert!(diff_b < 1e-4, "gpu box max_abs_diff={diff_b}");
        assert!(diff_s < 1e-4, "gpu score max_abs_diff={diff_s}");
    }
}

fn read_f32s(path: &Path) -> Vec<f32> {
    let raw = std::fs::read(path).unwrap();
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn check_golden(tag: &str, got: &[Tensor], want_b: &[f32], want_s: &[f32]) {
    let (gb, gs) = (got[0].floats().unwrap(), got[1].floats().unwrap());
    let (db, ds) = (max_abs_diff(gb, want_b), max_abs_diff(gs, want_s));
    let (cb, cs) = (cosine_f32(gb, want_b), cosine_f32(gs, want_s));
    eprintln!("{tag}: box={db:.3e} (cos={cb:.7}) score={ds:.3e} (cos={cs:.7})");
    assert!(db < 5e-4 && cb > 0.999_999, "{tag} box diff={db} cos={cb}");
    assert!(
        ds < 1e-5 && cs > 0.999_999,
        "{tag} score diff={ds} cos={cs}"
    );
}

/// Verifies `yolo26n.pt` and `yolo26m.pt` against Ultralytics PyTorch tensors.
#[allow(clippy::disallowed_methods)]
pub fn golden_parity() {
    let Ok(dir) = std::env::var("TESSERA_YOLO26_REF") else {
        return;
    };
    let root = Path::new(&dir);
    let pixels: Vec<f32> = read_f32s(&root.join("bus_lb_rgb.f32"))
        .into_iter()
        .map(|v| v / 255.0)
        .collect();
    let mut inputs = vec![Tensor::f32(vec![1, 640 * 640, 3], pixels)];
    for (sh, data) in spatial_ids(640, 640).tables {
        inputs.push(Tensor::u32(sh, data));
    }

    for name in ["yolo26n", "yolo26m"] {
        let pt = root.join(format!("{name}.pt"));
        let want_b = read_f32s(&root.join(format!("{name}_boxes.f32")));
        let want_s = read_f32s(&root.join(format!("{name}_scores.f32")));
        let loaded = tessera_bundle::family::yolo26::load(&pt, 640, Some("f32")).unwrap();
        let recipe = Recipe {
            pins: loaded.pins.activations(F32_FORM).kept(F32_FORM),
            ..Recipe::default()
        };

        let cpu_settings = Settings {
            backend: Pick::Cpu,
            ..Settings::default()
        };
        let mut cpu = Model::open_loaded(
            loaded.graph.clone(),
            &recipe,
            &cpu_settings,
            &loaded.weights,
            &Progress::default(),
        )
        .unwrap();
        assert!(!cpu.interpreted());
        let got_cpu = cpu.run(&inputs).unwrap();
        check_golden(
            &format!("{name} cpu ({})", cpu.device()),
            &got_cpu,
            &want_b,
            &want_s,
        );

        if let Some(gs) = gpu_settings() {
            let mut gpu = Model::open_loaded(
                loaded.graph,
                &recipe,
                &gs,
                &loaded.weights,
                &Progress::default(),
            )
            .unwrap();
            assert!(!gpu.interpreted());
            let got_gpu = gpu.run(&inputs).unwrap();
            check_golden(
                &format!("{name} gpu ({})", gpu.device()),
                &got_gpu,
                &want_b,
                &want_s,
            );
            let cg_b = max_abs_diff(got_cpu[0].floats().unwrap(), got_gpu[0].floats().unwrap());
            let cg_s = max_abs_diff(got_cpu[1].floats().unwrap(), got_gpu[1].floats().unwrap());
            eprintln!("{name} cpu-vs-gpu: box={cg_b:.3e} score={cg_s:.3e}");
            assert!(
                cg_b < 5e-4 && cg_s < 1e-5,
                "{name} cpu-vs-gpu box={cg_b} score={cg_s}"
            );
        }
    }
}
