//! YOLO26 interpreter, host CPU, GPU, and Ultralytics reference parity.

use std::path::Path;
use tessera_bundle::family::mobileclip2::MobileClip2;
use tessera_bundle::family::yolo26::Yolo26Variant;
use tessera_engine::form::F32_FORM;
use tessera_engine::progress::Progress;
use tessera_engine::yolo26::{
    Config, PoseConfig, Scale, YoloeConfig, program, program_pose, program_yoloe, spatial_ids,
};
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
    let mut inputs: Vec<Tensor> = spatial_ids(imgsz, imgsz)
        .tables
        .into_iter()
        .map(|(sh, data)| Tensor::u32(sh, data))
        .collect();
    inputs.push(Tensor::f32(vec![1, px, 3], img));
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
    assert!(db < 1e-3 && cb > 0.999_999, "{tag} box diff={db} cos={cb}");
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
    let mut inputs: Vec<Tensor> = spatial_ids(640, 640)
        .tables
        .into_iter()
        .map(|(sh, data)| Tensor::u32(sh, data))
        .collect();
    inputs.push(Tensor::f32(vec![1, 640 * 640, 3], pixels));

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

/// Verifies small 64x64 Pose26 matches interpreter on CPU and GPU.
pub fn pose_small_parity() {
    let g = program_pose(&PoseConfig::preset(Scale::S, 64));
    let weights = synthetic_weights(&g);
    let inputs = synthetic_inputs(64);
    let want = run(&g, &weights, 0, &inputs).unwrap();
    let packed: Vec<Weight> = weights.into_iter().map(Weight::Floats).collect();
    let recipe = Recipe {
        pins: Pins::all(F32_FORM).activations(F32_FORM).kept(F32_FORM),
        ..Recipe::default()
    };
    let cpu_s = Settings {
        backend: Pick::Host,
        ..Settings::default()
    };
    let mut cpu =
        Model::open_loaded(g.clone(), &recipe, &cpu_s, &packed, &Progress::default()).unwrap();
    assert!(!cpu.interpreted());
    let got_cpu = cpu.run(&inputs).unwrap();
    for (i, label) in ["box", "score", "kpt"].into_iter().enumerate() {
        let d = max_abs_diff(got_cpu[i].floats().unwrap(), want[i].floats().unwrap());
        assert!(d < 1e-4, "pose64 cpu {label} diff={d}");
    }
    if let Some(gs) = gpu_settings() {
        let mut gpu = Model::open_loaded(g, &recipe, &gs, &packed, &Progress::default()).unwrap();
        assert!(!gpu.interpreted());
        let got_gpu = gpu.run(&inputs).unwrap();
        for (i, label) in ["box", "score", "kpt"].into_iter().enumerate() {
            let d = max_abs_diff(got_gpu[i].floats().unwrap(), want[i].floats().unwrap());
            assert!(d < 1e-4, "pose64 gpu {label} diff={d}");
        }
    }
}

fn synthetic_yoloe_inputs(imgsz: u64, nc: usize, c3: usize) -> Vec<Tensor> {
    let mut inputs = synthetic_inputs(imgsz);
    let mut noise = Noise(0xE260 ^ nc as u64);
    for _ in 0..3 {
        let w: Vec<f32> = (0..nc * c3).map(|_| noise.draw() * 0.05).collect();
        let b: Vec<f32> = (0..nc).map(|_| noise.draw() * 0.02).collect();
        inputs.push(Tensor::f32(vec![nc, c3], w));
        inputs.push(Tensor::f32(vec![nc], b));
    }
    inputs
}

/// Verifies small 64x64 YOLOE-26 dynamic classes on CPU and GPU.
pub fn yoloe_small_parity() {
    let cfg = YoloeConfig::preset(Scale::N, 64);
    let c3 = cfg.c3 as usize;
    let g = program_yoloe(&cfg);
    let weights = synthetic_weights(&g);
    let packed: Vec<Weight> = weights.iter().cloned().map(Weight::Floats).collect();
    let recipe = Recipe {
        pins: Pins::all(F32_FORM).activations(F32_FORM).kept(F32_FORM),
        ..Recipe::default()
    };
    let cpu_s = Settings {
        backend: Pick::Host,
        ..Settings::default()
    };
    let mut cpu =
        Model::open_loaded(g.clone(), &recipe, &cpu_s, &packed, &Progress::default()).unwrap();
    let mut gpu = gpu_settings().map(|gs| {
        Model::open_loaded(g.clone(), &recipe, &gs, &packed, &Progress::default()).unwrap()
    });
    assert!(!cpu.interpreted());
    for nc in [4usize, 7] {
        let inputs = synthetic_yoloe_inputs(64, nc, c3);
        let want = run(&g, &weights, 0, &inputs).unwrap();
        let got_cpu = cpu.run(&inputs).unwrap();
        for (i, label) in ["box", "score"].into_iter().enumerate() {
            let d = max_abs_diff(got_cpu[i].floats().unwrap(), want[i].floats().unwrap());
            assert!(d < 1e-4, "yoloe64 nc={nc} cpu {label} diff={d}");
        }
        if let Some(gpu) = gpu.as_mut() {
            assert!(!gpu.interpreted());
            let got_gpu = gpu.run(&inputs).unwrap();
            for (i, label) in ["box", "score"].into_iter().enumerate() {
                let d = max_abs_diff(got_gpu[i].floats().unwrap(), want[i].floats().unwrap());
                assert!(d < 1e-4, "yoloe64 nc={nc} gpu {label} diff={d}");
            }
        }
    }
}

/// Verifies `yolo26s-pose.pt` and `yoloe-26l-seg.pt` against Ultralytics tensors.
#[allow(clippy::disallowed_methods)]
pub fn pose_yoloe_golden() {
    let Ok(dir) = std::env::var("TESSERA_YOLOE_REF") else {
        return;
    };
    let root = Path::new(&dir);
    let pixels: Vec<f32> = read_f32s(Path::new("/tmp/yolo26_cache/bus_lb_rgb.f32"))
        .into_iter()
        .map(|v| v / 255.0)
        .collect();
    let mut base_inputs: Vec<Tensor> = spatial_ids(640, 640)
        .tables
        .into_iter()
        .map(|(sh, data)| Tensor::u32(sh, data))
        .collect();
    base_inputs.push(Tensor::f32(vec![1, 640 * 640, 3], pixels));

    // 1. Pose26 (`yolo26s-pose.pt`)
    let loaded =
        tessera_bundle::family::yolo26::load(&root.join("yolo26s-pose.pt"), 640, Some("f32"))
            .unwrap();
    let recipe = Recipe {
        pins: loaded.pins.activations(F32_FORM).kept(F32_FORM),
        ..Recipe::default()
    };
    let want_b = read_f32s(&root.join("pose26s_boxes.f32"));
    let want_s = read_f32s(&root.join("pose26s_scores.f32"));
    let want_k = read_f32s(&root.join("pose26s_kpts.f32"));
    let cpu_s = Settings {
        backend: Pick::Host,
        ..Settings::default()
    };
    let mut cpu = Model::open_loaded(
        loaded.graph.clone(),
        &recipe,
        &cpu_s,
        &loaded.weights,
        &Progress::default(),
    )
    .unwrap();
    let got_cpu = cpu.run(&base_inputs).unwrap();
    check_pose_golden(
        &format!("pose26s cpu ({})", cpu.device()),
        &got_cpu,
        &want_b,
        &want_s,
        &want_k,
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
        let got_gpu = gpu.run(&base_inputs).unwrap();
        check_pose_golden(
            &format!("pose26s gpu ({})", gpu.device()),
            &got_gpu,
            &want_b,
            &want_s,
            &want_k,
        );
    }

    // 2. YOLOE-26L (`yoloe-26l-seg.pt` + `mobileclip2_b.ts`) for 14 home-ops & 4 ad-hoc labels.
    let loaded =
        tessera_bundle::family::yolo26::load(&root.join("yoloe-26l-seg.pt"), 640, Some("f32"))
            .unwrap();
    let Yolo26Variant::Yoloe(head) = loaded.variant else {
        panic!("expected YOLOE variant");
    };
    let recipe = Recipe {
        pins: loaded.pins.activations(F32_FORM).kept(F32_FORM),
        ..Recipe::default()
    };
    let clip_s = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let mut clip = MobileClip2::open(&root.join("mobileclip2_b.ts"), None, &clip_s).unwrap();
    let mut cpu = Model::open_loaded(
        loaded.graph.clone(),
        &recipe,
        &cpu_s,
        &loaded.weights,
        &Progress::default(),
    )
    .unwrap();
    let mut gpu = gpu_settings().map(|gs| {
        Model::open_loaded(
            loaded.graph,
            &recipe,
            &gs,
            &loaded.weights,
            &Progress::default(),
        )
        .unwrap()
    });
    let sets: [(&str, &[&str]); 2] = [
        (
            "14",
            &[
                "person",
                "car",
                "truck",
                "bicycle",
                "motorcycle",
                "dog",
                "cat",
                "bird",
                "package",
                "paper bag",
                "wheelie bin",
                "backpack",
                "ball",
                "toy",
            ],
        ),
        ("adhoc", &["bus", "person", "glasses", "backpack"]),
    ];
    for (tag, names) in sets {
        let raw_emb = clip.encode(names).unwrap();
        let tpe: Vec<Vec<f32>> = match &head.reprta {
            Some(r) => raw_emb.iter().map(|v| r.apply(v)).collect(),
            None => raw_emb,
        };
        let fused = head.fuse_prompts(&tpe).unwrap();
        let mut inputs = base_inputs.clone();
        for (w, b) in fused {
            inputs.push(Tensor::f32(vec![names.len(), head.c3], w));
            inputs.push(Tensor::f32(vec![names.len()], b));
        }
        let want_b = read_f32s(&root.join(format!("yoloe26l_{tag}_boxes.f32")));
        let want_s = read_f32s(&root.join(format!("yoloe26l_{tag}_scores.f32")));
        let got_cpu = cpu.run(&inputs).unwrap();
        check_golden(
            &format!("yoloe26l_{tag} cpu ({})", cpu.device()),
            &got_cpu,
            &want_b,
            &want_s,
        );
        if let Some(gpu) = gpu.as_mut() {
            let got_gpu = gpu.run(&inputs).unwrap();
            check_golden(
                &format!("yoloe26l_{tag} gpu ({})", gpu.device()),
                &got_gpu,
                &want_b,
                &want_s,
            );
        }
    }
}

fn check_pose_golden(tag: &str, got: &[Tensor], wb: &[f32], ws: &[f32], wk: &[f32]) {
    check_golden(tag, got, wb, ws);
    let gk = got[2].floats().unwrap();
    let (dk, ck) = (max_abs_diff(gk, wk), cosine_f32(gk, wk));
    eprintln!("{tag}: kpt={dk:.3e} (cos={ck:.7})");
    assert!(dk < 5e-4 && ck > 0.999_999, "{tag} kpt diff={dk} cos={ck}");
}

fn check_batched_static(
    tag: &str,
    g: Graph,
    weights: &[Weight],
    ids: &[Tensor],
    frames: &[Vec<f32>],
    extra: &[Tensor],
    settings: &Settings,
) {
    let recipe = Recipe {
        pins: Pins::all(F32_FORM).activations(F32_FORM).kept(F32_FORM),
        ..Recipe::default()
    };
    let mut model =
        Model::open_loaded(g, &recipe, settings, weights, &Progress::default()).unwrap();
    assert!(!model.interpreted(), "{tag}: interpreted fallback");
    let px = frames[0].len() / 3;
    let run_b = |m: &mut Model, imgs: &[&Vec<f32>]| -> Vec<Vec<f32>> {
        let mut flat = Vec::with_capacity(imgs.len() * px * 3);
        for f in imgs {
            flat.extend_from_slice(f);
        }
        let img = Tensor::f32(vec![imgs.len(), px, 3], flat);
        let mut refs: Vec<&Tensor> = ids.iter().collect();
        refs.push(&img);
        for t in extra {
            refs.push(t);
        }
        m.run_refs_static(&refs, ids.len())
            .unwrap()
            .into_iter()
            .map(|t| t.into_f32().unwrap())
            .collect()
    };
    // Pre-warm B=4, then verify B=1..4 reusing static ids.
    let ref_b4 = run_b(
        &mut model,
        &[&frames[0], &frames[1], &frames[2], &frames[3]],
    );
    let ref_b1: Vec<Vec<Vec<f32>>> = frames.iter().map(|f| run_b(&mut model, &[f])).collect();
    for (b_idx, want_outs) in ref_b1.iter().enumerate() {
        for (o_idx, want) in want_outs.iter().enumerate() {
            let chunk = want.len();
            let got = &ref_b4[o_idx][b_idx * chunk..(b_idx + 1) * chunk];
            let d = max_abs_diff(got, want);
            assert!(d < 1e-4, "{tag} B=4[{b_idx}] out={o_idx} diff={d}");
        }
    }
    for b in [2usize, 3, 4, 1] {
        let slice: Vec<&Vec<f32>> = frames[..b].iter().collect();
        let got_b = run_b(&mut model, &slice);
        for (b_idx, want_outs) in ref_b1[..b].iter().enumerate() {
            for (o_idx, want) in want_outs.iter().enumerate() {
                let chunk = want.len();
                let got = &got_b[o_idx][b_idx * chunk..(b_idx + 1) * chunk];
                let d = max_abs_diff(got, want);
                assert!(d < 1e-4, "{tag} B={b}[{b_idx}] out={o_idx} diff={d}");
            }
        }
    }
}

/// Verifies B=1..4 batching and static spatial-id reuse.
pub fn batch_and_static_parity() {
    let imgsz = 64u64;
    let px = (imgsz * imgsz) as usize;
    let ids: Vec<Tensor> = spatial_ids(imgsz, imgsz)
        .tables
        .into_iter()
        .map(|(sh, data)| Tensor::u32(sh, data))
        .collect();
    let frames: Vec<Vec<f32>> = (0..4u64)
        .map(|seed| {
            let mut noise = Noise(0xB47C_0000 ^ seed);
            (0..px * 3).map(|_| (noise.draw() + 1.0) * 0.5).collect()
        })
        .collect();
    let mut backends = vec![(
        "cpu",
        Settings {
            backend: Pick::Cpu,
            ..Settings::default()
        },
    )];
    if let Some(gs) = gpu_settings() {
        backends.push(("gpu", gs));
    }

    // 1. Standard Detect (`yolo26n`)
    let mut cfg = Config::preset(Scale::N, imgsz);
    cfg.max_seqs = 4;
    let g_det = program(&cfg);
    let w_det: Vec<Weight> = synthetic_weights(&g_det)
        .into_iter()
        .map(Weight::Floats)
        .collect();

    // 2. Pose26 (`yolo26s-pose`)
    let mut pcfg = PoseConfig::preset(Scale::S, imgsz);
    pcfg.base.max_seqs = 4;
    let g_pose = program_pose(&pcfg);
    let w_pose: Vec<Weight> = synthetic_weights(&g_pose)
        .into_iter()
        .map(Weight::Floats)
        .collect();

    // 3. YOLOE-26 (`nc = 5`)
    let mut ycfg = YoloeConfig::preset(Scale::N, imgsz);
    ycfg.base.max_seqs = 4;
    let c3 = ycfg.c3 as usize;
    let g_ye = program_yoloe(&ycfg);
    let w_ye: Vec<Weight> = synthetic_weights(&g_ye)
        .into_iter()
        .map(Weight::Floats)
        .collect();
    let nc = 5usize;
    let mut noise = Noise(0xE26B);
    let mut extra = Vec::with_capacity(6);
    for _ in 0..3 {
        let w: Vec<f32> = (0..nc * c3).map(|_| noise.draw() * 0.05).collect();
        let b: Vec<f32> = (0..nc).map(|_| noise.draw() * 0.02).collect();
        extra.push(Tensor::f32(vec![nc, c3], w));
        extra.push(Tensor::f32(vec![nc], b));
    }

    for (name, settings) in &backends {
        check_batched_static(
            &format!("detect-{name}"),
            g_det.clone(),
            &w_det,
            &ids,
            &frames,
            &[],
            settings,
        );
        check_batched_static(
            &format!("pose-{name}"),
            g_pose.clone(),
            &w_pose,
            &ids,
            &frames,
            &[],
            settings,
        );
        check_batched_static(
            &format!("yoloe-{name}"),
            g_ye.clone(),
            &w_ye,
            &ids,
            &frames,
            &extra,
            settings,
        );
    }
}
