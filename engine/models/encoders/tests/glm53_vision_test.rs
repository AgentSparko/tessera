use tessera_graph::{PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Device, Dtype, Pins, Recipe, Settings, Site, View, lower};
use tessera_models_encoders::glm53_vision::{Config, MERGED, vision_program};
use tessera_rules as _;
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, weights};
use tessera_trace::Linear;

fn shape_of(ty: &TensorType, dims: &[tessera_graph::Dim]) -> Vec<u64> {
    ty.shape
        .0
        .iter()
        .map(|e| e.value(dims, &|_| None).unwrap())
        .collect()
}

/// Released GLM-5.3 vision graph has 347 weights and expected shapes.
#[test]
fn released_weight_inventory() {
    let g = vision_program::<Linear>(&Config::glm53(8000));
    assert_eq!(g.weights.len(), 347);
    let shape = |name: &str| {
        let w = g
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == name)
            .unwrap();
        shape_of(&w.ty, &g.dims)
    };
    assert_eq!(shape("patch_proj"), [1024, 1176]);
    assert_eq!(shape("blocks.0.qkv"), [3072, 1024]);
    assert_eq!(shape("blocks.23.q_norm"), [64]);
    assert_eq!(shape("downsample"), [4096, 4096]);
    assert_eq!(shape("merger.down"), [6144, 10_240]);

    let gf = vision_program::<Linear>(&Config::glm53f(8000));
    assert_eq!(gf.weights.len(), 347);
    let down = gf
        .weights
        .iter()
        .find(|w| PathSeg::dotted(&w.path) == "merger.down")
        .unwrap();
    assert_eq!(shape_of(&down.ty, &gf.dims), [4096, 10_240]);
}

/// Lowered host execution matches interpreter and isolates packed images.
#[test]
fn small_vision_matches_interp() {
    let cfg = Config::small();
    let g = vision_program::<Linear>(&cfg);
    let ws = weights(&g, &mut Noise(41));
    let merged = 4usize;
    let pdim = cfg.patch_dim() as usize;
    let mut rng = Noise(99);
    let patches: Vec<f32> = (0..merged * 4 * pdim).map(|_| rng.draw() * 2.0).collect();
    let mut rot = Vec::with_capacity(merged * 4 * 3);
    for blk in 0..merged {
        let img_blk = blk % 2;
        for (dr, dc) in [(0u32, 0u32), (0, 1), (1, 0), (1, 1)] {
            rot.extend_from_slice(&[dr, img_blk as u32 * 2 + dc, 0]);
        }
    }
    // Two packed 2-merged-token images: [0, 8) and [8, 16).
    let mut bounds = Vec::with_capacity(merged * 4 * 2);
    for i in 0..merged * 4 {
        let (b0, b1) = if i < 8 { (0u32, 8u32) } else { (8u32, 16u32) };
        bounds.extend_from_slice(&[b0, b1]);
    }
    let inputs = [
        Tensor::f32(vec![merged, 4, pdim], patches.clone()),
        Tensor::u32(vec![merged, 4, 3], rot.clone()),
        Tensor::u32(vec![merged, 4, 2], bounds.clone()),
    ];
    let want = run(&g, &ws, 0, &inputs).unwrap();
    let want_f = want[0].floats().unwrap();
    assert_eq!(want[0].shape, [merged, cfg.out_hidden as usize]);

    // Perturbing image 1 must not alter image 0 outputs.
    let mut patches2 = patches;
    for x in &mut patches2[8 * pdim..] {
        *x = -*x + 5.0;
    }
    let alt = run(
        &g,
        &ws,
        0,
        &[
            Tensor::f32(vec![merged, 4, pdim], patches2),
            Tensor::u32(vec![merged, 4, 3], rot),
            Tensor::u32(vec![merged, 4, 2], bounds),
        ],
    )
    .unwrap();
    let half = 2 * cfg.out_hidden as usize;
    assert_eq!(&alt[0].floats().unwrap()[..half], &want_f[..half]);
    assert_ne!(&alt[0].floats().unwrap()[half..], &want_f[half..]);

    // Lowered host plan matches CPU interpreter closely.
    let settings = Settings::default();
    let plan = lower(&g, 0, &[(MERGED, merged as u64)], &Device::guess(&settings)).unwrap();
    let mut runner = open(plan, &settings).unwrap();
    for (i, w) in ws.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<View<'_>> = inputs.iter().map(Tensor::view).collect();
    let got_f = runner.run(&views).unwrap()[0].floats().unwrap().to_vec();
    let scale = want_f.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    let (rel, cos) = (
        max_abs_diff(&got_f, want_f) / scale,
        cosine_f32(&got_f, want_f),
    );
    assert!(rel < 1e-4 && cos > 0.99999, "rel {rel:e} cos {cos}");
}

fn ref_gelu(v: f32) -> f32 {
    let z = v * std::f32::consts::FRAC_1_SQRT_2;
    let az = z.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * az);
    let p = ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_7) * t - 0.284_496_74) * t
        + 0.254_829_6)
        * t;
    0.5 * v * (1.0 + (1.0 - p * (-az * az).exp()).copysign(z))
}

/// Independent scalar reference matching `glm53_vision.cuh` math.
fn ref_forward(
    cfg: &Config,
    g: &tessera_graph::Graph,
    ws: &[Tensor],
    patches: &[f32],
    rot: &[u32],
) -> Vec<f32> {
    let wf = |name: &str| -> &[f32] {
        let i = g
            .weights
            .iter()
            .position(|w| PathSeg::dotted(&w.path) == name);
        ws[i.unwrap()].floats().unwrap()
    };
    let mm = |x: &[f32], k: usize, w: &[f32], b: Option<&[f32]>| -> Vec<f32> {
        let (m, n) = (x.len() / k, w.len() / k);
        (0..m)
            .flat_map(|r| {
                (0..n).map(move |c| {
                    let dot: f32 = (0..k).map(|j| x[r * k + j] * w[c * k + j]).sum();
                    dot + b.map_or(0.0, |bv| bv[c])
                })
            })
            .collect()
    };
    let lin = |x: &[f32], k: usize, w: &str, b: Option<&str>| mm(x, k, wf(w), b.map(wf));
    let aff = |x: &[f32], k: usize, p: &str, s: &str| {
        lin(x, k, &format!("{p}.{s}"), Some(&format!("{p}.{s}_bias")))
    };
    let rms = |x: &[f32], d: usize, wn: &str| -> Vec<f32> {
        let w = wf(wn);
        x.chunks_exact(d)
            .flat_map(|row| {
                let s = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
                let rs = (s + cfg.eps).sqrt().recip();
                row.iter().zip(w).map(move |(&v, &wv)| v * rs * wv)
            })
            .collect()
    };
    let swiglu = |gv: &[f32], uv: &[f32]| -> Vec<f32> {
        gv.iter()
            .zip(uv)
            .map(|(&g1, &u1)| {
                let g1 = g1.min(cfg.swiglu_limit);
                (g1 / (1.0 + (-g1).exp())) * u1.clamp(-cfg.swiglu_limit, cfg.swiglu_limit)
            })
            .collect()
    };
    let (vd, vi, vh) = (
        cfg.hidden as usize,
        cfg.intermediate as usize,
        cfg.heads as usize,
    );
    let (vhd, pdim) = (cfg.head_dim() as usize, cfg.patch_dim() as usize);
    let (md, mi) = (cfg.merger_hidden as usize, cfg.merger_intermediate as usize);
    let (n, rf) = (patches.len() / pdim, vhd / 4);
    let mut x = lin(patches, pdim, "patch_proj", Some("patch_bias"));
    for l in 0..cfg.depth as usize {
        let p = format!("blocks.{l}");
        let qkv = aff(&rms(&x, vd, &format!("{p}.norm1")), vd, &p, "qkv");
        let take = |off: usize| -> Vec<f32> {
            qkv.chunks_exact(3 * vd)
                .flat_map(|r| r[off..off + vd].iter().copied())
                .collect()
        };
        let mut q = rms(&take(0), vhd, &format!("{p}.q_norm"));
        let mut k = rms(&take(vd), vhd, &format!("{p}.k_norm"));
        let v = take(2 * vd);
        for buf in [&mut q, &mut k] {
            for i in 0..n {
                for hd in 0..vh {
                    let base = (i * vh + hd) * vhd;
                    for j in 0..vhd / 2 {
                        let exp = -((2 * (j % rf)) as f32) / (2 * rf) as f32;
                        let inv = cfg.rope_theta.powf(exp);
                        let (s, c) = (rot[i * 3 + usize::from(j >= rf)] as f32 * inv).sin_cos();
                        let (a, b) = (buf[base + j], buf[base + j + vhd / 2]);
                        (buf[base + j], buf[base + j + vhd / 2]) = (a * c - b * s, b * c + a * s);
                    }
                }
            }
        }
        let scale = (vhd as f32).sqrt().recip();
        let mut o = vec![0.0f32; n * vd];
        for hd in 0..vh {
            for qi in 0..n {
                let qh = &q[(qi * vh + hd) * vhd..][..vhd];
                let sc: Vec<f32> = (0..n)
                    .map(|ki| {
                        let kh = &k[(ki * vh + hd) * vhd..][..vhd];
                        qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale
                    })
                    .collect();
                let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                let inv_s = ex.iter().sum::<f32>().recip();
                for ki in 0..n {
                    for d in 0..vhd {
                        o[(qi * vh + hd) * vhd + d] += ex[ki] * inv_s * v[(ki * vh + hd) * vhd + d];
                    }
                }
            }
        }
        let ao = aff(&o, vd, &p, "proj");
        x.iter_mut().zip(&ao).for_each(|(xi, ai)| *xi += *ai);
        let h2 = rms(&x, vd, &format!("{p}.norm2"));
        let sw = swiglu(&aff(&h2, vd, &p, "gate"), &aff(&h2, vd, &p, "up"));
        let mo = aff(&sw, vi, &p, "down");
        x.iter_mut().zip(&mo).for_each(|(xi, mi_v)| *xi += *mi_v);
    }
    let post = rms(&x, vd, "post_norm");
    // Explicit `k_perm_downsample`: `[O, C, 4] -> [O, 4, C]`.
    let raw = wf("downsample");
    let ds_w: Vec<f32> = (0..md)
        .flat_map(|o| (0..4 * vd).map(move |k| raw[o * 4 * vd + (k % vd) * 4 + k / vd]))
        .collect();
    let ds = mm(&post, 4 * vd, &ds_w, Some(wf("downsample_bias")));
    let mp = lin(&ds, md, "merger.proj", None);
    let (ln_w, ln_b) = (wf("merger.ln_w"), wf("merger.ln_b"));
    let lg: Vec<f32> = mp
        .chunks_exact(md)
        .flat_map(|row| {
            let mean = row.iter().sum::<f32>() / md as f32;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / md as f32;
            let rs = (var + cfg.eps).sqrt().recip();
            (0..md).map(move |c| ref_gelu((row[c] - mean) * rs * ln_w[c] + ln_b[c]))
        })
        .collect();
    let msw = swiglu(
        &lin(&lg, md, "merger.gate", None),
        &lin(&lg, md, "merger.up", None),
    );
    lin(&msw, mi, "merger.down", None)
}

/// Vision graph matches independent `glm53_vision.cuh` scalar math.
#[test]
fn matches_ref_math() {
    let cfg = Config::small();
    let g = vision_program::<Linear>(&cfg);
    let ws = weights(&g, &mut Noise(73));
    let (merged, pdim) = (6usize, cfg.patch_dim() as usize);
    let mut rng = Noise(105);
    let patches: Vec<f32> = (0..merged * 4 * pdim).map(|_| rng.draw() * 2.0).collect();
    let mut rot = Vec::with_capacity(merged * 4 * 3);
    for (mr, mc) in [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)] {
        for (dr, dc) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            rot.extend_from_slice(&[mr * 2 + dr, mc * 2 + dc, 0]);
        }
    }
    let bounds: Vec<u32> = (0..merged * 4)
        .flat_map(|_| [0, (merged * 4) as u32])
        .collect();
    let inputs = [
        Tensor::f32(vec![merged, 4, pdim], patches.clone()),
        Tensor::u32(vec![merged, 4, 3], rot.clone()),
        Tensor::u32(vec![merged, 4, 2], bounds),
    ];
    let got = run(&g, &ws, 0, &inputs).unwrap();
    let want = ref_forward(&cfg, &g, &ws, &patches, &rot);
    let got_f = got[0].floats().unwrap();
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
    let (rel, cos) = (max_abs_diff(got_f, &want) / scale, cosine_f32(got_f, &want));
    assert!(rel < 1e-5 && cos > 0.999_999, "rel {rel:e} cos {cos}");
}

/// Lowers a vision tower under its shipped native-exact recipe.
fn native_exact(
    g: &tessera_graph::Graph,
    probe: &[(tessera_graph::DimName, u64)],
    at: &[(tessera_graph::DimName, u64)],
    gpus: &[(&str, &str, &str)],
) -> Vec<(String, Vec<tessera_lower::Step>, Option<&'static str>)> {
    use tessera_engine_hooks::resolve_activations;
    use tessera_gpukit::Platform;
    let mut recipe = Recipe {
        pins: Pins::all(BF16_FORM)
            .native_activations()
            .site(Site::Residual, BF16_FORM),
        dtype: vec![Dtype::new(":operand", "f32").unwrap()],
        ..Recipe::default()
    };
    recipe.settle();
    let mut plans = Vec::new();
    for &(be, arch, kernel) in gpus {
        let dev = Device::default()
            .on(Platform::preset(be, arch).unwrap())
            .with(&recipe);
        let resolved = resolve_activations(&dev, g, 0, probe).unwrap();
        let pins = &resolved.pins;
        assert_eq!(pins.activations.name(), BF16_FORM.name(), "{be} {arch}");
        assert_eq!(resolved.compute, Compute::Exact, "{be} {arch}");
        let residual = pins.site_form(Site::Residual).map(|f| f.name());
        assert_eq!(residual, Some(BF16_FORM.name()), "{be} {arch}");
        let plan = lower(g, 0, at, &resolved).unwrap();
        let packed = plan.steps.into_iter().filter(|s| s.kernel.name() == kernel);
        let logits = pins.site_form(Site::Logits).map(|f| f.name());
        plans.push((format!("{be} {arch}"), packed.collect(), logits));
    }
    let host = Device::default().with(&recipe);
    let f32_devs = [("cuda", "sm_75"), ("metal", "applegpu_g15s")].map(|(be, arch)| {
        Device::default()
            .on(Platform::preset(be, arch).unwrap())
            .with(&recipe)
    });
    for dev in f32_devs.iter().chain([&host]) {
        let got = resolve_activations(dev, g, 0, probe).unwrap();
        assert_eq!(got.pins.activations.name(), F32_FORM.name());
        assert!(got.pins.site_form(Site::Residual).is_none());
    }
    plans
}

#[test]
fn vision_native_exact() {
    use tessera_models_encoders::nemotron_parse::{Config, MERGED, VisionConfig, vision_program};
    let vcfg = VisionConfig {
        depth: 2,
        ..Config::nemotron_parse_vision(3200)
    };
    let g = vision_program::<Linear>(&vcfg);
    let probe = [(MERGED, vcfg.max_merged)];
    let gpus = [
        ("cuda", "sm_121", "flash_packed_cuda"),
        ("rocm", "gfx1151", "flash_packed_rocm"),
    ];
    for (name, packed, _) in native_exact(&g, &probe, &probe, &gpus) {
        assert_eq!(packed.len(), vcfg.depth as usize, "{name}");
        for s in packed {
            assert_eq!(s.reads[0], s.reads[1], "{name}");
            assert_eq!(s.reads[1], s.reads[2], "{name}");
        }
    }
}

#[test]
fn glm53_vision_native_exact() {
    let vcfg = Config::glm53(8000);
    let g = vision_program::<Linear>(&vcfg);
    let gpus = [
        ("cuda", "sm_121", "flash_packed_cuda"),
        ("cuda", "sm_120", "flash_packed_cuda"),
        ("rocm", "gfx1151", "flash_packed_rocm"),
    ];
    let probe = [(MERGED, vcfg.max_merged)];
    for (name, packed, logits) in native_exact(&g, &probe, &[(MERGED, 1369)], &gpus) {
        assert_eq!(packed.len(), vcfg.depth as usize, "{name}");
        assert_eq!(logits, Some(F32_FORM.name()), "{name}");
    }
}
