//! Lowering, knob, and CUDA parity tests for `kimi_attn_res_cuda`.

use tessera_cuda_dflash as _;
use tessera_gpukit::backend::{Backend as Gpu, picked};
use tessera_graph::{DType, Dim, DimExpr, DimName::Rows, EntryKind, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Limits, Pins, Platform, Source, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Linear, Model, Norm, Port, Role};

const RULE: &str = "kimi_attn_res_cuda";

fn kar_graph(prev: u64, width: u64, norm: bool, dt: DType, dyn_w: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 4096)]);
    let c = DimExpr::Const;
    let w1 = TensorType::new(vec![c(width)], dt);
    let wp = TensorType::new(vec![c(1), c(width)], dt);
    let wt = |n: &str, ty| m.weight(&[PathSeg::Field(n.into())], ty);
    let pt = |sh| Port {
        role: Role::Logits,
        ty: TensorType::new(sh, dt),
    };
    let (j, l, rn, rp) = if dyn_w {
        let [j, l, ri, pi] = m.entry(
            EntryKind::Forward,
            [
                pt(vec![Rows.into(), c(prev * width)]),
                pt(vec![Rows.into(), c(width)]),
                pt(vec![c(width)]),
                pt(vec![c(1), c(width)]),
            ],
        );
        (j, l, Norm::of(ri.add(&ri)), Linear::of(pi.add(&pi)))
    } else {
        let [j, l] = m.entry(
            EntryKind::Forward,
            [
                pt(vec![Rows.into(), c(prev * width)]),
                pt(vec![Rows.into(), c(width)]),
            ],
        );
        (
            j,
            l,
            Norm::of(wt("res_norm", w1.clone())),
            Linear::of(wt("res_proj", wp)),
        )
    };
    let on = norm.then(|| Norm::of(wt("out_norm", w1)));
    let sh = |d| vec![Rows.into(), c(d), c(width)];
    let sc = |x: &tessera_trace::Tensor, d| {
        x.rms_norm(&rn, 1e-5)
            .matmul(&rp)
            .reshape(vec![Rows.into(), c(d)])
    };
    let p = sc(&j.reshape(sh(prev)), prev).concat(&sc(&l, 1)).softmax();
    let mix = j.concat(&l).reshape(sh(prev + 1)).mix(1, &p);
    let out = on.as_ref().map_or(mix.clone(), |n| mix.rms_norm(n, 1e-5));
    m.finish([(Role::Logits, &out)])
}

#[test]
fn kar_lower_parity() {
    let mut lim = Limits::assumed();
    (lim.lanes, lim.group_bytes, lim.dynamic_group_bytes) = (32, 48 << 10, 99 << 10);
    let mut plat = Platform::host(lim);
    (plat.backend, plat.arch, plat.name) = ("cuda".into(), "sm_121a".into(), "GB10".into());
    let pin = |f| Pins::all(f).activations(f).outputs(f);
    let mut dev = Device::default().on(plat).pinned(pin(BF16_FORM));
    let flag_of = |s: &tessera_lower::Step| {
        s.kernel.launches(s)[0]
            .args
            .iter()
            .filter_map(|a| a.u32())
            .next_back()
            .unwrap()
    };
    for (n, want) in [(true, "kimi_attn_res_norm_cuda"), (false, RULE)] {
        let g = kar_graph(8, 7168, n, DType::Bf16, false);
        let p = lower(&g, 0, &[(Rows, 1024)], &dev).unwrap();
        assert_eq!((p.steps.len(), p.steps[0].kernel.name()), (1, want));
        assert_ne!(flag_of(&p.steps[0]) & 0x80, 0);
    }
    // Low-M wide rows use 2-step multi-CTA split-H by default.
    for (n, want) in [
        (true, "kimi_attn_res_split_norm_cuda"),
        (false, "kimi_attn_res_split_cuda"),
    ] {
        let g = kar_graph(8, 7168, n, DType::Bf16, false);
        let p = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(p.steps.len(), 2);
        assert_eq!(p.steps[0].kernel.name(), "kimi_attn_res_split_score_cuda");
        assert_eq!(p.steps[1].kernel.name(), want);
        assert_ne!(flag_of(&p.steps[0]) & 0x80, 0);
    }
    // Dynamic res_norm/res_proj clear static-weight preload flag bit 7.
    let g_dyn = kar_graph(4, 7168, false, DType::Bf16, true);
    for (rows, want) in [(1u64, "kimi_attn_res_split_score_cuda"), (16, RULE)] {
        let p = lower(&g_dyn, 0, &[(Rows, rows)], &dev).unwrap();
        let kar = p.steps.iter().find(|s| s.kernel.name() == want).unwrap();
        assert_eq!(flag_of(kar) & 0x80, 0);
    }
    for k in ["warps=8", "trips=7", "min_groups=3"] {
        dev.knobs.parse(&format!("kimi_attn_res:{k}")).unwrap();
    }
    let g = kar_graph(4, 7168, true, DType::Bf16, false);
    let mtl = Device::default()
        .on(Platform::preset("metal", "applegpu_g15s").unwrap())
        .pinned(pin(BF16_FORM));
    assert!(
        lower(&g, 0, &[(Rows, 16)], &mtl)
            .unwrap()
            .steps
            .iter()
            .all(|s| s.rule != RULE)
    );
    let p = lower(&g, 0, &[(Rows, 16)], &dev).unwrap();
    let Source::Fixed { text, .. } = p.steps[0].kernel.source() else {
        panic!("fixed")
    };
    let s = format!("{text:?}");
    assert!(s.contains("KAR_WARPS 8") && s.contains("KAR_TRIPS 7"));
    assert!(s.contains("KAR_MIN_GROUPS 3"));
    let cu = runs().into_iter().find(|s| s.gpu() == Some(Gpu::Cuda));
    let Some(set) = cu.filter(|_| picked() == Some(Gpu::Cuda)) else {
        return;
    };
    let mut rng = Noise(0x4B31);
    let mk = |sh: &[usize], bf, sc: f32, r: &mut Noise| {
        let v: Vec<f32> = (0..sh.iter().product()).map(|_| r.draw() * sc).collect();
        if bf {
            Tensor::from_bytes(sh.to_vec(), DType::Bf16, &BF16_FORM.pack(&v))
        } else {
            Tensor::f32(sh.to_vec(), v)
        }
    };
    let f32s = |xs: &[Tensor]| -> Vec<_> {
        xs.iter()
            .map(|t| Tensor::f32(t.shape.clone(), t.view().to_f32().unwrap()))
            .collect()
    };
    let cases = [
        (1, 1, 128, true, false, 1e-5),
        (4, 8, 7168, true, false, 1e-5),
        (8, 3, 7168, false, false, 1e-5),
        (16, 4, 12288, true, false, 1e-5),
        (4, 8, 7168, true, true, 2e-2),
        (512, 8, 7168, true, true, 2e-2),
        (1024, 8, 7168, true, true, 2e-2),
    ];
    for (rows, prev, w, norm, bf, tol) in cases {
        let (dt, form) = if bf {
            (DType::Bf16, BF16_FORM)
        } else {
            (DType::F32, F32_FORM)
        };
        let g = kar_graph(prev, w, norm, dt, false);
        let d = Device::guess(&set).pinned(pin(form));
        let p = lower(&g, 0, &[(Rows, rows)], &d).unwrap();
        let want_steps = if rows <= 8 && w >= 4096 { 2 } else { 1 };
        assert_eq!(p.steps.len(), want_steps);
        assert!(p.steps.iter().all(|s| s.rule == RULE));
        let (r, pr, wu) = (rows as usize, prev as usize, w as usize);
        let sc = (wu as f32).sqrt().recip();
        let mut ws = vec![mk(&[wu], bf, 1.0, &mut rng), mk(&[1, wu], bf, sc, &mut rng)];
        if norm {
            ws.push(mk(&[wu], bf, 1.0, &mut rng));
        }
        let ins = [
            mk(&[r, pr * wu], bf, 0.5, &mut rng),
            mk(&[r, wu], bf, 0.5, &mut rng),
        ];
        let rg = kar_graph(prev, w, norm, DType::F32, false);
        let want = run(&rg, &f32s(&ws), 0, &f32s(&ins)).unwrap();
        let want = want[0].floats().unwrap();
        let mut rt = open(p, &set).unwrap();
        for (i, w) in ws.iter().enumerate() {
            rt.load(i as u32, w.view()).unwrap();
        }
        let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = rt.run(&vs).unwrap()[0].view().to_f32().unwrap();
        assert!(got.iter().all(|v| v.is_finite()) && max_abs_diff(&got, want) <= tol);
    }
}
