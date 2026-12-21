//! Lowering, knob, and CUDA parity tests for `kimi_attn_res_cuda`.

use tessera_cuda_dflash as _;
use tessera_gpukit::backend::{Backend as Gpu, picked};
use tessera_graph::{
    DType, Dim, DimExpr, DimName::Rows, EntryKind, Graph, Numerics, Op, PathSeg, Placement, Row,
    Stage, TensorType,
};
use tessera_graph_passes::own_rows;
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Cluster, Device, Pins, Platform, Source, ZoneKind, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Linear, Model, Norm, Port, Role};

const RULE: &str = "kimi_attn_res_cuda";

fn kar_graph(prev: u64, width: u64, norm: bool, dt: DType, mix: u8, dyn_w: bool) -> Graph {
    let (m, c) = (Model::new(vec![Dim::bounded(Rows, 4096)]), DimExpr::Const);
    let w1 = TensorType::new(vec![c(width)], dt);
    let wp = TensorType::new(vec![c(1), c(width)], dt);
    let wt = |n: &str, ty| m.weight(&[PathSeg::Field(n.into())], ty);
    let pt = |ty| Port {
        role: Role::Logits,
        ty,
    };
    let rty = |k| TensorType::new(vec![Rows.into(), c(k)], dt);
    let (mut j, mut l, rn, rp) = if dyn_w {
        let [j, l, ri, pi] = m.entry(
            EntryKind::Forward,
            [
                pt(rty(prev * width)),
                pt(rty(width)),
                pt(w1.clone()),
                pt(wp),
            ],
        );
        (j, l, Norm::of(ri), Linear::of(pi))
    } else {
        let [j, l] = m.entry(EntryKind::Forward, [pt(rty(prev * width)), pt(rty(width))]);
        (
            j,
            l,
            Norm::of(wt("res_norm", w1.clone())),
            Linear::of(wt("res_proj", wp)),
        )
    };
    let on = norm.then(|| Norm::of(wt("out_norm", w1)));
    if mix == 1 {
        j = j.scale(1.0);
    } else if mix == 2 {
        l = l.scale(1.0);
    }
    let sh = |d| vec![Rows.into(), c(d), c(width)];
    let sc = |x: &tessera_trace::Tensor, d| {
        x.rms_norm(&rn, 1e-5)
            .matmul(&rp)
            .reshape(vec![Rows.into(), c(d)])
    };
    let p = sc(&j.reshape(sh(prev)), prev).concat(&sc(&l, 1)).softmax();
    let res = j.concat(&l).reshape(sh(prev + 1)).mix(1, &p);
    let out = on.as_ref().map_or(res.clone(), |n| res.rms_norm(n, 1e-5));
    m.finish([(Role::Logits, &out)])
}

#[test]
fn kar_lower_parity() {
    let pin = |f| Pins::all(f).activations(f).outputs(f);
    let sm121 = Platform::preset("cuda", "sm_121").unwrap();
    let mut dev = Device::default().on(sm121).pinned(pin(BF16_FORM));
    let mut gg = kar_graph(8, 7168, true, DType::Bf16, 2, false);
    let ai = gg
        .nodes
        .iter()
        .position(|n| n.op == Op::Row(Row(vec![Stage::Scale(1.0)])))
        .unwrap();
    let src = gg.nodes[ai].args[0].0 as usize;
    gg.nodes[src].ty.placement = Placement::Partial;
    gg.entries[0].inputs[1].ty.placement = Placement::Partial;
    gg.nodes[ai].op = Op::Row(Row(vec![Stage::AllReduce]));
    gg.nodes[ai].numerics = Some(Numerics {
        wire: Some(DType::Bf16),
        ..Default::default()
    });
    let gg = own_rows(&gg).unwrap();
    let mut gd = dev
        .clone()
        .zoned(Cluster::mesh(4, ZoneKind::Gpu))
        .ranked(vec![0, 1, 2, 3]);
    let cnt = |d: &Device| {
        let s = lower(&gg, 0, &[(Rows, 512)], d).unwrap().steps;
        (
            s.iter().any(|x| x.rule == RULE),
            s.iter()
                .filter(|x| x.kernel.name() == "gather_rows")
                .count(),
        )
    };
    assert_eq!(cnt(&gd), (true, 1));
    gd.knobs.parse("kimi_attn_res_v8:gather_last=0").unwrap();
    assert_eq!(cnt(&gd), (false, 2));
    for (n, want, dt, mix) in [
        (true, "kimi_attn_res_norm_cuda", DType::Bf16, 0),
        (false, RULE, DType::Bf16, 0),
        (true, "kimi_attn_res_norm_cuda", DType::F32, 1),
        (true, "kimi_attn_res_norm_cuda", DType::F32, 2),
    ] {
        let p = lower(
            &kar_graph(8, 7168, n, dt, mix, false),
            0,
            &[(Rows, 1024)],
            &dev,
        )
        .unwrap();
        let s = p.steps.iter().find(|s| s.rule == RULE).unwrap();
        let Source::Fixed { text, entry } = s.kernel.source() else {
            panic!("fixed")
        };
        assert_eq!((s.kernel.name(), entry), (want, "kar_mix_v8"));
        assert!(format!("{text:?}").contains("KAR_V8_STREAM_LD 1u"));
    }
    let mut ov = dev.clone();
    ov.knobs.parse("kimi_attn_res_v8:stream_ld=0").unwrap();
    let op = lower(
        &kar_graph(4, 7168, true, DType::Bf16, 0, false),
        0,
        &[(Rows, 512)],
        &ov,
    )
    .unwrap();
    assert!(matches!(
        op.steps[0].kernel.source(),
        Source::Fixed { text, .. } if format!("{text:?}").contains("KAR_V8_STREAM_LD 0u")
    ));
    let flag_of = |s: &tessera_lower::Step| {
        s.kernel.launches(s)[0]
            .args
            .iter()
            .filter_map(|a| a.u32())
            .next_back()
            .unwrap()
    };
    let g_dyn = kar_graph(4, 7168, false, DType::Bf16, 0, true);
    for (rows, want) in [(1u64, "kimi_attn_res_split_score_cuda"), (16, RULE)] {
        let p = lower(&g_dyn, 0, &[(Rows, rows)], &dev).unwrap();
        let kar = p.steps.iter().find(|s| s.kernel.name() == want).unwrap();
        assert_eq!(flag_of(kar) & 0x80, 0);
    }
    for k in ["warps=8", "trips=7", "min_groups=3"] {
        dev.knobs.parse(&format!("kimi_attn_res:{k}")).unwrap();
    }
    let g = kar_graph(4, 7168, true, DType::Bf16, 0, false);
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
    assert!(
        s.contains("KAR_WARPS 8") && s.contains("KAR_TRIPS 7") && s.contains("KAR_MIN_GROUPS 3")
    );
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
    for (rows, prev, w, norm, bf, mix, tol) in [
        (4, 8, 7168, true, false, 0, 1e-5),
        (8, 3, 7168, false, false, 0, 1e-5),
        (16, 4, 12288, true, false, 0, 1e-5),
        (4, 8, 7168, true, false, 1, 2e-2),
        (4, 8, 7168, true, false, 2, 2e-2),
        (1024, 8, 7168, true, true, 0, 2e-2),
    ] {
        let (dt, w_bf) = (if bf { DType::Bf16 } else { DType::F32 }, bf || mix > 0);
        let g = kar_graph(prev, w, norm, dt, mix, false);
        let d = Device::guess(&set).pinned(pin(if w_bf { BF16_FORM } else { F32_FORM }));
        let p = lower(&g, 0, &[(Rows, rows)], &d).unwrap();
        assert!(p.steps.iter().any(|s| s.rule == RULE));
        let (r, pr, wu) = (rows as usize, prev as usize, w as usize);
        let mut ws = vec![
            mk(&[wu], w_bf, 1.0, &mut rng),
            mk(&[1, wu], w_bf, (wu as f32).sqrt().recip(), &mut rng),
        ];
        if norm {
            ws.push(mk(&[wu], w_bf, 1.0, &mut rng));
        }
        let ins = [
            mk(&[r, pr * wu], bf, 0.5, &mut rng),
            mk(&[r, wu], bf, 0.5, &mut rng),
        ];
        let rg = kar_graph(prev, w, norm, DType::F32, 0, false);
        let want = run(&rg, &f32s(&ws), 0, &f32s(&ins)).unwrap();
        let mut rt = open(p, &set).unwrap();
        for (i, w) in ws.iter().enumerate() {
            rt.load(i as u32, w.view()).unwrap();
        }
        let got = rt.run(&[ins[0].view(), ins[1].view()]).unwrap()[0]
            .view()
            .to_f32()
            .unwrap();
        let diff = max_abs_diff(&got, want[0].floats().unwrap());
        assert!(got.iter().all(|v| v.is_finite()) && diff <= tol);
    }
}
