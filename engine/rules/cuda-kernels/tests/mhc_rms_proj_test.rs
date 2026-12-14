//! Fused 4-stream mHC RMSNorm and post-mix projection tests.

use tessera_cuda_kernels as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::{Act, DType, Dim, DimName, EntryKind, Graph, Role, Shape, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::{Device, Pins, Settings, form::BF16_FORM, form::F32_FORM, lower};
use tessera_rule_cases::testing::cuda::cuda_settings;
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Linear, Model, Port, Tensor as TrTensor, Vector, Weights};

use DimName::{Hidden, Rows};
const HC: DimName = DimName::named("Hc");
const PROJ: DimName = DimName::named("Proj");
const SCALES: DimName = DimName::named("Scales");
const KP: &str = "cuda_mhc_rms_proj";
const KW: &str = "cuda_mhc_rms_wide";
const KPR: &str = "cuda_mhc_post_rms";

#[derive(Weights)]
struct RmsProjW {
    #[shape(HC * Hidden, PROJ)]
    fn_w: Linear,
    #[shape(SCALES)]
    scale: Vector,
    #[shape(PROJ)]
    base: Vector,
}

fn port(s: Shape) -> Port {
    Port {
        role: Role::Logits,
        ty: TensorType::new(s, DType::F32),
    }
}

fn mhc_graph(r: u64, h: u64, post_fused: Option<bool>) -> Graph {
    let d = [(Rows, r), (HC, 4), (Hidden, h), (PROJ, 24), (SCALES, 3)];
    let m = Model::new(d.map(|(n, v)| Dim::fixed(n, v)).into());
    let w: RmsProjW = tessera_trace::declare(&m);
    let rms_proj = |x: &TrTensor| {
        let sc = w.scale.stored().scale(1.0);
        let s = |i, n| sc.slice(0, i, 1u64).expand(0, n);
        let mult = s(0, 4).concat(&s(1, 4)).concat(&s(2, 16));
        let pr = x.reshape(vec![Rows.into(), HC * Hidden]).rms(1e-6);
        pr.matmul(&w.fn_w).mul(&mult).add_vector(&w.base)
    };
    let Some(fused) = post_fused else {
        let [hyper] = m.entry(EntryKind::Forward, [port([Rows, HC, Hidden].into())]);
        return m.finish([(Role::Logits, &rms_proj(&hyper.scale(1.0)))]);
    };
    let (p0, p1) = (port([Rows, HC, Hidden].into()), port([Rows, Hidden].into()));
    let [hyper, y, sc] = m.entry(EntryKind::Forward, [p0, p1, port([Rows, PROJ].into())]);
    let psh = vec![Rows.into(), HC.into(), 1u64.into()];
    let post = sc.slice(1, 4u64, 4u64).act(Act::Sigmoid).scale(2.0);
    let post = post.reshape(psh).expand(2, Hidden);
    let csh = vec![Rows.into(), HC.into(), HC.into()];
    let mut comb = sc.slice(1, 8u64, 16u64).reshape(csh).softmax().shift(1e-6);
    for _ in 0..usize::from(fused) * 7 {
        comb = comb.permute(&[0, 2, 1]).unit_sum();
    }
    let mixed = comb.matmul_rows(&hyper.scale(1.0).permute(&[0, 2, 1]));
    let ysh = vec![Rows.into(), 1u64.into(), Hidden.into()];
    let h_next = mixed.add(&y.scale(1.0).reshape(ysh).expand(1, HC).mul(&post));
    m.finish([
        (Role::Logits, &rms_proj(&h_next)),
        (Role::Logits, &h_next.scale(1.0)),
    ])
}

fn draw(r: &mut Noise, sh: &[usize], sc: f32) -> Tensor {
    let n: usize = sh.iter().product();
    Tensor::f32(sh.to_vec(), (0..n).map(|_| r.draw() * sc).collect())
}

fn mhc_w(r: &mut Noise, h: usize) -> [Tensor; 3] {
    let a = draw(r, &[24, 4 * h], 0.25);
    [a, draw(r, &[3], 0.5), draw(r, &[24], 0.5)]
}

fn run_parity(
    g: &Graph,
    dev: &Device,
    s: &Settings,
    io: (&[Tensor], &[Tensor]),
    lim: (f32, f32),
) -> Vec<&'static str> {
    let plan = lower(g, 0, &[], dev).unwrap();
    let ks: Vec<&str> = plan.steps.iter().map(|st| st.kernel.name()).collect();
    let mut rt = open(plan, s).unwrap();
    for (i, w) in io.0.iter().enumerate() {
        rt.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = io.1.iter().map(Tensor::view).collect();
    let (got, want) = (rt.run(&views).unwrap(), run(g, io.0, 0, io.1).unwrap());
    for (gt, wt) in got.iter().zip(want) {
        let (gv, wv) = (gt.view().to_f32().unwrap(), wt.floats().unwrap());
        let (mg, cg) = (max_abs_diff(&gv, wv), cosine_f32(&gv, wv));
        assert!(
            gv.iter().all(|v| v.is_finite()) && mg <= lim.0 && cg >= lim.1,
            "{mg},{cg}"
        );
    }
    ks
}

#[test]
fn mhc_rms_proj_lowers() {
    let mut plat = Platform::preset("cuda", "sm_121").unwrap();
    plat.name = "NVIDIA GB10".into();
    let df = Device::guess(&Settings::default()).on(plat.clone());
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM);
    let db = Device::guess(&Settings::default()).pinned(pins).on(plat);
    let d120 = db.clone().on(Platform::preset("cuda", "sm_120").unwrap());
    let d90 = db.clone().on(Platform::preset("cuda", "sm_90").unwrap());
    for (r, h, bf, want, other) in [
        (1, 64, true, KP, KW),
        (16, 64, true, KP, KW),
        (512, 4096, true, KW, KP),
        (2048, 4096, true, KW, KP),
        (513, 64, true, KW, KP),
        (2048, 4096, false, KP, KW),
    ] {
        let dev = if bf { &db } else { &df };
        let plan = lower(&mhc_graph(r, h, None), 0, &[], dev).unwrap();
        let has = |n| plan.steps.iter().any(|s| s.kernel.name() == n);
        assert!(has(want) && !has(other), "r={r} h={h}");
    }
    for fused in [false, true] {
        let s121 = [(16u64, 64u64), (128, 64), (129, 64), (16384, 4096)];
        let s120 = [(16u64, 64u64), (1024, 64), (1025, 64), (2048, 4096)];
        let s90 = [(16u64, 64u64), (128, 64)];
        for (dev, cap, cases) in [(&db, 128, &s121[..]), (&d120, 1024, &s120), (&d90, 0, &s90)] {
            for &(r, h) in cases {
                let plan = lower(&mhc_graph(r, h, Some(fused)), 0, &[], dev).unwrap();
                let ks: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                assert_eq!(ks.contains(&KPR), r > cap, "cap={cap} r={r}");
                assert!(!(r > cap && (ks.contains(&KW) || ks.contains(&"cuda_mhc_post_mix"))));
            }
        }
    }
}

#[test]
fn mhc_rms_proj_parity() {
    let Some(s) = cuda_settings() else { return };
    let mut rng = Noise(0x51A0_0042);
    for (form, mad, cos) in [(F32_FORM, 2e-4, 0.999999), (BF16_FORM, 3e-2, 0.9998)] {
        let dev = Device::guess(&s).pinned(Pins::all(form).activations(form));
        let (mut saw_p, mut saw_w) = (false, false);
        for rows in [1usize, 4, 33, 513, 4096] {
            let (w, xs) = (mhc_w(&mut rng, 64), [draw(&mut rng, &[rows, 4, 64], 0.5)]);
            let g = mhc_graph(rows as u64, 64, None);
            let ks = run_parity(&g, &dev, &s, (&w, &xs), (mad, cos));
            let (hp, hw) = (ks.contains(&KP), ks.contains(&KW));
            assert!(hp ^ hw, "rows={rows} {}: {ks:?}", form.name());
            (saw_p, saw_w) = (saw_p || hp, saw_w || hw);
        }
        assert!(saw_p && (form.name() != "bf16" || saw_w));
    }
    let mut dev = Device::guess(&s).pinned(Pins::all(BF16_FORM).activations(BF16_FORM));
    dev.knobs.parse("mhc_post_rms:enable=1").unwrap();
    for fused in [false, true] {
        for (r, h) in [(16usize, 64usize), (33, 128), (64, 64)] {
            let w = mhc_w(&mut rng, h);
            let (a, b) = (
                draw(&mut rng, &[r, 4, h], 0.5),
                draw(&mut rng, &[r, h], 0.5),
            );
            let xs = [a, b, draw(&mut rng, &[r, 24], 0.5)];
            let g = mhc_graph(r as u64, h as u64, Some(fused));
            assert!(run_parity(&g, &dev, &s, (&w, &xs), (3e-2, 0.9998)).contains(&KPR));
        }
    }
}
