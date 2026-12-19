//! Tree KDA and conv parity, commit rollback, and CUDA tests.

use tessera_graph::DimName::{
    HeadDim as D, Heads as H, Hidden as V, KvHeads as K, Rows as R, Seqs as S,
};
use tessera_graph::TensorType;
use tessera_graph::{DType, DType::*, Dim, DimName, EntryKind::Step, Graph, Port, Role::*};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Backend::Cuda, COMMIT, Compute::Bf16, Device, PEEK, Pick, Pins, Settings};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_trace::Model;
use tessera_tree_kda::RULES;

const ROOT: u32 = u32::MAX;
const PA: [u32; 16] = [ROOT, 0, 1, 2, 0, 4, 4, 6, 0, 8, 9, 8, 11, 12, 11, 14];
const DP: [u32; 16] = [0, 1, 2, 3, 1, 2, 2, 3, 1, 2, 3, 2, 3, 4, 3, 4];
const ACC: [usize; 5] = [0, 8, 11, 12, 13];
const PATHS: [&[usize]; 6] = [
    &[0, 1, 2, 3],
    &[0, 4, 5],
    &[0, 4, 6, 7],
    &[0, 8, 9, 10],
    &ACC,
    &[0, 8, 11, 14, 15],
];

fn pt<const N: usize>(ds: [DimName; N], dt: DType) -> Port {
    Port {
        role: Tokens,
        ty: TensorType::new(ds, dt),
    }
}

fn dims(xs: &[(DimName, u64)]) -> Vec<Dim> {
    let mut ds = vec![Dim::bounded(R, 64)];
    ds.extend(xs.iter().map(|&(n, v)| Dim::fixed(n, v)));
    ds
}

fn kda_g(h: u64, dk: u64, dv: u64, hh: u32) -> Graph {
    let mh = DimName::named("Hh");
    let ds = [(S, 1), (H, h), (K, h), (D, dk), (V, dv), (mh, hh as u64)];
    let (m, qk, i) = (Model::new(dims(&ds)), pt([R, K, D], F32), pt([R], U32));
    let (k, v, dc, r) = if hh == 1 {
        let (a, b, c) = (pt([R, H, V], F32), pt([R, H, D], F32), pt([R, H], F32));
        (qk.clone(), a, b, c)
    } else {
        let (a, b) = (pt([R, K, mh, D], F32), pt([R, H, mh, V], F32));
        (a, b, pt([R, H], F32), pt([R, H, mh], F32))
    };
    let [q, k, v, dc, r, sl, po, pa] = m.entry(Step, [qk, k, v, dc, r, i.clone(), i.clone(), i]);
    let st = m.kept(TensorType::new([S, H, D, V], F32));
    let sc = 1.0 / (dk as f32).sqrt();
    let o = m.delta_tree_hh(sc, hh, &st, [&q, &k, &v], [&dc, &r], [&sl, &po, &pa]);
    m.finish([(Logits, &o)])
}

fn conv_g(seqs: u64, w: u64, dt: DType) -> Graph {
    let (hi, tp) = (DimName::named("Hist"), DimName::named("Taps"));
    let m = Model::new(dims(&[(S, seqs), (V, w), (tp, 4), (hi, 3)]));
    let i = pt([R], U32);
    let [x, sl, po, pa] = m.entry(Step, [pt([R, V], dt), i.clone(), i.clone(), i]);
    let wt = m.weight(&[], TensorType::new([V, tp], dt));
    let st = m.kept(TensorType::new([S, hi, V], F32));
    let o = x.conv_tree_rows_raw(&wt, 1, &st, [&sl, &po, &pa]);
    m.finish([(Logits, &o)])
}

fn det(n: usize, mut s: u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 0.5
        })
        .collect()
}

fn kins_w(m: usize, h: usize, d: usize, pos: Vec<u32>, pa: Vec<u32>, s: u64) -> [Tensor; 8] {
    let mut dec = det(m * h * d, s + 3);
    dec.iter_mut().for_each(|x| *x = -x.abs() - 0.05);
    let mut rt = det(m * h, s + 4);
    rt.iter_mut()
        .for_each(|x| *x = (*x + 0.5).clamp(0.05, 0.95));
    let a = |k| Tensor::f32(vec![m, h, d], det(m * h * d, s + k));
    let (b, c) = (Tensor::f32(vec![m, h, d], dec), Tensor::f32(vec![m, h], rt));
    let u = |v| Tensor::u32(vec![m], v);
    [a(0), a(1), a(2), b, c, u(vec![0; m]), u(pos), u(pa)]
}

fn kins(m: usize, pos: Vec<u32>, pa: Vec<u32>, s: u64) -> [Tensor; 8] {
    kins_w(m, 4, 16, pos, pa, s)
}

fn cins(d: Vec<f32>, pos: Vec<u32>, pa: Vec<u32>) -> [Tensor; 4] {
    let m = pos.len();
    let u = |v| Tensor::u32(vec![m], v);
    [Tensor::f32(vec![m, 32], d), u(vec![0; m]), u(pos), u(pa)]
}

fn run_pair(
    s: &Settings,
    g: &Graph,
    cfg: (&str, Option<&Tensor>, usize, usize),
    ab: (&[Tensor], &[Tensor]),
) -> (Tensor, Tensor) {
    let sz = [(S, 1), (R, cfg.3 as u64), (PEEK, 1)];
    let p = tessera_lower::lower(g, 0, &sz, &Device::guess(s)).unwrap();
    assert_eq!(p.steps[0].kernel.name(), cfg.0);
    let mut r = open(p, s).unwrap();
    if let Some(t) = cfg.1 {
        r.load(0, t.view()).unwrap();
    }
    let go = |r: &mut dyn tessera_run::Run, xs: &[Tensor]| {
        let vs: Vec<_> = xs.iter().map(Tensor::view).collect();
        r.feed(&vs).unwrap();
        r.submit(r.plan().forward()).unwrap();
        r.read(r.plan().outputs[0].slot).unwrap()
    };
    let o1 = go(&mut *r, ab.0);
    let m: Vec<u32> = (0..cfg.3)
        .map(|i| if ACC.contains(&i) { 0 } else { ROOT })
        .collect();
    let mv = Tensor::u32(vec![cfg.3], m);
    r.write(r.plan().inputs[cfg.2], mv.view()).unwrap();
    r.bind(COMMIT, 1024);
    r.submit(r.plan().commit()).unwrap();
    (o1, go(&mut *r, ab.1))
}

#[test]
fn tree_kda_and_conv() {
    assert_eq!(RULES.len(), 6);
    let (gk, gc) = (kda_g(4, 16, 16, 1), conv_g(1, 32, F32));
    let ki = kins(16, DP.to_vec(), PA.to_vec(), 100);
    let mut knx = kins(16, vec![5; 16], vec![ROOT; 16], 200);
    let mut ns = vec![ROOT; 16];
    ns[0] = 0;
    knx[5] = Tensor::u32(vec![16], ns.clone());
    let w = Tensor::f32(vec![32, 4], det(128, 300));
    let (x, nx) = (det(512, 301), det(512, 302));
    let ci = cins(x.clone(), DP.to_vec(), PA.to_vec());
    let mut cnx = cins(nx, vec![5; 16], vec![ROOT; 16]);
    cnx[1] = Tensor::u32(vec![16], ns);
    let kr = run_kept(&gk, &[], &mut Store::default(), 0, &ki).unwrap();
    let cr = run_kept(&gc, std::slice::from_ref(&w), &mut Store::default(), 0, &ci).unwrap();
    let (mut ks4, mut cs4) = (Store::default(), Store::default());
    for (pi, path) in PATHS.iter().enumerate() {
        let (mut ks, mut cs) = (Store::default(), Store::default());
        for (t, &n) in path.iter().enumerate() {
            let sl = |i: usize, w: usize| ki[i].floats().unwrap()[n * w..(n + 1) * w].to_vec();
            let (a, u) = (
                |i| Tensor::f32(vec![1, 4, 16], sl(i, 64)),
                |v| Tensor::u32(vec![1], vec![v]),
            );
            let r4 = Tensor::f32(vec![1, 4], sl(4, 4));
            let krw = [a(0), a(1), a(2), a(3), r4, u(0), u(t as u32), u(ROOT)];
            let ko = run_kept(&gk, &[], &mut ks, 0, &krw).unwrap();
            let crw = cins(x[n * 32..(n + 1) * 32].to_vec(), vec![t as u32], vec![ROOT]);
            let co = run_kept(&gc, std::slice::from_ref(&w), &mut cs, 0, &crw).unwrap();
            let (kf, cf) = (kr[0].floats().unwrap(), cr[0].floats().unwrap());
            assert_eq!(ko[0].floats().unwrap(), &kf[n * 64..(n + 1) * 64]);
            assert_eq!(co[0].floats().unwrap(), &cf[n * 32..(n + 1) * 32]);
        }
        if pi == 4 {
            (ks4, cs4) = (ks, cs);
        }
    }
    let kr2 = run_kept(&gk, &[], &mut ks4, 0, &knx).unwrap();
    let cr2 = run_kept(&gc, std::slice::from_ref(&w), &mut cs4, 0, &cnx).unwrap();
    let ok = |a: &Tensor, b: &Tensor, n: usize| {
        let (fa, fb) = (a.floats().unwrap(), b.floats().unwrap());
        fa[..n]
            .iter()
            .zip(&fb[..n])
            .all(|(x, y)| (x - y).abs() < 1e-5)
    };
    let mut bks = vec![(
        Settings::default(),
        "cpu_tree_kda_rows",
        "cpu_tree_conv_rows",
    )];
    bks[0].0.backend = Pick::Cpu;
    for s in runs() {
        match s.backend {
            Pick::Gpu(Cuda) => bks.push((s, "cuda_tree_kda_rows", "cuda_tree_conv_rows")),
            Pick::Gpu(_) => bks.push((s, "tree_kda_rows", "tree_conv_rows")),
            _ => {}
        }
    }
    let cpa = vec![ROOT, 0, 1, 2, 3, 4, 5, 5, 0, 1, 2, 3, 4, 5, 13, 14];
    let comb_in = kins(16, vec![1; 16], cpa, 500);
    let comb_ref = run_kept(&gk, &[], &mut Store::default(), 0, &comb_in).unwrap();
    let mut orph = kins(16, vec![1; 16], PA.to_vec(), 600);
    orph[5] = Tensor::u32(vec![16], [ROOT, 0].into_iter().cycle().take(16).collect());
    let orph_ref = run_kept(&gk, &[], &mut Store::default(), 0, &orph).unwrap();
    assert!(orph_ref[0].floats().unwrap().iter().all(|&v| v == 0.0));
    let w1 = Tensor::f32(vec![1, 4], vec![1.0; 4]);
    let xc = Tensor::f32(vec![4, 1], vec![67108864.0, -67108864.0, 1.0, 1.0]);
    let u4 = |v| Tensor::u32(vec![4], v);
    let c4f = [
        xc,
        u4(vec![0; 4]),
        u4(vec![0, 1, 2, 3]),
        u4(vec![ROOT, 0, 1, 2]),
    ];
    let gc1 = conv_g(1, 1, F32);
    for (s, kn, cn) in &bks {
        let (ko1, ko2) = run_pair(s, &gk, (kn, None, 5, 16), (&ki, &knx));
        let (co1, co2) = run_pair(s, &gc, (cn, Some(&w), 1, 16), (&ci, &cnx));
        let (cb1, _) = run_pair(s, &gk, (kn, None, 5, 16), (&comb_in, &knx));
        let (or1, _) = run_pair(s, &gk, (kn, None, 5, 16), (&orph, &knx));
        let (c4o, _) = run_pair(s, &gc1, (cn, Some(&w1), 1, 4), (&c4f, &c4f));
        assert!(ok(&ko1, &kr[0], 1024) && ok(&ko2, &kr2[0], 64) && ok(&cb1, &comb_ref[0], 1024));
        assert!(ok(&or1, &orph_ref[0], 1024) && ok(&co1, &cr[0], 512) && ok(&co2, &cr2[0], 32));
        assert_eq!(c4o.floats().unwrap()[3], 1.0);
    }
    let cuda = Settings {
        backend: Pick::Gpu(Cuda),
        ..Default::default()
    };
    let pins = Pins::all(F32_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let cdev = Device::guess(&cuda).pinned(pins.clone()).with_compute(Bf16);
    let (sz, sz2) = ([(S, 1), (R, 16), (PEEK, 1)], [(S, 65_536), (R, 1)]);
    for (g, d, want) in [
        (kda_g(96, 128, 128, 1), &sz[..], "cuda_tree_kda_rows"),
        (kda_g(2, 8, 4, 3), &sz[..], "tree_kda_rows"),
        (conv_g(1, 12288, F32), &sz[..], "cuda_tree_conv_rows"),
        (kda_g(4, 32, 129, 1), &sz[..], "cuda_tree_kda_rows"),
        (conv_g(65_536, 1, F32), &sz2[..], "cuda_tree_conv_rows"),
    ] {
        let p = tessera_lower::lower(&g, 0, d, &cdev).unwrap();
        assert_eq!(p.steps[0].kernel.name(), want);
    }
    if let Some(s) = runs().into_iter().find(|s| s.backend == Pick::Gpu(Cuda)) {
        let gw = kda_g(2, 128, 128, 1);
        let cpa = vec![ROOT, 0, 1, 2, 3, 4, 5, 5, 0, 1, 2, 3, 4, 5, 13, 14];
        for (pa, seed) in [(PA.to_vec(), 700), (cpa, 800)] {
            let ins = kins_w(16, 2, 128, DP.to_vec(), pa, seed);
            let rf = run_kept(&gw, &[], &mut Store::default(), 0, &ins).unwrap();
            let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
            for (vt, cs, bf) in [(32, 2, false), (16, 3, false), (8, 5, false), (32, 2, true)] {
                let mut dev = Device::guess(&s);
                if bf {
                    dev = dev.pinned(pins.clone()).with_compute(Bf16);
                }
                dev.knobs
                    .parse(&format!("cuda_tree_kda:v_tile={vt}"))
                    .unwrap();
                dev.knobs
                    .parse(&format!("cuda_tree_kda:cow_slots={cs}"))
                    .unwrap();
                let p = tessera_lower::lower(&gw, 0, &sz[..2], &dev).unwrap();
                let mut r = open(p, &s).unwrap();
                let out = r.run(&vs).unwrap();
                let tol = if bf { 5e-2 } else { 1e-5 };
                let (fa, fb) = (out[0].floats().unwrap(), rf[0].floats().unwrap());
                assert!(fa.iter().zip(fb).all(|(x, y)| (x - y).abs() < tol));
            }
        }
    }

    let pa40: Vec<u32> = (0..40)
        .map(|i| match i {
            0 => ROOT,
            _ if i % 4 == 0 => i - 4,
            _ => i - 1,
        })
        .collect();
    let dp40: Vec<u32> = (0..40).map(|i| (i / 4) + (i % 4)).collect();
    let ki40 = kins(40, dp40.clone(), pa40.clone(), 900);
    let ci40 = cins(det(40 * 32, 901), dp40, pa40);
    let (mut sk, mut sc) = (Store::default(), Store::default());
    let kr40 = run_kept(&gk, &[], &mut sk, 0, &ki40).unwrap();
    let cr40 = run_kept(&gc, std::slice::from_ref(&w), &mut sc, 0, &ci40).unwrap();
    for (s, kn, cn) in &bks {
        let (ko40, _) = run_pair(s, &gk, (kn, None, 5, 40), (&ki40, &ki40));
        let (co40, _) = run_pair(s, &gc, (cn, Some(&w), 1, 40), (&ci40, &ci40));
        assert!(ok(&ko40, &kr40[0], 40 * 64) && ok(&co40, &cr40[0], 40 * 32));
    }
    let gh = kda_g(2, 8, 4, 3);
    let cp = tessera_lower::lower(&gh, 0, &sz, &Device::guess(&bks[0].0)).unwrap();
    assert_eq!(cp.steps[0].kernel.name(), "cpu_tree_kda_rows");
}
