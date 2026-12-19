//! CUDA exact Cauchy-Schwarz certificate QSA selection and GPU parity tests.

use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_rocm_qsa as _;
use tessera_gpukit::platform::Platform;

fn test_platform(group_bytes: usize) -> Platform {
    let mut p = Platform::preset("cuda", "sm_121").unwrap();
    p.limits.group_bytes = group_bytes;
    p
}

use tessera_device::Backend;
use tessera_graph::DimName::{self, Context, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, PathSeg, Port, Qsa, Role, Shape, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, FP8_FORM};
use tessera_lower::{Cache, Compute, Device, Pins, Scoped, Wants, kept, kept_row_widths, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, fill};
use tessera_trace::Model;

fn qsa_graph(seqs: u64, ctx: u64, rows: u64, budget: u32, heads: u64, q_bf16: bool) -> Graph {
    let [h, d, ibd, r, n] = ["IH", "ID", "IBD", "RoPE", "IndexNope"].map(DimName::named);
    let cfg = Qsa {
        compress: 4,
        budget,
        rotary: 64,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope: None,
        block_cache: None,
    };
    fn f<const N: usize>(s: [DimName; N]) -> TensorType {
        TensorType::new(s, DType::F32)
    }
    let u = TensorType::new([Rows], DType::U32);
    let mut dims = vec![
        Dim::fixed(Seqs, seqs),
        Dim::fixed(h, heads),
        Dim::fixed(d, 128),
    ];
    dims.extend([Dim::fixed(r, 64), Dim::fixed(n, 64), Dim::fixed(ibd, 32)]);
    dims.extend([Dim::bounded(Context, ctx), Dim::bounded(Rows, rows)]);
    let (m, mk) = (Model::new(dims), |role, ty| Port { role, ty });
    let qt = TensorType::new(Shape(vec![Rows.into(), h.into(), r + n]), DType::F32);
    let (p0, p1) = (mk(Role::Tokens, qt), mk(Role::Tokens, f([Rows, d])));
    let ps = [p0, p1, mk(Role::Slots, u.clone()), mk(Role::Positions, u)];
    let [qi, kr, sl, po]: [_; 4] = m.entry_many(EntryKind::Step, &ps).try_into().ok().unwrap();
    let q_in = if q_bf16 { qi.scale(1.0) } else { qi };
    let kn = m.weight(&[PathSeg::Field("k_norm".into())], f([d]));
    let ki = m.kept(f([Seqs, Context, d]));
    let bk = m.kept(f([Seqs, Context, ibd]));
    let ka = kr.append(&ki, [&sl, &po]);
    let out = m.qsa_rows_cached(cfg, [&q_in, &ka, &kn], [&sl, &po], &bk);
    m.finish([(Role::Keys, &out)])
}

fn kept_sig(p: &tessera_lower::Plan) -> Vec<(u32, &'static str, u32, u32, bool)> {
    let f = |((id, sl), i): (&(u32, tessera_lower::Slot), &tessera_lower::KeptInfo)| {
        (*id, sl.form.name(), i.width, i.page_rows, i.sparse)
    };
    let mut s: Vec<_> = p.kept.iter().zip(&p.kept_info).map(f).collect();
    s.sort_by_key(|x| x.0);
    s
}

#[test]
fn qsa_cert_selection() {
    let g = qsa_graph(2, 524_288, 2048, 2048, 4, true);
    let w8 = kept_row_widths(&qsa_graph(2, 4096, 64, 2048, 8, false));
    assert_eq!((kept_row_widths(&g), w8), ((0, 185), (0, 160)));
    let mk_dev = |smem: usize| {
        let p = test_platform(smem);
        let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(FP8_FORM);
        let mut d = Device::default().on(p).pinned(pins);
        (d.compute, d.kept) = (Compute::Bf16, &kept::PAGED16);
        d
    };
    let dev = mk_dev(99 * 1024);
    let lo = |gr: &Graph, c: u64, r: u64, d: &Device| {
        lower(gr, 0, &[(Seqs, 2), (Context, c), (Rows, r)], d).unwrap()
    };
    let has = |p: &tessera_lower::Plan, n: &str| p.steps.iter().any(|s| s.kernel.name() == n);
    let (ps, pp) = (lo(&g, 4096, 1, &dev), lo(&g, 131_072, 256, &dev));
    let (pd, p5) = (lo(&g, 131_072, 1, &dev), lo(&g, 524_288, 8, &dev));
    assert!(has(&ps, "fast_qsa_cert_pack") && has(&ps, "fast_qsa_batch"));
    assert!(has(&pp, "fast_qsa_cert_pack") && has(&p5, "fast_qsa_cert_screen"));
    assert!(has(&pd, "fast_qsa_cert_screen") && has(&pd, "fast_qsa_cert_resolve"));
    let sig = kept_sig(&pd);
    assert!(sig.len() == 3 && sig.iter().any(|&(_, f, w, _, _)| f == "u8" && w == 25));
    let ids: Vec<_> = pd.kept.iter().map(|k| k.0).collect();
    assert_eq!(ids, [0, 1, 1 | 0x4000_0000]);
    assert!([&ps, &pp, &p5].into_iter().all(|p| kept_sig(p) == sig));

    let mut d_off = dev.clone();
    d_off.knobs.set("fast_qsa_cert:max_rows", 0).unwrap();
    let p_off = lo(&g, 131_072, 1, &d_off);
    assert!(has(&p_off, "fast_qsa_batch") && !has(&p_off, "fast_qsa_cert_screen"));
    assert_eq!(kept_sig(&p_off), sig);

    let scoped = |fv: Option<&str>, pk: Option<&str>, bar: &[&str]| {
        let mut r = dev.recipe();
        let mut sc = Scoped::default();
        (sc.at, sc.favor, sc.pick) = ("*".into(), fv.map(str::to_owned), pk.map(str::to_owned));
        sc.barred = bar.iter().map(|s| (*s).to_owned()).collect();
        r.scoped.push(sc);
        dev.clone().with(&r)
    };
    let sz_p = [(Seqs, 2), (Context, 131_072), (Rows, 256)];
    let mut cache = Cache::default();
    let (p_hd, _) = cache.wanting(&g, 0, Wants::NONE, &sz_p, &[], &dev).unwrap();
    assert!(has(p_hd, "fast_qsa_cert_pack") && kept_sig(p_hd) == sig);
    let d_pk = scoped(Some("fast_qsa"), Some("fast_qsa_cert_screen"), &[]);
    let p_pk = lo(&g, 131_072, 1, &d_pk);
    assert!(has(&p_pk, "fast_qsa_cert_screen") && kept_sig(&p_pk) == sig);
    let d_k = scoped(Some("fast_qsa_cert"), Some("fast_qsa_keys"), &[]);
    assert!(has(&lo(&g, 131_072, 1, &d_k), "fast_qsa_cert_screen"));
    let _ = lo(&g, 4096, 0, &dev);
    let mut d_il = dev.clone();
    d_il.kept = kept::named("interleaved").unwrap();
    let _ = lo(&g, 4096, 1, &d_il);
    let g_big = qsa_graph(2, 1_100_000, 64, 2048, 4, false);
    let _ = lo(&g_big, 1_100_000, 1, &dev);
    let fbs = [
        dev.clone().without("fast_qsa_cert_resolve"),
        dev.clone().without("fast_qsa_batch"),
        dev.clone().favoring("fast_qsa").requiring_favored(true),
        scoped(Some("fast_qsa"), None, &[]),
        scoped(None, Some("fast_qsa_batch"), &[]),
        scoped(None, None, &["fast_qsa_cert_resolve"]),
        mk_dev(32 * 1024),
    ];
    for d in fbs {
        let (ps, pp) = (lo(&g, 4096, 1, &d), lo(&g, 131_072, 256, &d));
        let pd = lo(&g, 131_072, 1, &d);
        assert!(!has(&pd, "fast_qsa_cert_screen") && !has(&ps, "fast_qsa_cert_pack"));
        assert!(kept_sig(&ps) == kept_sig(&pp) && kept_sig(&pp) == kept_sig(&pd));
    }
}

#[test]
fn qsa_cert_parity() {
    let (seqs, ctx, mut rng) = (2u64, 20_480u64, Noise(4242));
    let g = qsa_graph(seqs, ctx, 1024, 32, 4, true);
    let szw = [(Seqs, seqs), (Context, ctx)];
    let w0t = fill(&g, &g.weights[0].ty, &szw, &mut rng).unwrap();
    let mut w0 = w0t.floats().unwrap().to_vec();
    w0[64..=84].fill(1.0);
    let w = vec![Tensor::f32(vec![128], w0)];
    let mk = |pairs: &[(u32, u32)], val: Option<f32>, rng: &mut Noise| {
        let (r, e) = (pairs.len(), &g.entries[0].inputs);
        let mut t = |i: usize, sh: Vec<usize>, n: usize| match val {
            Some(v) => Tensor::f32(sh, vec![v; n]),
            None => fill(&g, &e[i].ty, &[(Rows, r as u64)], rng).unwrap(),
        };
        let sl = Tensor::u32(vec![r], pairs.iter().map(|p| p.0).collect());
        let po = Tensor::u32(vec![r], pairs.iter().map(|p| p.1).collect());
        let q = t(0, vec![r, 4, 128], r * 512);
        let k = t(1, vec![r, 128], r * 128);
        vec![q, k, sl, po]
    };
    let ps_of = |c: u32| (0..1024u32).map(|i| (0, c * 1024 + i)).collect::<Vec<_>>();
    let mut pre: Vec<_> = (0..18u32).map(|c| mk(&ps_of(c), None, &mut rng)).collect();
    let mut kv = pre[17][1].floats().unwrap().to_vec();
    kv[0..512].fill(2.0f32.powi(-73));
    kv[512..1024].fill(2.0f32.powi(20));
    (kv[1024], kv[1536]) = (f32::NAN, f32::INFINITY);
    kv[2048..3072].fill(1.0);
    (0..4).for_each(|t| kv[2048 + t * 128 + 80] = 0.0);
    pre[17][1] = Tensor::f32(vec![1024, 128], kv);
    let s1p: Vec<_> = (0..16u32).map(|i| (1, i)).collect();
    let s1 = mk(&s1p, None, &mut rng);
    let (dm, dz) = (
        mk(&[(0, 18_432), (1, 16)], None, &mut rng),
        mk(&[(0, 18_433), (1, 17)], Some(0.0), &mut rng),
    );
    let (mut dc, mut qc) = (
        mk(&[(0, 18_434), (1, 18)], Some(0.0), &mut rng),
        vec![0.0f32; 1024],
    );
    (qc[64], qc[72], qc[80]) = (2.0f32.powi(25), -2.0f32.powi(25), 1.0);
    dc[0] = Tensor::f32(vec![2, 4, 128], qc);
    let mut w_ovf = vec![1.0f32; 128];
    w_ovf[65] = 2.0f32.powi(26);
    let mk_ovf = |c: u32, rng: &mut Noise| {
        let mut ch = mk(&ps_of(c), Some(0.0), rng);
        let (mut kv, col) = (vec![0.0f32; 1024 * 128], if c < 17 { 65 } else { 66 });
        (0..1024).for_each(|t| kv[t * 128 + col] = 1.0 + (c as f32) * 0.01);
        ch[1] = Tensor::f32(vec![1024, 128], kv);
        ch
    };
    let ovf: Vec<_> = (0..18u32).map(|c| mk_ovf(c, &mut rng)).collect();
    let (mut do_, mut qv) = (
        mk(&[(0, 18_435), (1, 19)], Some(0.0), &mut rng),
        vec![0.0f32; 1024],
    );
    (qv[65], qv[66], qv[512], qv[640]) = (1.0, 1.0, f32::INFINITY, 2.0f32.powi(121));
    do_[0] = Tensor::f32(vec![2, 4, 128], qv);

    for settings in runs() {
        if settings.gpu() != Some(Backend::Cuda) {
            continue;
        }
        for paged in [false, true] {
            let kf = if paged { BF16_FORM } else { FP8_FORM };
            let pins = Pins::all(BF16_FORM).activations(BF16_FORM).kept(kf);
            let mut d_on = Device::guess(&settings).pinned(pins.clone());
            let mut d_off = Device::guess(&settings).pinned(pins);
            let lay = if paged { &kept::PAGED16 } else { kept::DENSE };
            (d_on.compute, d_on.kept) = (Compute::Bf16, lay);
            (d_off.compute, d_off.kept) = (Compute::Exact, lay);
            d_on.knobs.set("fast_qsa_cert:min_blocks", 16).unwrap();
            let lo = |r: u64, d: &Device| {
                lower(&g, 0, &[(Seqs, seqs), (Context, ctx), (Rows, r)], d).unwrap()
            };
            let run_seq = |dev: &Device, cert: bool| {
                let (pp, ps1, pd) = (lo(1024, dev), lo(16, dev), lo(2, dev));
                let sc = pd
                    .steps
                    .iter()
                    .any(|s| s.kernel.name() == "fast_qsa_cert_screen");
                assert_eq!(sc, cert);
                let mut rt = open(pp.clone(), &settings).unwrap();
                for t in [pp.table, pp.index_table].into_iter().flatten() {
                    let p: Vec<u8> = (0..t.len as u32).rev().flat_map(u32::to_le_bytes).collect();
                    rt.held_mut().upload(t, &p).unwrap();
                }
                rt.load(0, w[0].view()).unwrap();
                let go = |f: &[Tensor], rt: &mut dyn tessera_run::Run| {
                    let vs: Vec<_> = f.iter().map(Tensor::view).collect();
                    rt.run(&vs).unwrap()[0].indices().unwrap()
                };
                for c in &pre {
                    let _ = go(c, rt.as_mut());
                }
                rt.replan(&ps1).unwrap();
                let _ = go(&s1, rt.as_mut());
                rt.replan(&pd).unwrap();
                let m0 = go(&dm, rt.as_mut());
                let r1 = (m0, go(&dz, rt.as_mut()), go(&dc, rt.as_mut()));
                if cert {
                    // Toggling cert off->write->on must invalidate stale screen records.
                    rt.replan(&lo(2, &d_off)).unwrap();
                    let _ = go(&dm, rt.as_mut());
                }
                rt.replan(&pp).unwrap();
                let wt = Tensor::f32(vec![128], w_ovf.clone());
                rt.load(0, wt.view()).unwrap();
                for c in &ovf {
                    let _ = go(c, rt.as_mut());
                }
                rt.replan(&pd).unwrap();
                (r1, go(&do_, rt.as_mut()))
            };
            assert_eq!(run_seq(&d_on, true), run_seq(&d_off, false), "p={paged}");
        }
    }
    let _ = run_kept(&g, &w, &mut Store::default(), 0, &s1).unwrap();
}
