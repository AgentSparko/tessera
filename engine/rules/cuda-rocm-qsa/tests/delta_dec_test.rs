//! Selection and live CUDA parity tests for `cuda_delta_dec_fast`.

use tessera_attention as _;
use tessera_cuda_rocm_qsa as _;

use tessera_graph::DimName::{self, HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{COMMIT, Compute, Device, PEEK, Pins, Plan, Shape, Source, lower};
use tessera_rule_cases::testing::cuda::{cuda_dev, cuda_runs};
use tessera_rule_cases::testing::{rows_times, tuned};
use tessera_run::{Run, open};
use tessera_testkit::graphs::ragged_delta;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, x_pair_of};
use tessera_trace::Model;

const FAST: &str = "cuda_delta_dec128_fast";
const FAST_CMT: &str = "cuda_delta_dec128_fast_commit";
const V4: &str = "cuda_delta_dec128_v4";
const V4_BF: &str = "cuda_delta_dec128_v4_bf16";
const V4_CMT: &str = "cuda_delta_dec128_v4_commit";
const V4_CMT_BF: &str = "cuda_delta_dec128_v4_commit_bf16";
const FAST_VD: &str = "cuda_delta_dec128_fast_vd";
const FAST_VD_CMT: &str = "cuda_delta_dec128_fast_vd_commit";
const V4_VD: &str = "cuda_delta_dec128_v4_vd";
const V4_VD_BF: &str = "cuda_delta_dec128_v4_vd_bf16";
const V4_VD_CMT: &str = "cuda_delta_dec128_v4_vd_commit";
const V4_VD_CMT_BF: &str = "cuda_delta_dec128_v4_vd_commit_bf16";

fn low(g: &Graph, b: &[(DimName, u64)], d: &Device) -> Plan {
    lower(g, 0, b, d).unwrap()
}

fn entry_of(p: &Plan, idx: usize) -> &str {
    match p.steps[idx].kernel.source() {
        Source::Fixed { entry, .. } => entry,
        Source::Made(_) => "",
    }
}

fn delta_graph_typed(
    seqs: u64,
    [h, kh, dk, dv]: [u64; 4],
    max_rows: u64,
    dt: DType,
    vd: bool,
) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, h),
        Dim::fixed(KvHeads, kh),
        Dim::fixed(HeadDim, dk),
        Dim::fixed(Hidden, dv),
    ]);
    let qk = TensorType::new([Rows, KvHeads, HeadDim], dt);
    let dt_ty = if vd {
        TensorType::new([Rows, Heads, HeadDim], dt)
    } else {
        TensorType::new([Rows, Heads], dt)
    };
    let rt = TensorType::new([Rows, Heads], dt);
    let it = TensorType::new([Rows], DType::U32);
    let vt = TensorType::new([Rows, Heads, Hidden], dt);
    let specs = [
        (Role::Tokens, qk.clone()),
        (Role::Tokens, qk),
        (Role::Tokens, vt),
        (Role::Tokens, dt_ty),
        (Role::Tokens, rt),
        (Role::Slots, it.clone()),
        (Role::Positions, it),
    ];
    let [q, k, v, d, r, sl, po] =
        m.entry(EntryKind::Step, specs.map(|(role, ty)| Port { role, ty }));
    let st = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let sc = 1.0 / (dk as f32).sqrt();
    let out = m.delta_rows(sc, &st, [&q, &k, &v], [&d, &r], [&sl, &po]);
    m.finish([(Role::Logits, &out)])
}

fn gen_b(
    d: [usize; 4],
    sl: &[u32],
    po: &[u32],
    (bf, vd): (bool, bool),
    sd: u64,
) -> ([Tensor; 7], [Tensor; 7]) {
    let ([h, kh, dk, dv], n, mut rng) = (d, sl.len(), Noise(sd));
    let mut mk = |sh: Vec<usize>, f: &mut dyn FnMut(&mut Noise) -> f32| {
        let raw: Vec<f32> = (0..sh.iter().product()).map(|_| f(&mut rng)).collect();
        let (w, dev) = x_pair_of(sh, raw, bf);
        (dev, w)
    };
    let d_sh = if vd { vec![n, h, dk] } else { vec![n, h] };
    let (qt, qr) = mk(vec![n, kh, dk], &mut |r| r.draw() * 0.1);
    let (kt, kr) = mk(vec![n, kh, dk], &mut |r| r.draw() * 0.1);
    let (vt, vr) = mk(vec![n, h, dv], &mut |r| r.draw() * 0.2);
    let (dt, dr) = mk(d_sh, &mut |r| -0.05 - 0.15 * r.draw().abs());
    let (rt, rr) = mk(vec![n, h], &mut |r| 0.05 + 0.10 * r.draw().abs());
    let (s, p) = (
        Tensor::u32(vec![n], sl.to_vec()),
        Tensor::u32(vec![n], po.to_vec()),
    );
    (
        [qt, kt, vt, dt, rt, s.clone(), p.clone()],
        [qr, kr, vr, dr, rr, s, p],
    )
}

fn slice_b(inp: &[Tensor; 7], keep: &[usize], sl: &[u32], po: &[u32]) -> [Tensor; 7] {
    std::array::from_fn(|i| match i {
        5 => Tensor::u32(vec![keep.len()], sl.to_vec()),
        6 => Tensor::u32(vec![keep.len()], po.to_vec()),
        _ => {
            let (t, src) = (&inp[i], inp[i].floats().unwrap());
            let rw = t.len() / t.shape[0];
            let it = keep.iter().flat_map(|&r| &src[r * rw..(r + 1) * rw]);
            let mut sh = t.shape.clone();
            sh[0] = keep.len();
            Tensor::f32(sh, it.copied().collect())
        }
    })
}

fn run_one(r: &mut dyn Run, inp: &[Tensor; 7]) -> Tensor {
    r.run(&inp.iter().map(Tensor::view).collect::<Vec<_>>())
        .unwrap()
        .remove(0)
}
fn ref_one(g: &Graph, st: &mut Store, x: &[Tensor; 7]) -> Tensor {
    run_kept(g, &[], st, 0, x).unwrap().remove(0)
}
fn check_slice(got: &[f32], want: &[f32], lim: (f32, f32), label: &str) {
    let (diff, cos) = (max_abs_diff(got, want), cosine_f32(got, want));
    assert!(
        got.len() == want.len() && got.iter().all(|v| v.is_finite()) && diff < lim.0 && cos > lim.1,
        "{label}: {diff:.3e} {cos:.7}"
    );
}

fn check_peek_commit(
    g: &Graph,
    r: &mut dyn Run,
    st: &mut Store,
    dev: &Device,
    [pk, sub, nxt]: [&[Tensor; 7]; 3],
    cmt: u32,
    lim: (f32, f32),
) {
    let p_pk = low(g, &[(Rows, pk[5].len() as u64), (PEEK, 1)], dev);
    let cm = p_pk.commit();
    r.replan(&p_pk).unwrap();
    let pkv: Vec<_> = pk.iter().map(Tensor::view).collect();
    r.feed(&pkv).unwrap();
    let fwd = r.plan().forward();
    r.submit(fwd).unwrap();
    let got = r.read(r.plan().outputs[0].slot).unwrap();
    check_t(&got, &ref_one(g, &mut st.clone(), pk), lim, "peek");
    r.bind(COMMIT, cmt);
    r.submit(cm).unwrap();
    let _ = ref_one(g, st, sub);
    r.replan(&low(g, &[(Rows, 1)], dev)).unwrap();
    check_t(&run_one(r, nxt), &ref_one(g, st, nxt), lim, "commit");
}

fn check_t(got: &Tensor, want: &Tensor, lim: (f32, f32), label: &str) {
    let g = got.view().to_f32().unwrap();
    check_slice(&g, want.floats().unwrap(), lim, label);
}

fn grid_of(p: &Plan) -> (usize, usize) {
    match p.steps[0].kernel.launches(&p.steps[0])[0].shape {
        Shape::Grid {
            across, threads, ..
        } => (across, threads),
        _ => (0, 0),
    }
}

/// Lowering gates, grid compaction, BF16 dispatch, and knobs.
#[test]
fn delta_dec_lowering() {
    let dev = cuda_dev("sm_121", Compute::Bf16);
    let kname =
        |g: &Graph, r, d: &Device| low(g, &[(Rows, r)], d).steps[0].kernel.name().to_owned();
    let g_prod = ragged_delta(30, [24, 8, 128, 128], 64);

    // Small seqs, rows>dec_max_rows, dk!=128, dv%16!=0 decline fast decode.
    for (g, r) in [
        (ragged_delta(2, [4, 2, 128, 128], 64), 4u64),
        (g_prod.clone(), 64),
        (ragged_delta(16, [24, 8, 64, 128], 32), 4),
        (ragged_delta(16, [24, 8, 128, 24], 32), 4),
    ] {
        assert_ne!(kname(&g, r, &dev), "cuda_delta_dec_fast");
    }
    assert_eq!(kname(&g_prod, 48, &dev), "cuda_delta_dec_fast");

    for (r, a) in [
        (1u64, 96),
        (2, 192),
        (4, 384),
        (6, 576),
        (8, 768),
        (16, 1536),
        (32, 2880),
    ] {
        let p = low(&g_prod, &[(Rows, r)], &dev);
        assert_eq!((entry_of(&p, 0), grid_of(&p)), (V4, (a, 64)));
    }
    let p48 = low(&ragged_delta(16, [24, 8, 128, 48], 32), &[(Rows, 4)], &dev);
    assert_eq!((entry_of(&p48, 0), grid_of(&p48)), (FAST, (288, 64)));

    let (g4, g8) = (
        ragged_delta(4, [24, 8, 128, 128], 32),
        ragged_delta(8, [4, 2, 128, 128], 32),
    );
    assert_eq!(grid_of(&low(&g4, &[(Rows, 8)], &dev)), (384, 64));
    assert_eq!(entry_of(&low(&g8, &[(Rows, 2)], &dev), 0), V4);
    let mut off = dev.clone();
    off.knobs
        .parse("cuda_delta_dec_fast:dec_max_rows=0")
        .unwrap();
    assert_ne!(kname(&g_prod, 6, &off), "cuda_delta_dec_fast");
    // Plan Rows, not site rows, scopes the knob.
    let g2x = rows_times(g_prod.clone(), 2);
    for (sc, hit) in [(4, false), (8, true)] {
        let k = format!("cuda_delta_dec_fast:dec_max_rows=0,rows={sc}..{sc}");
        let fast = kname(&g2x, 4, &tuned(&dev, &[k])) == "cuda_delta_dec_fast";
        assert_eq!(fast, hit, "rows={sc}");
    }

    let (g_bf, d_mx) = (
        delta_graph_typed(30, [24, 8, 128, 128], 32, DType::Bf16, false),
        dev.clone().pinned(Pins::all(F32_FORM).outputs(BF16_FORM)),
    );
    let p_bf = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let pb = low(&g_bf, &[(Rows, 6)], &dev.clone().pinned(p_bf.clone()));
    assert!(entry_of(&pb, 0) == V4_BF && pb.steps[0].write.form.name() == "bf16");
    assert_eq!(entry_of(&low(&g_prod, &[(Rows, 4)], &d_mx), 0), V4_BF);

    // Peek plans use Q-less commit twins with smaller SMEM.
    let pk = low(&g_prod, &[(Rows, 6), (PEEK, 1)], &dev);
    assert!(pk.promotes == 0 && !pk.commit().is_empty() && pk.steps[0].kernel.no_spare());
    let g48 = ragged_delta(16, [24, 8, 128, 48], 32);
    let g_vd = delta_graph_typed(4, [64, 64, 128, 128], 32, DType::F32, true);
    let g_vbf = delta_graph_typed(4, [64, 64, 128, 128], 32, DType::Bf16, true);
    let g_v48 = delta_graph_typed(4, [16, 16, 128, 48], 32, DType::F32, true);
    let p1 = low(&g_vd, &[(Rows, 1)], &dev);
    assert_eq!((entry_of(&p1, 0), grid_of(&p1)), (V4_VD, (256, 64)));
    assert_eq!(grid_of(&low(&g_vd, &[(Rows, 8)], &dev)), (1024, 64));
    let d_bf = dev.clone().pinned(p_bf);
    let pks = [
        (&g_prod, 6u64, &dev, V4, V4_CMT, 1_536, 768),
        (&g48, 1, &dev, FAST, FAST_CMT, 1_280, 640),
        (&g_bf, 6, &d_bf, V4_BF, V4_CMT_BF, 1_536, 768),
        (&g_prod, 4, &d_mx, V4_BF, V4_CMT, 1_536, 768),
        (&g_vd, 4, &dev, V4_VD, V4_VD_CMT, 2_048, 1_280),
        (&g_vbf, 8, &d_bf, V4_VD_BF, V4_VD_CMT_BF, 2_048, 1_280),
        (&g_v48, 2, &dev, FAST_VD, FAST_VD_CMT, 1_792, 1_152),
    ];
    for (g, r, d, e0, ec, s0, sc) in pks {
        let p = low(g, &[(Rows, r), (PEEK, 1)], d);
        let cm = p.commit().start;
        assert_eq!((entry_of(&p, 0), entry_of(&p, cm)), (e0, ec));
        assert_eq!(
            (
                p.steps[0].kernel.needs().group_bytes,
                p.steps[cm].kernel.needs().group_bytes
            ),
            (s0, sc)
        );
    }
    let src_of = |d: &Device| {
        let p = low(&g_vd, &[(Rows, 4)], d);
        let Source::Fixed { text, .. } = p.steps[0].kernel.source() else {
            panic!()
        };
        let hdr = format!("{text:?}");
        let pre = hdr.split("#line 1 ").next().unwrap_or(&hdr).to_owned();
        (pre, p.steps[0].kernel.load_key())
    };
    let (s121, k121) = src_of(&dev);
    let (s_off, k_off) = src_of(&tuned(
        &dev,
        &[
            "cuda_delta_dec_fast:fast_exp=0",
            "cuda_delta_dec_fast:evict=0",
            "cuda_delta_dec_fast:lds4=0",
        ],
    ));
    let (s120, _) = src_of(&cuda_dev("sm_120", Compute::Bf16));
    assert!(
        s121.contains("DDEC_FAST_EXP 1")
            && s121.contains("DDEC_EVICT 2")
            && s121.contains("DDEC_LDS4 1")
            && k121 != k_off
    );
    assert!(
        !s_off.contains("DDEC_FAST_EXP")
            && !s_off.contains("DDEC_EVICT")
            && !s_off.contains("DDEC_LDS4")
            && !s120.contains("DDEC_EVICT")
            && !s120.contains("DDEC_LDS4")
    );
    let (s_bf, _) = {
        let p = low(&g_vbf, &[(Rows, 4)], &d_bf);
        let Source::Fixed { text, .. } = p.steps[0].kernel.source() else {
            panic!()
        };
        (format!("{text:?}"), p.steps[0].kernel.load_key())
    };
    assert!(s_bf.contains("DDEC_ALL_BF16 1") && !s121.contains("DDEC_ALL_BF16"));
}

/// Live CUDA parity across F32, BF16, mixed, resets, and peeks.
#[test]
fn delta_dec_parity() {
    let (dims, lim) = ([24usize, 8, 128, 128], (1e-4, 0.999999));
    let g_f32 = ragged_delta(30, [24, 8, 128, 128], 64);

    for settings in cuda_runs() {
        let dev = Device::guess(&settings).with_compute(Compute::Bf16);
        let run_new = |g: &Graph, r: u64, x: &[Tensor; 7]| {
            let mut rn = open(low(g, &[(Rows, r)], &dev), &settings).unwrap();
            run_one(rn.as_mut(), x)
        };
        let mut store = Store::default();
        let s16 = [0, 3, 7, 19, 0, 3, 7, 19, 0, 3, 7, 19, 0, 3, 7, 19];
        let p16 = [3, 4, 3, 3, 4, 5, 4, 4, 5, 0, 5, 5, 6, 1, 6, 6];
        let c8 = ([0, 2, 3, 5, 7, 11, 17, 19], [2, 0, 3, 0, 2, 0, 0, 2]);
        let s32 = [3u32; 32];
        let p32: [u32; 32] = std::array::from_fn(|i| 7 + i as u32);
        let s48: [u32; 48] = std::array::from_fn(|i| [0, 3, 7, 19][i % 4]);
        let p48: [u32; 48] = std::array::from_fn(|i| (i / 4) as u32);
        let steps: &[(&str, &[u32], &[u32], u64)] = &[
            ("seed_r8", &s16[..8], &[0, 0, 0, 0, 1, 1, 1, 1], 101),
            ("c1_r1", &[3], &[2], 102),
            ("c1_rst_r6", &[3; 6], &[3, 3, 0, 0, 1, 2], 103),
            ("c8_r8", &c8.0, &c8.1, 104),
            ("r16", &s16, &p16, 105),
            ("r32", &s32, &p32, 106),
            ("r48", &s48, &p48, 107),
        ];

        let mut runner = open(low(&g_f32, &[(Rows, 8)], &dev), &settings).unwrap();
        for (i, &(label, sl, po, sd)) in steps.iter().enumerate() {
            let (inp, _) = gen_b(dims, sl, po, (false, false), sd);
            let want = ref_one(&g_f32, &mut store, &inp);
            if i > 0 {
                let p = low(&g_f32, &[(Rows, sl.len() as u64)], &dev);
                if sl.len() >= 2 {
                    assert_eq!(entry_of(&p, 0), V4);
                } else {
                    assert!(matches!(entry_of(&p, 0), V4 | FAST));
                }
                runner.replan(&p).unwrap();
            }
            check_t(&run_one(runner.as_mut(), &inp), &want, lim, label);
        }

        // Speculative Peeks + partial Commit(4) preserves uncommitted state.
        let (pk_in, _) = gen_b(dims, &[3; 6], &[2, 3, 4, 5, 6, 7], (false, false), 201);
        let sub = slice_b(&pk_in, &[0, 1, 2, 3], &[3; 4], &[2, 3, 4, 5]);
        let (nxt, _) = gen_b(dims, &[3], &[6], (false, false), 202);
        check_peek_commit(
            &g_f32,
            runner.as_mut(),
            &mut store,
            &dev,
            [&pk_in, &sub, &nxt],
            4,
            lim,
        );

        // All-BF16 and mixed BF16/F32 I/O parity.
        let p_in = Pins::all(BF16_FORM).activations(BF16_FORM);
        let bsteps: &[(&[u32], &[u32], u64)] = &[
            (&[2, 9, 2, 9], &[0, 0, 1, 1], 301),
            (&[2, 2, 2, 9, 9, 9], &[2, 2, 0, 2, 3, 4], 302),
        ];
        let g_bf = delta_graph_typed(30, [24, 8, 128, 128], 32, DType::Bf16, false);
        let cases = [
            ("all_bf16", true, p_in.clone().outputs(BF16_FORM)),
            ("bf16_in", true, p_in.clone().outputs(F32_FORM)),
            ("bf16_out", false, Pins::all(F32_FORM).outputs(BF16_FORM)),
        ];
        for (tag, bf, pins) in cases {
            let td = dev.clone().pinned(pins);
            let gb = if bf { &g_bf } else { &g_f32 };
            let pb0 = low(gb, &[(Rows, 4)], &td);
            assert_eq!(entry_of(&pb0, 0), V4_BF);
            let mut br = open(pb0, &settings).unwrap();
            let mut bs = Store::default();
            for (i, &(sl, po, sd)) in bsteps.iter().enumerate() {
                let (bi, rf) = gen_b(dims, sl, po, (bf, false), sd);
                let w = ref_one(&g_f32, &mut bs, &rf);
                if i > 0 {
                    br.replan(&low(gb, &[(Rows, sl.len() as u64)], &td))
                        .unwrap();
                }
                check_t(&run_one(br.as_mut(), &bi), &w, (5e-3, 0.9995), tag);
            }
        }

        // Out-of-range slots skip safely without state OOB.
        let (oor, _) = gen_b(dims, &[3, 30, 7, 99], &[0; 4], (false, false), 401);
        let val = slice_b(&oor, &[0, 2], &[3, 7], &[0, 0]);
        let want_v = ref_one(&g_f32, &mut Store::default(), &val);
        let got_o = run_new(&g_f32, 4, &oor);
        let st = dims[0] * dims[3];
        for (dr, sr) in [(0, 0), (1, 2)] {
            let (g, w) = (got_o.floats().unwrap(), want_v.floats().unwrap());
            let (g, w) = (&g[sr * st..(sr + 1) * st], &w[dr * st..(dr + 1) * st]);
            check_slice(g, w, lim, "oor");
        }

        // Pre-dot Q scaling avoids overflow and handles u32::MAX pos.
        let mk_wit = |sl: &[u32], po: &[u32], q0: f32, v0: &[f32]| {
            let (n, qn) = (sl.len(), sl.len() * dims[1] * dims[2]);
            let (mut qv, mut kv) = (vec![0.0; qn], vec![0.0; qn]);
            for i in (0..qn).step_by(dims[2]) {
                (qv[i], kv[i]) = (q0, 1.0);
            }
            let vv: Vec<f32> = v0.iter().flat_map(|&x| vec![x; st]).collect();
            [
                Tensor::f32(vec![n, dims[1], dims[2]], qv),
                Tensor::f32(vec![n, dims[1], dims[2]], kv),
                Tensor::f32(vec![n, dims[0], dims[3]], vv),
                Tensor::f32(vec![n, dims[0]], vec![0.0; n * dims[0]]),
                Tensor::f32(vec![n, dims[0]], vec![1.0; n * dims[0]]),
                Tensor::u32(vec![n], sl.to_vec()),
                Tensor::u32(vec![n], po.to_vec()),
            ]
        };
        let ov = mk_wit(&[0], &[0], 2.0f32.powi(100), &[2.0f32.powi(29)]);
        let wo = ref_one(&g_f32, &mut Store::default(), &ov);
        let go_t = run_new(&g_f32, 1, &ov);
        let (go, wv) = (go_t.floats().unwrap(), wo.floats().unwrap());
        assert!(go.iter().all(|v| v.is_finite()) && (go[0] - wv[0]).abs() / wv[0] < 1e-5);

        let pm = mk_wit(&[1, 1], &[u32::MAX, 0], 1.0, &[1.0, 2.0]);
        let w_pm = ref_one(&g_f32, &mut Store::default(), &pm);
        check_t(&run_new(&g_f32, 2, &pm), &w_pm, lim, "pos_max");

        // Fallback TILE_W=16 entry (dv=48, dv%32!=0) live CUDA parity.
        let g48 = ragged_delta(16, [24, 8, 128, 48], 32);
        assert_eq!(entry_of(&low(&g48, &[(Rows, 4)], &dev), 0), FAST);
        let (in48, _) = gen_b(
            [24, 8, 128, 48],
            &[0, 3, 0, 7],
            &[0, 0, 1, 0],
            (false, false),
            501,
        );
        check_t(
            &run_new(&g48, 4, &in48),
            &ref_one(&g48, &mut Store::default(), &in48),
            lim,
            "dv48",
        );

        // Vector-decay live CUDA parity: warps, peeks, BF16, dv=48.
        let (vd_d, rn) = ([16usize, 16, 128, 128], 16 * 128);
        let g_vd = delta_graph_typed(4, [16, 16, 128, 128], 32, DType::F32, true);
        let vsteps: &[(&[u32], &[u32], u64)] = &[
            (&[0, 1, 0, 1], &[0, 0, 1, 1], 601),
            (&[0, 0, 0, 1, 2, 1], &[2, 2, 0, 2, 0, 3], 602),
            (&[3, 99, 0, 2], &[u32::MAX, 0, 1, 1], 603),
        ];
        for warps in [2u64, 4, 8] {
            let mut dw = dev.clone();
            dw.knobs
                .parse(&format!("cuda_delta_dec_fast:v4_warps={warps}"))
                .unwrap();
            let (mut vst, p0) = (Store::default(), low(&g_vd, &[(Rows, 4)], &dw));
            assert_eq!(entry_of(&p0, 0), V4_VD);
            let mut vr = open(p0, &settings).unwrap();
            for (i, &(sl, po, sd)) in vsteps.iter().enumerate() {
                let (xi, _) = gen_b(vd_d, sl, po, (false, true), sd);
                if i > 0 {
                    vr.replan(&low(&g_vd, &[(Rows, sl.len() as u64)], &dw))
                        .unwrap();
                }
                let got = run_one(vr.as_mut(), &xi);
                if i == 2 {
                    let sub = slice_b(&xi, &[0, 2, 3], &[3, 0, 2], &[u32::MAX, 1, 1]);
                    let w = ref_one(&g_vd, &mut vst, &sub);
                    let (gf, wf) = (got.floats().unwrap(), w.floats().unwrap());
                    for (dr, sr) in [(0, 0), (1, 2), (2, 3)] {
                        check_slice(&gf[sr * rn..][..rn], &wf[dr * rn..][..rn], lim, "vd_oor");
                    }
                } else {
                    check_t(&got, &ref_one(&g_vd, &mut vst, &xi), lim, "vd");
                }
            }
            if warps == 2 {
                let (pk_in, _) = gen_b(vd_d, &[0; 6], &[2, 3, 4, 5, 6, 7], (false, true), 610);
                let sub = slice_b(&pk_in, &[0, 1, 2], &[0; 3], &[2, 3, 4]);
                let (nxt, _) = gen_b(vd_d, &[0], &[5], (false, true), 611);
                check_peek_commit(
                    &g_vd,
                    vr.as_mut(),
                    &mut vst,
                    &dw,
                    [&pk_in, &sub, &nxt],
                    3,
                    lim,
                );
            }
        }
        let g_vbf = delta_graph_typed(4, [16, 16, 128, 128], 64, DType::Bf16, true);
        let g_vdf = delta_graph_typed(4, [16, 16, 128, 128], 64, DType::F32, true);
        let d_vbf = dev.clone().pinned(p_in.outputs(BF16_FORM));
        let p_vbf = low(&g_vbf, &[(Rows, 48)], &d_vbf);
        assert_eq!(entry_of(&p_vbf, 0), V4_VD_BF);
        let sl48: [u32; 48] = std::array::from_fn(|i| (i % 4) as u32);
        let po48: [u32; 48] = std::array::from_fn(|i| (i / 4) as u32);
        let (vbi, vbr) = gen_b(vd_d, &sl48, &po48, (true, true), 620);
        let gvb = run_one(open(p_vbf, &settings).unwrap().as_mut(), &vbi);
        check_t(
            &gvb,
            &ref_one(&g_vdf, &mut Store::default(), &vbr),
            (5e-3, 0.9995),
            "vd_bf16_r48",
        );
        let g_s64 = ragged_delta(64, [24, 8, 128, 128], 64);
        let sl_w: [u32; 48] =
            std::array::from_fn(|i| [2, 11, 2, 41, 11, if i >= 32 { 60 } else { 55 }][i % 6]);
        let po_w: [u32; 48] = std::array::from_fn(|i| if i == 35 { 0 } else { (i / 6) as u32 });
        let (wi, _) = gen_b(dims, &sl_w, &po_w, (false, false), 622);
        let p_s64 = low(&g_s64, &[(Rows, 48)], &dev);
        assert_eq!(entry_of(&p_s64, 0), V4);
        check_t(
            &run_one(open(p_s64, &settings).unwrap().as_mut(), &wi),
            &ref_one(&g_s64, &mut Store::default(), &wi),
            lim,
            "seqs_gt_rows_48",
        );
        let g_v48 = delta_graph_typed(4, [16, 16, 128, 48], 32, DType::F32, true);
        assert_eq!(entry_of(&low(&g_v48, &[(Rows, 4)], &dev), 0), FAST_VD);
        let (v48, _) = gen_b(
            [16, 16, 128, 48],
            &[0, 2, 0, 3],
            &[0, 0, 1, 0],
            (false, true),
            630,
        );
        let wv48 = ref_one(&g_v48, &mut Store::default(), &v48);
        check_t(&run_new(&g_v48, 4, &v48), &wv48, lim, "vd_dv48");
    }
}
