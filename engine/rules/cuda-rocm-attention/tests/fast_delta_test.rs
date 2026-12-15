//! Knob, bounds, and live CUDA parity tests for `fast_delta`.

use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_rocm_attention as _;

mod common;

use tessera_device::Backend;
use tessera_graph::DimName::{self, HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Arg, COMMIT, Compute, Device, PEEK, Pick, Pins, Plan, Source, Step, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::ragged_delta;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

fn delta_graph_kind(
    seqs: u64,
    [h, kh, dk, dv]: [u64; 4],
    sc: u64,
    dt: DType,
    scalar_decay: bool,
) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 256),
        Dim::fixed(Seqs, seqs),
        Dim::fixed(Heads, h),
        Dim::fixed(KvHeads, kh),
        Dim::fixed(HeadDim, dk),
        Dim::fixed(Hidden, dv),
    ]);
    let r = match sc {
        1 => DimExpr::from(Rows),
        _ => DimExpr::Mul(Box::new(Rows.into()), Box::new(sc.into())),
    };
    let p = |role, sh, dt| Port {
        role,
        ty: TensorType::new(sh, dt),
    };
    let tok = |sh: &[DimName]| {
        let rest = sh.iter().map(|&d| DimExpr::from(d));
        let full: Vec<DimExpr> = [r.clone()].into_iter().chain(rest).collect();
        p(Role::Tokens, full, dt)
    };
    let ports = [
        tok(&[KvHeads, HeadDim]),
        tok(&[KvHeads, HeadDim]),
        tok(&[Heads, Hidden]),
        if scalar_decay {
            tok(&[Heads])
        } else {
            tok(&[Heads, HeadDim])
        },
        tok(&[Heads]),
        p(Role::Slots, vec![r.clone()], DType::U32),
        p(Role::Positions, vec![r], DType::U32),
    ];
    let x = m.entry(EntryKind::Step, ports);
    let kept = m.kept(TensorType::new([Seqs, Heads, HeadDim, Hidden], DType::F32));
    let out = m.delta_rows(
        (dk as f32).sqrt().recip(),
        &kept,
        [&x[0], &x[1], &x[2]],
        [&x[3], &x[4]],
        [&x[5], &x[6]],
    );
    m.finish([(Role::Logits, &out)])
}

fn delta_graph(seqs: u64, dims: [u64; 4], sc: u64, dt: DType) -> Graph {
    delta_graph_kind(seqs, dims, sc, dt, false)
}

fn src_of(s: &Step) -> &'static str {
    common::fixed_src(s.kernel.source(), Backend::Cuda)
}

fn step_of<'a>(p: &'a Plan, name: &str) -> &'a Step {
    common::rule_step(p, "fast_delta_rows", Some(name))
}

fn batch(
    [h, kh, dk, dv]: [usize; 4],
    sl: &[u32],
    po: &[u32],
    vd: bool,
    dt: DType,
    sd: u64,
) -> ([Tensor; 7], [Tensor; 7]) {
    let (n, mut rng) = (sl.len(), Noise(sd));
    let mut mk = |sh: Vec<usize>, amp: f32, bias: f32| {
        let raw: Vec<f32> = (0..sh.iter().product())
            .map(|_| {
                bias + amp
                    * if bias != 0.0 {
                        rng.draw().abs()
                    } else {
                        rng.draw()
                    }
            })
            .collect();
        if dt != DType::Bf16 {
            let t = Tensor::f32(sh, raw);
            return (t.clone(), t);
        }
        let b = BF16_FORM.pack(&raw);
        let q = BF16_FORM.unpack_all(&b);
        (
            Tensor::from_bytes(sh.clone(), DType::Bf16, &b),
            Tensor::f32(sh, q),
        )
    };
    let d_sh = if vd { vec![n, h, dk] } else { vec![n, h] };
    let (qt, qr) = mk(vec![n, kh, dk], 0.1, 0.0);
    let (kt, kr) = mk(vec![n, kh, dk], 0.1, 0.0);
    let (vt, vr) = mk(vec![n, h, dv], 0.2, 0.0);
    let (dt_t, dr) = mk(d_sh, -0.15, -0.05);
    let (rt, rr) = mk(vec![n, h], 0.10, 0.05);
    let (s, p) = (
        Tensor::u32(vec![n], sl.to_vec()),
        Tensor::u32(vec![n], po.to_vec()),
    );
    (
        [qt, kt, vt, dt_t, rt, s.clone(), p.clone()],
        [qr, kr, vr, dr, rr, s, p],
    )
}

/// Interpreter output of one step of `g`.
fn want_of(g: &Graph, st: &mut Store, x: &[Tensor]) -> Tensor {
    run_kept(g, &[], st, 0, x).unwrap().remove(0)
}

fn chk(got: &Tensor, want: &Tensor, n: usize, lim: (f32, f32), lbl: &str) {
    let g = &common::as_f32(got)[..n];
    let w = &want.floats().unwrap()[..n];
    let (df, cs) = (max_abs_diff(g, w), cosine_f32(g, w));
    assert!(
        g.iter().all(|v| v.is_finite()) && df < lim.0 && cs > lim.1,
        "{lbl}: {df:.3e} {cs:.7}"
    );
}

fn with_knob(base: &Device, spec: &str) -> Device {
    let mut d = base.clone();
    for p in spec.split(';') {
        d.knobs.parse(&format!("fast_delta_rows:{p}")).unwrap();
    }
    d
}

#[test]
fn fast_delta_wy_knob() {
    let src = include_str!("../src/fast_delta.cu");
    assert_eq!(tessera_registry::module::bare_bounds(src, Backend::Cuda), 0);
    assert!(!src.contains("__ldcs(") && src.contains("L2::evict_last"));
    assert!(tessera_lower::knob_faults().is_empty());

    let g = delta_graph(2, [4, 2, 128, 128], 1, DType::F32);
    let plat = common::test_platform("cuda", "sm_121", 96 * 1024);
    let dev = Device::default().on(plat).with_compute(Compute::Bf16);
    let low = |g: &Graph, r: u64, d: &Device| lower(g, 0, &[(Rows, r)], d).unwrap();
    let ovr = with_knob(&dev, "wy_min_blocks=4");
    let (p0, p1) = (low(&g, 64, &dev), low(&g, 64, &ovr));
    let wy = "#define FAST_DELTA_WY_BLK";
    for nm in ["fast_delta_prep", "fast_delta_rec"] {
        let (a, b) = (step_of(&p0, nm), step_of(&p1, nm));
        assert!(
            !src_of(a).starts_with(wy) && src_of(b).starts_with("#define FAST_DELTA_WY_BLK 4\n")
        );
        assert_ne!(a.kernel.load_key(), b.kernel.load_key());
    }
    assert_eq!(common::grid(step_of(&p0, "fast_delta_rec")), (4, 8, 128));
    // Both WY stages fit 32 KiB SMEM.
    let dev32 = Device::default()
        .on(common::test_platform("cuda", "sm_121", 32 * 1024))
        .with_compute(Compute::Bf16);
    let p32 = low(&g, 64, &dev32);
    assert!(step_of(&p32, "fast_delta_prep").kernel.needs().group_bytes <= 32 * 1024);
    assert!(step_of(&p32, "fast_delta_rec").kernel.needs().group_bytes <= 32 * 1024);
    let d0 = step_of(&low(&g, 4, &dev), "fast_delta_rows").clone();
    let d1 = step_of(&low(&g, 4, &ovr), "fast_delta_rows").clone();
    assert!(!src_of(&d1).starts_with(wy) && d0.kernel.load_key() == d1.kernel.load_key());
    assert_eq!(common::grid(&d0), (8, 4, 64));
    for (spec, grid, def) in [
        ("v_split=1", (8, 1, 256), "DEC_WARPS 8\n"),
        ("v_split=2", (8, 2, 128), "DEC_WARPS 4\n"),
        ("v_split=8", (8, 8, 64), "FAST_DELTA"),
        ("v_split=5", (8, 5, 64), "DEC_VEC 2\n"),
        ("v_split=16", (8, 16, 32), "DEC_WARPS 1\n"),
        ("dec_min_blocks=3", (8, 4, 64), "DEC_BLK 3\n"),
        ("v_split=1;dec_min_blocks=8", (8, 1, 256), "DEC_BLK 1\n"),
    ] {
        let st = step_of(&low(&g, 4, &with_knob(&dev, spec)), "fast_delta_rows").clone();
        assert!(common::grid(&st) == grid && src_of(&st).contains(def));
        assert_ne!(st.kernel.load_key(), d0.kernel.load_key());
    }
    let gs = ragged_delta(2, [8, 4, 128, 128], 128);
    common::assert_bad_knobs(&dev, &["fast_delta_rows:scalar_wy=2"]);
    let (on, pon) = (
        with_knob(&dev, "scalar_wy=1"),
        low(&gs, 64, &with_knob(&dev, "scalar_wy=1")),
    );
    let pa = &step_of(&pon, "fast_delta_prep")
        .kernel
        .launches(step_of(&pon, "fast_delta_prep"))[0]
        .args;
    assert_eq!(
        (&pa[pa.len() - 3], &pa[pa.len() - 2]),
        (&Arg::count(1), &Arg::count(0))
    );
    assert!(
        common::has_step(&pon, "fast_delta_rec")
            && !common::has_step(&low(&gs, 64, &dev), "fast_delta_prep")
            && !common::has_step(&low(&gs, 4, &on), "fast_delta_rows")
    );
    let d120 = Device::default()
        .on(common::test_platform("cuda", "sm_120", 96 * 1024))
        .with_compute(Compute::Bf16);
    let off = with_knob(&d120, "scalar_wy=0");
    assert!(
        common::has_step(&low(&gs, 64, &d120), "fast_delta_prep")
            && !common::has_step(&low(&gs, 64, &off), "fast_delta_prep")
    );
    let sm75 = Device::default().on(common::test_platform("cuda", "sm_75", 48 * 1024));
    assert!(!common::has_step(&low(&g, 4, &sm75), "fast_delta_rows"));
    step_of(
        &low(&g, 64, &dev.clone().with_compute(Compute::Exact)),
        "fast_delta_rows",
    );
    // Peeking skips spare buffers and commits without Q loads.
    let p_pk = lower(&g, 0, &[(Rows, 4), (PEEK, 1)], &dev).unwrap();
    let last = |s: &Step| s.kernel.launches(s)[0].args.last().cloned();
    let pk = step_of(&p_pk, "fast_delta_rows");
    let cm = &p_pk.steps[p_pk.commit()][0];
    assert!(pk.kernel.no_spare() && p_pk.promote().is_empty());
    assert_eq!(last(pk), Some(Arg::count(0)));
    assert_eq!(
        (last(&d0), last(cm)),
        (Some(Arg::count(64)), Some(Arg::count(64)))
    );
    let c_ent = "tessera_fast_delta_commit";
    assert!(matches!(cm.kernel.source(), Source::Fixed { entry, .. } if entry == c_ent));

    // Plan Rows=32 drives `rows=` scoping.
    let g2 = delta_graph(2, [4, 2, 128, 128], 2, DType::F32);
    for (sc, hit) in [(32, true), (64, false)] {
        let d = with_knob(&dev, &format!("wy_min_blocks=4,rows={sc}..{sc}"));
        let prep = step_of(&low(&g2, 32, &d), "fast_delta_prep").clone();
        assert_eq!(
            src_of(&prep).starts_with("#define FAST_DELTA_WY_BLK 4\n"),
            hit
        );
    }

    // Live CUDA parity across decode, verify, peek, and odd V.
    let lim = (1e-4, 0.999999);
    let cuda = runs()
        .into_iter()
        .filter(|s| s.backend == Pick::Gpu(Backend::Cuda));
    for s in cuda {
        let mut cdev = Device::guess(&s).with_compute(Compute::Bf16);
        cdev.knobs
            .parse("cuda_delta_dec_fast:dec_max_rows=0")
            .unwrap();
        let d = [16usize, 16, 128, 128];
        let gk = delta_graph(2, [16, 16, 128, 128], 1, DType::F32);
        if !common::has_step(&low(&gk, 1, &cdev), "fast_delta_rows") {
            continue;
        }
        let s8 = &[0, 0, 0, 0, 1, 1, 1, u32::MAX][..];
        let p8 = &[1, 2, 3, 4, u32::MAX, 2, 3, 0][..];
        let steps: &[(&[u32], &[u32], usize, u64)] = &[
            (&[0], &[0], 1, 11),
            (&[0], &[1], 1, 12),
            (&[0, 1], &[2, 0], 2, 13),
            (&[0, 0, 0, 1], &[3, 3, 0, 1], 4, 14),
            (s8, p8, 7, 15),
        ];
        let mut bits0: Vec<Vec<u32>> = Vec::new();
        for vs in [1usize, 2, 4, 5, 8, 16] {
            let dv = with_knob(&cdev, &format!("v_split={vs}"));
            let (mut st, p0) = (Store::default(), low(&gk, 1, &dv));
            let _ = step_of(&p0, "fast_delta_rows");
            let mut r = open(p0, &s).unwrap();
            for (i, &(sl, po, val, sd)) in steps.iter().enumerate() {
                let (x, _) = batch(d, sl, po, true, DType::F32, sd);
                let w = want_of(&gk, &mut st, &common::head_rows(&x, val));
                if i > 0 {
                    r.replan(&low(&gk, sl.len() as u64, &dv)).unwrap();
                }
                let got = common::run_step(r.as_mut(), &x);
                let n = val * d[0] * d[3];
                chk(&got, &w, n, lim, &format!("vs{vs}_{i}"));
                let b: Vec<u32> = got.floats().unwrap()[..n]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect();
                if vs == 1 {
                    bits0.push(b);
                } else {
                    assert_eq!(b, bits0[i]);
                }
            }
        }
        let (mut st, mut r) = (Store::default(), open(low(&gk, 4, &cdev), &s).unwrap());
        let (seed, _) = batch(d, &[0, 0, 1, 1], &[0, 1, 0, 1], true, DType::F32, 21);
        let _ = (
            want_of(&gk, &mut st, &seed),
            common::run_step(r.as_mut(), &seed),
        );
        let (pk, _) = batch(d, &[0; 4], &[2, 3, 4, 5], true, DType::F32, 22);
        let p_pk = lower(&gk, 0, &[(Rows, 4), (PEEK, 1)], &cdev).unwrap();
        let cm = p_pk.commit();
        r.replan(&p_pk).unwrap();
        let pkv: Vec<_> = pk.iter().map(Tensor::view).collect();
        r.feed(&pkv).unwrap();
        let fwd = r.plan().forward();
        r.submit(fwd).unwrap();
        let got_pk = r.read(r.plan().outputs[0].slot).unwrap();
        let want_pk = want_of(&gk, &mut st.clone(), &pk);
        chk(&got_pk, &want_pk, got_pk.len(), lim, "peek");
        let mut mk = pk.clone();
        mk[5] = Tensor::u32(vec![4], vec![0, 0, u32::MAX, u32::MAX]);
        let mkv: Vec<_> = mk.iter().map(Tensor::view).collect();
        r.feed(&mkv).unwrap();
        r.bind(COMMIT, 4);
        r.submit(cm).unwrap();
        let _ = want_of(&gk, &mut st, &common::head_rows(&pk, 2));
        let (nxt, _) = batch(d, &[0, 1], &[4, 2], true, DType::F32, 23);
        r.replan(&low(&gk, 2, &cdev)).unwrap();
        let gn = common::run_step(r.as_mut(), &nxt);
        chk(&gn, &want_of(&gk, &mut st, &nxt), gn.len(), lim, "masked");

        let p_bf = Pins::all(BF16_FORM)
            .activations(BF16_FORM)
            .outputs(BF16_FORM);
        let (bi, br) = batch(d, &[0; 8], &[0, 1, 2, 3, 4, 5, 6, 7], true, DType::Bf16, 31);
        let g_bf = delta_graph(1, [16, 16, 128, 128], 1, DType::Bf16);
        let g_r = delta_graph(1, [16, 16, 128, 128], 1, DType::F32);
        let wb = want_of(&g_r, &mut Store::default(), &br);
        for sp in ["v_split=8", "v_split=4"] {
            let db = with_knob(&cdev, sp).pinned(p_bf.clone());
            let gb = common::run_step(open(low(&g_bf, 8, &db), &s).unwrap().as_mut(), &bi);
            chk(&gb, &wb, wb.len(), (5e-3, 0.9995), sp);
        }
        for (du, vd) in [
            ([4, 2, 64, 30], true),
            ([4, 2, 127, 65], true),
            ([4, 2, 64, 30], false),
        ] {
            let d64 = du.map(|v| v as u64);
            let gn = if vd {
                delta_graph(2, d64, 1, DType::F32)
            } else {
                ragged_delta(2, d64, 64)
            };
            let dv = if du[3] == 65 {
                with_knob(&cdev, "v_split=2")
            } else {
                cdev.clone()
            };
            let pn = low(&gn, 4, &dv);
            assert_eq!(common::has_step(&pn, "fast_delta_rows"), vd);
            let (ni, _) = batch(du, &[0, 0, 1, 1], &[0, 1, 0, 1], vd, DType::F32, 41);
            let wn = want_of(&gn, &mut Store::default(), &ni);
            let got = common::run_step(open(pn, &s).unwrap().as_mut(), &ni);
            chk(&got, &wn, wn.len(), lim, "shape");
        }
    }
}

#[test]
fn fast_delta_rec_knob() {
    let g = delta_graph(2, [4, 2, 128, 128], 1, DType::F32);
    let dev = Device::default()
        .on(common::test_platform("cuda", "sm_121", 96 * 1024))
        .with_compute(Compute::Bf16);
    let (r, pfx) = ("fast_delta_rows", "#define FAST_DELTA_REC_BLK 3\n");
    common::assert_bad_knobs(
        &dev,
        &[
            "fast_delta_rows:rec_min_blocks=0",
            "fast_delta_rows:rec_min_blocks=5",
            "fast_delta_rows:rec_v_tile=15",
            "fast_delta_rows:rec_v_tile=33",
        ],
    );
    let (sz_wy, sz_dec) = ([(Rows, 64)], [(Rows, 4)]);
    let kt = |g, sizes, nm| common::KnobTarget::new(g, sizes, &dev, Backend::Cuda, r, Some(nm));
    let sp = ["fast_delta_rows:rec_min_blocks=3"];
    kt(&g, &sz_wy, "fast_delta_prep").check_prefix(&sp, pfx, false);
    kt(&g, &sz_wy, "fast_delta_rec").check_prefix(&sp, pfx, true);
    kt(&g, &sz_dec, "fast_delta_rows").check_prefix(&sp, pfx, false);

    // sm_90 accepts rec_min_blocks=3, rejects 5.
    let sm90 = Device::default()
        .on(common::test_platform("cuda", "sm_90", 96 * 1024))
        .with_compute(Compute::Bf16);
    common::assert_bad_knobs(&sm90, &["fast_delta_rows:rec_min_blocks=5"]);
    let sm90_kt =
        common::KnobTarget::new(&g, &sz_wy, &sm90, Backend::Cuda, r, Some("fast_delta_rec"));
    sm90_kt.check_prefix(&sp, pfx, true);
    sm90_kt.check_prefix(
        &["fast_delta_rows:wy_min_blocks=4"],
        "#define FAST_DELTA_WY_BLK 4\n",
        true,
    );

    // rec_min_blocks overrides wy_min_blocks on rec while prep keeps wy.
    let p_wy = lower(&g, 0, &sz_wy, &with_knob(&dev, "wy_min_blocks=4")).unwrap();
    let d_both = with_knob(&dev, "wy_min_blocks=4;rec_min_blocks=1");
    let p_both = lower(&g, 0, &sz_wy, &d_both).unwrap();
    assert!(
        src_of(step_of(&p_both, "fast_delta_prep")).starts_with("#define FAST_DELTA_WY_BLK 4\n")
    );
    let (rec_wy, rec_both) = (
        step_of(&p_wy, "fast_delta_rec"),
        step_of(&p_both, "fast_delta_rec"),
    );
    assert!(src_of(rec_both).starts_with("#define FAST_DELTA_REC_BLK 1\n"));
    assert_ne!(rec_wy.kernel.load_key(), rec_both.kernel.load_key());

    // rec_v_tile=16 emits FAST_DELTA_REC_V on sm_120 rows>=1024.
    let v16 = "#define FAST_DELTA_REC_V 16\n";
    let rec = |n, d| lower(&g, 0, &[(Rows, n)], d).unwrap();
    let d16 = with_knob(&dev, "rec_v_tile=16");
    let (p32, p16) = (rec(64, &dev), rec(64, &d16));
    let (r32, r16) = (
        step_of(&p32, "fast_delta_rec"),
        step_of(&p16, "fast_delta_rec"),
    );
    assert!(!src_of(r32).contains(v16) && src_of(r16).contains(v16));
    assert_ne!(r32.kernel.load_key(), r16.kernel.load_key());
    let sm120 = Device::default()
        .on(common::test_platform("cuda", "sm_120", 96 * 1024))
        .with_compute(Compute::Bf16);
    assert!(!src_of(step_of(&rec(512, &sm120), "fast_delta_rec")).contains(v16));
    assert!(src_of(step_of(&rec(1024, &sm120), "fast_delta_rec")).contains(v16));

    // Plan Rows=32 drives rows= and chip= scoping on 2*Rows graph.
    let g2 = delta_graph(2, [4, 2, 128, 128], 2, DType::F32);
    let sz2 = [(Rows, 32)];
    kt(&g2, &sz2, "fast_delta_rec").check_scoped(
        "fast_delta_rows:rec_min_blocks=2",
        "#define FAST_DELTA_REC_BLK 2\n",
        &[
            ("rows=32..32,chip=sm_121", true),
            ("rows=64..64,chip=sm_121", false),
            ("rows=32..32,chip=sm_89", false),
        ],
    );
}

#[test]
fn fast_delta_wy_parity() {
    let p_bf = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    for s in runs()
        .into_iter()
        .filter(|s| s.backend == Pick::Gpu(Backend::Cuda))
    {
        let cdev = Device::guess(&s).with_compute(Compute::Bf16);
        let d_bf = [16usize, 16, 128, 128];
        let g_bf = delta_graph(1, d_bf.map(|v| v as u64), 1, DType::Bf16);
        let g_rf = delta_graph(1, d_bf.map(|v| v as u64), 1, DType::F32);
        let cdev_bf = cdev.clone().pinned(p_bf.clone());
        let probe = lower(&g_bf, 0, &[(Rows, 65)], &cdev_bf).unwrap();
        if !common::has_step(&probe, "fast_delta_prep") {
            continue;
        }
        // Tail lengths 1, 9, and 17 plus kept-state decode follow-up.
        for (sd, n) in [(71u64, 65usize), (72, 73), (73, 81)] {
            let (sl, po): (Vec<u32>, Vec<u32>) = (vec![0; n], (0..n as u32).collect());
            let p_plan = lower(&g_bf, 0, &[(Rows, n as u64)], &cdev_bf).unwrap();
            let _ = step_of(&p_plan, "fast_delta_prep");
            let (bi, br) = batch(d_bf, &sl, &po, true, DType::Bf16, sd);
            let mut st = Store::default();
            let wb = want_of(&g_rf, &mut st, &br);
            let mut r_bf = open(p_plan.clone(), &s).unwrap();
            let gb = common::run_step(r_bf.as_mut(), &bi);
            chk(&gb, &wb, wb.len(), (5e-3, 0.9995), &format!("wy_bf16_{n}"));
            if n == 73 {
                let p_dec = lower(&g_bf, 0, &[(Rows, 1)], &cdev_bf).unwrap();
                r_bf.replan(&p_dec).unwrap();
                let (di, dr) = batch(d_bf, &[0], &[n as u32], true, DType::Bf16, 74);
                let wd = want_of(&g_rf, &mut st, &dr);
                let gd = common::run_step(r_bf.as_mut(), &di);
                chk(&gd, &wd, wd.len(), (5e-3, 0.9995), "wy_bf16_dec");
            }
            if n == 81 {
                let (mut ui, mut ur) = (bi, br);
                let b40 = ((-40.0f32).to_bits() >> 16) as u16;
                let neg: Vec<u8> = (0..ui[3].len()).flat_map(|_| b40.to_le_bytes()).collect();
                ui[3] = Tensor::from_bytes(ui[3].shape.clone(), DType::Bf16, &neg);
                ur[3] = Tensor::f32(ur[3].shape.clone(), vec![-40.0f32; ur[3].len()]);
                let wu = want_of(&g_rf, &mut Store::default(), &ur);
                let gu = common::run_step(open(p_plan, &s).unwrap().as_mut(), &ui);
                chk(&gu, &wu, wu.len(), (5e-3, 0.9995), "wy_bf16_underflow");
            }
        }
        // F32 GQA odd key/value widths and underflowing negative decays.
        let (d_odd, n) = ([4usize, 2, 127, 65], 73usize);
        let (sl, po): (Vec<u32>, Vec<u32>) = (vec![0; n], (0..n as u32).collect());
        let g_odd = delta_graph(1, d_odd.map(|v| v as u64), 1, DType::F32);
        let p_odd = lower(&g_odd, 0, &[(Rows, n as u64)], &cdev).unwrap();
        let _ = step_of(&p_odd, "fast_delta_prep");
        let (mut oi, _) = batch(d_odd, &sl, &po, true, DType::F32, 75);
        let wo = want_of(&g_odd, &mut Store::default(), &oi);
        let go = common::run_step(open(p_odd.clone(), &s).unwrap().as_mut(), &oi);
        chk(&go, &wo, wo.len(), (5e-3, 0.9995), "wy_odd_73");
        oi[3] = Tensor::f32(oi[3].shape.clone(), vec![-40.0f32; oi[3].len()]);
        let wu = want_of(&g_odd, &mut Store::default(), &oi);
        let gu = common::run_step(open(p_odd, &s).unwrap().as_mut(), &oi);
        chk(&gu, &wu, wu.len(), (5e-3, 0.9995), "wy_underflow");
        let gs = ragged_delta(2, [8, 4, 128, 128], 128);
        let ps = lower(
            &gs,
            0,
            &[(Rows, n as u64)],
            &with_knob(&cdev, "scalar_wy=1"),
        )
        .unwrap();
        let _ = step_of(&ps, "fast_delta_prep");
        let (si, _) = batch([8, 4, 128, 128], &sl, &po, false, DType::F32, 81);
        let ws = want_of(&gs, &mut Store::default(), &si);
        chk(
            &common::run_step(open(ps, &s).unwrap().as_mut(), &si),
            &ws,
            ws.len(),
            (5e-3, 0.9995),
            "wy_sc",
        );
        let gs_bf = delta_graph_kind(2, [8, 4, 128, 128], 1, DType::Bf16, true);
        let ps_bf = lower(
            &gs_bf,
            0,
            &[(Rows, n as u64)],
            &with_knob(&cdev_bf, "scalar_wy=1"),
        )
        .unwrap();
        let _ = step_of(&ps_bf, "fast_delta_prep");
        let (mut sbi, mut sbr) = batch([8, 4, 128, 128], &sl, &po, false, DType::Bf16, 82);
        let wsb = want_of(&gs, &mut Store::default(), &sbr);
        chk(
            &common::run_step(open(ps_bf.clone(), &s).unwrap().as_mut(), &sbi),
            &wsb,
            wsb.len(),
            (5e-3, 0.9995),
            "wy_sc_bf16",
        );
        let b40 = ((-40.0f32).to_bits() >> 16) as u16;
        let neg: Vec<u8> = (0..sbi[3].len()).flat_map(|_| b40.to_le_bytes()).collect();
        sbi[3] = Tensor::from_bytes(sbi[3].shape.clone(), DType::Bf16, &neg);
        sbr[3] = Tensor::f32(sbr[3].shape.clone(), vec![-40.0f32; sbr[3].len()]);
        let wsbu = want_of(&gs, &mut Store::default(), &sbr);
        chk(
            &common::run_step(open(ps_bf, &s).unwrap().as_mut(), &sbi),
            &wsbu,
            wsbu.len(),
            (5e-3, 0.9995),
            "wy_sc_bf16_underflow",
        );
        // rec_v_tile=16 parity on BF16, decode, and odd width.
        let dv_bf = with_knob(&cdev_bf, "rec_v_tile=16");
        let (bi, br) = batch(d_bf, &sl, &po, true, DType::Bf16, 107);
        let mut st = Store::default();
        let wb = want_of(&g_rf, &mut st, &br);
        let mut r_vt = open(lower(&g_bf, 0, &[(Rows, 73)], &dv_bf).unwrap(), &s).unwrap();
        let gb = common::run_step(r_vt.as_mut(), &bi);
        chk(&gb, &wb, wb.len(), (5e-3, 0.9995), "wy_vt16_bf16");
        r_vt.replan(&lower(&g_bf, 0, &[(Rows, 1)], &dv_bf).unwrap())
            .unwrap();
        let (di, dr) = batch(d_bf, &[0], &[73], true, DType::Bf16, 115);
        let wd = want_of(&g_rf, &mut st, &dr);
        let gd = common::run_step(r_vt.as_mut(), &di);
        chk(&gd, &wd, wd.len(), (5e-3, 0.9995), "wy_vt16_dec");
        let dv_f = with_knob(&cdev, "rec_v_tile=16");
        let p_vo = lower(&g_odd, 0, &[(Rows, 73)], &dv_f).unwrap();
        let (oi, _) = batch(d_odd, &sl, &po, true, DType::F32, 123);
        let wo = want_of(&g_odd, &mut Store::default(), &oi);
        let go = common::run_step(open(p_vo, &s).unwrap().as_mut(), &oi);
        chk(&go, &wo, wo.len(), (5e-3, 0.9995), "wy_vt16_odd");
    }
}

#[test]
fn fast_delta_multislot_selection() {
    let mut plat = common::test_platform("cuda", "sm_121", 96 * 1024);
    plat.bandwidth = 273e9;
    let dev = Device::default().on(plat).with_compute(Compute::Bf16);
    use DType::{Bf16, F32};
    for (s, h, dt) in [(8, 64, Bf16), (1, 96, F32), (4, 96, F32)] {
        let g = delta_graph(s, [h, h, 128, 128], 1, dt);
        for rows in [1u64, 4, 8, 12, 16, 32, 64] {
            let p = lower(&g, 0, &[(Rows, rows)], &dev).expect("lower");
            let ks: Vec<_> = p.steps.iter().map(|x| x.kernel.name()).collect();
            let ok = ks
                .iter()
                .any(|n| n.starts_with("fast_delta_") || *n == "cuda_delta_dec_fast")
                && !ks.contains(&"delta_rows");
            assert!(ok, "s={s} h={h} {dt:?} rows={rows}: got {ks:?}");
        }
    }
}
