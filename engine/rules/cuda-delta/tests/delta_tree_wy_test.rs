//! Lowering, knob, and CUDA parity tests for `cuda_delta_tree_wy`.

use tessera_cuda_delta::tree_wy_vd::{
    TREE_ROOT, VD_BF16_COND_TOL, VD_BF16_COS_MIN, vd_bf16_close, verify_vd_bf16, verify_vd_special,
    verify_vd_tree,
};
use tessera_gpukit::platform::Platform;
use tessera_graph::DType::{self, Bf16 as Bf, F16 as Fh, F32};
use tessera_graph::{Bf16, DimName::HeadDim, DimName::Rows, F16, Graph, NodeId, Op};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_kernels as _;
use tessera_lower::Compute::{self, Bf16 as Cbf, Exact};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Arg, Backend, COMMIT, Device, GUESS, PEEK, Pins, Settings};
use tessera_lower::{knob_faults, lower, module::bare_bounds};
use tessera_rule_cases::testing::cuda::{step_entry, step_text};
use tessera_rule_cases::testing::{close, gpu_runs, retyped, to_f32, tuned};
use tessera_run::{Run, open};
use tessera_testkit::{Noise, graphs::ragged_delta};

type T7 = [Tensor; 7];
const TWY: &str = "cuda_delta_tree_wy_128";
const TWY_CM: &str = "cuda_delta_tree_wy_128_commit";
const TWY_VD: &str = "cuda_delta_tree_wy_128_vd";
const TWY_VD_CM: &str = "cuda_delta_tree_wy_128_vd_commit";
fn dev(arch: &str, kb: usize, c: Compute, pins: Pins) -> Device {
    let mut p = Platform::preset("cuda", arch).unwrap();
    p.limits.group_bytes = kb * 1024;
    let d = Device::guess(&Settings::default()).on(p);
    d.with_compute(c).pinned(pins)
}
fn dg(s: u64, d: [u64; 4], dt: DType, odt: DType) -> Graph {
    retyped(ragged_delta(s, d, 128), dt, odt)
}
fn pack(sh: &[usize], dt: DType, xs: &[f32]) -> (Tensor, Tensor) {
    let f = |x: f32| match dt {
        Bf => (Bf16::from(x).0.to_le_bytes(), f32::from(Bf16::from(x))),
        _ => (F16::from(x).0.to_le_bytes(), f32::from(F16::from(x))),
    };
    let (b, r): (Vec<_>, Vec<_>) = xs.iter().map(|&x| f(x)).unzip();
    let t = Tensor::from_bytes(sh.into(), dt, b.as_flattened());
    (t, Tensor::f32(sh.into(), r))
}
fn batch(dm: [usize; 4], sl: &[u32], po: &[u32], dt: DType, sd: i64) -> (T7, T7) {
    let ([h, kh, dk, dv], n, sp) = (dm, sl.len(), usize::from(sd < 0));
    let mut r = Noise(sd.unsigned_abs());
    let mut mk = |sh: &[usize], a: f32, b: f32, e: usize| {
        let f = |x: f32| a + b * [x, x.abs(), x * x][e];
        let v: Vec<_> = (0..sh.iter().product()).map(|_| f(r.draw())).collect();
        pack(sh, dt, &v)
    };
    let (qt, qr) = mk(&[n, kh, dk], 0.0, [0.1, 0.15][sp], 0);
    let (kt, kr) = mk(&[n, kh, dk], 0.0, [0.08, 0.15][sp], 0);
    let (vt, vr) = mk(&[n, h, dv], 0.0, [0.25, 1.5][sp], 0);
    let (gt, gr) = mk(&[n, h], [-0.05, -0.01][sp], [-0.15, -14.0][sp], 1 + sp);
    let (bt, br) = mk(&[n, h], [0.1, 0.05][sp], [0.2, 0.9][sp], 1);
    let u = |xs: &[u32]| Tensor::u32(vec![n], xs.into());
    let (s, p) = (u(sl), u(po));
    let a = [qt, kt, vt, gt, bt, s.clone(), p.clone()];
    (a, [qr, kr, vr, gr, br, s, p])
}
fn take(rf: &T7, rs: &[usize]) -> T7 {
    std::array::from_fn(|j| {
        let (b, mut sh) = (rf[j].bytes(), rf[j].shape.clone());
        let (rw, mut v) = (b.len() / sh[0], vec![]);
        sh[0] = rs.len();
        rs.iter().for_each(|&i| v.extend(&b[i * rw..][..rw]));
        Tensor::from_bytes(sh, rf[j].dtype(), &v)
    })
}
fn rok(r: &mut dyn Run, gr: &Graph, st: &mut Store, xy: &(T7, T7), t: &str) {
    let g = to_f32(&r.run(&xy.0.each_ref().map(Tensor::view)).unwrap()[0]);
    let y = run_kept(gr, &[], st, 0, &xy.1).unwrap();
    close(&g, y[0].floats().unwrap(), 8e-3, 0.999, t);
}

#[test]
fn twy_cuda_parity() {
    let cu = include_str!("../src/delta_tree_wy.cu");
    assert!(knob_faults().is_empty() && bare_bounds(cu, Backend::Cuda) == 0);
    let pin = |f, o| Pins::all(f).activations(f).outputs(o);
    let (p_bf, q4) = (pin(BF16_FORM, BF16_FORM), dg(1, [32, 16, 128, 128], Bf, Bf));
    let d1 = |p| dev("sm_121", 48, Cbf, p);
    let (s1, s0) = (d1(p_bf.clone()), dev("sm_120", 48, Cbf, p_bf.clone()));
    let lo = |g: &Graph, sz: &[(_, u64)], d: &Device| lower(g, 0, sz, d);
    let hit = |g: &Graph, r, d: &Device, w| {
        lo(g, &[(Rows, r)], d).is_ok_and(|p| step_entry(&p.steps[0]) == w)
    };
    let _ = [4, 16, 32, 64].map(|r| assert!(hit(&q4, r, &s1, TWY) && hit(&q4, r, &s0, TWY)));
    assert!(!hit(&q4, 1, &s1, TWY) && !hit(&q4, 2, &s1, TWY));
    let pf16 = Pins::all(named("f16").unwrap()).outputs(BF16_FORM);
    let (d16, d_mx) = (d1(pf16.clone()), d1(pin(BF16_FORM, F32_FORM)));
    let (d4, dm) = ([4, 2, 128, 128], [4, 2, 128, 128usize]);
    assert!(hit(&dg(2, [4, 2, 128, 24], Fh, Bf), 16, &d16, TWY));
    assert!(hit(&dg(1, [32, 16, 128, 128], Bf, F32), 16, &d_mx, TWY));
    let no_d = |a, kb, c| !hit(&q4, 16, &dev(a, kb, c, p_bf.clone()), TWY);
    assert!(
        no_d("sm_121", 48, Exact)
            && no_d("sm_75", 48, Cbf)
            && !no_d("sm_121", 32, Cbf)
            && no_d("sm_121", 31, Cbf)
    );
    let mut gvd = dg(2, [4, 2, 128, 128], Bf, Bf);
    gvd.entries[0].inputs[3].ty.shape.0.push(HeadDim.into());
    gvd.nodes[3].ty.shape.0.push(HeadDim.into());
    let mut gvt = gvd.clone();
    gvt.entries[0].inputs.push(gvd.entries[0].inputs[6].clone());
    let (mut pn, pid) = (gvd.nodes[6].clone(), NodeId(gvt.nodes.len() as u32));
    pn.op = Op::Input { entry: 0, port: 7 };
    gvt.nodes.push(pn);
    for n in &mut gvt.nodes {
        if let Op::Delta(ref mut d) = n.op {
            d.tree = true;
            n.args.push(pid);
        }
    }
    let no_g = |dm| !hit(&dg(2, dm, Bf, Bf), 16, &s1, TWY);
    assert!(hit(&gvd, 16, &s1, TWY_VD) && !hit(&gvt, 16, &s1, TWY_VD));
    assert!(no_g([4, 2, 64, 128]) && no_g([4, 2, 128, 20]));
    let pk_vd = lo(&gvd, &[(Rows, 16), (PEEK, 1)], &s1).unwrap();
    assert_eq!(step_entry(&pk_vd.steps[0]), TWY_VD);
    assert_eq!(step_entry(&pk_vd.steps[pk_vd.commit().start]), TWY_VD_CM);
    assert!(!hit(&gvd, 16, &dev("sm_75", 48, Cbf, p_bf.clone()), TWY_VD));
    assert!(!hit(
        &gvd,
        16,
        &dev("sm_121", 48, Exact, p_bf.clone()),
        TWY_VD
    ));
    assert!(!hit(
        &gvd,
        16,
        &dev("sm_121", 47, Cbf, p_bf.clone()),
        TWY_VD
    ));
    let (q30, g20) = (dg(30, [32, 16, 128, 128], Bf, Bf), GUESS * 0.20);
    let g_of = |g, sz, d| lo(g, sz, d).unwrap().steps[0].kernel.guess();
    assert!(g_of(&q30, &[(Rows, 8)], &s1) > g20 && g_of(&q30, &[(Rows, 17)], &s1) < g20);
    assert!(g_of(&q30, &[(Rows, 16), (PEEK, 1)], &s1) < g20 && g_of(&q4, &[(Rows, 4)], &s1) < g20);
    let a0 = "cuda_delta_tree_wy:min_rows=2";
    let all = [a0, "cuda_delta_tree_wy:min_slot_rows=0"];
    let (td, d_all) = (|d, s| tuned(d, &[s]), tuned(&s1, &all));
    assert!(hit(&q4, 2, &d_all, TWY) && g_of(&q30, &[(Rows, 8)], &d_all) < g20);
    let pk = lo(&q4, &[(Rows, 16), (PEEK, 1)], &s1).unwrap();
    let cm = pk.commit().start;
    let av = |i: usize| pk.steps[i].kernel.launches(&pk.steps[i])[0].args[16].clone();
    let iv = |i, v: u32| matches!(av(i), Arg::Value(b) if b.as_slice() == v.to_ne_bytes());
    assert!(step_entry(&pk.steps[0]) == TWY && step_entry(&pk.steps[cm]) == TWY_CM);
    assert!(iv(0, 0) && iv(cm, 1));
    let d_m = td(&s1, "cuda_delta_tree_wy:min_rows=8");
    let cap = "cuda_delta_tree_wy:max_rows=16,chip=sm_121";
    assert!(!hit(&q4, 4, &d_m, TWY) && hit(&q4, 8, &d_m, TWY));
    assert!(!hit(&q4, 32, &td(&s1, cap), TWY) && hit(&q4, 32, &td(&s0, cap), TWY));
    let txt = |d| step_text(&lo(&q4, &[(Rows, 16)], d).unwrap().steps[0]);
    assert!(txt(&s1).contains("TWY_GROUPS 3\n"));
    assert!(txt(&td(&s1, "delta_tree_wy:twy_groups=1")).contains("TWY_GROUPS 1\n"));
    let Some(set) = gpu_runs(Backend::Cuda) else {
        return;
    };
    let base = tuned(&Device::guess(&set).with_compute(Cbf), &all);
    let (d_bf, d_f16) = (base.clone().pinned(p_bf), base.clone().pinned(pf16));
    let d_mx = base.pinned(pin(BF16_FORM, F32_FORM));
    let (g_bf, g_ref) = (dg(4, d4, Bf, Bf), ragged_delta(4, d4, 128));
    let lp = |n: usize| lo(&g_bf, &[(Rows, n as u64)], &d_bf).unwrap();
    let (mut st, mut run) = (Store::default(), open(lp(16), &set).unwrap());
    let seq = |n, off| (off..off + n as u32).collect::<Vec<_>>();
    for (i, n) in [16usize, 2, 3, 33, 48, 64, 33, 80].into_iter().enumerate() {
        let (div, off) = (if n <= 3 || i >= 6 { 1 } else { 2 }, 100 * u32::from(i > 0));
        let sl: Vec<u32> = (0..n).map(|r| (r % div) as u32).collect();
        let mut po: Vec<u32> = (0..n).map(|r| (r / div) as u32 + off).collect();
        (n >= 33 && i < 6).then(|| (po[10], po[12], po[24]) = (po[8], 0, 0));
        let (xy, p) = (batch(dm, &sl, &po, Bf, 100 + i as i64), lp(n));
        assert_eq!(step_entry(&p.steps[0]), TWY);
        run.replan(&p).unwrap();
        rok(run.as_mut(), &g_ref, &mut st, &xy, &format!("ml_{i}_{n}"));
    }
    let (p4, b4) = (lp(4), |off, sd| batch(dm, &[0; 4], &seq(4, off), Bf, sd));
    let ok = |g: &[f32], w: &[f32], t| close(g, w, 8e-3, 0.999, t);
    let (p0, mut p1, p2) = (seq(16, 200), seq(24, 210), seq(16, 235));
    p1[19] = p1[18];
    for (pos, k, sd, tag) in [
        (p0, 6, 201, "cm"),
        (p1, 22, 205, "cm22"),
        (p2, 2, 207, "cm2"),
    ] {
        let (n, rs) = (pos.len(), (0..k).collect::<Vec<_>>());
        let bx = batch(dm, &vec![0; n], &pos, Bf, sd);
        let px = lo(&g_bf, &[(Rows, n as u64), (PEEK, 1)], &d_bf).unwrap();
        assert_eq!(step_entry(&px.steps[px.commit().start]), TWY_CM);
        run.replan(&px).unwrap();
        run.feed(&bx.0.each_ref().map(Tensor::view)).unwrap();
        run.submit(run.plan().forward()).unwrap();
        if k == 6 {
            let gp = to_f32(&run.read(run.plan().outputs[0].slot).unwrap());
            let wp = run_kept(&g_ref, &[], &mut st.clone(), 0, &bx.1).unwrap();
            ok(&gp, wp[0].floats().unwrap(), "peek");
        }
        run.bind(COMMIT, k as u32);
        run.submit(px.commit()).unwrap();
        run_kept(&g_ref, &[], &mut st, 0, &take(&bx.1, &rs)).unwrap();
        let nx = b4(pos[k - 1] + 1, sd + 1);
        run.replan(&p4).unwrap();
        rok(run.as_mut(), &g_ref, &mut st, &nx, tag);
    }
    let (so, po) = ([1, u32::MAX, 2, u32::MAX], [u32::MAX, 0, 0, 0]);
    let oor = batch(dm, &so, &po, Bf, 301);
    let wo = run_kept(&g_ref, &[], &mut st, 0, &take(&oor.1, &[0, 2])).unwrap();
    let oy = to_f32(&run.run(&oor.0.each_ref().map(Tensor::view)).unwrap()[0]);
    let wf = wo[0].floats().unwrap();
    ok(&oy[..512], &wf[..512], "oor0");
    ok(&oy[1024..1536], &wf[512..1024], "oor2");
    let (mut fg, mut fk) = (b4(210, 501), b4(214, 502));
    (fg.0[3], fg.1[3]) = pack(&[4, 4], Bf, &[0.05; 16]);
    rok(run.as_mut(), &g_ref, &mut st, &fg, "fb_g");
    let mut qk = vec![0.0; 8 * 128];
    (0..4).for_each(|r| (qk[r * 256 + r], qk[r * 256 + 128 + r]) = (2.0, 2.0));
    let ((q1, q2), (b1, b2)) = (pack(&[4, 2, 128], Bf, &qk), pack(&[4, 4], Bf, &[1.0; 16]));
    (fk.0[0], fk.0[1], fk.1[0], fk.1[1], fk.0[4], fk.1[4]) =
        (q1.clone(), q1, q2.clone(), q2, b1, b2);
    rok(run.as_mut(), &g_ref, &mut st, &fk, "fb_kk");
    rok(run.as_mut(), &g_ref, &mut st, &b4(218, 503), "fb_after");
    let mut hf = batch(dm, &[0; 32], &seq(32, 222), Bf, 504);
    let hg = |i| [-120.0, -0.05, -0.05, -0.05][i % 4] - 200.0 * f32::from(i == 21 || i == 69);
    (hf.0[3], hf.1[3]) = pack(&[32, 4], Bf, &(0..128usize).map(hg).collect::<Vec<_>>());
    run.replan(&lp(32)).unwrap();
    rok(run.as_mut(), &g_ref, &mut st, &hf, "hard_forget");
    let (q4d, f16d) = ([32u64, 16, 128, 128], [4, 2, 128, 24]);
    for (tag, d_u, dt, odt, d4, n, sd) in [
        ("f16_w24", &d_f16, Fh, Bf, f16d, 16usize, 401i64),
        ("mx_q4", &d_mx, Bf, F32, q4d, 16, 401),
        ("q4_s12", &d_bf, Bf, Bf, q4d, 12, -401),
        ("q4_s41", &d_bf, Bf, Bf, q4d, 41, -402),
    ] {
        let (gi, gr) = (dg(2, d4, dt, odt), ragged_delta(2, d4, 64));
        let xy = batch(d4.map(|x| x as usize), &vec![0; n], &seq(n, 0), dt, sd);
        let p = lo(&gi, &[(Rows, n as u64)], d_u).unwrap();
        assert_eq!(step_entry(&p.steps[0]), TWY);
        let mut r = open(p, &set).unwrap();
        rok(&mut *r, &gr, &mut Store::default(), &xy, tag);
    }
    // Vector-decay WY device parity across cutoff, commit, special decays.
    let mut gvr = ragged_delta(2, d4, 128);
    gvr.entries[0].inputs[3].ty.shape.0.push(HeadDim.into());
    gvr.nodes[3].ty.shape.0.push(HeadDim.into());
    let vdb = |n: usize, off: u32, sd: i64, f: Option<f32>| {
        let (mut xy, mut r) = (
            batch(dm, &vec![0; n], &seq(n, off), Bf, sd),
            Noise(sd as u64 + 77),
        );
        let gv: Vec<_> = (0..n * 512)
            .map(|_| f.unwrap_or(-0.02 - 2.0 * r.draw().abs()))
            .collect();
        (xy.0[3], xy.1[3]) = pack(&[n, 4, 128], Bf, &gv);
        xy
    };
    let (mut svd, mut rvd) = (
        Store::default(),
        open(lo(&gvd, &[(Rows, 16)], &d_bf).unwrap(), &set).unwrap(),
    );
    let vcases = [
        (3, 0, 601, None, "v3"),
        (4, 3, 602, None, "v4"),
        (4, 7, 603, Some(0.0), "v4_store_z"),
        (16, 11, 604, None, "v16"),
        (3, 27, 605, Some(f32::NEG_INFINITY), "vi3"),
        (4, 30, 606, Some(f32::NEG_INFINITY), "vi4"),
        (4, 34, 607, Some(-120.0), "vh4"),
        (4, 38, 608, Some(0.05), "vp4"),
    ];
    for (n, off, sd, f, tag) in vcases {
        let p = lo(&gvd, &[(Rows, n as u64)], &d_bf).unwrap();
        assert_eq!(step_entry(&p.steps[0]), TWY_VD);
        rvd.replan(&p).unwrap();
        let mut bx = vdb(n, off, sd, f);
        if tag == "v4_store_z" {
            // Stateful forward (store=1, beta=0) exercises row_save writeback.
            (bx.0[4], bx.1[4]) = pack(&[4, 4], Bf, &[0.0; 16]);
        }
        rok(rvd.as_mut(), &gvr, &mut svd, &bx, tag);
    }
    // Seed (16, -5.875) and test 4-row cancellation.
    let sp = |bx: &mut (T7, T7), i, sh: &[usize], pts: &[(usize, f32)]| {
        let mut v = vec![0.0f32; sh.iter().product()];
        for &(k, x) in pts {
            v[k] = x;
        }
        (bx.0[i], bx.1[i]) = pack(sh, Bf, &v);
    };
    let (mut sd, mut c4, mut u4) = (
        vdb(2, 0, 610, Some(0.0)),
        vdb(4, 2, 611, Some(0.0)),
        vdb(4, 1, 612, Some(0.0)),
    );
    sp(&mut sd, 0, &[2, 2, 128], &[(0, 1.0)]);
    sp(&mut sd, 1, &[2, 2, 128], &[(0, 1.0), (257, 1.0)]);
    sp(&mut sd, 2, &[2, 4, 128], &[(0, 16.0), (512, -5.875)]);
    (sd.0[4], sd.1[4]) = pack(&[2, 4], Bf, &[1.0; 8]);
    sp(&mut c4, 0, &[4, 2, 128], &[(0, 1.0), (1, 1.0)]);
    sp(&mut c4, 1, &[4, 2, 128], &[]);
    sp(&mut c4, 2, &[4, 4, 128], &[]);
    sp(&mut c4, 3, &[4, 4, 128], &[(0, -1.0)]);
    sp(&mut c4, 4, &[4, 4], &[]);
    // Four-row nonzero update CQ residual regression: S=(-16,0), k=(1,2^-9).
    let mut su = vdb(1, 0, 613, Some(0.0));
    sp(&mut su, 0, &[1, 2, 128], &[(0, 1.0)]);
    sp(&mut su, 1, &[1, 2, 128], &[(0, 1.0)]);
    sp(&mut su, 2, &[1, 4, 128], &[(0, -16.0)]);
    (su.0[4], su.1[4]) = pack(&[1, 4], Bf, &[1.0; 4]);
    sp(&mut u4, 0, &[4, 2, 128], &[(0, 1.0), (1, 1.0)]);
    sp(&mut u4, 1, &[4, 2, 128], &[(0, 1.0), (1, 2.0f32.powi(-9))]);
    sp(&mut u4, 2, &[4, 4, 128], &[]);
    sp(&mut u4, 4, &[4, 4], &[(0, 1.0)]);
    // Four-row CQ dot cancellation + 17-row cross-warp U-solve cancellation.
    let (mut cd, mut u17) = (vdb(4, 0, 614, Some(0.0)), vdb(17, 0, 615, Some(0.0)));
    let (c4q, c4k) = (
        [(0, 1.0), (1, 2.0f32.powi(-25)), (8, 1.0)],
        [(0, 1.0), (1, 1.0), (8, -1.0)],
    );
    sp(&mut cd, 0, &[4, 2, 128], &c4q);
    sp(&mut cd, 1, &[4, 2, 128], &c4k);
    sp(&mut cd, 2, &[4, 4, 128], &[(0, 67_108_864.0)]);
    sp(&mut cd, 4, &[4, 4], &[(0, 0.5)]);
    let uq = [(0, 1.0), (256, 1.0), (4096, 1.0)];
    let (uv, ur) = (
        [(0, 1.0), (512, 2.0), (8192, 2.03125)],
        [(0, 1.0), (4, 1.0), (64, 1.0)],
    );
    sp(&mut u17, 0, &[17, 2, 128], &uq);
    sp(&mut u17, 1, &[17, 2, 128], &uq);
    sp(&mut u17, 2, &[17, 4, 128], &uv);
    sp(&mut u17, 4, &[17, 4], &ur);
    let (pkv, bpk) = (
        lo(&gvd, &[(Rows, 8), (PEEK, 1)], &d_bf).unwrap(),
        vdb(8, 40, 608, None),
    );
    assert_eq!(step_entry(&pkv.steps[pkv.commit().start]), TWY_VD_CM);
    rvd.replan(&pkv).unwrap();
    rvd.feed(&bpk.0.each_ref().map(Tensor::view)).unwrap();
    rvd.submit(rvd.plan().forward()).unwrap();
    rvd.bind(COMMIT, 5u32);
    rvd.submit(pkv.commit()).unwrap();
    run_kept(&gvr, &[], &mut svd, 0, &take(&bpk.1, &[0, 1, 2, 3, 4])).unwrap();
    rvd.replan(&lo(&gvd, &[(Rows, 4)], &d_bf).unwrap()).unwrap();
    rok(rvd.as_mut(), &gvr, &mut svd, &vdb(4, 45, 609, None), "vcm");
    rvd.replan(&lo(&gvd, &[(Rows, 2)], &d_bf).unwrap()).unwrap();
    rok(rvd.as_mut(), &gvr, &mut svd, &sd, "v2_seed");
    rvd.replan(&lo(&gvd, &[(Rows, 4)], &d_bf).unwrap()).unwrap();
    rok(rvd.as_mut(), &gvr, &mut svd, &c4, "v4_cancel");
    rvd.replan(&lo(&gvd, &[(Rows, 1)], &d_bf).unwrap()).unwrap();
    rok(rvd.as_mut(), &gvr, &mut svd, &su, "v1_cq_seed");
    rvd.replan(&lo(&gvd, &[(Rows, 4)], &d_bf).unwrap()).unwrap();
    rok(rvd.as_mut(), &gvr, &mut svd, &u4, "v4_cq_update");
    rok(rvd.as_mut(), &gvr, &mut svd, &cd, "v4_cq_cancel");
    rvd.replan(&lo(&gvd, &[(Rows, 17)], &d_bf).unwrap())
        .unwrap();
    rok(rvd.as_mut(), &gvr, &mut svd, &u17, "v17_u_cancel");
}

#[test]
fn twy_vd_tree_verify() {
    let r = TREE_ROOT;
    let c8: Vec<u32> = (0..8).map(|i| if i == 0 { r } else { i - 1 }).collect();
    let s12: Vec<u32> = (0..12).map(|i| if i == 0 { r } else { 0 }).collect();
    let t16 = vec![r, 0, 1, 2, 0, 4, 4, 6, 0, 8, 9, 8, 11, 12, 11, 14];
    let f24: Vec<u32> = (0..24)
        .map(|i| if i % 6 == 0 { r } else { i - 1 })
        .collect();
    let t32: Vec<u32> = (0..32u32)
        .map(|i| if i == 0 { r } else { (i - 1) / 2 })
        .collect();
    for &(pa, leaf) in &[(&c8[..], 7), (&s12, 11), (&t16, 13), (&f24, 23), (&t32, 31)] {
        for (lo, sd) in [(-5.0f32, 100u64), (-40.0, 200)] {
            let (ma, mn) = verify_vd_tree(pa, leaf, lo, sd + pa.len() as u64);
            assert!(ma < 1e-5 && mn < 1e-5, "d={lo}: abs={ma} norm={mn}");
        }
    }
    verify_vd_special();
    for sc in [1.0f32, 16.0, 1024.0] {
        let (bf, fv, l1) = verify_vd_bf16(&[(1.0, -1.0, sc)]);
        assert!((fv - sc * (-1.0f32).exp()).abs() < 1e-4 && vd_bf16_close(bf, fv, l1));
        assert!((bf - fv).abs() / fv.abs() < VD_BF16_COND_TOL);
    }
    let (cg, cw, cl) = verify_vd_bf16(&[(1.0, -1.0, 16.0), (1.0, 0.0, -5.875)]);
    assert!(cg > 0.01 && cw > 0.01 && (cg - cw).abs() < 1e-4 && vd_bf16_close(cg, cw, cl));
    assert!((cg - cw).abs() / cw.abs() < 8e-3 && VD_BF16_COS_MIN > 0.99);
    let (ug, uw, ul) = verify_vd_bf16(&[(2.0f32.powi(-22), -80.0, 2.0f32.powi(126))]);
    assert!(ug == uw && uw > 3e-4 && vd_bf16_close(ug, uw, ul));
}
