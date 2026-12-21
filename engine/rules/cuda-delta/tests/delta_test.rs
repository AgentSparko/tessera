//! CUDA Gated DeltaNet and Mamba-2 SSM parity checks.
use tessera_attention as _;
use tessera_cuda_delta as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::DType::{Bf16 as Bf, F32, U32};
use tessera_graph::DimName::{self, Rows};
use tessera_graph::{Dim, DimExpr, Graph, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_kernels as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::module::bare_bounds;
use tessera_lower::*;
use tessera_rule_cases::testing::cuda::{step_entry, step_text};
use tessera_rule_cases::testing::{bits, diff_cos, gpu_runs, retyped, rows_times, to_f32, tuned};
use tessera_run::{Run, open};
use tessera_testkit::Noise;
use tessera_testkit::graphs::{SsmScan, ragged_delta, ssm_scan};
use tessera_trace::{EntryKind, Model, Port, Role};

const WY128_SMEM: usize = 99_872;
fn pack(d: [usize; 5], qkv: [Vec<f32>; 3], gb: [Vec<f32>; 2], sp: [Vec<u32>; 2]) -> [Tensor; 7] {
    let ([r, h, kh, dk, dv], [q, k, v], [g, b], [s, p]) = (d, qkv, gb, sp);
    [
        Tensor::f32(vec![r, kh, dk], q),
        Tensor::f32(vec![r, kh, dk], k),
        Tensor::f32(vec![r, h, dv], v),
        Tensor::f32(vec![r, h], g),
        Tensor::f32(vec![r, h], b),
        Tensor::u32(vec![r], s),
        Tensor::u32(vec![r], p),
    ]
}
fn delta_io(d: [usize; 5], sp: [&[u32]; 2], bf: bool, sd: u64) -> ([Tensor; 7], [Tensor; 7]) {
    let ([h, kh, dk, dv, hh], n, mut rng, f) = (d, sp[0].len(), Noise(sd), BF16_FORM);
    let mut mk = |sh: Vec<usize>, g: fn(f32) -> f32| {
        let xs: Vec<f32> = (0..sh.iter().product()).map(|_| g(rng.draw())).collect();
        let pk = bf.then(|| f.pack(&xs));
        let rt = Tensor::f32(sh.clone(), pk.as_ref().map_or(xs, |p| f.unpack_all(p)));
        let dt = pk.map_or_else(|| rt.clone(), |p| Tensor::from_bytes(sh, Bf, &p));
        (dt, rt)
    };
    let s3 = |a, b| [vec![n, a, b], vec![n, a, hh, b]][usize::from(hh > 1)].clone();
    let sb = [vec![n, h], vec![n, h, hh]][usize::from(hh > 1)].clone();
    let (q, qr) = mk(vec![n, kh, dk], if hh > 1 { |x| x } else { |x| x * 0.1 });
    let (k, kr) = mk(s3(kh, dk), |x| x * 0.1);
    let (v, vr) = mk(s3(h, dv), if hh > 1 { |x| x } else { |x| x * 0.2 });
    let (g, gr) = mk(vec![n, h], |x| -0.05 - 0.15 * x.abs());
    let (b, br) = mk(sb, |x| 0.05 + 0.1 * x.abs());
    let [ts, tp] = sp.map(|x| Tensor::u32(vec![n], x.into()));
    let di = [q, k, v, g, b, ts.clone(), tp.clone()];
    (di, [qr, kr, vr, gr, br, ts, tp])
}
type WyEnv<'a> = (&'a Graph, &'a Device, &'a Settings);
type WyIo<'a> = ([Tensor; 7], Option<&'a [Tensor; 7]>);
fn check_wy(env: WyEnv<'_>, io: WyIo<'_>, (max_err, label): (f32, &str)) {
    let ((g, dev_bf16, settings), (in_pf, in_dec)) = (env, io);
    let mut store = Store::default();
    let want = run_kept(g, &[], &mut store, 0, &in_pf).unwrap().remove(0);
    let plan = lower(g, 0, &[(Rows, in_pf[5].len() as u64)], dev_bf16).unwrap();
    assert_eq!(step_entry(&plan.steps[0]), "cuda_delta_wy128");
    let mut runner = open(plan, settings).unwrap();
    let chk = |r: &mut dyn Run, ins: &[Tensor; 7], want: &Tensor, tag: &str| {
        let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = r.run(&vs).unwrap().remove(0);
        let (gf, wf) = (got.floats().unwrap(), want.floats().unwrap());
        let off = diff_cos(gf, wf).0;
        let fin = gf.iter().all(|x| x.is_finite());
        assert!(fin && off < max_err, "{tag}: {off:.3e}");
    };
    chk(runner.as_mut(), &in_pf, &want, label);
    if let Some(dec) = in_dec {
        let want_dec = run_kept(g, &[], &mut store, 0, dec).unwrap().remove(0);
        let p_dec = lower(g, 0, &[(Rows, dec[5].len() as u64)], dev_bf16).unwrap();
        let ent = ["cuda_delta_dec128", "cuda_delta_one128"][usize::from(dec[5].len() == 1)];
        assert_eq!(step_entry(&p_dec.steps[0]), ent);
        runner.replan(&p_dec).unwrap();
        chk(runner.as_mut(), dec, &want_dec, &format!("{label} decode"));
    }
}
fn cuda_plat(arch: &str, dyn_kb: usize) -> Platform {
    let mut p = Platform::preset("cuda", arch).unwrap();
    p.limits.dynamic_group_bytes = dyn_kb * 1024;
    p
}
fn row_entry(g: &Graph, rows: u64, dev: &Device) -> String {
    step_entry(&lower(g, 0, &[(Rows, rows)], dev).unwrap().steps[0]).to_string()
}
#[test]
fn cuda_delta_launch_knobs() {
    let cu = include_str!("../src/delta.cu");
    assert!(knob_faults().is_empty() && bare_bounds(cu, Backend::Cuda) == 0);
    let sm90 = Device::guess(&Settings::default()).on(cuda_plat("sm_90", 99));
    let sm121 = Device::guess(&Settings::default()).on(cuda_plat("sm_121", 99));
    let g128 = ragged_delta(2, [4, 2, 128, 128], 256);
    let g64 = ragged_delta(2, [4, 2, 64, 64], 128);
    let src = |g, r, d: &Device| step_text(&lower(g, 0, &[(Rows, r)], d).unwrap().steps[0]);
    let base_src = src(&g128, 4, &sm90);
    "CDL_DEC_GROUPS 2,CDL_C128_GROUPS 3,CDL_C64_GROUPS 4,DWY_GROUPS 1"
        .split(',')
        .for_each(|d| assert!(base_src.contains(&format!("#define {d}\n"))));
    let dec_src = src(&g128, 4, &sm121);
    "CDL_DEC_GROUPS 3,CDL_C128_GROUPS 3,CDL_C64_GROUPS 6,DWY_GROUPS 1"
        .split(',')
        .for_each(|d| assert!(dec_src.contains(&format!("#define {d}\n"))));
    let chk = |g, r, kb, w| {
        let ovr = src(g, r, &tuned(&sm121, &[kb]));
        assert!(ovr.contains(&format!("#define {w}\n")) && ovr != src(g, r, &sm121));
    };
    chk(&g128, 4, "delta:cdl_dec_groups=2", "CDL_DEC_GROUPS 2");
    chk(&g128, 64, "delta:cdl_c128_groups=4", "CDL_C128_GROUPS 4");
    chk(&g64, 64, "delta:cdl_c64_groups=7", "CDL_C64_GROUPS 7");
    let gs = ssm_nem(2, 64);
    chk(&gs, 4, "delta:cdl_dec_groups=2", "CDL_DEC_GROUPS 2");
    let g2x = rows_times(ragged_delta(2, [4, 2, 128, 128], 128), 2);
    for (sc, hit) in [(4, true), (8, false)] {
        let d = tuned(&sm121, &[format!("delta:cdl_dec_groups=2,rows={sc}..{sc}")]);
        assert_eq!(src(&g2x, 4, &d).contains("#define CDL_DEC_GROUPS 2\n"), hit);
    }
    let bf16 = tuned(
        &sm121.with_compute(Compute::Bf16),
        &["fast_delta_rows:scalar_wy=0"],
    );
    let small = Device::guess(&Settings::default()).on(cuda_plat("sm_121", 48));
    let small = tuned(
        &small.with_compute(Compute::Bf16),
        &["fast_delta_rows:scalar_wy=0"],
    );
    assert_eq!(row_entry(&g128, 128, &small), "cuda_delta_128");
    for (sc, hit) in [(32, true), (64, false)] {
        let k = format!("cuda_delta_rows:wy_min_rows=100,rows={sc}..{sc}");
        let got = row_entry(&g2x, 32, &tuned(&bf16, &[k]));
        assert_eq!(got != "cuda_delta_wy128", hit);
    }
}
/// Live CUDA WY parity on crafted rows.
#[test]
fn cuda_delta_parity() {
    let Some(settings) = gpu_runs(Backend::Cuda) else {
        return;
    };
    let dev_bf16 = Device::guess(&settings).with_compute(Compute::Bf16);
    let lim = dev_bf16.platform.limits.dynamic_group_bytes;
    if dev_bf16.platform.bf16_tile().is_none() || lim < WY128_SMEM {
        return;
    }
    let g = ragged_delta(4, [4, 2, 128, 128], 256);
    let wy = |g, inp: [Tensor; 7], dec: Option<&[Tensor; 7]>, tol, name| {
        check_wy((g, &dev_bf16, &settings), (inp, dec), (tol, name))
    };
    let dpos = vec![200, 200, 201, 201];
    let in_dec = delta_io([4, 2, 128, 128, 1], [&[0, 1, 0, 1], &dpos], false, 99).0;
    let (un_rows, z, f) = (64usize, |n| vec![0.0f32; n], |n, v| vec![v; n]);
    let sp64 = || [vec![0; 64], (0..64).collect()];
    let s4 = [64, 4, 2, 128, 128];
    let wy4 = |qkv, gb, dec, t, nm| wy(&g, pack(s4, qkv, gb, sp64()), dec, t, nm);
    let (z32, z256, o256) = (z(32768), z(256), f(256, 1.0));
    let mut qk = z(un_rows * 256);
    (0..un_rows).for_each(|r| (qk[r * 256], qk[r * 256 + 128]) = (4.0, 4.0));
    let gb = [z256.clone(), o256.clone()];
    wy4([qk.clone(), qk, z32.clone()], gb, None, 1e-5, "un");
    let (mut qk, mut v_nz) = (z(un_rows * 256), z(un_rows * 512));
    for r in 0..un_rows {
        let d = r % 128;
        (qk[r * 256 + d], qk[r * 256 + 128 + d]) = (2.0, 2.0);
        (0..4).for_each(|h| v_nz[(r * 4 + h) * 128 + (d ^ 1)] = 0.25 * ((r & 3) as f32 + 1.0));
    }
    let gb = [f(256, -0.1), o256.clone()];
    wy4([qk.clone(), qk, v_nz], gb, Some(&in_dec), 1e-4, "nz");
    let (mut qk, mut dec_sw) = (z(un_rows * 256), z(256));
    for r in 0..un_rows {
        (qk[r * 256], qk[r * 256 + 128]) = (2.0, 2.0);
        dec_sw[r * 4..r * 4 + 4].fill([-5.5f32, 5.5, -5.5, 0.0][r / 16]);
    }
    let gb = [dec_sw, z256.clone()];
    wy4([qk.clone(), qk, z32], gb, Some(&in_dec), 1e-4, "sw");
    let (mut q_dr, mut k_dr, mut v_dr) = (z(un_rows * 256), z(un_rows * 256), z(un_rows * 512));
    for r in 0..un_rows {
        (k_dr[r * 256], k_dr[r * 256 + 128]) = (1.0, 1.0);
        if r == un_rows - 1 {
            (q_dr[r * 256], q_dr[r * 256 + 128]) = (1.0, 1.0);
        } else {
            let vv = [-1.0f32, 1.0, 1.0 / 256.0][r % 3];
            (0..4).for_each(|h| v_dr[(r * 4 + h) * 128] = vv);
        }
    }
    let mut qp = z(1024);
    (qp[0], qp[128]) = (1.0, 1.0);
    let (qkv, sp4) = ([qp, z(1024), z(2048)], [vec![0, 1, 2, 3], vec![64; 4]]);
    let dr_d = pack([4, 4, 2, 128, 128], qkv, [z(16), z(16)], sp4);
    wy4([q_dr, k_dr, v_dr], [z256, o256], Some(&dr_d), 1e-5, "drift");
    let h1 = |rows: usize, qkv, gb, p0: u32| {
        let sp = [vec![0; rows], (p0..p0 + rows as u32).collect()];
        pack([rows, 1, 1, 128, 128], qkv, gb, sp)
    };
    let h1_dec = |pos: u32| {
        let mut q = z(128);
        q[0] = 1.0;
        h1(1, [q, z(128), z(128)], [z(1), z(1)], pos)
    };
    let (ow_rows, g1) = (128usize, ragged_delta(1, [1, 1, 128, 128], 128));
    let wy1 = |r, qkv, gb, dec, tol, nm| wy(&g1, h1(r, qkv, gb, 0), dec, tol, nm);
    let in_ow_dec = h1_dec(ow_rows as u32);
    let ow = [(0.0f32, 1e-5, "overwrite"), (-1.0 / 16.0, 1e-4, "cross")];
    for (decay64, tol, name) in ow {
        let [mut q, mut k, mut v] = [(); 3].map(|_| z(ow_rows * 128));
        let [mut g_in, mut b] = [(); 2].map(|_| z(ow_rows));
        (k[0], v[0], b[0], k[64 * 128], b[64], g_in[64]) = (0.75, 43.5, 1.0, 1.0, 1.0, decay64);
        (q[64 * 128], q[65 * 128], q[127 * 128]) = (1.0, 1.0, 1.0);
        wy1(ow_rows, [q, k, v], [g_in, b], Some(&in_ow_dec), tol, name);
    }
    let (tb_rows, in_tb_dec) = (64usize, h1_dec(64));
    let [mut q_tb, mut k_tb, mut v_tb] = [(); 3].map(|_| z(tb_rows * 128));
    let mut r_tb = z(tb_rows);
    q_tb[63 * 128] = 1.0;
    for i in 0..63 {
        k_tb[i * 128] = 1.0;
        r_tb[i] = if i % 3 == 2 { 1.0 } else { 17.0 / 32.0 };
        v_tb[i * 128] = if i % 3 == 0 { 4.0 } else { 0.0 };
    }
    let gb = [z(64), r_tb];
    wy1(64, [q_tb, k_tb, v_tb], gb, Some(&in_tb_dec), 1e-5, "tb");
    let [mut q, mut k, mut v] = [(); 3].map(|_| z(tb_rows * 128));
    let [mut g_d2, mut b_d2] = [(); 2].map(|_| z(tb_rows));
    (k[0], k[128], v[0], b_d2[0], b_d2[1]) = (1.0, 1.0, 40.0, 1.0, 1.0);
    (g_d2[1], q[63 * 128]) = (-1.0 / 16.0, 1.0);
    wy1(64, [q, k, v], [g_d2, b_d2], Some(&in_tb_dec), 1e-4, "dec");
}
fn ssm_nem(seqs: u64, rows: u64) -> Graph {
    let [context, heads, groups, state_dim, head_dim] = [0, 64, 8, 128, 64];
    let max_rows = Some(rows);
    ssm_scan(&SsmScan {
        seqs,
        context,
        max_rows,
        heads,
        groups,
        state_dim,
        head_dim,
    })
}
/// One-row delta and SSM entries match dec128 bit-for-bit.
#[test]
fn cuda_delta_one_exact() {
    let Some(settings) = gpu_runs(Backend::Cuda) else {
        return;
    };
    let dev = Device::guess(&settings);
    let chk = |g: Graph, dims, ssm: bool, tag| {
        let d0 = tuned(&dev, &[format!("cuda_{tag}_rows:one_row=0")]);
        let plans = [dev.clone(), d0].map(|d| lower(&g, 0, &[(Rows, 1)], &d).unwrap());
        let ents = plans.each_ref().map(|p| step_entry(&p.steps[0]));
        let want = ["one128", "dec128"].map(|e| format!("cuda_{tag}_{e}"));
        assert_eq!(ents, want);
        let mut runners = plans.map(|p| open(p, &settings).unwrap());
        let seq = [(0, 0), (0, 1), (2, 0), (0, 2), (2, 1), (0, 0)];
        for (i, &(slot, pos)) in seq.iter().enumerate() {
            let [h, kh, dk, dv] = dims;
            let mut ins = delta_io([h, kh, dk, dv, 1], [&[slot], &[pos]], false, 300 + i as u64).0;
            if ssm {
                ins.swap(0, 2);
            }
            let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
            let [a, b] = runners.each_mut().map(|r| r.run(&vs).unwrap().remove(0));
            let (af, bf) = (a.floats().unwrap(), b.floats().unwrap());
            assert_eq!(bits(af), bits(bf), "{tag} {i}");
        }
    };
    let gd = ragged_delta(4, [4, 2, 128, 128], 256);
    chk(gd, [4, 2, 128, 128], false, "delta");
    chk(ssm_nem(4, 256), [64, 8, 128, 64], true, "ssm");
    let (f, gbf) = (BF16_FORM, retyped(ssm_nem(4, 128), Bf, Bf));
    let dbf = dev.pinned(Pins::all(f).activations(f).outputs(f));
    let pk = lower(&gbf, 0, &[(Rows, 1), (PEEK, 1)], &dbf).unwrap();
    let st = |i: usize| pk.steps[i].kernel.launches(&pk.steps[i])[0].args[16].clone();
    assert!(matches!(st(0), Arg::Value(b) if b.as_slice() == 126u32.to_ne_bytes()));
    assert!(matches!(st(pk.commit().start), Arg::Value(b) if b.as_slice() == 127u32.to_ne_bytes()));
}
fn hh_graph_bounded(s: u64, d: [u64; 4], hh: u32, max_rows: u64) -> Graph {
    use DimName::{HeadDim as Dk, Heads as H, Hidden as Dv, KvHeads as Kh, Seqs as S};
    let mut ds = vec![Dim::bounded(Rows, max_rows), Dim::fixed(S, s)];
    for (n, v) in [H, Kh, Dk, Dv].into_iter().zip(d) {
        ds.push(Dim::fixed(n, v));
    }
    let (m, hd) = (Model::new(ds), DimExpr::from(u64::from(hh)));
    let [r, he, ke, de, ve] = [Rows, H, Kh, Dk, Dv].map(DimExpr::from);
    let pt = |role, ty| Port { role, ty };
    let tk = |sh| pt(Role::Tokens, TensorType::new(sh, F32));
    let u = |role| pt(role, TensorType::new([Rows], U32));
    let p0 = tk(vec![r.clone(), ke.clone(), de.clone()]);
    let p1 = tk(vec![r.clone(), ke, hd.clone(), de]);
    let p2 = tk(vec![r.clone(), he.clone(), hd.clone(), ve]);
    let (p3, p4) = (tk(vec![r.clone(), he.clone()]), tk(vec![r, he, hd]));
    let ps = [p0, p1, p2, p3, p4, u(Role::Slots), u(Role::Positions)];
    let [q, k, v, g, b, sl, po] = m.entry(EntryKind::Step, ps);
    let st = m.kept(TensorType::new([S, H, Dk, Dv], F32));
    let sc = (d[2] as f32).sqrt().recip();
    let out = m.delta_householder_rows(sc, hh, &st, [&q, &k, &v], [&g, &b], [&sl, &po]);
    m.finish([(Role::Logits, &out)])
}
fn hh_graph(s: u64, d: [u64; 4], hh: u32) -> Graph {
    hh_graph_bounded(s, d, hh, 4096)
}
#[test]
fn rocm_hh_parity() {
    let cu = include_str!("../src/delta_hh.cu");
    assert!(knob_faults().is_empty() && bare_bounds(cu, Backend::Rocm) == 0);
    let rd = Device::guess(&Settings::default()).on(Platform::preset("rocm", "gfx1151").unwrap());
    let (g0, f) = (hh_graph(2, [24, 8, 128, 64], 3), BF16_FORM);
    let altk = ["rocm_delta_hh:dec_v4=0", "rocm_delta_hh:chunk_v4=1"];
    let (da, bp) = (tuned(&rd, &altk), Pins::all(f).activations(f).outputs(f));
    let e = |g, r, d, w| assert_eq!(row_entry(g, r, d), format!("rocm_delta_hh_{w}"));
    let _ = [(1, "one128_v4"), (16, "dec128_v4"), (2048, "128_v2")].map(|(r, w)| e(&g0, r, &rd, w));
    let _ = [(1, "one128_v2"), (16, "dec128_v2"), (132, "128_v4")].map(|(r, w)| e(&g0, r, &da, w));
    let (gb, db) = (retyped(g0.clone(), Bf, Bf), rd.clone().pinned(bp.clone()));
    e(&gb, 1, &db, "one128_v4_bf16");
    e(&hh_graph(2, [4, 2, 64, 32], 2), 8, &rd, "64");
    let lw = |g: &Graph, d: &Device| lower(g, 0, &[(Rows, 1)], d).unwrap();
    let p1 = lw(&g0, &tuned(&rd, &["rocm_delta_hh:waves_per_eu=4"]));
    let ok = matches!(p1.steps[0].kernel.source(), Source::Fixed { text, .. } if text[Backend::Rocm].starts_with("#define ROCM_CDH_WAVES 4\n"));
    assert!(ok && lw(&g0, &rd).steps[0].kernel.load_key() != p1.steps[0].kernel.load_key());
    assert!(lw(&ragged_delta(2, [4, 2, 128, 64], 64), &rd).steps[0].rule != "rocm_delta_hh");
    assert!(lw(&hh_graph(2, [4, 2, 128, 64], 1 << 24), &rd).steps[0].rule != "rocm_delta_hh");
    if let Some(s) = gpu_runs(Backend::Rocm) {
        let (base, p132) = (Device::guess(&s), Vec::from_iter(0..132u32));
        let s16 = [0, 0, 0, 1, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 0, 1];
        let p16 = [u32::MAX, u32::MAX, 0, 0, 1, 1, 0, 1, 2, 2, 3, 3, 2, 2, 4, 4];
        let (s64, p64): (Vec<_>, Vec<_>) = (0..64).map(|i| (i % 3, 5 + i / 3)).unzip();
        let c0 = [(3, 128, 0u8), (3, 128, 1), (3, 128, 2)];
        for (hh, dk, m) in c0.into_iter().chain([(2, 128, 3), (2, 64, 0), (2, 64, 1)]) {
            let (b, gr) = ((m & 1) as usize, hh_graph(3, [6, 2, dk, dk / 2], hh));
            let g = [gr.clone(), retyped(gr.clone(), Bf, Bf)][b].clone();
            let d0 = [base.clone(), base.clone().pinned(bp.clone())][b].clone();
            let dev = [d0.clone(), tuned(&d0, &altk)][(m >> 1) as usize].clone();
            let (mut st, tol, mc) = (Store::default(), [1e-4, 5e-3][b], [0.999999, 0.999][b]);
            let dm = [6, 2, dk as usize, (dk / 2) as usize, hh as usize];
            let mut run = open(lower(&g, 0, &[(Rows, 132)], &dev).unwrap(), &s).unwrap();
            let eq = |g: &Tensor, w: &Tensor| {
                let (d, c) = diff_cos(&to_f32(g), w.floats().unwrap());
                assert!(d < tol && c >= mc, "{hh} {dk} {b}: {d:.3e} {c:.6}");
            };
            let chk = |r: &mut dyn Run, st: &mut Store, sp: [&[u32]; 2], sd: u64| {
                let p = lower(&g, 0, &[(Rows, sp[0].len() as u64)], &dev).unwrap();
                assert_eq!(p.steps[0].rule, "rocm_delta_hh");
                r.replan(&p).unwrap();
                let (di, ri) = delta_io(dm, sp, b != 0, sd);
                let got = r.run(&di.each_ref().map(Tensor::view)).unwrap().remove(0);
                eq(&got, &run_kept(&gr, &[], st, 0, &ri).unwrap().remove(0));
            };
            let _ = [0u32, 1].map(|p| chk(run.as_mut(), &mut st, [&[0], &[p]], 700 + p as u64));
            chk(run.as_mut(), &mut st, [&s16, &p16], 702);
            chk(run.as_mut(), &mut st, [&s64, &p64], 703);
            chk(run.as_mut(), &mut st, [&[0; 132], &p132], 704);
            let pk = lower(&g, 0, &[(Rows, 4), (PEEK, 1)], &dev).unwrap();
            assert_eq!((pk.steps[0].rule, pk.promotes), ("rocm_delta_hh", 0));
            run.replan(&pk).unwrap();
            let (di, hd) = delta_io(dm, [&[0; 4], &[132, 133, 134, 135]], b != 0, 900);
            let pw = run_kept(&gr, &[], &mut st.clone(), 0, &hd).unwrap();
            let vs = di.each_ref().map(Tensor::view);
            for c in [0u32, 2] {
                run.bind(COMMIT, c);
                eq(&run.run(&vs).unwrap()[0], &pw[0]);
            }
            let hd = hd.map(|t| {
                let mut sh = t.shape.clone();
                sh[0] = 2;
                Tensor::from_bytes(sh, t.dtype(), &t.bytes()[..t.bytes().len() / 2])
            });
            run_kept(&gr, &[], &mut st, 0, &hd).unwrap();
            chk(run.as_mut(), &mut st, [&[0], &[134]], 901);
        }
    }
}

fn hh_sparse_input(
    n: usize,
    start: u32,
    q_split: usize,
    writes: &[(usize, f32, f32)],
    k_ovr: &[(usize, &[f32])],
    q_tail: &[f32],
    g_ovr: &[(usize, f32)],
) -> [Tensor; 7] {
    let mut q = vec![0.; n * 2 * 128];
    let mut k = vec![0.; n * 2 * 3 * 128];
    let mut v = vec![0.; n * 4 * 3 * 64];
    let mut g = vec![0.; n * 4];
    let mut rate = vec![0.; n * 4 * 3];
    for (i, row) in q.as_chunks_mut::<256>().0.iter_mut().enumerate() {
        if start == 0 && i < q_split {
            (row[1], row[129]) = (1., 1.);
        } else {
            row[..q_tail.len()].copy_from_slice(q_tail);
            row[128..128 + q_tail.len()].copy_from_slice(q_tail);
        }
    }
    for row in k.as_chunks_mut::<128>().0 {
        row[0] = 1.;
    }
    if start == 0 {
        for &(i, ks) in k_ovr {
            for kh in 0..2 {
                let row = &mut k[((i * 2 + kh) * 3) * 128..][..128];
                row[0] = 0.;
                row[..ks.len()].copy_from_slice(ks);
            }
        }
        for &(i, dv) in g_ovr {
            g[i * 4..][..4].fill(dv);
        }
        for &(i, val, r) in writes {
            for h in 0..4 {
                let j = (i * 4 + h) * 3;
                rate[j] = r;
                v[j * 64..][..64].fill(val);
            }
        }
    }
    let bf = |shape, xs: &[f32]| Tensor::from_bytes(shape, Bf, &BF16_FORM.pack(xs));
    [
        bf(vec![n, 2, 128], &q),
        bf(vec![n, 2, 3, 128], &k),
        bf(vec![n, 4, 3, 64], &v),
        bf(vec![n, 4], &g),
        bf(vec![n, 4, 3], &rate),
        Tensor::u32(vec![n], vec![0; n]),
        Tensor::u32(vec![n], (start..start + n as u32).collect()),
    ]
}

fn hh_range_input(n: usize, start: u32) -> [Tensor; 7] {
    // Huge-scale chunks fall back before chunk 2 cancels RHS.
    let ws = [
        (0, -0.75 * 2_f32.powi(63), 1.0),
        (21, 0.75 * 2_f32.powi(64), 1.0),
        (42, 0.0, 1.0),
        (43, 1.0, 1.0),
    ];
    hh_sparse_input(n, start, 43, &ws, &[], &[1.0], &[])
}

fn hh_drift_input(n: usize, start: u32, h: usize, kh: usize, read_only: bool) -> [Tensor; 7] {
    let mut q = vec![0.; n * kh * 128];
    let mut k = vec![0.; n * kh * 3 * 128];
    let mut v = vec![0.; n * h * 3 * 64];
    let rate = vec![if read_only { 0. } else { 1. }; n * h * 3];
    for row in q.as_chunks_mut::<128>().0 {
        row[0] = 1.;
    }
    for row in k.as_chunks_mut::<128>().0 {
        row[0] = 1.;
    }
    if !read_only {
        let vals = [1.0f32, -1.0, 3.0 / 1024.0];
        for i in 0..n {
            for head in 0..h {
                for (step, &val) in vals.iter().enumerate() {
                    let j = (i * h + head) * 3 + step;
                    v[j * 64..][..64].fill(val);
                }
            }
        }
    }
    let bf = |shape, xs: &[f32]| Tensor::from_bytes(shape, Bf, &BF16_FORM.pack(xs));
    [
        bf(vec![n, kh, 128], &q),
        bf(vec![n, kh, 3, 128], &k),
        bf(vec![n, h, 3, 64], &v),
        bf(vec![n, h], &vec![0.; n * h]),
        bf(vec![n, h, 3], &rate),
        Tensor::u32(vec![n], vec![0; n]),
        Tensor::u32(vec![n], (start..start + n as u32).collect()),
    ]
}

#[test]
fn cuda_hh_wy_prefill() {
    let g = hh_graph(2, [4, 2, 128, 64], 3);
    let dev = Device::guess(&Settings::default())
        .on(cuda_plat("sm_121", 99))
        .with_compute(Compute::Bf16);
    let (scan, prep) = ("cuda_delta_hh_wy_scan", "cuda_delta_hh_wy_prep");
    let (wy, wy8, old) = (
        "cuda_delta_hh_wy_v16",
        "cuda_delta_hh_wy_v8",
        "cuda_delta_hh_128",
    );
    for src in [
        include_str!("../src/delta_hh_wy.cu"),
        include_str!("../src/delta_hh_wy_prep.cuh"),
        include_str!("../src/delta_hh_wy_v8.cuh"),
    ] {
        assert_eq!(bare_bounds(src, Backend::Cuda), 0);
    }
    let ents = |gr: &Graph, r: u64, d: &Device| {
        lower(gr, 0, &[(Rows, r)], d)
            .unwrap()
            .steps
            .iter()
            .map(step_entry)
            .collect::<Vec<_>>()
    };
    assert_eq!(ents(&g, 256, &dev), vec![scan, prep, wy]);
    assert_ne!(ents(&g, 256, &dev)[2], "cuda_delta_hh_wy");
    assert_eq!(row_entry(&g, 224, &dev), old);
    assert_eq!(
        row_entry(&g, 256, &dev.clone().with_compute(Compute::Exact)),
        old
    );
    assert_eq!(
        row_entry(&g, 256, &dev.clone().on(cuda_plat("sm_75", 64))),
        old
    );
    // TP=1 uses v16 and TP=2 single-seq uses v8.
    let (g_tp1, g_tp2) = (
        hh_graph(1, [24, 24, 128, 64], 3),
        hh_graph(1, [12, 12, 128, 64], 3),
    );
    let g_tp2_m = hh_graph(16, [12, 12, 128, 64], 3);
    assert_eq!(ents(&g_tp1, 256, &dev), vec![scan, prep, wy]);
    assert_eq!(ents(&g_tp2, 256, &dev), vec![scan, prep, wy8]);
    assert_eq!(ents(&g_tp2_m, 256, &dev), vec![scan, prep, wy]);
    assert_eq!(
        ents(
            &g_tp1,
            256,
            &tuned(&dev, &["cuda_delta_hh_wy:rec_v_tile=1"])
        ),
        vec![scan, prep, wy8]
    );
    assert_eq!(
        ents(
            &g_tp2,
            256,
            &tuned(&dev, &["cuda_delta_hh_wy:rec_v_tile=2"])
        ),
        vec![scan, prep, wy]
    );
    let lp256 = |gr: &Graph, dv: &Device| lower(gr, 0, &[(Rows, 256)], dv).unwrap();
    let p_g1 = lp256(&g, &tuned(&dev, &["cuda_delta_hh_wy:groups=1"]));
    assert!(step_text(&p_g1.steps[2]).contains("#define CDH_WY_GROUPS 1\n"));
    let p_g2 = lp256(&g, &dev);
    for legacy in ["cuda_delta_hh_wy:groups=3", "cuda_delta_hh_wy:groups=4"] {
        let p_leg = lp256(&g, &tuned(&dev, &[legacy]));
        assert!(step_text(&p_leg.steps[2]).contains("#define CDH_WY_GROUPS 2\n"));
        assert_eq!(
            p_leg.steps[2].kernel.load_key(),
            p_g2.steps[2].kernel.load_key()
        );
    }
    // Check load ops, form-aware bytes, width-free prep, and tile traffic.
    let (l_scan, l_prep, l_rec16) = (
        p_g2.steps[0].kernel.load(0).unwrap(),
        p_g2.steps[1].kernel.load(0).unwrap(),
        p_g2.steps[2].kernel.load(0).unwrap(),
    );
    assert!(l_scan.trip.loads > 0.0 && l_scan.reads.len() == 2);
    assert!(l_prep.trip.bf16_flops > 0.0 && l_prep.loaded() > 0.0 && l_prep.reads.len() == 5);
    assert!(l_rec16.trip.bf16_flops > 0.0 && l_rec16.loaded() > 0.0 && l_rec16.reads.len() == 8);
    let g_w128 = hh_graph(2, [4, 2, 128, 128], 3);
    let p_w128 = lp256(&g_w128, &dev);
    assert_eq!(p_g2.steps[1].kernel.work(0), p_w128.steps[1].kernel.work(0));
    assert_eq!(p_g2.steps[1].kernel.load(0), p_w128.steps[1].kernel.load(0));
    let p_v8 = lp256(&g, &tuned(&dev, &["cuda_delta_hh_wy:rec_v_tile=1"]));
    let l_rec8 = p_v8.steps[2].kernel.load(0).unwrap();
    assert_eq!(l_rec8.reads, l_rec16.reads);
    assert!(l_rec8.loaded() > l_rec16.loaded());
    let bp = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let p_bf16 = lp256(&retyped(g.clone(), Bf, Bf), &dev.clone().pinned(bp.clone()));
    let (l_prep_bf, l_rec_bf) = (
        p_bf16.steps[1].kernel.load(0).unwrap(),
        p_bf16.steps[2].kernel.load(0).unwrap(),
    );
    assert!(l_prep_bf.reads[0] < l_prep.reads[0] && l_rec_bf.reads[2] < l_rec16.reads[2]);
    // Synthetic extreme boundary checks avoid integer overflow during lowering.
    let g_big = hh_graph_bounded(1, [4096, 4096, 128, 1 << 20], 16, 1 << 20);
    let p_big = lower(
        &g_big,
        0,
        &[(Rows, 1 << 20)],
        &dev.clone().without("delta_rows").without("cpu_delta_rows"),
    )
    .unwrap();
    assert_eq!(step_entry(&p_big.steps[2]), wy);
    assert!(p_big.steps.iter().all(|s| {
        s.kernel.work(0).is_finite()
            && s.kernel
                .load(0)
                .is_some_and(|l| l.written.is_finite() && l.loaded().is_finite())
    }));
    let g_max = hh_graph_bounded(1, [16, 16, 128, 1024], 16, 1 << 20);
    let p_max = lower(&g_max, 0, &[(Rows, 1 << 20)], &dev).unwrap();
    assert_eq!(step_entry(&p_max.steps[2]), wy8);
    assert!(p_max.steps.iter().all(|s| s.kernel.work(0).is_finite()));
    let g_over_rows = hh_graph_bounded(1, [4, 2, 128, 64], 3, (u32::MAX as u64) - 31);
    assert_eq!(row_entry(&g_over_rows, (u32::MAX as u64) - 31, &dev), old);
    let g_over_w = hh_graph_bounded(1, [4, 2, 128, (u32::MAX as u64) - 15], 3, 256);
    assert_eq!(row_entry(&g_over_w, 256, &dev), old);
    let g_over_y = hh_graph_bounded(2, [32_768, 32_768, 128, 8], 3, 256);
    assert_eq!(row_entry(&g_over_y, 256, &dev), old);

    let range = hh_range_input(256, 0);
    let v = to_f32(&range[2]);
    // Extreme-scale values trigger fallback before clean resumption.
    assert!(v[0].abs() <= 2_f32.powi(64));
    assert!((v[21 * 4 * 3 * 64] - v[0]).abs() > 2_f32.powi(64));
    let off = ["cuda_delta_hh_wy:enabled=0"];
    let disabled = tuned(&dev, &off);
    assert_eq!(row_entry(&g, 256, &disabled), old);
    let short = hh_graph(16, [24, 8, 128, 64], 3);
    for n in [1, 4, 12, 16, 48, 56, 64, 192, 224] {
        let plan = |d| lower(&short, 0, &[(Rows, n)], d).unwrap();
        let (a, b) = (plan(&dev), plan(&disabled));
        let (x, y) = (&a.steps[0], &b.steps[0]);
        assert_ne!(step_entry(x), scan);
        assert_eq!(step_entry(x), step_entry(y));
        assert_eq!(step_text(x), step_text(y));
        assert_eq!(x.kernel.load_key(), y.kernel.load_key());
    }
    let dynamic = lower_upto(&g, 0, Wants::ALL, &[(Rows, 256)], &[Rows], &dev).unwrap();
    assert_eq!(step_entry(&dynamic.steps[0]), old);

    let Some(settings) = gpu_runs(Backend::Cuda) else {
        return;
    };
    let d = Device::guess(&settings).with_compute(Compute::Bf16);
    if d.platform.bf16_tile().is_none() {
        return;
    }
    let ov_pos: Vec<u32> = (0..256).map(|i| i & 1).collect();
    let dup_pos: Vec<u32> = (0..256).map(|i| if i == 42 { 41 } else { i }).collect();
    let rst_pos: Vec<u32> = (0..256)
        .map(|i| if i < 100 { i } else { i - 100 })
        .collect();
    for bf in [false, true] {
        let (graph, device) = if bf {
            (retyped(g.clone(), Bf, Bf), d.clone().pinned(bp.clone()))
        } else {
            (g.clone(), d.clone())
        };
        let plan = |r, dev: &Device| lower(&graph, 0, &[(Rows, r)], dev).unwrap();
        let pf = plan(257, &device);
        assert_eq!(
            pf.steps.iter().map(step_entry).collect::<Vec<_>>(),
            vec![scan, prep, wy]
        );
        let mut fast = open(pf, &settings).unwrap();
        let reference = tuned(&device, &off);
        let mut base = open(plan(257, &reference), &settings).unwrap();
        let mut compare = |n, input: &[Tensor; 7]| {
            let views = input.each_ref().map(Tensor::view);
            let run = |r: &mut dyn Run, dev: &Device| {
                r.replan(&plan(n, dev)).unwrap();
                to_f32(&r.run(&views).unwrap().remove(0))
            };
            (run(base.as_mut(), &reference), run(fast.as_mut(), &device))
        };
        let mut check = |s: &[u32], p: &[u32], seed| {
            let (di, _) = delta_io([4, 2, 128, 64, 3], [s, p], bf, seed);
            let (a, b) = compare(s.len() as u64, &di);
            let (err, cos) = diff_cos(&a, &b);
            eprintln!("bf16={bf} rows={} max_abs={err:.8} cos={cos:.8}", s.len());
            assert!(b.iter().all(|x| x.is_finite()) && err < 0.005 && cos > 0.999);
        };
        check(&[0; 257], &(0..257).collect::<Vec<_>>(), 701);
        let (slots, pos): (Vec<_>, Vec<_>) = (0..259)
            .map(|i| (i % 2, if i % 2 == 0 { 257 + i / 2 } else { i / 2 }))
            .unzip();
        check(&slots, &pos, 702);
        check(&[0], &[387], 703);
        check(&[0; 256], &ov_pos, 704);
        check(&[0; 256], &dup_pos, 705);
        check(&[0; 256], &rst_pos, 706);
        if bf {
            // Check RHS overflow, cancellation, WY resume, Cq precision, and decode.
            let sp = |split,
                      ws: &[(usize, f32, f32)],
                      ko: &[(usize, &[f32])],
                      qt: &[f32],
                      go: &[(usize, f32)]| {
                hh_sparse_input(256, 0, split, ws, ko, qt, go)
            };
            let (k_tilt, k_unit): (&[f32], &[f32]) = (&[1.0, 0.125], &[0.5, 0.5, 0.5, 0.5]);
            let sp30 =
                |ws: &[(usize, f32, f32)], ko: &[(usize, &[f32])]| sp(30, ws, ko, &[1.0], &[]);
            let mut hilos: Vec<_> = [
                (0.0, 1.0, 1.0, &[][..]),
                (0.0, 3.0, 1.0, &[]),
                (0.0, 42.0, 1.0, &[]),
                (16_384.0, 1.0, 1.0, &[]),
                (16_384.0, 3.0, 1.0, &[]),
                (16_384.0, 42.0, 1.0, &[]),
                (16_384.0, -16_256.0, 0.5, &[]),
                (34_048.0, -55_808.0, 0.378_906_25, &[]),
                (96_256.0, -62_720.0, 0.605_468_75, &[]),
                (34_048.0, -55_808.0, 0.378_906_25, &[(30, k_tilt)]),
                (96_256.0, -62_720.0, 0.605_468_75, &[(30, k_tilt)]),
                (8_256.0, -32_000.0, 117.0 / 256.0, &[(30, k_unit)]),
                (-13_312.0, 47_872.0, 125.0 / 256.0, &[(30, k_unit)]),
            ]
            .into_iter()
            .map(|(a, b, r, ko)| sp30(&[(0, 1_056_768.0, 0.625), (29, a, 1.0), (30, b, r)], ko))
            .collect();
            // Shifted boundary, 3-term U_dec/S0 carry, and FP32 RHS/dot/Cq guards.
            for (v0, v29, r29, v30, r30) in [
                (2_f32.powi(26), 0.0, 1.0, 1.0, 1.0),
                (-1_048_576.0, 37_888.0, 0.496_093_75, 27_264.0, 0.949_218_75),
                (33_554_432.0, 96_256.0, 1.0, -62_720.0, 155.0 / 256.0),
                (67_108_864.0, 34_048.0, 1.0, -55_808.0, 97.0 / 256.0),
            ] {
                hilos.push(sp30(&[(0, v0, 1.0), (29, v29, r29), (30, v30, r30)], &[]));
            }
            for (v0, v20, v29, v30) in [
                (-4.0, 1_056_768.0, 16_384.0, 1.0),
                (-1.0 / 128.0, 2_064.0, 32.0, 1.0 / 512.0),
            ] {
                let ws = [
                    (0, v0, 1.0),
                    (20, v20, 0.625),
                    (29, v29, 1.0),
                    (30, v30, 1.0),
                ];
                hilos.push(sp30(&ws, &[]));
            }
            let (q_cq, k_cq): (&[f32], &[f32]) =
                (&[1.0, 0.0, 3.0 / 1024.0], &[0.5, 0.0, 0.5, 0.5, 0.5]);
            let cq_ws = [(29, 64.0, 1.0), (30, -1.0 / 32.0, 1.0)];
            let cq_qk = sp(30, &cq_ws, &[(29, k_cq)], q_cq, &[]);
            let cq_dec = hh_sparse_input(1, 256, 0, &[], &[], q_cq, &[]);
            let cqg_ws = [(29, 128.0, 1.0), (30, 0.0625, 1.0)];
            hilos.push(sp(30, &cqg_ws, &[], &[1.0], &[(30, -0.25)]));
            let rws = [
                (0, -0.75 * 2_f32.powi(63), 1.0),
                (21, 0.75 * 2_f32.powi(64), 1.0),
                (41, 0.0, 1.0),
                (42, 1.0, 1.0),
            ];
            let mut go: Vec<_> = (21..=39).map(|r| (r, -64.0_f32)).collect();
            go.push((40, -1.0 / 16384.0));
            let decays: Vec<_> = [(2048.0_f32, -0.5_f32), (1984.0, -0.5), (512.0, -7.0 / 64.0)]
                .into_iter()
                .map(|(a, v41)| {
                    let ws = [(39, -a, 1.0), (40, a, 0.5), (41, v41, 0.0625)];
                    sp(40, &ws, &[], &[1.0], &go)
                })
                .collect();
            let resumed = sp(42, &rws, &[], &[1.0], &[]);
            let dec_zero = hh_range_input(1, 256);
            let drift_pf = hh_drift_input(256, 0, 4, 2, false);
            let drift_dec = hh_drift_input(1, 256, 4, 2, true);
            for (tile_knob, want_rec) in [
                ("cuda_delta_hh_wy:rec_v_tile=2", wy),
                ("cuda_delta_hh_wy:rec_v_tile=1", wy8),
            ] {
                let dt = tuned(&device, &[tile_knob]);
                let p_t = plan(256, &dt);
                assert_eq!(step_entry(&p_t.steps[2]), want_rec);
                let run_pair = |rt: &mut dyn Run, rb: &mut dyn Run, n: u64, inp: &[Tensor; 7]| {
                    let vs = inp.each_ref().map(Tensor::view);
                    rt.replan(&plan(n, &dt)).unwrap();
                    rb.replan(&plan(n, &reference)).unwrap();
                    (
                        to_f32(&rt.run(&vs).unwrap().remove(0)),
                        to_f32(&rb.run(&vs).unwrap().remove(0)),
                    )
                };
                for (split, pref, dec) in [
                    (43usize, &range, &dec_zero),
                    (42, &resumed, &dec_zero),
                    (30, &cq_qk, &cq_dec),
                ]
                .into_iter()
                .chain(hilos.iter().map(|h| (30, h, &dec_zero)))
                .chain(decays.iter().map(|d| (40, d, &dec_zero)))
                {
                    let mut rt = open(p_t.clone(), &settings).unwrap();
                    let mut rb = open(plan(256, &reference), &settings).unwrap();
                    for (n, inp) in [(256u64, pref), (1, dec)] {
                        let (got, expected) = run_pair(rt.as_mut(), rb.as_mut(), n, inp);
                        assert_eq!(got, expected);
                        let tail = if n == 256 {
                            assert!(got[..split * 4 * 64].iter().all(|&x| x == 0.));
                            &got[split * 4 * 64..]
                        } else {
                            &got[..]
                        };
                        assert!(tail.iter().all(|&x| x.is_finite() && x > 0.));
                    }
                }
                // Adversarial U-residual cancellation check plus decode on both tiles.
                let mut rt = open(p_t, &settings).unwrap();
                let mut rb = open(plan(256, &reference), &settings).unwrap();
                for (n, inp, tag) in [(256u64, &drift_pf, "pf"), (1, &drift_dec, "dec")] {
                    let (got, expected) = run_pair(rt.as_mut(), rb.as_mut(), n, inp);
                    let (err, cos) = diff_cos(&expected, &got);
                    assert!(
                        got.iter().all(|&x| x.is_finite() && x > 0.) && err < 0.005 && cos > 0.999,
                        "{want_rec} drift_{tag}: max_abs={err:.6} cos={cos:.6}"
                    );
                }
            }
        }
    }
    // Live TP=1 and TP=2 parity across resume, duplicates, and overflow.
    let dbf = d.clone().pinned(bp.clone());
    let run_live = |gr: &Graph, shape: [usize; 5], want_rec: &str, cases: &[(Vec<u32>, u64)]| {
        let gbf = retyped(gr.clone(), Bf, Bf);
        let lp = |n, dv: &Device| lower(&gbf, 0, &[(Rows, n)], dv).unwrap();
        let p_fast = lp(257, &dbf);
        assert_eq!(step_entry(&p_fast.steps[2]), want_rec);
        let d_ref = tuned(&dbf, &off);
        let mut r_fast = open(p_fast, &settings).unwrap();
        let mut r_ref = open(lp(257, &d_ref), &settings).unwrap();
        for (pos, seed) in cases {
            let n = pos.len();
            let (di, _) = delta_io(shape, [&vec![0; n], pos], true, *seed);
            let vs = di.each_ref().map(Tensor::view);
            r_fast.replan(&lp(n as u64, &dbf)).unwrap();
            r_ref.replan(&lp(n as u64, &d_ref)).unwrap();
            let a = to_f32(&r_ref.run(&vs).unwrap().remove(0));
            let b = to_f32(&r_fast.run(&vs).unwrap().remove(0));
            let (err, cos) = diff_cos(&a, &b);
            assert!(
                b.iter().all(|x| x.is_finite()) && err < 0.005 && cos > 0.999,
                "{want_rec} seed={seed} n={n}: max_abs={err:.6} cos={cos:.6}"
            );
        }
    };
    let tp_cases = [
        ((0..257).collect::<Vec<_>>(), 710u64),
        ((257..514).collect::<Vec<_>>(), 711),
        (vec![514], 712),
        (dup_pos, 713),
        (rst_pos, 714),
        (ov_pos, 715),
    ];
    for (gr, h, want_rec) in [(&g_tp1, 24usize, wy), (&g_tp2, 12usize, wy8)] {
        run_live(gr, [h, h, 128, 64, 3], want_rec, &tp_cases);
    }
    // Live checks for HH=2, HH=16, and width-24 v16 tail.
    for (h, kh, dv, hh, want_rec, seed) in [
        (4usize, 2usize, 64usize, 2u32, wy8, 720u64),
        (4, 2, 64, 16, wy8, 721),
        (24, 8, 24, 3, wy, 722),
    ] {
        let g_t = hh_graph(1, [h as u64, kh as u64, 128, dv as u64], hh);
        run_live(
            &g_t,
            [h, kh, 128, dv, hh as usize],
            want_rec,
            &[((0..257).collect(), seed), (vec![257], seed + 10)],
        );
    }
}

/// Narrow-tile lowering: sm_121 selects N16 entries.
#[test]
fn cuda_hh_narrow_lowering() {
    let cu = include_str!("../src/delta_hh.cu");
    assert!(knob_faults().is_empty() && bare_bounds(cu, Backend::Rocm) == 0);
    let sm120 = Device::guess(&Settings::default()).on(cuda_plat("sm_120", 99));
    let sm121 = Device::guess(&Settings::default()).on(cuda_plat("sm_121", 99));
    let g = hh_graph(2, [2, 2, 128, 64], 3);
    let wide = ["cuda_delta_rows:wide_rows=16"];
    let narrow = ["cuda_delta_hh_dec:dec_narrow=1"];
    let chk = |g: &Graph, rows: u64, d: &Device, entry: &str, threads: usize, blocks: usize| {
        let p = lower(g, 0, &[(Rows, rows)], d).unwrap();
        let s = &p.steps[0];
        assert_eq!(step_entry(s), entry, "rows={rows}");
        assert!(
            matches!(
                s.kernel.launches(s)[0].shape,
                Shape::Grid { across: a, threads: t, .. } if a == blocks && t == threads
            ),
            "{entry} rows={rows}: {:?}",
            s.kernel.launches(s)[0].shape
        );
    };
    // Default chips keep 128-thread wide tiles.
    chk(&g, 1, &sm120, "cuda_delta_hh_one128", 128, 4);
    chk(&g, 4, &sm120, "cuda_delta_hh_dec128", 128, 4);
    chk(
        &g,
        32,
        &tuned(&sm120, &wide),
        "cuda_delta_hh_wide128",
        128,
        4,
    );
    // sm_121 defaults to narrow 64-thread tiles.
    chk(&g, 1, &sm121, "cuda_delta_hh_one128_n16", 64, 16);
    chk(&g, 4, &sm121, "cuda_delta_hh_dec128_n16", 64, 16);
    chk(
        &g,
        32,
        &tuned(&sm121, &wide),
        "cuda_delta_hh_wide128_n16",
        64,
        16,
    );
    // Explicit knob overrides in both directions.
    chk(
        &g,
        4,
        &tuned(&sm121, &["cuda_delta_hh_dec:dec_narrow=0"]),
        "cuda_delta_hh_dec128",
        128,
        4,
    );
    chk(
        &g,
        4,
        &tuned(&sm120, &narrow),
        "cuda_delta_hh_dec128_n16",
        64,
        16,
    );
    // BF16 entries follow the same selection.
    let f = BF16_FORM;
    let bp = Pins::all(f).activations(f).outputs(f);
    let gb = retyped(g.clone(), Bf, Bf);
    let db = sm121.clone().pinned(bp);
    chk(&gb, 4, &db, "cuda_delta_hh_dec128_n16_bf16", 64, 16);
    chk(
        &gb,
        4,
        &tuned(&db, &["cuda_delta_hh_dec:dec_narrow=0"]),
        "cuda_delta_hh_dec128_bf16",
        128,
        4,
    );
}

/// GPU parity of N16 entries against the reference.
#[test]
fn cuda_hh_n16_parity() {
    let Some(settings) = gpu_runs(Backend::Cuda) else {
        return;
    };
    let base = Device::guess(&settings);
    let knobs = [
        "cuda_delta_hh_dec:dec_narrow=1",
        "cuda_delta_rows:wide_rows=64",
    ];
    let f = BF16_FORM;
    let bp = Pins::all(f).activations(f).outputs(f);
    let (s16, p16): ([u32; 16], [u32; 16]) = (
        [0, 0, 0, 1, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 0, 1],
        [u32::MAX, u32::MAX, 0, 0, 1, 1, 0, 1, 2, 2, 3, 3, 2, 2, 4, 4],
    );
    for hh in [2u32, 3] {
        for width in [64usize, 32] {
            for bf in [false, true] {
                let gr = hh_graph(3, [4, 2, 128, width as u64], hh);
                let (g, dev) = if bf {
                    (retyped(gr.clone(), Bf, Bf), base.clone().pinned(bp.clone()))
                } else {
                    (gr.clone(), base.clone())
                };
                let dev = tuned(&dev, &knobs);
                let dm = [4, 2, 128, width, hh as usize];
                let (tol, mc) = if bf { (2e-2, 0.99) } else { (2e-3, 0.999) };
                let sfx = if bf { "_bf16" } else { "" };
                let mut st = Store::default();
                let mut run = open(lower(&g, 0, &[(Rows, 64)], &dev).unwrap(), &settings).unwrap();
                let chk = |r: &mut dyn Run,
                           st: &mut Store,
                           sp: [&[u32]; 2],
                           rows: u64,
                           mode: &str,
                           seed: u64| {
                    let p = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
                    let want_entry = format!("cuda_delta_hh_{mode}_n16{sfx}");
                    assert_eq!(step_entry(&p.steps[0]), want_entry, "rows={rows}");
                    r.replan(&p).unwrap();
                    let (di, ri) = delta_io(dm, sp, bf, seed);
                    let got = r.run(&di.each_ref().map(Tensor::view)).unwrap().remove(0);
                    let want = run_kept(&gr, &[], st, 0, &ri).unwrap().remove(0);
                    let (d, c) = diff_cos(&to_f32(&got), want.floats().unwrap());
                    assert!(
                        d < tol && c >= mc,
                        "hh={hh} width={width} bf={bf} rows={rows}: {d:.3e} {c:.6}"
                    );
                };
                // One-row decode: pos 0 reset, then non-zero pos.
                chk(run.as_mut(), &mut st, [&[0], &[0]], 1, "one128", 700);
                chk(run.as_mut(), &mut st, [&[0], &[5]], 1, "one128", 701);
                // Multi-row decode across seqs, mid-sequence reset.
                chk(run.as_mut(), &mut st, [&s16, &p16], 16, "dec128", 702);
                // Wide decode with pos 0 resets.
                let (s64, p64): (Vec<u32>, Vec<u32>) =
                    (0..64).map(|i| (i % 2, (i / 2) * 3 % 7)).unzip();
                chk(run.as_mut(), &mut st, [&s64, &p64], 64, "wide128", 703);
            }
        }
    }
}
