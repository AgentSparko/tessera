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
    let bf16 = sm121.with_compute(Compute::Bf16);
    let small = Device::guess(&Settings::default()).on(cuda_plat("sm_121", 48));
    let small = small.with_compute(Compute::Bf16);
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
fn hh_graph(s: u64, d: [u64; 4], hh: u32) -> Graph {
    use DimName::{HeadDim as Dk, Heads as H, Hidden as Dv, KvHeads as Kh, Seqs as S};
    let mut ds = vec![Dim::bounded(Rows, 4096), Dim::fixed(S, s)];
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

fn hh_range_input(n: usize, start: u32) -> [Tensor; 7] {
    let mut q = vec![0.; n * 2 * 128];
    let mut k = vec![0.; n * 2 * 3 * 128];
    let mut v = vec![0.; n * 4 * 3 * 64];
    let mut rate = vec![0.; n * 4 * 3];
    for row in q.as_chunks_mut::<128>().0 {
        row[usize::from(start == 0)] = 1.;
    }
    for row in k.as_chunks_mut::<128>().0 {
        row[0] = 1.;
    }
    if start == 0 {
        for (i, val) in [(0, -0.75), (11, 255.)] {
            for h in 0..4 {
                let j = (i * 4 + h) * 3;
                rate[j] = 1.;
                v[j * 64..][..64].fill(val * 2_f32.powi(120));
            }
        }
    }
    let bf = |shape, xs: &[f32]| Tensor::from_bytes(shape, Bf, &BF16_FORM.pack(xs));
    [
        bf(vec![n, 2, 128], &q),
        bf(vec![n, 2, 3, 128], &k),
        bf(vec![n, 4, 3, 64], &v),
        bf(vec![n, 4], &vec![0.; n * 4]),
        bf(vec![n, 4, 3], &rate),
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
    let wy = "cuda_delta_hh_wy";
    let old = "cuda_delta_hh_128";
    assert_eq!(
        bare_bounds(include_str!("../src/delta_hh_wy.cu"), Backend::Cuda),
        0
    );
    assert_eq!(row_entry(&g, 256, &dev), wy);
    assert_eq!(row_entry(&g, 224, &dev), old);
    assert_eq!(
        row_entry(&g, 256, &dev.clone().with_compute(Compute::Exact)),
        old
    );
    assert_eq!(
        row_entry(&g, 256, &dev.clone().on(cuda_plat("sm_75", 64))),
        old
    );
    let range = hh_range_input(256, 0);
    let v = to_f32(&range[2]);
    // Finite second-chunk RHS rounds to BF16 infinity.
    assert_eq!((v[11 * 4 * 3 * 64] - v[0]).to_bits(), 0x7f7fc000);
    let off = ["cuda_delta_hh_wy:enabled=0"];
    let disabled = tuned(&dev, &off);
    assert_eq!(row_entry(&g, 256, &disabled), old);
    let short = hh_graph(16, [24, 8, 128, 64], 3);
    for n in [1, 4, 12, 16, 48, 56, 64, 192, 224] {
        let plan = |d| lower(&short, 0, &[(Rows, n)], d).unwrap();
        let (a, b) = (plan(&dev), plan(&disabled));
        let (x, y) = (&a.steps[0], &b.steps[0]);
        assert_ne!(step_entry(x), wy);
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
    for bf in [false, true] {
        let (graph, device) = if bf {
            (
                retyped(g.clone(), Bf, Bf),
                d.clone().pinned(
                    Pins::all(BF16_FORM)
                        .activations(BF16_FORM)
                        .outputs(BF16_FORM),
                ),
            )
        } else {
            (g.clone(), d.clone())
        };
        let plan = |r, dev: &Device| lower(&graph, 0, &[(Rows, r)], dev).unwrap();
        let pf = plan(257, &device);
        assert_eq!(step_entry(&pf.steps[0]), wy);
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
        if bf {
            for (n, input) in [(256, &range), (1, &hh_range_input(1, 256))] {
                let (expected, got) = compare(n, input);
                assert_eq!(got, expected);
                if n == 256 {
                    assert!(got.iter().all(|&x| x == 0.));
                } else {
                    assert!(got.iter().all(|&x| x.is_finite() && x > 0.));
                }
            }
        }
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
