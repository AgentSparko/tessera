//! CUDA Gated DeltaNet and Mamba-2 SSM parity checks.

use tessera_attention as _;
use tessera_cuda_delta as _;
use tessera_kernels as _;

use tessera_gpukit::platform::Platform;
use tessera_graph::{DType::Bf16 as Bf, DimName::Rows, Graph};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_kernel_registry::module::bare_bounds;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Arg, Backend, Compute, Device, PEEK, Pins, Settings, knob_faults, lower};
use tessera_rule_cases::testing::cuda::{step_entry, step_text};
use tessera_rule_cases::testing::{bits, diff_cos, gpu_runs, retyped, rows_times, tuned};
use tessera_run::{Run, open};
use tessera_testkit::Noise;
use tessera_testkit::graphs::{SsmScan, ragged_delta, ssm_scan};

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
fn make_inputs([h, kh, dk, dv]: [usize; 4], sl: Vec<u32>, pos: Vec<u32>, seed: u64) -> [Tensor; 7] {
    let (r, mut rng) = (sl.len(), Noise(seed));
    let mut v = |n: usize, f: fn(f32) -> f32| (0..n).map(|_| f(rng.draw())).collect();
    let (rk, rh) = (r * kh * dk, r * h);
    let qkv = [
        v(rk, |x| x * 0.1),
        v(rk, |x| x * 0.1),
        v(rh * dv, |x| x * 0.2),
    ];
    let gb = [
        v(rh, |x| -0.05 - 0.15 * x.abs()),
        v(rh, |x| 0.05 + 0.10 * x.abs()),
    ];
    pack([r, h, kh, dk, dv], qkv, gb, [sl, pos])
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
    let in_dec = make_inputs([4, 2, 128, 128], vec![0, 1, 0, 1], dpos, 99);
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
            let mut ins = make_inputs(dims, vec![slot], vec![pos], 300 + i as u64);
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
