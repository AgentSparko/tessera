//! CPU lowering, PTX PDL ordering, and CUDA parity for `cuda_mxint8_soa`.

mod common;

use common::{Epi, act_in, assert_close, cuda_gb10, gpu_out, lin_graph};
use std::path::Path;
use std::slice::from_ref;
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, E8M0, Graph, PathSeg, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, Shape, lower};
use tessera_rule_cases::testing::cuda::{cuda_settings, ref_out, step_entry, step_text};
use tessera_testkit::{Noise, Scratch, run};
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

fn chain_g(n: u64, k: u64, dt: DType) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16)]);
    let wt = TensorType::new(vec![n.into(), k.into()], dt);
    let w = Linear::of(m.weight(&[PathSeg::Field("w".into())], wt));
    let ty = TensorType::new(vec![Rows.into(), k.into()], dt);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty,
        }],
    );
    m.finish([(Role::Logits, &x.rms(1e-5).matmul(&w))])
}

fn nvcc_run(src: &str, args: &[&str]) -> (bool, String) {
    let p = "/usr/local/cuda/bin/nvcc";
    let bin = if Path::new(p).exists() { p } else { "nvcc" };
    let dir = Scratch::new("soa");
    let cu = dir.join("k.cu");
    std::fs::write(&cu, src).unwrap();
    let full: Vec<_> = args.iter().copied().chain([cu.to_str().unwrap()]).collect();
    run(bin, &full, &dir)
}

fn parse_spills(log: &str) -> Vec<(usize, usize, usize)> {
    let n = |p: &str, s: &str| p.trim().strip_suffix(s)?.trim().parse().ok();
    let r = |l: &str| {
        let [a, b, c]: [&str; 3] = l.split(',').collect::<Vec<_>>().try_into().ok()?;
        let (x, y) = (n(a, "bytes stack frame")?, n(b, "bytes spill stores")?);
        Some((x, y, n(c, "bytes spill loads")?))
    };
    log.lines().filter_map(r).collect()
}

fn soa_f64(pk: &[u8], x: &[f32], k: usize) -> f32 {
    let u = |o| u64::from_le_bytes(pk[o..o + 8].try_into().unwrap()) as usize;
    let ((q, s), mut sum, mut comp) = (
        (&pk[u(16)..u(16) + k], &pk[u(24)..u(24) + k / 32]),
        0.0f64,
        0.0f64,
    );
    for (i, (&qv, &xv)) in q.iter().zip(&x[..k]).enumerate() {
        let term = f64::from(qv as i8) * f64::from(f32::from(E8M0(s[i / 32]))) * f64::from(xv);
        let t = sum + term;
        let d = [(term - t) + sum, (sum - t) + term][usize::from(sum.abs() >= term.abs())];
        comp += [0.0, d][usize::from(t.is_finite())];
        sum = t;
    }
    (sum + comp) as f32
}

#[test]
fn mxint8_soa_ling_gb10() {
    let (gb, soa) = (cuda_gb10("sm_121"), named("mxint8_soa").unwrap());
    let w1 = [(1, 4096, 320), (3, 4096, 320), (1, 4096, 2048)];
    let w2 = [(3, 4096, 2048), (4, 4096, 2048), (1, 2048, 4096)];
    let w3 = [(1, 5, 320), (4, 17, 576), (1, 80, 512), (1, 80, 1024)];
    let n1 = [(2, 2048, 4096), (3, 2048, 4096)];
    let n2 = [(4, 2048, 4096), (2, 17, 2560)];
    let bp = "xh.x << 16u,xh.x & 0xFFFF0000u,xh.y << 16u,xh.y & 0xFFFF0000u";
    for bf16 in [false, true] {
        let (f, dt) = [(F32_FORM, DType::F32), (BF16_FORM, DType::Bf16)][usize::from(bf16)];
        let p = Pins::default().pin("w", soa).activations(f).outputs(f);
        let dev = Device::default().on(gb.clone()).pinned(p);
        let chk = |m: u64, n: u64, k: u64, epi: Epi, is_n: bool| {
            let p = lower(&lin_graph(16, n, k, dt, epi), 0, &[(Rows, m)], &dev).unwrap();
            let (s, i) = (&p.steps[0], usize::from(is_n));
            let kn = ["cuda_mxint8_soa", "cuda_mxint8_soa_narrow"][i];
            let tg = ["wide", "nar4"][i];
            let (sm, gx) = [(0, (n as usize).div_ceil(4)), (m as usize * 16, n as usize)][i];
            let ok = p.steps.len() == 1 && s.kernel.name() == kn;
            assert!(ok && step_entry(s) == format!("cuda_mxint8_soa_{tg}_m{m}"));
            assert_eq!(s.kernel.needs().group_bytes, sm);
            assert_eq!(s.kernel.shape(), Some(Shape::grid((gx, 1), 128)));
            let t = step_text(s);
            let has = |p| t.contains(p);
            assert!(has("W_I8 1") && has("SOA_EARLY 1") && has("soa_row_f64"));
            assert!(has("soa_warp_max") && has("soa_need_replay") && has("comp +="));
            assert!(has(") * sc;") && !has("bsum") && (is_n || has("SOA_EVICT 1")));
            assert!(!(bf16 && matches!(epi, Epi::SiluMul)) || t.contains("SOA_ACT_BF16 1"));
            let ps = if bf16 { bp } else { "xf.x,xf.y,xf.z,xf.w" };
            let ix: Vec<_> = ps.split(',').map(|q| t.find(q).unwrap()).collect();
            assert!(ix.windows(2).all(|w| w[0] < w[1]));
        };
        for &(m, n, k) in w1.iter().chain(&w2).chain(&w3) {
            chk(m, n, k, Epi::Plain, false);
        }
        for &(m, n, k) in n1.iter().chain(&n2) {
            chk(m, n, k, Epi::Plain, true);
        }
        chk(3, 2560, 4096, Epi::SiluMul, true);
        let pc = lower(&chain_g(64, 320, dt), 0, &[(Rows, 2)], &dev).unwrap();
        let last = pc.steps.last().unwrap();
        assert!(pc.steps.len() >= 2 && step_entry(last) == "cuda_mxint8_soa_wide_m2");
    }
    let big = 2.0f32.powi(127);
    let rev = 1.0f32.mul_add(-big, 1.0f32.mul_add(big, 1.0f32.mul_add(big, 0.0)));
    let fwd = 1.0f32.mul_add(big, 1.0f32.mul_add(big, 1.0f32.mul_add(-big, 0.0)));
    assert!(rev.is_infinite() && fwd == big);
    let (mut wr, mut x) = (vec![0.0; 512], vec![0.0; 512]);
    (wr[0], wr[1], wr[2], x[0], x[1], x[2]) = (1.0, 1.0, 1.0, big, big, -big);
    let mut pk = soa.pack(&wr);
    let u = |o| u64::from_le_bytes(pk[o..o + 8].try_into().unwrap()) as usize;
    let (qo, so) = (u(16), u(24));
    assert!(pk[so] == 121 && pk[qo..qo + 4] == [64, 64, 64, 0] && soa_f64(&pk, &x, 512) == big);
    (x[0], x[1], x[2]) = (big, big, 0.0);
    assert!(soa_f64(&pk, &x, 512).is_infinite());
    (wr[0], wr[1], wr[2], wr[32]) = (2.0f32.powi(120), 2.0f32.powi(120), 0.0, 1.0);
    (x[0], x[1], x[2], x[32]) = (1024.0, -1024.0, 0.0, 1.0);
    assert_eq!(soa_f64(&soa.pack(&wr), &x, 512), 1.0);
    pk[so] = 255;
    assert!(soa_f64(&pk, &vec![0.0; 512], 512).is_nan());
    let w1k_cases: [&[(usize, f32)]; 3] = [
        &[(0, big), (16, -big), (512, big), (544, -big), (545, 1.0)],
        &[(0, big), (16, -big), (512, 1.0)],
        &[(0, big), (16, -big), (512, big), (543, 1.0), (544, -big)],
    ];
    for pts in w1k_cases {
        let (mut w1k, mut x1k) = (vec![0.0; 1024], vec![0.0; 1024]);
        pts.iter().for_each(|&(c, v)| (w1k[c], x1k[c]) = (1.0, v));
        let pk1k = soa.pack(&w1k);
        assert_eq!(soa_f64(&pk1k, &x1k, 1024), 1.0);
        assert_eq!(soa_f64(&pk1k, &BF16_FORM.roundtrip(&x1k), 1024), 1.0);
    }
    let mut xi = vec![0.0; 512];
    xi[0] = f32::INFINITY;
    assert_eq!(soa_f64(&soa.pack(&[1.0; 512]), &xi, 512), f32::INFINITY);
}

#[test]
fn ptxas_spill_parser() {
    let s = "ptxas: a\n 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n\
             8 bytes stack frame, 40 bytes spill stores, 0 bytes spill loads\n";
    assert_eq!(parse_spills(s), vec![(0, 0, 0), (8, 40, 0)]);
    assert!(parse_spills("").is_empty());
}

#[test]
#[ignore = "requires nvcc (CUDA toolkit)"]
fn mxint8_soa_ptx() {
    let (soa, gb) = (named("mxint8_soa").unwrap(), cuda_gb10("sm_121"));
    let get = |f, dt| {
        let p = Pins::default().pin("w", soa).activations(f).outputs(f);
        let d = Device::default().on(gb.clone()).pinned(p);
        let g = lin_graph(16, 64, 320, dt, Epi::Plain);
        step_text(&lower(&g, 0, &[(Rows, 1)], &d).unwrap().steps[0])
    };
    let (sbf, sf32) = (get(BF16_FORM, DType::Bf16), get(F32_FORM, DType::F32));
    assert!(sbf.contains("#define SOA_EARLY 1\n"));
    let s0 = sbf.replace("#define SOA_EARLY 1\n", "");
    let (ok, ptx) = nvcc_run(&s0, &["-arch=sm_121a", "--std=c++17", "-ptx", "-o", "-"]);
    assert!(ok, "nvcc ptx failed:\n{ptx}");
    let tag = ".visible .entry cuda_mxint8_soa_";
    let es: Vec<_> = ptx.split(tag).skip(1).collect();
    assert_eq!(es.len(), 7);
    for c in es {
        let b = c.split("\n}").next().unwrap_or(c);
        assert!(!b[..b.find("griddepcontrol.wait;").unwrap()].contains("ld.global"));
    }
    let fs = "-arch=sm_121a --std=c++17 -cubin --ptxas-options=-v -o k.cubin";
    let fl: Vec<_> = fs.split(' ').collect();
    for (tag, src) in [("early0", s0.as_str()), ("early1", sbf), ("f32", sf32)] {
        let (ok, log) = nvcc_run(src, &fl);
        assert!(ok, "nvcc cubin {tag} failed:\n{log}");
        let sp = parse_spills(&log);
        assert!(sp.len() == 7 && sp.iter().all(|&v| v == (0, 0, 0)));
    }
}

#[test]
fn mxint8_soa_cuda() {
    let Some(set) = cuda_settings() else { return };
    let soa = named("mxint8_soa").unwrap();
    let (mut rng, big) = (Noise(0x50A0_121A), 2.0f32.powi(127));
    let mut draw = |n: usize, s: f32| (0..n).map(|_| rng.draw() * s).collect::<Vec<_>>();
    let lg = |n, k, dt, e| lin_graph(16, n, k, dt, e);
    let rt = |sh, v: &[f32]| Tensor::f32(sh, soa.roundtrip(v));
    let ex = |g: &Graph, m, d: &Device, w: &Tensor, x: &[Tensor]| {
        gpu_out(lower(g, 0, &[(Rows, m)], d).unwrap(), &set, &[w], x)
    };
    let c1 = [(1, 64, 320, false), (3, 17, 576, false), (4, 5, 320, false)];
    let c2 = [(2, 64, 2560, false), (3, 17, 2560, true)];
    for bf16 in [false, true] {
        let i = usize::from(bf16);
        let (f, dt, tol) = [(F32_FORM, DType::F32, 2e-3), (BF16_FORM, DType::Bf16, 5e-2)][i];
        let p = Pins::default().pin("w", soa).activations(f).outputs(f);
        let dev = Device::guess(&set).pinned(p);
        for &(m, n, k, sw) in c1.iter().chain(&c2) {
            let epi = if sw { Epi::SiluMul } else { Epi::Plain };
            let (mu, nu, ku) = (m as usize, n as usize, k as usize);
            let (w, rx) = (rt(vec![nu, ku], &draw(nu * ku, 0.25)), draw(mu * ku, 0.5));
            let mut xr = vec![Tensor::f32(vec![mu, ku], f.roundtrip(&rx))];
            let mut xg = vec![act_in(vec![mu, ku], &rx, bf16)];
            if sw {
                let ro = draw(mu * nu, 0.5);
                xr.push(Tensor::f32(vec![mu, nu], f.roundtrip(&ro)));
                xg.push(act_in(vec![mu, nu], &ro, bf16));
            }
            let pl = lower(&lg(n, k, dt, epi), 0, &[(Rows, m)], &dev).unwrap();
            assert!(pl.steps[0].kernel.name().starts_with("cuda_mxint8_soa"));
            let want = ref_out(&lg(n, k, DType::F32, epi), from_ref(&w), &xr);
            assert_close(&want, &gpu_out(pl, &set, &[&w], &xg), 0.9995, tol, "soa");
        }
        let (w, rx) = (rt(vec![17, 320], &draw(17 * 320, 0.25)), draw(2 * 320, 0.5));
        let xr = [Tensor::f32(vec![2, 320], f.roundtrip(&rx))];
        let want = ref_out(&chain_g(17, 320, DType::F32), from_ref(&w), &xr);
        let cg = chain_g(17, 320, dt);
        let got = ex(&cg, 2, &dev, &w, &[act_in(vec![2, 320], &rx, bf16)]);
        assert_close(&want, &got, 0.999, tol, "soa chain");
        let p5 = &[(0, big), (16, -big), (512, big), (544, -big), (545, 1.0)][..];
        let p5c = &[(0, big), (16, -big), (512, big), (543, 1.0), (544, -big)][..];
        let ov = [
            (1u64, 512usize, &[(0, -big), (1, big), (2, big)][..], big),
            (1, 512, &[(0, big), (1, big), (2, -big)], big),
            (1, 512, &[(0, big), (32, big), (16, -big)], big),
            (1, 1024, &[(0, big), (16, -big), (512, 1.0)], 1.0),
            (1, 1024, p5, 1.0),
            (1, 1024, p5c, 1.0),
            (2, 2560, &[(0, big), (512, big), (1024, -big)], big),
        ];
        for (m, k, pts, want) in ov {
            let (mu, mut wr, mut xr) = (m as usize, vec![0.0; 80 * k], vec![0.0; m as usize * k]);
            for &(c, v) in pts {
                wr[c] = 1.0;
                (0..mu).for_each(|r| xr[r * k + c] = v);
            }
            let (gr, wt) = (lg(80, k as u64, dt, Epi::Plain), rt(vec![80, k], &wr));
            let g = ex(&gr, m, &dev, &wt, &[act_in(vec![mu, k], &xr, bf16)]);
            let ok = |(j, &v): (usize, &f32)| v == [0.0, want][usize::from(j % 80 == 0)];
            assert!(g.iter().enumerate().all(ok));
        }
    }
    let (eps, b125) = (2.0f32.powi(-10), 2.0f32.powi(125));
    let (mut wc, mut xc) = (vec![0.0; 17 * 320], vec![0.0; 2 * 320]);
    (wc[0], wc[1], wc[2]) = (1.0, -1.0, 127.0);
    (xc[0], xc[1], xc[320], xc[321]) = (1.0 + eps, 1.0, 1.0 + eps, 1.0);
    let df = Device::guess(&set).pinned(Pins::default().pin("w", soa));
    let (g1, w1) = (lg(17, 320, DType::F32, Epi::Plain), rt(vec![17, 320], &wc));
    let got = ex(&g1, 2, &df, &w1, &[Tensor::f32(vec![2, 320], xc)]);
    assert!((got[0] - eps).abs() <= 1e-6 && (got[17] - eps).abs() <= 1e-6);
    let (mut wh, mut xh) = (vec![0.0; 17 * 320], vec![0.0; 320]);
    (wh[0], wh[1], xh[0]) = (1.0, 127.0 / 16.0, b125);
    let pb = Pins::default().pin("w", soa).activations(BF16_FORM);
    let dbf = Device::guess(&set).pinned(pb.outputs(F32_FORM));
    let (g2, w2) = (lg(17, 320, DType::Bf16, Epi::Plain), rt(vec![17, 320], &wh));
    let gh = ex(&g2, 1, &dbf, &w2, &[act_in(vec![1, 320], &xh, true)]);
    assert!(gh[0] == b125 && gh[1..].iter().all(|&v| v == 0.0));
}
