//! Tests for ReLU^2-fused MXFP8 decode GEMV rule.

mod common;

use common::{act_in, assert_close, gpu_out, with_knobs};
use std::io::Write;
use std::process::{Command, Stdio};
use std::slice::from_ref;
use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{Dim, Graph, NodeId};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, Shape, lower};
use tessera_rule_cases::testing::{
    cuda::cuda_settings, cuda::cuda_sized, cuda::opt_bf16_x, cuda::ref_out, cuda::step_entry,
    cuda::step_text,
};
use tessera_testkit::graphs::{linear, push_relu2};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn spark_dev(pins: Pins) -> Device {
    let gpu = cuda_sized("sm_121a", "NVIDIA GB10", 48, 273e9, Some(true));
    Device::default().on(gpu).pinned(pins)
}

fn add_relu2(g: &mut Graph) -> (NodeId, NodeId) {
    let mat = g.entries[0].outputs[0].node;
    let ty = g.nodes[mat.0 as usize].ty.clone();
    let sq = push_relu2(g, mat, ty);
    g.entries[0].outputs[0].node = sq;
    (NodeId(sq.0 - 1), sq)
}

fn relu2_graph(k: u64, n: u64, bf16: bool) -> (Graph, NodeId, NodeId) {
    let mut g = opt_bf16_x(linear(&[Dim::bounded(Rows, 64)], k, n), bf16);
    let (relu, sq) = add_relu2(&mut g);
    (g, relu, sq)
}

fn mxfp8_pins(out_bf16: bool, act_bf16: bool) -> Pins {
    let mut pins = Pins::default().pin("w", named("mxfp8").expect("mxfp8 form"));
    if out_bf16 {
        pins = pins.outputs(BF16_FORM);
    }
    if act_bf16 {
        pins = pins.activations(BF16_FORM);
    }
    pins
}

#[test]
fn decode_mxfp8_relu2() {
    for (bf16, act) in [(false, false), (true, false), (true, true)] {
        let (g, _, _) = relu2_graph(8192, 8192, bf16);
        let plan = lower(&g, 0, &[(Rows, 1)], &spark_dev(mxfp8_pins(bf16, act))).expect("lowers");
        let s = &plan.steps[0];
        assert_eq!(
            (plan.steps.len(), s.kernel.name()),
            (1, "fast_gemv_mxfp8_relu2")
        );
        assert_eq!(step_entry(s), "tessera_gemv_mxfp8_relu2");
        assert_eq!(s.kernel.shape(), Some(Shape::grid((8192 / 8, 1), 256)));
        assert_eq!(step_text(s).contains("#define MID_BF16 1"), act);
    }
}

#[test]
fn decode_relu2_scoped_knobs() {
    let pins = Pins::default().pin("w", named("mxfp8").expect("mxfp8"));
    let mut g = linear(&[Dim::bounded(Rows, 64)], 8192, 8192);
    add_relu2(&mut g);
    let run =
        |gr: &Graph, ds: &[(_, u64)], d: &Device| lower(gr, 0, ds, d).unwrap().steps.remove(0);
    let base_key = run(&g, &[(Rows, 1)], &spark_dev(pins.clone()))
        .kernel
        .load_key();
    let dev_with = |sfx: &str| {
        let mut d = spark_dev(pins.clone());
        for kv in ["min_blocks=3", "load_hint=1", "unroll=4"] {
            d.knobs
                .parse(&format!("fast_gemv_mxfp8_relu2:{kv},{sfx}"))
                .unwrap();
        }
        d
    };
    let hit = dev_with("rows=1..1,chip=sm_121a");
    let st_hit = run(&g, &[(Rows, 1)], &hit);
    assert_ne!(st_hit.kernel.load_key(), base_key);
    for d in ["RELU2_BLK 3", "RELU2_LOAD 1", "RELU2_UNROLL 4"] {
        assert!(step_text(&st_hit).contains(&format!("#define GEMV_MXFP8_{d}")));
    }
    for sfx in ["rows=2..8", "chip=sm_89"] {
        assert_eq!(
            run(&g, &[(Rows, 1)], &dev_with(sfx)).kernel.load_key(),
            base_key
        );
    }
    let mut g_st = linear(&[], 8192, 8192);
    add_relu2(&mut g_st);
    assert!(step_text(&run(&g_st, &[], &hit)).contains("#define GEMV_MXFP8_RELU2_BLK 3"));
    g_st.dims.push(Dim::bounded(Rows, 64));
    let div = dev_with("rows=9..9,chip=sm_121a");
    assert!(step_text(&run(&g_st, &[(Rows, 9)], &div)).contains("#define GEMV_MXFP8_RELU2_BLK 3"));
    assert_eq!(run(&g_st, &[(Rows, 9)], &hit).kernel.load_key(), base_key);
    let gb10 = Device::default()
        .on(cuda_sized("sm_121", "NVIDIA GB10", 48, 273e9, Some(true)))
        .pinned(pins);
    let st_gb10 = run(&g, &[(Rows, 1)], &gb10);
    for d in ["RELU2_LOAD 1", "RELU2_UNROLL 1"] {
        assert!(step_text(&st_gb10).contains(&format!("#define GEMV_MXFP8_{d}")));
    }
}

#[test]
fn decode_relu2_shared() {
    let (mut g, relu, sq) = relu2_graph(8192, 8192, false);
    let out0 = g.entries[0].outputs[0].clone();
    g.entries[0]
        .outputs
        .push(tessera_graph::Output { node: relu, ..out0 });
    assert_eq!(g.entries[0].outputs[0].node, sq);
    let plan = lower(&g, 0, &[(Rows, 1)], &spark_dev(mxfp8_pins(false, false))).unwrap();
    assert!(
        plan.steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gemv_mxfp8_relu2")
    );
}

#[test]
fn decode_cuda_parity() {
    // 1 + 1/256 rounds to 1.0 in BF16.
    let probe = 1.0f32 + 1.0 / 256.0;
    assert_eq!(BF16_FORM.roundtrip(&[probe])[0], 1.0);
    let Some(settings) = cuda_settings() else {
        return;
    };
    let form = named("mxfp8").expect("mxfp8 form");
    for (k, n) in [
        (2048usize, 1024usize),
        (2304, 1024),
        (2048, 256),
        (2304, 256),
    ] {
        let (g, _, _) = relu2_graph(k as u64, n as u64, false);
        let mut x_raw = vec![0.0f32; k];
        (x_raw[0], x_raw[32]) = (1.0, 1.0 / 256.0);
        let mut w_raw = vec![0.0f32; n * k];
        (w_raw[0], w_raw[32], w_raw[k]) = (1.0, 1.0, -1.0);
        let mut rng = Noise(17 + n as u64);
        for v in &mut w_raw[2 * k..] {
            *v = rng.draw() * 0.25;
        }
        let w_t = Tensor::f32(vec![n, k], form.roundtrip(&w_raw));
        let x_f32 = Tensor::f32(vec![1, k], F32_FORM.roundtrip(&x_raw));
        // BF16 intermediate rounding preserves bf16(1 + 1/256)^2 == 1.0.
        let (g_bf, _, _) = relu2_graph(k as u64, n as u64, true);
        let dev_bf = Device::guess(&settings).pinned(mxfp8_pins(true, true));
        let plan_bf = lower(&g_bf, 0, &[(Rows, 1)], &dev_bf).expect("lower bf16");
        assert_eq!(plan_bf.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        let x_bf = act_in(vec![1, k], &x_raw, true);
        let bf = gpu_out(plan_bf, &settings, &[&w_t], &[x_bf]);
        assert_eq!((bf[0], bf[1]), (1.0, 0.0), "bf16 mid/relu failed");
        // F32 path matches interpreter directly.
        let want = ref_out(&g, std::slice::from_ref(&w_t), std::slice::from_ref(&x_f32));
        let dev_f = Device::guess(&settings).pinned(mxfp8_pins(false, false));
        let plan_f = lower(&g, 0, &[(Rows, 1)], &dev_f).expect("lower f32");
        assert_eq!(plan_f.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        let got_f = gpu_out(plan_f, &settings, &[&w_t], &[x_f32]);
        let diff = max_abs_diff(&want, &got_f);
        assert!(diff <= 1e-4, "f32 parity mismatch: {diff:e}");
    }
}

#[test]
fn relu2_scale_finite() {
    let form = named("mxfp8").expect("mxfp8 form");
    let (w_val, x_val, want) = (2.0f32.powi(-96), 2.0f32.powi(125), 2.0f32.powi(58));
    // Tiny weight times huge activation stays finite when pre-scaled.
    assert_eq!(form.roundtrip(&[w_val; 32])[0], w_val);
    let Some(settings) = cuda_settings() else {
        return;
    };
    let (k, n) = (2048usize, 1024usize);
    let (mut w_raw, mut x_raw) = (vec![0.0f32; n * k], vec![0.0f32; k]);
    (w_raw[0], x_raw[0]) = (w_val, x_val);
    let w_t = Tensor::f32(vec![n, k], form.roundtrip(&w_raw));
    for bf16 in [false, true] {
        let (g, _, _) = relu2_graph(k as u64, n as u64, bf16);
        let dev = Device::guess(&settings)
            .pinned(mxfp8_pins(bf16, bf16))
            .favoring("fast_gemv_mxfp8_relu2");
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower");
        assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");
        let x_in = act_in(vec![1, k], &x_raw, bf16);
        let got = gpu_out(plan, &settings, &[&w_t], &[x_in]);
        assert_eq!(got[0], want, "bf16={bf16}: got={}", got[0]);
    }
}

/// CUDA parity of MXINT8 weight matmuls with the host.
#[test]
fn cuda_mxint8_parity() {
    let Some(set) = cuda_settings() else { return };
    let (form, mut rng) = (named("mxint8").expect("mxint8 form"), Noise(0x1A78_0001));
    let dev = Device::guess(&set).pinned(Pins::all(form));
    let mut tx = dev.clone();
    tx.knobs.parse("fast_mm_mxfp8:mxint8_bf16_x=0").unwrap();
    for (k, n) in [(2048u64, 4096u64), (8192, 256), (4096, 2048), (288, 144)] {
        let g = linear(&[Dim::bounded(Rows, 1024)], k, n);
        let raw: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.5).collect();
        let w = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&raw));
        for m in [1u64, 2, 4, 8, 24, 64, 1024] {
            let xs = (0..m * k).map(|_| rng.draw()).collect();
            let x = Tensor::f32(vec![m as usize, k as usize], xs);
            let want = ref_out(&g, from_ref(&w), from_ref(&x));
            let run = |d| {
                let pl = lower(&g, 0, &[(Rows, m)], d).unwrap();
                gpu_out(pl, &set, &[&w], from_ref(&x))
            };
            let got = [&dev, &tx].map(run);
            let same = got[0]
                .iter()
                .zip(&got[1])
                .all(|(p, q)| p.to_bits() == q.to_bits());
            let cos = cosine_f32(&got[0], &want);
            assert!(cos >= 0.9999 && same, "mxint8 {m}x{n}x{k}: cos={cos}");
        }
    }
}

fn w8_scaled_bf16(q: u8, eb: u8) -> u16 {
    let fb = f32::from_bits;
    let pk = |v| u16::from_le_bytes(BF16_FORM.pack(&[v]).try_into().unwrap());
    if eb <= 246 {
        let eh = (u32::from(eb) + 7) << 7;
        let h = fb(((u32::from(q) & 0x7F) | eh) << 16);
        let b = fb(((u32::from(q) & 0x80) + (eh | 0x8000)) << 16);
        return pk(h + b);
    }
    let sc = [fb(u32::from(eb) << 23), f32::NAN][usize::from(eb == 0xFF)];
    pk(f32::from(q as i8) * sc)
}

fn dl_hilo3_1(v: f32) -> (f32, f32, f32) {
    let (u, au, fb) = (v.to_bits(), v.to_bits() & 0x7FFF_FFFF, f32::from_bits);
    if au >= 0x7F80_0000 {
        let h = [u & 0xFFFF_0000, 0x7FC0_0000][usize::from(au > 0x7F80_0000)];
        return (fb(h), 0.0, 0.0);
    }
    let h = fb(u & 0xFFFF_0000);
    let r1 = v - h;
    let m = fb(r1.to_bits() & 0xFFFF_0000);
    (h, m, fb((r1 - m).to_bits() & 0xFFFF_0000))
}

fn dl_ovf_s1(a: f32, s: f32) -> (bool, f32) {
    let (su, au) = (s.to_bits(), a.to_bits() & 0x7FFF_FFFF);
    let hi = au == 0 || (su.saturating_sub(0x3F00_0000)..0x7F80_0000).contains(&au);
    let lo = au < su.saturating_add(0x4000_0000);
    let ok = (0x0080_0000..0x7F80_0000).contains(&su) && [hi, lo][usize::from(su < 0x3F80_0000)];
    let iv = f32::from_bits(0x7F00_0000u32.wrapping_sub(su));
    let v = [a * iv, (a * 0.5) * f32::MIN_POSITIVE][usize::from(su == 0x7F00_0000)];
    let f = s == 1.0 || ok;
    (f, [0.0, if s == 1.0 { a } else { v }][usize::from(f)])
}

fn dl_dot_blocks(blks: &[(&[f32], &[f32], u8)], is_fp8: bool) -> f32 {
    let (fb, p2) = (f32::from_bits, |e: i32| 2.0f32.powi(e));
    let (mut acc, ok) = (0.0f32, |v: f32| v == 0.0 || v.abs() >= f32::MIN_POSITIVE);
    for &(xs, ws, eb) in blks {
        let sc = if is_fp8 { e4m3_split(eb).1 } else { 1.0 };
        let ov = (!is_fp8 && (64..255).contains(&eb)) || (is_fp8 && (64..=246).contains(&eb));
        let (ps, mut any_t) = (if ov { 65536.0 } else { sc }, false);
        let run = |init: f32, scd: bool, tiny: bool, any_t: &mut bool| {
            let (mut t, k) = (init, xs.len().min(ws.len()));
            for sl in (0..k).step_by(16) {
                let mut s = [0.0f32; 3];
                for (&x, &w0) in xs[sl..k.min(sl + 16)].iter().zip(&ws[sl..]) {
                    let w = if scd && ov { w0 * p2(-16) } else { w0 / sc };
                    let (u, au) = (x.to_bits(), x.to_bits() & 0x7FFF_FFFF);
                    let sub = || fb((u & 0x8000_0000) | ((au as f32) * fb(0x1500_0000)).to_bits());
                    let xv = match (tiny, au) {
                        (false, 1..0x0C80_0000) => {
                            *any_t = true;
                            continue;
                        }
                        (false, _) => x,
                        (true, 0) | (true, 0x0C80_0000..) => 0.0,
                        (true, 1..0x0080_0000) => sub(),
                        (true, _) => fb(u + (64 << 23)),
                    };
                    let (h, m, l) = dl_hilo3_1(xv);
                    assert!(!xv.is_finite() || (ok(h) && ok(m) && ok(l) && h + m + l == xv));
                    (s[0], s[1], s[2]) = (s[0] + h * w, s[1] + m * w, s[2] + l * w);
                }
                t = ((t + s[0]) + s[1]) + s[2];
            }
            t
        };
        let (sd, t_in) = dl_ovf_s1(acc, sc);
        let t0 = run(t_in, false, false, &mut any_t);
        let v = [t0.mul_add(sc, acc), if sc == 1.0 { t0 } else { t0 * sc }][usize::from(sd)];
        let f = acc.is_finite() && !v.is_finite();
        acc = if f {
            run(0.0, true, false, &mut any_t).mul_add(ps, acc)
        } else {
            v
        };
        if any_t {
            let st = sc * p2(-64);
            let (sdt, tt_in) = dl_ovf_s1(acc, st);
            let tt = run(tt_in, false, true, &mut any_t);
            acc = [tt.mul_add(st, acc), tt * st][usize::from(sdt)];
        }
    }
    acc
}

fn e4m3_split(e: u8) -> (f32, f32) {
    let (fb, u) = (f32::from_bits, u32::from(e));
    match e {
        0xFF => (fb(0x7FC0_0000), 1.0),
        0..=9 => (fb((u + 64) << 23), 2.0f32.powi(-64)),
        247..=254 => (fb((u - 16) << 23), 65536.0),
        _ => (fb(u << 23), 1.0),
    }
}

fn has_fixed(p: &tessera_lower::Plan, w: &str) -> bool {
    let f =
        |s: &tessera_lower::Step| matches!(s.kernel.source(), tessera_lower::Source::Fixed { .. });
    p.steps.iter().any(|s| f(s) && step_entry(s).starts_with(w))
}

#[test]
fn mxint8_m_cliff() {
    let (p2, fb) = (|e: i32| 2.0f32.powi(e), f32::from_bits);
    for eb in 0u8..=255 {
        let sc = f32::from(tessera_graph::E8M0(eb));
        for q in 0u8..=255 {
            let g = w8_scaled_bf16(q, eb);
            let want = BF16_FORM.pack(&[f32::from(q as i8) * sc]);
            assert!((eb == 255 && fb(u32::from(g) << 16).is_nan()) || g.to_le_bytes() == want[..]);
        }
    }
    let we = fb(u32::from(w8_scaled_bf16(16, 123)) << 16);
    assert_eq!((we, we * p2(125)), (1.0, p2(125)));
    assert!((16.0f32 * p2(125)).is_infinite());
    assert_eq!(fb(u32::from(w8_scaled_bf16(0x80, 247)) << 16), -p2(127));
    // Exact 3-BF16 downward split + tiny-F32 pass + E4M3 split-scale.
    for v in [f32::MAX, -f32::MAX, fb(0x7EFF_FFFF), 1.0 - p2(-23), 0.0] {
        let (h, m, l) = dl_hilo3_1(v);
        assert!(h.is_finite() && m.is_finite() && l.is_finite() && h + m + l == v);
        assert!(h.abs() <= v.abs() && (h + m).abs() <= v.abs());
    }
    assert_eq!(dl_hilo3_1(f32::INFINITY), (f32::INFINITY, 0.0, 0.0));
    assert!(dl_hilo3_1(fb(0x7F80_0001)).0.is_nan());
    for eb in 0u8..=254 {
        let pre = e4m3_split(eb).0;
        for q in (0u8..=255).filter(|q| (q & 0x7F) != 0x7F) {
            let (s, e) = ([1.0, -1.0][usize::from(q > 127)], (q >> 3) & 15);
            let m = (q & 7) as f32;
            let b = [m * p2(-9), (1.0 + m / 8.0) * p2(i32::from(e) - 7)][usize::from(e > 0)];
            let wp = BF16_FORM.roundtrip(&[s * b * pre])[0];
            assert!(wp == s * b * pre && (wp == 0.0 || wp.abs() >= f32::MIN_POSITIVE));
        }
    }
    let ((p_lo, s_lo), (p_hi, s_hi)) = (e4m3_split(1), e4m3_split(125));
    assert_eq!(((p2(-9) * p_lo) * p2(15)) * s_lo, p2(-120));
    assert_eq!(((2.0 * p_hi) * p2(127)) * s_hi, p2(126));
    let (a, b) = (p2(-120), p2(120));
    let cs: &[(&[f32], &[f32], u8, f32)] = &[
        (&[f32::MAX], &[0.5], 126, f32::MAX * 0.5),
        (&[fb(0x7EFF_FFFF)], &[2.0], 128, f32::MAX),
        (&[fb(0x3FFF_FFFF)], &[p2(127)], 247, f32::MAX),
        (&[3.0, -(1.0 + p2(-22)), 2.0], &[p2(126); 3], 247, f32::MAX),
        (&[1.0 + p2(-10), 1.0], &[1.0, -1.0], 127, p2(-10)),
        (&[1.0 - p2(-23), 1.0], &[p2(20), -p2(20)], 147, -0.125),
        (&[fb(0x0000_0200)], &[p2(100)], 227, p2(-40)),
        (&[fb(0x0000_0200), f32::MAX], &[p2(100), 0.0], 227, p2(-40)),
        (&[fb(0x8000_0001)], &[p2(127)], 247, -p2(-22)),
        (&[a * (1.0 - p2(-23)), a], &[b, -b], 247, -p2(-23)),
    ];
    for &(xs, ws, eb, want) in cs {
        assert_eq!(dl_dot_blocks(&[(xs, ws, eb)], false), want);
    }
    assert!(((3.0f32 - 1.0 + 2.0) * p2(126)).is_infinite() && (p2(26) + 1.0) == p2(26));
    assert!((p2(127) + p2(127)).is_infinite() && (-p2(110)).mul_add(65536.0, p2(127)) == p2(126));
    for (x0, x1, x2, wv, eb, y, fp_only) in [
        (-p2(26), p2(26), 1.0, 1.0, 121u8, 1.0, false),
        (-p2(119), p2(119), p2(119), 256.0, 135, p2(127), false),
        (p2(119), p2(119), -1.5 * p2(119), 256.0, 129, p2(126), false),
        (p2(119), p2(119), -1.5 * p2(119), 256.0, 135, p2(126), true),
        (-p2(126), p2(126), p2(100), p2(-126), 1, p2(-26), true),
        (-p2(5), p2(5), p2(-21), p2(120), 247, p2(99), true),
    ] {
        let (mut bx, mut bw) = ([0.0f32; 32], [0.0f32; 32]);
        (bx[0], bx[16], bw[0], bw[16]) = (x1, x2, wv, wv);
        let blks = [(&[x0][..], &[wv][..], eb), (&bx, &bw, eb)];
        assert!(fp_only || dl_dot_blocks(&blks, false) == y);
        assert_eq!(dl_dot_blocks(&blks, true), y);
    }
    let (mut btx, mut btw) = ([0.0f32; 32], [0.0f32; 32]);
    (btx[0], btx[16], btw[0], btw[16]) = (p2(-103), p2(-123), b, p2(114));
    assert!((p2(81) + p2(55)) == p2(81) && (p2(54) + p2(81)) == p2(81));
    for (eb, fp) in [(241u8, false), (247, true)] {
        let blks = [(&[-p2(-103)][..], &[b][..], eb), (&btx, &btw, eb)];
        assert_eq!(dl_dot_blocks(&blks, fp), p2(-9));
    }
    (btx[0], btx[16], btw[0], btw[16]) = (p2(-103), -p2(-103), b, b);
    let mb = [
        (&btx[..], &btw[..], 241u8),
        (&[p2(-10)][..], &[1.0][..], 121),
    ];
    assert_eq!(dl_dot_blocks(&mb, false), p2(-10));
    assert!((-126..=127).all(|e| dl_ovf_s1(p2(e), p2(e)) == (true, 1.0)));
    let (s127, mn) = (p2(127), f32::MIN_POSITIVE);
    assert_eq!(
        (dl_ovf_s1(-s127, s127), dl_ovf_s1(2.0, s127)),
        ((true, -1.0), (true, mn))
    );
    assert!(!dl_ovf_s1(1.0, s127).0 && dl_ovf_s1(f32::MAX, s127).1 * s127 == f32::MAX);
    let bad = [p2(-128), 0.0, -1.0, f32::INFINITY, f32::NAN];
    assert!(bad.iter().all(|&s| !dl_ovf_s1(1.0, s).0));
    for (x0, w0, e0, x1, w1, e1, fp, y) in [
        (p2(6), p2(-126), 1u8, 0.0, b, 247u8, true, p2(-120)),
        (1.0, p2(100), 227, 0.0, p2(-126), 1, true, p2(100)),
        (1.0, 1.0, 127, p2(-103), p2(-126), 1, true, 1.0),
        (1.0, p2(64), 191, p2(-103), b, 241, false, p2(64)),
        (1.0, p2(80), 207, p2(-103), b, 247, true, p2(80)),
    ] {
        let blks = [(&[x0][..], &[w0][..], e0), (&[x1][..], &[w1][..], e1)];
        assert_eq!(dl_dot_blocks(&blks, fp), y);
    }
    let (rows, form) = ([Dim::bounded(Rows, 256)], named("mxint8").unwrap());
    for bf16 in [false, true] {
        let af = if bf16 { BF16_FORM } else { F32_FORM };
        let dev = spark_dev(Pins::all(form).activations(af).outputs(af));
        let dsk = with_knobs(dev.clone(), "fast_mm_mxfp8_sk", &["splits=2"]).favoring("fast_mm");
        for &(n, k) in &[(2048u64, 4096u64), (4096, 2048), (10256, 4096)] {
            let g = opt_bf16_x(linear(&rows, k, n), bf16);
            for m in [16u64, 17, 32, 33, 64, 65] {
                let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
                if m <= 64 {
                    let tag = ["r16", "r32", "r64"][usize::from(m > 16) + usize::from(m > 32)];
                    let s = &p.steps[0];
                    assert!(step_entry(s).starts_with(&format!("tessera_mm_mxfp8_{tag}")));
                    let t = step_text(s);
                    assert!(t.contains("W_I8") && t.contains("fg_w8_scaled"));
                    assert_eq!(t.contains("#define X_BF16 1"), bf16);
                } else {
                    assert!(has_fixed(&p, "tessera_mm_mxi8"));
                }
            }
            for &(m, w) in &[(32u64, "r32_sk"), (40, "r64_sk")] {
                let p = lower(&g, 0, &[(Rows, m)], &dsk).unwrap();
                assert_eq!(step_entry(&p.steps[0]), format!("tessera_mm_mxfp8_{w}"));
            }
        }
    }
    // Pre-SM80 keeps 16-row MXINT8 cap for BF16 range.
    let bp = Pins::all(form).activations(BF16_FORM).outputs(BF16_FORM);
    let d = |c| Device::default().on(c).pinned(bp.clone());
    let sm75 = d(cuda_sized("sm_75", "T4", 40, 320e9, Some(false)));
    let sm80 = d(cuda_sized("sm_80", "A100", 108, 1555e9, Some(false)));
    let gb = opt_bf16_x(linear(&rows, 4096, 2048), true);
    for m in [17u64, 40] {
        let p75 = lower(&gb, 0, &[(Rows, m)], &sm75).unwrap();
        let p80 = lower(&gb, 0, &[(Rows, m)], &sm80).unwrap();
        assert!(has_fixed(&p75, "tessera_mm_mxi8"));
        assert!(step_entry(&p80.steps[0]).starts_with("tessera_mm_mxfp8_r"));
    }
    let Some(set) = cuda_settings() else { return };
    let (mut rng, live) = (Noise(0x4C1F_F121), Device::guess(&set).pinned(bp));
    for &(n, k) in &[(80u64, 4096u64), (2048, 4096), (4096, 2048), (10256, 4096)] {
        let (bg, g) = (linear(&rows, k, n), opt_bf16_x(linear(&rows, k, n), true));
        let raw: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.25).collect();
        let w = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&raw));
        for m in [1u64, 3, 8, 16, 17, 32, 33, 64] {
            let xs: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.5).collect();
            let xr = Tensor::f32(vec![m as usize, k as usize], BF16_FORM.roundtrip(&xs));
            let want = ref_out(&bg, from_ref(&w), from_ref(&xr));
            let xg = act_in(vec![m as usize, k as usize], &xs, true);
            let pl = lower(&g, 0, &[(Rows, m)], &live).unwrap();
            assert_close(
                &want,
                &gpu_out(pl, &set, &[&w], &[xg]),
                0.9995,
                2e-1,
                "mxint8",
            );
        }
    }
}

#[test]
fn mxint8_range_f32() {
    let (form, fp8) = (named("mxint8").unwrap(), named("mxfp8").unwrap());
    let (p2, fb) = (|e: i32| 2.0f32.powi(e), f32::from_bits);
    let (w2, w10, w12, wn, a2) = (p2(20), p2(100), p2(126), p2(-126), 448.0 * 256.0);
    let (aw, p_w2) = (448.0 * wn, [(0, w2), (1, -w2), (2, 127.0 * w2)]);
    let p_256 = [(0, 256.0), (1, a2), (32, 256.0), (33, a2), (48, 256.0)];
    let p_wn = [(0, wn), (1, aw), (32, wn), (33, aw), (48, wn)];
    let p_tc = [(0, p2(120)), (32, p2(120)), (48, p2(114))];
    let p_mb = [(0, p2(120)), (16, p2(120)), (32, 1.0)];
    type Pt = (usize, f32);
    type Case<'a> = (u8, usize, bool, &'a [Pt], &'a [Pt], f32);
    let pks: &[(bool, &[Pt], &[u8])] = &[
        (false, &[(0, 1.0), (32, 1.0), (48, 1.0)], &[121, 64]),
        (false, &[(0, 1.0), (1, 127.0 / 16.0)], &[123, 16]),
        (false, &[(0, 1.0), (1, -1.0), (2, 127.0)], &[127, 1, 0xFF]),
        (false, &[(0, 0.5), (1, 63.5)], &[126, 1]),
        (true, &[(0, wn * p2(-9)), (1, aw)], &[1, 0x01, 0x7E]),
        (false, &p_w2, &[147, 1, 0xFF, 127]),
        (false, &[(0, w10), (2, 127.0 * w10)], &[227, 1, 0, 127]),
        (false, &[(0, 2.0), (1, 254.0)], &[128, 1, 127]),
        (false, &[(0, w12), (1, w12), (2, w12)], &[247, 64, 64, 64]),
        (true, &[(0, 0.5), (1, 112.0)], &[125, 0x40, 0x7E]),
        (true, &p_256, &[135, 0x38, 0x7E]),
        (false, &[(0, 256.0), (32, 256.0), (48, 256.0)], &[129, 64]),
        (true, &p_wn, &[1, 0x38, 0x7E]),
        (false, &p_tc, &[241, 64]),
        (false, &p_mb, &[241, 64]),
    ];
    for &(fp, pts, want) in pks {
        let mut b = [0.0f32; 32];
        pts.iter()
            .filter(|&&(i, _)| i < 32)
            .for_each(|&(i, v)| b[i] = v);
        assert_eq!(&(if fp { fp8 } else { form }).pack(&b)[..want.len()], want);
    }
    let (mut bt1, mut bx1) = ([0.0f32; 32], [0.0f32; 32]);
    (bt1[0], bt1[16], bx1[0], bx1[16]) = (p2(120), p2(114), w12, w10);
    let (pk1, rx1) = (form.pack(&bt1), fp8.roundtrip(&bx1));
    let rb = BF16_FORM.roundtrip(&bx1);
    assert_eq!((pk1[0], pk1[1], pk1[17]), (241, 64, 1));
    assert_eq!((rx1[0], rx1[16], rb[16]), (w12, 0.0, w10));
    assert_eq!((p2(-9) * p2(15) * wn, 0.5 * p2(127)), (p2(-120), w12));
    let (rows, k0) = ([Dim::bounded(Rows, 64)], &["mxint8_bf16_x=0"]);
    let gf = linear(&rows, 512, 80);
    let ge4 = opt_bf16_x(linear(&rows, 512, 80), true);
    let fp8_p = Pins::all(fp8).activations(BF16_FORM);
    let no_sk = |d| with_knobs(d, "fast_mm_mxfp8_sk", &["splits=1"]).favoring("fast_mm");
    let df = no_sk(with_knobs(spark_dev(Pins::all(form)), "fast_mm_mxfp8", k0));
    let db = no_sk(spark_dev(Pins::all(form).activations(BF16_FORM)));
    let de4 = no_sk(spark_dev(fp8_p.clone()));
    let a100 = cuda_sized("sm_80", "A100", 108, 1555e9, Some(false));
    let d8 = no_sk(Device::default().on(a100).pinned(fp8_p.clone()));
    let chk_pp = |src: &str, arch: u32, want: [usize; 5]| {
        let (da, p) = (format!("-D__CUDA_ARCH__={arch}"), Stdio::piped);
        let mut c = Command::new("cc");
        c.args(["-E", "-P", "-x", "c++", &da, "-"])
            .stdin(p())
            .stdout(p());
        let mut ch = c.spawn().unwrap();
        ch.stdin.take().unwrap().write_all(src.as_bytes()).unwrap();
        let out = ch.wait_with_output().unwrap();
        assert!(out.status.success());
        let s = String::from_utf8(out.stdout).unwrap();
        let pats = "fg_mx64_sub_mma,dl_ovf_fold(,dl_ovf_fold<false>(,mma::mma_mx8(,xw >> 4u";
        let got: Vec<_> = pats.split(',').map(|q| s.matches(q).count()).collect();
        assert_eq!(got, want);
    };
    for &(m, w) in &[(32u64, "r32"), (33, "r64")] {
        let want = format!("tessera_mm_mxfp8_{w}");
        let we = format!("{want}{}", if m == 33 { "_dbuf" } else { "" });
        let lw = |g, d| lower(g, 0, &[(Rows, m)], d).unwrap().steps.remove(0);
        let st = [lw(&gf, &df), lw(&ge4, &db), lw(&ge4, &de4), lw(&ge4, &d8)];
        let [t, tb, te, t8] = st.each_ref().map(step_text);
        assert!(step_entry(&st[0]) == want && step_entry(&st[1]) == want);
        assert!(step_entry(&st[2]) == we && step_entry(&st[3]) == want);
        let d = |s: &str, p| s.contains(p);
        assert!(d(t, "#define W_I8 1") && !d(t, "#define X_BF16 1"));
        assert!(d(tb, "#define W_I8 1") && d(tb, "#define X_BF16 1"));
        assert!(!d(te, "#define W_I8") && d(te, "#define X_BF16 1"));
        assert_eq!(d(te, "#define MM_MX_W8A16 1"), m == 32);
        assert!(!d(t8, "#define W_I8") && !d(t8, "#define MM_MX_W8A16"));
        assert!(d(t8, "#define X_BF16 1"));
        chk_pp(t, 1210, [3, 3, 2, 0, 1]);
        chk_pp(t, 800, [3, 3, 2, 0, 1]);
        chk_pp(tb, 1210, [2, 3, 1, 0, 0]);
        let ew = [[0, 1, 0, 2, 0], [0, 2, 0, 1, 0]][usize::from(m == 32)];
        chk_pp(te, 1210, ew);
        chk_pp(t8, 800, [2, 3, 1, 0, 0]);
    }
    let Some(set) = cuda_settings() else { return };
    let exec = |g: &Graph, m: u64, d: &Device, w: &Tensor, x: Tensor, fp: bool| {
        let p = lower(g, 0, &[(Rows, m)], d).unwrap();
        let e = step_entry(&p.steps[0]);
        let nat = fp && e == "tessera_mm_mxfp8_r64_dbuf";
        let r64 = e == "tessera_mm_mxfp8_r64" || nat;
        assert!((m == 32 && e == "tessera_mm_mxfp8_r32") || (m != 32 && r64));
        (nat, gpu_out(p, &set, &[w], &[x]))
    };
    let (big, eps, gd) = (p2(125), p2(-10), Device::guess(&set));
    let bbf = gd.clone().pinned(Pins::all(form).activations(BF16_FORM));
    let sk = [(32, "splits=1", "r32"), (32, "splits=2", "r32_sk")];
    let sk2 = [(40, "splits=1", "r64"), (40, "splits=2", "r64_sk")];
    for &(n, k) in &[(80u64, 4096u64), (2048, 4096)] {
        let g = opt_bf16_x(linear(&rows, k, n), true);
        let mut wr = vec![0.0f32; (n * k) as usize];
        (wr[0], wr[1]) = (1.0, 127.0 / 16.0);
        let w = Tensor::f32(vec![n as usize, k as usize], form.roundtrip(&wr));
        for (m, sp, tag) in sk.into_iter().chain(sk2) {
            let d = with_knobs(bbf.clone(), "fast_mm_mxfp8_sk", &[sp]).favoring("fast_mm");
            let p = lower(&g, 0, &[(Rows, m)], &d).unwrap();
            assert_eq!(step_entry(&p.steps[0]), format!("tessera_mm_mxfp8_{tag}"));
            let mut xr = vec![0.0f32; (m * k) as usize];
            xr[0] = big;
            let x = act_in(vec![m as usize, k as usize], &xr, true);
            let got = gpu_out(p, &set, &[&w], &[x]);
            assert!(got[0] == big && got[1..].iter().all(|&v| v == 0.0));
        }
    }
    let fd = gd.clone().pinned(Pins::all(form));
    let lf = no_sk(with_knobs(fd, "fast_mm_mxfp8", k0));
    let (lb, de) = (no_sk(bbf), no_sk(gd.pinned(fp8_p)));
    let mk_w = |&(fp, pts, _): &(bool, &[Pt], &[u8])| {
        let mut r = vec![0.0f32; 80 * 512];
        pts.iter().for_each(|&(i, v)| r[i] = v);
        Tensor::f32(vec![80, 512], (if fp { fp8 } else { form }).roundtrip(&r))
    };
    let ws: Vec<_> = pks.iter().map(mk_w).collect();
    let mk_x = |m: usize, b: bool, pts: &[Pt], ex: &[Pt]| {
        let (mut r, o) = (vec![0.0f32; m * 512], (m - 1) * usize::from(b) * 512);
        pts.iter().for_each(|&(c, v)| (r[c], r[o + c]) = (v, v));
        ex.iter().for_each(|&(c, v)| r[c] = v);
        r
    };
    let (x9, xm, x0, x1) = (p2(119), -(1.0 + p2(-22)), fb(0x0000_0200), fb(0x7EFF_FFFF));
    let xc1 = [(0, -p2(26)), (32, p2(26)), (48, 1.0)];
    let xtc = [(0, -p2(-103)), (32, p2(-103)), (48, p2(-123))];
    let xmb = [(0, p2(-103)), (16, -p2(-103)), (32, p2(-10))];
    let xeo = [(0, x9), (32, x9), (48, -1.5 * x9)];
    let xnc = [(0, -w12), (32, w12), (48, w10)];
    let cases: &[Case<'_>] = &[
        (0, 3, false, &[(0, f32::MAX)], &[], f32::MAX * 0.5),
        (0, 5, true, &[(0, 1.0 - p2(-23)), (1, 1.0)], &[], -0.125),
        (0, 6, true, &[(0, x0)], &[(1, f32::MAX)], p2(-40)),
        (0, 7, true, &[(0, x1)], &[], f32::MAX),
        (0, 8, true, &[(0, 3.0), (1, xm), (2, 2.0)], &[], f32::MAX),
        (0, 0, true, &xc1, &[], 1.0),
        (0, 13, true, &xtc, &[], p2(-9)),
        (0, 14, true, &xmb, &[], p2(-10)),
        (1, 11, true, &xeo, &[], p2(126)),
        (2, 4, false, &[(0, p2(15))], &[], p2(-120)),
        (2, 9, false, &[(0, p2(127))], &[], w12),
        (2, 10, true, &[(0, -x9), (32, x9), (48, x9)], &[], p2(127)),
        (2, 10, true, &xeo, &[], p2(126)),
        (2, 12, true, &xnc, &[], p2(-26)),
    ];
    for m in [32usize, 33] {
        let xr = mk_x(m, true, &[(0, 1.0 + eps), (1, 1.0)], &[]);
        let x = Tensor::f32(vec![m, 512], xr);
        let want = ref_out(&gf, from_ref(&ws[2]), from_ref(&x));
        let (_, got) = exec(&gf, m as u64, &lf, &ws[2], x, false);
        assert!((got[0] - eps).abs() <= 1e-6 && (got[(m - 1) * 80] - eps).abs() <= 1e-6);
        assert_close(&want, &got, 0.9999, 1e-5, &format!("f32 cancel m={m}"));
        for &(md, wi, b, p, e, y) in cases {
            let xr = mk_x(m, b, p, e);
            let x = act_in(vec![m, 512], &xr, md > 0);
            let (g, d) = [(&gf, &lf), (&ge4, &lb), (&ge4, &de)][usize::from(md)];
            let (nat, got) = exec(g, m as u64, d, &ws[wi], x, md == 2);
            let t = (m - 1) * 80;
            let ok = |(i, &v): (usize, &f32)| i == 0 || (b && i == t) || v == 0.0;
            if nat && wi == 12 {
                let xq = Tensor::f32(vec![m, 512], fp8.roundtrip(&xr));
                let qr = ref_out(&gf, from_ref(&ws[wi]), from_ref(&xq));
                assert!(qr[0] == 0.0 && got == qr);
            } else {
                assert!(got[0] == y && (!b || got[t] == y) && got.iter().enumerate().all(ok));
            }
        }
    }
}
