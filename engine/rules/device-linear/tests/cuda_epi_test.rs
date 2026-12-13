//! CUDA sigmoid/tanh, gated epilogue, and 128x128 BF16 matmul tests.
mod common;
use common::{
    cuda_plat, cuda_platform, device_run, draw, floats_weight, packed_weight, parity, same,
};
use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_graph::{Act, Dim, DimName::Rows, F16, Graph, Stage};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, Load as Stored, named};
use tessera_lower::{Device, Pins, Platform, Settings, Site, Weight, lower};
use tessera_mem::trellis;
use tessera_testkit::graphs::{linear, with_bf16_x, with_epi, with_stage};
use tessera_testkit::{Noise, cosine_f32, x_pair};
fn gated_graph(k: u64, n: u64, act: Option<Act>, gated: bool) -> Graph {
    let base = linear(&[Dim::bounded(Rows, 4096)], k, n);
    let Some(act) = act else { return base };
    let g = with_stage(base, Stage::Act(act), None);
    let ty = g.nodes[g.entries[0].outputs[0].node.0 as usize].ty.clone();
    match gated {
        true => with_stage(g, Stage::Mul, Some(ty)),
        false => g,
    }
}
#[test]
fn cuda_epi_selection() {
    let mut cuda = cuda_plat("sm_120", 188, 1792e9, 99 * 1024);
    (cuda.name, cuda.row.as_mut().unwrap().mxfp8_tile) = ("RTX PRO 6000".into(), None);
    let pins = Pins::default().pin("w", BF16_FORM);
    let dev = Device::default().on(cuda.clone()).pinned(pins.clone());
    let (sig, tan) = (Act::Sigmoid, Act::Tanh);
    let check_epi = |k, n, m, act, gated| {
        let w = match m {
            1 => "fast_gemv_bf16",
            _ => "fast_mm_bf16",
        };
        let plan = lower(&gated_graph(k, n, Some(act), gated), 0, &[(Rows, m)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(names[0].starts_with(w) && !names.iter().any(|nm| nm.starts_with("map")));
    };
    for m in [1, 4, 64] {
        check_epi(2304, 3072, m, sig, true);
        check_epi(2304, 128, m, sig, false);
    }
    check_epi(1024, 64, 1, sig, true);
    for gated in [true, false] {
        check_epi(256, 2304, 1, tan, gated);
        check_epi(64, 2304, if gated { 4 } else { 64 }, tan, gated);
    }
    let mut sm86 = cuda.clone();
    (sm86.arch, sm86.units, sm86.bandwidth) = ("sm_86".into(), 82, 936e9);
    let d86 = Device::default().on(sm86).pinned(pins.clone());
    (cuda.limits.group_bytes, cuda.limits.dynamic_group_bytes) = (32 * 1024, 0);
    let sdev = Device::default().on(cuda).pinned(pins);
    let big = "tessera_mm_bf128x128";
    let (wide, tall) = ("tessera_mm_bf128", "tessera_mm_bf64");
    let check_ent = |k, n, m, act, g, xb, d, want| {
        let b = gated_graph(k, n, act, g);
        let gr = if xb { with_bf16_x(b) } else { b };
        let plan = lower(&gr, 0, &[(Rows, m)], d).unwrap();
        assert_eq!(plan.steps[0].kernel.source().entry(), want);
    };
    check_ent(320, 10240, 4096, Some(sig), true, true, &dev, big);
    check_ent(2560, 6144, 4096, None, false, true, &dev, big);
    check_ent(2560, 6144, 4096, None, false, false, &dev, wide);
    check_ent(256, 256, 2048, None, false, true, &dev, wide);
    check_ent(512, 4304, 192, None, false, true, &dev, wide);
    check_ent(512, 256, 4096, None, false, true, &sdev, tall);
    for n in [256, 336, 480] {
        check_ent(256, n, 4096, None, false, true, &dev, big);
        check_ent(256, n, 4096, None, false, false, &dev, tall);
    }
    for (k, n) in [(2048, 8192), (2048, 4096), (4096, 2048), (2048, 512)] {
        check_ent(k, n, 2048, None, false, false, &d86, wide);
    }
    let gb10 = cuda_plat("sm_121", 48, 273e9, 99 * 1024);
    let d121 = Device::default()
        .on(gb10.clone())
        .pinned(Pins::default().pin("w", BF16_FORM));
    check_ent(6144, 128, 4096, None, false, true, &d121, wide);
    check_ent(6144, 256, 4096, None, false, true, &d121, wide);
    check_ent(6144, 512, 4096, None, false, true, &d121, big);
    // Tall CNN 1x1 conv (6400x256x1024) stays on fast_mm_bf16 on GB10.
    let g_cnn = linear(&[Dim::bounded(Rows, 6400)], 1024, 256);
    let p_cnn = lower(&g_cnn, 0, &[(Rows, 6400)], &d121).unwrap();
    assert_eq!(p_cnn.steps[0].kernel.name(), "fast_mm_bf16");
    // Native F16 activation IO selects fast_mm_f16 with X_F16/Y_F16.
    let f16_form = named("f16").unwrap();
    let d_f16 = Device::default().on(gb10).pinned(
        Pins::default()
            .pin("w", f16_form)
            .activations(f16_form)
            .outputs(f16_form),
    );
    let p_f16 = lower(&g_cnn, 0, &[(Rows, 6400)], &d_f16).unwrap();
    assert_eq!(p_f16.steps[0].kernel.name(), "fast_mm_f16");
}
#[test]
fn cuda_epi_gpu_parity() {
    let Some((set, plat)) = cuda_platform() else {
        return;
    };
    let mut rng = Noise(0xC0DA_E110);
    let (sig, tan) = (Some(Act::Sigmoid), Some(Act::Tanh));
    let bf128 = "tessera_mm_bf128x128";
    let big = Some(bf128);
    let mut check = |k, n, m, act, gated, (xb, yb), we: Option<&str>| {
        let base = gated_graph(k, n, act, gated);
        let g = match xb {
            true => with_bf16_x(base.clone()),
            false => base.clone(),
        };
        let mut pins = Pins::default().pin("w", BF16_FORM);
        if yb {
            pins = pins.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM);
        }
        let dev = Device::default().on(plat.clone()).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        if let Some(w) = we {
            assert_eq!(plan.steps[0].kernel.source().entry(), w, "{k}x{n}x{m}");
        }
        let w = packed_weight(BF16_FORM, vec![n as usize, k as usize], &mut rng);
        let mut ins = vec![x_pair(m as usize, k as usize, xb, &mut rng)];
        if gated {
            ins.push(same(vec![m as usize, n as usize], 0.5, &mut rng));
        }
        let (cos, _) = parity(&set, plan, &base, &[w], &ins, yb);
        assert!(cos > 0.9999, "{k}x{n}x{m}");
    };
    let ff = (false, false);
    for m in [1, 4, 64] {
        check(2304, 128, m, sig, false, ff, None);
    }
    for m in [1, 4] {
        check(2304, 3072, m, sig, true, ff, None);
    }
    for k in [2304, 256] {
        check(k, 24, 8, sig, false, ff, None);
    }
    for g in [true, false] {
        check(256, 512, 1, tan, g, ff, None);
        check(64, 256, if g { 4 } else { 64 }, tan, g, ff, None);
    }
    check(1024, 64, 1, sig, true, ff, None);
    check(256, 512, 64, sig, true, ff, None);
    check(16, 1024, 768, None, false, (true, false), big);
    check(32, 1024, 768, sig, true, (true, true), big);
    check(48, 768, 1024, None, false, (false, true), None);
    check(48, 1024, 768, None, false, (true, true), big);
    check(96, 1280, 773, None, false, (true, false), big);
    check(160, 1040, 773, None, false, (true, true), big);
    check(192, 1040, 773, sig, true, (true, true), big);
    check(208, 1280, 1024, None, false, (true, true), big);
    check(320, 2048, 513, sig, true, (true, false), big);
    check(512, 1408, 2048, None, false, (true, true), big);
    // Multi-strip serpentine swizzle parity for M-strip and N-strip.
    let sp = Pins::default()
        .pin("w", BF16_FORM)
        .site(Site::Matmul, BF16_FORM)
        .outputs(BF16_FORM);
    let sdev = Device::default().on(plat).pinned(sp);
    for (k, n, m) in [(6144usize, 1152usize, 1157usize), (6144, 1168, 1152)] {
        let g = with_bf16_x(gated_graph(k as u64, n as u64, None, false));
        let plan = lower(&g, 0, &[(Rows, m as u64)], &sdev).unwrap();
        assert_eq!(plan.steps[0].kernel.source().entry(), bf128);
        let (wu, w) = packed_weight(BF16_FORM, vec![n, k], &mut rng);
        let (xr, xg) = x_pair(m, k, true, &mut rng);
        let got = device_run(&set, plan, &[&w], &[&xg]);
        let wu = wu.floats().unwrap();
        let (xu, gv) = (xr.floats().unwrap(), got[0].floats().unwrap());
        let (mut gs, mut ws) = (Vec::new(), Vec::new());
        for (by, bx) in
            (0..m.div_ceil(128)).flat_map(|by| (0..n.div_ceil(128)).map(move |bx| (by, bx)))
        {
            let (r, c) = ((by * 128 + 37).min(m - 1), (bx * 128 + 53).min(n - 1));
            gs.push(gv[r * n + c]);
            ws.push((0..k).map(|t| xu[r * k + t] * wu[c * k + t]).sum::<f32>());
        }
        let want = BF16_FORM.roundtrip(&ws);
        assert!(cosine_f32(&gs, &want) > 0.9999, "{k}x{n}x{m}");
    }
}
fn dense_parity(
    set: &Settings,
    platform: &Platform,
    form: &'static dyn Stored,
    w: (Tensor, Weight),
    shape: (u64, u64, u64, u8, bool, bool),
    want_entry: Option<&str>,
    rng: &mut Noise,
) {
    let (k, n, m, mode, x_bf16, y_bf16) = shape;
    let base_g = with_epi(linear(&[Dim::bounded(Rows, 2048)], k, n), mode);
    let mut g = base_g.clone();
    if x_bf16 {
        g = with_bf16_x(g);
    }
    let mut pins = Pins::all(form);
    if (mode & 16) != 0 {
        pins = pins.pin("bias", BF16_FORM);
    }
    if y_bf16 {
        pins = pins.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM);
    }
    let dev = Device::default().on(platform.clone()).pinned(pins);
    let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
    let tag = format!("{} {m}x{n}x{k} m={mode} x={x_bf16} y={y_bf16}", form.name());
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let ok = |&nm: &&str| nm != "map" && !nm.contains("widen") && !nm.contains("narrow");
    assert!(names.iter().all(ok), "{tag}: {names:?}");
    if let Some(want) = want_entry {
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.source().entry(), want);
    }
    let (mu, nu) = (m as usize, n as usize);
    let (mut ins, mut ws) = (vec![x_pair(mu, k as usize, x_bf16, rng)], vec![w]);
    if matches!(mode & 15, 2 | 6 | 7 | 8) {
        if (mode & 16) != 0 {
            let bias = BF16_FORM.roundtrip(&draw(nu, 0.25, rng));
            let packed = Weight::Packed(BF16_FORM, BF16_FORM.pack(&bias));
            ws.push((Tensor::f32(vec![nu], bias), packed));
        } else {
            ins.push(same(vec![nu], 0.25, rng));
        }
    }
    if matches!(mode & 15, 1 | 3 | 8) {
        ins.push(same(vec![mu, nu], 0.5, rng));
    }
    let (cos, _) = parity(set, plan, &base_g, &ws, &ins, y_bf16);
    assert!(cos >= 0.99999, "{tag}: cos={cos}");
}
#[test]
fn cuda_dense_parity() {
    let Some((set, plat)) = cuda_platform() else {
        return;
    };
    let mut rng = Noise(0xC0DA_4304);
    for &(fname, k, n, m, mode, x_bf16, y_bf16) in &[
        ("bf16", 4304u64, 1152u64, 16u64, 2u8 | 16, false, false),
        ("bf16", 1536, 1024, 16, 8 | 16, true, true),
        ("bf16", 4304, 1152, 64, 0, false, false),
        ("bf16", 1152, 4304, 40, 6 | 16, true, false),
        ("bf16", 1152, 4304, 64, 7, false, true),
        ("bf16", 512, 4304, 192, 6 | 16, false, false),
        ("bf16", 1024, 2048, 256, 8 | 16, true, true),
        ("int4_g32", 1024, 512, 16, 0, false, false),
        ("int4_g32", 2048, 1024, 64, 1, true, true),
        ("int4_g32", 1024, 1024, 40, 3, false, false),
        ("int4_g32", 1024, 2048, 128, 8 | 16, true, false),
        ("f16", 1024, 1024, 1, 8, false, false),
        ("f16", 1024, 1024, 64, 2, false, false),
        ("f16", 1024, 1024, 1024, 0, false, false),
    ] {
        let form = named(fname).unwrap();
        let w = floats_weight(form, vec![n as usize, k as usize], 0.5, &mut rng);
        let want = (fname == "bf16" && m >= 192).then_some("tessera_mm_bf128");
        let want = want.or((fname == "f16" && m < 1024).then_some("tessera_mm_bf64"));
        let want = want.or((fname == "f16").then_some("tessera_mm_bf128x128"));
        let sh = (k, n, m, mode, x_bf16, y_bf16);
        dense_parity(&set, &plat, form, w, sh, want, &mut rng);
    }
}
#[test]
fn cuda_trellis_parity() {
    let Some((settings, platform)) = cuda_platform() else {
        return;
    };
    let mut rng = Noise(0xC0DA_7731);
    let [rot, plain] = ["trellis_k4_rot", "trellis_k4"].map(|s| named(s).unwrap());
    let sc = |i| F16::from(1.0 + (i % 7) as f32 / 8.0).0.to_le_bytes();
    for &(k, n, m, side, mode, x_bf16, y_bf16, turned) in &[
        (128usize, 512usize, 1u64, 0u32, 2u8 | 16, true, true, true),
        (512, 512, 4, 0, 7 | 16, true, false, true),
        (512, 512, 12, 2, 8 | 16, true, true, true),
        (128, 512, 4, 0, 3, false, false, true),
        (128, 512, 1, 0, 2, false, false, false),
        (512, 512, 8, 0, 8 | 16, false, false, false),
        (512, 512, 24, 0, 0, false, false, true),
        (512, 512, 24, 0, 0, true, true, true),
        (1024, 512, 52, 0, 0, false, false, true),
        (1024, 512, 64, 0, 6 | 16, true, true, true),
        (512, 512, 64, 2, 7, false, false, true),
        (1024, 2048, 65, 0, 8 | 16, true, false, true),
        (512, 2048, 128, 2, 8 | 16, false, true, true),
        (512, 512, 128, 0, 3, true, true, true),
        (256, 2048, 192, 0, 1, false, false, true),
    ] {
        let form = if turned { rot } else { plain };
        let entries: Vec<u8> = (0..n * k / 2).map(|_| (rng.word() & 0xFF) as u8).collect();
        let mut bytes = trellis::packed(k, n, side, &entries);
        if turned {
            bytes.extend((0..k + n).flat_map(sc));
        }
        let u = Tensor::f32(vec![n, k], form.unpack_all(&bytes));
        let w = (u, Weight::Packed(form, bytes));
        let sh = (k as u64, n as u64, m, mode, x_bf16, y_bf16);
        dense_parity(&settings, &platform, form, w, sh, None, &mut rng);
    }
}
