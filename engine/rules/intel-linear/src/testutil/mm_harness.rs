//! Intel Xe2 DPAS matmul lowering and parity bodies.

use std::path::Path;
use std::process::Command;

use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{self, Context, Rows, Segments, Seqs};
use tessera_graph::{Act, Dim, Graph, Stage};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Compute, Plan, Shape, Source, lower};
use tessera_run::open;
use tessera_testkit::graphs::{gqa_attend_rows, linear, with_bf16_x, with_stage};
use tessera_testkit::{Noise, cosine_f32, freeze_local_rows, max_abs_diff};

use super::gemv_harness::{CL_SHIM, HOST_RT, cpu_parity};
use super::{Device, Pins, b70_platform, check_linear_parity, has_prefix, intel_gpu};

const FORMS: &[&str] = &["bf16", "f16", "fp8", "int4_g32", "q4_0", "q8_0", "mxfp8"];

/// Every form picks the XMX tile above its row floor.
pub fn xe2_selection() {
    let plat = b70_platform();
    let g = linear(&[Dim::bounded(Rows, 2048)], 256, 256);
    for fname in FORMS {
        let pins = Pins::all(named(fname).unwrap());
        let dev = Device::default().on(plat.clone()).pinned(pins);
        let bf16 = dev.clone().with_compute(Compute::Bf16);
        for m in [17u64, 32, 128] {
            assert!(has_prefix(&g, &[(Rows, m)], &bf16, "intel_mm_"), "{fname}");
        }
        let below = 16u64;
        assert!(
            !has_prefix(&g, &[(Rows, below)], &bf16, "intel_mm_"),
            "{fname} at m={below}"
        );
        let ex = dev.with_compute(Compute::Exact);
        assert!(!has_prefix(&g, &[(Rows, 64)], &ex, "intel_mm_"), "{fname}");
    }
}

/// Knob scopes bind to the owning row.
pub fn xe2_plan_rows_scope() {
    let plat = b70_platform();
    let pins = Pins::all(named("bf16").unwrap());
    let bf16 = Device::default()
        .on(plat.clone())
        .pinned(pins)
        .with_compute(Compute::Bf16);
    let attn = Device::default().on(plat);
    let check = |g: &Graph, d: &[(DimName, u64)], b: &Device, spec: &str, pfx: &str| {
        let mut dev = b.clone();
        dev.knobs.parse(spec).unwrap();
        has_prefix(g, d, &dev, pfx)
    };
    // A `min_m` at rows=64 applies to that scope only.

    // The 32-row plan keeps the default floor of 17.
    let g_mm = freeze_local_rows(linear(&[Dim::bounded(Rows, 128)], 256, 256), 32);
    let (r64, r16) = (&[(Rows, 64)], &[(Rows, 16)]);
    for (r, want) in [(64, false), (32, true)] {
        let s = format!("intel_mm:min_m=64,rows={r},chip=0xe223");
        assert_eq!(check(&g_mm, r64, &bf16, &s, "intel_mm_"), want);
    }
    let g_gemv = freeze_local_rows(linear(&[Dim::bounded(Rows, 64)], 128, 256), 2);
    for (r, want) in [(16, false), (2, true)] {
        let s = format!("intel_gemv:max_m=1,rows={r},chip=0xe223");
        assert_eq!(check(&g_gemv, r16, &bf16, &s, "intel_gemv_"), want);
    }
    let g_attn = freeze_local_rows(
        gqa_attend_rows(&[Dim::bounded(Rows, 64)], [8, 2, 64], 512, 2),
        2,
    );
    let ad = [(Seqs, 2), (Rows, 16), (Context, 512), (Segments, 1)];
    for (r, pfx) in [(16, "intel_attn_pf"), (2, "intel_attn_dec")] {
        let s = format!("intel_attn:prefill_min_rows=2,rows={r},chip=0xe223");
        assert!(check(&g_attn, &ad, &attn, &s, pfx));
    }
}

/// The DPAS tiles match the CPU reference on silicon.
pub fn dpas_hardware_parity() {
    let (settings, plat) = intel_gpu();
    let dev = Device::default().on(plat).with_compute(Compute::Bf16);
    let forms = [
        ("bf16", 0.9999f32),
        ("f16", 0.9999),
        ("fp8", 0.9999),
        ("int4_g32", 0.9999),
        ("q4_0", 0.9999),
        ("q8_0", 0.9999),
        ("mxfp8", 0.9999),
    ];
    let shapes = [
        (19u64, 73usize, 128usize),
        (29, 96, 128),
        (128, 256, 256),
        (256, 2048, 96),
        // Large-M MXFP8 prefill rides the dense DPAS tile.
        (512, 4096, 2048),
    ];
    check_linear_parity(&dev, &settings, "intel_mm_", &forms, &shapes, 42, 512);
    // Check SiLU*mul epilogue fusion on bf16.
    let rows = [Dim::bounded(Rows, 512)];
    let mut draws = Noise(77);
    let form = named("bf16").unwrap();
    let base = linear(&rows, 128, 128);
    let out_ty = base.nodes[base.entries[0].outputs[0].node.0 as usize]
        .ty
        .clone();
    let g = with_stage(
        with_stage(base, Stage::Act(Act::Silu), None),
        Stage::Mul,
        Some(out_ty),
    );
    let plan = lower(&g, 0, &[(Rows, 64)], &dev.pinned(Pins::all(form))).unwrap();
    assert_eq!(plan.steps.len(), 1, "expected fused epilogue");
    let x = Tensor::f32(vec![64, 128], (0..64 * 128).map(|_| draws.draw()).collect());
    let o = Tensor::f32(vec![64, 128], (0..64 * 128).map(|_| draws.draw()).collect());
    let raw: Vec<f32> = (0..128 * 128).map(|_| draws.draw() * 0.5).collect();
    let w = Tensor::f32(vec![128, 128], form.roundtrip(&raw));
    let want = run(&g, std::slice::from_ref(&w), 0, &[x.clone(), o.clone()]).unwrap();
    let mut runner = open(plan, &settings).unwrap();
    runner.load(0, w.view()).unwrap();
    let got = runner.run(&[x.view(), o.view()]).unwrap().remove(0);
    let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
    assert!(cos >= 0.9999, "silu_mul cos={cos}");
}

/// The GEMV tiles match the CPU reference on silicon.
pub fn gemv_hardware_parity() {
    let (settings, plat) = intel_gpu();
    let dev = Device::default().on(plat);
    let forms = [
        ("bf16", 0.99999f32),
        ("f16", 0.99999),
        ("fp8", 0.99999),
        ("f32", 0.99999),
        ("int4_g32", 0.99999),
        ("q4_0", 0.99999),
        ("q8_0", 0.99999),
        ("mxfp8", 0.99999),
    ];
    let shapes = [
        (1u64, 64usize, 512usize),
        (1, 700, 128),
        (1, 4096, 512),
        (2, 128, 256),
    ];
    check_linear_parity(&dev, &settings, "intel_gemv_", &forms, &shapes, 99, 64);
}

fn names(plan: &Plan) -> Vec<String> {
    plan.steps
        .iter()
        .map(|s| s.kernel.name().to_string())
        .collect()
}

/// Lower a bf16 linear to entries and text.
fn mm_bf16_case(m: u64, n: usize, k: usize) -> (String, Vec<String>, String) {
    mm_bf16_case_tuned(m, n, k, &[])
}

/// Like `mm_bf16_case`, with `intel_mm` knobs.
fn mm_bf16_case_tuned(m: u64, n: usize, k: usize, knobs: &[&str]) -> (String, Vec<String>, String) {
    let g = linear(&[Dim::bounded(Rows, m.max(256))], k as u64, n as u64);
    let mut dev = Device::default()
        .on(b70_platform())
        .pinned(Pins::all(named("bf16").unwrap()))
        .with_compute(Compute::Bf16);
    for knob in knobs {
        dev.knobs
            .parse(&format!("intel_mm:{knob},rows={m},chip=0xe223"))
            .unwrap();
    }
    let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
    let names: Vec<String> = names(&plan);
    let step = plan
        .steps
        .iter()
        .find(|s| s.kernel.name().starts_with("intel_mm_bf16"))
        .unwrap_or_else(|| panic!("no intel_mm for m={m} n={n} k={k}: {names:?}"));
    let source = step.kernel.source();
    let Source::Fixed { text, .. } = source else {
        panic!("intel_mm must ship fixed text");
    };
    (
        source.entry().to_string(),
        names,
        text[Backend::Intel].to_string(),
    )
}

/// n=24 prefill rows ride the XMX narrow tiles, never lanes.
pub fn n24_picks_narrow_tiles() {
    let (entry, names, text) = mm_bf16_case(1024, 24, 16_384);
    assert!(
        entry.starts_with("intel_mm_bf16") && entry.ends_with("_r64x32"),
        "n=24 m=1024 got {entry} in {names:?}"
    );
    assert!(
        names.iter().all(|s| s != "lanes_split_bf16"),
        "n=24 fell back to lanes: {names:?}"
    );
    assert!(text.contains("TILE_R64X32"), "{entry} lost its tile define");
    // Above the bf16 floor, a 24-wide n picks R32.

    // The block knobs keep R16x32 reachable for scaled forms.
    let (small, names, _) = mm_bf16_case(17, 24, 16_384);
    assert!(
        small.ends_with("_r32"),
        "m=17 n=24 got {small} in {names:?}"
    );
}

/// Narrow tiles match the CPU reference at n=24.
pub fn n24_tile_parity() {
    let (settings, plat) = intel_gpu();
    let form = named("bf16").unwrap();
    let dev = Device::default()
        .on(plat)
        .with_compute(Compute::Bf16)
        .pinned(Pins::all(form));
    let (rows, mut draws) = ([Dim::bounded(Rows, 1024)], Noise(31));
    for (m, n, k, sfx) in [
        (4usize, 24usize, 128usize, ""),
        (17, 24, 128, "_r32"),
        (64, 24, 16_384, "_r64"),
        (1024, 24, 128, "_r64x32"),
    ] {
        let g = linear(&rows, k as u64, n as u64);
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        let mm = plan
            .steps
            .iter()
            .find(|s| s.kernel.name().starts_with("intel_mm_bf16"));
        if sfx.is_empty() {
            assert!(mm.is_none(), "m={m} must stay below min_m");
        } else {
            let entry = mm.expect("narrow tile").kernel.source().entry().to_string();
            assert!(entry.ends_with(sfx), "m={m} n={n} got {entry}");
        }
        let x = Tensor::f32(vec![m, k], (0..m * k).map(|_| draws.draw()).collect());
        let raw: Vec<f32> = (0..n * k).map(|_| draws.draw() * 0.5).collect();
        let w = Tensor::f32(vec![n, k], form.roundtrip(&raw));
        let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
        let mut r = open(plan, &settings).unwrap();
        r.load(0, w.view()).unwrap();
        let got = r.run(&[x.view()]).unwrap().remove(0);
        let (g0, w0) = (got.floats().unwrap(), want[0].floats().unwrap());
        let (cos, diff) = (cosine_f32(g0, w0), max_abs_diff(g0, w0));
        assert!(
            cos >= 0.99999,
            "m={m} n={n} k={k}: cos={cos} diff={diff:.3e}"
        );
    }
}

/// Check static sb bounds per tile.
pub fn mm_smem_bounds_hold() {
    let text = include_str!("../mm.kernel");
    assert!(
        text.contains("MM_SB_FITS"),
        "kernel lost its sb bounds assert"
    );
    assert!(
        text.contains("local ushort sa[2u * KSTEPS"),
        "kernel lost double-buffered sa"
    );
    assert!(
        text.contains("local uint sb[2u * KSTEPS"),
        "kernel lost double-buffered sb"
    );
    assert!(
        text.contains("local float ss[2u * (BN)]"),
        "kernel lost double-buffered ss"
    );
    let tiles = [
        (128usize, 4usize, 2usize),
        (128, 2, 2),
        (64, 2, 2),
        (64, 4, 1),
        (32, 2, 1),
    ];
    let ksteps = 32 / 16;
    for (bn, wn, tn) in tiles {
        let blocks = ksteps * (bn / 16);
        let top = (ksteps - 1) * (bn / 16) + wn * tn - 1;
        assert!(top < blocks, "bn={bn} reads sb past KSTEPS*BN_BLKS*128");
        assert!((top + 1) * 128 <= blocks * 128, "bn={bn} index overrun");
    }
    for (bm, bn) in [(128, 128), (64, 128), (64, 64), (64, 32), (16, 32)] {
        let bytes = 2 * (ksteps * bm * 16 * 2 + ksteps * 8 * bn * 4 + bn * 4);
        assert!(bytes <= 65_536, "{bm}x{bn} wants {bytes} SLM bytes");
    }
}

/// Digits of each `key: value` field in readelf output.
pub(crate) fn ze_fields(text: &str, key: &str) -> Vec<u32> {
    let mut out = Vec::new();
    let mut at = 0;
    while let Some(i) = text[at..].find(key) {
        let rest = text[at + i + key.len()..].trim_start();
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        if let Ok(v) = digits.parse() {
            out.push(v);
        }
        at += i + key.len();
    }
    out
}

// The budgets cover GRF rows, SLM bytes and scratch spills.

/// Compile one kernel for B70 with ocloc and read `.ze_info`.
pub(crate) fn check_ze_limits(text: &str, tag: &str) {
    let dir = Path::new("/tmp").join(format!("tessera-mm-gate-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let file = dir.join("kernel.cl");
    std::fs::write(&file, text).expect("write kernel");
    let out = dir.join("out");
    std::fs::create_dir_all(&out).expect("out dir");
    let run = Command::new("ocloc")
        .arg("compile")
        .arg("-file")
        .arg(&file)
        .arg("-device")
        .arg("0xe223")
        .arg("-out_dir")
        .arg(&out)
        .arg("-options")
        .arg("")
        .output();
    let Ok(run) = run else {
        eprintln!("ocloc unavailable, skipping the ze gate of {tag}");
        return;
    };
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(!log.contains("Build failed"), "{tag}: ocloc failed:\n{log}");
    for line in log.lines() {
        assert!(
            !line.contains("warning:") && !line.contains("error:"),
            "{tag}: ocloc diagnostic:\n{log}"
        );
    }
    let Some(bin) = std::fs::read_dir(&out)
        .expect("out dir")
        .flatten()
        .map(|e| e.path())
        .find(|p| p.extension().is_some_and(|x| x == "bin"))
    else {
        panic!("{tag}: ocloc failed to emit a device binary:\n{log}");
    };
    let elf = Command::new("readelf")
        .args(["-p", ".ze_info"])
        .arg(&bin)
        .output();
    let Ok(elf) = elf else {
        eprintln!("readelf unavailable, skipping the ze gate of {tag}");
        return;
    };
    let info = String::from_utf8_lossy(&elf.stdout).to_string();
    let grfs = ze_fields(&info, "grf_count:");
    let slms = ze_fields(&info, "slm_size:");
    let spills = ze_fields(&info, "spill_size:");
    assert!(!grfs.is_empty(), "{tag}: .ze_info lost grf_count");
    println!("{tag}: grf={grfs:?} spill={spills:?} slm={slms:?}");
    assert!(
        grfs.iter().all(|g| *g <= 128),
        "{tag}: grf_count {grfs:?} exceeds 128"
    );
    assert!(
        slms.iter().all(|s| *s <= 65_536),
        "{tag}: slm_size {slms:?} exceeds 65536"
    );
    assert!(spills.is_empty(), "{tag}: spill_size {spills:?}");
    assert!(
        !info.to_lowercase().contains("scratch"),
        "{tag}: .ze_info shows scratch"
    );
    let secs = Command::new("readelf")
        .args(["-S"])
        .arg(&bin)
        .output()
        .expect("readelf sections");
    let secs = String::from_utf8_lossy(&secs.stdout).to_lowercase();
    assert!(
        !secs.contains("scratch"),
        "{tag}: scratch section in the bin"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// The MXFP8 scale folds exactly into staged bf16 values.
pub fn mxfp8_scale_fold_exact() {
    let e4m3 = |b: u8| -> f32 {
        let x = b as u32;
        let e = (x >> 3) & 0xf;
        let m = x & 7;
        let mag = if e == 15 && m == 7 {
            f32::NAN
        } else if e == 0 {
            (m as f32) * 0.001953125f32
        } else {
            f32::from_bits(((e + 120) << 23) | (m << 20))
        };
        if (x & 0x80) != 0 { -mag } else { mag }
    };
    let bf16 = |v: f32| -> f32 {
        let b = v.to_bits();
        f32::from_bits(((b + 0x7fff + ((b >> 16) & 1)) >> 16) << 16)
    };
    for s in 0u32..256 {
        // The E8M0 byte maps into the f32 exponent.
        let sc = f32::from_bits(s << 23);
        for x in 0u32..256 {
            let v = e4m3(x as u8);
            let p = v * sc;
            if p.is_nan() || p.is_infinite() {
                continue;
            }
            let a = p.abs();
            // A finite product inside the bf16 normal range.

            // An 8-bit significand times a power of two.

            // So the fold leaves the staged value intact.
            if p.is_finite() && a >= 2.0f32.powi(-126) {
                assert_eq!(
                    bf16(p).to_bits(),
                    p.to_bits(),
                    "scale={s:#04x} e4m3={x:#04x} lost bits in the fold"
                );
            }
        }
    }
}

// It fits the GRF and SLM budgets on B70.

/// Large-M MXFP8 prefill rides the dense DPAS loop.
pub fn mxfp8_prefill_dense_tile() {
    let bf16 = named("bf16").unwrap();
    for (m, n, k, want) in [
        (4096u64, 4096usize, 2048usize, "intel_mm_mxfp8_x_r128x128"),
        (512, 4096, 2048, "intel_mm_mxfp8_x_r128x128"),
        (128, 4096, 256, "intel_mm_mxfp8_x_r128x128"),
    ] {
        let g = with_bf16_x(linear(
            &[Dim::bounded(Rows, m.max(256))],
            k as u64,
            n as u64,
        ));
        let dev = Device::default()
            .on(b70_platform())
            .pinned(Pins::all(named("mxfp8").unwrap()).activations(bf16))
            .with_compute(Compute::Bf16);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let step = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "intel_mm_mxfp8")
            .unwrap_or_else(|| panic!("m={m} n={n} k={k} left intel_mm"));
        let source = step.kernel.source();
        assert_eq!(source.entry(), want, "m={m} n={n} k={k}");
        let Source::Fixed { text, .. } = source else {
            panic!("intel_mm must ship fixed text");
        };
        let text = text[Backend::Intel];
        // The staged values carry the folded E8M0 scale.

        // The inner K loop omits the scale FMAs.
        assert!(
            text.contains("pack2_bf(e4m3_f32(q[j * 2u]) * sc"),
            "{want} lost the folded scale"
        );
        check_ze_limits(text, want);
    }
}

/// Verify 0xe223 GRF and SLM budgets.
pub fn narrow_tiles_compile_gate() {
    for (m, n, want) in [
        (128u64, 4096usize, "r128x128"),
        (64, 4096, "r64x128"),
        (64, 24, "r64"),
        (1024, 24, "r64x32"),
        (17, 24, "r32"),
    ] {
        let (entry, _, text) = mm_bf16_case(m, n, 128);
        assert!(entry.ends_with(want), "m={m} n={n} got {entry}");
        check_ze_limits(&text, want);
    }
    // R16x32 sits below the bf16 floor now.

    // The block knobs pin it, gating that budget too.
    let (entry, _, text) = mm_bf16_case_tuned(17, 24, 128, &["block_m=16", "block_n=32"]);
    assert!(entry.ends_with("r16x32"), "m=17 n=24 got {entry}");
    check_ze_limits(&text, "r16x32");
}

// Rows 1..=16 stay on GEMV, above the floor on matmul.

// Low rows reach Split-K reduce, never a lanes fallback.

/// The bf16 row floor closes the gap between two rules.
pub fn bf16_floor_gap() {
    let bf16 = named("bf16").unwrap();
    let dev = Device::default()
        .on(b70_platform())
        .pinned(Pins::all(bf16).activations(bf16).outputs(bf16))
        .with_compute(Compute::Bf16);
    let g = linear(&[Dim::bounded(Rows, 64)], 2560, 2560);
    for m in [17u64, 32, 64] {
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let names = names(&plan);
        assert!(
            names[0].starts_with("intel_mm_bf16"),
            "m={m} must lower to intel_mm_bf16, got {names:?}"
        );
        assert!(
            names.iter().all(|n| n.starts_with("intel_mm_")),
            "m={m} fell off intel_mm: {names:?}"
        );
        assert!(names.len() <= 2, "m={m} lowered to {names:?}");
    }
    for m in [1u64, 4, 8, 9, 16] {
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let names = names(&plan);
        assert!(
            names[0].starts_with("intel_gemv_bf16"),
            "bf16 m={m} must lower to intel_gemv_bf16, got {names:?}"
        );
    }
    let f32_dev = Device::default()
        .on(b70_platform())
        .pinned(Pins::all(bf16))
        .with_compute(Compute::Bf16);
    for m in [1u64, 4, 8, 9, 16] {
        let plan = lower(&g, 0, &[(Rows, m)], &f32_dev).unwrap();
        let names = names(&plan);
        assert!(
            names[0].starts_with("intel_gemv_bf16"),
            "m={m} must lower to intel_gemv_bf16, got {names:?}"
        );
    }
}

/// Narrow short-K shapes stay on GEMV.
pub fn gemv_narrow_coop_lowering() {
    let forms = [
        "bf16", "f16", "fp8", "f32", "int4_g32", "q4_0", "q8_0", "mxfp8",
    ];
    let shapes = [
        (1u64, 64usize, 512usize),
        (1, 700, 128),
        (1, 4096, 512),
        (2, 128, 256),
    ];
    for form_name in forms {
        let form = named(form_name).unwrap();
        let dev = Device::default().on(b70_platform()).pinned(Pins::all(form));
        for &(m, n, k) in &shapes {
            let g = linear(&[Dim::bounded(Rows, m.max(64))], k as u64, n as u64);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let got = names(&plan);
            assert!(
                got.iter().any(|name| name.starts_with("intel_gemv_")),
                "{form_name} {m}x{n}x{k}: expected intel_gemv_*, got {got:?}"
            );
        }
    }
    let bf16 = named("bf16").unwrap();
    for k in [256u64, 512, 2048] {
        let g = linear(&[Dim::bounded(Rows, 64)], k, 128);
        for (label, pins) in [
            ("f32_io", Pins::all(bf16)),
            ("bf16_io", Pins::all(bf16).activations(bf16).outputs(bf16)),
        ] {
            let dev = Device::default()
                .on(b70_platform())
                .pinned(pins)
                .with_compute(Compute::Bf16);
            for m in [1u64, 2, 4, 8, 16] {
                let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
                let got = names(&plan);
                assert!(
                    got[0].starts_with("intel_gemv_bf16"),
                    "bf16 {label} {m}x128x{k}: expected intel_gemv_bf16*, got {got:?}"
                );
            }
        }
    }
}

const MM_CL_SHIM: &str = r#"
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
extern void host_blk_us8(const ushort *p, ushort *out);
extern void host_blkw1(uint *p, uint v);
extern void host_blkw_us1(ushort *p, ushort v);
extern uint host_shuf_xor(uint v, uint mask);
extern void host_dpas_bf16(const ushort *a, const uint *b, const float *c, float *out);
static inline ushort8 intel_sub_group_block_read_us8(const ushort *p) {
    ushort t[8];
    host_blk_us8(p, t);
    return (ushort8)(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7]);
}
static inline void intel_sub_group_block_write(uint *p, uint v) { host_blkw1(p, v); }
static inline void intel_sub_group_block_write_us(ushort *p, ushort v) { host_blkw_us1(p, v); }
static inline uint intel_sub_group_shuffle_xor(uint v, uint mask) { return host_shuf_xor(v, mask); }
static inline float8 intel_sub_group_bf16_bf16_matrix_mad_k16(short8 a, int8 b, float8 c) {
    ushort au[8] = {(ushort)a.s0, (ushort)a.s1, (ushort)a.s2, (ushort)a.s3,
                    (ushort)a.s4, (ushort)a.s5, (ushort)a.s6, (ushort)a.s7};
    uint bu[8] = {(uint)b.s0, (uint)b.s1, (uint)b.s2, (uint)b.s3,
                  (uint)b.s4, (uint)b.s5, (uint)b.s6, (uint)b.s7};
    float cf[8] = {c.s0, c.s1, c.s2, c.s3, c.s4, c.s5, c.s6, c.s7};
    float of[8];
    host_dpas_bf16(au, bu, cf, of);
    return (float8)(of[0], of[1], of[2], of[3], of[4], of[5], of[6], of[7]);
}
static inline OV uchar4 vload4(size_t o, const uchar *p) {
    return (uchar4)(p[o*4], p[o*4+1], p[o*4+2], p[o*4+3]);
}
static inline OV half8 vload8(size_t o, const half *p) {
    size_t b = o * 8;
    return (half8)(p[b], p[b+1], p[b+2], p[b+3], p[b+4], p[b+5], p[b+6], p[b+7]);
}
static inline OV void vstore4(uint4 v, size_t o, uint *p) {
    p[o*4]=v.x; p[o*4+1]=v.y; p[o*4+2]=v.z; p[o*4+3]=v.w;
}
static inline OV void vstore8(uint8 v, size_t o, uint *p) {
    size_t b = o * 8;
    p[b]=v.s0; p[b+1]=v.s1; p[b+2]=v.s2; p[b+3]=v.s3;
    p[b+4]=v.s4; p[b+5]=v.s5; p[b+6]=v.s6; p[b+7]=v.s7;
}
"#;

const MM_R16_DRIVER: &str = r#"
#include <sys/mman.h>
#include <unistd.h>
static uint g_sg_u[16][2][16];
static ushort g_sg_a[16][2][16][8];
static int g_shuf_tog[MAX_T], g_dpas_tog[MAX_T];
static float bf2f_d(ushort h) { uint u = (uint)h << 16u; float f; memcpy(&f, &u, 4); return f; }
static ushort f2bf_d(float f) { uint u; memcpy(&u, &f, 4); return (ushort)((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u); }
void host_blk_us8(const ushort *p, ushort *out) {
    uint l = g_tid & 15u;
    for (int i = 0; i < 8; i++) out[i] = p[i * 16 + l];
}
void host_blkw1(uint *p, uint v) { p[g_tid & 15u] = v; }
void host_blkw_us1(ushort *p, ushort v) { p[g_tid & 15u] = v; }
uint host_shuf_xor(uint v, uint mask) {
    uint s = g_tid >> 4u, l = g_tid & 15u;
    int b = g_shuf_tog[g_tid];
    g_shuf_tog[g_tid] = b ^ 1;
    g_sg_u[s][b][l] = v;
    g_state[g_tid] = 1;
    swapcontext(&g_ctx[g_tid], &g_sched);
    return g_sg_u[s][b][l ^ mask];
}
void host_dpas_bf16(const ushort *a, const uint *b, const float *c, float *out) {
    uint s = g_tid >> 4u, l = g_tid & 15u;
    int bk = g_dpas_tog[g_tid];
    g_dpas_tog[g_tid] = bk ^ 1;
    for (int r = 0; r < 8; r++) g_sg_a[s][bk][l][r] = a[r];
    g_state[g_tid] = 1;
    swapcontext(&g_ctx[g_tid], &g_sched);
    for (int r = 0; r < 8; r++) {
        float acc = c[r];
        for (int p = 0; p < 8; p++) {
            float b0 = bf2f_d((ushort)(b[p] & 0xffffu));
            float b1 = bf2f_d((ushort)(b[p] >> 16u));
            acc += bf2f_d(g_sg_a[s][bk][2 * p][r]) * b0
                 + bf2f_d(g_sg_a[s][bk][2 * p + 1][r]) * b1;
        }
        out[r] = acc;
    }
}
extern void mm_r16_a(const ushort*, const uchar*, const ushort*, const uchar*, ushort*, uint, uint, uint, uint, uint, uint, uint);
extern void mm_r16_x(const ushort*, const uchar*, const float*, const uchar*, float*, uint, uint, uint, uint, uint, uint, uint);
static struct {
    const ushort *x, *w, *oa;
    const float *ox;
    ushort *ya;
    float *yx;
    uint m, n, k, mode;
    int y_bf16;
} g_mm;
static void call_mm(void) {
    static const uchar zb[4] = {0};
    if (g_mm.y_bf16) {
        mm_r16_a(g_mm.x, (const uchar *)g_mm.w, g_mm.oa, zb, g_mm.ya, g_mm.m, g_mm.n, g_mm.k, g_mm.mode, 8u, 1u, g_mm.k);
    } else {
        mm_r16_x(g_mm.x, (const uchar *)g_mm.w, g_mm.ox, zb, g_mm.yx, g_mm.m, g_mm.n, g_mm.k, g_mm.mode, 8u, 1u, g_mm.k);
    }
}
typedef struct { void *base; size_t map_len; void *ptr; } GuardBuf;
static GuardBuf guard_alloc(size_t bytes) {
    size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    size_t data_pages = (bytes + ps - 1u) / ps;
    if (data_pages == 0) data_pages = 1;
    size_t map_len = (data_pages + 1u) * ps;
    char *base = (char *)mmap(NULL, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) exit(3);
    if (mprotect(base + data_pages * ps, ps, PROT_NONE) != 0) exit(4);
    GuardBuf g = { base, map_len, base + data_pages * ps - bytes };
    return g;
}
static void guard_free(GuardBuf g) { munmap(g.base, g.map_len); }
static uint g_rng = 0x51a7c3d1u;
static uint next_u(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5; return g_rng; }
static ushort rnd_bf(void) {
    uint u = next_u();
    float v = ((float)(int)(u & 1023u) - 512.0f) * 0.001953125f;
    return f2bf_d(v);
}
static int check_shape(uint n, uint k, uint mode, int y_bf16) {
    const uint ms[9] = {1u, 2u, 3u, 4u, 7u, 8u, 16u, 17u, 33u};
    ushort *x_all = (ushort *)malloc((size_t)33u * k * 2u);
    ushort *w = (ushort *)malloc((size_t)n * k * 2u);
    ushort *oa_all = (ushort *)malloc((size_t)33u * n * 2u);
    float *ox_all = (float *)malloc((size_t)33u * n * 4u);
    for (size_t i = 0; i < (size_t)33u * k; i++) x_all[i] = rnd_bf();
    for (size_t i = 0; i < (size_t)n * k; i++) w[i] = rnd_bf();
    for (size_t i = 0; i < (size_t)33u * n; i++) {
        oa_all[i] = rnd_bf();
        ox_all[i] = bf2f_d(oa_all[i]);
    }
    ushort *ref_r0_a = (ushort *)calloc(n, 2u);
    float *ref_r0_x = (float *)calloc(n, 4u);
    double max_err = 0.0;
    for (int mi = 0; mi < 9; mi++) {
        uint m = ms[mi];
        GuardBuf gx = guard_alloc((size_t)m * k * 2u);
        GuardBuf go = guard_alloc((size_t)m * n * (y_bf16 ? 2u : 4u));
        GuardBuf gy = guard_alloc((size_t)m * n * (y_bf16 ? 2u : 4u));
        memcpy(gx.ptr, x_all, (size_t)m * k * 2u);
        if (y_bf16) memcpy(go.ptr, oa_all, (size_t)m * n * 2u);
        else memcpy(go.ptr, ox_all, (size_t)m * n * 4u);
        memset(gy.ptr, 0x5a, (size_t)m * n * (y_bf16 ? 2u : 4u));
        memset(g_shuf_tog, 0, sizeof(g_shuf_tog));
        memset(g_dpas_tog, 0, sizeof(g_dpas_tog));
        g_mm.x = (const ushort *)gx.ptr;
        g_mm.w = w;
        g_mm.oa = (const ushort *)go.ptr;
        g_mm.ox = (const float *)go.ptr;
        g_mm.ya = (ushort *)gy.ptr;
        g_mm.yx = (float *)gy.ptr;
        g_mm.m = m; g_mm.n = n; g_mm.k = k; g_mm.mode = mode; g_mm.y_bf16 = y_bf16;
        run_grid(((m + 15u) / 16u) * ((n + 63u) / 64u), 1u, 128, call_mm);
        if (m == 1u) {
            if (y_bf16) memcpy(ref_r0_a, gy.ptr, (size_t)n * 2u);
            else memcpy(ref_r0_x, gy.ptr, (size_t)n * 4u);
        } else {
            int drift = y_bf16
                ? memcmp(gy.ptr, ref_r0_a, (size_t)n * 2u)
                : memcmp(gy.ptr, ref_r0_x, (size_t)n * 4u);
            if (drift != 0) {
                fprintf(stderr, "row0 drift n=%u k=%u mode=%u y_bf16=%d m=%u\n", n, k, mode, y_bf16, m);
                return 1;
            }
        }
        uint stride = (n > 256u) ? 64u : 1u;
        for (uint r = 0; r < m; r++) {
            for (uint c = 0; c < n; c += stride) {
                double acc = 0.0;
                for (uint kk = 0; kk < k; kk++) {
                    acc += (double)bf2f_d(x_all[(size_t)r * k + kk])
                         * (double)bf2f_d(w[(size_t)c * k + kk]);
                }
                float want_f = (float)acc;
                if (mode == 9u) {
                    want_f = (1.0f / (1.0f + expf(-want_f))) * ox_all[(size_t)r * n + c];
                }
                float got_f = y_bf16
                    ? bf2f_d(((const ushort *)gy.ptr)[(size_t)r * n + c])
                    : ((const float *)gy.ptr)[(size_t)r * n + c];
                double err = fabs((double)got_f - (double)want_f);
                if (err > max_err) max_err = err;
                double tol = y_bf16 ? (fabs((double)want_f) * 0.01 + 1e-3) : 1e-4;
                if (err > tol) {
                    fprintf(stderr, "err n=%u m=%u r=%u c=%u got=%g want=%g\n", n, m, r, c, got_f, want_f);
                    return 2;
                }
            }
        }
        guard_free(gx); guard_free(go); guard_free(gy);
    }
    printf("r16_cpu n=%u k=%u mode=%u y_bf16=%d max_err=%.3e row0_ulp=0\n", n, k, mode, y_bf16, max_err);
    free(x_all); free(w); free(oa_all); free(ox_all); free(ref_r0_a); free(ref_r0_x);
    return 0;
}
int main(void) {
    if (check_shape(128u, 320u, 0u, 1)) return 1;
    if (check_shape(128u, 320u, 9u, 1)) return 2;
    if (check_shape(128u, 320u, 0u, 0)) return 3;
    if (check_shape(10240u, 320u, 0u, 1)) return 4;
    if (check_shape(10240u, 320u, 9u, 1)) return 5;
    return 0;
}
"#;

fn gated_linear(k: u64, n: u64) -> Graph {
    let base = with_bf16_x(linear(&[Dim::bounded(Rows, 64)], k, n));
    let sig = with_stage(base, Stage::Act(Act::Sigmoid), None);
    let mut ty = sig.nodes[sig.entries[0].outputs[0].node.0 as usize]
        .ty
        .clone();
    ty.dtype = tessera_graph::DType::Bf16;
    with_stage(sig, Stage::Mul, Some(ty))
}

fn mm_smallk_cpu() {
    let body = [
        include_str!("../common.kernel"),
        include_str!("../mm.kernel"),
    ]
    .concat();
    let head = |entry: &str, y_def: &str| {
        format!(
            "#define FORM_BF16 1\n#define TILE_R16 1\n#define BF16_V2 1\n\
             #define X_BF16 1\n{y_def}#define INTEL_MM_ENTRY {entry}\n\
             #define INT4_BF16 INT4_BF16_{entry}\n"
        )
    };
    let units = vec![
        (
            "mm_r16_a",
            format!(
                "{}{CL_SHIM}{MM_CL_SHIM}{body}",
                head("mm_r16_a", "#define Y_BF16 1\n")
            ),
        ),
        (
            "mm_r16_x",
            format!("{}{CL_SHIM}{MM_CL_SHIM}{body}", head("mm_r16_x", "")),
        ),
    ];
    cpu_parity(
        "mm-r16-smallk-cpu",
        &units,
        &format!("{HOST_RT}{MM_R16_DRIVER}"),
    );
}

/// Shallow-K wide-N BF16 routing, compile, and row-invariance gate.
#[allow(clippy::disallowed_methods)]
pub fn mm_smallk_gate() {
    let bf16 = named("bf16").unwrap();
    let plat = b70_platform();
    let dev_a = Device::default()
        .on(plat.clone())
        .pinned(Pins::all(bf16).activations(bf16).outputs(bf16))
        .with_compute(Compute::Bf16);
    let dev_f = Device::default()
        .on(plat.clone())
        .pinned(Pins::all(bf16))
        .with_compute(Compute::Bf16);
    let g_plain = with_bf16_x(linear(&[Dim::bounded(Rows, 64)], 320, 10240));
    let g_epi = gated_linear(320, 10240);
    let g_f32 = linear(&[Dim::bounded(Rows, 64)], 320, 10240);
    // Reject mixed-dtype bf16 output with f32 gate input.
    let g_mixed = {
        let base = with_bf16_x(linear(&[Dim::bounded(Rows, 64)], 320, 10240));
        let sig = with_stage(base, Stage::Act(Act::Sigmoid), None);
        let mut ty = sig.nodes[sig.entries[0].outputs[0].node.0 as usize]
            .ty
            .clone();
        ty.dtype = tessera_graph::DType::F32;
        with_stage(sig, Stage::Mul, Some(ty))
    };
    let p_mixed = lower(&g_mixed, 0, &[(Rows, 4)], &dev_a).unwrap();
    assert!(
        !p_mixed
            .steps
            .iter()
            .any(|s| s.kernel.entry().as_ref() == "intel_mm_bf16_a_r16" && s.reads.len() > 2),
        "mixed f32/bf16 epilogue must not fuse into Y_BF16 intel_mm: {:?}",
        names(&p_mixed)
    );
    unsafe { std::env::remove_var("TESSERA_DISABLE_MM_SMALLK") };
    // Uniform R16 XMX selection across m = 1..=16 on 0xe223.
    let mut r16_a_src = String::new();
    for (tag, g) in [("plain", &g_plain), ("sigmoid_mul", &g_epi)] {
        for m in [1u64, 2, 4, 8, 16] {
            let plan = lower(g, 0, &[(Rows, m)], &dev_a).unwrap();
            assert_eq!(plan.steps.len(), 1, "{tag} m={m} must stay split_k=1");
            let step = &plan.steps[0];
            assert_eq!(step.kernel.name(), "intel_mm_bf16", "{tag} m={m}");
            assert_eq!(step.kernel.entry().as_ref(), "intel_mm_bf16_a_r16");
            assert_eq!(step.kernel.needs().group_bytes, 10_240);
            let Shape::Grid {
                across, threads, ..
            } = step.launches()[0].shape
            else {
                panic!("expected grid launch");
            };
            assert_eq!((across, threads), (160, 128), "{tag} m={m} grid");
            if m == 4 && tag == "plain" {
                let Source::Fixed { text, .. } = step.kernel.source() else {
                    panic!("expected fixed source");
                };
                r16_a_src = text[Backend::Intel].to_string();
            }
        }
    }
    let p_f32 = lower(&g_f32, 0, &[(Rows, 4)], &dev_f).unwrap();
    assert_eq!(p_f32.steps[0].kernel.entry().as_ref(), "intel_mm_bf16_r16");
    let Source::Fixed { text: f32_txt, .. } = p_f32.steps[0].kernel.source() else {
        panic!("expected fixed source");
    };
    let dev_x = Device::default()
        .on(plat.clone())
        .pinned(Pins::all(bf16).activations(bf16))
        .with_compute(Compute::Bf16);
    let p_x = lower(&g_plain, 0, &[(Rows, 4)], &dev_x).unwrap();
    assert_eq!(p_x.steps[0].kernel.entry().as_ref(), "intel_mm_bf16_x_r16");
    let Source::Fixed { text: x_txt, .. } = p_x.steps[0].kernel.source() else {
        panic!("expected fixed source");
    };
    check_ze_limits(&r16_a_src, "intel_mm_bf16_a_r16");
    check_ze_limits(x_txt[Backend::Intel], "intel_mm_bf16_x_r16");
    check_ze_limits(f32_txt[Backend::Intel], "intel_mm_bf16_r16");
    // Non-0xe223 chips stay on intel_gemv.
    let mut other = plat.clone();
    other.arch = "0x56a0".into();
    let dev_other = Device::default()
        .on(other)
        .pinned(Pins::all(bf16).activations(bf16).outputs(bf16))
        .with_compute(Compute::Bf16);
    for m in [1u64, 4, 16] {
        let p = lower(&g_plain, 0, &[(Rows, m)], &dev_other).unwrap();
        assert!(p.steps[0].kernel.name().starts_with("intel_gemv_bf16"));
    }
    // Knob off and kill switch restore baseline GEMV.
    let mut dev_off = dev_a.clone();
    dev_off
        .knobs
        .parse("intel_mm:bf16_small_k_min_n=0")
        .unwrap();
    for m in [1u64, 4, 16] {
        let p = lower(&g_plain, 0, &[(Rows, m)], &dev_off).unwrap();
        assert!(p.steps[0].kernel.name().starts_with("intel_gemv_bf16"));
    }
    unsafe { std::env::set_var("TESSERA_DISABLE_MM_SMALLK", "1") };
    for (tag, g) in [("plain", &g_plain), ("sigmoid_mul", &g_epi)] {
        for m in [1u64, 4, 16] {
            let p = lower(g, 0, &[(Rows, m)], &dev_a).unwrap();
            assert!(
                p.steps[0].kernel.name().starts_with("intel_gemv_bf16"),
                "kill switch {tag} m={m}"
            );
        }
    }
    unsafe { std::env::remove_var("TESSERA_DISABLE_MM_SMALLK") };
    // Deep-K and narrow-N shapes remain on GEMV.
    for (n, k) in [
        (62080u64, 2560u64),
        (1536, 2560),
        (2560, 1536),
        (3072, 2560),
        (324, 10240),
        (4128, 320),
        (10240, 336),
    ] {
        let g = with_bf16_x(linear(&[Dim::bounded(Rows, 64)], k, n));
        for m in [1u64, 4, 16] {
            let p = lower(&g, 0, &[(Rows, m)], &dev_a).unwrap();
            assert!(
                p.steps[0].kernel.name().starts_with("intel_gemv_bf16"),
                "{m}x{n}x{k} left GEMV: {:?}",
                names(&p)
            );
        }
    }
    mm_smallk_cpu();
}
