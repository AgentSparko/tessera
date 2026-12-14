//! Intel Xe2 DPAS matmul lowering and parity bodies.

use std::path::Path;
use std::process::Command;

use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{self, Context, Rows, Segments, Seqs};
use tessera_graph::{Act, Dim, Graph, Stage};
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Compute, Plan, Source, lower};
use tessera_run::open;
use tessera_testkit::graphs::{gqa_attend_rows, linear, with_bf16_x, with_stage};
use tessera_testkit::{Noise, cosine_f32, freeze_local_rows, max_abs_diff};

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
