//! Intel Xe2 `intel_mm` Split-K grids, strips and reduce bodies.

use std::path::Path;
use std::process::Command;

use tessera_gpukit::backend::Backend;
use tessera_graph::DType;
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_lower::form::named;
use tessera_lower::{Compute, Plan, Shape, Source, lower};
use tessera_run_device::open;
use tessera_testkit::graphs::{linear, with_bf16_x};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, scratch};

use super::mm_harness::check_ze_limits;
use super::{Device, Pins, b70_platform, intel_gpu};

/// One lowered step: entry name, grid width and group threads.
#[derive(Debug, PartialEq, Eq)]
struct Step {
    entry: String,
    across: usize,
    threads: usize,
}

// `mxfp8` reads bf16 activations.

/// Lower a linear over m, n and k on B70.
fn lower_mm(m: u64, n: usize, k: usize, fname: &str, knobs: &[&str]) -> Plan {
    let base = linear(&[Dim::bounded(Rows, m.max(64))], k as u64, n as u64);
    let (g, pins) = match fname {
        "mxfp8" => (
            with_bf16_x(base),
            Pins::all(named(fname).unwrap()).activations(named("bf16").unwrap()),
        ),
        _ => (base, Pins::all(named(fname).unwrap())),
    };
    let mut dev = Device::default()
        .on(b70_platform())
        .pinned(pins)
        .with_compute(Compute::Bf16);
    for knob in knobs {
        dev.knobs
            .parse(&format!("intel_mm:{knob},rows={m},chip=0xe223"))
            .unwrap();
    }
    lower(&g, 0, &[(Rows, m)], &dev).unwrap()
}

fn steps(plan: &Plan) -> Vec<Step> {
    plan.steps
        .iter()
        .map(|s| {
            let (across, threads) = match s.launches()[0].shape {
                Shape::Grid {
                    across, threads, ..
                } => (across, threads),
                other => panic!("{other:?}"),
            };
            Step {
                entry: s.kernel.source().entry().to_string(),
                across,
                threads,
            }
        })
        .collect()
}

/// The step's emitted OpenCL text.
fn text_of(step: &tessera_lower::Step) -> String {
    match step.kernel.source() {
        Source::Fixed { text, .. } => text[Backend::Intel].to_string(),
        Source::Made(_) => panic!("intel_mm ships fixed text"),
    }
}

fn entry_prefix(fname: &str) -> String {
    format!("intel_mm_{fname}")
}

/// A low-M tile fills the device with Split-K groups.
pub fn splitk_fills_low_m() {
    for fname in ["bf16", "mxfp8"] {
        let prefix = entry_prefix(fname);
        for m in [17u64, 24, 32, 48, 64] {
            for n in [2048usize, 4096] {
                let got = steps(&lower_mm(m, n, 4096, fname, &[]));
                assert_eq!(got.len(), 2, "{fname} {m}x{n}x4096 must split: {got:?}");
                assert!(
                    got[0].entry.starts_with(&prefix),
                    "{fname} {m}x{n} got {}",
                    got[0].entry
                );
                assert_eq!(got[1].entry, "intel_mm_reduce", "{fname} {m}x{n}");
                assert!(
                    got[0].across >= 256,
                    "{fname} {m}x{n}x4096 launches only {} groups",
                    got[0].across
                );
            }
            // A wide n already fills the device.

            // Such sites launch one group per tile.
            let wide = steps(&lower_mm(m, 38720, 4096, fname, &[]));
            assert_eq!(wide.len(), 1, "{fname} {m}x38720x4096 must not split");
            assert!(wide[0].across >= 256, "{fname} {m}x38720");
        }
    }
}

// Split-K lifts them to 32..256 groups.

/// Starved profile sites launch one or two groups.
pub fn splitk_covers_narrow_tiles() {
    for (m, n, k, wgs) in [
        // 90 sites at 1 group and 44.68 ms/step before Split-K.
        (32u64, 24usize, 16_384usize, 32usize),
        // 79 sites at 2 groups: 23.71 ms/step.
        (32, 128, 4096, 64),
        // 34 sites at 1 group: 10.02 ms/step.
        (32, 16, 4096, 32),
        // 102 sites at 32 groups: 31.37 ms/step.
        (32, 2048, 4096, 256),
        // The GLM lm_head and attn widths.
        (32, 4096, 4096, 256),
    ] {
        for fname in ["bf16", "mxfp8"] {
            let got = steps(&lower_mm(m, n, k, fname, &[]));
            assert_eq!(got.len(), 2, "{fname} {m}x{n}x{k} must split: {got:?}");
            assert_eq!(got[0].across, wgs, "{fname} {m}x{n}x{k} groups");
            assert_eq!(got[1].entry, "intel_mm_reduce", "{fname} {m}x{n}x{k}");
        }
    }
}

/// Rows above the low-M cap keep one split.
pub fn splitk_leaves_prefill_alone() {
    for fname in ["bf16", "mxfp8"] {
        for (m, n, k, wgs) in [
            (65u64, 4096usize, 4096usize, 64usize),
            (128, 4096, 4096, 32),
            (256, 4096, 4096, 64),
            (4096, 4096, 4096, 1024),
        ] {
            let got = steps(&lower_mm(m, n, k, fname, &[]));
            assert_eq!(got.len(), 1, "{fname} {m}x{n}x{k} must not split");
            assert_eq!(got[0].across, wgs, "{fname} {m}x{n}x{k} groups");
        }
    }
    // Both knobs return the low-M tiles to one group.
    for knob in ["split_k_wgs=0", "split_k_max=1"] {
        let got = steps(&lower_mm(32, 4096, 4096, "bf16", &[knob]));
        assert_eq!(got.len(), 1, "{knob} must not split");
        assert_eq!(got[0].across, 64, "{knob} groups");
    }
}

/// `ks` and `kstep` launch args, plus the strip guards.
pub fn splitk_strips() {
    // k = 1026 over four strips, 288 each.

    // The 162-element tail exercises partial-block staging.
    let plan = lower_mm(32, 4096, 1026, "bf16", &[]);
    assert_eq!(steps(&plan).len(), 2);
    let args = &plan.steps[0].launches()[0].args;
    assert_eq!(args[10].u32(), Some(4), "ks launch arg");
    assert_eq!(args[11].u32(), Some(288), "kstep launch arg");
    // Rounding strips to a K block can overrun `k`.

    // So the split shrinks to the covering strips.

    // The reduce sums only written planes.

    // Wide `n` keeps `intel_mm` for these shapes.

    // Narrow tiles use `intel_mm_bf16_narrow` instead.

    // That entry omits the split args.
    for (n, k) in [
        (4096usize, 1024usize),
        (2048, 1026),
        (4096, 1100),
        (4096, 4100),
        (4096, 16_384),
    ] {
        let plan = lower_mm(32, n, k, "bf16", &[]);
        let got = steps(&plan);
        assert!(
            got[0].entry.starts_with("intel_mm_"),
            "{n}x{k} routed to {}",
            got[0].entry
        );
        let args = &plan.steps[0].launches()[0].args;
        let (ks, kstep) = match (
            args.get(10).and_then(|a| a.u32()),
            args.get(11).and_then(|a| a.u32()),
        ) {
            (Some(ks), Some(kstep)) => (ks as usize, kstep as usize),
            other => panic!(
                "{n}x{k} lost its split args: {other:?} ({} args, {})",
                args.len(),
                got[0].entry
            ),
        };
        assert_eq!(got.len(), 1 + usize::from(ks > 1), "{n}x{k} drafts");
        if ks > 1 {
            assert!(
                kstep * (ks - 1) < k && k <= kstep * ks,
                "n={n} k={k}: ks={ks} kstep={kstep} leaves an empty strip"
            );
            assert_eq!(got[0].across % ks, 0, "n={n} k={k} grid {got:?}");
        }
    }
    // The 2048 x 1026 case rounds an eighth strip.

    // So the split folds to seven strips.
    let plan = lower_mm(32, 2048, 1026, "bf16", &[]);
    let args = &plan.steps[0].launches()[0].args;
    assert_eq!(args[10].u32(), Some(7), "folded ks");
    assert_eq!(args[11].u32(), Some(160), "folded kstep");
    // A shallow `k` keeps the one-pass tile.

    // The reduce would outweigh the strips.
    for k in [128usize, 512] {
        let got = steps(&lower_mm(32, 4096, k, "bf16", &[]));
        assert_eq!(got.len(), 1, "k={k} must not split");
        assert_eq!(got[0].across, 64, "k={k} groups");
    }
    // The floor is a knob.
    let forced = steps(&lower_mm(32, 4096, 512, "bf16", &["split_k_min_k=0"]));
    assert_eq!(forced.len(), 2, "split_k_min_k=0 must split k=512");
}

// The reduce body runs on pthreads.

/// C that stands in for the OpenCL runtime.
const REDUCE_HEAD: &str = r##"
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long ulong;
typedef struct { float s0, s1; } float2;
typedef struct { float s0, s1, s2, s3; } float4;
typedef struct { ushort s0, s1; } ushort2;
typedef struct { ushort s0, s1, s2, s3; } ushort4;
#define kernel
#define global
#define local
static inline uint as_uint(float f) {
    uint u;
    memcpy(&u, &f, 4);
    return u;
}
static inline float as_float(uint u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static inline float as_half(ushort h) {
    uint sign = (uint)(h >> 15) << 31;
    uint exp = (h >> 10) & 0x1fu;
    uint man = h & 0x3ffu;
    uint bits;
    if (exp == 0u) {
        bits = sign | ((uint)(man ? (127 - 14) : 0) << 23) | (man << 13);
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    return as_float(bits);
}
static inline ushort2 vload2(int o, const ushort *p) {
    ushort2 v = {p[2 * o], p[2 * o + 1]};
    return v;
}
static inline ushort4 vload4(int o, const ushort *p) {
    ushort4 v = {p[4 * o], p[4 * o + 1], p[4 * o + 2], p[4 * o + 3]};
    return v;
}
static uint g_group, g_ks, g_mode;
static __thread uint g_tid;
static inline uint get_group_id(uint d) {
    (void)d;
    return g_group;
}
static inline uint get_local_id(uint d) {
    (void)d;
    return g_tid;
}
"##;

const REDUCE_DRIVER: &str = r##"
#define RM 6u
#define RN 37u
#define RM_MAX (64u * 4096u)
static float part[RM_MAX];
static float bias[512];
#ifdef Y_BF16
static ushort oth[RM_MAX];
static ushort rout[RM_MAX];
#else
static float oth[RM_MAX];
static float rout[RM_MAX];
#endif
static uint rng = 0x2545F491u;
static float frand(void) {
    rng = rng * 1103515245u + 12345u;
    return (float)(rng >> 8) / 16777216.0f - 0.5f;
}
static void *lane_main(void *arg) {
    g_tid = *(const uint *)arg;
    intel_mm_reduce(part, oth, (const uchar *)bias, rout, RM, RN, g_ks, g_mode);
    return 0;
}
static double got_at(uint i) {
#ifdef Y_BF16
    return (double)bf2f(rout[i]);
#else
    return (double)rout[i];
#endif
}
int main(void) {
    _Static_assert(MM_RED_THREADS == 256u, "the reduce group is 256 threads");
    static const uint modes[] = {
        EPI_NONE, EPI_RELU2, EPI_ADD, EPI_BIAS, EPI_BIAS_ADD
    };
    static const uint kss[] = {2u, 3u, 4u, 8u, 32u};
    const uint total = RM * RN;
    double worst = 0.0;
    uint checks = 0;
    for (uint mi = 0; mi < sizeof modes / sizeof modes[0]; mi++) {
        for (uint ki = 0; ki < sizeof kss / sizeof kss[0]; ki++) {
            uint mode = modes[mi], ks = kss[ki];
            uint code = mode & EPI_CODE_MASK;
#ifdef Y_BF16
            // The bf16 build carries bf16 `other` operands.

            // Cover only modes that ignore the auxiliary buffer.
            if (code != EPI_NONE && code != EPI_RELU2) {
                continue;
            }
#endif
            for (uint i = 0; i < ks * total; i++) {
                part[i] = frand();
            }
            for (uint i = 0; i < total; i++) {
                oth[i] = 0;
            }
            for (uint i = 0; i < RN; i++) {
                bias[i] = frand();
            }
            if (code == EPI_ADD || code == EPI_BIAS_ADD) {
                for (uint i = 0; i < total; i++) {
#ifdef Y_BF16
                    oth[i] = f2bf(frand());
#else
                    oth[i] = frand();
#endif
                }
            } else if (code == EPI_BIAS) {
                // EPI_BIAS reads its bias through `other`, at `col`.
                for (uint i = 0; i < RN; i++) {
                    oth[i] = bias[i];
                }
            }
            g_ks = ks;
            g_mode = mode;
            uint groups = (total + MM_RED_THREADS - 1u) / MM_RED_THREADS;
            for (uint g = 0; g < groups; g++) {
                pthread_t th[256];
                uint ids[256];
                g_group = g;
                for (int t = 0; t < 256; t++) {
                    ids[t] = (uint)t;
                    pthread_create(&th[t], 0, lane_main, &ids[t]);
                }
                for (int t = 0; t < 256; t++) {
                    pthread_join(th[t], 0);
                }
            }
            double worst_case = 0.0;
            for (uint i = 0; i < total; i++) {
                double v = 0.0;
                for (uint s = 0; s < ks; s++) {
                    v += (double)part[s * total + i];
                }
                uint col = i % RN;
                if (code == EPI_ADD) {
#ifdef Y_BF16
                    v += (double)bf2f(oth[i]);
#else
                    v += (double)oth[i];
#endif
                } else if (code == EPI_BIAS) {
                    v += (double)bias[col];
                } else if (code == EPI_BIAS_ADD) {
#ifdef Y_BF16
                    v += (double)bf2f(oth[i]) + (double)bias[col];
#else
                    v += (double)oth[i] + (double)bias[col];
#endif
                } else if (code == EPI_RELU2) {
                    v = v > 0.0 ? v * v : 0.0;
                }
                double d = fabs(got_at(i) - v);
#ifdef Y_BF16
                double tol = fabs(v) > 1.0 ? fabs(v) * 1e-2 : 1e-2;
#else
                double tol = fabs(v) > 1.0 ? fabs(v) * 1e-5 : 1e-5;
#endif
                if (d > worst_case) {
                    worst_case = d;
                }
                if (d > tol) {
                    printf("mode=%u ks=%u i=%u got=%.9g want=%.9g\n",
                           (unsigned)mode, (unsigned)ks, (unsigned)i, got_at(i), v);
                    return 1;
                }
                checks++;
            }
            if (worst_case > worst) {
                worst = worst_case;
            }
        }
    }
    printf("reduce out_max_abs=%.3e checks=%u\n", worst, (unsigned)checks);
    return 0;
}
"##;

/// Compile one reduce build and run the f64 check.
fn run_reduce(dir: &Path, y_bf16: bool) -> String {
    let stem = if y_bf16 { "red_bf16" } else { "red_f32" };
    let prefix = if y_bf16 { "#define Y_BF16 1\n" } else { "" };
    let body = format!(
        "{prefix}{}{}",
        include_str!("../common.kernel"),
        include_str!("../mm_reduce.kernel")
    );
    let c = dir.join(format!("{stem}.c"));
    std::fs::write(
        &c,
        format!(
            "{REDUCE_HEAD}{}{REDUCE_DRIVER}",
            tessera_testkit::brace_vectors(&body, &["float2", "float4", "ushort2", "ushort4"])
        ),
    )
    .unwrap();
    let bin = dir.join(stem);
    let mut complaint = String::new();
    let mut built = false;
    for cc in ["clang", "cc"] {
        let out = Command::new(cc)
            .arg(&c)
            .arg("-O2")
            .arg("-std=gnu11")
            .args(["-Wno-unknown-attributes", "-Wno-unknown-pragmas"])
            .arg("-o")
            .arg(&bin)
            .arg("-lm")
            .arg("-lpthread")
            .output();
        match out {
            Ok(o) if o.status.success() => {
                built = true;
                break;
            }
            Ok(o) => complaint.push_str(&format!(
                "{}:\n{}\n",
                cc,
                String::from_utf8_lossy(&o.stderr)
            )),
            Err(e) => complaint.push_str(&format!("{cc}: {e}\n")),
        }
    }
    assert!(
        built,
        "failed to build the {stem} harness with any C compiler:\n{complaint}"
    );
    let ran = Command::new(&bin).output().unwrap();
    let text = String::from_utf8_lossy(&ran.stdout).trim().to_string();
    println!("{stem}: {text}");
    assert!(ran.status.success(), "{stem} diverged: {text}");
    text
}

/// The partial reduce matches an f64 sum and epilogue.
pub fn reduce_matches_cpu() {
    let dir = scratch("mm_splitk_reduce").join(format!("tessera-red-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    run_reduce(&dir, false);
    run_reduce(&dir, true);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Split-K and the one-split tiles agree on silicon.
pub fn splitk_hardware_parity() {
    let (settings, plat) = intel_gpu();
    let mut draws = Noise(1234);
    for (fname, x_bf16) in [("bf16", false), ("mxfp8", true)] {
        let form = named(fname).unwrap();
        let mut pins = Pins::all(form);
        if x_bf16 {
            pins = pins.activations(named("bf16").unwrap());
        }
        let dev = Device::default()
            .on(plat.clone())
            .pinned(pins)
            .with_compute(Compute::Bf16);
        for (m, n) in [
            (17usize, 2048usize),
            (24, 4096),
            (32, 2048),
            (32, 4096),
            (48, 2048),
            (64, 4096),
            (32, 16),
            (32, 24),
        ] {
            let k = 512usize;
            let base = linear(&[Dim::bounded(Rows, m.max(64) as u64)], k as u64, n as u64);
            let g = if x_bf16 { with_bf16_x(base) } else { base };
            let x = Tensor::f32(vec![m, k], (0..m * k).map(|_| draws.draw()).collect());
            let x = match x_bf16 {
                true => x.cast(DType::Bf16).unwrap(),
                false => x,
            };
            let raw: Vec<f32> = (0..n * k).map(|_| draws.draw() * 0.5).collect();
            let w = Tensor::f32(vec![n, k], form.roundtrip(&raw));
            let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
            let mut outs = Vec::new();
            for knob in [None, Some("split_k_wgs=0")] {
                let mut d = dev.clone();
                if let Some(spec) = knob {
                    d.knobs
                        .parse(&format!("intel_mm:{spec},rows={m},chip=0xe223"))
                        .unwrap();
                }
                let plan = lower(&g, 0, &[(Rows, m as u64)], &d).unwrap();
                let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                assert!(
                    names.iter().any(|n| n.starts_with("intel_mm_")),
                    "{fname} {m}x{n}x{k} got {names:?}"
                );
                let mut runner = open(plan, &settings).unwrap();
                runner.load(0, w.view()).unwrap();
                let got = runner.run(&[x.view()]).unwrap().remove(0);
                let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(cos >= 0.9999, "{fname} {m}x{n}x{k} {knob:?}: cos={cos}");
                outs.push(got.floats().unwrap().to_vec());
            }
            let diff = max_abs_diff(&outs[0], &outs[1]);
            assert!(
                diff <= 1e-4,
                "{fname} {m}x{n}x{k}: Split-K moved the result by {diff:e}"
            );
        }
    }
}

/// The Split-K partial and reduce both fit B70.
pub fn splitk_compile_gate() {
    // GLM-5.3-Flash TP4 `m = 32` attn width, both weight forms.
    for (fname, want) in [
        ("bf16", "intel_mm_bf16_r32"),
        ("mxfp8", "intel_mm_mxfp8_x_r32"),
    ] {
        let plan = lower_mm(32, 4096, 4096, fname, &[]);
        let got = steps(&plan);
        assert_eq!(got[0].entry, want, "{fname} partial");
        check_ze_limits(&text_of(&plan.steps[0]), &format!("{want}_partial"));
        // The bf16-output reduce narrows on store.

        // The f32 reduce keeps plain f32 stores.
        check_ze_limits(&text_of(&plan.steps[1]), "intel_mm_reduce_f32");
    }
    // A bf16 output pins `Y_BF16` in the reduce.
    let base = linear(&[Dim::bounded(Rows, 64)], 4096, 4096);
    let act = named("bf16").unwrap();
    let dev = Device::default()
        .on(b70_platform())
        .pinned(Pins::all(named("bf16").unwrap()).outputs(act))
        .with_compute(Compute::Bf16);
    let plan = lower(&base, 0, &[(Rows, 32)], &dev).unwrap();
    let got = steps(&plan);
    assert_eq!(got.len(), 2, "{got:?}");
    assert_eq!(got[1].entry, "intel_mm_reduce");
    let text = text_of(&plan.steps[1]);
    assert!(text.contains("#define Y_BF16 1"), "reduce lost Y_BF16");
    check_ze_limits(&text, "intel_mm_reduce_bf16");
}
