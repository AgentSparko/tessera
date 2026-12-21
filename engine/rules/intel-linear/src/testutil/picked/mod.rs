//! CPU and offline gates for the picked MXFP8 GEMV.

//! Each pair owns one matrix, writes zeros outside.

use std::process::Command;

use tessera_gpukit::LowerPlatform;
use tessera_graph::DimName::Rows;
use tessera_graph::{Dim, Graph};
use tessera_lower::form::named;
use tessera_lower::{Compute, Device, Knobs, Pins, Plan, Recipe, Settings, Source, lower};
use tessera_testkit::Scratch;
use tessera_testkit::{Noise, graphs::picked};

use super::b70_platform;
use super::gemv_harness::{
    f32_bf16_bits, picked_cells, picked_close, picked_feed, picked_fill, picked_gap, picked_packed,
    picked_router, picked_view,
};
use super::gemv_mxfp8_v2::{opencl, ze_compile_pair};
use super::intel_gpu;
use crate::gemv::{GemvForm, Sched, V2_SOURCE, scaled_choice, scaled_dims};
use crate::picked_mxfp8::{COMMON, DOTS_END, Variant};

const FIRST: u32 = 128;
const COUNT: u32 = 128;

/// Knobs with `spec` applied, panicking on a bad one.
fn knobs_from(spec: Option<&str>) -> Knobs {
    let mut knobs = Knobs::default();
    if let Some(spec) = spec {
        knobs
            .parse(spec)
            .unwrap_or_else(|e| panic!("knob {spec}: {e}"));
    }
    knobs
}

/// Fibers park, run, then park again across groups.
const PICKED_SCHED: &str = r#"
static uint g_parked, g_fired;
static void fiber_loop(void) {
    for (;;) {
        g_st[g_cur] = ST_PARK;
        g_parked++;
        fiber_yield();
        fiber_body();
        g_st[g_cur] = ST_DONE;
        g_fired++;
        fiber_yield();
    }
}
/* Wake each sub-group with sixteen parked lanes, then the group barrier. */
static int awake(uint nsg, uint threads, const uint *count) {
    int woke = 0;
    for (uint s = 0u; s < nsg; s++) {
        if (!sg_ready(s)) continue;
        g_sg_wait[s] = 0u;
        woke = 1;
        for (uint l = 0u; l < 16u; l++) {
            if (g_st[s * 16u + l] == ST_SG) {
                g_st[s * 16u + l] = ST_RUN;
                q_push(s * 16u + l);
            }
        }
    }
    if (g_wg_wait != 0u && g_wg_wait == threads - *count) {
        g_wg_wait = 0u;
        woke = 1;
        for (uint t = 0u; t < threads; t++) {
            if (g_st[t] == ST_WG) {
                g_st[t] = ST_RUN;
                q_push(t);
            }
        }
    }
    return woke;
}
/* Run ready fibers until `count` reaches the thread count. */
static void drain(uint nsg, uint threads, const uint *count, uint gid, uint pair) {
    while (*count < threads) {
        int progressed = 0;
        while (!q_empty()) {
            uint t = q_pop();
            if (g_st[t] != ST_RUN) continue;
            progressed = 1;
            fiber_enter(t);
            progressed |= awake(nsg, threads, count);
        }
        progressed |= awake(nsg, threads, count);
        if (*count >= threads) return;
        if (!progressed) {
            fprintf(stderr, "deadlock gid=%u pair=%u\n", gid, pair);
            exit(3);
        }
    }
}
/* Move every fiber in state `from` to ready, then run until `count` is full. */
static void wake(uint nsg, uint threads, uint *count, int from, uint gid, uint pair) {
    g_qh = g_qt = 0u;
    *count = 0u;
    for (uint t = 0u; t < threads; t++) {
        if (g_st[t] != from) continue;
        g_st[t] = ST_RUN;
        q_push(t);
    }
    drain(nsg, threads, count, gid, pair);
}
static uint g_spun;
static void run_range(uint groups, uint lo, uint hi, uint threads) {
    g_wg_threads = threads;
    uint nsg = threads >> 4u;
    if (g_spun != threads) {
        g_spun = threads;
        g_qh = g_qt = 0u;
        g_parked = 0u;
        for (uint t = 0u; t < threads; t++) {
            g_st[t] = ST_RUN;
            fiber_make(t, fiber_loop);
            q_push(t);
        }
        drain(nsg, threads, &g_parked, 0u, 0u);
    }
    for (uint pr = lo; pr < hi; pr++) {
        for (uint g = 0u; g < groups; g++) {
            g_wg_gid = g;
            g_wg_pair = pr;
            g_wg_wait = 0u;
            for (uint s = 0u; s < nsg; s++) g_sg_wait[s] = 0u;
            wake(nsg, threads, &g_fired, ST_PARK, g, pr);
            wake(nsg, threads, &g_parked, ST_DONE, g, pr);
        }
    }
}
"#;

/// The output buffer, its poison guards and the row comparison.
const PICKED_GUARDS: &str = r#"
#define GUARD 8u
#define POISON 0xA5A5A5A5u
static elem_t *g_buf;
static size_t g_row_elems;
static elem_t *row_of(uint pair) { return g_buf + GUARD + (size_t)pair * g_row_elems; }
static int rows_match(uint pair, const elem_t *want) {
    const elem_t *got = row_of(pair);
    for (uint c = 0u; c < g_n; c++) {
        if (memcmp(&got[c], &want[c], sizeof(elem_t)) != 0) {
            fprintf(stderr, "BIT_MISMATCH pair=%u col=%u got=%s ref=%s\n", pair, c,
                    elem_hex(got[c]), elem_hex(want[c]));
            return 0;
        }
    }
    return 1;
}
static int rows_zero(uint pair) {
    const elem_t *got = row_of(pair);
    elem_t zero;
    memset(&zero, 0, sizeof(elem_t));
    for (uint c = 0u; c < g_n; c++) {
        if (memcmp(&got[c], &zero, sizeof(elem_t)) != 0) {
            fprintf(stderr, "NONZERO_UNOWNED pair=%u col=%u got=%s\n", pair, c,
                    elem_hex(got[c]));
            return 0;
        }
    }
    return 1;
}
static int row_poison(uint pair) {
    const unsigned *raw = (const unsigned *)(g_buf + GUARD + (size_t)pair * g_row_elems);
    size_t words = g_row_elems * (sizeof(elem_t) / 4u);
    for (size_t i = 0; i < words; i++) {
        if (raw[i] != POISON) {
            fprintf(stderr, "WROTE_UNASKED pair=%u word=%zu = %08x\n", pair, i, raw[i]);
            return 0;
        }
    }
    return 1;
}
static int guards_clean(uint pairs) {
    const unsigned *raw = (const unsigned *)g_buf;
    size_t words = (GUARD + (size_t)pairs * g_row_elems) * (sizeof(elem_t) / 4u);
    for (size_t i = 0; i < GUARD * sizeof(elem_t) / 4u; i++) {
        if (raw[i] != POISON) {
            fprintf(stderr, "GUARD_HEAD at %zu = %08x\n", i, raw[i]);
            return 0;
        }
    }
    const unsigned *tail = raw + words;
    for (size_t i = 0; i < GUARD * sizeof(elem_t) / 4u; i++) {
        if (tail[i] != POISON) {
            fprintf(stderr, "GUARD_TAIL at %zu = %08x\n", i, tail[i]);
            return 0;
        }
    }
    return 1;
}
"#;

/// Data generation, both launches and the bit-exact comparison.
const MAIN: &str = r#"
static float *g_xf;
static ushort *g_xb;
static uchar *g_wbase;
static size_t g_rb;
static const void *x_ptr(void) {
#ifdef X_BF16
    return g_xb;
#else
    return g_xf;
#endif
}
int main(int argc, char **argv) {
    if (argc < 13) return 2;
    uint n = (uint)atoi(argv[1]);
    uint k = (uint)atoi(argv[2]);
    uint pairs = (uint)atoi(argv[3]);
    uint repeat = (uint)atoi(argv[4]);
    uint count = (uint)atoi(argv[5]);
    uint first = (uint)atoi(argv[6]);
    uint stride = (uint)atoi(argv[7]);
    uint offset = (uint)atoi(argv[8]);
    uint groups = (uint)atoi(argv[9]);
    uint threads = (uint)atoi(argv[10]);
    uint lo = (uint)atoi(argv[11]);
    uint hi = (uint)atoi(argv[12]);
    if (hi > pairs) hi = pairs;
    uint ng = k >> 5u;
    g_rb = (size_t)ng * 33u;
    size_t rows = (size_t)count * stride;
    g_wbase = (uchar *)malloc(rows * g_rb);
    if (!g_wbase) { fprintf(stderr, "oom weights\n"); return 2; }
    for (size_t i = 0; i < rows * g_rb; i++) g_wbase[i] = (uchar)(next_u32() >> 8);
    for (size_t b = 0; b < rows * ng; b++) {
        uchar *blk = g_wbase + b * 33u;
        blk[0] = (uchar)(117u + (next_u32() % 6u));
        if ((b & 3u) == 0u) {
            blk[1] = 0x00u; blk[2] = 0x80u; blk[3] = 0x01u; blk[4] = 0x07u;
            blk[5] = 0x81u; blk[6] = 0x87u; blk[7] = 0x7fu; blk[8] = 0xffu;
            blk[9] = 0x08u; blk[10] = 0x7eu; blk[11] = 0xfeu;
        }
    }
    size_t xlen = (size_t)(pairs / repeat) * k;
    g_xf = (float *)calloc(xlen, sizeof(float));
    g_xb = (ushort *)calloc(xlen, sizeof(ushort));
    for (size_t i = 0; i < xlen; i++) {
        float v = ((float)((int)(next_u32() % 255u) - 127)) * 0.015625f;
        ushort bfv = f2bf(v);
        g_xb[i] = bfv;
#ifdef X_BF16
        g_xf[i] = bf2f(bfv);
#else
        g_xf[i] = v;
#endif
    }
    uint *ids = (uint *)calloc(pairs, sizeof(uint));
    uint owned = 0u;
    for (uint p = 0u; p < pairs; p++) {
        uint r = next_u32();
        switch (p % 4u) {
            case 0u: ids[p] = r % first; break;
            case 1u: case 2u: ids[p] = first + (r % count); break;
            default: ids[p] = first + count + (r % (512u - first - count)); break;
        }
        if (ids[p] >= first && ids[p] - first < count) owned++;
    }
    g_row_elems = n;
    size_t cells = GUARD + (size_t)pairs * n + GUARD;
    g_buf = (elem_t *)malloc(cells * sizeof(elem_t));
    if (!g_buf) { fprintf(stderr, "oom out\n"); return 2; }
    memset(g_buf, 0xA5, cells * sizeof(elem_t));
    g_n = n; g_k = k; g_mode = 0u; g_m = pairs;
    g_ids = ids; g_count = count; g_stride = stride; g_offset = offset;
    g_repeat = repeat; g_first = first;
    g_other = x_ptr();
    g_bias = (const uchar *)x_ptr();
    g_w = g_wbase;
    g_out = row_of(0u);
    g_use_picked = 1;
    g_x = x_ptr();
    run_range(groups, lo, hi, threads);
    if (!guards_clean(pairs)) return 7;
    for (uint p = 0u; p < pairs; p++) {
        if (p >= lo && p < hi) continue;
        if (!row_poison(p)) return 9;
    }
    elem_t *ref = (elem_t *)malloc((size_t)n * sizeof(elem_t));
    double max_err = 0.0;
    uint checked = 0u, zeroed = 0u;
    for (uint p = lo; p < hi; p++) {
        uint raw = ids[p];
        if (raw < first || raw - first >= count) {
            if (!rows_zero(p)) return 6;
            zeroed++;
            continue;
        }
        size_t xr = (size_t)(p / repeat) * k;
        size_t mrow = (size_t)(raw - first) * stride + offset;
        g_use_picked = 0;
#ifdef X_BF16
        g_x = g_xb + xr;
#else
        g_x = g_xf + xr;
#endif
        g_w = g_wbase + mrow * g_rb;
        g_out = ref;
        run_range(groups, 0u, 1u, threads);
        if (!rows_match(p, ref)) return 4;
        checked++;
        for (uint c = 0u; c < n; c++) {
            const uchar *wrow = g_wbase + (mrow + c) * g_rb;
            double acc = 0.0;
            for (uint b2 = 0u; b2 < ng; b2++) {
                const uchar *blk = wrow + (size_t)b2 * 33u;
                double sc = e8m0_ref(blk[0]);
                double part = 0.0;
                for (uint j = 0u; j < 32u; j++) {
                    part += e4m3_ref(blk[1u + j]) * (double)g_xf[xr + (size_t)b2 * 32u + j];
                }
                acc += sc * part;
            }
            float want = (float)acc;
            elem_t got = row_of(p)[c];
#ifdef Y_BF16
            double err = fabs((double)bf2f(got) - (double)bf2f(f2bf(want)));
            // One bf16 step either side of the tie between the kernel's f32
            // total and the f64 one.
            double tol = 1e-3 * (fabs((double)want) + 1.0) + 0.016 * fabs((double)want);
#else
            double err = fabs((double)got - (double)want);
            double tol = 1e-3 * (fabs((double)want) + 1.0);
#endif
            if (err > tol) {
                fprintf(stderr, "REF_MISMATCH pair=%u col=%u err=%g want=%g\n", p, c, err, want);
                return 5;
            }
            if (err > max_err) max_err = err;
        }
    }
    if (owned == 0u || owned == pairs) {
        fprintf(stderr, "coverage owned=%u of %u\n", owned, pairs);
        return 8;
    }
    printf("PASS [%u,%u) owned=%u unowned=%u max_err=%.3e\n", lo, hi, checked, zeroed,
           max_err);
    return 0;
}
"#;

/// Chunk size: ten chunks max, two rows min.
fn chunk(pairs: usize) -> usize {
    pairs.div_ceil(10).max(2)
}

#[allow(clippy::too_many_arguments)]
fn parity(
    dir: &std::path::Path,
    tag: &str,
    n: usize,
    k: usize,
    pairs: usize,
    repeat: usize,
    stride: usize,
    offset: usize,
    x_bf16: bool,
    y_bf16: bool,
    spec: Option<&str>,
    want: &'static str,
) -> String {
    let t = texts(n, k, x_bf16, y_bf16, spec);
    assert_eq!(t.sched, want, "{tag}: schedule");
    let src = format!(
        "{}{}\n{}\n{}{}{}\n#undef local\n#define local static\n{}\n{}\n{}\n{}{}{}{}{}{}{MAIN}",
        opencl::FIBER_SHIM,
        t.picked_defines,
        opencl::elem_typedef(y_bf16),
        t.common,
        opencl::DOTS_BUILTINS,
        t.dots,
        t.body,
        t.dense_defines,
        t.body,
        opencl::FIBER_QUEUE,
        opencl::FIBER_GLOBALS,
        opencl::PICKED_ENTRY,
        opencl::FIBER_REFS,
        PICKED_SCHED,
        PICKED_GUARDS,
    );
    // One program serves every pair count, so compile it once.
    let bin = dir.join(format!("fiber-{}", src_key(&src)));
    if !bin.exists() {
        let c_file = dir.join(format!("fiber-{}.c", src_key(&src)));
        std::fs::write(&c_file, &src).expect("write c");
        let cc = Command::new("clang")
            .args(["-O2", "-ffp-contract=off", "-x", "c"])
            .arg(&c_file)
            .arg("-o")
            .arg(&bin)
            .arg("-lm")
            .output()
            .expect("clang");
        assert!(
            cc.status.success(),
            "{tag}: clang failed:\n{}",
            String::from_utf8_lossy(&cc.stderr)
        );
        let _ = std::fs::remove_file(&c_file);
    }
    // Pairs are independent, so chunks run in parallel.
    let chunks: Vec<(u32, u32)> = (0..pairs as u32)
        .step_by(chunk(pairs))
        .map(|lo| (lo, (lo + chunk(pairs) as u32).min(pairs as u32)))
        .collect();
    let lines = std::thread::scope(|scope| {
        let jobs: Vec<_> = chunks
            .clone()
            .into_iter()
            .map(|(lo, hi)| {
                let bin = bin.clone();
                scope.spawn(move || {
                    Command::new(&bin)
                        .args([
                            n.to_string(),
                            k.to_string(),
                            pairs.to_string(),
                            repeat.to_string(),
                            COUNT.to_string(),
                            FIRST.to_string(),
                            stride.to_string(),
                            offset.to_string(),
                            t.groups.to_string(),
                            t.threads.to_string(),
                            lo.to_string(),
                            hi.to_string(),
                        ])
                        .output()
                        .expect("run fiber")
                })
            })
            .collect();
        jobs.into_iter()
            .map(|j| {
                let run = j.join().expect("chunk thread");
                format!(
                    "{}{}",
                    String::from_utf8_lossy(&run.stdout),
                    String::from_utf8_lossy(&run.stderr)
                )
            })
            .zip(chunks)
            .map(|(out, (lo, hi))| {
                assert!(
                    out.contains("PASS"),
                    "{tag}: {n}x{k} pairs={pairs} [{lo},{hi}) repeat={repeat} \
                     stride={stride} offset={offset} x_bf16={x_bf16} y_bf16={y_bf16} \
                     sched={} spec={spec:?}: {out}",
                    t.sched
                );
                out.trim().to_string()
            })
            .collect::<Vec<_>>()
    });
    lines.join(" ")
}

/// Short digest of one generated C program.
fn src_key(src: &str) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    src.hash(&mut h);
    format!("{:016x}", h.finish())
}

/// True when the host has `clang`.
fn have_clang() -> bool {
    Command::new("clang").arg("--version").output().is_ok()
}

/// One schedule, two pair counts, two io forms.
#[allow(clippy::too_many_arguments)]
fn parity_schedule(
    tag: &str,
    spec: Option<&str>,
    n: usize,
    k: usize,
    counts: [usize; 2],
    want: &'static str,
) {
    if !have_clang() {
        eprintln!("clang unavailable, skipping picked CPU parity");
        return;
    }
    let dir = Scratch::new("picked-mxfp8-parity");
    for pairs in counts {
        for (xb, yb) in [(false, false), (true, true)] {
            let name = format!("{n}x{k}_{tag}_p{pairs}_x{xb}_y{yb}");
            let line = parity(&dir, &name, n, k, pairs, 10, n, 0, xb, yb, spec, want);
            println!("{name}: {line}");
        }
    }
}

/// The Wide-M body at a gate projection's width.
pub fn parity_wide_m() {
    parity_schedule("m", None, 640, 1024, [10, 30], "m");
}

/// The Coop body at the same shape, floor raised.
pub fn parity_coop() {
    parity_schedule(
        "coop",
        Some("intel_gemv:narrow_max_n=1024"),
        640,
        1024,
        [10, 20],
        "coop",
    );
}

/// Split-K with the width floor met, two even strips.
pub fn parity_split_k() {
    parity_schedule(
        "sk",
        Some("intel_gemv:wide_min_n=512"),
        640,
        1024,
        [10, 20],
        "sk",
    );
}

/// A shallow row, only reached by the wide-M body.
pub fn parity_shallow() {
    if !have_clang() {
        eprintln!("clang unavailable, skipping picked CPU parity");
        return;
    }
    let dir = Scratch::new("picked-mxfp8-shallow");
    for pairs in [10usize, 20] {
        for (xb, yb) in [(false, false), (false, true), (true, false), (true, true)] {
            let name = format!("1024x256_m_p{pairs}_x{xb}_y{yb}");
            let line = parity(&dir, &name, 1024, 256, pairs, 1, 1024, 0, xb, yb, None, "m");
            println!("{name}: {line}");
        }
    }
}

/// A deep matrix read at its second half.
pub fn parity_stride() {
    if !have_clang() {
        eprintln!("clang unavailable, skipping picked CPU parity");
        return;
    }
    let dir = Scratch::new("picked-mxfp8-stride");
    for (n, k, repeat, pairs) in [(640usize, 1024usize, 10usize, 10usize), (1024, 640, 1, 20)] {
        for (xb, yb) in [(false, false), (true, true)] {
            let name = format!("stride_{n}x{k}_p{pairs}_x{xb}_y{yb}");
            let line = parity(
                &dir,
                &name,
                n,
                k,
                pairs,
                repeat,
                2 * n,
                n,
                xb,
                yb,
                None,
                "m",
            );
            println!("{name}: {line}");
        }
    }
}

/// The offline gate for every generated picked source.
pub fn ocloc_gate() {
    for (tag, n, k, spec) in [
        ("640x2560_m", 640usize, 2560usize, None),
        (
            "640x2560_coop",
            640,
            2560,
            Some("intel_gemv:narrow_max_n=1024"),
        ),
        ("640x2560_sk", 640, 2560, Some("intel_gemv:wide_min_n=512")),
        ("2560x640_m", 2560, 640, None),
    ] {
        for (xtag, xb) in [("f32", false), ("a", true)] {
            for (ytag, yb) in [("f32", false), ("y", true)] {
                let t = texts(n, k, xb, yb, spec);
                let text = format!("{}{}{}{}", t.picked_defines, t.common, t.dots, t.body);
                assert!(text.contains("#define PICKED 1"), "{tag}: picked define");
                let otag = format!("{tag}_{xtag}{ytag}");
                ze_compile_pair(
                    &text,
                    &otag,
                    &format!("picked-mxfp8-ocloc-{otag}"),
                    t.smem,
                    t.threads,
                );
            }
        }
    }
}

/// The lowered picked site: rule, entry, grid.
fn lower_picked(pairs: u64, n: u64, k: u64, spec: Option<&str>) -> Vec<(String, String, String)> {
    let form = named("mxfp8").expect("mxfp8 form");
    let mut pins = Pins::all(form);
    pins = pins.pin("router", named("bf16").expect("bf16"));
    let knobs = knobs_from(spec);
    let recipe = Recipe {
        pins,
        shape: knobs,
        ..Recipe::default()
    };
    let dev = Device::default().on(b70_platform()).with(&recipe);
    let g = picked(&[Dim::bounded(Rows, pairs.max(16) / 2)], [128, k, n]);
    let plan = lower(&g, 0, &[(Rows, pairs / 2)], &dev).expect("lower");
    plan.steps
        .iter()
        .map(|s| {
            let grid = format!("{:?}", s.launches()[0].shape);
            (s.rule.to_string(), s.kernel.entry().to_string(), grid)
        })
        .collect()
}

/// Chip `0xe223` is on, so off names its rules.
fn picked_names(pairs: u64, n: u64, k: u64, spec: &str) -> Vec<String> {
    lower_picked(pairs, n, k, Some(spec))
        .iter()
        .map(|(r, _, _)| r.clone())
        .collect()
}

/// Knob off keeps generic, knob on takes the GEMV.
pub fn plan_gate() {
    let names = picked_names(10, 640, 2560, "intel_picked_mxfp8:on=0");
    assert!(
        names.iter().any(|r| r == "picked"),
        "knob off keeps the generic rule: {names:?}"
    );
    assert!(
        !names.iter().any(|r| r == "intel_picked_mxfp8"),
        "{names:?}"
    );
    let off = lower_picked(10, 640, 2560, Some("intel_picked_mxfp8:on=0"));
    let generic: Vec<String> = off
        .iter()
        .filter(|(r, _, _)| r == "picked")
        .map(|(_, e, _)| e.clone())
        .collect();
    assert!(
        generic.iter().all(|e| e.starts_with("picked_mxfp8")),
        "generic entries: {generic:?}"
    );

    let on = lower_picked(10, 640, 2560, Some("intel_picked_mxfp8:on=1"));
    let taken: Vec<&(String, String, String)> = on
        .iter()
        .filter(|(r, _, _)| r == "intel_picked_mxfp8")
        .collect();
    assert_eq!(taken.len(), 1, "the picked site lowers to the GEMV: {on:?}");
    assert!(
        taken[0].1.starts_with("intel_picked_mxfp8"),
        "entry {}",
        taken[0].1
    );
    // One band per group, one group per pair row.
    assert!(taken[0].2.contains("down: 10"), "pair axis: {}", taken[0].2);
    assert!(!on.iter().any(|(r, _, _)| r == "picked"), "{on:?}");
}

/// The `0xe223` entry ships the walk by default.
pub fn chip_gate() {
    let names = picked_names(10, 640, 2560, "intel_gemv:row_chunk=4");
    assert!(
        names.iter().any(|r| r == "intel_picked_mxfp8"),
        "the chip entry ships the GEMV: {names:?}"
    );
}

/// The dense kernel at one row compiles the same schedule.
pub fn schedule_gate() {
    let t = texts(640, 2560, false, false, None);
    let g = tessera_testkit::graphs::linear(&[Dim::bounded(Rows, 16)], 2560, 640);
    let form = named("mxfp8").expect("mxfp8");
    let dev = Device::default().on(b70_platform()).with(&Recipe {
        pins: Pins::all(form),
        ..Recipe::default()
    });
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lower");
    let dense = plan
        .steps
        .iter()
        .find(|s| s.kernel.name().starts_with("intel_gemv_mxfp8"))
        .expect("a dense mxfp8 gemv");
    let want = if t.sched == "sk" { "sk" } else { t.sched };
    assert!(
        dense.kernel.entry().ends_with(&format!("_{want}")),
        "dense {} vs picked {}",
        dense.kernel.entry(),
        t.entry
    );
    let Source::Fixed { .. } = dense.kernel.source() else {
        panic!("dense mxfp8 gemv ships fixed text");
    };
}

/// Knob off keeps the generic walk, on takes the GEMV.
pub(crate) const PICKED_OFF: &str = "intel_picked_mxfp8:on=0";

/// The knob that moves the picked site onto the GEMV.
pub(crate) const PICKED_ON: &str = "intel_picked_mxfp8:on=1";

/// Experts per case, so one packed set stays one buffer.
pub(crate) const PICKED_EXPERTS: usize = 16;

/// Out x in shapes for both picked runs.
pub(crate) const PICKED_SHAPES: [(usize, usize); 2] = [(640, 2560), (2560, 640)];

/// Pair rows per case: ten picks, then forty over four.
pub(crate) const PICKED_ROWS: [usize; 2] = [5, 20];

/// The graph and plan one run lowers to under `spec`.
pub(crate) fn picked_plan(
    plat: &LowerPlatform,
    spec: &str,
    rows: usize,
    n: usize,
    k: usize,
    compute: Compute,
) -> (tessera_graph::Graph, Plan) {
    let form = named("mxfp8").expect("mxfp8");
    let bf16 = named("bf16").expect("bf16");
    let knobs = knobs_from(Some(spec));
    let pins = Pins::all(form).pin("router", bf16).activations(bf16);
    let dev = Device::default()
        .on(plat.clone())
        .with(&Recipe {
            pins,
            shape: knobs,
            ..Recipe::default()
        })
        .with_compute(compute);
    let g = picked(
        &[Dim::bounded(Rows, (2 * rows).max(16) as u64 / 2)],
        [PICKED_EXPERTS as u64, k as u64, n as u64],
    );
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).expect("lower");
    (g, plan)
}

/// The weight slot whose tensor has `rank` dimensions.
pub(crate) fn picked_slot(g: &tessera_graph::Graph, rank: usize) -> u32 {
    g.weights
        .iter()
        .position(|w| w.ty.rank() == rank)
        .unwrap_or_else(|| panic!("weight rank {rank}")) as u32
}

/// One picked device case: its shape, feeds, and shared set.
pub(crate) struct PickedCase<'a> {
    plat: &'a LowerPlatform,
    settings: &'a Settings,
    rows: usize,
    n: usize,
    k: usize,
    packed: &'a [u8],
    x: &'a tessera_interp::Tensor,
    router: &'a tessera_interp::Tensor,
}

impl PickedCase<'_> {
    /// Lowers with `spec`, loads every buffer, returns output bits.
    fn device(&self, spec: &str) -> Vec<u32> {
        let (g, plan) = picked_plan(self.plat, spec, self.rows, self.n, self.k, Compute::Bf16);
        let taken: Vec<String> = plan
            .steps
            .iter()
            .filter(|s| s.rule == "intel_picked_mxfp8")
            .map(|s| s.kernel.entry().to_string())
            .collect();
        if spec == PICKED_ON {
            assert_eq!(taken.len(), 1, "{spec}: one GEMV step: {taken:?}");
            assert!(
                taken[0].starts_with("intel_picked_mxfp8"),
                "entry {}",
                taken[0]
            );
        } else {
            assert!(taken.is_empty(), "{spec}: GEMV stepped in: {taken:?}");
        }
        let gate = picked_slot(&g, 2);
        let set = picked_slot(&g, 3);
        picked_view(&plan, gate, self.router);
        picked_fill(&plan, set, self.packed);
        let mut runner = tessera_run_device::open(plan, self.settings).expect("open");
        runner.load(gate, self.router.view()).expect("load router");
        runner.load_packed(set, self.packed).expect("load packed");
        let out = runner.run(&[self.x.view()]).expect("run").remove(0);
        out.floats()
            .expect("floats")
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }
}

/// One e4m3 code at its e8m0 block scale.
fn mxfp8_value(scale: u8, b: u8) -> f32 {
    let sc = f32::from_bits(u32::from(scale) << 23);
    let (e, m) = ((b >> 3) & 0xf, b & 7);
    let mag = match (e, m) {
        (15, 7) => 0.0,
        (0, _) => f32::from(m) / 512.0,
        _ => (1.0 + f32::from(m) / 8.0) * 2f32.powi(i32::from(e) - 7),
    };
    (if b & 0x80 != 0 { -mag } else { mag }) * sc
}

/// The set's values, decoded from the bytes the device loads.
pub(crate) fn picked_set(n: usize, k: usize, packed: &[u8]) -> tessera_interp::Tensor {
    let out = 2 * n;
    let ng = k / 32;
    let mut vals = vec![0f32; PICKED_EXPERTS * k * out];
    for (row, blocks) in packed.chunks_exact(ng * 33).enumerate() {
        for (g, blk) in blocks.as_chunks::<33>().0.iter().enumerate() {
            for (j, &b) in blk[1..].iter().enumerate() {
                vals[row * k + g * 32 + j] = mxfp8_value(blk[0], b);
            }
        }
    }
    tessera_interp::Tensor::f32(vec![PICKED_EXPERTS, out, k], vals)
}

/// `t`'s values on the bf16 grid, same cells.
pub(crate) fn bf16_grid(t: &tessera_interp::Tensor) -> tessera_interp::Tensor {
    let vals: Vec<f32> = t
        .floats()
        .expect("floats")
        .iter()
        .map(|&v| f32::from_bits(u32::from(f32_bf16_bits(v)) << 16))
        .collect();
    let (rows, cols) = t.rows();
    tessera_interp::Tensor::f32(vec![rows, cols], vals)
}

/// The router and decoded set in the graph's weight slots.
pub(crate) fn picked_tensors(
    g: &Graph,
    gate: u32,
    set: u32,
    router: &tessera_interp::Tensor,
    packed: &[u8],
    n: usize,
    k: usize,
) -> Vec<tessera_interp::Tensor> {
    let mut slots: Vec<Option<tessera_interp::Tensor>> = vec![None; g.weights.len()];
    slots[set as usize] = Some(picked_set(n, k, packed));
    slots[gate as usize] = Some(router.clone());
    slots.into_iter().map(|t| t.expect("a weight")).collect()
}

/// The interpreter's output for one picked case.
pub(crate) fn picked_reference(
    g: &Graph,
    weights: &[tessera_interp::Tensor],
    x: &tessera_interp::Tensor,
) -> Vec<f32> {
    let out = tessera_interp::run(g, weights, 0, std::slice::from_ref(x)).expect("interp run");
    out[0].floats().expect("floats").to_vec()
}

/// The new picked kernel against the old one on device.
pub fn picked_gpu_parity() {
    let (settings, plat) = intel_gpu();
    let mut noise = Noise(0x51a7_33c9_1024_u64);
    let mut failed = Vec::new();
    for (n, k) in PICKED_SHAPES {
        let mut packed: Option<Vec<u8>> = None;
        for rows in PICKED_ROWS {
            let (g, plan) = picked_plan(&plat, PICKED_ON, rows, n, k, Compute::Bf16);
            let (gate, set) = (picked_slot(&g, 2), picked_slot(&g, 3));
            // The set ignores `rows`, so one build serves every plan.
            let bytes = packed.get_or_insert_with(|| picked_packed(&plan, set));
            let router = picked_router(&plan, gate, &mut noise);
            let x = picked_feed(&plan, rows, k, &mut noise);
            let cells = picked_cells(&plan);
            // The plan reads `x` as fed, so the reference matches.
            let fed = x.floats().expect("fed floats").to_vec();
            let want = picked_reference(
                &g,
                &picked_tensors(&g, gate, set, &bf16_grid(&router), bytes, n, k),
                &tessera_interp::Tensor::f32(vec![rows, k], fed),
            );
            let case = PickedCase {
                plat: &plat,
                settings: &settings,
                rows,
                n,
                k,
                packed: bytes,
                x: &x,
                router: &router,
            };
            let off = case.device(PICKED_OFF);
            let on = case.device(PICKED_ON);
            assert_eq!(off.len(), cells, "output cells");
            assert_eq!(on.len(), cells, "output cells");
            let bits = |v: &[u32]| v.iter().map(|b| f32::from_bits(*b)).collect::<Vec<_>>();
            let (off, on) = (bits(&off), bits(&on));
            let tag = format!("out {n} in {k} pairs {}", 2 * rows);
            // Every case reports before any of them fails the test.
            let over_off = picked_close(&format!("{tag} {PICKED_OFF}"), &off, &want);
            let over_on = picked_close(&format!("{tag} {PICKED_ON}"), &on, &want);
            let (bits, rel) = picked_gap(&tag, &off, &on);
            // The new kernel may differ in a few BF16 steps.
            let few = bits <= cells / 200 && rel <= 0.02;
            if !(few && over_off == 0 && over_on == 0) {
                failed.push(format!(
                    "{tag}: {bits} differ, gap {rel:.3e}, past off {over_off} on {over_on}"
                ));
            }
        }
    }
    assert!(failed.is_empty(), "cases out of bounds: {failed:#?}");
}

/// Compile pieces for one harness over both entries.
pub(crate) struct Texts {
    pub(crate) entry: String,
    pub(crate) sched: &'static str,
    pub(crate) picked_defines: String,
    pub(crate) dense_defines: String,
    pub(crate) common: &'static str,
    pub(crate) dots: &'static str,
    pub(crate) body: &'static str,
    pub(crate) groups: usize,
    pub(crate) threads: usize,
    pub(crate) smem: usize,
}

/// The schedule, grid and compile pieces for one shape.
pub(crate) fn texts(n: usize, k: usize, x_bf16: bool, y_bf16: bool, spec: Option<&str>) -> Texts {
    let knobs = knobs_from(spec);
    let tune = crate::gemv::Tune::of(&knobs);
    let choice = scaled_choice(&tune, GemvForm::Mxfp8, n, k);
    let (sg, threads, groups, smem) = scaled_dims(GemvForm::Mxfp8, choice, n, 1);
    let variant = Variant {
        kind: GemvForm::Mxfp8,
        choice,
        sg,
        x_bf16,
        y_bf16,
    };
    let sched = match choice.sched {
        Sched::SplitK => "sk",
        Sched::Coop => "coop",
        Sched::WideM => "m",
        Sched::WideR2 => "r",
    };
    Texts {
        entry: variant.entry().to_string(),
        sched,
        picked_defines: variant.defines("intel_picked_mxfp8_entry", true),
        dense_defines: format!(
            "#undef PICKED\n#undef MX_V2_SIG\n#undef MX_V2_ARGS\n#undef INTEL_GEMV_ENTRY\n{}",
            variant.defines("intel_picked_mxfp8_dense", false)
        ),
        common: COMMON,
        dots: DOTS_END,
        body: V2_SOURCE,
        groups,
        threads,
        smem,
    }
}
