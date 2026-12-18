//! Host parity harness for multi-row dense trellis decode.

use std::path::PathBuf;
use std::process::Command;

use crate::{COMMON, DECODE, DECODE_MULTI};

/// The dense trellis form of a half-width and book.
pub fn dense_form(k2: u32, book: u32) -> String {
    let kname = match k2 {
        4 => "2",
        6 => "3",
        8 => "4",
        _ => panic!("k2={k2}"),
    };
    let book_name = match book {
        0 => "",
        1 => "_mul1",
        2 => "_pmcgx",
        _ => panic!("book={book}"),
    };
    format!("trellis_k{kname}{book_name}")
}

/// Stripe count of a dense entry name.
pub fn stripes_in(entry: &str) -> usize {
    let Some(rest) = entry.split("_s").nth(1) else {
        return 1;
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().expect("stripe digits")
}

const HOST_HEAD: &str = r#"
#define _XOPEN_SOURCE 700
#include <math.h>
#include <setjmp.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>
typedef unsigned uint; typedef unsigned long ulong; typedef unsigned short ushort; typedef unsigned char uchar; typedef _Float16 half; typedef struct { float s0, s1; } float2;
// Fiber-based single-threaded OpenCL C walk.
#define MAX_WG_N 128
#define FIBER_STACK (64 * 1024)
"#;

/// Host entry points, after the fiber walk.
const HOST_SHIM: &str = r#"
static uint g_ng0 = 1u, g_ng1 = 1u;
#define run_wg(FN, GX, GY) run_wg_ex((FN), 128u, 16u, (GX), (GY))
static inline uint get_num_groups(uint d) {
    return d == 0u ? g_ng0 : (d == 1u ? g_ng1 : 1u);
}
static inline uint as_uint(float f) { uint u; memcpy(&u, &f, 4); return u; }
static inline float as_float(uint u) { float f; memcpy(&f, &u, 4); return f; }
static inline half as_half(ushort u) { half h; memcpy(&h, &u, 2); return h; }
static inline ushort as_ushort_h(half h) { ushort u; memcpy(&u, &h, 2); return u; }
#define as_ushort(x) as_ushort_h((half)(x))
static inline half h_abs(half x) { return (half)fabsf((float)x); }
static inline half h_copysign(half x, half y) { return (half)copysignf((float)x, (float)y); }
static inline float f_fma(float a, float b, float c) { return fmaf(a, b, c); }
static inline half h_fma(half a, half b, half c) {
    return (half)fmaf((float)a, (float)b, (float)c);
}
#define fabs(x) _Generic((x), half: h_abs, default: fabsf)(x)
#define copysign(x, y) _Generic((x), half: h_copysign, default: copysignf)((x), (y))
#define fma(a, b, c) _Generic((a), half: h_fma, default: f_fma)((a), (b), (c))
#define max(a, b) ((a) > (b) ? (a) : (b))
typedef struct {
    void (*fn)(void); const float *x, *suh, *svh, *part; const unsigned char *w; float *out; unsigned m, n, k, flags;
} Ctx; static Ctx g_job;
#define global
#define __global
#define local
#define kernel
#define __attribute__(x)
#define CLK_LOCAL_MEM_FENCE 0
"#;

fn host_c(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        if line.trim_start().starts_with("#pragma OPENCL") {
            continue;
        }
        let mut s = line.replace("local const float", "const float");
        s = s.replace("local float *", "float *");
        s = s.replace("local float ", "static float ");
        out.push_str(&s);
        out.push('\n');
    }
    let pat = "(float2)(";
    let mut res = String::with_capacity(out.len());
    let mut rest = out.as_str();
    while let Some(pos) = rest.find(pat) {
        res.push_str(&rest[..pos]);
        res.push_str("(float2){");
        rest = &rest[pos + pat.len()..];
        let mut depth = 1usize;
        let mut close_at = 0usize;
        for (idx, ch) in rest.char_indices() {
            if ch == '(' {
                depth += 1;
            } else if ch == ')' {
                depth -= 1;
                if depth == 0 {
                    close_at = idx;
                    break;
                }
            }
        }
        res.push_str(&rest[..close_at]);
        res.push('}');
        rest = &rest[close_at + 1..];
    }
    res.push_str(rest);
    res
}

const UNDEF_DECODE: &str = "INTEL_TRELLIS_DECODE TRELLIS_WQ_N TRELLIS_WQ_OFF \
    TRELLIS_WQ_PAIR TRELLIS_PAIR_WEIGHT TRELLIS_TWO_WEIGHTS TRELLIS_M_CHUNK";

const UNDEF_MULTI: &str = "INTEL_TRELLIS_DECODE_MULTI TRELLIS_M_TWO_WEIGHTS \
    TRELLIS_M_SPLIT_TILE TRELLIS_M_PULL_ROWS TRELLIS_M_PUSH_ROWS TRELLIS_M_CHUNK";

/// Served shared-expert shapes at TP4 and unsharded.
pub const SERVED: [(&str, u64, u64); 5] = [
    ("k2560_n128", 2560, 128),
    ("k128_n2560", 128, 2560),
    ("k2560_n256", 2560, 256),
    ("k256_n2560", 256, 2560),
    ("k2560_n2560", 2560, 2560),
];

/// Planned K-stripes of each `SERVED` shape.
pub type Stripes = [usize; 5];

/// Multi-row variants the harness builds.
const MULTI_ROWS: [usize; 4] = [2, 4, 8, 16];

/// Row sum of the unsplit kernel, rewritten by the control.
const MULTI_SUM: &str = "acc[row][0] + acc[row][1] + acc[row][2] + acc[row][3]";

/// One kernel text, helpers renamed to `tag`, plus run wrappers.
fn section(tag: &str, (k2, book, rows, stripes): (u32, u32, usize, usize), text: &str) -> String {
    let split = usize::from(stripes > 1);
    let chunk = crate::multi_chunk(k2, book, rows);
    let mut s = format!(
        "#define TRELLIS_K2 {k2}u\n#define TRELLIS_BOOK {book}u\n\
         #define TRELLIS_ROWS {rows}u\n#define TRELLIS_FOLD 2u\n\
         #define TRELLIS_M_CHUNK {chunk}u\n\
         #define TRELLIS_KSTRIPES {stripes}u\n#define TRELLIS_TILE_READ 0u\n\
         #define TRELLIS_SPLIT {split}u\n\
         #define INTEL_TRELLIS_ENTRY e_{tag}\n#define INTEL_TRELLIS_ENTRY_RED r_{tag}\n"
    );
    let multi = text.contains("INTEL_TRELLIS_DECODE_MULTI");
    let (names, undef) = match multi {
        true => ("mstage_pull mstage_push", UNDEF_MULTI),
        false => ("", UNDEF_DECODE),
    };
    for name in names.split_whitespace() {
        s.push_str(&format!("#define {name} {name}_{tag}\n"));
    }
    s.push_str(&host_c(text));
    let all = names.split_whitespace().chain(undef.split_whitespace());
    for m in all {
        s.push_str(&format!("\n#undef {m}\n"));
    }
    let args = match split {
        1 => "g_job.x, g_job.w, g_job.suh, g_job.part, g_job.m, g_job.n, g_job.k, g_job.flags",
        _ => {
            "g_job.x, g_job.w, g_job.suh, g_job.svh, g_job.out, g_job.m, g_job.n, g_job.k, g_job.flags"
        }
    };
    s.push_str(&format!(
        "static void run_e_{tag}(void) {{ e_{tag}({args}); }}\n"
    ));
    if split == 1 {
        let m = if multi { "g_job.m, " } else { "" };
        s.push_str(&format!(
            "static void run_r_{tag}(void) {{ r_{tag}(g_job.part, g_job.svh, g_job.out, {m}g_job.n, g_job.flags); }}\n"
        ));
    }
    s
}

const DRIVER_C: &str = r#"
// Column blocks executed per launch: full grid for narrow N, a spread for wide N.
static unsigned block_count(unsigned k, unsigned ngx) {
    if (ngx <= 4u) return ngx; return k == 128u ? 4u : 2u;
}
static unsigned pick_gx(unsigned j, unsigned want, unsigned ngx) {
    if (want >= ngx) return j; return (j * (ngx - 1u)) / (want - 1u);
}
static void run_grid(void (*fn)(void), const float *x, const unsigned char *w,
                     const float *suh, const float *svh, const float *part,
                     float *out, unsigned m, unsigned n, unsigned k,
                     unsigned flags, unsigned ngx, unsigned ngy) {
    g_job.fn = fn; g_job.x = x; g_job.w = w; g_job.suh = suh; g_job.svh = svh; g_job.part = part; g_job.out = out; g_job.m = m; g_job.n = n; g_job.k = k; g_job.flags = flags; g_ng0 = ngx; g_ng1 = ngy; unsigned want = block_count(k, ngx); for (unsigned gy = 0; gy < ngy; gy++)
        for (unsigned j = 0; j < want; j++)
            run_wg(fn, pick_gx(j, want, ngx), gy);
}
static uint rng_state = 0x12345678u; static uint rnd(void) {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5; return rng_state;
}
static void fill_f(float *p, size_t n) {
    for (size_t i = 0; i < n; i++)
        p[i] = (float)((int)(rnd() % 2001u) - 1000) * 0.001f;
}
static unsigned row_groups(unsigned n) {
    unsigned tiles = n / 128u; unsigned rg = (20u + tiles - 1u) / tiles; return rg == 0u ? 1u : rg;
}
typedef struct {
    const char *name; unsigned k, n, stripes, split, red_blocks; void (*ref)(void), (*ref_red)(void), (*mul_red)(void), (*mul_r[4])(void); unsigned chunk[4];
} Shape; static float *g_x, *g_suh, *g_svh, *g_part, *g_ref, *g_mul; static unsigned char *g_w; static int run_shape(const Shape *s, unsigned si, unsigned flags) {
    const unsigned k2 = TEST_K2, book = TEST_BOOK; const unsigned max_m = 16u, max_n = s->n, max_k = s->k; unsigned xsz = (flags & 1u) ? 2u : 4u, esz = (flags & 2u) ? 2u : 4u;
    rng_state = 0x9e3779b9u ^ (si * 977u + TEST_K2 * 17u + TEST_BOOK * 29u);
    fill_f(g_x, (size_t)max_m * max_k);
    if ((flags & 1u) != 0u) {
        for (size_t i = 0; i < (size_t)max_m * max_k; i++) {
            float v = g_x[i]; uint b = *(uint *)&v; ushort h = (ushort)((b + 0x7FFFu + ((b >> 16u) & 1u)) >> 16u); ((ushort *)g_x)[i] = h;
        }
    }
    fill_f(g_suh, max_k); fill_f(g_svh, max_n);
    size_t need_w = 16u + (size_t)(s->k / 16u) * (s->n / 16u) * (16u * k2);
    for (size_t i = 0; i < need_w; i++) g_w[i] = (unsigned char)(rnd() >> 24);
    memset(g_w, 0, 8u); uint side = 2u; memcpy(g_w + 8u, &side, 4u);
    size_t part_n = (size_t)20u * 16u * max_n; memset(g_part, 0, part_n * sizeof(float)); memset(g_ref, 0, (size_t)max_m * max_n * esz); memset(g_mul, 0, (size_t)max_m * max_n * esz); unsigned long long checks = 0; for (unsigned mi = 0; mi < 1u; mi++) {
        (void)mi; for (unsigned r = 0; r < max_m; r++) {
            float *dst = (float *)((unsigned char *)g_ref + (size_t)r * s->n * esz); const float *xr = (const float *)((const unsigned char *)g_x + (size_t)r * s->k * xsz); unsigned ngx = s->n / 128u; if (s->split) {
                run_grid(s->ref, xr, g_w, g_suh, g_svh, g_part, dst, 1u, s->n, s->k,
                         flags, ngx, s->stripes); unsigned rb = (ngx + 7u) / 8u; run_grid(s->ref_red, g_x, g_w, g_suh, g_svh, g_part, dst, 1u, s->n, s->k,
                         flags, rb, 1u);
            } else {
                run_grid(s->ref, xr, g_w, g_suh, g_svh, g_part, dst, 1u, s->n, s->k,
                         flags, ngx, 1u);
            }
        }
        // Split shapes keep six counts. Unsplit ones take all.
        static const unsigned ms_split[] = {2u, 3u, 4u, 5u, 8u, 16u}; unsigned nms = s->split ? 6u : 15u; for (unsigned mi2 = 0; mi2 < nms; mi2++) {
            unsigned m = s->split ? ms_split[mi2] : mi2 + 2u, ngx = s->n / 128u; unsigned ri = m <= 2u ? 0u : (m <= 4u ? 1u : (m <= 8u ? 2u : 3u));
            // A NaN fill fails any row a launch leaves unwritten.
            memset(g_mul, 0xFF, (size_t)max_m * max_n * esz); if (s->split) {
                run_grid(s->mul_r[ri], g_x, g_w, g_suh, g_svh, g_part, g_mul, m, s->n, s->k,
                         flags, ngx, s->stripes); unsigned rg = row_groups(s->n), need = (m + 7u) / 8u; if (need < rg) rg = need; run_grid(s->mul_red, g_x, g_w, g_suh, g_svh, g_part, g_mul, m, s->n, s->k,
                         flags, ngx, rg);
            } else {
                unsigned ch = s->chunk[ri]; run_grid(s->mul_r[ri], g_x, g_w, g_suh, g_svh, g_part, g_mul, m, s->n, s->k,
                         flags, ngx, (m + ch - 1u) / ch);
            }
            unsigned want = block_count(s->k, s->n / 128u); for (unsigned r = 0; r < m; r++) {
                if ((flags & 2u) != 0u) {
                    const ushort *a = (const ushort *)((const unsigned char *)g_mul + (size_t)r * s->n * esz); const ushort *b = (const ushort *)((const unsigned char *)g_ref + (size_t)r * s->n * esz); for (unsigned j = 0; j < want; j++) {
                        unsigned c0 = pick_gx(j, want, s->n / 128u) * 128u; for (unsigned c = c0; c < c0 + 128u; c++)
                            if (a[c] != b[c]) {
                                printf("FAIL bf16 k2=%u book=%u shape=%s flags=%u m=%u r=%u c=%u got=%04x want=%04x\n",
                                       k2, book, s->name, flags, m, r, c, (unsigned)a[c], (unsigned)b[c]); return 1;
                            }
                    }
                } else {
                    const uint *a = (const uint *)((const unsigned char *)g_mul + (size_t)r * s->n * esz); const uint *b = (const uint *)((const unsigned char *)g_ref + (size_t)r * s->n * esz); for (unsigned j = 0; j < want; j++) {
                        unsigned c0 = pick_gx(j, want, s->n / 128u) * 128u; for (unsigned c = c0; c < c0 + 128u; c++)
                            if (a[c] != b[c]) {
                                printf("FAIL k2=%u book=%u shape=%s flags=%u m=%u r=%u c=%u got=%08x want=%08x\n",
                                       k2, book, s->name, flags, m, r, c, a[c], b[c]); return 1;
                            }
                    }
                }
            }
            checks += (unsigned long long)m * want * 128u;
        }
    }
    printf("PASS k2=%u book=%u checks=%llu\n", k2, book, checks); return 0;
}
int main(void) {
    static const Shape shapes[] = { SHAPES_ROWS }; size_t xn = (size_t)16u * 2560u; g_x = (float *)calloc(xn, sizeof(float)); g_suh = (float *)calloc(2560u, sizeof(float)); g_svh = (float *)calloc(2560u, sizeof(float)); g_part = (float *)calloc((size_t)20u * 16u * 2560u, sizeof(float)); g_ref = (float *)calloc((size_t)16u * 2560u, sizeof(float)); g_mul = (float *)calloc((size_t)16u * 2560u, sizeof(float)); g_w = (unsigned char *)calloc(16u + (size_t)160u * 160u * 16u * TEST_K2, 1u); int rc = 0; for (unsigned i = 0; i < sizeof(shapes) / sizeof(shapes[0]) && rc == 0; i++)
        rc = run_shape(&shapes[i], i, TEST_FLAG); return rc;
}
"#;

/// Host-parity source: served shapes and a multi-block unsplit one.
fn build_source(k2: u32, book: u32, flag: u32, stripes: Stripes, kernel: &str) -> String {
    let mut shapes = SERVED.to_vec();
    shapes.push(("k256_n128", 256, 128));
    let mut stripes = stripes.to_vec();
    stripes.push(1);
    let mut s = String::from(HOST_HEAD);
    s.push_str(super::FIBER_WALK);
    s.push_str(HOST_SHIM);
    s.push_str(&host_c(COMMON));
    let mut uniq = stripes.clone();
    uniq.sort_unstable();
    uniq.dedup();
    // The split kernel ignores its row count, so one variant.
    let variants = |n: usize| {
        if n > 1 {
            &MULTI_ROWS[3..]
        } else {
            &MULTI_ROWS[..]
        }
    };
    for &n in &uniq {
        s.push_str(&section(&format!("ref{n}"), (k2, book, 1, n), DECODE));
        for &rows in variants(n) {
            let tag = format!("mul{n}_r{rows}");
            s.push_str(&section(&tag, (k2, book, rows, n), kernel));
        }
    }
    let mut rows = String::new();
    for (i, (name, k, n)) in shapes.iter().enumerate() {
        let sn = stripes[i];
        let split = usize::from(sn > 1);
        let (rr, mr) = match split {
            1 => (format!("run_r_ref{sn}"), format!("run_r_mul{sn}_r16")),
            _ => ("NULL".to_string(), "NULL".to_string()),
        };
        let fns = MULTI_ROWS.map(|r| format!("run_e_mul{sn}_r{}", if sn > 1 { 16 } else { r }));
        let fns = fns.join(", ");
        let chunks = MULTI_ROWS.map(|r| format!("{}u", crate::multi_chunk(k2, book, r)));
        rows.push_str(&format!(
            "{{\"{name}\", {k}u, {n}u, {sn}u, {split}u, 1u, run_e_ref{sn}, {rr}, {mr}, {{{fns}}}, {{{}}}}}, ",
            chunks.join(", ")
        ));
    }
    s.push_str(&format!("#define SHAPES_ROWS {rows}\n"));
    s.push_str(&format!(
        "#define TEST_K2 {k2}u\n#define TEST_BOOK {book}u\n#define TEST_FLAG {flag}u\n"
    ));
    s.push_str(DRIVER_C);
    s
}

/// Compiles and runs each combo, four at a time.
pub fn run_host_parity(combos: &[(u32, u32, u32, Stripes)]) {
    let mut fails = Vec::new();
    for (ok, log) in run_combos(combos, DECODE_MULTI, "host") {
        if ok {
            eprint!("{log}");
        } else {
            fails.push(log);
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}

/// Positive control: row five sums its four lanes reversed.
pub fn run_host_control() {
    assert_eq!(DECODE_MULTI.matches(MULTI_SUM).count(), 1, "sum moved");
    let flipped = "acc[row][3] + acc[row][2] + acc[row][1] + acc[row][0]";
    let mutated = DECODE_MULTI.replace(
        MULTI_SUM,
        &format!("(r0 + row == 5u) ? {flipped} : {MULTI_SUM}"),
    );
    let logs = run_combos(&[(8, 2, 4, [1; 5])], &mutated, "control");
    assert_eq!(logs.len(), 1, "control did not run");
    for (ok, log) in logs {
        assert!(!ok, "control passed:\n{log}");
        // Row five computed, so a value mismatch, not a gap.
        assert!(log.contains("FAIL") && log.contains(" m=6 r=5 "), "{log}");
        assert!(!log.contains("got=ffffffff"), "{log}");
        eprint!("control failed as meant: {log}");
    }
}

/// Per combo: whether it printed PASS, and its log.
fn run_combos(combos: &[(u32, u32, u32, Stripes)], kernel: &str, tag: &str) -> Vec<(bool, String)> {
    let ready = Command::new("clang")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !ready {
        eprintln!("skip: clang not found");
        return Vec::new();
    }
    let dir = PathBuf::from("/tmp").join(format!("tessera-multi-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let jobs: Vec<(String, PathBuf, PathBuf)> = combos
        .iter()
        .map(|&(k2, book, flag, stripes)| {
            let name = format!("k{k2}_b{book}_f{flag}");
            let cpath = dir.join(format!("{name}.c"));
            let bin = dir.join(&name);
            let src = build_source(k2, book, flag, stripes, kernel);
            std::fs::write(&cpath, src).expect("write source");
            (name, cpath, bin)
        })
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = std::sync::Mutex::new(Vec::<(bool, String)>::new());
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some((name, cpath, bin)) = jobs.get(i) else {
                        break;
                    };
                    let res = compile_run(name, cpath, bin);
                    results.lock().unwrap().push(res);
                }
            });
        }
    });
    let _ = std::fs::remove_dir_all(&dir);
    results.into_inner().unwrap()
}

/// Builds and runs one host binary.
fn compile_run(name: &str, cpath: &PathBuf, bin: &PathBuf) -> (bool, String) {
    let flags = "-O2 -fno-unroll-loops -ffp-contract=off -Wno-unknown-pragmas \
        -Wno-unused-function -Wno-unused-variable -Wno-unused-value -pthread -std=gnu11";
    let out = Command::new("clang")
        .args(flags.split_whitespace())
        .arg(cpath)
        .arg("-lm")
        .arg("-o")
        .arg(bin)
        .output()
        .expect("clang");
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return (false, format!("{name} compile failed:\n{err}"));
    }
    let run = Command::new(bin).output().expect("run host parity");
    let stdout = String::from_utf8_lossy(&run.stdout);
    let ok = run.status.success() && stdout.contains("PASS");
    let err = String::from_utf8_lossy(&run.stderr);
    (ok, format!("{name}:\n{stdout}{err}"))
}

/// Gate-module undefs beyond `UNDEF_MULTI`.
const UNDEF_GATE: &str = "TRELLIS_FLAG_XBF16 TRELLIS_FLAG_YBF16 TRELLIS_FLAG_TURNED \
    TRELLIS_FOLD TRELLIS_TILE_READ TRELLIS_K2 TRELLIS_BOOK TRELLIS_ROWS TRELLIS_KSTRIPES \
    TRELLIS_SPLIT INTEL_TRELLIS_ENTRY INTEL_TRELLIS_ENTRY_RED";

/// Book 2 at every stripe count, other books unsplit.
fn gate_cases() -> Vec<(u32, usize, usize, bool)> {
    let stripes = |book| if book == 2 { vec![20, 8, 1] } else { vec![1] };
    let rows = |book| MULTI_ROWS.into_iter().map(move |r| (book, r));
    let cases = [2, 0, 1, 3, 4].into_iter().flat_map(rows);
    let all = cases.flat_map(|(b, r)| stripes(b).into_iter().map(move |s| (b, r, s, s > 1)));
    all.collect()
}

/// Every gate case, renamed to share one module.
fn gate_source(k2: u32) -> (String, Vec<(String, bool)>) {
    let mut out = String::from(COMMON);
    out.push('\n');
    let mut names = Vec::new();
    for (book, rows, stripes, split) in gate_cases() {
        let (_, entry) = crate::dense_meta(k2, book, rows, stripes, 0, true);
        let chunk = crate::multi_chunk(k2, book, rows);
        let tag = format!("b{book}_r{rows}_s{stripes}");
        out.push_str(&format!(
            "#define TRELLIS_K2 {k2}u\n#define TRELLIS_BOOK {book}u\n\
             #define TRELLIS_ROWS {rows}u\n#define TRELLIS_FOLD 2u\n\
             #define TRELLIS_M_CHUNK {chunk}u\n\
             #define TRELLIS_KSTRIPES {stripes}u\n\
             #define TRELLIS_TILE_READ 0u\n\
             #define TRELLIS_SPLIT {}\n\
             #define INTEL_TRELLIS_ENTRY {entry}\n\
             #define INTEL_TRELLIS_ENTRY_RED {entry}_red\n",
            usize::from(split)
        ));
        for name in ["mstage_pull", "mstage_push"] {
            out.push_str(&format!("#define {name} {name}_{tag}\n"));
        }
        out.push_str(DECODE_MULTI);
        out.push('\n');
        let undef = UNDEF_MULTI
            .split_whitespace()
            .chain(UNDEF_GATE.split_whitespace());
        for name in ["mstage_pull", "mstage_push"].into_iter().chain(undef) {
            out.push_str(&format!("#undef {name}\n"));
        }
        names.push((entry.to_string(), split));
    }
    (out, names)
}

/// No multi-row entry spills, scratches or uses private memory.
pub fn ocloc_multi_gate() {
    let ready = Command::new("ocloc")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !ready {
        eprintln!("ocloc unavailable, skipping the multi-row gate");
        return;
    }
    let root = PathBuf::from("/tmp").join(format!("tessera-multi-gate-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).expect("gate dir");
    let fails = std::sync::Mutex::new(Vec::<String>::new());
    std::thread::scope(|scope| {
        let root = &root;
        for k2 in [4u32, 6, 8] {
            let fails = &fails;
            scope.spawn(move || {
                let (src, names) = gate_source(k2);
                let dir = root.join(format!("k{k2}"));
                std::fs::create_dir_all(&dir).expect("k2 dir");
                let file = dir.join("multi.cl");
                std::fs::write(&file, src).expect("write source");
                let out = dir.join("out");
                let info = super::picked::ze_info(&file, "bmg", &out, &format!("multi k2={k2}"))
                    .expect("ocloc image");
                let mut worst = (0u32, 0u32, 0u32);
                for (entry, split) in &names {
                    let red = format!("{entry}_red");
                    let check: Vec<&str> = if *split {
                        vec![entry.as_str(), red.as_str()]
                    } else {
                        vec![entry.as_str()]
                    };
                    for name in check {
                        let Some(grf) = super::picked::metric(&info, name, "grf_count") else {
                            fails
                                .lock()
                                .unwrap()
                                .push(format!("k2={k2}: {name} missing from image"));
                            continue;
                        };
                        let spill = super::picked::metric(&info, name, "spill_size").unwrap_or(0)
                            + super::picked::metric(&info, name, "spill_mem_size").unwrap_or(0)
                            + super::picked::metric(&info, name, "spill_mem_bytes").unwrap_or(0);
                        let private =
                            super::picked::metric(&info, name, "private_mem_size").unwrap_or(0);
                        let scratch = super::picked::metric(&info, name, "scratch_size")
                            .unwrap_or(0)
                            + super::picked::metric(&info, name, "scratch_mem_size").unwrap_or(0);
                        worst.0 = worst.0.max(grf);
                        worst.1 = worst.1.max(spill);
                        worst.2 = worst.2.max(private.max(scratch));
                        if spill != 0 || private != 0 || scratch != 0 {
                            fails.lock().unwrap().push(format!(
                                "k2={k2} {name}: spill={spill} private={private} scratch={scratch}"
                            ));
                        }
                        assert_eq!(
                            super::picked::metric(&info, name, "simd_size"),
                            Some(16),
                            "{name}"
                        );
                    }
                }
                eprintln!(
                    "k2={k2}: grf_max={} spill_max={} private_max={}",
                    worst.0, worst.1, worst.2
                );
            });
        }
    });
    let _ = std::fs::remove_dir_all(&root);
    let fails = fails.into_inner().unwrap();
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
