//! GEMV and narrow-N BF16 dispatch, compile, and parity harness.

use std::path::Path;
use std::process::Command;

use crate::gemv::{GemvForm, accepts_epi};
use tessera_device::epilogue::{
    EPI_ADD, EPI_BIAS, EPI_BIAS_ADD, EPI_BIAS_BF16, EPI_SIGMOID, EPI_SIGMOID_MUL, EPI_SILU_MUL,
};
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, Graph};
use tessera_lower::form::{Load, named};
use tessera_lower::{Compute, Device, Loaded, Pick, Pins, Plan, Settings, Shape, Source, lower};
use tessera_testkit::Noise;
use tessera_testkit::graphs::{linear, linear_then, with_bf16_x};

use super::mm_harness::check_ze_limits;
use super::picked::{
    PICKED_EXPERTS, PICKED_OFF, PICKED_ON, PICKED_ROWS, PICKED_SHAPES, bf16_grid, picked_plan,
    picked_reference, picked_slot, picked_tensors,
};
use super::{b70_platform, intel_gpu};

fn gemv_step(
    plat: &tessera_gpukit::platform::Platform,
    fname: &str,
    m: u64,
    n: usize,
    k: usize,
    knobs: &str,
    x_bf16: bool,
) -> (String, String, usize, usize) {
    let rows = [Dim::bounded(Rows, 64)];
    let base = linear(&rows, k as u64, n as u64);
    let g = if x_bf16 { with_bf16_x(base) } else { base };
    let form = named(fname).unwrap();
    let pins = if x_bf16 {
        Pins::all(form).outputs(named("bf16").unwrap())
    } else {
        Pins::all(form)
    };
    let mut dev = Device::default().on(plat.clone()).pinned(pins);
    for spec in knobs.split('|').filter(|s| !s.is_empty()) {
        dev.knobs.parse(spec).unwrap();
    }
    let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
    let step = plan
        .steps
        .iter()
        .find(|s| s.rule == "intel_gemv")
        .expect("intel_gemv step");
    let launch = step.launches().into_iter().next().unwrap();
    let (across, threads) = match launch.shape {
        Shape::Grid {
            across, threads, ..
        } => (across, threads),
        other => panic!("unexpected shape {other:?}"),
    };
    let src = step.kernel.source();
    let Source::Fixed { text, .. } = src else {
        panic!("expected fixed source");
    };
    (
        src.entry().to_string(),
        text[Backend::Intel].to_string(),
        across,
        threads,
    )
}

pub fn xe2_gemv_dispatch() {
    let plat = b70_platform();
    let cases = [
        ("bf16", 1u64, 10240usize, 320usize, "", "r2", 640, 128),
        ("bf16", 1, 320, 10240, "", "coop", 320, 128),
        ("bf16", 1, 1024, 2048, "", "m", 128, 128),
        ("bf16", 4, 128, 256, "", "m", 16, 128),
        ("bf16", 4, 128, 512, "", "coop", 128, 128),
        ("bf16", 16, 2048, 2048, "", "r2", 128, 128),
        ("mxfp8", 1, 640, 2560, "", "m", 80, 128),
        ("mxfp8", 1, 4120, 2560, "", "sk4", 258, 256),
        ("mxfp8", 4, 4120, 4096, "", "sk8", 515, 256),
        ("mxfp8", 16, 4120, 4096, "", "sk8", 515, 256),
        ("mxfp8", 1, 1536, 2560, "", "sk4", 96, 256),
    ];
    for (fname, m, n, k, knobs, suffix, across, threads) in cases {
        let kind = GemvForm::from_name(fname).expect("known gemv form");
        let entry = format!("{}_{}", kind.info().2, suffix);
        let (got, _, got_across, got_threads) = gemv_step(&plat, fname, m, n, k, knobs, false);
        assert_eq!(got, entry, "{fname} {m}x{n}x{k} {knobs}");
        assert_eq!((got_across, got_threads), (across, threads), "{got}");
    }
}

pub fn mxfp4_off() {
    let plat = b70_platform();
    assert!(
        GemvForm::from_name("mxfp4").is_none(),
        "mxfp4 must not map to a GEMV form"
    );
    let rows = [Dim::bounded(Rows, 8)];
    let g = linear(&rows, 256, 256);
    let dev = Device::default()
        .on(plat)
        .pinned(Pins::all(named("mxfp4").unwrap()));
    if let Ok(plan) = lower(&g, 0, &[(Rows, 1)], &dev) {
        assert!(plan.steps.iter().all(|s| s.rule != "intel_gemv"));
    }
}

pub fn gemv_epi_accepts() {
    let check =
        |mode, y_bf16, input, name| accepts_epi(mode, y_bf16, input, named(name).expect("form"));
    for mode in [EPI_ADD, EPI_SILU_MUL, EPI_SIGMOID_MUL, EPI_BIAS_ADD] {
        assert!(check(mode, true, 2, "bf16"));
        assert!(!check(mode, true, 2, "f32"));
        assert!(check(mode, false, 2, "f32"));
        assert!(!check(mode, false, 2, "bf16"));
    }
    assert!(check(EPI_BIAS, true, 2, "f32"));
    assert!(!check(EPI_BIAS, true, 2, "bf16"));
    assert!(check(EPI_BIAS | EPI_BIAS_BF16, false, 2, "bf16"));
    assert!(!check(EPI_BIAS | EPI_BIAS_BF16, false, 2, "f32"));
    assert!(check(EPI_BIAS_ADD, true, 3, "f32"));
    assert!(!check(EPI_BIAS_ADD, true, 3, "bf16"));
    assert!(check(EPI_BIAS_ADD | EPI_BIAS_BF16, false, 3, "bf16"));
    for y_bf16 in [true, false] {
        assert!(check(EPI_SIGMOID, y_bf16, 2, "f32"));
        assert!(!check(EPI_SIGMOID, y_bf16, 2, "bf16"));
    }
}

pub(super) const CL_SHIM: &str = r#"
#define OV __attribute__((overloadable))
extern uint host_gid(uint d);
extern uint host_lid(void);
extern uint host_sg(void);
extern uint host_lane(void);
extern uint host_blk1(const uint *p);
extern uint8 host_blk8(const uint *p);
extern float host_sg_sum(float v);
extern void host_bar(uint flags);
extern float host_expf(float x);
extern float host_tanhf(float x);
extern float host_erff(float x);
extern float host_fmaf(float a, float b, float c);
static inline uint get_group_id(uint d) { return host_gid(d); }
static inline uint get_local_id(uint d) { (void)d; return host_lid(); }
static inline uint get_sub_group_id(void) { return host_sg(); }
static inline uint get_sub_group_local_id(void) { return host_lane(); }
static inline uint intel_sub_group_block_read(const uint *p) { return host_blk1(p); }
static inline uint8 intel_sub_group_block_read8(const uint *p) { return host_blk8(p); }
static inline uint4 intel_sub_group_block_read4(const uint *p) {
    uint8 v = host_blk8(p); return (uint4)(v.s0, v.s1, v.s2, v.s3);
}
static inline void intel_sub_group_block_write4(uint *p, uint4 v) { (void)p; (void)v; }
static inline void intel_sub_group_block_write8(uint *p, uint8 v) { (void)p; (void)v; }
static inline float sub_group_reduce_add(float v) { return host_sg_sum(v); }
static inline void barrier(uint flags) { host_bar(flags); }
static inline void sub_group_barrier(uint flags) { (void)flags; }
static inline float exp(float x) { return host_expf(x); }
static inline float tanh(float x) { return host_tanhf(x); }
static inline float erf(float x) { return host_erff(x); }
static inline float fma(float a, float b, float c) { return host_fmaf(a, b, c); }
static inline float fmax(float a, float b) { return a > b ? a : b; }
static inline uint min(uint a, uint b) { return a < b ? a : b; }
static inline OV float2 vload2(size_t o, const float *p) {
    return (float2)(p[o * 2], p[o * 2 + 1]);
}
static inline OV ushort2 vload2(size_t o, const ushort *p) {
    return (ushort2)(p[o * 2], p[o * 2 + 1]);
}
static inline OV float4 vload4(size_t o, const float *p) {
    return (float4)(p[o * 4], p[o * 4 + 1], p[o * 4 + 2], p[o * 4 + 3]);
}
static inline OV ushort4 vload4(size_t o, const ushort *p) {
    return (ushort4)(p[o * 4], p[o * 4 + 1], p[o * 4 + 2], p[o * 4 + 3]);
}
static inline OV uint4 vload4(size_t o, const uint *p) {
    return (uint4)(p[o * 4], p[o * 4 + 1], p[o * 4 + 2], p[o * 4 + 3]);
}
static inline OV ushort8 vload8(size_t o, const ushort *p) { size_t b = o * 8; return (ushort8)(p[b], p[b+1], p[b+2], p[b+3], p[b+4], p[b+5], p[b+6], p[b+7]); }
static inline OV float8 vload8(size_t o, const float *p) { size_t b = o * 8; return (float8)(p[b], p[b+1], p[b+2], p[b+3], p[b+4], p[b+5], p[b+6], p[b+7]); }
static inline OV uchar8 vload8(size_t o, const uchar *p) { size_t b = o * 8; return (uchar8)(p[b], p[b+1], p[b+2], p[b+3], p[b+4], p[b+5], p[b+6], p[b+7]); }
static inline OV void vstore4(float4 v, size_t o, float *p) {
    p[o*4]=v.x; p[o*4+1]=v.y; p[o*4+2]=v.z; p[o*4+3]=v.w;
}
static inline OV void vstore4(ushort4 v, size_t o, ushort *p) {
    p[o*4]=v.x; p[o*4+1]=v.y; p[o*4+2]=v.z; p[o*4+3]=v.w;
}
#define __attribute__(x)
"#;

pub(super) const HOST_RT: &str = r#"
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <setjmp.h>
#include <string.h>
#include <ucontext.h>
typedef uint32_t uint;
typedef uint16_t ushort;
typedef uint8_t uchar;
typedef uint32_t uint8_v __attribute__((ext_vector_type(8)));
#define MAX_T 256
#define STACK_SZ 16384
static ucontext_t g_ctx[MAX_T];
static jmp_buf g_sched_jb, g_jb[MAX_T];
static int g_fresh[MAX_T];
static char g_stacks[MAX_T][STACK_SZ];
static int g_state[MAX_T], g_nt;
static uint g_tid, g_gid0, g_gid1;
static float g_sg[16][16];
static void (*g_fn)(void);
// Switches use _setjmp, as swapcontext makes a syscall each.
static void host_yield(void) { if (!_setjmp(g_jb[g_tid])) _longjmp(g_sched_jb, 1); }
static void host_enter(int t) {
    if (_setjmp(g_sched_jb)) return;
    if (g_fresh[t]) { g_fresh[t] = 0; setcontext(&g_ctx[t]); }
    _longjmp(g_jb[t], 1);
}
uint host_gid(uint d) { return d == 0u ? g_gid0 : g_gid1; }
uint host_lid(void) { return g_tid; }
uint host_sg(void) { return g_tid >> 4u; }
uint host_lane(void) { return g_tid & 15u; }
uint host_blk1(const uint *p) { return p[g_tid & 15u]; }
uint8_v host_blk8(const uint *p) {
    uint l = g_tid & 15u;
    return (uint8_v){p[l], p[16+l], p[32+l], p[48+l], p[64+l], p[80+l], p[96+l], p[112+l]};
}
float host_sg_sum(float v) {
    uint s = g_tid >> 4u, l = g_tid & 15u;
    g_sg[s][l] = v;
    g_state[g_tid] = 1;
    host_yield();
    float acc = 0.0f;
    for (int i = 0; i < 16; i++) acc += g_sg[s][i];
    return acc;
}
void host_bar(uint f) { (void)f; g_state[g_tid] = 2; host_yield(); }
float host_expf(float x) { return expf(x); }
float host_tanhf(float x) { return tanhf(x); }
float host_erff(float x) { return erff(x); }
float host_fmaf(float a, float b, float c) { return fmaf(a, b, c); }
static void tramp(void) {
    g_fn();
    g_state[g_tid] = 3;
    _longjmp(g_sched_jb, 1);
}
static void run_grid(uint g0, uint g1, int nt, void (*fn)(void)) {
    g_fn = fn; g_nt = nt;
    for (uint y = 0; y < g1; y++) {
        for (uint x = 0; x < g0; x++) {
            g_gid0 = x; g_gid1 = y;
            for (int t = 0; t < nt; t++) {
                getcontext(&g_ctx[t]);
                g_ctx[t].uc_stack.ss_sp = g_stacks[t];
                g_ctx[t].uc_stack.ss_size = STACK_SZ;
                g_ctx[t].uc_link = NULL;
                makecontext(&g_ctx[t], tramp, 0);
                g_fresh[t] = 1;
                g_state[t] = 0;
            }
            for (;;) {
                int p = 0;
                for (int t = 0; t < nt; t++) {
                    if (g_state[t] == 0) { g_tid = (uint)t; host_enter(t); p = 1; }
                }
                if (p) continue;
                int sg = 0, bar = 0, live = 0;
                for (int t = 0; t < nt; t++) {
                    if (g_state[t] == 1) sg = 1;
                    if (g_state[t] == 2) bar = 1;
                    if (g_state[t] != 3) live = 1;
                }
                if (!live) break;
                if (sg) { for (int t = 0; t < nt; t++) if (g_state[t] == 1) g_state[t] = 0; }
                else if (bar) { for (int t = 0; t < nt; t++) if (g_state[t] == 2) g_state[t] = 0; }
                else exit(2);
            }
        }
    }
}
"#;

const ROWCHUNK_DRIVER: &str = r#"
extern void mx_sk_m1(const ushort*, const uchar*, const ushort*, const uchar*, ushort*, uint, uint, uint, uint);
extern void mx_sk_c4(const ushort*, const uchar*, const ushort*, const uchar*, ushort*, uint, uint, uint, uint);
extern void nar_elem(const uchar*, const ushort*, const uchar*, uchar*, uint, uint, uint, uint, float, float, uint);
extern void nar_row4(const uchar*, const ushort*, const uchar*, uchar*, uint, uint, uint, uint, float, float, uint);
static struct { const ushort *x; const uchar *w; ushort *y; uint m, n, k; int c4; } g_mx;
static void call_mx(void) {
    static const ushort zb[1] = {0};
    static const uchar zu[1] = {0};
    if (!g_mx.c4) mx_sk_m1(g_mx.x, g_mx.w, zb, zu, g_mx.y, g_mx.m, g_mx.n, g_mx.k, 0u);
    else mx_sk_c4(g_mx.x, g_mx.w, zb, zu, g_mx.y, g_mx.m, g_mx.n, g_mx.k, 0u);
}
static struct { const uchar *x, *other; const ushort *w; uchar *y; uint m, n, k, mode, flags; float pre, post; int row4; } g_nar;
static void call_nar(void) {
    if (!g_nar.row4) nar_elem(g_nar.x, g_nar.w, g_nar.other, g_nar.y, g_nar.m, g_nar.n, g_nar.k, g_nar.mode, g_nar.pre, g_nar.post, g_nar.flags);
    else nar_row4(g_nar.x, g_nar.w, g_nar.other, g_nar.y, g_nar.m, g_nar.n, g_nar.k, g_nar.mode, g_nar.pre, g_nar.post, g_nar.flags);
}
static uint g_rng = 0x12345679u;
static uint next_u(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 17; g_rng ^= g_rng << 5; return g_rng; }
static ushort f2bf_h(float f) { uint u; memcpy(&u, &f, 4); return (ushort)((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u); }
static float bf2f_h(ushort h) { uint u = (uint)h << 16u; float f; memcpy(&f, &u, 4); return f; }
int main(void) {
    const uint n = 12u, k = 2048u, ng = k >> 5u;
    ushort *x = (ushort *)malloc(9u * k * sizeof(ushort));
    uchar *w = (uchar *)malloc(n * ng * 33u);
    for (uint i = 0; i < 9u * k; i++) x[i] = f2bf_h(((float)(int)(next_u() & 255u) - 128.0f) * 0.015625f);
    for (uint c = 0; c < n * ng; c++) {
        w[c * 33u] = (uchar)(120u + (next_u() & 15u));
        for (uint j = 1; j < 33u; j++) w[c * 33u + j] = (uchar)(next_u() & 255u);
    }
    ushort *y1 = (ushort *)calloc(n, sizeof(ushort));
    ushort *y9 = (ushort *)calloc(9u * n, sizeof(ushort));
    g_mx.x = x; g_mx.w = w; g_mx.n = n; g_mx.k = k;
    g_mx.m = 1u; g_mx.y = y1; g_mx.c4 = 0;
    run_grid((n + 7u) / 8u, 1u, 256, call_mx);
    g_mx.m = 9u; g_mx.y = y9; g_mx.c4 = 1;
    run_grid((n + 7u) / 8u, 1u, 256, call_mx);
    if (memcmp(y1, y9, n * sizeof(ushort)) != 0) { fprintf(stderr, "ROW_CHUNK=4 row0 drift\n"); return 1; }
    for (uint r = 0; r < 9u; r++) {
        ushort *yr = (ushort *)calloc(n, sizeof(ushort));
        g_mx.x = x + (size_t)r * k; g_mx.m = 1u; g_mx.y = yr; g_mx.c4 = 0;
        run_grid((n + 7u) / 8u, 1u, 256, call_mx);
        if (memcmp(yr, y9 + (size_t)r * n, n * sizeof(ushort)) != 0) { fprintf(stderr, "ROW_CHUNK=4 row %u drift\n", r); return 1; }
        free(yr);
    }
    const uint nm = 4u, nn = 4u, nk = 256u;
    ushort *nw = (ushort *)malloc(nn * nk * sizeof(ushort));
    for (uint i = 0; i < nn * nk; i++) nw[i] = f2bf_h(((float)(int)(next_u() & 255u) - 128.0f) * 0.015625f);
    ushort *ye = (ushort *)calloc(nm * nn, sizeof(ushort));
    ushort *yr4 = (ushort *)calloc(nm * nn, sizeof(ushort));
    ushort *obf = (ushort *)malloc(nm * nn * sizeof(ushort));
    float *of32 = (float *)malloc(nm * nn * sizeof(float));
    for (uint i = 0; i < nm * nn; i++) {
        of32[i] = ((float)(int)(next_u() & 255u) - 128.0f) * 0.03125f;
        obf[i] = f2bf_h(of32[i]);
    }
    g_nar.x = (const uchar *)x; g_nar.w = nw; g_nar.other = (const uchar *)obf;
    g_nar.m = nm; g_nar.n = nn; g_nar.k = nk;
    g_nar.mode = 1u; g_nar.pre = 0.5f; g_nar.post = 1.0f; g_nar.flags = 0u;
    g_nar.y = (uchar *)ye; g_nar.row4 = 0;
    run_grid(nn, nm, 128, call_nar);
    g_nar.y = (uchar *)yr4; g_nar.row4 = 1;
    run_grid(nm, 1u, 128, call_nar);
    if (memcmp(ye, yr4, nm * nn * sizeof(ushort)) != 0) { fprintf(stderr, "narrow elem vs row4 drift\n"); return 1; }
    for (uint r = 0; r < nm; r++) {
        for (uint c = 0; c < nn; c++) {
            float acc = 0.0f;
            for (uint i = 0; i < nk; i++) acc += bf2f_h(x[r * nk + i]) * bf2f_h(nw[c * nk + i]);
            float t = 0.5f * acc;
            float want = t / (1.0f + expf(-t));
            float got = bf2f_h(ye[r * nn + c]);
            if (fabsf(got - want) > 0.05f * (1.0f + fabsf(want))) { fprintf(stderr, "narrow ref err\n"); return 1; }
        }
    }
    for (uint mode = 5u; mode <= 6u; mode++) {
        for (uint flg = 0u; flg <= 1u; flg++) {
            g_nar.mode = mode; g_nar.flags = flg;
            g_nar.other = flg ? (const uchar *)obf : (const uchar *)of32;
            g_nar.y = (uchar *)ye; g_nar.row4 = 0;
            run_grid(nn, nm, 128, call_nar);
            g_nar.y = (uchar *)yr4; g_nar.row4 = 1;
            run_grid(nm, 1u, 128, call_nar);
            if (memcmp(ye, yr4, nm * nn * sizeof(ushort)) != 0) { fprintf(stderr, "narrow resid %u drift\n", mode); return 1; }
            for (uint r = 0; r < nm; r++) {
                for (uint c = 0; c < nn; c++) {
                    float acc = 0.0f;
                    for (uint i = 0; i < nk; i++) acc += bf2f_h(x[r * nk + i]) * bf2f_h(nw[c * nk + i]);
                    uint spot = (mode == 5u) ? c : (r * nn + c);
                    float want = acc + (flg ? bf2f_h(obf[spot]) : of32[spot]);
                    float got = bf2f_h(ye[r * nn + c]);
                    if (fabsf(got - want) > 0.05f * (1.0f + fabsf(want))) { fprintf(stderr, "narrow resid %u err\n", mode); return 1; }
                }
            }
        }
    }
    free(obf); free(of32); free(x); free(w); free(y1); free(y9); free(nw); free(ye); free(yr4);
    return 0;
}
"#;

#[allow(clippy::disallowed_methods)]
pub fn gemv_rowchunk_gate() {
    let plat = b70_platform();
    for &(n, k, sfx, threads) in &[
        (1024usize, 1536usize, "_sk2", 128usize),
        (1536, 2560, "_sk4", 256),
        (4096, 4096, "_sk8", 256),
    ] {
        let (e1, t1, _, th1) = gemv_step(&plat, "mxfp8", 1, n, k, "", true);
        let (e16, t16, _, th16) = gemv_step(&plat, "mxfp8", 16, n, k, "", true);
        assert!(e1.ends_with(sfx) && e16.ends_with(sfx), "{e1} {e16}");
        assert_eq!((th1, th16), (threads, threads), "{e1}");
        assert!(!t1.contains("#define ROW_CHUNK 4"), "{e1} m=1");
        assert!(t16.contains("#define ROW_CHUNK 4"), "{e16} m=16");
        assert!(t16.contains("#define REG_DOT 1"), "{e16} reg_dot");
        check_ze_limits(&t1, &format!("mxfp8{sfx}_m1"));
        check_ze_limits(&t16, &format!("mxfp8{sfx}_c4_m16"));
    }
    let (_, t4, _, _) = gemv_step(&plat, "mxfp8", 4, 4096, 4096, "", true);
    assert!(t4.contains("#define ROW_CHUNK 4"), "m=4 must chunk");
    check_ze_limits(&t4, "mxfp8_sk8_c4_m4");
    let (_, r2_a, _, _) = gemv_step(&plat, "bf16", 1, 10240, 320, "", true);
    let (_, r2_b, _, _) = gemv_step(&plat, "bf16", 9, 2048, 2048, "", true);
    check_ze_limits(&r2_a, "bf16_r2_hc_up");
    check_ze_limits(&r2_b, "bf16_r2_m9");
    let common = include_str!("../common.kernel");
    let dots = include_str!("../gemv_dots.kernel");
    let gemv = include_str!("../gemv.kernel");
    let narrow = include_str!("../mm_bf16_narrow.kernel");
    let units: &[(&str, String)] = &[
        (
            "mx_sk_m1",
            format!(
                "#define FORM_MXFP8 1\n#define SCHED_SPLIT_K 1\n#define SG_COUNT 16u\n\
                 #define SPLIT_K 8u\n#define REG_DOT 1\n#define MAX_M 1\n#define X_BF16 1\n\
                 #define Y_BF16 1\n#define INTEL_GEMV_ENTRY mx_sk_m1\n\
                 #define E4M3_LUT E4M3_LUT_m1\n{CL_SHIM}{common}{dots}{gemv}"
            ),
        ),
        (
            "mx_sk_c4",
            format!(
                "#define FORM_MXFP8 1\n#define SCHED_SPLIT_K 1\n#define SG_COUNT 16u\n\
                 #define SPLIT_K 8u\n#define REG_DOT 1\n#define MAX_M 16\n#define ROW_CHUNK 4\n\
                 #define X_BF16 1\n#define Y_BF16 1\n#define INTEL_GEMV_ENTRY mx_sk_c4\n\
                 #define E4M3_LUT E4M3_LUT_c4\n{CL_SHIM}{common}{dots}{gemv}"
            ),
        ),
        (
            "nar_elem",
            format!(
                "#define NARROW_ROWS 0\n#define X_BF16 1\n#define Y_BF16 1\n\
                 #define INTEL_MM_NARROW_ENTRY nar_elem\n{CL_SHIM}{common}{narrow}"
            ),
        ),
        (
            "nar_row4",
            format!(
                "#define NARROW_ROWS 1\n#define ROW_N 4u\n#define X_BF16 1\n#define Y_BF16 1\n\
                 #define INTEL_MM_NARROW_ENTRY nar_row4\n{CL_SHIM}{common}{narrow}"
            ),
        ),
    ];
    cpu_parity("gemv-pr-cpu", units, &format!("{HOST_RT}{ROWCHUNK_DRIVER}"));
}

pub(super) fn cpu_parity(tag: &str, units: &[(&str, String)], driver: &str) {
    if Command::new("clang").arg("--version").output().is_err() {
        return;
    }
    let dir = Path::new("/tmp").join(format!("tessera-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let clang = |cmd: &mut Command, what: &str| {
        let out = cmd.output().expect("run clang");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{what}:\n{err}");
    };
    let flags = ["-O2", "-fno-fast-math", "-ffp-contract=off"];
    // Host targets may lack fp16 and the SPIR kernel convention.
    let front = "-x cl -cl-std=CL2.0 -Xclang -cl-ext=+cl_khr_fp16 -S -emit-llvm";
    let mut objs = Vec::new();
    for (name, text) in units {
        let f = |ext: &str| dir.join(format!("{name}.{ext}"));
        let (cl, ll, obj) = (f("cl"), f("ll"), f("o"));
        std::fs::write(&cl, text).expect("write cl");
        let mut c = Command::new("clang");
        c.args(front.split(' ')).args(flags).arg(&cl).arg("-o");
        clang(c.arg(&ll), &format!("clang {name}"));
        let ir = std::fs::read_to_string(&ll).expect("read ll");
        std::fs::write(&ll, ir.replace("spir_kernel ", "")).expect("write ll");
        let mut c = Command::new("clang");
        c.args(flags).arg("-c").arg(&ll).arg("-o").arg(&obj);
        clang(&mut c, &format!("clang {name}.ll"));
        objs.push(obj);
    }
    let (drv, exe) = (dir.join("driver.c"), dir.join("runner"));
    std::fs::write(&drv, driver).expect("write driver");
    let mut c = Command::new("clang");
    c.args(flags).arg(&drv).args(&objs).args(["-lm", "-o"]);
    clang(c.arg(&exe), "link");
    let run = Command::new(&exe).output().expect("run");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        run.status.success(),
        "cpu parity failed:\n{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
}

fn narrow_step(plan: &Plan) -> Option<(String, String)> {
    plan.steps
        .iter()
        .find(|s| s.kernel.name().starts_with("intel_mm_bf16_narrow_"))
        .map(|s| {
            let src = s.kernel.source();
            let Source::Fixed { text, .. } = src else {
                panic!("fixed source");
            };
            (
                s.kernel.name().to_string(),
                text[Backend::Intel].to_string(),
            )
        })
}

fn narrow_name(g: &Graph, m: u64, dev: &Device) -> (String, String) {
    let plan = lower(g, 0, &[(Rows, m)], dev).unwrap();
    narrow_step(&plan).unwrap_or_else(|| panic!("m={m} missed narrow"))
}

pub fn narrow_bf16_checks() {
    let rows = [Dim::bounded(Rows, 512)];
    let bf16 = named("bf16").unwrap();
    let plat = b70_platform();
    let dev_bb = Device::default()
        .on(plat.clone())
        .pinned(Pins::all(bf16).activations(bf16).outputs(bf16))
        .favoring("intel_mm_bf16_narrow");
    let mut dev_off = dev_bb.clone();
    dev_off.knobs.parse("intel_mm_bf16_narrow:min_m=1").unwrap();
    for &(m, n, k, tile) in &[
        (4u64, 4usize, 2048usize, "elem"),
        (16, 16, 2560, "elem"),
        (64, 4, 2048, "row4"),
        (64, 16, 2048, "row16"),
    ] {
        let g = with_bf16_x(linear(&rows, k as u64, n as u64));
        let (name, text) = narrow_name(&g, m, &dev_off);
        assert!(name.contains(tile) && name.ends_with("bf16_bf16"), "{name}");
        check_ze_limits(&text, &format!("narrow_{tile}_m{m}"));
    }
    let g4 = with_bf16_x(linear(&rows, 10240, 4));
    for m in [1u64, 2, 4, 8, 16] {
        let p = lower(&g4, 0, &[(Rows, m)], &dev_bb).unwrap();
        assert!(narrow_step(&p).is_none(), "m={m} stays on GEMV");
        let step = p.steps.iter().find(|s| s.rule == "intel_gemv").unwrap();
        assert_eq!(step.kernel.entry().as_ref(), "intel_gemv_bf16_a_coop");
    }
    assert!(narrow_name(&g4, 17, &dev_bb).0.contains("_elem_bf16_bf16"));
    unsafe { std::env::set_var("TESSERA_DISABLE_NARROW_MIN_M", "1") };
    let kill = narrow_step(&lower(&g4, 0, &[(Rows, 2)], &dev_bb).unwrap()).is_some();
    unsafe { std::env::remove_var("TESSERA_DISABLE_NARROW_MIN_M") };
    assert!(kill, "kill switch keeps narrow");
    let dev_ff = Device::default()
        .on(plat.clone())
        .pinned(Pins::all(bf16))
        .favoring("intel_mm_bf16_narrow");
    let (name_f, _) = narrow_name(&linear(&rows, 2048, 8), 24, &dev_ff);
    assert!(name_f.contains("elem") && name_f.ends_with("f32_f32"));
    let (name_bf, _) = narrow_name(&with_bf16_x(linear(&rows, 2560, 16)), 64, &dev_ff);
    assert!(name_bf.contains("row16") && name_bf.ends_with("bf16_f32"));
    let g_silu = with_bf16_x(linear_then(&rows, [2048, 8], |_, p| {
        p.scale(0.5).act(Act::Silu)
    }));
    let dev_silu = Device::default()
        .on(plat.clone())
        .pinned(Pins::all(bf16).activations(bf16).outputs(bf16));
    let (nsilu, _) = narrow_name(&g_silu, 24, &dev_silu);
    assert!(nsilu.contains("_elem_bf16_bf16"), "{nsilu}");
    let g_n1 = with_bf16_x(linear(&rows, 2048, 1));
    let plan_n1 = lower(&g_n1, 0, &[(Rows, 4)], &dev_bb).unwrap();
    assert!(narrow_step(&plan_n1).is_none(), "n=1 must stay on GEMV");
}

pub fn parity() {
    let settings = Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    };
    let plat = Device::guess(&settings).platform;
    let rows = [Dim::bounded(Rows, 8)];
    let shapes = [(1u64, 10240usize, 320usize), (1, 320, 10240)];
    for fname in ["bf16", "mxfp8"] {
        let form = named(fname).unwrap();
        let dev = Device::default().on(plat.clone()).pinned(Pins::all(form));
        for &(m, n, k) in &shapes {
            let g = linear(&rows, k as u64, n as u64);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let mut draws = tessera_testkit::Noise(7);
            let x = tessera_interp::Tensor::f32(
                vec![m as usize, k],
                (0..m as usize * k).map(|_| draws.draw()).collect(),
            );
            let raw: Vec<f32> = (0..n * k).map(|_| draws.draw() * 0.5).collect();
            let w = tessera_interp::Tensor::f32(vec![n, k], form.roundtrip(&raw));
            let want =
                tessera_interp::run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x))
                    .unwrap();
            let mut runner = tessera_run_device::open(plan, &settings).unwrap();
            runner.load(0, w.view()).unwrap();
            let got = runner.run(&[x.view()]).unwrap().remove(0);
            let cos = tessera_testkit::cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(cos >= 0.9999, "{fname} {m}x{n}x{k} cos={cos}");
        }
    }
}

/// bf16 bits, round-to-nearest-even.
pub(crate) fn f32_bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((b.wrapping_add(0x7fff).wrapping_add((b >> 16) & 1)) >> 16) as u16
}

/// A bf16 tensor and the f32 values it holds exactly.
fn bf16_tensor(shape: Vec<usize>, vals: &[f32]) -> (tessera_interp::Tensor, Vec<f32>) {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    let mut q = Vec::with_capacity(vals.len());
    for &v in vals {
        let h = f32_bf16_bits(v);
        bytes.extend_from_slice(&h.to_le_bytes());
        q.push(f32::from_bits(u32::from(h) << 16));
    }
    (
        tessera_interp::Tensor::from_bytes(shape, DType::Bf16, &bytes),
        q,
    )
}

/// Multi-row V2 runs match the single-row run exactly.
pub fn mxfp8_v2_gpu_parity() {
    // Block scales decode against an f64 reference.
    let (settings, plat) = intel_gpu();
    let form = named("mxfp8").expect("mxfp8");
    let dev = Device::default()
        .on(plat)
        .pinned(Pins::all(form).activations(named("bf16").expect("bf16")))
        .with_compute(Compute::Bf16);
    let (n, k, m_max) = (2048usize, 4096usize, 16usize);
    let ng = k / 32;
    let packed = picked_weights(n, k);
    let mut noise = tessera_testkit::Noise(0x51a7_33c9_1024_u64);
    let x_vals: Vec<f32> = (0..m_max * k).map(|_| noise.draw() * 0.25).collect();
    let (x16, _) = bf16_tensor(vec![m_max, k], &x_vals);
    let (x1, x1_q) = bf16_tensor(vec![1, k], &x_vals[..k]);
    assert_eq!(x16.dtype(), DType::Bf16);
    assert_eq!(x1.dtype(), DType::Bf16);
    let g = with_bf16_x(linear(&[Dim::bounded(Rows, 16)], k as u64, n as u64));
    let plan1 = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    let mut r1 = tessera_run_device::open(plan1, &settings).unwrap();
    r1.load_packed(0, &packed).unwrap();
    let out1 = r1
        .run(&[x1.view()])
        .unwrap()
        .remove(0)
        .floats()
        .unwrap()
        .to_vec();
    for (c, &got) in out1.iter().enumerate() {
        let mut acc = 0.0f64;
        for blk in 0..ng {
            let off = (c * ng + blk) * 33;
            let sc = f64::from(f32::from_bits(u32::from(packed[off]) << 23));
            let part: f64 = (0..32)
                .map(|j| {
                    let b = packed[off + 1 + j];
                    let (e, m) = ((b >> 3) & 0xf, b & 7);
                    let v = match (e, m) {
                        (15, 7) => 0.0,
                        (0, _) => f64::from(m) / 512.0,
                        _ => (1.0 + f64::from(m) / 8.0) * 2.0f64.powi(i32::from(e) - 7),
                    };
                    (if (b & 0x80) != 0 { -v } else { v }) * f64::from(x1_q[blk * 32 + j])
                })
                .sum();
            acc += sc * part;
        }
        let want = f32::from_bits(u32::from(f32_bf16_bits(acc as f32)) << 16);
        assert!(
            got.is_finite() && (got - want).abs() <= 0.02 * want.abs().max(1e-2),
            "col {c}: got {got} want {want}"
        );
    }
    for m in [2usize, 4, 9, 16] {
        let (xm, _) = bf16_tensor(vec![m, k], &x_vals[..m * k]);
        let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).unwrap();
        let mut runner = tessera_run_device::open(plan, &settings).unwrap();
        runner.load_packed(0, &packed).unwrap();
        let out = runner
            .run(&[xm.view()])
            .unwrap()
            .remove(0)
            .floats()
            .unwrap()
            .to_vec();
        let diffs = out[..n]
            .iter()
            .zip(&out1)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(
            diffs, 0,
            "m={m}: row 0 diverged from m=1 by {diffs} elements"
        );
    }
}

/// Bytes the plan holds for `weight`, the tightest span.
fn picked_span(plan: &Plan, weight: u32) -> usize {
    plan.weights
        .iter()
        .filter(|l| l.weight == weight)
        .map(Loaded::bytes)
        .min()
        .expect("a span")
}

/// The storage form the plan holds for `weight`.
fn picked_form(plan: &Plan, weight: u32) -> &'static dyn Load {
    plan.weights
        .iter()
        .find(|l| l.weight == weight)
        .expect("a span")
        .slot
        .form
}

/// The tensor axes the plan holds for `weight`.
fn picked_axes(plan: &Plan, weight: u32) -> Vec<usize> {
    let mut want: Option<Vec<usize>> = None;
    for l in plan.weights.iter().filter(|l| l.weight == weight) {
        let (axes, dims) = l.slot.axes();
        let here = axes[..dims].to_vec();
        match &want {
            None => want = Some(here),
            Some(old) => assert_eq!(old, &here, "weight {weight} loads at two shapes"),
        }
    }
    want.unwrap_or_else(|| panic!("weight {weight} needs a span"))
}

/// Bytes for `rows` packed rows of `wide` values.
fn picked_len(rows: usize, wide: usize) -> usize {
    rows * (wide / 32) * 33
}

/// Model codes for `rows` packed rows of `wide` values.
fn picked_weights(rows: usize, wide: usize) -> Vec<u8> {
    let ng = wide / 32;
    let mut packed = vec![0u8; picked_len(rows, wide)];
    for (c, row) in packed.chunks_exact_mut(ng * 33).enumerate() {
        let (blocks, _) = row.as_chunks_mut::<33>();
        for (g, blk) in blocks.iter_mut().enumerate() {
            blk[0] = 124 + ((c + g) % 5) as u8;
            for j in 0..32 {
                blk[1 + j] = ((c * 31 + g * 17 + j * 13) & 0xfe) as u8;
            }
        }
        row[1..7].copy_from_slice(&[0x01u8, 0x07, 0x81, 0x87, 0x7e, 0xfe]);
    }
    packed
}

/// Checks `bytes` fills every span the plan holds for `weight`.
pub(crate) fn picked_fill(plan: &Plan, weight: u32, bytes: &[u8]) {
    let axes = picked_axes(plan, weight);
    let wide = *axes.last().expect("packed axes");
    assert_eq!(wide % 32, 0, "block axis {wide} leaves a partial block");
    for l in plan.weights.iter().filter(|l| l.weight == weight) {
        assert!(
            l.slot.form.fits_shape(&axes, bytes),
            "weight {weight}: {} bytes miss {} over {axes:?}",
            bytes.len(),
            l.slot.form.name(),
        );
    }
    assert_eq!(
        bytes.len(),
        picked_span(plan, weight),
        "weight {weight} fills its span"
    );
}

/// Packed bytes for `weight`, one row per output row.
pub(crate) fn picked_packed(plan: &Plan, weight: u32) -> Vec<u8> {
    let axes = picked_axes(plan, weight);
    let wide = *axes.last().expect("packed axes");
    let rows = axes[..axes.len() - 1].iter().product();
    let bytes = picked_weights(rows, wide);
    picked_fill(plan, weight, &bytes);
    bytes
}

/// Bytes `data` fills for `weight`, checked against each span.
pub(crate) fn picked_view(plan: &Plan, weight: u32, data: &tessera_interp::Tensor) -> usize {
    let mut spans = 0;
    for l in plan.weights.iter().filter(|l| l.weight == weight) {
        spans += 1;
        assert_eq!(
            data.len(),
            l.slot.len,
            "weight {weight}: {} cells for {}",
            data.len(),
            l.slot.len,
        );
    }
    assert!(spans > 0, "weight {weight} needs a span");
    let cells = picked_form(plan, weight).bytes(data.len());
    assert_eq!(
        cells,
        picked_span(plan, weight),
        "weight {weight} fills its span"
    );
    cells
}

/// The router tensor at the plan's own axes.
pub(crate) fn picked_router(plan: &Plan, weight: u32, noise: &mut Noise) -> tessera_interp::Tensor {
    let axes = picked_axes(plan, weight);
    let raw: Vec<f32> = (0..axes.iter().product())
        .map(|_| noise.draw() * 0.25)
        .collect();
    let router = tessera_interp::Tensor::f32(axes, raw);
    picked_view(plan, weight, &router);
    router
}

/// `rows` activations, five pair rows sharing one vector.
pub(crate) fn picked_feed(
    plan: &Plan,
    rows: usize,
    k: usize,
    noise: &mut Noise,
) -> tessera_interp::Tensor {
    let base: Vec<f32> = (0..4 * k).map(|_| noise.draw() * 0.25).collect();
    let vals: Vec<f32> = (0..rows * k).map(|i| base[i / k / 5 * k + i % k]).collect();
    assert_eq!(plan.inputs.len(), 1, "the picked entry feeds one tensor");
    let want = plan.inputs[0].form.dtype();
    let fed = match want {
        DType::F32 => tessera_interp::Tensor::f32(vec![rows, k], vals),
        DType::Bf16 => bf16_tensor(vec![rows, k], &vals).0,
        form => panic!("fed form {form:?}"),
    };
    assert_eq!(fed.len(), rows * k, "fed cells");
    assert_eq!(
        fed.len(),
        plan.inputs[0].len,
        "fed cells for {}",
        plan.inputs[0].len
    );
    assert_eq!(
        fed.bytes().len(),
        plan.inputs[0].bytes(),
        "fed bytes fill the input span"
    );
    fed
}

/// The output cells of the picked entry.
pub(crate) fn picked_cells(plan: &Plan) -> usize {
    assert_eq!(plan.outputs.len(), 1, "the picked entry returns one tensor");
    plan.outputs[0].slot.len
}

/// Prints `got` against `want`. Returns cells past tolerance.
pub(crate) fn picked_close(tag: &str, got: &[f32], want: &[f32]) -> usize {
    // Tolerance matches the dense MXFP8 device test.
    assert_eq!(got.len(), want.len(), "{tag}: cells");
    let (mut over, mut worst, mut at) = (0usize, 0f32, 0usize);
    for (c, (&g, &w)) in got.iter().zip(want).enumerate() {
        let gap = (g - w).abs() / w.abs().max(1e-2);
        if !g.is_finite() || gap > 0.02 {
            over += 1;
        }
        // A NaN gap counts as the worst cell.
        if gap.is_nan() || gap > worst {
            (worst, at) = (gap, c);
        }
    }
    eprintln!(
        "{tag}: {} cells, {over} past tolerance, worst {worst:.3e} at col {at} \
         (got {} want {}), first {:?} want {:?}",
        got.len(),
        got[at],
        want[at],
        &got[..4.min(got.len())],
        &want[..4.min(want.len())],
    );
    over
}

/// Prints both outputs. Returns differing cells and the worst ratio.
pub(crate) fn picked_gap(tag: &str, a: &[f32], b: &[f32]) -> (usize, f64) {
    let mut bits = 0usize;
    let (mut abs, mut rel) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        if x.to_bits() != y.to_bits() {
            bits += 1;
        }
        let d = f64::from((x - y).abs());
        abs = abs.max(d);
        rel = rel.max(d / f64::from(x.abs().max(y.abs()).max(1e-6)));
    }
    let bad = |v: &[f32]| v.iter().filter(|x| !x.is_finite()).count();
    eprintln!(
        "{tag}: {} elements, {bits} bit-differing, max abs {abs:.3e}, max rel {rel:.3e}, \
         non-finite {}/{}, first {:?} vs {:?}",
        a.len(),
        bad(a),
        bad(b),
        &a[..4.min(a.len())],
        &b[..4.min(b.len())],
    );
    (bits, rel)
}

/// Every buffer fills its span, and the reference is checked.
pub fn picked_size_gate() {
    let (_, plat) = intel_gpu();
    let deep = *PICKED_ROWS.last().expect("a row count");
    let mut noise = Noise(0x51a7_33c9_1024_u64);
    let host = Settings {
        backend: Pick::Host,
        ..Settings::default()
    };
    let host_plat = Device::guess(&host).platform;
    for (n, k) in PICKED_SHAPES {
        // The set ignores `rows`, so one build serves every plan.
        let (g, plan) = picked_plan(&plat, PICKED_ON, deep, n, k, Compute::Bf16);
        let (gate, set) = (picked_slot(&g, 2), picked_slot(&g, 3));
        let packed = picked_packed(&plan, set);
        assert_eq!(
            packed.len(),
            PICKED_EXPERTS * 2 * n * picked_len(1, k),
            "the set size"
        );
        let mut weights: Option<Vec<tessera_interp::Tensor>> = None;
        for rows in PICKED_ROWS {
            let (g, plan) = picked_plan(&plat, PICKED_ON, rows, n, k, Compute::Bf16);
            let router = picked_router(&plan, gate, &mut noise);
            let fed = picked_feed(&plan, rows, k, &mut noise);
            let list = weights.get_or_insert_with(|| {
                picked_tensors(&g, gate, set, &bf16_grid(&router), &packed, n, k)
            });
            list[gate as usize] = bf16_grid(&router);
            let want = picked_reference(&g, list, &bf16_grid(&fed));
            assert!(
                want.iter().all(|v| v.is_finite()),
                "reference is finite at out {n} in {k} pairs {}",
                2 * rows
            );
            assert!(
                want.iter().any(|v| *v != 0.0),
                "reference is non-zero at out {n} in {k} pairs {}",
                2 * rows
            );
            let (hg, hplan) = picked_plan(&host_plat, PICKED_OFF, rows, n, k, Compute::Exact);
            let (hgate, hset) = (picked_slot(&hg, 2), picked_slot(&hg, 3));
            let mut runner = tessera_run_device::open(hplan, &host).expect("host open");
            runner
                .load(hgate, bf16_grid(&router).view())
                .expect("load router");
            runner.load_packed(hset, &packed).expect("load packed");
            let got = runner
                .run(&[bf16_grid(&fed).view()])
                .expect("host run")
                .remove(0)
                .floats()
                .expect("floats")
                .to_vec();
            let tag = format!("host out {n} in {k} pairs {}", 2 * rows);
            assert_eq!(picked_close(&tag, &got, &want), 0, "{tag}: past tolerance");
            for spec in [PICKED_OFF, PICKED_ON] {
                let (g, plan) = picked_plan(&plat, spec, rows, n, k, Compute::Bf16);
                assert_eq!(picked_slot(&g, 2), gate, "the router slot stays");
                assert_eq!(picked_slot(&g, 3), set, "the set slot stays");
                let want = [gate.min(set), gate.max(set)];
                let mut seen: Vec<u32> = plan.weights.iter().map(|l| l.weight).collect();
                seen.sort_unstable();
                seen.dedup();
                assert_eq!(seen, want, "the device run loads every plan weight");
                assert_eq!(picked_form(&plan, set).name(), "mxfp8", "the packed weight");
                assert_eq!(picked_form(&plan, gate).name(), "bf16", "the plain weight");
                picked_fill(&plan, set, &packed);
                let cells = picked_cells(&plan);
                assert_eq!(router.len(), PICKED_EXPERTS * k, "router cells");
                assert_eq!(fed.len(), rows * k, "fed cells");
                assert_eq!(cells, rows * 2 * n, "output cells");
                println!(
                    "sizes {spec}: out {n} in {k} pairs {}: packed {} bytes, router {} cells, \
                     input {} cells, output {cells} cells",
                    2 * rows,
                    packed.len(),
                    router.len(),
                    fed.len(),
                );
            }
        }
    }
}
