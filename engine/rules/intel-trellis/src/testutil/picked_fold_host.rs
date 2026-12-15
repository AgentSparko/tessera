//! Host-C walk of the fold: shim, driver, build.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::{COMMON, PICKED, picked_fold_meta};

/// Rows one fold tile carries, mirroring `PICKED_FOLD_BM`.
pub(super) const FOLD_BM: usize = 4;
/// The three-bit half-width the fold serves.
pub(super) const FOLD_K2: u32 = 6;
/// The paired MCG book the fold parity runs on.
pub(super) const FOLD_BOOK: u32 = 2;
/// Experts one rank holds in the host walk.
const HOST_EXPERTS: u32 = 6;

/// The fold module's own defines, from the rule's builder.
fn fold_defines(stripes: usize, narrow: u32) -> String {
    let spec = picked_fold_meta(
        FOLD_K2,
        FOLD_BOOK,
        stripes,
        1,
        FOLD_BM,
        usize::try_from(narrow).expect("narrow"),
    );
    spec.text
        .split_once(COMMON)
        .expect("defines before the kernel text")
        .0
        .replace(&format!("#define TRELLIS_PICKED_STRIPES {stripes}u\n"), "")
}

/// Fiber-based single-threaded OpenCL C walk, plus the picked block reads.
const HOST_SHIM: &str = r##"
#define _XOPEN_SOURCE 700
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <setjmp.h>
#include <string.h>
#include <ucontext.h>

typedef unsigned uint;
typedef unsigned long ulong;
typedef unsigned short ushort;
typedef unsigned char uchar;
typedef _Float16 half;
typedef uint uint2 __attribute__((ext_vector_type(2)));
typedef uint uint4 __attribute__((ext_vector_type(4)));
typedef uint uint8 __attribute__((ext_vector_type(8)));
typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef ushort ushort2 __attribute__((ext_vector_type(2)));
typedef ushort ushort4 __attribute__((ext_vector_type(4)));
typedef ushort ushort8 __attribute__((ext_vector_type(8)));

static inline half as_half(ushort u) { half h; memcpy(&h, &u, 2); return h; }
static inline ushort as_ushort(half h) { ushort u; memcpy(&u, &h, 2); return u; }
static inline uint as_uint(float f) { uint u; memcpy(&u, &f, 4); return u; }
static inline float as_float(uint u) { float f; memcpy(&f, &u, 4); return f; }
static inline ushort2 as_ushort2(uint u) { ushort2 v; memcpy(&v, &u, 4); return v; }
static inline half half_fabs(half x) { return as_half((ushort)(as_ushort(x) & 0x7FFFu)); }
static inline half convert_half_rte(float v) { return (half)v; }
static inline half half_copysign(half a, half b) {
    return as_half((ushort)((as_ushort(a) & 0x7FFFu) | (as_ushort(b) & 0x8000u)));
}
#define fabs(X) _Generic((X), half: half_fabs, float: fabsf, default: fabs)(X)
#define copysign(A, B) _Generic((A), half: half_copysign, float: copysignf, default: copysign)((A), (B))
static inline float ocl_fma_f(float a, float b, float c) { return fmaf(a, b, c); }
static inline half ocl_fma_h(half a, half b, half c) {
    return (half)fmaf((float)a, (float)b, (float)c);
}
static inline float2 ocl_fma_f2(float a, float2 b, float2 c) {
    return (float2){fmaf(a, b.x, c.x), fmaf(a, b.y, c.y)};
}
#define fma(A, B, C) \
    _Generic((C), float2: ocl_fma_f2, half: ocl_fma_h, float: ocl_fma_f, default: ocl_fma_f)((A), (B), (C))
#define tanh(X) tanhf(X)
#define exp(X) expf(X)
#define fmin(A, B) fminf((A), (B))
static inline float ocl_clamp(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline uint ocl_min_u(uint a, uint b) { return a < b ? a : b; }
static inline uint ocl_max_u(uint a, uint b) { return a > b ? a : b; }
#define clamp(X, LO, HI) ocl_clamp((X), (LO), (HI))
#define min(A, B) ocl_min_u((A), (B))
#define max(A, B) ocl_max_u((A), (B))

// The fold row vector: one component per tile row.
typedef float fold_vt __attribute__((ext_vector_type(4)));
static inline fold_vt fold_splat(float v) {
    fold_vt r;
    for (uint i = 0u; i < 4u; i++) r[i] = v;
    return r;
}
static inline fold_vt fold_fma(fold_vt a, fold_vt b, fold_vt c) {
    fold_vt r;
    for (uint i = 0u; i < 4u; i++) r[i] = fmaf(a[i], b[i], c[i]);
    return r;
}
static inline fold_vt fold_x(float (*xsm)[128], uint at) {
    fold_vt r;
    for (uint i = 0u; i < 4u; i++) r[i] = xsm[i][at];
    return r;
}
#define PICKED_FOLD_VT fold_vt
#define PICKED_FOLD_X(XSM, I) fold_x((XSM), (I))
#define PICKED_FOLD_SPLAT(V) fold_splat(V)
#define PICKED_FOLD_FMA(A, B, C) fold_fma((A), (B), (C))

#define MAX_WG_N 256
#define FIBER_STACK (64 * 1024)
enum { F_RUN = 0, F_WG_BAR = 1, F_SG_BAR = 2, F_DONE = 3 };

static ucontext_t g_ctx[MAX_WG_N];
static unsigned char g_stack[MAX_WG_N][FIBER_STACK];
static int g_state[MAX_WG_N];
// Switches use _setjmp, as swapcontext makes a syscall each.
static jmp_buf g_sched_jb;
static jmp_buf g_jb[MAX_WG_N];
static int g_fresh[MAX_WG_N];
static int g_made[MAX_WG_N];
static uint g_wg_n = 128u;
static uint g_sg_n = 16u;
static uint g_cur_tid;
static uint g_gid0, g_gid1;
// One ring slot per sub-group exchange, own counter.
#define SG_RING 4
static uint g_sg_u32[16][SG_RING][32];
static float g_sg_f32[16][SG_RING][32];
static uint g_exch[MAX_WG_N];
static void (*g_cur_fn)(void);

static void fiber_trampoline(void) {
    g_cur_fn();
    g_state[g_cur_tid] = F_DONE;
    _longjmp(g_sched_jb, 1);
}

// Runs fiber `i` until it yields or finishes.
static void fiber_enter(uint i) {
    g_cur_tid = i;
    if (_setjmp(g_sched_jb)) return;
    if (g_fresh[i]) {
        g_fresh[i] = 0;
        setcontext(&g_ctx[i]);
    }
    _longjmp(g_jb[i], 1);
}

static void fiber_yield(void) {
    if (!_setjmp(g_jb[g_cur_tid])) _longjmp(g_sched_jb, 1);
}

static void run_wg_ex(void (*fn)(void), uint wg_n, uint sg_n, uint gx, uint gy) {
    g_cur_fn = fn;
    g_wg_n = wg_n;
    g_sg_n = sg_n;
    g_gid0 = gx;
    g_gid1 = gy;
    for (uint i = 0u; i < wg_n; i++) {
        g_state[i] = F_RUN;
        g_exch[i] = 0u;
        if (!g_made[i]) {
            getcontext(&g_ctx[i]);
            g_made[i] = 1;
        }
        g_ctx[i].uc_stack.ss_sp = g_stack[i];
        g_ctx[i].uc_stack.ss_size = FIBER_STACK;
        g_ctx[i].uc_link = NULL;
        g_ctx[i].uc_stack.ss_flags = 0;
        makecontext(&g_ctx[i], fiber_trampoline, 0);
        g_fresh[i] = 1;
    }
    uint epoch = 0u;
    for (;;) {
        int any_run = 0;
        uint done_cnt = 0u;
        uint n_sg = wg_n / sg_n;
        // Drain one sub-group at a time, alternating the order.
        for (uint k = 0u; k < n_sg; k++) {
            uint sg = (epoch & 1u) ? (n_sg - 1u - k) : k;
            int sg_prog;
            do {
                sg_prog = 0;
                for (uint l = 0u; l < sg_n; l++) {
                    uint i = sg * sg_n + l;
                    if (g_state[i] == F_RUN) {
                        any_run = 1;
                        sg_prog = 1;
                        fiber_enter(i);
                    }
                }
            } while (sg_prog);
        }
        epoch++;
        for (uint i = 0u; i < g_wg_n; i++) {
            if (g_state[i] == F_DONE) done_cnt++;
        }
        if (done_cnt == g_wg_n) break;
        if (!any_run) {
            fprintf(stderr, "barrier deadlock at wg=(%u,%u) done=%u/%u\n",
                    gx, gy, done_cnt, g_wg_n);
            exit(4);
        }
    }
}

static inline void barrier(int flags) {
    (void)flags;
    g_state[g_cur_tid] = F_WG_BAR;
    int all = 1;
    for (uint i = 0u; i < g_wg_n; i++) {
        if (g_state[i] != F_WG_BAR) { all = 0; break; }
    }
    if (all) {
        for (uint i = 0u; i < g_wg_n; i++) g_state[i] = F_RUN;
    }
    fiber_yield();
}

static inline uint get_local_id(uint d) { return d == 0u ? g_cur_tid : 0u; }
static inline uint get_group_id(uint d) {
    return d == 0u ? g_gid0 : (d == 1u ? g_gid1 : 0u);
}
static inline uint get_sub_group_id(void) { return g_cur_tid / g_sg_n; }
static inline uint get_sub_group_local_id(void) { return g_cur_tid % g_sg_n; }

static inline void sg_sync(void) {
    uint sg = get_sub_group_id();
    uint base = sg * g_sg_n;
    g_state[g_cur_tid] = F_SG_BAR;
    int all = 1;
    for (uint i = 0u; i < g_sg_n; i++) {
        if (g_state[base + i] != F_SG_BAR) { all = 0; break; }
    }
    if (all) {
        for (uint i = 0u; i < g_sg_n; i++) g_state[base + i] = F_RUN;
    }
    fiber_yield();
}

static inline uint intel_sub_group_block_read(const uint *p) {
    return p[get_sub_group_local_id()];
}
static inline uint2 intel_sub_group_block_read2(const uint *p) {
    uint l = get_sub_group_local_id();
    return (uint2){p[2u * l], p[2u * l + 1u]};
}
static inline uint8 intel_sub_group_block_read8(const uint *p) {
    uint l = get_sub_group_local_id();
    return (uint8){p[l], p[g_sg_n + l], p[2u * g_sg_n + l], p[3u * g_sg_n + l],
                   p[4u * g_sg_n + l], p[5u * g_sg_n + l], p[6u * g_sg_n + l], p[7u * g_sg_n + l]};
}
static inline ushort8 intel_sub_group_block_read_us8(const ushort *p) {
    uint l = get_sub_group_local_id();
    return (ushort8){p[l], p[g_sg_n + l], p[2u * g_sg_n + l], p[3u * g_sg_n + l],
                     p[4u * g_sg_n + l], p[5u * g_sg_n + l], p[6u * g_sg_n + l], p[7u * g_sg_n + l]};
}
static inline uint sg_shfl_u32(uint v, uint src) {
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
    uint sl = g_exch[g_cur_tid]++ % SG_RING;
    g_sg_u32[sg][sl][lane] = v;
    sg_sync();
    return g_sg_u32[sg][sl][src % g_sg_n];
}
static inline float sg_shfl_f32(float v, uint src) {
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
    uint sl = g_exch[g_cur_tid]++ % SG_RING;
    g_sg_f32[sg][sl][lane] = v;
    sg_sync();
    return g_sg_f32[sg][sl][src % g_sg_n];
}
static inline float intel_sub_group_shuffle_xor(float v, uint mask) {
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
    uint sl = g_exch[g_cur_tid]++ % SG_RING;
    g_sg_f32[sg][sl][lane] = v;
    sg_sync();
    return g_sg_f32[sg][sl][lane ^ mask];
}
static inline float sub_group_broadcast(float v, uint src) { return sg_shfl_f32(v, src); }
#define sub_group_shuffle(V, SRC) _Generic((V), float: sg_shfl_f32, default: sg_shfl_u32)((V), (SRC))
#define intel_sub_group_shuffle(V, SRC) sub_group_shuffle((V), (SRC))
#define sub_group_shuffle_xor intel_sub_group_shuffle_xor
#define CLK_LOCAL_MEM_FENCE 0
#define global
#define local
#define kernel
#define __attribute__(x)
"##;

/// One walk of the split, fold and reduce.
const HOST_DRIVER: &str = r##"
static uint g_rng;
static uint rng_u32(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}
static float rng_f(float scale) {
    return ((float)(rng_u32() >> 8u) / 16777216.0f * 2.0f - 1.0f) * scale;
}

#define STRIPES ((uint)TRELLIS_PICKED_STRIPES)
static uint g_m;
static uint K = HOST_K_DEF, N = HOST_N_DEF, FIRST = HOST_FIRST_DEF;
static const uint E = HOST_E_DEF, REPEAT = 2u;
#define TILE_BYTES (16u * TRELLIS_K2)

static uint g_picks;
static uint g_ids[64];
static float *g_x, *g_su, *g_sv, *g_part, *g_out;
static uchar *g_w;
// Raw stripe partials, kept when the run asks.
static uint g_parts_on;
static float *g_part_split, *g_part_fold;

// Plans are relative to expert 0, `ID_OFF` marks off.
static const uint ID_OFF = 99u;

// Bucket plans per pick count, with edge and off ids.
static int fill_ids(uint *ids) {
    switch (g_picks) {
        case 2u:  { static const uint t[2]  = {0,1}; memcpy(ids, t, 2u * 4u); break; }
        case 4u:  { static const uint t[4]  = {0,0,1,99}; memcpy(ids, t, 4u * 4u); break; }
        case 6u:  { static const uint t[6]  = {0,0,0,0,1,99}; memcpy(ids, t, 6u * 4u); break; }
        case 8u:  { static const uint t[8]  = {0,0,0,0,1,2,3,99};
                    memcpy(ids, t, 8u * 4u); break; }
        case 10u: { static const uint t[10] = {0,0,0,0,0,0,0,0,1,99};
                    memcpy(ids, t, 10u * 4u); break; }
        case 12u: { static const uint t[12] = {0,0,0,0,0,1,1,1,1,2,2,99u};
                    memcpy(ids, t, 12u * 4u); break; }
        case 16u: { static const uint t[16] = {0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,99u};
                    memcpy(ids, t, 16u * 4u); break; }
        case 24u: { static const uint t[24] = {0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,
                                               2,2,2,2,3,3,99u};
                    memcpy(ids, t, 24u * 4u); break; }
        default: return -1;
    }
    uint above = (ID_OFF < FIRST || ID_OFF >= FIRST + E) ? ID_OFF : (FIRST + E + 7u);
    for (uint s = 0; s < g_picks; s++) {
        ids[s] = (ids[s] == ID_OFF) ? above : (FIRST + ids[s]);
    }
    // One pick below the slice covers the other edge.
    if (FIRST > 0u && g_picks >= 12u) {
        ids[g_picks - 3u] = FIRST - 1u;
    }
    return 0;
}

static void call_split(void) {
    HOST_SPLIT(g_x, g_w, g_su, g_ids, g_part, g_picks, N, K, E, FIRST, REPEAT, 4u);
}
static void call_fold(void) {
    HOST_FOLD(g_x, g_w, g_su, g_ids, g_part, g_picks, N, K, E, FIRST, REPEAT, 4u);
}
static void call_red(void) {
    HOST_RED(g_part, g_sv, g_ids, g_out, N, E, FIRST, 4u);
}

static void poison_f32(float *p, size_t n) {
    uint bits = 0x41414141u;
    for (size_t i = 0; i < n; i++) memcpy(p + i, &bits, 4);
}

static float *snapshot_part(size_t n) {
    float *copy = malloc(n * sizeof(float));
    if (!copy) { fprintf(stderr, "out of memory\n"); exit(2); }
    memcpy(copy, g_part, n * sizeof(float));
    return copy;
}

// One kernel pass over the column-sharded grid (`N/128`, `rows`).
static void run_pass(void (*fn)(void), uint rows) {
    for (uint gy = 0; gy < rows; gy++) {
        for (uint gx = 0; gx < N / 128u; gx++) run_wg_ex(fn, 128u, 16u, gx, gy);
    }
}

static void run_reduce(void) {
    for (uint gy = 0; gy < g_picks; gy++) {
        for (uint gx = 0; gx < N / 128u; gx++) run_wg_ex(call_red, 128u, 16u, gx, gy);
    }
}

// The fold groups by sub-group, so ids must be right.
static uint g_id_seen[MAX_WG_N], g_id_sg[MAX_WG_N], g_id_lane[MAX_WG_N];
static void probe_ids(void) {
    uint i = get_local_id(0);
    g_id_seen[i] = 1u;
    g_id_sg[i] = get_sub_group_id();
    g_id_lane[i] = get_sub_group_local_id();
}
static int check_subgroup_ids(void) {
    memset(g_id_seen, 0, sizeof g_id_seen);
    run_wg_ex(probe_ids, 128u, 16u, 0u, 0u);
    uint sg_seen = 0u, lane_seen = 0u;
    for (uint i = 0u; i < 128u; i++) {
        if (!g_id_seen[i]) {
            fprintf(stderr, "local id %u never ran\n", i);
            return 1;
        }
        if (g_id_sg[i] != i / 16u || g_id_lane[i] != i % 16u) {
            fprintf(stderr, "local id %u reports sub-group %u lane %u\n",
                    i, g_id_sg[i], g_id_lane[i]);
            return 1;
        }
        sg_seen |= 1u << g_id_sg[i];
        lane_seen |= 1u << g_id_lane[i];
    }
    if (sg_seen != 0xFFu || lane_seen != 0xFFFFu) {
        fprintf(stderr, "harness covered sub-groups %02x, lanes %04x\n", sg_seen, lane_seen);
        return 1;
    }
    return 0;
}

// One pass's raw words name the mismatching column.
static int cmp_words(const uint *got, const uint *want, size_t n, const char *what, uint cols) {
    for (size_t i = 0; i < n; i++) {
        if (got[i] != want[i]) {
            fprintf(stderr, "%s bit mismatch %zu: %08x vs %08x\n", what, i, got[i], want[i]);
            return (int)(i % cols);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    g_m = (argc > 1) ? (uint)atoi(argv[1]) : HOST_M_DEF;
    g_parts_on = (argc > 3 && strcmp(argv[3], "parts") == 0);
    K = (argc > 4) ? (uint)atoi(argv[4]) : K;
    N = (argc > 5) ? (uint)atoi(argv[5]) : N;
    FIRST = (argc > 6) ? (uint)atoi(argv[6]) : FIRST;
    g_rng = 0x9E3779B9u ^ (g_m * 2654435761u);
    g_picks = g_m * REPEAT;
    if (fill_ids(g_ids) != 0) {
        fprintf(stderr, "no id plan for %u picks\n", g_picks);
        return 2;
    }
    if (check_subgroup_ids() != 0) {
        return 5;
    }
    size_t w_sz = TRELLIS_HEAD + (size_t)E * (K >> 4u) * (N >> 4u) * TILE_BYTES;
    g_w = malloc(w_sz);
    memset(g_w, 0, TRELLIS_HEAD);
    *(uint *)(g_w + 8u) = TRELLIS_INPUT_SIDE;
    uint *wp = (uint *)(g_w + TRELLIS_HEAD);
    for (size_t i = 0; i < (w_sz - TRELLIS_HEAD) / 4u; i++) wp[i] = rng_u32();
    g_x = malloc((size_t)g_m * K * sizeof(float));
    for (size_t i = 0; i < (size_t)g_m * K; i++) g_x[i] = rng_f(0.45f);
    g_su = malloc((size_t)E * K * sizeof(float));
    g_sv = malloc((size_t)E * N * sizeof(float));
    for (size_t i = 0; i < (size_t)E * K; i++) g_su[i] = 0.8f + rng_f(0.25f);
    for (size_t i = 0; i < (size_t)E * N; i++) g_sv[i] = 0.8f + rng_f(0.25f);

    size_t part_n = (size_t)g_picks * STRIPES * N;
    size_t out_n = (size_t)g_picks * N;
    g_part = malloc(part_n * sizeof(float));
    g_out = malloc(out_n * sizeof(float));
    float *out_ref = malloc(out_n * sizeof(float));

    // Reference: the shipped one-row split and reduce over all picks.
    poison_f32(g_part, part_n);
    run_pass(call_split, g_picks * STRIPES);
    if (g_parts_on) g_part_split = snapshot_part(part_n);
    run_reduce();
    memcpy(out_ref, g_out, out_n * sizeof(float));

    // The fold: same inputs, one walk per expert.
    poison_f32(g_part, part_n);
    poison_f32(g_out, out_n);
    run_pass(call_fold, g_picks * STRIPES);
    if (g_parts_on) g_part_fold = snapshot_part(part_n);
    run_reduce();

    int bad = cmp_words((const uint *)g_out, (const uint *)out_ref, out_n, "out", N);
    if (bad) return 1;
    // The raw stripes too, so lane mapping cannot hide.
    if (g_parts_on) {
        bad = cmp_words((const uint *)g_part_fold, (const uint *)g_part_split,
                        part_n, "part", N);
        if (bad) return 6;
    }

    if (argc > 2 && strcmp(argv[2], "dump") == 0) {
        struct { const char *tag; const float *v; } passes[] = {
            {"split", out_ref}, {"fold", g_out},
        };
        struct { const char *tag; const float *v; } parts[] = {
            {"split", g_part_split}, {"fold", g_part_fold},
        };
        for (uint p = 0; p < 2u; p++) {
            printf("DUMP %s %u %u", passes[p].tag, g_m, STRIPES);
            const uint *bits = (const uint *)passes[p].v;
            for (size_t i = 0; i < out_n; i++) printf(" %08x", bits[i]);
            printf("\n");
        }
        if (g_parts_on) {
            for (uint p = 0; p < 2u; p++) {
                printf("PDUMP %s %u %u", parts[p].tag, g_m, STRIPES);
                const uint *bits = (const uint *)parts[p].v;
                for (size_t i = 0; i < part_n; i++) printf(" %08x", bits[i]);
                printf("\n");
            }
        }
    }
    printf("picked fold parity ok: m=%u stripes=%u picks=%u\n", g_m, STRIPES, g_picks);
    return 0;
}
"##;

/// Rewrites `(float2)(...)`-style casts into braced initialisers for the host.
fn rewrite_vec_ctors(src: &str, ty: &str) -> String {
    let pat = format!("({ty})(");
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while let Some(pos) = rest.find(&pat) {
        out.push_str(&rest[..pos]);
        out.push_str(&format!("({ty}){{"));
        let after = &rest[pos + pat.len()..];
        let mut depth = 1i32;
        let mut end = after.len();
        for (i, ch) in after.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        end = i;
                        break;
                    }
                }
                _ => {}
            }
        }
        out.push_str(&after[..end]);
        out.push('}');
        rest = if end < after.len() {
            &after[end + 1..]
        } else {
            ""
        };
    }
    out.push_str(rest);
    out
}

/// One host program: defines, shim, kernels, driver.
fn host_program(stripes: usize, narrow: u32) -> String {
    let prep = |src: &str| -> String {
        let s = src
            .replace("local float sm[128];", "static float sm[128];")
            .replace(
                "local uint tl[TRELLIS_PICKED_BM];",
                "static uint tl[TRELLIS_PICKED_BM];",
            )
            .replace(
                "local float xsm[TRELLIS_PICKED_BM][128];",
                "static float xsm[TRELLIS_PICKED_BM][128];",
            )
            .replace("#pragma OPENCL", "// #pragma OPENCL");
        let s = rewrite_vec_ctors(&s, "float2");
        let s = rewrite_vec_ctors(&s, "uint2");
        rewrite_vec_ctors(&s, "uint8")
    };
    format!(
        "{}\n#define TRELLIS_PICKED_STRIPES {stripes}\n#define HOST_M_DEF 4u\n\
         #define HOST_K_DEF 2560u\n#define HOST_N_DEF 640u\n#define HOST_E_DEF {HOST_EXPERTS}u\n\
         #define HOST_FIRST_DEF 0u\n#define HOST_SPLIT intel_trellis_picked_s{stripes}\n\
         #define HOST_RED intel_trellis_picked_s{stripes}_red\n\
         #define HOST_FOLD intel_trellis_picked_fold_self_b{FOLD_BM}_s{stripes}\n\
         {HOST_SHIM}\n{common}\n{picked}\n{fold}\n{HOST_DRIVER}\n",
        fold_defines(stripes, narrow),
        common = prep(COMMON),
        picked = prep(PICKED),
        fold = prep(crate::PICKED_FOLD),
    )
}

/// Hash of one host program, for the build cache.
fn src_tag(src: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    src.hash(&mut h);
    h.finish()
}

/// One host-C parity configuration: shape, pick count and decode variant.
#[derive(Clone, Copy)]
pub(super) struct Cfg {
    pub(super) name: &'static str,
    pub(super) stripes: usize,
    pub(super) m: usize,
    pub(super) k: usize,
    pub(super) n: usize,
    pub(super) first: u32,
    pub(super) narrow: u32,
}

impl Cfg {
    /// Shape and first expert as program arguments.
    fn shape_args(&self) -> [String; 3] {
        [self.k, self.n, self.first as usize].map(|v| v.to_string())
    }
}

/// Builds each distinct program of `cfgs` once, in parallel.
pub(super) fn build_all(dir: &Path, cfgs: &[Cfg]) {
    let mut seen = std::collections::HashSet::new();
    let unique: Vec<&Cfg> = cfgs
        .iter()
        .filter(|c| seen.insert((c.stripes, c.narrow)))
        .collect();
    std::thread::scope(|s| {
        for cfg in unique {
            s.spawn(move || build_cfg(dir, cfg));
        }
    });
}

/// Write and build one host program, cached by hash.
pub(super) fn build_cfg(dir: &Path, cfg: &Cfg) -> PathBuf {
    let src = host_program(cfg.stripes, cfg.narrow);
    let tag = format!("s{}-n{}-{:016x}", cfg.stripes, cfg.narrow, src_tag(&src));
    let bin_path = dir.join(&tag);
    if bin_path.exists() {
        return bin_path;
    }
    fs::write(dir.join(format!("{tag}.c")), src).expect("write host c");
    let tmp = dir.join(format!("{tag}.building"));
    let mut cc = Command::new("clang");
    cc.args(["-O2", "-ffp-contract=off"]);
    // AArch64 rounds each half op already and rejects this flag.
    if cfg!(target_arch = "x86_64") {
        cc.arg("-fexcess-precision=16");
    }
    let built = cc
        .args([
            "-Wno-unused-function",
            "-Wno-unused-variable",
            "-Wno-unused-parameter",
        ])
        .arg(dir.join(format!("{tag}.c")))
        .args(["-lm", "-o", tmp.to_str().expect("tmp bin")])
        .output()
        .expect("clang compile");
    assert!(
        built.status.success(),
        "{}: {}{}",
        cfg.name,
        String::from_utf8_lossy(&built.stdout),
        String::from_utf8_lossy(&built.stderr)
    );
    fs::rename(&tmp, &bin_path).expect("publish the parity binary");
    bin_path
}

/// Runs one built program at `m` rows, echoes output.
pub(super) fn run_cfg(dir: &Path, cfg: &Cfg) {
    let bin = build_cfg(dir, cfg);
    let run = Command::new(&bin)
        .arg(cfg.m.to_string())
        .args(["run", "parts"])
        .args(cfg.shape_args())
        .output()
        .expect("run the parity walk");
    assert!(
        run.status.success(),
        "{} exited {:?}:\n{}{}",
        cfg.name,
        run.status.code(),
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    eprint!("{}", String::from_utf8_lossy(&run.stdout));
}

/// Every dump one built program prints at `m` rows.
pub(super) fn run_cfg_dump(dir: &Path, cfg: &Cfg, m: usize) -> Vec<(String, String)> {
    let bin = build_cfg(dir, cfg);
    let run = Command::new(&bin)
        .args([m.to_string(), "dump".into(), "parts".into()])
        .args(cfg.shape_args())
        .output()
        .expect("run the dump walk");
    assert!(
        run.status.success(),
        "{} (m={m}) exited {:?}:\n{}{}",
        cfg.name,
        run.status.code(),
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    String::from_utf8_lossy(&run.stdout)
        .lines()
        .filter_map(|l| {
            let (suffix, body) = match l.strip_prefix("DUMP ") {
                Some(body) => ("", body),
                None => match l.strip_prefix("PDUMP ") {
                    Some(body) => ("_part", body),
                    None => return None,
                },
            };
            let mut it = body.split_whitespace();
            let pass = format!("{}{}", it.next()?, suffix);
            let _ = it.next();
            let _ = it.next();
            Some((pass, it.collect::<Vec<_>>().join(" ")))
        })
        .collect()
}

/// The scratch directory the host parity programs are built in.
pub(super) fn host_dir() -> PathBuf {
    let dir = PathBuf::from("/tmp")
        .join(format!("tessera-picked-fold-cpu-{}", std::process::id()))
        .join("bin");
    fs::create_dir_all(&dir).expect("host build dir");
    dir
}

/// Gate availability: the CPU walk needs `clang`.
pub(super) fn clang_ready(tag: &str) -> bool {
    if Command::new("clang").arg("--version").output().is_err() {
        eprintln!("clang unavailable, skipping {tag}");
        return false;
    }
    true
}
