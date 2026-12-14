//! The host shim and driver for the V2 kernels.

pub(crate) const FIBER_SHIM: &str = r#"#define _XOPEN_SOURCE 700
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
typedef float float2 __attribute__((ext_vector_type(2)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef uint uint8 __attribute__((ext_vector_type(8)));
typedef uchar uchar8 __attribute__((ext_vector_type(8)));
typedef ushort ushort8 __attribute__((ext_vector_type(8)));
typedef half half8 __attribute__((ext_vector_type(8)));
typedef uint uint2 __attribute__((ext_vector_type(2)));
typedef uint uint4 __attribute__((ext_vector_type(4)));
typedef short short4 __attribute__((ext_vector_type(4)));
typedef ushort ushort2 __attribute__((ext_vector_type(2)));
typedef ushort ushort4 __attribute__((ext_vector_type(4)));
typedef half half4 __attribute__((ext_vector_type(4)));

#define global
#define local
#define constant static const
#define kernel
#define __attribute__(x)
#define CLK_LOCAL_MEM_FENCE 0

#define MAX_THREADS 256
#define MAX_SG 16
#define FIBER_STACK (64 * 1024)

enum { ST_RUN = 0, ST_WG = 1, ST_SG = 2, ST_DONE = 3, ST_PARK = 4 };

static ucontext_t g_ctx[MAX_THREADS];
static unsigned char g_stack[MAX_THREADS][FIBER_STACK];
static int g_st[MAX_THREADS];
static uint g_wg_threads;
static uint g_wg_gid;
static uint g_wg_pair;
static uint g_cur;
static uint g_wg_wait;
static uint g_sg_wait[MAX_SG];
static uint g_sg_u32[MAX_SG][16];
static float g_sg_f32[MAX_SG][16];

/* Switches use _setjmp and _longjmp: swapcontext makes a signal-mask
   syscall on each switch. ucontext only starts a new fiber. */
static jmp_buf g_sched_jb;
static jmp_buf g_jb[MAX_THREADS];
static int g_fresh[MAX_THREADS];

static void fiber_make(uint t, void (*fn)(void)) {
    getcontext(&g_ctx[t]);
    g_ctx[t].uc_stack.ss_sp = g_stack[t];
    g_ctx[t].uc_stack.ss_size = FIBER_STACK;
    g_ctx[t].uc_link = NULL;
    makecontext(&g_ctx[t], fn, 0);
    g_fresh[t] = 1;
}

/* Run fiber `t` until it yields or finishes. */
static void fiber_enter(uint t) {
    g_cur = t;
    if (_setjmp(g_sched_jb)) return;
    if (g_fresh[t]) {
        g_fresh[t] = 0;
        setcontext(&g_ctx[t]);
    }
    _longjmp(g_jb[t], 1);
}

static void fiber_yield(void) {
    if (!_setjmp(g_jb[g_cur])) _longjmp(g_sched_jb, 1);
}

static uint get_group_id(uint d) {
    return d == 0u ? g_wg_gid : (d == 1u ? g_wg_pair : 0u);
}
static uint get_local_id(uint d) { return d == 0u ? g_cur : 0u; }
static uint get_sub_group_id(void) { return g_cur >> 4u; }
static uint get_sub_group_local_id(void) { return g_cur & 15u; }

static void barrier(int flags) {
    (void)flags;
    g_st[g_cur] = ST_WG;
    g_wg_wait++;
    fiber_yield();
}

static void sg_sync(void) {
    uint sg = g_cur >> 4u;
    g_st[g_cur] = ST_SG;
    g_sg_wait[sg]++;
    fiber_yield();
}

/* True when one lane waits at the sync and none is still running. */
static int sg_ready(uint sg) {
    int waiting = 0;
    for (uint l = 0u; l < 16u; l++) {
        int st = g_st[sg * 16u + l];
        if (st == ST_RUN) return 0;
        if (st == ST_SG) waiting = 1;
    }
    return waiting;
}

static inline uint intel_sub_group_shuffle_down(uint cur, uint next, uint delta) {
    uint sg = g_cur >> 4u;
    uint lane = g_cur & 15u;
    g_sg_u32[sg][lane] = cur;
    sg_sync();
    uint res = (lane + delta < 16u) ? g_sg_u32[sg][lane + delta] : next;
    sg_sync();
    return res;
}

static inline uint sub_group_broadcast(uint v, uint idx) {
    uint sg = g_cur >> 4u;
    uint lane = g_cur & 15u;
    g_sg_u32[sg][lane] = v;
    sg_sync();
    uint res = g_sg_u32[sg][idx];
    sg_sync();
    return res;
}

static inline float sub_group_reduce_add(float v) {
    uint sg = g_cur >> 4u;
    uint lane = g_cur & 15u;
    g_sg_f32[sg][lane] = v;
    sg_sync();
    float s[16];
    for (int i = 0; i < 16; i++) s[i] = g_sg_f32[sg][i];
    for (int step = 8; step >= 1; step >>= 1) {
        for (int i = 0; i < step; i++) s[i] = s[i] + s[i + step];
    }
    sg_sync();
    return s[0];
}

static inline uint as_uint(float f) { uint u; memcpy(&u, &f, 4); return u; }
static inline float as_float(uint u) { float f; memcpy(&f, &u, 4); return f; }
static inline half as_half(ushort u) { half h; memcpy(&h, &u, 2); return h; }
static inline half4 as_half4(ushort4 u) { half4 h; memcpy(&h, &u, 8); return h; }
static inline ushort4 as_ushort4_s4(short4 s) { ushort4 u; memcpy(&u, &s, 8); return u; }
static inline ushort4 as_ushort4_h4(half4 h) { ushort4 u; memcpy(&u, &h, 8); return u; }
#define as_ushort4(x) _Generic((x), short4: as_ushort4_s4, half4: as_ushort4_h4)(x)

static inline half4 convert_half4(ushort4 u) {
    return (half4){(half)u.x, (half)u.y, (half)u.z, (half)u.w};
}
static inline float4 convert_float4(half4 h) {
    return (float4){(float)h.x, (float)h.y, (float)h.z, (float)h.w};
}
static inline ushort4 select_u4(ushort4 a, ushort4 b, ushort4 c) {
    ushort4 r;
    for (int i = 0; i < 4; i++) r[i] = (c[i] & 0x8000u) ? b[i] : a[i];
    return r;
}
#define select(a, b, c) select_u4((a), (b), (c))
static inline uint min_u32(uint a, uint b) { return a < b ? a : b; }
#define min(a, b) min_u32((a), (b))
#define fma(a, b, c) fmaf((a), (b), (c))

static inline uint2 vload2_u(size_t o, const uint *p) {
    return (uint2){p[o * 2], p[o * 2 + 1]};
}
static inline ushort2 vload2_us(size_t o, const ushort *p) {
    return (ushort2){p[o * 2], p[o * 2 + 1]};
}
static inline float2 vload2_f(size_t o, const float *p) {
    return (float2){p[o * 2], p[o * 2 + 1]};
}
#define vload2(o, p) _Generic((p), \
    const uint *: vload2_u, uint *: vload2_u, \
    const ushort *: vload2_us, ushort *: vload2_us, \
    const float *: vload2_f, float *: vload2_f)((o), (p))

static inline uint4 vload4_u(size_t o, const uint *p) {
    return (uint4){p[o * 4], p[o * 4 + 1], p[o * 4 + 2], p[o * 4 + 3]};
}
static inline ushort4 vload4_us(size_t o, const ushort *p) {
    return (ushort4){p[o * 4], p[o * 4 + 1], p[o * 4 + 2], p[o * 4 + 3]};
}
static inline float4 vload4_f(size_t o, const float *p) {
    return (float4){p[o * 4], p[o * 4 + 1], p[o * 4 + 2], p[o * 4 + 3]};
}
#define vload4(o, p) _Generic((p), \
    const uint *: vload4_u, uint *: vload4_u, \
    const ushort *: vload4_us, ushort *: vload4_us, \
    const float *: vload4_f, float *: vload4_f)((o), (p))

static inline float8 vload8(size_t o, const float *p) {
    float8 r;
    for (int i = 0; i < 8; i++) r[i] = p[o * 8 + i];
    return r;
}

static inline void vstore4_us(ushort4 v, size_t o, ushort *p) {
    for (int i = 0; i < 4; i++) p[o * 4 + i] = v[i];
}
static inline void vstore4_f(float4 v, size_t o, float *p) {
    for (int i = 0; i < 4; i++) p[o * 4 + i] = v[i];
}
#define vstore4(v, o, p) _Generic((p), ushort *: vstore4_us, float *: vstore4_f)((v), (o), (p))
"#;

/// Buffers and shape the launched kernels read.
pub(crate) const FIBER_GLOBALS: &str = r#"static const void *g_x;
static const uchar *g_w;
static const void *g_other;
static const uchar *g_bias;
static void *g_out;
static uint g_m, g_n, g_k, g_mode;

"#;

/// The dense entry stub and its grid loop.
pub(crate) const FIBER_RUNNER: &str = r#"static int g_use_m1;

static void fiber_entry(void) {
    if (g_use_m1) {
        v2_entry_m1((A_PTR)g_x, g_w, (OC_PTR)g_other, g_bias, (O_PTR)g_out, g_m, g_n, g_k, g_mode);
    } else {
        INTEL_GEMV_ENTRY((A_PTR)g_x, g_w, (OC_PTR)g_other, g_bias, (O_PTR)g_out, g_m, g_n, g_k, g_mode);
    }
    g_st[g_cur] = ST_DONE;
    _longjmp(g_sched_jb, 1);
}

static void run_grid(uint groups, uint threads) {
    g_wg_threads = threads;
    uint nsg = threads >> 4u;
    for (uint g = 0u; g < groups; g++) {
        g_wg_gid = g; g_wg_wait = 0u;
        for (uint s = 0u; s < nsg; s++) g_sg_wait[s] = 0u;
        for (uint t = 0u; t < threads; t++) {
            g_st[t] = ST_RUN;
            fiber_make(t, fiber_entry);
        }
        for (;;) {
            int progressed = 0; uint done = 0u;
            for (uint t = 0u; t < threads; t++) {
                if (g_st[t] == ST_DONE) { done++; continue; }
                if (g_st[t] == ST_RUN) { progressed = 1; fiber_enter(t); }
            }
            if (done == threads) break;
            for (uint s = 0u; s < nsg; s++) if (g_sg_wait[s] == 16u) {
                g_sg_wait[s] = 0u; progressed = 1;
                for (uint l = 0u; l < 16u; l++) if (g_st[s * 16u + l] == ST_SG) g_st[s * 16u + l] = ST_RUN;
            }
            if (g_wg_wait == threads) {
                g_wg_wait = 0u; progressed = 1;
                for (uint t = 0u; t < threads; t++) if (g_st[t] == ST_WG) g_st[t] = ST_RUN;
            }
            if (!progressed) { fprintf(stderr, "deadlock gid=%u\n", g); exit(3); }
        }
    }
}

"#;

/// The dice and the exact format decoders.
pub(crate) const FIBER_REFS: &str = r#"static uint64_t g_seed = 0x9e3779b97f4a7c15ULL;
static uint next_u32(void) {
    g_seed ^= g_seed << 13;
    g_seed ^= g_seed >> 7;
    g_seed ^= g_seed << 17;
    return (uint)(g_seed >> 32);
}

static double e4m3_ref(uchar b) {
    uint s = (b >> 7u) & 1u;
    uint e = (b >> 3u) & 0x0fu;
    uint m = b & 7u;
    if (e == 15u && m == 7u) return 0.0;
    double v = (e == 0u) ? ((double)m / 512.0) : ldexp(1.0 + (double)m / 8.0, (int)e - 7);
    return s ? -v : v;
}

static double e8m0_ref(uchar s) {
    uint bits = ((uint)s) << 23u;
    float f;
    memcpy(&f, &bits, 4);
    return (double)f;
}

static uint f32_bits(float f) { uint u; memcpy(&u, &f, 4); return u; }

"#;

/// The dense driver: each row alone, then in a batch.
pub(crate) const FIBER_MAIN: &str = r#"int main(int argc, char **argv) {
    if (argc < 6) return 2;
    uint m_max = (uint)atoi(argv[1]);
    uint n = (uint)atoi(argv[2]);
    uint k = (uint)atoi(argv[3]);
    uint groups = (uint)atoi(argv[4]);
    uint mode = (uint)atoi(argv[5]);
    uint ng = k >> 5u;
    size_t w_bytes = (size_t)n * ng * 33u;
    uchar *w = (uchar *)calloc(w_bytes, 1);
    for (size_t i = 0; i < w_bytes; i++) w[i] = (uchar)(next_u32() & 0xffu);
    for (uint c = 0u; c < n; c++) {
        for (uint g = 0u; g < ng; g++) {
            uchar *blk = w + ((size_t)c * ng + g) * 33u;
            blk[0] = (uchar)(117u + (next_u32() % 6u));
            if ((g & 3u) == 0u) {
                blk[1] = 0x00u; blk[2] = 0x80u; blk[3] = 0x01u; blk[4] = 0x07u;
                blk[5] = 0x81u; blk[6] = 0x87u; blk[7] = 0x7fu; blk[8] = 0xffu;
                blk[9] = 0x08u; blk[10] = 0x7eu; blk[11] = 0xfeu;
            }
        }
    }
    float *xf = (float *)calloc((size_t)m_max * k, sizeof(float));
    ushort *xb = (ushort *)calloc((size_t)m_max * k, sizeof(ushort));
    for (size_t i = 0; i < (size_t)m_max * k; i++) {
        float v = ((float)((int)(next_u32() % 255u) - 127)) * 0.015625f;
        ushort bf = f2bf(v);
        xb[i] = bf;
#ifdef X_BF16
        xf[i] = bf2f(bf);
#else
        xf[i] = v;
#endif
    }
    float *of = (float *)calloc((size_t)m_max * n, sizeof(float));
    ushort *ob = (ushort *)calloc((size_t)m_max * n, sizeof(ushort));
    float *bf = (float *)calloc(n, sizeof(float));
    for (size_t i = 0; i < (size_t)m_max * n; i++) {
        float v = ((float)((int)(next_u32() % 127u) - 63)) * 0.0625f;
        ob[i] = f2bf(v);
#ifdef Y_BF16
        of[i] = bf2f(ob[i]);
#else
        of[i] = v;
#endif
    }
    for (uint c = 0u; c < n; c++) {
        bf[c] = ((float)((int)(next_u32() % 63u) - 31)) * 0.03125f;
    }

#ifdef X_BF16
    g_x = xb;
#else
    g_x = xf;
#endif
    g_w = w;
    if ((mode & 15u) == 2u) {
        g_other = bf;
    } else {
#ifdef Y_BF16
        g_other = ob;
#else
        g_other = of;
#endif
    }
    g_bias = (const uchar *)bf;
    g_n = n;
    g_k = k;
    g_mode = mode;

    size_t out_elem =
#ifdef Y_BF16
        sizeof(ushort);
#else
        sizeof(float);
#endif
    unsigned char *out_ref1 = (unsigned char *)calloc((size_t)m_max * n, out_elem);
    unsigned char *out_cur = (unsigned char *)calloc((size_t)m_max * n, out_elem);

    // Run each row alone through the MAX_M=1 decode kernel for bit-exact baseline.
    g_use_m1 = 1;
    for (uint r = 0u; r < m_max; r++) {
#ifdef X_BF16
        g_x = xb + (size_t)r * k;
#else
        g_x = xf + (size_t)r * k;
#endif
        if ((mode & 15u) != 2u) {
#ifdef Y_BF16
            g_other = ob + (size_t)r * n;
#else
            g_other = of + (size_t)r * n;
#endif
        }
        g_out = out_ref1 + (size_t)r * n * out_elem;
        g_m = 1u;
        run_grid(groups, SG_THREADS);
    }

    // Restore row-0 pointers and test MAX_M=16 kernel at m = 1, 2, 4, 9, m_max.
    g_use_m1 = 0;
#ifdef X_BF16
    g_x = xb;
#else
    g_x = xf;
#endif
    if ((mode & 15u) != 2u) {
#ifdef Y_BF16
        g_other = ob;
#else
        g_other = of;
#endif
    }
    uint ms[5] = {1u, 2u, 4u, 9u, m_max};
    double max_err = 0.0;
    for (int mi = 0; mi < 5; mi++) {
        uint m = ms[mi];
        if (m > m_max) continue;
        memset(out_cur, 0, (size_t)m * n * out_elem);
        g_out = out_cur;
        g_m = m;
        run_grid(groups, SG_THREADS);
        // Bit-exact 0-ULP check for every row vs single-row m=1 baseline.
        for (uint r = 0u; r < m; r++) {
            for (uint c = 0u; c < n; c++) {
                size_t idx = (size_t)r * n + c;
#ifdef Y_BF16
                ushort a = ((ushort *)out_cur)[idx];
                ushort b = ((ushort *)out_ref1)[idx];
                if (a != b) {
                    fprintf(stderr, "ULP_MISMATCH m=%u r=%u c=%u got=%04x ref1=%04x\n",
                            m, r, c, a, b);
                    return 4;
                }
#else
                uint a = f32_bits(((float *)out_cur)[idx]);
                uint b = f32_bits(((float *)out_ref1)[idx]);
                if (a != b) {
                    fprintf(stderr, "ULP_MISMATCH m=%u r=%u c=%u got=%08x ref1=%08x\n",
                            m, r, c, a, b);
                    return 4;
                }
#endif
            }
        }
        if (m == m_max) {
            for (uint r = 0u; r < m; r++) {
                for (uint c = 0u; c < n; c++) {
                    double acc = 0.0;
                    for (uint g = 0u; g < ng; g++) {
                        const uchar *blk = w + ((size_t)c * ng + g) * 33u;
                        double sc = e8m0_ref(blk[0]);
                        double part = 0.0;
                        for (uint j = 0u; j < 32u; j++) {
                            part += e4m3_ref(blk[1u + j]) * (double)xf[(size_t)r * k + g * 32u + j];
                        }
                        acc += sc * part;
                    }
                    float want = (float)acc;
                    uint code = mode & 15u;
                    if (code != 0u) {
                        float o = (code == 2u) ? bf[c] : of[(size_t)r * n + c];
                        want = apply_epi(want, code, o);
                    }
#ifdef Y_BF16
                    float got = bf2f(((ushort *)out_cur)[(size_t)r * n + c]);
                    float want_q = bf2f(f2bf(want));
                    double err = fabs((double)got - (double)want_q);
#else
                    float got = ((float *)out_cur)[(size_t)r * n + c];
                    double err = fabs((double)got - (double)want);
#endif
                    if (err > max_err) max_err = err;
                }
            }
        }
    }
    printf("PASS max_err=%.6e\n", max_err);
    return (max_err <= 1e-3) ? 0 : 5;
}
"#;

/// Block collectives and wide loads for the dots file.
pub(crate) const DOTS_BUILTINS: &str = r#"
static inline ushort8 vload8_us(size_t o, const ushort *p) {
    ushort8 r;
    for (int i = 0; i < 8; i++) r[i] = p[o * 8 + i];
    return r;
}
static inline float8 vload8_f8(size_t o, const float *p) {
    float8 r;
    for (int i = 0; i < 8; i++) r[i] = p[o * 8 + i];
    return r;
}
#undef vload8
#define vload8(o, p) _Generic((p), \
    const ushort *: vload8_us, ushort *: vload8_us, \
    const float *: vload8_f8, float *: vload8_f8)((o), (p))

static inline uint4 blk_read4_at(const uint *p, uint lane) {
    return (uint4){p[lane * 4u], p[lane * 4u + 1u], p[lane * 4u + 2u], p[lane * 4u + 3u]};
}
static inline uint8 blk_read8_at(const uint *p, uint lane) {
    uint8 r;
    for (uint i = 0u; i < 8u; i++) r[i] = p[lane * 8u + i];
    return r;
}
static inline void blk_write4_at(uint *p, uint4 v, uint lane) {
    for (uint i = 0u; i < 4u; i++) p[lane * 4u + i] = v[i];
}
static inline void blk_write8_at(uint *p, uint8 v, uint lane) {
    for (uint i = 0u; i < 8u; i++) p[lane * 8u + i] = v[i];
}

#define intel_sub_group_block_read4(p) blk_read4_at((p), g_cur & 15u)
#define intel_sub_group_block_read8(p) blk_read8_at((p), g_cur & 15u)
#define intel_sub_group_block_write4(p, v) blk_write4_at((p), (v), g_cur & 15u)
#define intel_sub_group_block_write8(p, v) blk_write8_at((p), (v), g_cur & 15u)
#define sub_group_barrier(f) sg_sync()
"#;

/// Ring queue of ready fibers.
pub(crate) const FIBER_QUEUE: &str = r#"
static uint g_q[MAX_THREADS * 2];
static uint g_qh, g_qt;

static void q_push(uint t) { g_q[g_qt++ % (MAX_THREADS * 2u)] = t; }
static uint q_pop(void) { return g_q[g_qh++ % (MAX_THREADS * 2u)]; }
static int q_empty(void) { return g_qh == g_qt; }
"#;

/// Entry stubs: the picked call takes six trailing pick arguments.
pub(crate) const PICKED_ENTRY: &str = r#"
static const uint *g_ids;
static uint g_count, g_stride, g_offset, g_repeat, g_first;
static int g_use_picked;

static void fiber_body(void) {
    if (g_use_picked) {
        intel_picked_mxfp8_entry((A_PTR)g_x, g_w, (OC_PTR)g_other, g_bias, (O_PTR)g_out,
                                 g_m, g_n, g_k, g_mode, g_ids, g_count, g_stride, g_offset,
                                 g_repeat, g_first);
    } else {
        intel_picked_mxfp8_dense((A_PTR)g_x, g_w, (OC_PTR)g_other, g_bias, (O_PTR)g_out,
                                 1u, g_n, g_k, 0u);
    }
}
"#;

/// Output element type and bit dump for one build.
pub(crate) fn elem_typedef(y_bf16: bool) -> &'static str {
    if y_bf16 {
        r#"
typedef ushort elem_t;
static const char *elem_hex(elem_t v) {
    static char buf[8];
    snprintf(buf, sizeof buf, "%04x", (unsigned)v);
    return buf;
}
"#
    } else {
        r#"
typedef float elem_t;
static const char *elem_hex(elem_t v) {
    static char buf[12];
    uint bits;
    memcpy(&bits, &v, 4);
    snprintf(buf, sizeof buf, "%08x", bits);
    return buf;
}
"#
    }
}
