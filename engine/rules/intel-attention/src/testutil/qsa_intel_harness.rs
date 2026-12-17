//! CPU parity harness for Intel QSA score and select.

use std::path::Path;
use std::process::Command;

const SKIP: u32 = u32::MAX;

fn read_u32(path: &Path) -> Vec<u32> {
    let b = std::fs::read(path).unwrap();
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

fn read_f32(path: &Path) -> Vec<f32> {
    read_u32(path).into_iter().map(f32::from_bits).collect()
}

fn read_u16(path: &Path) -> Vec<u16> {
    let b = std::fs::read(path).unwrap();
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn read_floats(path: &Path, bf16: bool) -> Vec<f32> {
    if bf16 {
        read_u16(path)
            .into_iter()
            .map(|v| f32::from_bits(u32::from(v) << 16))
            .collect()
    } else {
        read_f32(path)
    }
}

/// One harness case described by the C meta line.
#[derive(Debug, Clone)]
pub struct Case {
    pub kind: String,
    pub tag: String,
    pub rows: usize,
    pub heads: usize,
    pub dim: usize,
    pub blocks: usize,
    pub compress: usize,
    pub topk: usize,
    pub picks: usize,
    pub qbf: bool,
    pub kbf: bool,
    pub cached: bool,
    pub paged: bool,
}

/// Totals from the parity run.
#[derive(Debug, Default)]
pub struct Totals {
    pub score_cases: usize,
    pub select_cases: usize,
    pub scores_compared: usize,
    pub score_bits_differ: usize,
    pub picks_compared: usize,
    pub picks_differ: usize,
}

fn parse_meta(path: &Path) -> Vec<Case> {
    let text = std::fs::read_to_string(path).unwrap();
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            if f[0] == "score" {
                Case {
                    kind: f[0].into(),
                    tag: f[1].into(),
                    rows: f[2].parse().unwrap(),
                    heads: f[3].parse().unwrap(),
                    dim: f[4].parse().unwrap(),
                    blocks: f[5].parse().unwrap(),
                    compress: f[6].parse().unwrap(),
                    topk: f[7].parse().unwrap(),
                    picks: f[8].parse().unwrap(),
                    qbf: f[9] == "1",
                    kbf: f[10] == "1",
                    cached: f[11] == "1",
                    paged: f[12] == "1",
                }
            } else {
                Case {
                    kind: f[0].into(),
                    tag: f[1].into(),
                    rows: f[2].parse().unwrap(),
                    heads: 1,
                    dim: 1,
                    blocks: f[3].parse().unwrap(),
                    compress: f[4].parse().unwrap(),
                    topk: f[5].parse().unwrap(),
                    picks: f[6].parse().unwrap(),
                    qbf: false,
                    kbf: false,
                    cached: false,
                    paged: false,
                }
            }
        })
        .collect()
}

fn complete_of(pos: u32, compress: usize, blocks: usize) -> usize {
    (((pos as usize) + 1) / compress).min(blocks)
}

fn generic_scores(
    c: &Case,
    q: &[f32],
    k: &[f32],
    slots: &[u32],
    pos: &[u32],
    table: &[u32],
) -> Vec<f32> {
    let blocks = c.blocks;
    let row_w = c.dim / c.compress;
    let ctx = blocks * c.compress;
    let pages = ctx.div_ceil(16);
    let mut out = vec![f32::NEG_INFINITY; c.rows * blocks];
    for r in 0..c.rows {
        let complete = complete_of(pos[r], c.compress, blocks);
        let slot = slots[r] as usize;
        for b in 0..complete {
            let base = if c.cached {
                let start = b * c.compress;
                let phys = if c.paged {
                    let page = (table[slot * pages + (start >> 4)] & 0x3fff_ffff) as usize;
                    (page << 4) | (start & 15)
                } else {
                    slot * ctx + start
                };
                phys * row_w
            } else {
                (slot * blocks + b) * c.dim
            };
            let mut sum = 0.0f32;
            for h in 0..c.heads {
                let qb = (r * c.heads + h) * c.dim;
                let mut dot = 0.0f32;
                for d in 0..c.dim {
                    dot += q[qb + d] * k[base + d];
                }
                if dot > 0.0f32 {
                    sum += dot;
                }
            }
            out[r * blocks + b] = sum;
        }
    }
    out
}

fn generic_picks(c: &Case, scores: &[f32], pos: &[u32]) -> Vec<u32> {
    let (blocks, topk, compress, picks) = (c.blocks, c.topk, c.compress, c.picks);
    let mut out = vec![SKIP; c.rows * picks];
    for r in 0..c.rows {
        let p = pos[r] as usize;
        let complete = (p + 1) / compress;
        if complete <= topk {
            for i in 0..picks {
                out[r * picks + i] = if i <= p { i as u32 } else { SKIP };
            }
            continue;
        }
        let mut fin: Vec<(f32, u32)> = Vec::new();
        for t in 0..blocks {
            let v = if t < complete {
                scores[r * blocks + t]
            } else {
                f32::NEG_INFINITY
            };
            if v > f32::NEG_INFINITY {
                fin.push((v, t as u32));
            }
        }
        fin.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        let mut top = vec![blocks as u32; topk];
        for (i, &(_, t)) in fin.iter().take(topk).enumerate() {
            top[i] = t;
        }
        let bt = topk * compress;
        let tail = (p + 1) % compress;
        for i in 0..picks {
            out[r * picks + i] = if i < bt {
                top[i / compress] * compress as u32 + (i % compress) as u32
            } else if i < bt + tail {
                (complete * compress + (i - bt)) as u32
            } else {
                SKIP
            };
        }
    }
    out
}

const HOST_C: &str = r#"
#define _GNU_SOURCE
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>

typedef uint8_t uchar;
typedef uint16_t ushort;
typedef uint32_t uint;
typedef uint64_t ulong;

typedef ushort ushort4 __attribute__((ext_vector_type(4)));
typedef ushort ushort8 __attribute__((ext_vector_type(8)));
typedef uint uint2 __attribute__((ext_vector_type(2)));
typedef uint uint4 __attribute__((ext_vector_type(4)));
typedef float float4 __attribute__((ext_vector_type(4)));
typedef short short8 __attribute__((ext_vector_type(8)));
typedef int int8 __attribute__((ext_vector_type(8)));
typedef uint uint8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));

static inline uint as_uint(float f) { uint u; memcpy(&u, &f, 4); return u; }
static inline float as_float(uint u) { float f; memcpy(&f, &u, 4); return f; }
static inline short as_short(ushort u) { short s; memcpy(&s, &u, 2); return s; }
static inline short8 as_short8(ushort8 u) { short8 r; memcpy(&r, &u, sizeof(r)); return r; }
static inline int8 as_int8(uint8 u) { int8 r; memcpy(&r, &u, sizeof(r)); return r; }
static inline uint atomic_inc(volatile uint *p) { uint o = *p; *p = o + 1u; return o; }
static inline uint atomic_add(volatile uint *p, uint v) { uint o = *p; *p = o + v; return o; }
static inline uint atomic_max(volatile uint *p, uint v) { uint o = *p; if (v > o) *p = v; return o; }
static inline float8 fmax_f8(float8 a, float8 b) {
    float8 r;
    for (int i = 0; i < 8; i++) r[i] = fmaxf(a[i], b[i]);
    return r;
}
#define fmax(a, b) _Generic((a), float8: fmax_f8, default: fmaxf)((a), (b))
#define min(a, b) ((a) < (b) ? (a) : (b))
#define max(a, b) ((a) > (b) ? (a) : (b))
#define global
#define local
#define kernel
#define intel_reqd_sub_group_size(n)
#define CLK_LOCAL_MEM_FENCE 0

static inline uint2 vload2_u(size_t off, const uint *p) {
    uint2 r; r.x = p[off * 2u]; r.y = p[off * 2u + 1u]; return r;
}
static inline float4 vload4_f(size_t off, const float *p) {
    float4 r;
    r.x = p[off * 4u + 0u]; r.y = p[off * 4u + 1u];
    r.z = p[off * 4u + 2u]; r.w = p[off * 4u + 3u];
    return r;
}
static inline ushort4 vload4_us(size_t off, const ushort *p) {
    ushort4 r;
    r.x = p[off * 4u + 0u]; r.y = p[off * 4u + 1u];
    r.z = p[off * 4u + 2u]; r.w = p[off * 4u + 3u];
    return r;
}
#define vload2(off, p) vload2_u((off), (p))
#define vload4(off, p) _Generic((p), \
    const ushort *: vload4_us, \
    ushort *: vload4_us, \
    default: vload4_f)((off), (p))

#define MAX_T 256
#define FIBER_STACK (64 * 1024)
static ucontext_t g_main_ctx;
static ucontext_t g_ctx[MAX_T];
static char g_stacks[MAX_T][FIBER_STACK];
static uint g_wg_size = 256;
static uint g_gid[3] = {0, 0, 0};
static uint g_tid = 0;
static int g_state[MAX_T];
static void (*g_fn)(void) = NULL;

static uint g_sg_u[16][16];
static float g_sg_f[16][16];
static short8 g_dpas_a[16][16];
static int8 g_dpas_b[16][16];

static inline uint get_local_id(uint d) { return d == 0u ? g_tid : 0u; }
static inline uint get_group_id(uint d) { return d < 3u ? g_gid[d] : 0u; }
static inline uint get_sub_group_id(void) { return g_tid >> 4u; }
static inline uint get_sub_group_local_id(void) { return g_tid & 15u; }
static inline uint get_sub_group_size(void) { return 16u; }

static void yield_sg(void) { g_state[g_tid] = 1; swapcontext(&g_ctx[g_tid], &g_main_ctx); }
static void barrier(int flags) { (void)flags; g_state[g_tid] = 2; swapcontext(&g_ctx[g_tid], &g_main_ctx); }

static uint sub_group_reduce_add_u(uint v) {
    uint sg = g_tid >> 4u, l = g_tid & 15u;
    g_sg_u[sg][l] = v;
    yield_sg();
    uint s = 0u;
    for (uint i = 0u; i < 16u; i++) s += g_sg_u[sg][i];
    yield_sg();
    return s;
}
static float sub_group_reduce_add_f(float v) {
    uint sg = g_tid >> 4u, l = g_tid & 15u;
    g_sg_f[sg][l] = v;
    yield_sg();
    float s = 0.0f;
    for (uint i = 0u; i < 16u; i++) s += g_sg_f[sg][i];
    yield_sg();
    return s;
}
#define sub_group_reduce_add(x) _Generic((x), float: sub_group_reduce_add_f, default: sub_group_reduce_add_u)(x)

static uint sub_group_reduce_max(uint v) {
    uint sg = g_tid >> 4u, l = g_tid & 15u;
    g_sg_u[sg][l] = v;
    yield_sg();
    uint m = 0u;
    for (uint i = 0u; i < 16u; i++) if (g_sg_u[sg][i] > m) m = g_sg_u[sg][i];
    yield_sg();
    return m;
}
static uint sub_group_scan_exclusive_add(uint v) {
    uint sg = g_tid >> 4u, l = g_tid & 15u;
    g_sg_u[sg][l] = v;
    yield_sg();
    uint s = 0u;
    for (uint i = 0u; i < l; i++) s += g_sg_u[sg][i];
    yield_sg();
    return s;
}
static uint sub_group_shuffle_xor(uint v, uint mask) {
    uint sg = g_tid >> 4u, l = g_tid & 15u;
    g_sg_u[sg][l] = v;
    yield_sg();
    uint r = g_sg_u[sg][l ^ mask];
    yield_sg();
    return r;
}
static uint8 intel_sub_group_block_read8(const uint *p) {
    uint l = g_tid & 15u;
    uint8 r;
    r[0] = p[0u * 16u + l]; r[1] = p[1u * 16u + l];
    r[2] = p[2u * 16u + l]; r[3] = p[3u * 16u + l];
    r[4] = p[4u * 16u + l]; r[5] = p[5u * 16u + l];
    r[6] = p[6u * 16u + l]; r[7] = p[7u * 16u + l];
    return r;
}
static ushort8 intel_sub_group_block_read_us8(const ushort *p) {
    uint l = g_tid & 15u;
    ushort8 r;
    r[0] = p[0u * 16u + l]; r[1] = p[1u * 16u + l];
    r[2] = p[2u * 16u + l]; r[3] = p[3u * 16u + l];
    r[4] = p[4u * 16u + l]; r[5] = p[5u * 16u + l];
    r[6] = p[6u * 16u + l]; r[7] = p[7u * 16u + l];
    return r;
}
static inline float bf16_f(ushort h) { return as_float((uint)h << 16u); }
static float8 intel_sub_group_bf16_bf16_matrix_mad_k16(short8 a, int8 b, float8 c) {
    uint sg = g_tid >> 4u, l = g_tid & 15u;
    g_dpas_a[sg][l] = a;
    g_dpas_b[sg][l] = b;
    yield_sg();
    float8 r = c;
    for (uint m = 0u; m < 8u; m++) {
        float acc = r[m];
        for (uint p = 0u; p < 8u; p++) {
            uint packed = (uint)g_dpas_b[sg][l][p];
            ushort b0 = (ushort)(packed & 0xffffu);
            ushort b1 = (ushort)(packed >> 16u);
            acc += bf16_f((ushort)g_dpas_a[sg][2u * p][m]) * bf16_f(b0);
            acc += bf16_f((ushort)g_dpas_a[sg][2u * p + 1u][m]) * bf16_f(b1);
        }
        r[m] = acc;
    }
    yield_sg();
    return r;
}

static void fiber_entry(void) {
    g_fn();
    g_state[g_tid] = 3;
    setcontext(&g_main_ctx);
}
static void run_wg(void (*fn)(void), uint wg_size, uint gx, uint gy, uint gz) {
    g_fn = fn; g_wg_size = wg_size;
    g_gid[0] = gx; g_gid[1] = gy; g_gid[2] = gz;
    for (uint t = 0u; t < wg_size; t++) {
        g_state[t] = 0;
        getcontext(&g_ctx[t]);
        g_ctx[t].uc_stack.ss_sp = g_stacks[t];
        g_ctx[t].uc_stack.ss_size = FIBER_STACK;
        g_ctx[t].uc_link = NULL;
        makecontext(&g_ctx[t], fiber_entry, 0);
    }
    for (;;) {
        int progressed = 0;
        for (uint sg = 0u; sg < wg_size / 16u; sg++) {
            for (;;) {
                int sg_ran = 0;
                for (uint l = 0u; l < 16u; l++) {
                    uint t = sg * 16u + l;
                    if (g_state[t] == 0) {
                        sg_ran = 1; progressed = 1;
                        g_tid = t;
                        swapcontext(&g_main_ctx, &g_ctx[t]);
                    }
                }
                int all_sg_wait = 1;
                for (uint l = 0u; l < 16u; l++) {
                    if (g_state[sg * 16u + l] != 1) { all_sg_wait = 0; break; }
                }
                if (all_sg_wait) {
                    for (uint l = 0u; l < 16u; l++) g_state[sg * 16u + l] = 0;
                    progressed = 1;
                    continue;
                }
                if (!sg_ran) break;
            }
        }
        int all_done = 1, all_wg_wait = 1;
        for (uint t = 0u; t < wg_size; t++) {
            if (g_state[t] != 3) all_done = 0;
            if (g_state[t] != 2) all_wg_wait = 0;
        }
        if (all_done) break;
        if (all_wg_wait) {
            for (uint t = 0u; t < wg_size; t++) g_state[t] = 0;
            continue;
        }
        if (!progressed) {
            fprintf(stderr, "DEADLOCK in WG (%u,%u,%u)\n", gx, gy, gz);
            exit(3);
        }
    }
}

#define QS_V2 1u
#ifdef XMX
#define QS_V2_XMX 1u
#else
#define QS_V2_XMX 0u
#endif
#include "qsa_intel_score.kernel"
#include "qsa_intel_select.kernel"

static struct {
    const uchar *q, *k;
    const uint *slots, *positions, *table;
    float *out;
    uint rows, queries, blocks, heads, dim, compress, block_topk;
    uint kept_param, page_shift, page_mask, flags;
} g_sc;

static void call_score_t(void) {
    qs_score_t(g_sc.q, g_sc.k, g_sc.slots, g_sc.positions, g_sc.table, g_sc.out,
        g_sc.rows, g_sc.queries, g_sc.blocks, g_sc.heads, g_sc.dim, g_sc.compress,
        g_sc.block_topk, g_sc.kept_param, g_sc.page_shift, g_sc.page_mask, g_sc.flags);
}
static void call_score_w(void) {
    qs_score_w(g_sc.q, g_sc.k, g_sc.slots, g_sc.positions, g_sc.table, g_sc.out,
        g_sc.rows, g_sc.queries, g_sc.blocks, g_sc.heads, g_sc.dim, g_sc.compress,
        g_sc.block_topk, g_sc.kept_param, g_sc.page_shift, g_sc.page_mask, g_sc.flags);
}

static struct {
    const float *scores;
    const uint *slots, *positions;
    uint *out;
    uint rows, queries, blocks, picks, block_topk, compress, ragged, cap;
} g_sel;

static void call_select(void) {
    if (g_sel.cap == 256u) {
        qs_select_256(g_sel.scores, g_sel.slots, g_sel.positions, g_sel.out,
            g_sel.rows, g_sel.queries, g_sel.blocks, g_sel.picks, g_sel.block_topk,
            g_sel.compress, g_sel.ragged);
    } else if (g_sel.cap == 512u) {
        qs_select_512(g_sel.scores, g_sel.slots, g_sel.positions, g_sel.out,
            g_sel.rows, g_sel.queries, g_sel.blocks, g_sel.picks, g_sel.block_topk,
            g_sel.compress, g_sel.ragged);
    } else if (g_sel.cap == 1024u) {
        qs_select_1024(g_sel.scores, g_sel.slots, g_sel.positions, g_sel.out,
            g_sel.rows, g_sel.queries, g_sel.blocks, g_sel.picks, g_sel.block_topk,
            g_sel.compress, g_sel.ragged);
    } else if (g_sel.cap == 2048u) {
        qs_select_2048(g_sel.scores, g_sel.slots, g_sel.positions, g_sel.out,
            g_sel.rows, g_sel.queries, g_sel.blocks, g_sel.picks, g_sel.block_topk,
            g_sel.compress, g_sel.ragged);
    } else {
        qs_select_4096(g_sel.scores, g_sel.slots, g_sel.positions, g_sel.out,
            g_sel.rows, g_sel.queries, g_sel.blocks, g_sel.picks, g_sel.block_topk,
            g_sel.compress, g_sel.ragged);
    }
}

static uint rng_state = 0x12345678u;
static uint xorshift32(void) {
    uint x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return rng_state = x;
}
static float rand_f(void) {
    return ((int)(xorshift32() & 0xffffu) - 32768) / 16384.0f;
}
static ushort f_to_bf16(float x) {
    uint u = as_uint(x);
    uint keep = (u & 0x7fffffffu) > 0x7f800000u
        ? (u | 0x00400000u)
        : (u + 0x7fffu + ((u >> 16u) & 1u));
    return (ushort)(keep >> 16u);
}

static void dump(const char *prefix, const char *tag, const char *suf,
                 const void *p, size_t n) {
    char path[1024];
    snprintf(path, sizeof(path), "%s_%s_%s", prefix, tag, suf);
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(2); }
    if (n > 0u) fwrite(p, 1u, n, f);
    fclose(f);
}

static void run_score_case(
    FILE *meta, const char *prefix, const char *tag,
    uint rows, uint heads, uint dim, uint blocks, uint compress, uint topk,
    uint q_bf16, uint k_bf16, uint has_cache, uint paged, uint wide, uint cap
) {
    uint seqs = 2u;
    uint ctx = blocks * compress;
    uint pages_per_slot = (ctx + 15u) / 16u;
    uint picks = topk * compress + compress - 1u;
    uint *slots = malloc(rows * 4u);
    uint *pos = malloc(rows * 4u);
    uint *table = malloc(seqs * pages_per_slot * 4u);
    for (uint s = 0; s < seqs; s++) {
        for (uint p = 0; p < pages_per_slot; p++) {
            table[s * pages_per_slot + p] =
                (seqs * pages_per_slot - 1u) - (s * pages_per_slot + p);
        }
    }
    for (uint r = 0; r < rows; r++) {
        slots[r] = (r % 3u == 0u) ? 1u : 0u;
        if (wide != 0u) {
            if (rows == 1u) {
                pos[r] = blocks * compress - 1u;
            } else if (r == 0u) {
                pos[r] = 2u * compress + 2u;
            } else if (r == 1u) {
                pos[r] = (topk + 1u) * compress + 2u;
            } else if (r == 2u) {
                pos[r] = topk * compress + 2u;
            } else {
                pos[r] = blocks * compress - 1u;
            }
        } else if (r < 6u) {
            pos[r] = r * compress + 1u;
        } else {
            uint span = blocks - topk - 1u;
            uint complete = topk + 1u + (r % span);
            pos[r] = complete * compress + 2u;
        }
    }
    size_t q_elems = (size_t)rows * heads * dim;
    size_t k_rows = paged ? ((size_t)pages_per_slot * 16u) : (size_t)ctx;
    size_t k_elems = has_cache
        ? ((size_t)seqs * k_rows * (dim / compress))
        : ((size_t)seqs * blocks * dim);
    uchar *q_buf = malloc(q_elems * (q_bf16 ? 2u : 4u));
    uchar *k_buf = malloc(k_elems * (k_bf16 ? 2u : 4u));
    rng_state = 0x9e3779b9u ^ (rows * 31u + dim * 13u + heads * 7u + q_bf16 * 3u + paged);
    for (size_t i = 0; i < q_elems; i++) {
        float v = rand_f();
        if (q_bf16) ((ushort *)q_buf)[i] = f_to_bf16(v);
        else ((float *)q_buf)[i] = v;
    }
    for (size_t i = 0; i < k_elems; i++) {
        float v = rand_f();
        if (k_bf16) ((ushort *)k_buf)[i] = f_to_bf16(v);
        else ((float *)k_buf)[i] = v;
    }
    float *out = malloc((size_t)rows * blocks * sizeof(float));
    for (size_t i = 0; i < (size_t)rows * blocks; i++) out[i] = -999.0f;

    g_sc.q = q_buf; g_sc.k = k_buf; g_sc.slots = slots; g_sc.positions = pos;
    g_sc.table = table; g_sc.out = out;
    g_sc.rows = rows; g_sc.queries = 1u; g_sc.blocks = blocks;
    g_sc.heads = heads; g_sc.dim = dim; g_sc.compress = compress;
    g_sc.block_topk = topk;
    uint cache_mode = paged ? 1u : 0u;
    g_sc.kept_param = paged ? pages_per_slot : ctx;
    g_sc.page_shift = paged ? 4u : 0u;
    g_sc.page_mask = paged ? 15u : 0u;
    g_sc.flags = cache_mode | (q_bf16 << 2u) | (k_bf16 << 3u) | (1u << 4u) | (has_cache << 5u);
    if (wide != 0u) {
        uint cols = (blocks + 255u) / 256u;
        for (uint gid = 0u; gid < rows * cols; gid++) run_wg(call_score_w, 256u, gid, 0u, 0u);
    } else {
        uint groups = ((rows + 31u) / 32u) * ((blocks + 63u) / 64u);
        for (uint gid = 0u; gid < groups; gid++) run_wg(call_score_t, 256u, gid, 0u, 0u);
    }

    uint *picked = malloc((size_t)rows * picks * sizeof(uint));
    memset(picked, 0xaa, (size_t)rows * picks * sizeof(uint));
    g_sel.scores = out; g_sel.slots = slots; g_sel.positions = pos; g_sel.out = picked;
    g_sel.rows = rows; g_sel.queries = 1u; g_sel.blocks = blocks;
    g_sel.picks = picks; g_sel.block_topk = topk; g_sel.compress = compress;
    g_sel.ragged = 1u; g_sel.cap = cap;
    for (uint r = 0u; r < rows; r++) run_wg(call_select, 256u, r, 0u, 0u);

    dump(prefix, tag, "q.bin", q_buf, q_elems * (q_bf16 ? 2u : 4u));
    dump(prefix, tag, "k.bin", k_buf, k_elems * (k_bf16 ? 2u : 4u));
    dump(prefix, tag, "slots.bin", slots, rows * 4u);
    dump(prefix, tag, "pos.bin", pos, rows * 4u);
    dump(prefix, tag, "table.bin", table, seqs * pages_per_slot * 4u);
    dump(prefix, tag, "scores.bin", out, (size_t)rows * blocks * sizeof(float));
    dump(prefix, tag, "out.bin", picked, (size_t)rows * picks * sizeof(uint));
    fprintf(meta, "score %s %u %u %u %u %u %u %u %u %u %u %u %u %u\n",
            tag, rows, heads, dim, blocks, compress, topk, picks,
            q_bf16, k_bf16, has_cache, paged, cap, seqs);
    free(slots); free(pos); free(table); free(q_buf); free(k_buf);
    free(out); free(picked);
}

static void run_select_cases(FILE *meta, const char *prefix) {
    struct { uint cap, blocks, topk, mode; } cases[] = {
        { 256u,  613u,  128u, 0u },
        { 256u,  613u,  128u, 1u },
        { 256u,  613u,  128u, 2u },
        { 256u,  613u,  128u, 3u },
        { 256u,  613u,  128u, 4u },
        { 256u,  613u,    1u, 0u },
        { 256u,  613u,  128u, 5u },
        { 256u,  613u,  128u, 6u },
        { 512u, 2051u,  512u, 0u },
        { 512u, 2051u,  512u, 1u },
        { 512u, 2051u,  512u, 5u },
        { 512u, 2051u,  512u, 6u },
        {2048u, 4111u, 1537u, 0u },
        {2048u, 4111u, 1537u, 2u },
        {2048u, 4111u, 1537u, 5u },
    };
    uint ncases = (uint)(sizeof(cases) / sizeof(cases[0]));
    uint rows = 2u;
    for (uint ci = 0u; ci < ncases; ci++) {
        uint cap = cases[ci].cap, blocks = cases[ci].blocks;
        uint topk = cases[ci].topk, mode = cases[ci].mode;
        uint compress = 4u;
        uint picks = topk * compress + compress - 1u;
        char tag[32];
        snprintf(tag, sizeof(tag), "sel%u", ci);
        float *scores = malloc((size_t)rows * blocks * sizeof(float));
        uint *slots = calloc(rows, sizeof(uint));
        uint *pos = malloc(rows * sizeof(uint));
        uint *out = malloc((size_t)rows * picks * sizeof(uint));
        memset(out, 0xaa, (size_t)rows * picks * sizeof(uint));
        rng_state = 0xdeadbeefu ^ (ci * 0x101u);
        for (uint r = 0u; r < rows; r++) {
            uint comp = (mode == 3u) ? (topk / 2u + r)
                      : (mode == 4u) ? 0u
                      : (blocks - 1u - r * 7u);
            pos[r] = comp * compress + 2u;
            for (uint b = 0u; b < blocks; b++) {
                float v = rand_f();
                if (mode == 1u) {
                    uint bucket = xorshift32() % 5u;
                    v = (bucket == 0u) ? 2.5f : (bucket <= 2u ? 1.0f : -0.5f);
                } else if (mode == 2u) {
                    uint k = xorshift32() % 11u;
                    if (k == 0u) v = NAN;
                    else if (k == 1u) v = -INFINITY;
                    else if (k == 2u) v = INFINITY;
                    else if (k == 3u) v = -0.0f;
                    else if (k == 4u) v = 0.0f;
                    else if (k == 5u) v = 1.25f;
                } else if (mode == 5u) {
                    uint bits = as_uint(1.0f) + (xorshift32() % 9u) - 4u;
                    v = as_float(bits);
                } else if (mode == 6u) {
                    v = 1.0f;
                }
                scores[(size_t)r * blocks + b] = v;
            }
        }
        g_sel.scores = scores; g_sel.slots = slots; g_sel.positions = pos; g_sel.out = out;
        g_sel.rows = rows; g_sel.queries = 1u; g_sel.blocks = blocks;
        g_sel.picks = picks; g_sel.block_topk = topk; g_sel.compress = compress;
        g_sel.ragged = 1u; g_sel.cap = cap;
        for (uint r = 0u; r < rows; r++) run_wg(call_select, 256u, r, 0u, 0u);
        dump(prefix, tag, "scores.bin", scores, (size_t)rows * blocks * sizeof(float));
        dump(prefix, tag, "slots.bin", slots, rows * 4u);
        dump(prefix, tag, "pos.bin", pos, rows * 4u);
        dump(prefix, tag, "out.bin", out, (size_t)rows * picks * sizeof(uint));
        fprintf(meta, "select %s %u %u %u %u %u %u\n",
                tag, rows, blocks, compress, topk, picks, cap);
        free(scores); free(slots); free(pos); free(out);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    const char *prefix = argv[1];
    char mp[1024];
    snprintf(mp, sizeof(mp), "%s_meta.txt", prefix);
    FILE *meta = fopen(mp, "w");
    if (!meta) { perror(mp); return 2; }
#ifdef XMX
    run_score_case(meta, prefix, "xmx_paged", 40, 4, 128, 613, 4, 512,
                   1, 1, 1, 1, 0, 512);
    run_score_case(meta, prefix, "xmx_dense", 35, 4, 128, 577, 4, 512,
                   1, 1, 1, 0, 0, 512);
#else
    run_score_case(meta, prefix, "sc_f32_paged", 40, 4, 128, 613, 4, 512,
                   0, 0, 1, 1, 0, 512);
    run_score_case(meta, prefix, "sc_bf16_dense", 33, 4, 128, 577, 4, 512,
                   1, 1, 1, 0, 0, 512);
    run_score_case(meta, prefix, "sc_mixed_dense", 33, 4, 128, 577, 4, 512,
                   1, 0, 1, 0, 0, 512);
    run_score_case(meta, prefix, "sc_nocache", 33, 4, 128, 577, 4, 512,
                   1, 0, 0, 0, 0, 512);
    run_score_case(meta, prefix, "wide_r1", 1, 4, 128, 613, 4, 512,
                   1, 1, 1, 1, 1, 512);
    run_score_case(meta, prefix, "wide_r4", 4, 4, 128, 613, 4, 512,
                   1, 1, 1, 1, 1, 512);
    run_select_cases(meta, prefix);
#endif
    fclose(meta);
    return 0;
}
"#;

fn adapt(src: &str) -> String {
    let mut s: String = src
        .lines()
        .map(|l| {
            let trimmed = l.trim();
            let before_bracket = trimmed.split('[').next().unwrap_or(trimmed);
            if trimmed.starts_with("local ")
                && (trimmed.ends_with(';') || trimmed.ends_with('\\'))
                && !before_bracket.contains('*')
            {
                l.replacen("local ", "static ", 1)
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    for ty in [
        "(float4)(",
        "(float8)(",
        "(short8)(",
        "(uint4)(",
        "(uint2)(",
    ] {
        let mut out = String::with_capacity(s.len());
        let mut rest = s.as_str();
        while let Some(pos) = rest.find(ty) {
            out.push_str(&rest[..pos + ty.len() - 1]);
            let after = &rest[pos + ty.len()..];
            let mut depth = 1usize;
            let mut end = 0usize;
            let mut has_comma = false;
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
                    ',' if depth == 1 => has_comma = true,
                    _ => {}
                }
            }
            if has_comma {
                out.push('{');
                out.push_str(&after[..end]);
                out.push('}');
            } else {
                out.push('(');
                out.push_str(&after[..end]);
                out.push(')');
            }
            rest = &after[end + 1..];
        }
        out.push_str(rest);
        s = out;
    }
    s
}

/// Runs both kernel builds on the CPU.
pub fn parity_suite() -> Totals {
    if Command::new("clang").arg("--version").output().is_err() {
        return Totals::default();
    }
    let dir = Path::new("/tmp").join(format!("tessera-qsa-intel-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let score_src = adapt(include_str!("../qsa_intel_score.kernel"));
    let select_src = adapt(include_str!("../qsa_intel_select.kernel"));
    std::fs::write(dir.join("qsa_intel_score.kernel"), score_src).unwrap();
    std::fs::write(dir.join("qsa_intel_select.kernel"), select_src).unwrap();
    let c_path = dir.join("harness.c");
    std::fs::write(&c_path, HOST_C).unwrap();

    let mut totals = Totals::default();
    for (name, extra) in [("run_xmx", Some("-DXMX")), ("run_scalar", None)] {
        let bin = dir.join(name);
        let mut cmd = Command::new("clang");
        cmd.args([
            "-O2",
            "-ffp-contract=off",
            "-Werror=unused-value",
            "-Wno-unused-function",
            "-Wno-unknown-pragmas",
            "-Wno-psabi",
        ]);
        if let Some(flag) = extra {
            cmd.arg(flag);
        }
        let out = cmd
            .arg("-I")
            .arg(&dir)
            .arg(&c_path)
            .arg("-lm")
            .arg("-o")
            .arg(&bin)
            .output()
            .expect("clang compile");
        assert!(
            out.status.success(),
            "clang {name} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let prefix = dir.join(name);
        let run = Command::new(&bin)
            .arg(&prefix)
            .output()
            .expect("run harness");
        assert!(
            run.status.success(),
            "{name} failed:\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let meta = dir.join(format!("{name}_meta.txt"));
        for c in parse_meta(&meta) {
            let path = |suf: &str| dir.join(format!("{name}_{}_{suf}", c.tag));
            let slots = read_u32(&path("slots.bin"));
            let pos = read_u32(&path("pos.bin"));
            let scores_c = read_f32(&path("scores.bin"));
            let out_c = read_u32(&path("out.bin"));
            if c.kind == "score" {
                let q = read_floats(&path("q.bin"), c.qbf);
                let k = read_floats(&path("k.bin"), c.kbf);
                let table = read_u32(&path("table.bin"));
                let scores_g = generic_scores(&c, &q, &k, &slots, &pos, &table);
                for (r, &p) in pos.iter().enumerate().take(c.rows) {
                    let complete = complete_of(p, c.compress, c.blocks);
                    if complete <= c.topk {
                        continue;
                    }
                    for b in 0..complete {
                        let i = r * c.blocks + b;
                        totals.scores_compared += 1;
                        if scores_c[i].to_bits() != scores_g[i].to_bits() {
                            totals.score_bits_differ += 1;
                        }
                    }
                }
                let picks_g = generic_picks(&c, &scores_g, &pos);
                totals.picks_compared += picks_g.len();
                for (i, (&g, &c2)) in picks_g.iter().zip(out_c.iter()).enumerate() {
                    if g != c2 {
                        totals.picks_differ += 1;
                        assert_eq!(
                            g, c2,
                            "{} {} pick[{i}] differs (score diffs={})",
                            name, c.tag, totals.score_bits_differ
                        );
                    }
                }
                totals.score_cases += 1;
            } else {
                let picks_g = generic_picks(&c, &scores_c, &pos);
                totals.picks_compared += picks_g.len();
                for (i, (&g, &c2)) in picks_g.iter().zip(out_c.iter()).enumerate() {
                    if g != c2 {
                        totals.picks_differ += 1;
                        assert_eq!(g, c2, "{} {} pick[{i}] differs", name, c.tag);
                    }
                }
                totals.select_cases += 1;
            }
        }
    }
    assert_eq!(totals.score_bits_differ, 0, "score bits differ: {totals:?}");
    let _ = std::fs::remove_dir_all(&dir);
    totals
}
