//! WG2 BM=128 Blackwell MXFP8 MoE prefill helpers.

use crate::{Pick, is_k2_form, wide_k2_def};
use tessera_device::{Backend, needs};
use tessera_lower::{Load, Needs};

/// Shared helpers included by `moe_prefill.cu`.
pub(super) const COMMON_CUH: &str = include_str!("moe_prefill_common.cuh");

/// 512-thread WG2 BM=128 Blackwell MXFP8 prefill kernels.
pub(super) const WG2_CUH: &str = include_str!("moe_prefill_wg2.cuh");

/// M tile height for WG2 prefill MoE kernels.
pub(super) const PF_WG2_BM: usize = 128;

/// Thread count for WG2 BM=128 prefill MoE kernels.
pub(super) const PF_WG2_THREADS: usize = 512;

/// Static shared memory bytes for WG2 fc1 kernels.
pub(super) const PF_WG2_FC1_STATIC: usize = 128;

/// Static shared memory bytes for WG2 down kernels.
pub(super) const PF_WG2_DOWN_STATIC: usize = 1280;

// Mirrors `pf_fc1_wg2_smem` and `pf_down_wg2_smem` in `moe_prefill_wg2.cuh`.
const MX8_TILE_WORDS: usize = 272;
const WG2_STRIDE_WORDS: usize = (PF_WG2_BM / 8) * MX8_TILE_WORDS;
const WG2_FC1_BTAB_WORDS: usize = 2 * 2 * WG2_STRIDE_WORDS;
const WG2_DOWN_BTAB_WORDS: usize = 2 * WG2_STRIDE_WORDS;
const WG2_DOWN_EP_WORDS: usize = 2 * 64 * 132 + 2 * PF_WG2_BM;

/// Dynamic shared memory bytes for WG2 BM=128 kernels.
pub(super) fn wg2_dyn_smem(slot: usize, ww: usize) -> usize {
    let words = if slot < 3 {
        WG2_FC1_BTAB_WORDS + 2 * ww
    } else {
        (WG2_DOWN_BTAB_WORDS + 4 * ww).max(WG2_DOWN_EP_WORDS)
    };
    words * 4
}

/// Shared memory bytes for `pf_prep2`.
pub(super) fn prep_smem(mx8: bool, bm: usize) -> usize {
    let nt = bm / 8;
    bm * 4
        + if mx8 {
            2 * nt.min(2) * MX8_TILE_WORDS * 4 + 1024
        } else {
            2 * nt.min(4) * 512 * 4
        }
}

/// Shared memory bytes for a prefill MoE entry.
pub(super) fn pf_smem(slot: usize, mx8: bool, bm: usize, ww: usize) -> usize {
    if mx8 && bm == PF_WG2_BM {
        return wg2_dyn_smem(slot, ww);
    }
    let (nt, tile) = (bm / 8, if mx8 { MX8_TILE_WORDS } else { 512 });
    let wt_db = mx8 || nt <= 4 || (2 * nt * tile + 2 * ww) * 4 + 1024 <= 40960;
    let db = !(slot == 3 && mx8 && (2 * nt * tile + 2 * ww) * 4 > 32768) && wt_db;
    let k_bytes = (2 * nt * tile + (1 + usize::from(db)) * ww) * 4;
    if slot < 3 {
        k_bytes.max(nt * tile * 4 + 2 * (8 * (1 + usize::from(nt > 2))) * 132 * 4) + 64
    } else {
        k_bytes.max(bm.min(32) * 132 * 4 + 2 * bm * 4) + 96 + 2 * bm * 4
    }
}

/// Hardware requirements for 512-thread WG2 BM=128 kernels.
pub(super) fn pf_wg2_needs(static_bytes: usize, dyn_bytes: usize) -> Needs {
    Needs {
        mxfp8_tile: true,
        fp16_tile: true,
        dynamic_shared: dyn_bytes,
        ..needs(Backend::Cuda, static_bytes, PF_WG2_THREADS)
    }
}

/// Builds a prefill MoE `Load` estimate.
pub(super) fn pf_load(
    reads: Vec<f64>,
    written: f64,
    [threads, group, trips, group_bytes, flops]: [usize; 5],
    fp8_cost: bool,
) -> Option<Load> {
    let mut load = Load {
        reads,
        written,
        threads,
        group,
        trips: trips as f64,
        flight: 1024.0,
        group_bytes: group_bytes as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    if fp8_cost {
        load.trip.fp8_flops = flops as f64;
    } else {
        load.trip.bf16_flops = flops as f64;
    }
    Some(load)
}

/// Whether all `(k2, book)` pairs support MXFP8 prefill.
pub(super) fn pf_mx8_codes(codes: &[(u32, u32)], f16: bool) -> bool {
    codes.iter().all(|&(k2, b)| {
        !is_k2_form(k2, b)
            || (f16
                && ((b == 3 && matches!(k2, 3 | 4 | 5 | 6 | 8 | 9))
                    || (b == 5 && matches!(k2, 4 | 6 | 8 | 10 | 12))))
    })
}

/// Hand entries by code. `two` rows add f16 names.
macro_rules! pf_fast {
    ($m:ident; $(($book:literal, $k2:literal, $tag:literal, $ww:literal)),*) => {
        [$((($book, $k2), pf_fast!(@row $m $tag), $ww)),*]
    };
    (@row $m:ident $tag:literal) => {
        [
            pf_fast!(@$m "pf_fc1_", $tag),
            pf_fast!(@$m "pf_fc1f1_", $tag),
            pf_fast!(@$m "pf_fc1f2_", $tag),
            pf_fast!(@$m "pf_dn1_", $tag),
            pf_fast!(@$m "pf_dn2_", $tag),
        ]
    };
    (@two $pre:literal, $tag:literal) => {
        [concat!($pre, $tag), concat!($pre, $tag, "_f16")]
    };
    (@one $pre:literal, $tag:literal) => {
        concat!($pre, $tag)
    };
}

type PfFast<T> = ((u32, u32), [T; 5], usize);

pub(super) const PF_FAST: [PfFast<[&str; 2]>; 14] = pf_fast![two;
    (0, 4, "k2_mcg", 1024),
    (0, 6, "k3_mcg", 1536),
    (0, 8, "k4_mcg", 2048),
    (1, 4, "k2_mul1", 1024),
    (1, 6, "k3_mul1", 1536),
    (1, 8, "k4_mul1", 2048),
    (2, 6, "k3", 1536),
    (2, 8, "k4", 2048),
    (4, 4, "k2_pmul1x", 1024),
    (4, 6, "k3_pmul1x", 1536),
    (4, 8, "k4_pmul1x", 2048),
    (6, 3, "k0p75_q7x", 384),
    (6, 4, "k1_q7x", 512),
    (6, 5, "k1p25_q7x", 640)
];

/// MX8-only hand entries for half-bit forms.
const PF_MX8: [PfFast<&str>; 14] = pf_fast![one;
    (3, 3, "k1p5_pmul1xf", 768),
    (3, 4, "k2_pmul1xf", 1024),
    (3, 5, "k2p5_pmul1xf", 1280),
    (3, 6, "k3_pmul1xf", 1536),
    (3, 8, "k4_pmul1xf", 2048),
    (3, 9, "k4p5_pmul1xf", 2304),
    (5, 4, "k2_mul1f", 1024),
    (5, 6, "k3_mul1f", 1536),
    (5, 8, "k4_mul1f", 2048),
    (5, 10, "k5_mul1f", 2560),
    (5, 12, "k6_mul1f", 3072),
    (6, 3, "k0p75_q7x", 0),
    (6, 4, "k1_q7x", 0),
    (6, 5, "k1p25_q7x", 0)
];

/// Fallback entries with the one book each runs.
const PF_FALLBACK: [(u32, [[&str; 2]; 5]); 4] = [
    (0, pf_fast!(@row two "gen")),
    (2, pf_fast!(@row two "pmcgx")),
    (1, pf_fast!(@row two "mul1")),
    (6, pf_fast!(@row two "q7x")),
];
const PF_K2: [[&str; 5]; 4] = [
    pf_fast!(@row one "k2"),
    pf_fast!(@row one "k4p5"),
    pf_fast!(@row one "k5"),
    pf_fast!(@row one "k6"),
];

/// Entry `slot` (fc1, fc1f1, fc1f2, dn1, dn2) for `codes`.
pub(crate) fn pf_pick(
    slot: usize,
    codes: &[(u32, u32)],
    mx8: bool,
    bm: usize,
    q7x_smem: bool,
) -> Pick {
    let pick = |pair: [&'static str; 2]| pair[usize::from(!mx8)];
    let (k2, book) = codes[0];
    let uniform = codes.iter().all(|&c| c == (k2, book));
    if !pf_mx8_codes(codes, mx8) {
        let wide = wide_k2_def(codes);
        let ww = if k2 != 0 && uniform {
            (if book == 6 { 128 } else { 256 }) * k2 as usize
        } else {
            wide.map_or(2048, |w| w.2)
        };
        let entry = PF_K2[wide.map_or(0, |w| w.1 + 1)][slot];
        return Pick::k2_gen(entry, pf_smem(slot, false, bm, ww));
    }
    let (two, one) = (PF_FAST.iter(), PF_MX8.iter());
    let two = two.map(|f| (f.0, pick(f.1[slot]), f.2));
    let fast = two
        .chain(one.map(|f| (f.0, f.1[slot], f.2)))
        .find(|f| f.0 == (book, k2));
    if uniform && let Some((_, entry, ww)) = fast {
        let ww = if mx8 && book == 6 && !q7x_smem { 0 } else { ww };
        return Pick::new(entry, pf_smem(slot, mx8, bm, ww), book, Some(k2));
    }
    let one_book = |f: &(u32, _)| codes.iter().all(|&(_, b)| b == f.0);
    let pm = PF_FALLBACK[1..].iter().position(one_book);
    let (book, names) = PF_FALLBACK[pm.map_or(0, |i| i + 1)];
    Pick::new(pick(names[slot]), pf_smem(slot, mx8, bm, 2048), book, None)
}

/// Appends compile-time book/width pruning defines for `p`.
pub(crate) fn push_pf_prune(defs: &mut Vec<(&'static str, usize)>, p: Pick) {
    defs.push(("PF_ONLY_BOOK", p.book));
    if let Some(k2) = p.k2 {
        defs.push(("PF_ONLY_K2", k2));
        if p.book != 6 {
            defs.push(("PF_ONLY_K", k2 / 2));
        }
    }
}
