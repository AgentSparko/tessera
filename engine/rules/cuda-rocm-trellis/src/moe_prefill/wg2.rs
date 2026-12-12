//! WG2 BM=128 Blackwell MXFP8 MoE prefill helpers.

use super::super::is_k2_form;
use super::super::moe_split::wide_k2_def;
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

/// Hand entries by code: MX8, f16 names, weight words.
macro_rules! pf_fast {
    ($(($book:literal, $k2:literal, $tag:literal, $ww:literal)),*) => {
        [$((($book, $k2), pf_fast!(@row $tag), $ww)),*]
    };
    (@row $tag:literal) => {
        [
            pf_fast!(@two "pf_fc1_", $tag),
            pf_fast!(@two "pf_fc1f1_", $tag),
            pf_fast!(@two "pf_fc1f2_", $tag),
            pf_fast!(@two "pf_dn1_", $tag),
            pf_fast!(@two "pf_dn2_", $tag),
        ]
    };
    (@two $pre:literal, $tag:literal) => {
        [concat!($pre, $tag), concat!($pre, $tag, "_f16")]
    };
}

type PfFast = ((u32, u32), [[&'static str; 2]; 5], usize);

pub(super) const PF_FAST: [PfFast; 25] = pf_fast![
    (0, 4, "k2_mcg", 1024),
    (0, 6, "k3_mcg", 1536),
    (0, 8, "k4_mcg", 2048),
    (1, 4, "k2_mul1", 1024),
    (1, 6, "k3_mul1", 1536),
    (1, 8, "k4_mul1", 2048),
    (2, 6, "k3", 1536),
    (2, 8, "k4", 2048),
    (3, 3, "k1p5_pmul1xf", 768),
    (3, 4, "k2_pmul1xf", 1024),
    (3, 5, "k2p5_pmul1xf", 1280),
    (3, 6, "k3_pmul1xf", 1536),
    (3, 8, "k4_pmul1xf", 2048),
    (3, 9, "k4p5_pmul1xf", 2304),
    (4, 4, "k2_pmul1x", 1024),
    (4, 6, "k3_pmul1x", 1536),
    (4, 8, "k4_pmul1x", 2048),
    (5, 4, "k2_mul1f", 1024),
    (5, 6, "k3_mul1f", 1536),
    (5, 8, "k4_mul1f", 2048),
    (5, 10, "k5_mul1f", 2560),
    (5, 12, "k6_mul1f", 3072),
    (6, 3, "k0p75_q7x", 384),
    (6, 4, "k1_q7x", 512),
    (6, 5, "k1p25_q7x", 640)
];

const PF_FALLBACK: [[[&str; 2]; 5]; 4] = [
    pf_fast!(@row "gen"),
    pf_fast!(@row "pmcgx"),
    pf_fast!(@row "mul1"),
    pf_fast!(@row "q7x"),
];
const PF_K2: [[[&str; 2]; 5]; 4] = [
    pf_fast!(@row "k2"),
    pf_fast!(@row "k4p5"),
    pf_fast!(@row "k5"),
    pf_fast!(@row "k6"),
];

/// Entry `slot` (fc1, fc1f1, fc1f2, dn1, dn2) for `codes`.
pub(crate) fn pf_pick(
    slot: usize,
    codes: &[(u32, u32)],
    mx8: bool,
    bm: usize,
) -> (&'static str, bool, usize) {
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
        let names = PF_K2[wide.map_or(0, |w| w.1 + 1)];
        return (names[slot][0], true, pf_smem(slot, false, bm, ww));
    }
    if uniform && let Some((_, names, ww)) = PF_FAST.iter().find(|f| f.0 == (book, k2)) {
        return (pick(names[slot]), false, pf_smem(slot, mx8, bm, *ww));
    }
    let pm = if codes.iter().all(|&(_, b)| b == 2) {
        1
    } else if codes.iter().all(|&(_, b)| b == 6) {
        3
    } else {
        2 * usize::from(codes.iter().all(|&(_, b)| b == 1))
    };
    let e = pick(PF_FALLBACK[pm][slot]);
    (e, false, pf_smem(slot, mx8, bm, 2048))
}

/// Appends compile-time book/width pruning defines for `entry`.
pub(crate) fn push_pf_prune(defs: &mut Vec<(&'static str, usize)>, entry: &str) {
    let base = entry.strip_suffix("_f16").unwrap_or(entry);
    let fast = PF_FAST.iter().find(|f| f.1.iter().any(|n| n[0] == base));
    let (book, k2) = match fast {
        Some(&((book, k2), ..)) => (book as usize, Some(k2 as usize)),
        None if base.ends_with("_mul1") => (1, None),
        None if base.ends_with("_pmcgx") => (2, None),
        None if base.ends_with("_q7x") => (6, None),
        None => (0, None),
    };
    defs.push(("PF_ONLY_BOOK", book));
    if let Some(k2) = k2 {
        defs.push(("PF_ONLY_K2", k2));
        if book != 6 {
            defs.push(("PF_ONLY_K", k2 / 2));
        }
    }
}
