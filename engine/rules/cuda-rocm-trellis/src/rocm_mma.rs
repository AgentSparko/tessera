//! RDNA 3/3.5 ROCm trellis WMMA rule dispatch.

use crate::{
    BLOCK, Dense, PrepCfg, RocmSource, TrellisMma, match_trellis_site, plan_target,
    plan_trellis_pre, rocm_dense_pick, trellis_mma_epi_draft,
};
use tessera_device::{cuda_prefixed, rocm_rule};
use tessera_lower::{Draft, T, Tree};

const ROCM_TRELLIS: &str = include_str!("rocm_mma.cu");

/// The pmul1x-f16 book, which ROCm also decodes at odd widths.
const ROCM_PAIR_BOOK: u32 = 3;

/// Packed f16 dot helpers that trellis and MoE kernels share.
pub const DOT_CUH: (&str, &str) = ("dot.cuh", include_str!("dot.cuh"));
const TRELLIS_LOCAL: &[(&str, &str)] = &[DOT_CUH];

tessera_device::device_module!(pub rocm_trellis_source = Rocm("rocm_trellis.kernel", ROCM_TRELLIS, TRELLIS_LOCAL));

tessera_kernel_registry::knob_table! {
    kernel "rocm_trellis_mma";
    target_small = 80, knob 1..=1024;
    target_large = 96, knob 1..=1024;
    target_large = 64, chip "gfx1151";
    narrow_rows = 4, knob 1..=16;
    split_cap = 8, knob 1..=64;
    pre_t256_min_groups = 40, knob 1..=1024;
    pre_t256_min_groups = 1024, chip "gfx1151";
    pre_t256_tail_min = 192, knob 1..=256;
    pre_full_grid = 64, knob 1..=1024;
    pre_sk_mid_base = 32, knob 1..=1024;
    prep_geglu = 1, knob 0..=1;
    chain_geglu = 1, knob 0..=1;
    bf16_single_x = 1, knob 0..=1;
    waves_per_eu, knob 1..=16, unset;
    prep_waves_per_eu, knob 1..=16, unset;
    reduce_waves_per_eu, knob 1..=16, unset;
}

type Defs = [Option<(&'static str, usize)>; 7];

/// Phase, entry set and generic variant defines for one site.
fn trellis_slice(m: usize, k2: u32, book: u32, turned: bool, split: bool) -> Defs {
    let phase = if m >= 33 { 2 } else { 1 };
    let spec = match (phase, k2, book, turned) {
        (1, 8, 0..=2, true) => true,
        (1, 8, 0, false) | (1, 4 | 6, 1 | 2, true) | (1, _, ROCM_PAIR_BOOK, true) => m <= 16,
        (2, 8, 0, true) | (2, 4 | 6 | 8, 1 | 2, true) | (2, _, ROCM_PAIR_BOOK, true) => true,
        _ => false,
    };
    let (k2, book) = (k2 as usize, book as usize);
    let (set, generic) = if spec {
        ((book, k2), None)
    } else {
        (
            (99, 0),
            Some([k2, book, usize::from(turned), usize::from(split)]),
        )
    };
    [
        Some(("TRELLIS_PHASE", phase)),
        Some(("TRELLIS_BOOK", set.0)),
        Some(("TRELLIS_K2", set.1)),
        generic.map(|g| ("TRELLIS_GEN_K2", g[0])),
        generic.map(|g| ("TRELLIS_GEN_BOOK", g[1])),
        generic.map(|g| ("TRELLIS_GEN_TURNED", g[2])),
        generic.map(|g| ("TRELLIS_GEN_SPLIT", g[3])),
    ]
}

fn dtr_ks_for(tune: Tune<'_>, m: usize, n: usize, k: usize) -> usize {
    let (narrow_m, targets) = (
        tune.narrow_rows(),
        [tune.target_small(), tune.target_large()],
    );
    let ibs = k / BLOCK;
    if m > 16 || ibs <= 1 {
        return 1;
    }
    let cap = ibs.min(tune.split_cap());
    let raw = targets[usize::from(m > narrow_m)]
        .div_ceil(n / BLOCK)
        .clamp(1, cap);
    let hi = if m <= narrow_m { cap.min(raw * 2) } else { raw };
    (raw..=hi).find(|&ks| ibs.is_multiple_of(ks)).unwrap_or(raw)
}

fn eval_rocm_trellis(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let Some((d, epi)) = match_trellis_site(tree, at, rocm_dense_pick) else {
        return Dense::find_with(tree, at, BLOCK, true).and_then(|r| r.err().map(Err));
    };
    let (m, n, k, turned) = (d.m, d.n, d.k, d.turned());
    if m < 33
        && epi.mode != 0
        && (tessera_device::epilogue::rot_out(epi.mode)
            || tessera_device::epilogue::per_row_bias2(epi.mode))
    {
        return None;
    }
    let tune = Tune::at(&tree.knobs, plan_target(tree, m));
    let ks = dtr_ks_for(tune, m, n, k);
    let tail = [
        (m < 33 && epi.mode != 0).then_some(("DTR_EPI", (epi.mode & 15) as usize)),
        (m > 8 && m < 33 && d.x_bf16 && tune.bf16_single_x() != 0)
            .then_some(("DTR_SINGLE_X", 1usize)),
        tune.waves_per_eu().map(|v| ("ROCM_DTR_WAVES", v)),
        tune.prep_waves_per_eu().map(|v| ("ROCM_DTR_PREP_WAVES", v)),
        tune.reduce_waves_per_eu()
            .map(|v| ("ROCM_DTR_RED_WAVES", v)),
    ];
    let defs = trellis_slice(m, d.k2, d.book, turned, ks > 1)
        .into_iter()
        .chain(tail);
    let rocm = RocmSource(Some(cuda_prefixed(rocm_trellis_source(), defs.flatten())));
    if m >= 33 {
        let cfg = PrepCfg {
            mx8: false,
            a8: 0,
            rocm,
            prep_blk: tune.prep_waves_per_eu().map(|v| v as u32),
            red_blk: None,
        };
        return Some(plan_trellis_pre(tree, at, &d, epi, cfg));
    }
    let mma = TrellisMma {
        m,
        n,
        k,
        ks,
        tile: if m <= 16 { 16 } else { 32 },
        min_blocks: None,
        bits: d.k2,
        book: d.book,
        turned,
        x_bf16: d.x_bf16,
        epi: epi.mode,
        o_bf16: epi.o_bf16,
        y_bf16: if epi.mode == 0 { d.y_bf16 } else { epi.y_bf16 },
        rocm,
        form: d.form,
    };
    Some(Ok(vec![trellis_mma_epi_draft(&d, epi, mma)]))
}

rocm_rule!("rocm_trellis_mma", check = eval_rocm_trellis);
