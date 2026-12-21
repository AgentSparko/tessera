use super::TARGET_GROUPS;
use tessera_lower::module::Target;
pub use tessera_lower::plan_target;
use tessera_lower::{Knobs, Tree};

#[derive(Clone, Copy)]
enum DtrTuneInner<'a> {
    Mma(MmaTune<'a>),
    Turned(TurnedTune<'a>),
}

/// Dense trellis tuning knobs.
#[derive(Clone, Copy)]
pub struct DtrTune<'a>(DtrTuneInner<'a>);

/// Both dense knob tables and the `DtrTune` readers.
macro_rules! dtr_knobs {
    (@ret) => { usize };
    (@ret unset) => { Option<usize> };
    ($($name:ident $(= $default:expr)?, knob $range:expr $(, $unset:ident)?;)*
     $(@chip $($cname:ident = $cval:expr, chip $chip:literal;)*)?) => {
        tessera_lower::knob_table! {
            kernel "trellis_mma" as MmaTune;
            $($name $(= $default)?, knob $range $(, $unset)?;)*
            $($($cname = $cval, chip $chip;)*)?
        }
        tessera_lower::knob_table! {
            kernel "trellis_turned" as TurnedTune;
            $($name $(= $default)?, knob $range $(, $unset)?;)*
            $($($cname = $cval, chip $chip;)*)?
        }
        impl<'a> DtrTune<'a> {
            $(pub fn $name(self) -> dtr_knobs!(@ret $($unset)?) {
                match self.0 {
                    DtrTuneInner::Mma(t) => t.$name(),
                    DtrTuneInner::Turned(t) => t.$name(),
                }
            })*
        }
    };
}

dtr_knobs! {
    splits, knob 1..=16, unset;
    split_max_rows = 32, knob 1..=64;
    small_rows = 2, knob 1..=16;
    mid_rows = 16, knob 2..=64;
    target_small = TARGET_GROUPS, knob 1..=1024;
    target_mid = TARGET_GROUPS, knob 1..=1024;
    target_large = 96, knob 1..=1024;
    split_cap_mid = 16, knob 1..=16;
    split_cap_large = 8, knob 1..=16;
    split_min_blk_mid = 1, knob 1..=64;
    no_split_min_ob = 0, knob 0..=1024;
    no_split_max_rows = 7, knob 1..=64;
    no_split_mid_max_ibs = 0, knob 0..=64;
    no_split_mid_aligned = 0, knob 0..=1;
    tile_rows, knob 8..=32, unset;
    tile8_max_rows = 8, knob 1..=32;
    tile8_min_groups = 0, knob 0..=1024;
    tile16_max_rows = 16, knob 1..=64;
    prefill_min_rows = 17, knob 1..=1024;
    prefill_tile, knob 32..=128, unset;
    prefill_tile32_max_rows = 32, knob 1..=128;
    prefill_wide_rows = 64, knob 32..=2048;
    prefill_wide_cols = 2048, knob 128..=65536;
    prefill_large_rows = 128, knob 64..=2048;
    prefill_min_groups = 48, knob 1..=1024;
    prefill_t128_tail_min = 0, knob 0..=1024;
    prefill_t96_wave_max = 0, knob 0..=1024;
    prefill_t64_wave_max = 0, knob 0..=1024;
    prefill_swizzle = 16, knob 1..=64;
    min_blocks, knob 1..=16, unset;
    t8_min_blocks, knob 1..=16, unset;
    t16_min_blocks, knob 1..=16, unset;
    prep_min_blocks, knob 1..=16, unset;
    prep_stream_mb = 0, knob 0..=256;
    out_stream_mb = 8, knob 0..=256;
    w_keep_l2 = 0, knob 0..=2;
    reduce_min_blocks, knob 1..=16, unset;
    mx8_f16 = 0, knob 0..=1;
    prep_norm_min_rows = 384, knob 1..=65536;
    prep_norm_min_elems = 1_500_000, knob 1..=1 << 30;
    prefill_down_max_ibs = 8, knob 1..=1024;
    prefill_t128_down_groups = 64, knob 0..=1024;
    prefill_t64_down_groups = 32, knob 0..=1024;
    @chip
    prefill_min_groups = 1, chip "sm_120";
    prefill_min_groups = 16, chip "sm_121";
    prefill_t128_tail_min = 48, chip "sm_121";
    prefill_t96_wave_max = 96, chip "sm_121";
    prefill_t64_wave_max = 144, chip "sm_121";
    target_small = 96, chip "sm_121";
    target_mid = 96, chip "sm_121";
    split_min_blk_mid = 6, chip "sm_121";
    no_split_min_ob = 48, chip "sm_121";
    no_split_mid_max_ibs = 16, chip "sm_121";
    no_split_mid_aligned = 1, chip "sm_121";
    prefill_swizzle = 4, chip "sm_121";
    w_keep_l2 = 1, chip "sm_121";
    prep_stream_mb = 20, chip "sm_121";
    tile8_min_groups = 64, chip "sm_121";
    out_stream_mb = 20, chip "sm_121";
}

tessera_lower::knob_table! {
    kernel "trellis_pre_sk" as PreSkTune;
    splits, knob 1..=16, unset;
    min_ibs = 8, knob 2..=64;
    max_base = 32, knob 1..=1024;
    mid_base = 16, knob 1..=256;
    target = 96, knob 1..=1024;
    cap_small = 8, knob 1..=16;
    cap_t128 = 4, knob 1..=16;
    cap = 6, knob 1..=16;
    max_base = 512, chip "sm_120";
    mid_base = 64, chip "sm_120";
    target = 752, chip "sm_120";
    cap_t128 = 6, chip "sm_120";
    max_base = 48, chip "sm_121";
    mid_base = 8, chip "sm_121";
    target = 192, chip "sm_121";
    cap_t128 = 3, chip "sm_121";
}

tessera_lower::knob_table! {
    kernel "picked_trellis" as PickedTune;
    chunk, knob 1..=4, unset;
    min_blocks, knob 1..=16, unset;
    gen_min_blocks, knob 1..=16, unset;
    group_min_rows = 32, knob 8..=512;
    group_bm32_per_expert = 12, knob 1..=256;
    group_bm16_per_expert = 4, knob 1..=256;
    pre_min_rows, knob 64..=65536, dynamic;
    pre_min_rows_per_expert = 24, knob 1..=1024;
    pre_bm, knob 64..=128, unset;
    pre_bm_rows_per_expert = 96, knob 1..=4096;
    prep_min_blocks, knob 1..=16, unset;
    pre_min_blocks, knob 1..=16, unset;
    evict, knob 0..=1, unset;
    split_k, knob 1..=8, unset;
    split_k_max_blocks = 0, knob 0..=1024;
    reduce_min_blocks, knob 1..=16, unset;
    pf_min_blocks, knob 1..=4, unset;
    one_slot = 0, knob 0..=1;
    group_min_blocks, knob 1..=8, unset;
    cast_min_blocks, knob 1..=8, unset;
    group_min_rows = 12, chip "sm_121";
}

impl<'a> DtrTune<'a> {
    pub fn at(knobs: &'a Knobs, target: Target<'a>, rule: &str) -> Self {
        if rule == "trellis_turned" {
            Self(DtrTuneInner::Turned(TurnedTune::at(knobs, target)))
        } else {
            Self(DtrTuneInner::Mma(MmaTune::at(knobs, target)))
        }
    }
}

/// Prefill split-K override from `trellis_pre_sk` knobs.
pub fn pre_sk_splits(knobs: &Knobs, target: Target<'_>) -> Option<usize> {
    PreSkTune::at(knobs, target).splits()
}

/// Minimum routed rows before picked prefill activates.
pub fn prefill_min_rows(tree: &Tree, rows: usize, count: usize) -> usize {
    let tune = PickedTune::at(&tree.knobs, plan_target(tree, rows));
    tune.pre_min_rows(|| count.saturating_mul(tune.pre_min_rows_per_expert()))
}

pub(crate) fn prefill_bm_with(
    tune: PickedTune<'_>,
    rows: usize,
    count: usize,
    mx8: bool,
) -> Result<usize, String> {
    let per = tune.pre_bm_rows_per_expert();
    match tune.pre_bm() {
        Some(v @ (64 | 128)) => Ok(v),
        Some(v) => Err(format!("pre_bm={v} (requires 64 or 128)")),
        None if mx8 && rows >= count.saturating_mul(per) => Ok(128),
        None => Ok(64),
    }
}

pub(crate) fn prefill_bm(
    tree: &Tree,
    rows: usize,
    count: usize,
    mx8: bool,
) -> Result<usize, String> {
    let t = PickedTune::at(&tree.knobs, plan_target(tree, rows));
    prefill_bm_with(t, rows, count, mx8)
}

/// Picks grouped decode tile size in `{8, 16, 32}`.
pub(crate) fn group_bm(tree: &Tree, rows: usize, count: usize) -> usize {
    let t = PickedTune::at(&tree.knobs, plan_target(tree, rows));
    if rows >= count.saturating_mul(t.group_bm32_per_expert()) {
        32
    } else if rows >= count.saturating_mul(t.group_bm16_per_expert()) {
        16
    } else {
        8
    }
}

/// True when any listed knob is user-set at `tgt`.
pub fn any_knob_set(tree: &Tree, kernel: &str, names: &[&str], tgt: &Target<'_>) -> bool {
    names
        .iter()
        .any(|k| tree.knobs.lookup_at(kernel, k, tgt).is_some())
}
