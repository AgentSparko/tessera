use super::MmKind;
use crate::epi::SplitK;
use tessera_linear::io::pick_divisor;
use tessera_lower::Knobs;
use tessera_lower::module::Target;

macro_rules! sk_knobs {
    ($kernel:literal as $name:ident $(, $extra:ident)*) => {
        tessera_lower::knob_table! {
            kernel $kernel as $name;
            splits, knob 1..=16, unset;
            min_blocks, knob 1..=16, unset;
            $($extra, knob 1..=16, unset;)*
            reduce_min_blocks, knob 1..=16, unset;
        }
    };
}
pub(super) use sk_knobs;

tessera_lower::knob_table! {
    kernel "fast_mm_bf16" as Bf16Tune;
    split_groups = 144, knob 0..=2048;
    bf16_split_groups, knob 0..=2048, unset;
    bf16_split_groups = 24, chip "sm_121";
    bf16_split_groups = 36, rows 17..=32, chip "sm_121";
    split_max_rows = 16, knob 1..=64;
    split_max_rows = 48, chip "sm_121";
    target_groups = 320, knob 1..=2048;
    target_groups = 96, chip "sm_121";
    min_blocks, knob 1..=16, unset;
    ks2_min_blocks, knob 1..=16, unset;
    bf64_min_blocks, knob 1..=3, unset;
    bf128_min_blocks, knob 1..=2, unset;
    bf128x128_min_blocks, knob 1..=2, unset;
    bf128_min_n = 256, knob 128..=1024;
    bf128_min_n = 128, chip "sm_121";
    bf128x128_min_n = 256, knob 128..=4096;
    bf128x128_min_n = 384, chip "sm_121";
}

tessera_lower::knob_table! {
    kernel "fast_mm_bf16_sk" as Bf16SkTune;
    splits, knob 1..=32, unset;
    bf64_narrow_splits = 8, knob 1..=32;
    bf64_narrow_splits = 16, chip "sm_121";
    min_blocks, knob 1..=16, unset;
    bf64_min_blocks, knob 1..=3, unset;
    reduce_min_blocks, knob 1..=16, unset;
}

tessera_lower::knob_table! {
    kernel "fast_mm_mxfp8" as Mxfp8Tune;
    wide_rows = 8, knob 1..=8;
    tall_rows = 32, knob 1..=32;
    w8a16_rows, knob 0..=32, unset;
    multi_min_rows = 2, knob 2..=64;
    multi_min_rows = 5, chip "sm_121";
    mxint8_bf16_x = 1, knob 0..=1;
    target_groups = 144, knob 1..=2048;
    tall_min_groups = 160, knob 1..=2048;
    tall_target_groups = 192, knob 1..=2048;
    min_blocks, knob 1..=16, unset;
    wide_min_blocks, knob 1..=16, unset;
    tall_min_blocks, knob 1..=16, unset;
}

sk_knobs!(
    "fast_mm_mxfp8_sk" as Mxfp8SkTune,
    wide_min_blocks,
    tall_min_blocks
);

tessera_lower::knob_table! {
    kernel "fast_mm_int4" as Int4Tune;
    wide_rows = 8, knob 1..=8;
    tall_rows = 16, knob 1..=64;
    min_blocks, knob 1..=8, unset;
    wide_min_blocks, knob 1..=6, unset;
    tall_min_blocks, knob 1..=2, unset;
    evict, knob 0..=1, unset;
}

tessera_lower::knob_table! {
    kernel "fast_mm_int4_sk" as Int4SkTune;
    splits, knob 1..=16, unset;
    min_blocks, knob 1..=8, unset;
    wide_min_blocks, knob 1..=6, unset;
    tall_min_blocks, knob 1..=2, unset;
    reduce_min_blocks, knob 1..=16, unset;
}

tessera_lower::knob_table! {
    kernel "fast_mm_f32" as F32Tune;
    min_blocks, knob 1..=16, unset;
}

pub(super) fn mx_w8a16(knobs: &Knobs, target: Target<'_>, m: usize) -> bool {
    let def = if target.chip.starts_with("sm_121") {
        32
    } else {
        0
    };
    m <= Mxfp8Tune::at(knobs, target).w8a16_rows().unwrap_or(def)
}

pub(super) fn fit_splits(want: Option<usize>, chunks: usize) -> Option<usize> {
    let want = want?;
    Some(pick_divisor(chunks, want, want))
}

pub(super) fn bf16_ks(m: usize, n: usize, k: usize, target: usize) -> usize {
    let aligned = n.is_multiple_of(16);
    let chunks = if aligned { k / 128 } else { k / 256 };
    let base = n.div_ceil(16) * m.div_ceil(16);
    SplitK::new(192, 48, [6, 16], target)
        .halved(aligned)
        .ks(chunks, base)
}

/// Split-K count that fills the device with MXINT8 tiles.
pub(super) fn mxi8_ks(m: usize, n: usize, steps: usize) -> usize {
    let base = n.div_ceil(128) * m.div_ceil(64);
    if steps < 8 || base >= 96 {
        return 1;
    }
    let cap = if base >= 32 { 4 } else { 8 }.min(steps / 4);
    pick_divisor(steps, 96usize.div_ceil(base).clamp(1, cap), cap)
}

impl MmKind {
    pub(super) fn min_blocks(self, knobs: &Knobs, target: Target) -> Option<u32> {
        use MmKind::*;
        match self {
            Bf16 | Bf16Narrow => Bf16Tune::at(knobs, target).min_blocks(),
            Bf16Split => Bf16Tune::at(knobs, target).ks2_min_blocks(),
            Bf16SplitK => Bf16SkTune::at(knobs, target).min_blocks(),
            Bf16Tall => Bf16Tune::at(knobs, target).bf64_min_blocks(),
            Bf16TallSplit => Bf16SkTune::at(knobs, target).bf64_min_blocks(),
            Mxint8Split => Bf16SkTune::at(knobs, target).bf64_min_blocks(),
            Bf16Wide | Mxint8 => Bf16Tune::at(knobs, target).bf128_min_blocks(),
            Bf16Big | Mxint8Big => Bf16Tune::at(knobs, target).bf128x128_min_blocks(),
            F32Narrow => F32Tune::at(knobs, target).min_blocks(),
            Mxfp8 => Mxfp8Tune::at(knobs, target).min_blocks(),
            Mxfp8Split => Mxfp8SkTune::at(knobs, target).min_blocks(),
            Mxfp8Wide | Mxfp8Mid => Mxfp8Tune::at(knobs, target).wide_min_blocks(),
            Mxfp8WideSplit | Mxfp8MidSplit => Mxfp8SkTune::at(knobs, target).wide_min_blocks(),
            Mxfp8Tall | Mxfp8TallDbuf => Mxfp8Tune::at(knobs, target).tall_min_blocks(),
            Mxfp8TallSplit | Mxfp8TallDbufSplit => Mxfp8SkTune::at(knobs, target).tall_min_blocks(),
            Int4 => Int4Tune::at(knobs, target).min_blocks(),
            Int4Split => Int4SkTune::at(knobs, target).min_blocks(),
            Int4Wide => Int4Tune::at(knobs, target).wide_min_blocks(),
            Int4WideSplit => Int4SkTune::at(knobs, target).wide_min_blocks(),
            Int4Tall => Int4Tune::at(knobs, target).tall_min_blocks(),
            Int4TallSplit => Int4SkTune::at(knobs, target).tall_min_blocks(),
        }
        .map(|v| v as u32)
    }

    pub(super) fn evict(self, knobs: &Knobs, target: Target) -> Option<u32> {
        self.is_int4()
            .then(|| Int4Tune::at(knobs, target).evict())
            .flatten()
            .map(|v| v as u32)
    }

    pub(super) fn reduce_min_blocks(self, knobs: &Knobs, target: Target) -> Option<u32> {
        use MmKind::*;
        match self {
            Bf16SplitK | Bf16TallSplit | Mxint8Split => {
                Bf16SkTune::at(knobs, target).reduce_min_blocks()
            }
            Mxfp8Split | Mxfp8WideSplit | Mxfp8MidSplit | Mxfp8TallSplit | Mxfp8TallDbufSplit => {
                Mxfp8SkTune::at(knobs, target).reduce_min_blocks()
            }
            Int4Split | Int4WideSplit | Int4TallSplit => {
                Int4SkTune::at(knobs, target).reduce_min_blocks()
            }
            _ => None,
        }
        .map(|v| v as u32)
    }
}
