use super::{AttendKind, MLA_LATENT, Tree};
use tessera_lower::plan_target;

macro_rules! mla_knob_table {
    ($kernel:literal as $ty:ident; $($rest:tt)*) => {
        tessera_kernel_registry::knob_table! {
            kernel $kernel as $ty;
            splits, knob 1..=32, unset;
            split_goal, knob 1..=2048, unset;
            split_cap = 32, knob 1..=32;
            split_wave, knob 1..=512, unset;
            split_min_keys = 0, knob 0..=4096;
            min_blocks, knob 1..=16, unset;
            reduce_min_blocks, knob 1..=16, unset;
            reduce_threads = 160, knob 32..=1024;
            fp8_q = 0, knob 0..=1;
            kv_l1 = 0, knob 0..=1;
            host_stage_min_rows = 16, knob 0..=4096;
            host_stage_mb = 48, knob 1..=512;
            host_stage_min_blocks, knob 1..=6, unset;
            $($rest)*
        }
    };
}

mla_knob_table! {
    "fast_mla_attend" as MlaTune;
    fp8_db_max_rows = 32, knob 0..=usize::MAX as u64;
    i4_v512_min_rows = 16, knob 1..=128;
    i4_wide_min_heads = 32, knob 32..=128;
    split_wave = 96, chip "sm_121";
    split_cap = 24, chip "sm_121";
    split_min_keys = 128, chip "sm_121";
    fp8_db_max_rows = usize::MAX, chip "sm_121";
    reduce_threads = 128, chip "sm_121";
    reduce_min_blocks = 8, chip "sm_121";
    kv_l1 = 1, chip "sm_121";
}

mla_knob_table! {
    "fast_mla_attend_64" as Mla64Tune;
    multirow_min_rows = 128, knob 1..=4096;
    multirow_min_keys = 0, knob 0..=1_048_576;
    multirow_fp8_row_keys = 0, knob 0..=262_144;
    multirow_min_keys = 4096, rows 512..=2048, chip "sm_121";
    multirow_fp8_row_keys = 2560, chip "sm_121";
    split_wave = 48, chip "sm_121";
    split_min_keys = 128, chip "sm_121";
    reduce_threads = 128, chip "sm_121";
    reduce_min_blocks = 8, chip "sm_121";
}

tessera_kernel_registry::knob_table! {
    kernel "fast_gqa_attend" as GqaTune;
    splits, knob 1..=128, unset;
    split_goal, knob 1..=2048, unset;
    split_cap = 64, knob 1..=128;
    split_wave, knob 1..=512, unset;
    split_min_keys = 0, knob 0..=4096;
    min_blocks, knob 1..=16, unset;
    reduce_min_blocks, knob 1..=16, unset;
    reduce_threads = 128, knob 32..=256;
    kv_l1 = 0, knob 0..=1;
    split_wave = 240, chip "sm_121";
    split_cap = 60, chip "sm_121";
    split_min_keys = 48, chip "sm_121";
    kv_l1 = 1, chip "sm_121";
}

tessera_kernel_registry::knob_table! {
    kernel "fast_indexer" as IndexerTune;
    qt_small_rows = 8, knob 1..=4096;
    qt_long_keys = 32_768, knob 1024..=1_048_576;
    qt_short_tile = 256, knob 32..=4096;
    qt_mid_tile = 1024, knob 32..=4096;
    qt_long_tile = 2048, knob 32..=4096;
    qt_wave, knob 1..=512, unset;
    qt_wave_min_x = 4, knob 1..=64;
    min_blocks, knob 1..=16, unset;
    qt_min_rows = 2, knob 1..=65_536;
    qt_bf16_min_rows, knob 1..=65_536, unset;
    qt_min_blocks, knob 1..=16, unset;
    tile_keys, knob 16..=4096, unset;
    small_rows = 4, knob 1..=4096;
    small_tile_keys = 64, knob 16..=4096;
    large_tile_keys = 256, knob 16..=4096;
    qt_tile_keys, knob 32..=4096, dynamic;
    fp8_q = 1, knob 0..=1;
    store_cs = 0, knob 0..=1;
    qt_bf16_min_rows = 1, chip "sm_121";
    qt_wave = 96, chip "sm_121";
    qt_wave = 48, rows 9..=32, chip "sm_121";
    qt_mid_tile = 4096, rows 1024..=65536, chip "sm_121";
    qt_long_tile = 4096, rows 1024..=65536, chip "sm_121";
    store_cs = 1, rows 128..=65536, chip "sm_121";
}

tessera_kernel_registry::knob_table! {
    kernel "rocm_indexer" as RocmIndexerTune;
    min_rows = 2, knob 1..=65_536;
    tile_keys, knob 16..=4096, unset;
    small_rows = 4, knob 1..=4096;
    small_tile_keys = 64, knob 16..=4096;
    large_tile_keys = 256, knob 16..=4096;
    qt_min_rows = 4, knob 1..=65_536;
    qt_wave = 80, knob 1..=512;
    qt_max_tile = 512, knob 32..=4096;
    qt_tile_keys, knob 32..=4096, dynamic;
    waves_per_eu, knob 1..=16, unset;
    qt_waves_per_eu, knob 1..=16, unset;
}

#[derive(Clone, Copy)]
pub(super) enum AttendTune<'a> {
    Mla(MlaTune<'a>),
    Mla64(Mla64Tune<'a>),
    Gqa(GqaTune<'a>),
}

macro_rules! attend_getters {
    ($($vis:vis fn $name:ident -> $ret:ty;)* @mla $($mvis:vis fn $mname:ident -> $mret:ty = $mdef:expr;)* @both $($bvis:vis fn $bname:ident -> $bret:ty = $bdef:expr;)*) => {
        $($vis fn $name(self) -> $ret {
            match self {
                Self::Mla(t) => t.$name(),
                Self::Mla64(t) => t.$name(),
                Self::Gqa(t) => t.$name(),
            }
        })*
        $($mvis fn $mname(self) -> $mret {
            match self { Self::Mla(t) => t.$mname(), _ => $mdef }
        })*
        $($bvis fn $bname(self) -> $bret {
            match self {
                Self::Mla(t) => t.$bname(),
                Self::Mla64(t) => t.$bname(),
                Self::Gqa(_) => $bdef,
            }
        })*
    };
}

impl<'a> AttendTune<'a> {
    pub(super) fn at(tree: &'a Tree, kind: AttendKind, rows: usize) -> Self {
        let target = plan_target(tree, rows);
        match kind {
            AttendKind::Mla | AttendKind::MlaNoPe => Self::Mla(MlaTune::at(&tree.knobs, target)),
            AttendKind::Mla64 | AttendKind::Mla64NoPe => {
                Self::Mla64(Mla64Tune::at(&tree.knobs, target))
            }
            AttendKind::Gqa => Self::Gqa(GqaTune::at(&tree.knobs, target)),
        }
    }

    attend_getters! {
        pub(super) fn splits -> Option<usize>;
        pub(super) fn split_goal -> Option<usize>;
        pub(super) fn split_cap -> usize;
        pub(super) fn split_wave -> Option<usize>;
        pub(super) fn split_min_keys -> usize;
        pub(super) fn min_blocks -> Option<usize>;
        pub(super) fn reduce_min_blocks -> Option<usize>;
        pub(super) fn reduce_threads -> usize;
        @mla
        pub(super) fn fp8_db_max_rows -> usize = 0;
        pub(super) fn i4_v512_min_rows -> usize = 16;
        pub(super) fn i4_wide_min_heads -> usize = 32;
        @both
        pub(super) fn host_stage_min_rows -> usize = 0;
        pub(super) fn host_stage_mb -> usize = 48;
        pub(super) fn host_stage_min_blocks -> Option<usize> = None;
    }

    pub(super) fn fp8_q(self) -> bool {
        matches!(self, Self::Mla(t) if t.fp8_q() != 0)
            || matches!(self, Self::Mla64(t) if t.fp8_q() != 0)
    }

    pub(super) fn kv_l1(self) -> bool {
        match self {
            Self::Mla(t) => t.kv_l1() != 0,
            Self::Mla64(t) => t.kv_l1() != 0,
            Self::Gqa(t) => t.kv_l1() != 0,
        }
    }

    pub(super) fn multirow_min_rows(self) -> usize {
        match self {
            Self::Mla64(t) => t.multirow_min_rows(),
            _ => usize::MAX,
        }
    }

    pub(super) fn multirow_min_keys(self, kv: &str, fp8_q: bool, heads: usize) -> usize {
        let Self::Mla64(t) = self else {
            return usize::MAX;
        };
        let base = t.multirow_min_keys();
        if kv == "fp8" && fp8_q && matches!(heads, 16 | 32) {
            return base.max((64 / heads).saturating_mul(t.multirow_fp8_row_keys()));
        }
        base
    }
}

pub(super) fn indexer<'a>(tree: &'a Tree<'_>, rows: usize) -> IndexerTune<'a> {
    IndexerTune::at(&tree.knobs, plan_target(tree, rows))
}

pub(super) fn rocm_indexer<'a>(tree: &'a Tree<'_>, rows: usize) -> RocmIndexerTune<'a> {
    RocmIndexerTune::at(&tree.knobs, plan_target(tree, rows))
}

pub(super) fn rocm_qt_tile(
    rows: usize,
    out_keys: usize,
    bq: usize,
    tune: RocmIndexerTune<'_>,
) -> usize {
    let blocks_y = rows.div_ceil(bq.max(1)).max(1);
    let max_tile = tune.qt_max_tile();
    let target_x = tune.qt_wave().div_ceil(blocks_y).max(1);
    let raw = out_keys.div_ceil(target_x).div_ceil(32).max(1) * 32;
    raw.min(max_tile)
}

pub(super) fn indexer_qt_tile(rows: usize, out_keys: usize, tune: IndexerTune<'_>) -> usize {
    let blocks_y = rows.div_ceil(8).max(1);
    let ceil64 = |n: usize| out_keys.div_ceil(n).div_ceil(64).max(1) * 64;
    if rows <= tune.qt_small_rows() {
        let Some(wave) = tune.qt_wave() else {
            return tune.qt_short_tile();
        };
        let target_x = (wave / (blocks_y * if rows > 4 { 2 } else { 1 })).max(1);
        return ceil64(target_x).min(4096);
    }
    let wave = tune.qt_wave();
    let long =
        out_keys > tune.qt_long_keys() || (wave.is_some() && out_keys >= tune.qt_long_keys());
    let base = if long {
        tune.qt_long_tile()
    } else {
        tune.qt_mid_tile()
    };
    let Some(wave) = wave else {
        return base;
    };
    let min_x = out_keys.div_ceil(base).max(1);
    let target_x = if blocks_y < wave && wave.is_multiple_of(blocks_y) {
        let xw = wave / blocks_y;
        min_x.div_ceil(xw) * xw
    } else {
        (wave / blocks_y).max(min_x)
    };
    ceil64(target_x.max(tune.qt_wave_min_x())).min(base)
}

pub(super) fn split_count(
    kind: AttendKind,
    groups: usize,
    seen: usize,
    tune: AttendTune<'_>,
) -> usize {
    if let Some(n) = tune.splits() {
        return n;
    }
    let cap = tune.split_cap();
    if let Some(goal) = tune.split_goal() {
        return goal.div_ceil(groups.max(1)).next_power_of_two().min(cap);
    }
    if let Some(wave) = tune.split_wave() {
        return wave_splits(groups, seen, wave, cap, tune.split_min_keys());
    }
    let ends: &[usize] = match kind {
        AttendKind::Mla | AttendKind::MlaNoPe => &[8, 16, 64, 128],
        AttendKind::Mla64 | AttendKind::Mla64NoPe => &[1, 2, 4, 8, 16],
        AttendKind::Gqa if seen > 2048 => &[2, 8, 16, 32, 64, 128],
        AttendKind::Gqa => &[16, 32, 64, 128],
    };
    (1usize << ends.iter().filter(|&&end| groups <= end).count()).min(cap)
}

pub fn wave_splits(groups: usize, seen: usize, wave: usize, cap: usize, min_keys: usize) -> usize {
    let groups = groups.max(1);
    let cap = cap.min(seen.div_ceil(16).max(1));
    let floor = (wave / 4).div_ceil(groups).clamp(1, cap);
    let key_cap = seen
        .checked_div(min_keys)
        .map_or(cap, |n| n.clamp(floor, cap));
    if groups <= wave / 2 {
        let full = wave / groups;
        if full <= key_cap {
            return full.max(1);
        }
        let half = (wave / 2) / groups;
        if groups > 1 && half >= 1 && half <= key_cap {
            return half;
        }
        return key_cap;
    }
    if groups <= 2 * wave {
        let mut best = 1usize;
        let mut best_num = groups;
        let mut best_den = groups.div_ceil(wave) * wave;
        for s in 2..=3.min(key_cap) {
            let ctas = groups * s;
            let den = ctas.div_ceil(wave) * wave;
            if ctas * best_den > best_num * den {
                best = s;
                best_num = ctas;
                best_den = den;
            }
        }
        return best;
    }
    1
}

impl AttendKind {
    pub(super) fn kv_entry(self, kv: &str, w: usize, fp8: bool) -> Option<&'static str> {
        match (self, kv, w, fp8) {
            (Self::Mla, "fp8", MLA_LATENT, true) => Some("tessera_mla_attend_fp8_v512"),
            (Self::Mla, "fp8", MLA_LATENT, _) => Some("tessera_mla_attend_512_fp8"),
            (Self::Mla, "bf16", MLA_LATENT, _) => Some("tessera_mla_attend_512_bf16"),
            (Self::Mla, "f32", MLA_LATENT, _) => Some("tessera_mla_attend_512_f32"),
            (Self::Mla, "int4", MLA_LATENT, _) => Some("tessera_mla_attend_512_int4"),
            (Self::Mla, "fp8", _, _) => Some("tessera_mla_attend_fp8"),
            (Self::Mla, "bf16", _, _) => Some("tessera_mla_attend_bf16"),
            (Self::Mla, "f32", _, _) => Some("tessera_mla_attend_f32"),
            (Self::Mla, "int4", _, _) => Some("tessera_mla_attend_int4"),
            (Self::MlaNoPe, "fp8", MLA_LATENT, true) => Some("tessera_mla_attend_nope_fp8_v512"),
            (Self::MlaNoPe, "fp8", MLA_LATENT, _) => Some("tessera_mla_attend_nope_fp8"),
            (Self::MlaNoPe, "bf16", MLA_LATENT, _) => Some("tessera_mla_attend_nope_bf16"),
            (Self::MlaNoPe, "f32", MLA_LATENT, _) => Some("tessera_mla_attend_nope_f32"),
            (Self::MlaNoPe, "int4_512", MLA_LATENT, _) => Some("tessera_mla_attend_nope_int4"),
            (Self::Mla64, "fp8", MLA_LATENT, true) => Some("tessera_mla_attend_64_fp8_v512"),
            (Self::Mla64, "fp8", MLA_LATENT, _) => Some("tessera_mla_attend_64_512_fp8"),
            (Self::Mla64, "bf16", MLA_LATENT, _) => Some("tessera_mla_attend_64_512_bf16"),
            (Self::Mla64, "f32", MLA_LATENT, _) => Some("tessera_mla_attend_64_512_f32"),
            (Self::Mla64, "int4", MLA_LATENT, _) => Some("tessera_mla_attend_64_512_int4"),
            (Self::Mla64, "fp8", _, _) => Some("tessera_mla_attend_64_fp8"),
            (Self::Mla64, "bf16", _, _) => Some("tessera_mla_attend_64_bf16"),
            (Self::Mla64, "f32", _, _) => Some("tessera_mla_attend_64_f32"),
            (Self::Mla64, "int4", _, _) => Some("tessera_mla_attend_64_int4"),
            (Self::Mla64NoPe, "fp8", MLA_LATENT, true) => {
                Some("tessera_mla_attend_64_nope_fp8_v512")
            }
            (Self::Mla64NoPe, "fp8", MLA_LATENT, _) => Some("tessera_mla_attend_64_nope_fp8"),
            (Self::Mla64NoPe, "bf16", MLA_LATENT, _) => Some("tessera_mla_attend_64_nope_bf16"),
            (Self::Mla64NoPe, "f32", MLA_LATENT, _) => Some("tessera_mla_attend_64_nope_f32"),
            (Self::Mla64NoPe, "int4_512", MLA_LATENT, _) => Some("tessera_mla_attend_64_nope_int4"),
            (Self::Gqa, "fp8", _, _) => Some("tessera_gqa_attend_fp8"),
            (Self::Gqa, "bf16", _, _) => Some("tessera_gqa_attend_bf16"),
            (Self::Gqa, "f32", _, _) => Some("tessera_gqa_attend_f32"),
            _ => None,
        }
    }
}
