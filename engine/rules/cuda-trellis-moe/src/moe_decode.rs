//! Fused CUDA decode rotated trellis MoE (`rows=1..8`).

use super::moe_decode_plain::{DecodeChain, emit_decode_drafts, propose_plain_decode};
use super::{
    CodedChain, MixSite, Pick, any_knob_set, down_two_phase, dtr_needs, elem, is_k2_form,
    match_mix, max_tiles, meta_len, prefill_min_rows, walk_chain, wide_k2_def,
};
use crate::{U32_MOST, cuda_rule, f32_only, scale_accepts, scale_elem_bytes};
use tessera_device::io::{BLOCK, THREADS, x_accepts};
use tessera_device::trellis_form::{
    batched_sk_cap, cta_target_sk, exp_active_tiles, global_experts, is_batched,
};
use tessera_graph::{Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Shape, Source, Step, T, Term, Tree,
};
const MOE_DECODE: &str = include_str!("moe_decode.cu");
const fn dec_smem(wt: usize) -> [usize; 3] {
    let down = (2 * wt + 2 * 512) * 4 + 32;
    [(2048 + 2 * wt) * 4 + 48, down, down]
}
pub(crate) const DEC_BM: usize = 8;
pub(crate) const DEC_GROUPED: u32 = 1 << 0;
pub(crate) const DEC_X_BF16: u32 = 1 << 1;
pub(crate) const DEC_HAS_SIGNS_IN: u32 = 1 << 2;
pub(crate) const DEC_SIGNS_IN_BF16: u32 = 1 << 3;
pub(crate) const DEC_X_ROUND_BF16: u32 = 1 << 4;
pub(crate) const DEC_UP_SOFTCAP: u32 = 1 << 5;
pub(crate) const DEC_UP_Y_BF16: u32 = 1 << 6;
pub(crate) const DEC_GATE_SOFTCAP: u32 = 1 << 7;
pub(crate) const DEC_INNER_BF16: u32 = 1 << 8;
pub(crate) const DEC_PLAIN_RELU2: u32 = 1 << 9;
pub(crate) const DEC_UP_CLAMP: u32 = 1 << 10;
pub(crate) const DEC_GATE_CLAMP: u32 = 1 << 11;
pub(crate) const DEC_COMPACT_ONE: u32 = 1 << 12;
pub(crate) const DEC_GSU_SHIFT: u32 = 13;
pub(crate) const DEC_GSV_SHIFT: u32 = 15;
pub(crate) const DEC_USU_SHIFT: u32 = 17;
pub(crate) const DEC_USV_SHIFT: u32 = 19;
pub(crate) const DEC_DSU_SHIFT: u32 = 21;
pub(crate) const DEC_HAS_SIGNS_OUT: u32 = 1 << 3;
pub(crate) const DEC_SIGNS_OUT_BF16: u32 = 1 << 4;
pub(crate) const DEC_DOWN_Y_BF16: u32 = 1 << 5;
pub(crate) const DEC_W_BF16: u32 = 1 << 6;
pub(crate) const DEC_NO_MIX: u32 = 1 << 7;
pub(crate) const DEC_OUT_BF16: u32 = 1 << 8;
pub(crate) const DEC_DOWN_COMPACT_ONE: u32 = 1 << 9;
pub(crate) const DEC_FIXED_MIX: u32 = 1 << 10;
pub(crate) const DEC_DSV_SHIFT: u32 = 11;
const DEC_ZERO_PHASE: u32 = 1 << 24;
tessera_device::device_module!(
    moe_decode_source,
    moe_decode_source_with = Cuda(
        "moe_decode.kernel",
        MOE_DECODE,
        &[
            (
                "moe_decode_common.cuh",
                include_str!("moe_decode_common.cuh")
            ),
            ("moe_decode_gu.cuh", include_str!("moe_decode_gu.cuh")),
        ]
    )
);
tessera_lower::knob_table! {
    kernel "picked_trellis_decode" as DecodeMoeTune;
    max_rows = 8, knob 1..=U32_MOST;
    max_rows_per_expert = 0, knob 0..=U32_MOST;
    relu2_max_rows = 8, knob 0..=U32_MOST;
    rpe_cap_rows = 8, knob 0..=U32_MOST;
    grouped = 1, knob 0..=1;
    group_min_rows = 4, knob 2..=U32_MOST;
    dual_ob_min_rows, knob 1..=U32_MOST, unset;
    wide_split_ctas = 800, knob 0..=U32_MOST;
    sk5_max_ctas = 160, knob 0..=U32_MOST;
    sk5_min_blocks = 16, knob 0..=U32_MOST;
    sk4_max_ctas = 800, knob 0..=U32_MOST;
    sk2_max_ctas = 1600, knob 0..=U32_MOST;
    plain_sk8_max_ctas = 640, knob 0..=U32_MOST;
    plain_sk4_max_ctas = 1280, knob 0..=U32_MOST;
    fc1_split_k = 0, knob 0..=8;
    fc1_split_k_wide = 0, knob 0..=8;
    fc1_sk_target = 0, knob 0..=4096;
    atomic_mix = 0, knob 0..=1;
    compact_one = 1, knob 0..=1;
    q7x_smem = 0, knob 0..=1;
    fast_math = 0, knob 0..=1;
    gu_par = 0, knob 0..=1;
    down_par = 0, knob 0..=1;
    fc1_par = 0, knob 0..=1;
    wide_par = 0, knob 0..=1;
    fused_gu_min_rows, knob 1..=U32_MOST, unset;
    fused_gu_min_ctas = 0, knob 0..=U32_MOST;
    fused_gu_books = 0, knob 0..=1;
    fc1_gu_min_blocks, knob 1..=16, unset;
    evict, knob 0..=1, unset;
    batch_sk_lo = 768, knob 0..=16384;
    batch_sk_hi = 1536, knob 0..=32768;
    sk_cap_rows = 0, knob 0..=U32_MOST;
    chunk, knob 1..=4, unset;
    compact_chunk, knob 1..=8, unset;
    k3_min_blocks, knob 1..=16, unset;
    fc1_k3_min_blocks, knob 1..=16, unset;
    pmcgx_min_blocks, knob 1..=16, unset;
    gen_min_blocks, knob 1..=16, unset;
    wide_min_blocks, knob 1..=16, unset;
    batch_sk_lo = 2720, chip "sm_120";
    batch_sk_hi = 5440, chip "sm_120";
    max_rows = 32, chip "sm_120";
    max_rows_per_expert = 2, chip "sm_120";
    group_min_rows = 2, chip "sm_120";
    fc1_split_k_wide = 4, chip "sm_120";
    fused_gu_books = 1, chip "sm_120";
    fused_gu_min_rows = 16, chip "sm_120";
    fused_gu_min_ctas = 1100, chip "sm_120";
    max_rows = 32, chip "sm_121";
    relu2_max_rows = 0, chip "sm_121";
    max_rows_per_expert = 2, chip "sm_121";
    group_min_rows = 2, chip "sm_121";
    fc1_split_k = 8, chip "sm_121";
    fc1_split_k_wide = 6, chip "sm_121";
    sk_cap_rows = 2, chip "sm_121";
    wide_min_blocks = 2, chip "sm_121";
    q7x_smem = 1, chip "sm_121";
    fast_math = 1, chip "sm_121";
    fused_gu_min_rows = 2, chip "sm_121";
    fc1_gu_min_blocks = 3, chip "sm_121";
    gu_par = 1, chip "sm_121";
    down_par = 1, chip "sm_121";
    fc1_par = 1, chip "sm_121";
    wide_par = 1, chip "sm_121";
    batch_sk_lo = 192, chip "sm_121";
    batch_sk_hi = 640, chip "sm_121";
}
/// Decode kernel defines that knobs set.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecKnobs {
    chunks: [Option<usize>; 2],
    evict: Option<usize>,
    k3_blk: Option<usize>,
    fc1_k3_blk: Option<usize>,
    fc1_gu_blk: Option<usize>,
    pmcgx_blk: Option<usize>,
    gen_blk: Option<usize>,
    wide_blk: Option<usize>,
    pub(crate) q7x_smem: bool,
    pub(crate) fast_math: bool,
    pub(crate) gu_par: bool,
    pub(crate) down_par: bool,
    pub(crate) fc1_par: bool,
    pub(crate) wide_par: bool,
    pub(crate) fused_gu_all: bool,
}
impl DecKnobs {
    pub(crate) fn read(tune: &DecodeMoeTune<'_>) -> Self {
        Self {
            chunks: [tune.chunk(), tune.compact_chunk().or(tune.chunk())],
            evict: tune.evict(),
            k3_blk: tune.k3_min_blocks(),
            fc1_k3_blk: tune.fc1_k3_min_blocks(),
            fc1_gu_blk: tune.fc1_gu_min_blocks(),
            pmcgx_blk: tune.pmcgx_min_blocks(),
            gen_blk: tune.gen_min_blocks(),
            wide_blk: tune.wide_min_blocks(),
            q7x_smem: tune.q7x_smem() != 0,
            fast_math: tune.fast_math() != 0,
            gu_par: tune.gu_par() != 0,
            down_par: tune.down_par() != 0,
            fc1_par: tune.fc1_par() != 0,
            wide_par: tune.wide_par() != 0,
            fused_gu_all: tune.fused_gu_books() != 0,
        }
    }
    /// The minimum-blocks define and knob of `p` as `kind`.
    fn blk(self, kind: usize, p: Pick) -> (&'static str, Option<usize>) {
        if kind == 4 {
            let wide = p.k2.is_none() || p.k2.is_some_and(|k2| k2 >= 8);
            let def = if wide {
                "DEC_FC1_GU_WIDE_BLK"
            } else {
                "DEC_FC1_GU_BLK"
            };
            return (def, self.fc1_gu_blk);
        }
        let wide = p.k2.is_some_and(|k2| k2 >= 6 && k2.is_multiple_of(2));
        let wide_or = |v: Option<usize>| v.or(self.wide_blk.filter(|_| wide));
        match (kind == 1, p.book, p.k2) {
            _ if p.k2_gen => ("DEC_GEN_BLK", self.gen_blk),
            (_, 0, None) | (_, 5, Some(10 | 12)) | (true, 3, Some(9)) => {
                ("DEC_GEN_BLK", self.gen_blk)
            }
            (true, 0 | 1 | 2 | 4, Some(8)) | (_, 2, None) => ("DEC_PMCGX_BLK", self.pmcgx_blk),
            (true, _, Some(_)) => ("DEC_FC1_K3_BLK", wide_or(self.fc1_k3_blk)),
            (_, 4 | 6, None) if kind == 2 => ("DEC_K3_BLK", wide_or(self.k3_blk)),
            (_, _, None) => ("DEC_PMUL1X_BLK", self.pmcgx_blk),
            (false, _, Some(_)) => ("DEC_K3_BLK", wide_or(self.k3_blk)),
        }
    }
    /// Appends the defines `p` reads as `kind`.
    fn push(self, kind: usize, p: Pick, defs: &mut Vec<(&'static str, usize)>) {
        if let (def, Some(v)) = self.blk(kind, p) {
            defs.push((def, v));
        }
        for (def, c) in std::iter::zip(["DEC_CHUNK", "DEC_COMPACT_CHUNK"], self.chunks) {
            defs.extend(c.filter(|_| kind == 1).map(|c| (def, c)));
        }
        if let Some(ev) = self.evict {
            defs.push(("DEC_EVICT", ev));
        }
        if self.q7x_smem && p.book == 6 {
            defs.push(("DEC_Q7X_SMEM", 1));
        }
        if self.fast_math && matches!(kind, 1 | 4) {
            defs.push(("DEC_FAST_MATH", 1));
        }
        let q7x = self.q7x_smem && p.book == 6;
        if self.gu_par && kind == 4 && q7x && p.k2.is_some_and(|k2| k2 <= 4) {
            defs.push(("DEC_GU_PAR", 1));
        }
        if self.down_par && kind == 2 && q7x && p.k2 == Some(4) {
            defs.push(("DEC_DOWN_PAR", 1));
        }
        if self.fc1_par && kind == 1 && q7x && p.k2.is_some_and(|k2| k2 <= 4) {
            defs.push(("DEC_FC1_PAR", 1));
        }
        if self.wide_par
            && q7x
            && p.k2 == Some(4)
            && ((kind == 4 && self.gu_par) || (kind == 2 && self.down_par))
        {
            defs.push(("DEC_WIDE_PAR", 1));
        }
    }
}
/// Effective decode `fc1_split_k` with CTA-target scaling and user flag.
pub(crate) fn decode_knob_sk(
    tree: &Tree,
    tgt: tessera_lower::module::Target<'_>,
    tune: &DecodeMoeTune<'_>,
    [ffn, rows, local, ex, mats]: [usize; 5],
    base_ctas: usize,
) -> (usize, bool) {
    let ks = ["fc1_split_k", "fc1_split_k_wide"];
    let u = any_knob_set(tree, "picked_trellis_decode", &ks, &tgt);
    let loc = rows.saturating_mul(local).div_ceil(ex.max(1));
    let raw = eff_split_k(tree, tgt, tune, base_ctas);
    (
        cta_target_sk([ffn, loc, local, mats], raw, tune.fc1_sk_target(), u),
        u,
    )
}
pub(crate) fn eff_split_k(
    tree: &Tree,
    tgt: tessera_lower::module::Target<'_>,
    tune: &DecodeMoeTune<'_>,
    base_ctas: usize,
) -> usize {
    if base_ctas > tune.wide_split_ctas()
        && tune.fc1_split_k_wide() > 0
        && tree
            .knobs
            .at("picked_trellis_decode", "fc1_split_k", &tgt)
            .is_none()
    {
        return tune.fc1_split_k_wide();
    }
    tune.fc1_split_k()
}
pub(crate) fn pick_split_k(
    tune: &DecodeMoeTune<'_>,
    [hidden, ffn, max_slots]: [usize; 3],
    knob_sk: usize,
) -> usize {
    let blk_per = hidden / BLOCK;
    if blk_per <= 1 {
        return 1;
    }
    let ctas = (ffn / BLOCK) * 2 * max_slots;
    let target = match knob_sk {
        0 if ctas <= tune.sk5_max_ctas() && blk_per >= tune.sk5_min_blocks() => 5,
        0 if ctas <= tune.sk4_max_ctas() => 4,
        0 if ctas <= tune.sk2_max_ctas() => 2,
        0 => 1,
        k => k,
    };
    let k_per = blk_per.div_ceil(target.min(blk_per));
    blk_per.div_ceil(k_per)
}
pub(crate) fn btab_chunk_words(grouped: bool) -> usize {
    if grouped { 512 } else { 64 }
}
/// Whether `rows` rows run grouped, and their weight slots.
pub(crate) fn decode_slots(
    tune: &DecodeMoeTune<'_>,
    rows: usize,
    total_rows: usize,
    count: usize,
) -> (bool, usize) {
    if tune.grouped() != 0 && rows >= tune.group_min_rows() {
        (true, max_tiles(total_rows, count, DEC_BM))
    } else {
        (false, total_rows)
    }
}
/// Hand entries by code: fc1, down_s, down_d names and smem.
macro_rules! dec_names {
    ($tag:literal) => {
        [
            concat!("dec_fc1_", $tag, "_v3"),
            concat!("dec_down_s_", $tag, "_v3"),
            concat!("dec_down_d_", $tag, "_v3"),
        ]
    };
}
macro_rules! dec_fast {
    ($(($book:literal, $k2:literal, $tag:literal, $wt:literal)),*) => {
        [$((($book, $k2), dec_names!($tag), dec_smem($wt))),*]
    };
}
type DecFast = ((u32, u32), [&'static str; 3], [usize; 3]);
const DEC_FAST: [DecFast; 24] = dec_fast![
    (0, 4, "k2_mcg", 1024),
    (0, 6, "k3_mcg", 1536),
    (0, 8, "k4_mcg", 2048),
    (1, 4, "k2_mul1", 1024),
    (1, 6, "k3_mul1", 1536),
    (1, 8, "k4_mul1", 2048),
    (2, 6, "k3_pmcgx", 1536),
    (2, 8, "k4_pmcgx", 2048),
    (3, 3, "k1p5_pmul1x_f16", 768),
    (3, 4, "k2_pmul1x_f16", 1024),
    (3, 6, "k3_pmul1x_f16", 1536),
    (3, 8, "k4_pmul1x_f16", 2048),
    (3, 9, "k4p5_pmul1x_f16", 2304),
    (4, 4, "k2_pmul1x", 1024),
    (4, 6, "k3_pmul1x", 1536),
    (4, 8, "k4_pmul1x", 2048),
    (5, 4, "k2_mul1_f16", 1024),
    (5, 6, "k3_mul1_f16", 1536),
    (5, 8, "k4_mul1_f16", 2048),
    (5, 10, "k5_mul1_f16", 2560),
    (5, 12, "k6_mul1_f16", 3072),
    (6, 3, "k0p75_q7x", 0),
    (6, 4, "k1_q7x", 0),
    (6, 5, "k1p25_q7x", 0)
];
const DEC_WIDE_GEN: [[&str; 3]; 3] = [
    dec_names!("k4p5_gen"),
    dec_names!("k5_gen"),
    dec_names!("k6_gen"),
];
/// Fallback entries with the one book each runs.
const DEC_FALLBACK: [(u32, [&str; 3]); 6] = [
    (0, dec_names!("k2_gen")),
    (1, dec_names!("mul1")),
    (2, dec_names!("pmcgx")),
    (4, dec_names!("pmul1x")),
    (6, dec_names!("q7x")),
    (0, dec_names!("gen")),
];
/// Entry `slot` (fc1, down_s, down_d) for `codes`.
pub(crate) fn dec_pick(slot: usize, codes: &[(u32, u32)]) -> Pick {
    let (k2, book) = codes[0];
    if codes.iter().all(|&c| c == (k2, book)) {
        for (code, names, smem) in DEC_FAST {
            if code == (book, k2) {
                return Pick::new(names[slot], smem[slot], book, Some(k2));
            }
        }
    }
    if let Some((_, idx, wt)) = wide_k2_def(codes) {
        return Pick::k2_gen(DEC_WIDE_GEN[idx][slot], dec_smem(wt)[slot]);
    }
    let smem = dec_smem(2048)[slot];
    if codes.iter().any(|&(k2, book)| is_k2_form(k2, book)) {
        return Pick::k2_gen(DEC_FALLBACK[0].1[slot], smem);
    }
    let one_book = |f: &(u32, _)| codes.iter().all(|&(_, b)| b == f.0);
    let idx = DEC_FALLBACK[1..5]
        .iter()
        .position(one_book)
        .map_or(5, |i| i + 1);
    let (book, names) = DEC_FALLBACK[idx];
    Pick::new(names[slot], smem, book, None)
}
pub(crate) fn push_dec_prune(defs: &mut Vec<(&'static str, usize)>, p: Pick) {
    defs.push(("DEC_ONLY_BOOK", p.book));
    if let Some(k2) = p.k2 {
        defs.push(("DEC_ONLY_K2", k2));
        if p.book != 6 && k2.is_multiple_of(2) {
            defs.push(("DEC_ONLY_K", k2 / 2));
        }
    }
}
fn dec_source(kind: usize, p: Pick, codes: &[(u32, u32)], knobs: DecKnobs) -> Source {
    let mut defs = vec![("DEC_ONLY_KIND", kind)];
    if p.k2_gen
        && let Some((def, _, _)) = wide_k2_def(codes)
    {
        defs.push((def, 1));
    }
    if p.k2_gen {
        defs.push(("DEC_ONLY_K2_GEN", 1));
    } else {
        push_dec_prune(&mut defs, p);
    }
    knobs.push(kind, p, &mut defs);
    moe_decode_source_with(p.entry, defs)
}

fn q7x_pick_smem(mut p: Pick, slot: usize, q7x_smem: bool) -> Pick {
    if q7x_smem
        && p.book == 6
        && let Some(k2) = p.k2
    {
        p.smem = dec_smem(128 * k2)[slot];
    }
    p
}
macro_rules! dec_gu_fast {
    ($(($book:literal, $k2:literal, $tag:literal, $wt:literal)),*) => {
        [$((($book, $k2), concat!("dec_fc1_gu_", $tag, "_v3"), dec_smem($wt)[0] + 96)),*]
    };
}
const DEC_GU_FAST: [((u32, u32), &str, usize); 22] = dec_gu_fast![
    (0, 4, "k2_mcg", 1024),
    (0, 6, "k3_mcg", 1536),
    (0, 8, "k4_mcg", 2048),
    (1, 4, "k2_mul1", 1024),
    (1, 6, "k3_mul1", 1536),
    (1, 8, "k4_mul1", 2048),
    (2, 6, "k3_pmcgx", 1536),
    (2, 8, "k4_pmcgx", 2048),
    (3, 3, "k1p5_pmul1x_f16", 768),
    (3, 4, "k2_pmul1x_f16", 1024),
    (3, 6, "k3_pmul1x_f16", 1536),
    (3, 8, "k4_pmul1x_f16", 2048),
    (3, 9, "k4p5_pmul1x_f16", 2304),
    (4, 4, "k2_pmul1x", 1024),
    (4, 6, "k3_pmul1x", 1536),
    (4, 8, "k4_pmul1x", 2048),
    (5, 4, "k2_mul1_f16", 1024),
    (5, 6, "k3_mul1_f16", 1536),
    (5, 8, "k4_mul1_f16", 2048),
    (6, 3, "k0p75_q7x", 384),
    (6, 4, "k1_q7x", 512),
    (6, 5, "k1p25_q7x", 640)
];
const DEC_GU_BOOK: [(u32, &str); 3] = [
    (1, "dec_fc1_gu_mul1_v3"),
    (2, "dec_fc1_gu_pmcgx_v3"),
    (4, "dec_fc1_gu_pmul1x_v3"),
];

pub(crate) fn fused_gu_pick(
    gk2: u32,
    gbook: u32,
    uk2: u32,
    ubook: u32,
    q7x_smem: bool,
    all_books: bool,
) -> Option<Pick> {
    if (gk2, gbook) != (uk2, ubook) {
        return None;
    }
    if gbook == 6 {
        if !q7x_smem {
            return None;
        }
    } else if !all_books {
        return None;
    }
    if gk2 != 0 {
        return DEC_GU_FAST
            .iter()
            .find(|&&(code, _, _)| code == (gbook, gk2))
            .map(|&(_, entry, smem)| Pick::new(entry, smem, gbook, Some(gk2)));
    }
    DEC_GU_BOOK
        .iter()
        .find(|&&(b, _)| b == gbook)
        .map(|&(_, entry)| Pick::new(entry, dec_smem(2048)[0] + 96, gbook, None))
}

fn fc1_pick(k: &DecFc1) -> Pick {
    if k.fused_gu
        && let Some(mut p) = fused_gu_pick(
            k.gk2,
            k.gbook,
            k.uk2,
            k.ubook,
            k.knobs.q7x_smem,
            k.knobs.fused_gu_all,
        )
    {
        if p.book == 6 && k.knobs.gu_par && k.gk2 <= 4 {
            let mult = if k.knobs.wide_par && k.gk2 == 4 { 4 } else { 2 };
            p.smem = (2048 + 2 * mult * 128 * k.gk2 as usize) * 4;
        }
        return p;
    }
    let mut p = q7x_pick_smem(
        dec_pick(0, &[(k.gk2, k.gbook), (k.uk2, k.ubook)]),
        0,
        k.knobs.q7x_smem,
    );
    if k.knobs.fc1_par && k.knobs.q7x_smem && p.book == 6 && k.gk2 <= 4 {
        p.smem = dec_smem(2 * 128 * k.gk2 as usize)[0];
    }
    p
}

/// Fused decode split-K rotated trellis gate, up, and SwiGLU prep.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_dec_fc1",
    order = Order::PerConfig,
    source = dec_source(if self.fused_gu { 4 } else { 1 }, fc1_pick(self), &[(self.gk2, self.gbook), (self.uk2, self.ubook)], self.knobs),
    launches = fc1_launches,
    load = fc1_load,
    load_key = tessera_lower::load_key((
        [self.rows, self.total_rows, self.hidden, self.ffn, self.count, self.repeat, self.max_slots, self.local_slots, self.split_k],
        (self.flags, self.fused_gu, self.knobs.q7x_smem, self.knobs.gu_par, self.knobs.fc1_par, self.knobs.wide_par, self.gate_form.name(), self.up_form.name()),
    )),
    sizes = [self.rows, self.hidden, self.ffn, self.split_k],
    work = self.max_slots * (2 - usize::from((self.flags & DEC_PLAIN_RELU2) != 0)) * self.hidden * self.ffn,
    accepts = fc1_accepts,
    emits = f32_only,
    needs = dtr_needs(fc1_pick(self).smem),
    unproven,
    pdl,
)]
pub(crate) struct DecFc1 {
    pub(crate) rows: usize,
    pub(crate) total_rows: usize,
    pub(crate) hidden: usize,
    pub(crate) ffn: usize,
    pub(crate) count: usize,
    pub(crate) repeat: usize,
    pub(crate) first: usize,
    pub(crate) scale_firsts: [usize; 5],
    pub(crate) max_slots: usize,
    pub(crate) local_slots: usize,
    pub(crate) split_k: usize,
    pub(crate) fused_gu: bool,
    pub(crate) gk2: u32,
    pub(crate) gbook: u32,
    pub(crate) uk2: u32,
    pub(crate) ubook: u32,
    pub(crate) flags: u32,
    pub(crate) up_cap: f32,
    pub(crate) gate_cap: f32,
    pub(crate) gate_form: &'static dyn Stored,
    pub(crate) up_form: &'static dyn Stored,
    pub(crate) knobs: DecKnobs,
}
fn fc1_accepts(k: &DecFc1, input: usize, form: &dyn Stored) -> bool {
    const SHIFTS: [(usize, u32); 5] = [
        (3, DEC_GSU_SHIFT),
        (4, DEC_GSV_SHIFT),
        (6, DEC_USU_SHIFT),
        (7, DEC_USV_SHIFT),
        (8, DEC_DSU_SHIFT),
    ];
    if let Some(&(_, s)) = SHIFTS.iter().find(|&&(i, _)| i == input) {
        return scale_accepts(k.flags, s, form);
    }
    match input {
        0 => x_accepts((k.flags & DEC_X_BF16) != 0, form),
        1 => form.name() == "u32",
        2 => form.name() == k.gate_form.name(),
        5 => form.name() == k.up_form.name(),
        9 if (k.flags & DEC_HAS_SIGNS_IN) != 0 => {
            x_accepts((k.flags & DEC_SIGNS_IN_BF16) != 0, form)
        }
        _ => false,
    }
}
fn fc1_launches(k: &DecFc1, step: &Step) -> Vec<Launch> {
    let scale_at = |read_idx: usize, sf_idx: usize, dim: usize| {
        Arg::at(step.reads[read_idx], k.scale_firsts[sf_idx] * dim)
    };
    let sg_idx = if (k.flags & DEC_HAS_SIGNS_IN) != 0 {
        9
    } else {
        0
    };
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        scale_at(3, 0, k.hidden),
        scale_at(4, 1, k.ffn),
        step.read(5),
        scale_at(6, 2, k.hidden),
        scale_at(7, 3, k.ffn),
        scale_at(8, 4, k.ffn),
        step.read(sg_idx),
        step.out(),
    ];
    if k.fused_gu {
        for n in [k.total_rows, k.hidden, k.ffn, k.count, k.repeat, k.first] {
            args.push(Arg::count(n));
        }
        args.extend([
            Arg::value(&k.flags),
            Arg::value(&k.up_cap),
            Arg::value(&k.gate_cap),
        ]);
        let shape = Shape::grid((k.ffn / BLOCK, k.max_slots), THREADS);
        return crate::one_launch(args, shape);
    }
    args.extend([step.out_at(1), step.out_at(2)]);
    let counts = [
        k.total_rows,
        k.hidden,
        k.ffn,
        k.count,
        k.repeat,
        k.first,
        k.split_k,
    ];
    args.extend(counts.map(Arg::count));
    args.extend(
        [k.gk2, k.gbook, k.uk2, k.ubook, k.flags]
            .iter()
            .map(Arg::value),
    );
    args.extend([Arg::value(&k.up_cap), Arg::value(&k.gate_cap)]);
    let mult = 2 - usize::from((k.flags & DEC_PLAIN_RELU2) != 0);
    let shape = Shape::grid(((k.ffn / BLOCK) * mult * k.split_k, k.max_slots), THREADS);
    crate::one_launch(args, shape)
}
fn fc1_load(k: &DecFc1, _: usize) -> Option<Load> {
    let x_elem = elem((k.flags & DEC_X_BF16) != 0);
    let x_rows = k.total_rows / k.repeat;
    let grouped = (k.flags & DEC_GROUPED) != 0;
    let plain = (k.flags & DEC_PLAIN_RELU2) != 0;
    let mats = if plain { 1 } else { 2 };
    let chunks = k.ffn / BLOCK;
    let bwords = btab_chunk_words(grouped);
    let slots = k.local_slots.min(k.max_slots).max(1);
    let gate_bytes = k.gate_form.bytes(slots * k.hidden * k.ffn) as f64;
    let up_bytes = k.up_form.bytes(slots * k.hidden * k.ffn) as f64;
    let ids_bytes = if grouped {
        4 * meta_len(k.total_rows, k.count, DEC_BM)
    } else {
        4 * k.total_rows
    };
    let mid_bytes = if k.fused_gu {
        0.0
    } else {
        (4 * mats * k.split_k * slots * k.ffn) as f64
    };
    let mid_dram = if plain { mid_bytes } else { 0.0 };
    let btab_bytes = (4 * slots * chunks * bwords) as f64;
    let su_bpe = scale_elem_bytes(k.flags, DEC_GSU_SHIFT)
        + if plain {
            0.0
        } else {
            scale_elem_bytes(k.flags, DEC_USU_SHIFT)
        };
    let sv_bpe = scale_elem_bytes(k.flags, DEC_GSV_SHIFT)
        + scale_elem_bytes(k.flags, DEC_DSU_SHIFT)
        + if plain {
            0.0
        } else {
            scale_elem_bytes(k.flags, DEC_USV_SHIFT)
        };
    let mut reads = vec![
        gate_bytes,
        (x_elem * x_rows * k.hidden) as f64,
        ids_bytes as f64,
        su_bpe * (slots * k.hidden) as f64,
        sv_bpe * (slots * k.ffn) as f64,
        mid_dram,
    ];
    if !plain {
        reads.push(up_bytes);
    }
    if (k.flags & DEC_HAS_SIGNS_IN) != 0 {
        let sg_elem = elem((k.flags & DEC_SIGNS_IN_BF16) != 0);
        reads.push((sg_elem * k.hidden) as f64);
    }
    // Grouped slots merge repeated experts into fewer CTAs.
    let active_slots = if grouped {
        (slots * 2 / 3).max(1)
    } else {
        slots
    };
    let cta_mats = if k.fused_gu { 1 } else { mats };
    let threads = chunks * cta_mats * k.split_k * active_slots * THREADS;
    let trips = (k.hidden / BLOCK).div_ceil(k.split_k) as f64;
    let mut load = Load {
        threads,
        group: THREADS,
        trips,
        reads,
        written: btab_bytes + mid_dram,
        flight: if grouped { 5.0 } else { 6.5 },
        group_bytes: fc1_pick(k).smem as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load.trip.loads = 1.0;
    load.trip.width = 4.0 + mid_bytes / (threads as f64 * trips).max(1.0);
    load.trip.held = 64.0;
    Some(load)
}
fn down_pick(k: &DecDown) -> Pick {
    let slot = 1 + usize::from(k.dual_ob);
    let mut p = q7x_pick_smem(dec_pick(slot, &[(k.dk2, k.dbook)]), slot, k.knobs.q7x_smem);
    if !k.dual_ob && k.knobs.down_par && k.knobs.q7x_smem && p.book == 6 && k.dk2 == 4 {
        let mult = if k.knobs.wide_par { 4 } else { 2 };
        let wt = mult * 128 * k.dk2 as usize;
        p.smem = (2 * wt + 2 * mult * 512) * 4 + 32;
    }
    p
}
/// Fused decode trellis down projection, rows or atomic mix.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_dec_down",
    source = dec_source(if self.dual_ob { 3 } else { 2 }, down_pick(self), &[(self.dk2, self.dbook)], self.knobs),
    order = if (self.flags & (DEC_NO_MIX | DEC_FIXED_MIX)) != 0 { Order::PerConfig } else { Order::Any },
    launches = down_launches,
    load = down_load,
    needs = dtr_needs(down_pick(self).smem),
    accepts = down_accepts,
    emits = x_accepts((self.flags & DEC_OUT_BF16) != 0, form),
    sizes = [self.rows, self.out_dim, self.ffn],
    work = self.max_slots * self.out_dim * self.ffn,
    load_key = tessera_lower::load_key((
        [self.rows, self.total_rows, self.out_dim, self.ffn, self.count, self.k_top, self.max_slots],
        (self.dual_ob, self.flags, self.knobs.q7x_smem, self.knobs.down_par, self.knobs.wide_par, self.down_form.name()),
    )),
    unproven,
    pdl,
)]
pub(crate) struct DecDown {
    pub(crate) rows: usize,
    pub(crate) total_rows: usize,
    pub(crate) out_dim: usize,
    pub(crate) ffn: usize,
    pub(crate) count: usize,
    pub(crate) k_top: usize,
    pub(crate) first: usize,
    pub(crate) sv_first: usize,
    pub(crate) max_slots: usize,
    pub(crate) dk2: u32,
    pub(crate) dbook: u32,
    pub(crate) dual_ob: bool,
    pub(crate) flags: u32,
    pub(crate) down_form: &'static dyn Stored,
    pub(crate) knobs: DecKnobs,
}

fn down_accepts(k: &DecDown, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (k.flags & DEC_HAS_SIGNS_OUT) != 0;
    match input {
        0 => form.name() == "f32",
        1 => form.name() == "u32",
        2 => form.name() == k.down_form.name(),
        3 => scale_accepts(k.flags, DEC_DSV_SHIFT, form),
        4 => x_accepts((k.flags & DEC_W_BF16) != 0, form),
        5 if has_sg => x_accepts((k.flags & DEC_SIGNS_OUT_BF16) != 0, form),
        _ => false,
    }
}

fn down_launches(k: &DecDown, step: &Step) -> Vec<Launch> {
    let has_sg = (k.flags & DEC_HAS_SIGNS_OUT) != 0;
    let fixed_mix = (k.flags & DEC_FIXED_MIX) != 0;
    let make_args = |flags: u32| {
        let mut a = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            Arg::at(step.reads[3], k.sv_first * k.out_dim),
            step.read(4),
            step.read(if has_sg { 5 } else { 0 }),
            step.out(),
            step.out_at(if fixed_mix { 1 } else { 0 }),
            step.out_at(if fixed_mix { 2 } else { 0 }),
        ];
        a.extend([k.total_rows, k.out_dim, k.ffn, k.count, k.k_top, k.first].map(Arg::count));
        a.extend([k.dk2, k.dbook, flags].iter().map(Arg::value));
        a
    };
    if (k.flags & (DEC_NO_MIX | DEC_FIXED_MIX)) != 0 {
        let n_ob = k.out_dim / BLOCK;
        let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
        return crate::one_launch(
            make_args(k.flags),
            Shape::grid((across, k.max_slots), THREADS),
        );
    }
    down_two_phase(
        k.rows,
        k.out_dim,
        k.max_slots,
        k.dual_ob,
        make_args(k.flags | DEC_ZERO_PHASE),
        make_args(k.flags),
    )
}
fn down_load(k: &DecDown, _: usize) -> Option<Load> {
    let n_ob = k.out_dim / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let grouped = (k.flags & DEC_GROUPED) != 0;
    let no_mix = (k.flags & DEC_NO_MIX) != 0;
    let chunks = k.ffn / BLOCK;
    let ids_bytes = if grouped {
        4 * meta_len(k.total_rows, k.count, DEC_BM)
    } else {
        4 * k.total_rows
    };
    let mut reads = vec![
        k.down_form.bytes(k.max_slots * k.out_dim * k.ffn) as f64,
        (4 * k.max_slots * chunks * btab_chunk_words(grouped)) as f64,
        ids_bytes as f64,
        scale_elem_bytes(k.flags, DEC_DSV_SHIFT) * (k.max_slots * k.out_dim) as f64,
    ];
    if !no_mix {
        reads.push((elem((k.flags & DEC_W_BF16) != 0) * k.total_rows) as f64);
    }
    if (k.flags & DEC_HAS_SIGNS_OUT) != 0 {
        let sg_elem = elem((k.flags & DEC_SIGNS_OUT_BF16) != 0);
        reads.push((sg_elem * k.out_dim) as f64);
    }
    let out_elem = elem((k.flags & DEC_OUT_BF16) != 0);
    let out_rows = if no_mix { k.total_rows } else { k.rows };
    let mut load = Load {
        threads: across * k.max_slots * THREADS,
        group: THREADS,
        trips: chunks as f64,
        reads,
        written: (out_elem * out_rows * k.out_dim) as f64,
        flight: 1024.0,
        group_bytes: down_pick(k).smem as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}
fn match_signs_in(tree: &Tree, x_t: T, hidden: usize) -> Option<(T, bool, T, bool)> {
    if tree.root(x_t) {
        return None;
    }
    let node = tree.node(x_t);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let &[a, b] = node.args.as_slice() else {
        return None;
    };
    for (src, vec) in [(a, b), (b, a)] {
        let vn = tree.node(vec);
        let sn = tree.node(src);
        if tree.leaf(vec)
            && vn.shape == [hidden]
            && matches!(vn.form.name(), "f32" | "bf16")
            && matches!(sn.form.name(), "f32" | "bf16")
            && tree.elements(src) == tree.elements(x_t)
        {
            return Some((src, sn.form.name() == "bf16", vec, vn.form.name() == "bf16"));
        }
    }
    None
}
pub(crate) struct MoeChain {
    /// The Mix weights. A plain chain repeats `down_reads[4]`.
    pub(crate) w_t: T,
    pub(crate) rows: usize,
    pub(crate) k_top: usize,
    pub(crate) out_dim: usize,
    pub(crate) total_rows: usize,
    pub(crate) coded: CodedChain,
    pub(crate) x_in: T,
    pub(crate) x_bf16: bool,
    pub(crate) signs_in: Option<(T, bool)>,
    pub(crate) pre_min: usize,
}

impl std::ops::Deref for MoeChain {
    type Target = CodedChain;
    fn deref(&self) -> &CodedChain {
        &self.coded
    }
}

impl MoeChain {
    /// The chain for `coded` with Mix weights `w_t`.
    pub(crate) fn new(tree: &Tree, coded: CodedChain, w_t: T, rows: usize, k_top: usize) -> Self {
        let ex = global_experts(tree, coded.down_reads[1], coded.down.count);
        let (gate_x, gate_k) = (coded.gate_reads[0], coded.gate.k);
        let (x_in, x_bf16, signs_in) = match match_signs_in(tree, gate_x, gate_k) {
            Some((src, src_bf16, vec, vec_bf16)) => (src, src_bf16, Some((vec, vec_bf16))),
            None => (gate_x, coded.gate.x_bf16, None),
        };
        MoeChain {
            w_t,
            rows,
            k_top,
            out_dim: coded.down.n,
            total_rows: rows * k_top,
            x_in,
            x_bf16,
            signs_in,
            pre_min: prefill_min_rows(tree, rows, ex),
            coded,
        }
    }
}

pub(crate) fn match_moe_chain(tree: &Tree, at: T) -> Option<MoeChain> {
    let MixSite {
        down_at,
        w_t,
        rows,
        k_top,
        out_dim,
        ..
    } = match_mix(tree, at)?;
    let coded = walk_chain(tree, down_at)?;
    let total_rows = rows * k_top;
    if coded.compute != Compute::Bf16 || (coded.down.n, coded.down.rows) != (out_dim, total_rows) {
        return None;
    }
    Some(MoeChain::new(tree, coded, w_t, rows, k_top))
}
/// True when `picked_trellis_decode` takes `rows` with `total_rows` routed.
pub(crate) fn decode_takes(tree: &Tree, rows: usize, total_rows: usize, experts: usize) -> bool {
    let tune = DecodeMoeTune::at(&tree.knobs, crate::plan_target(tree, rows));
    let max_rpe = tune.max_rows_per_expert();
    let rpe_cap =
        (rows > tune.rpe_cap_rows() && max_rpe > 0).then(|| experts.saturating_mul(max_rpe));
    rows > 0
        && rows <= tune.max_rows()
        && total_rows < prefill_min_rows(tree, rows, experts)
        && !rpe_cap.is_some_and(|cap| total_rows >= cap)
}
/// True when ReLU^2 decode leaves K2 plain forms to decode.
pub fn relu2_defers(tree: &Tree, rows: usize, total_rows: usize, experts: usize) -> bool {
    let tune = DecodeMoeTune::at(&tree.knobs, crate::plan_target(tree, rows));
    rows <= tune.relu2_max_rows() && decode_takes(tree, rows, total_rows, experts)
}
/// Fuses decode rotated trellis MoE stages through Mix.
fn propose_decode(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let Some(m) = match_moe_chain(tree, at) else {
        return propose_plain_decode(tree, at);
    };
    let tgt = crate::plan_target(tree, m.rows);
    let tune = DecodeMoeTune::at(&tree.knobs, tgt);
    let ex = global_experts(tree, m.down_reads[1], m.down.count);
    if !decode_takes(tree, m.rows, m.total_rows, ex) {
        return None;
    }
    let (grouped, max_slots) = decode_slots(&tune, m.rows, m.total_rows, m.down.count);
    let local_rows = m
        .total_rows
        .saturating_mul(m.down.count)
        .div_ceil(ex.max(1));
    let base_ctas = (m.gate.n / BLOCK) * 2 * max_slots;
    let dims = [m.gate.n, m.total_rows, m.down.count, ex, 2];
    let (knob_sk, u) = decode_knob_sk(tree, tgt, &tune, dims, base_ctas);
    let cap_sk = is_batched(tree) || (tune.sk_cap_rows() > 0 && m.rows >= tune.sk_cap_rows());
    let sk = batched_sk_cap(
        [m.gate.n, local_rows, m.down.count, max_slots, 2],
        [cap_sk, u],
        knob_sk,
        [tune.batch_sk_lo(), tune.batch_sk_hi()],
    );
    let exp_gu_ctas = (m.gate.n / BLOCK) * exp_active_tiles(local_rows, m.down.count, DEC_BM);
    let auto_gu = !u
        && tune.fused_gu_min_ctas() > 0
        && tune.fused_gu_min_rows().is_some_and(|v| m.rows >= v)
        && exp_gu_ctas >= tune.fused_gu_min_ctas()
        && fused_gu_pick(
            m.gk2,
            m.gbook,
            m.uk2,
            m.ubook,
            tune.q7x_smem() != 0,
            tune.fused_gu_books() != 0,
        )
        .is_some();
    let split_k = if auto_gu {
        1
    } else {
        sk.map_or(1, |(slots, k)| {
            pick_split_k(&tune, [m.gate.k, m.gate.n, slots], k)
        })
    };
    let sk_ways: Vec<usize> = if knob_sk > 0 || split_k == 1 {
        vec![split_k]
    } else {
        vec![1, split_k]
    };
    let w_bf16 = tree.node(m.w_t).form.name() == "bf16";
    let out_bf16 = tree.node(at).form.name() == "bf16";
    let chain = DecodeChain {
        chain: m,
        mix: Some((w_bf16, out_bf16)),
        grouped,
        max_slots,
        sk_ways,
    };
    Some(emit_decode_drafts(tree, chain, &tune))
}
cuda_rule!("picked_trellis_decode", propose_decode);
