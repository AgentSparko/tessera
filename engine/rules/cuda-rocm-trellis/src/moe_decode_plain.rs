//! Fused CUDA decode rotated trellis MoE for non-gated ReLU^2 blocks.

use super::chain::CodedChain;
use super::moe::{coded_compute, group_draft, parse_trellis, prefill_min_rows};
use super::moe_decode::{
    DEC_BM, DEC_COMPACT_ONE, DEC_DOWN_COMPACT_ONE, DEC_DOWN_Y_BF16, DEC_FIXED_MIX, DEC_GATE_CLAMP,
    DEC_GATE_SOFTCAP, DEC_GROUPED, DEC_HAS_SIGNS_IN, DEC_HAS_SIGNS_OUT, DEC_INNER_BF16, DEC_NO_MIX,
    DEC_OUT_BF16, DEC_PLAIN_RELU2, DEC_SIGNS_IN_BF16, DEC_SIGNS_OUT_BF16, DEC_UP_CLAMP,
    DEC_UP_SOFTCAP, DEC_UP_Y_BF16, DEC_W_BF16, DEC_X_BF16, DEC_X_ROUND_BF16, DecDown, DecFc1,
    DecKnobs, DecodeMoeTune, MoeChain, btab_chunk_words, decode_slots, match_signs_in,
};
use super::{BLOCK, cast_kernel};
use tessera_linear::trellis_form::global_experts;
use tessera_lower::sites::Coded;
use tessera_lower::{Compute, Draft, Read, T, Tree};

pub(crate) struct DecodeChain {
    pub(crate) chain: MoeChain,
    /// Mix weight and output BF16 flags. `None` is plain.
    pub(crate) mix: Option<(bool, bool)>,
    pub(crate) grouped: bool,
    pub(crate) max_slots: usize,
    pub(crate) sk_ways: Vec<usize>,
}

pub(crate) fn emit_decode_drafts(tree: &Tree, dc: DecodeChain, tune: &DecodeMoeTune) -> Vec<Draft> {
    let c = &dc.chain;
    let plain = dc.mix.is_none();
    let bit = |on: bool, f: u32| if on { f } else { 0 };
    let compact_one = tune.compact_one() != 0;
    let mut fc1_flags = bit(plain, DEC_PLAIN_RELU2)
        | bit(dc.grouped, DEC_GROUPED)
        | bit(c.x_bf16, DEC_X_BF16)
        | bit(c.down.x_bf16, DEC_INNER_BF16)
        | bit(compact_one, DEC_COMPACT_ONE);
    if let Some((_, sg_bf16)) = c.signs_in {
        fc1_flags |= DEC_HAS_SIGNS_IN
            | bit(sg_bf16, DEC_SIGNS_IN_BF16)
            | bit(c.gate.x_bf16, DEC_X_ROUND_BF16);
    }
    if !plain {
        fc1_flags |= bit(c.up.post == 3, DEC_UP_SOFTCAP)
            | bit(c.up.post == 6, DEC_UP_CLAMP)
            | bit(c.gate.o_bf16, DEC_UP_Y_BF16)
            | bit(c.gate.post == 4, DEC_GATE_SOFTCAP)
            | bit(c.gate.post == 7, DEC_GATE_CLAMP);
    }

    let atomic = !plain && tune.atomic_mix() != 0;
    let fixed_mix = !plain && !atomic;
    let out_bf16 = matches!(dc.mix, Some((_, true)));
    let down_flags = bit(plain, DEC_NO_MIX)
        | bit(fixed_mix, DEC_FIXED_MIX)
        | bit(compact_one, DEC_DOWN_COMPACT_ONE)
        | bit(dc.grouped, DEC_GROUPED)
        | bit(c.down.post == 1, DEC_HAS_SIGNS_OUT)
        | bit(c.down.post == 1 && c.down.o_bf16, DEC_SIGNS_OUT_BF16)
        | bit(c.down.y_bf16, DEC_DOWN_Y_BF16)
        | bit(
            (plain && c.down.y_bf16) || (fixed_mix && out_bf16),
            DEC_OUT_BF16,
        )
        | bit(matches!(dc.mix, Some((true, _))), DEC_W_BF16);
    let out_len = if plain {
        c.total_rows * c.out_dim
    } else {
        c.rows * c.out_dim
    };
    let pick_len = if c.down.y_bf16 {
        (c.total_rows * c.out_dim).div_ceil(2)
    } else {
        c.total_rows * c.out_dim
    };
    let cast_bf16 = atomic && out_bf16;

    let mut base_fc1_reads = vec![
        Read::Node(c.x_in),
        Read::Node(c.down_reads[2]),
        Read::Node(c.gate_reads[1]),
        Read::Node(c.gate_reads[3]),
        Read::Node(c.gate_reads[4]),
        Read::Node(c.up_reads[1]),
        Read::Node(c.up_reads[3]),
        Read::Node(c.up_reads[4]),
        Read::Node(c.down_reads[3]),
    ];
    if let Some((sg_t, _)) = c.signs_in {
        base_fc1_reads.push(Read::Node(sg_t));
    }
    let mut base_down_reads = vec![
        Read::Draft(0),
        Read::Node(c.down_reads[2]),
        Read::Node(c.down_reads[1]),
        Read::Node(c.down_reads[4]),
        Read::Node(c.w_t),
    ];
    if c.down.post == 1 {
        base_down_reads.push(Read::Node(c.down_reads[5]));
    }

    let knobs = DecKnobs::read(tune);
    let down_k = DecDown {
        rows: c.rows,
        total_rows: c.total_rows,
        out_dim: c.out_dim,
        ffn: c.down.k,
        count: c.down.count,
        k_top: c.k_top,
        first: c.down.first,
        sv_first: c.down.sv_first,
        max_slots: dc.max_slots,
        dk2: c.dk2,
        dbook: c.dbook,
        dual_ob: c.rows >= tune.dual_ob_min_rows(),
        flags: down_flags,
        down_form: c.down.form,
        knobs,
    };

    let chunks = c.gate.n / BLOCK;
    let btab_len = dc.max_slots * chunks * btab_chunk_words(dc.grouped);
    let mats = if plain { 1 } else { 2 };
    let mut drafts = Vec::with_capacity(4 * dc.sk_ways.len());
    for (way, &sk) in dc.sk_ways.iter().enumerate() {
        let mut local = 0usize;
        let ids_read = if dc.grouped {
            drafts.push(group_draft(tree, &c.down, c.down_reads[2], DEC_BM).choice(way));
            local += 1;
            Read::Draft(0)
        } else {
            Read::Node(c.down_reads[2])
        };

        let fc1_idx = local;
        let mut fc1_reads = base_fc1_reads.clone();
        fc1_reads[1] = ids_read;
        let (g, u, d) = (c.gate, c.up, c.down);
        let fc1 = DecFc1 {
            rows: c.rows,
            total_rows: c.total_rows,
            hidden: g.k,
            ffn: g.n,
            count: d.count,
            repeat: g.repeat,
            first: d.first,
            scale_firsts: [g.su_first, g.sv_first, u.su_first, u.sv_first, d.su_first],
            max_slots: dc.max_slots,
            split_k: sk,
            gk2: c.gk2,
            gbook: c.gbook,
            uk2: c.uk2,
            ubook: c.ubook,
            flags: fc1_flags,
            up_cap: if plain { 0.0 } else { c.up.cap },
            gate_cap: if plain { 0.0 } else { c.gate.cap },
            gate_form: c.gate.form,
            up_form: c.up.form,
            knobs,
        };
        drafts.push(
            Draft::new(fc1, fc1_reads, btab_len)
                .scratch(mats * sk * c.total_rows * c.gate.n)
                .counters(dc.max_slots * chunks)
                .choice(way),
        );
        local += 1;

        let down_idx = local;
        let mut down_reads = base_down_reads.clone();
        down_reads[0] = Read::Draft(fc1_idx);
        down_reads[1] = ids_read;
        let mut down_draft = Draft::new(down_k, down_reads, out_len);
        if fixed_mix {
            down_draft = down_draft
                .scratch(pick_len)
                .counters(c.rows * (c.out_dim / BLOCK));
        }
        drafts.push(down_draft.choice(way));

        if cast_bf16 {
            let cast = cast_kernel(tree, out_len, c.rows);
            let draft = Draft::new(cast, [Read::Draft(down_idx)], out_len);
            drafts.push(draft.choice(way));
        }
    }
    drafts
}

fn pick_plain_split_k(hidden: usize, ffn: usize, max_slots: usize, knob_sk: usize) -> usize {
    let blk_per = hidden / BLOCK;
    if blk_per <= 1 {
        return 1;
    }
    if knob_sk > 0 {
        let k_per = blk_per.div_ceil(knob_sk.min(blk_per));
        return blk_per.div_ceil(k_per);
    }
    let base_ctas = (ffn / BLOCK) * max_slots;
    let target = match base_ctas {
        ..=640 => 8,
        641..=1280 => 4,
        _ => 2,
    };
    [2, 4, 8]
        .into_iter()
        .rfind(|&sk| sk <= target && blk_per >= sk * 2 && blk_per.is_multiple_of(sk))
        .unwrap_or(1)
}

/// Fuses non-gated decode rotated trellis `up(relu^2) -> down(+signs_out)`.
pub(crate) fn propose_plain_decode(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (down, down_reads) = Coded::find_capped(tree, at, BLOCK)?;
    let (dk2, dbook) = parse_trellis(&down)?;
    if !down.turned || !matches!(down.post, 0 | 1) || down.repeat != 1 {
        return None;
    }
    let up_t = down_reads[0];
    if tree.root(up_t) {
        return None;
    }
    let (up, up_reads) = Coded::find_capped(tree, up_t, BLOCK)?;
    let (uk2, ubook) = parse_trellis(&up)?;
    if !up.turned
        || up.post != 5
        || up.repeat <= 1
        || !up.rows.is_multiple_of(up.repeat)
        || (up.rows, up.n, up.count, up.first, up_reads[2])
            != (down.rows, down.k, down.count, down.first, down_reads[2])
    {
        return None;
    }
    let total_rows = down.rows;
    let k_top = up.repeat;
    let rows = total_rows / k_top;
    let ex = global_experts(tree, down_reads[1], down.count);
    let pre_min = prefill_min_rows(tree, rows, ex);
    let tgt = crate::plan_target(tree, rows);
    let tune = DecodeMoeTune::at(&tree.knobs, tgt);
    let max_rpe = tune.max_rows_per_expert();
    let rpe_cap = (rows > 8 && max_rpe > 0).then(|| ex.saturating_mul(max_rpe));
    if rows == 0
        || rows > tune.max_rows()
        || down.rows >= pre_min
        || rpe_cap.is_some_and(|cap| down.rows >= cap)
    {
        return None;
    }
    if coded_compute(tree, at, down_reads.get(5).copied()) != Some(Compute::Bf16)
        || coded_compute(tree, up_t, None) != Some(Compute::Bf16)
    {
        return None;
    }

    let (x_in, x_bf16, signs_in) = match match_signs_in(tree, up_reads[0], up.k) {
        Some((src, src_bf16, vec, vec_bf16)) => (src, src_bf16, Some((vec, vec_bf16))),
        None => (up_reads[0], up.x_bf16, None),
    };
    let (grouped, max_slots) = decode_slots(&tune, rows, total_rows, down.count);
    let base_ctas = (up.n / BLOCK) * max_slots;
    let dims = [up.n, total_rows, down.count, ex, 1];
    let (knob_sk, _) = super::moe_decode::decode_knob_sk(tree, tgt, &tune, dims, base_ctas);
    let split_k = pick_plain_split_k(up.k, up.n, max_slots, knob_sk);
    let (w_t, out_dim) = (down_reads[4], down.n);
    let coded = CodedChain {
        down,
        down_reads,
        dk2,
        dbook,
        gate: up,
        gate_reads: up_reads.clone(),
        gk2: uk2,
        gbook: ubook,
        up,
        up_reads,
        uk2,
        ubook,
        compute: Compute::Bf16,
    };
    let chain = MoeChain {
        w_t,
        rows,
        k_top,
        out_dim,
        total_rows,
        coded,
        x_in,
        x_bf16,
        signs_in,
        pre_min,
    };
    let chain = DecodeChain {
        chain,
        mix: None,
        grouped,
        max_slots,
        sk_ways: vec![split_k],
    };
    Some(emit_decode_drafts(tree, chain, &tune))
}
