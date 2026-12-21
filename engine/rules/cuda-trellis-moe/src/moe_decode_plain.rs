//! Fused CUDA decode rotated trellis MoE for non-gated ReLU^2 blocks.

use super::moe_decode::{
    DEC_BM, DEC_COMPACT_ONE, DEC_DOWN_COMPACT_ONE, DEC_DOWN_Y_BF16, DEC_DSU_SHIFT, DEC_DSV_SHIFT,
    DEC_FIXED_MIX, DEC_GATE_CLAMP, DEC_GATE_SOFTCAP, DEC_GROUPED, DEC_GSU_SHIFT, DEC_GSV_SHIFT,
    DEC_HAS_SIGNS_IN, DEC_HAS_SIGNS_OUT, DEC_INNER_BF16, DEC_NO_MIX, DEC_OUT_BF16, DEC_PLAIN_RELU2,
    DEC_SIGNS_IN_BF16, DEC_SIGNS_OUT_BF16, DEC_UP_CLAMP, DEC_UP_SOFTCAP, DEC_UP_Y_BF16,
    DEC_USU_SHIFT, DEC_USV_SHIFT, DEC_W_BF16, DEC_X_BF16, DEC_X_ROUND_BF16, DecDown, DecFc1,
    DecKnobs, DecodeMoeTune, MoeChain, btab_chunk_words, decode_slots, decode_takes, fused_gu_pick,
};
use super::{
    BLOCK, CodedChain, cast_kernel, coded_compute, group_draft, parse_trellis, scale_mode,
};
use tessera_device::trellis_form::{exp_active_tiles, global_experts};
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
    let sm = |t: T, shift: u32| scale_mode(tree.node(t).form.name()) << shift;
    let mut fc1_flags = bit(plain, DEC_PLAIN_RELU2)
        | bit(dc.grouped, DEC_GROUPED)
        | bit(c.x_bf16, DEC_X_BF16)
        | bit(c.down.x_bf16, DEC_INNER_BF16)
        | bit(compact_one, DEC_COMPACT_ONE)
        | sm(c.gate_reads[3], DEC_GSU_SHIFT)
        | sm(c.gate_reads[4], DEC_GSV_SHIFT)
        | sm(c.up_reads[3], DEC_USU_SHIFT)
        | sm(c.up_reads[4], DEC_USV_SHIFT)
        | sm(c.down_reads[3], DEC_DSU_SHIFT);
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
        | bit(matches!(dc.mix, Some((true, _))), DEC_W_BF16)
        | sm(c.down_reads[4], DEC_DSV_SHIFT);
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
        dual_ob: tune.dual_ob_min_rows().is_some_and(|v| c.rows >= v),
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
        let local_rows = c
            .total_rows
            .saturating_mul(d.count)
            .div_ceil(global_experts(tree, c.down_reads[1], d.count).max(1));
        let exp_gu_ctas = chunks * exp_active_tiles(local_rows, d.count, DEC_BM);
        let fused_gu = !plain
            && sk == 1
            && fused_gu_pick(
                c.gk2,
                c.gbook,
                c.uk2,
                c.ubook,
                knobs.q7x_smem,
                knobs.fused_gu_all,
            )
            .is_some()
            && tune.fused_gu_min_rows().is_some_and(|v| c.rows >= v)
            && exp_gu_ctas >= tune.fused_gu_min_ctas();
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
            local_slots: dc
                .max_slots
                .saturating_mul(d.count)
                .div_ceil(global_experts(tree, c.down_reads[1], d.count).max(1))
                .min(dc.max_slots)
                .max(1),
            split_k: sk,
            fused_gu,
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
        let mut fc1_draft = Draft::new(fc1, fc1_reads, btab_len);
        if !fused_gu {
            fc1_draft = fc1_draft
                .scratch(mats * sk * c.total_rows * c.gate.n)
                .counters(dc.max_slots * chunks);
        }
        drafts.push(fc1_draft.choice(way));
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

fn pick_plain_split_k(
    tune: &DecodeMoeTune<'_>,
    [hidden, ffn, max_slots]: [usize; 3],
    knob_sk: usize,
) -> usize {
    let blk_per = hidden / BLOCK;
    if blk_per <= 1 {
        return 1;
    }
    if knob_sk > 0 {
        let k_per = blk_per.div_ceil(knob_sk.min(blk_per));
        return blk_per.div_ceil(k_per);
    }
    let base_ctas = (ffn / BLOCK) * max_slots;
    let target = if base_ctas <= tune.plain_sk8_max_ctas() {
        8
    } else if base_ctas <= tune.plain_sk4_max_ctas() {
        4
    } else {
        2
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
    let tgt = crate::plan_target(tree, rows);
    let tune = DecodeMoeTune::at(&tree.knobs, tgt);
    if !decode_takes(tree, rows, down.rows, ex) {
        return None;
    }
    if coded_compute(tree, at, down_reads.get(5).copied()) != Some(Compute::Bf16)
        || coded_compute(tree, up_t, None) != Some(Compute::Bf16)
    {
        return None;
    }

    let (grouped, max_slots) = decode_slots(&tune, rows, total_rows, down.count);
    let base_ctas = (up.n / BLOCK) * max_slots;
    let dims = [up.n, total_rows, down.count, ex, 1];
    let (knob_sk, _) = super::moe_decode::decode_knob_sk(tree, tgt, &tune, dims, base_ctas);
    let split_k = pick_plain_split_k(&tune, [up.k, up.n, max_slots], knob_sk);
    let w_t = down_reads[4];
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
    let chain = DecodeChain {
        chain: MoeChain::new(tree, coded, w_t, rows, k_top),
        mix: None,
        grouped,
        max_slots,
        sk_ways: vec![split_k],
    };
    Some(emit_decode_drafts(tree, chain, &tune))
}
