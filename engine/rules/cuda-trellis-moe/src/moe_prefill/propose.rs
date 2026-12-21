//! Plans the fused trellis MoE prefill rule.

use super::*;

const PF_X_ROUND_BF16: u32 = 1 << 3;
const PF_UP_SOFTCAP: u32 = 1 << 0;
const PF_UP_Y_BF16: u32 = 1 << 1;
const PF_GATE_SOFTCAP: u32 = 1 << 2;
const PF_INNER_BF16: u32 = 1 << 3;
const PF_UP_CLAMP: u32 = 1 << 4;
const PF_GATE_CLAMP: u32 = 1 << 5;
const PF_DOWN_Y_BF16: u32 = 1 << 2;
const PF_F16_PICK: u32 = 1 << 9;

fn bit(cond: bool, mask: u32) -> u32 {
    if cond { mask } else { 0 }
}

/// Fuses prefill rotated trellis MoE with Mix.
pub(super) fn propose_moe_prefill(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let m = crate::moe_decode::match_moe_chain(tree, at)?;
    // Mixed wide FC1 needs local memory. Keep projections separate.
    if (m.gk2 >= 9 || m.uk2 >= 9) && (m.gk2, m.gbook) != (m.uk2, m.ubook) {
        return None;
    }
    let tgt = crate::plan_target(tree, m.rows);
    let tune = PrefillMoeTune::at(&tree.knobs, tgt);
    let act = tree.act_dtypes.moe;
    let fp8_cost =
        sm_arch(&tree.chip).is_some_and(|v| v >= 120) && act != tessera_lower::form::ActDtype::Fp16;
    let allow_f16 = tune.mx8_f16() != 0
        && (!matches!(m.gbook, 3 | 5) && !matches!(m.ubook, 3 | 5)
            || (m.gk2, m.gbook) == (m.uk2, m.ubook));
    let codes = [(m.gk2, m.gbook), (m.uk2, m.ubook), (m.dk2, m.dbook)];
    let mx8 = fp8_cost && pf_mx8_codes(&codes, allow_f16);
    let q7x_act = if mx8 && codes.iter().all(|&(_, b)| is_q7x(b)) {
        match act {
            tessera_lower::form::ActDtype::Fp4 => 1u8,
            tessera_lower::form::ActDtype::Int8 => 2u8,
            _ => 0u8,
        }
    } else {
        0u8
    };
    let set_in = |kernel, k| tree.knobs.lookup_at(kernel, k, &tgt).is_some();
    let is_set = |k| set_in("picked_trellis_moe_prefill", k);
    let rpe = if mx8 {
        tune.min_rows_per_expert()
    } else {
        tune.min_rows_per_expert_f16(|| tune.min_rows_per_expert())
    };
    let ex = global_experts(tree, m.down_reads[1], m.down.count);
    let mut pre_min = m.pre_min;
    let user_min = ["pre_min_rows", "pre_min_rows_per_expert"].map(|k| set_in("picked_trellis", k));
    if rpe > 0 && user_min == [false; 2] {
        pre_min = ex * rpe;
    }
    if m.total_rows < pre_min || m.gate.rows <= m.gate.repeat {
        return None;
    }
    let sm = |t: T, shift: u32| scale_mode(tree.node(t).form.name()) << shift;
    let mut prep_flags = bit(m.x_bf16, PF_X_BF16)
        | sm(m.gate_reads[3], PF_GSU_SHIFT)
        | sm(m.up_reads[3], PF_USU_SHIFT);
    let mut prep_reads = vec![
        Read::Node(m.x_in),
        Read::Draft(0),
        Read::Node(m.gate_reads[3]),
        Read::Node(m.up_reads[3]),
    ];
    if let Some((vec, sg_bf16)) = m.signs_in {
        prep_flags |=
            PF_HAS_SIGNS_IN | bit(sg_bf16, PF_SIGNS_IN_BF16) | bit(m.gate.x_bf16, PF_X_ROUND_BF16);
        prep_reads.push(Read::Node(vec));
    }
    let fc1_flags = match m.up.post {
        3 => PF_UP_SOFTCAP,
        6 => PF_UP_CLAMP,
        _ => 0,
    } | match m.gate.post {
        4 => PF_GATE_SOFTCAP,
        7 => PF_GATE_CLAMP,
        _ => 0,
    } | bit(m.gate.o_bf16, PF_UP_Y_BF16)
        | bit(m.down.x_bf16, PF_INNER_BF16)
        | sm(m.gate_reads[4], PF_GSV_SHIFT)
        | sm(m.up_reads[4], PF_USV_SHIFT)
        | sm(m.down_reads[3], PF_DSU_SHIFT);
    // Ordered mode sums picks in route order when L2 fits.
    let (out_len, out_bf16) = (m.rows * m.out_dim, tree.node(at).form.name() == "bf16");
    let has_fast =
        !mx8_codes(&[(m.gk2, m.gbook)]) || PF_FAST.iter().any(|f| f.0 == (m.gbook, m.gk2));
    let can_fuse =
        has_fast && m.gk2 != 0 && (m.gk2 <= 8 || mx8) && m.gk2 == m.uk2 && m.gbook == m.ubook;
    let ffn_ok = (tune.f2_ffn_min()..=tune.f2_ffn_max()).contains(&m.gate.n);
    let x_bytes = (m.total_rows / m.gate.repeat) * m.gate.k * elem(m.x_bf16);
    let f2_ok = can_fuse && ffn_ok;
    let base_lim = if f2_ok {
        tune.bm_cap_f2_rpe()
    } else {
        tune.bm_cap_rpe()
    };
    let f16_hi = tune.fuse_f16_max_rpe();
    let bm_lim = f16_hi.map_or(base_lim, |v| base_lim.min(v));
    // q7x two-way fc1 spills, so it stays on fc1f1.
    let q7x_ok = !is_q7x(m.gbook);
    let hi = ex.saturating_mul(tune.fuse_max_rpe());
    let mx8_f2 = mx8
        && f2_ok
        && q7x_ok
        && x_bytes <= (tune.f2_x_max_mb() << 20)
        && m.total_rows >= ex.saturating_mul(tune.f2_min_rpe())
        && m.total_rows <= hi;
    let (bm16_u, bm32_u) = (is_set("bm16_max_rpe"), is_set("bm32_max_rpe"));
    if let Some(v) = tune.bm()
        && !matches!(v, 16 | 32 | 64 | PF_WG2_BM)
    {
        return Some(Err(format!("bm={v} (requires 16, 32, 64 or {PF_WG2_BM})")));
    }
    let bm16_lim = if !bm16_u && mx8_f2 {
        tune.bm16_max_rpe().min(3)
    } else {
        tune.bm16_max_rpe()
    };
    let bm_base = pick_pf_bm(
        [m.total_rows, ex, bm_lim],
        [mx8, is_batched(tree), bm16_u, bm32_u, mx8_f2],
        tune.bm(),
        [
            bm16_lim,
            tune.bm32_max_rpe(),
            tune.batch_bm16_max_rpe(),
            tune.batch_bm32_max_rpe(),
        ],
    );
    // Non-MX8 layers cap bm=128 at 64.
    let want_bm128 = tune.bm() == Some(PF_WG2_BM)
        || (tune.bm().is_none()
            && !is_batched(tree)
            && tune.bm128_min_rpe() > 0
            && m.total_rows >= ex.saturating_mul(tune.bm128_min_rpe()));
    let bm = if mx8 && want_bm128 {
        PF_WG2_BM
    } else {
        bm_base
    };
    let wg2 = mx8 && bm == PF_WG2_BM;
    let evict = tune.evict().map(|v| v as u8);
    let base = |flags, min_blocks, evict| PfBase {
        rows: m.total_rows,
        count: m.down.count,
        first: m.down.first,
        bm,
        mx8,
        q7x_act,
        down_opts: 0,
        flags,
        min_blocks,
        evict,
    };
    let (_, packed_rows, _) = routed_shape(base(0, None, None), ex);
    let down_pre = (if mx8 { 1 } else { 2 }) * packed_rows * m.down.k;
    let pick_ok = m.total_rows.saturating_mul(BLOCK * 4) <= (tune.ordered_max_mb() << 20);
    let auto_ord = mx8 && out_bf16 && down_pre < (16 << 20) && pick_ok;
    let order = tune.ordered().map_or(auto_ord, |v| v != 0);
    let mut down_flags = bit(m.down.y_bf16, PF_DOWN_Y_BF16)
        | bit(tree.node(m.w_t).form.name() == "bf16", PF_W_BF16)
        | bit(order, PF_ORDER | bit(out_bf16, PF_OUT_BF16))
        | sm(m.down_reads[4], PF_DSV_SHIFT);
    let mut down_step_reads = vec![
        Read::Draft(2),
        Read::Draft(0),
        Read::Node(m.down_reads[1]),
        Read::Node(m.down_reads[4]),
        Read::Node(m.w_t),
    ];
    if m.down.post == 1 {
        down_flags |= PF_HAS_SIGNS_OUT | bit(m.down.o_bf16, PF_SIGNS_OUT_BF16);
        down_step_reads.push(Read::Node(m.down_reads[5]));
    }
    let sw_set = is_set("down_swizzle");
    let sm90 = sm_arch(&tree.chip).is_some_and(|v| v >= 90);
    let down_acc = if sm90 && !order { tune.down_acc() } else { 0 };
    let bf16_direct = down_acc == 2 && out_bf16;
    let can_fcast = !order && !bf16_direct && tune.fused_cast() != 0;
    let f16_pick_want = down_acc == 1 && can_fcast;
    let single_ob_k = m.down.k <= tune.single_ob_max_k();
    let single_ob_l2 = tune.single_ob_max_mb() > 0 && down_pre <= (tune.single_ob_max_mb() << 20);
    let single_ob = can_fcast && mx8 && (single_ob_k || single_ob_l2) && tune.down_swizzle() > 0;
    let dual_ob = wg2 || tune.dual_ob().map_or(!order && !single_ob, |v| v != 0);
    let d3 = (!mx8 && bm <= 32 && m.dk2 == 3).then_some(3);
    let down_min_blocks = tune.down_min_blocks().map(|v| v as u32).or(d3);
    let dn1_blk = tune.dn1_min_blocks().filter(|_| !dual_ob).map(|v| v as u32);
    let mut down_swizzle = if order { 0 } else { tune.down_swizzle() as u32 };
    let sw_mb = if !mx8 {
        tune.swizzle_wide_mb_f16()
    } else {
        tune.swizzle_wide_mb()
    };
    let pick_bpe = if f16_pick_want || bf16_direct { 2 } else { 4 };
    let ob_bytes = m.rows * BLOCK * pick_bpe * (1 + usize::from(dual_ob));
    if !sw_set && down_swizzle == 1 {
        if !dual_ob && single_ob && single_ob_k {
            let want = tune.single_ob_swizzle();
            let pick_cap = ((tune.single_ob_pick_mb() << 20) / ob_bytes.max(1)).max(1);
            let l2_bytes = tune.single_ob_l2_mb() << 20;
            let l2_cap = if l2_bytes > 0 && down_pre < l2_bytes {
                ((l2_bytes - down_pre) / ob_bytes.max(1)).max(2)
            } else {
                want
            };
            down_swizzle = want.min(pick_cap).min(l2_cap) as u32;
        } else if down_pre > (sw_mb << 20) {
            down_swizzle = if !mx8 {
                tune.wide_swizzle_f16()
            } else {
                tune.wide_swizzle()
            } as u32;
        }
    }
    let fc_set = is_set("fused_cast");
    let fc_active = ob_bytes * (down_swizzle as usize).max(1);
    let fused_cast = can_fcast && (fc_set || (down_swizzle > 0 && fc_active <= (16 << 20)));
    let f16_pick = f16_pick_want && fused_cast;
    if fused_cast {
        down_flags |= PF_FCAST | bit(out_bf16, PF_OUT_BF16) | bit(f16_pick, PF_F16_PICK);
    } else if bf16_direct {
        down_flags |= PF_BF16_DIRECT | PF_OUT_BF16;
    }
    let pre_bytes = 2 * pre_len(m.total_rows, m.down.count, m.gate.k, bm, mx8) * 4;
    let wide_fuse = mx8 && m.total_rows <= ex.saturating_mul(tune.fuse_wide_max_rpe());
    let can_dual_c = q7x_ok && bm <= 32 && m.gate.n >= 256 && (m.gk2 <= 4 || (mx8 && m.gk2 <= 9));
    let x_ok = x_bytes <= (tune.fuse_x_max_mb() << 20);
    let fuse_ok =
        (m.gate.n <= 512 || wide_fuse) && x_ok && pre_bytes >= (tune.fuse_pre_min_mb() << 20);
    let max_fuse = 1 + u8::from(can_dual_c);
    let auto_ways = if (bm == 16 || m.gate.n > 512) && mx8 {
        1
    } else {
        max_fuse
    };
    let rpe_ok = if mx8 {
        m.total_rows <= hi && (q7x_ok || tune.fuse_q7x() != 0)
    } else {
        f16_hi.is_none_or(|v| m.total_rows <= ex.saturating_mul(v))
    };
    let auto_f = u8::from(fuse_ok && rpe_ok) * auto_ways;
    let set = tune.fuse_prep().filter(|_| can_fuse && !wg2);
    if let Some(v) = set
        && v > usize::from(max_fuse)
    {
        return Some(Err(format!(
            "fuse_prep={v} (this layer fuses at most {max_fuse} ways)"
        )));
    }
    let fuse_prep = if wg2 {
        0
    } else {
        u8::from(can_fuse) * set.map_or(auto_f, |v| v as u8)
    };
    let fused = fuse_prep != 0;
    let q7x_smem = mx8
        && !wg2
        && !fused
        && bm <= tune.q7x_smem_max_bm()
        && codes.iter().all(|&(_, b)| is_q7x(b));
    let q7x_fc1_blk = (q7x_smem && bm <= 32)
        .then(|| tune.q7x_fc1_blocks().map(|v| v as u32))
        .flatten();
    let f3 =
        (!mx8 && bm <= 32 && !fused && m.gk2 == 3 && m.uk2 == 3 && m.gbook == m.ubook).then_some(3);
    let fc1_min_blocks = tune
        .fc1_min_blocks()
        .map(|v| v as u32)
        .or(q7x_fc1_blk)
        .or(f3);
    let mut fc1_reads = vec![
        if fused {
            Read::Node(m.x_in)
        } else {
            Read::Draft(1)
        },
        Read::Draft(0),
        Read::Node(m.gate_reads[1]),
        Read::Node(m.gate_reads[4]),
        Read::Node(m.up_reads[1]),
        Read::Node(m.up_reads[4]),
        Read::Node(m.down_reads[3]),
    ];
    if fused {
        fc1_reads.extend_from_slice(&prep_reads[2..]);
    }
    down_step_reads[0] = Read::Draft(if fused { 1 } else { 2 });
    let mut drafts = vec![group_draft(tree, &m.down, m.down_reads[2], bm)];
    if !fused {
        drafts.push(Draft::new(
            PfPrep2 {
                b: base(prep_flags, tune.prep_min_blocks().map(|v| v as u32), None),
                hidden: m.gate.k,
                repeat: m.gate.repeat,
                su_firsts: [m.gate.su_first, m.up.su_first],
            },
            prep_reads,
            2 * pre_len(m.total_rows, m.down.count, m.gate.k, bm, mx8),
        ));
    }
    drafts.extend([
        Draft::new(
            PfFc1 {
                b: PfBase {
                    down_opts: (u8::from(tune.fast_math() != 0) << 2) | (u8::from(q7x_smem) << 3),
                    ..base(fc1_flags, fc1_min_blocks, evict)
                },
                forms: (m.gate.form, m.up.form),
                codes: [(m.gk2, m.gbook), (m.uk2, m.ubook)],
                caps: (m.up.cap, m.gate.cap),
                fp8_cost,
                fuse_prep,
                prep_flags,
                hidden: m.gate.k,
                ffn: m.gate.n,
                ep_total: ex,
                repeat: m.gate.repeat,
                scale_firsts: [m.gate.sv_first, m.up.sv_first, m.down.su_first],
                su_firsts: [m.gate.su_first, m.up.su_first],
            },
            fc1_reads,
            pre_len(m.total_rows, m.down.count, m.down.k, bm, mx8),
        ),
        Draft::new(
            PfDown {
                b: PfBase {
                    down_opts: u8::from(tune.down_pipe_w() != 0)
                        | (u8::from(tune.down_btab_l1() != 0) << 1)
                        | (u8::from(q7x_smem) << 3),
                    ..base(down_flags, down_min_blocks, evict)
                },
                down_form: m.down.form,
                code: (m.dk2, m.dbook),
                down_swizzle,
                dn1_blk,
                fp8_cost,
                dual_ob,
                out_dim: m.out_dim,
                ffn: m.down.k,
                ep_total: ex,
                k_top: m.k_top,
                sv_first: m.down.sv_first,
            },
            down_step_reads,
            out_len,
        ),
    ]);
    if order || fused_cast {
        let down = drafts.pop().expect("down draft");
        let (scratch, counters) = if order {
            (m.total_rows * m.out_dim, m.out_dim / BLOCK * m.rows)
        } else if f16_pick {
            ((m.rows * m.out_dim).div_ceil(2), 2 * (m.out_dim / BLOCK))
        } else {
            (m.rows * m.out_dim, 2 * (m.out_dim / BLOCK))
        };
        drafts.push(down.scratch(scratch).counters(counters));
    }
    if out_bf16 && !order && !fused_cast && !bf16_direct {
        let down_idx = drafts.len() - 1;
        drafts.push(Draft::new(
            cast_kernel(tree, out_len, m.rows),
            [Read::Draft(down_idx)],
            out_len,
        ));
    }
    Some(Ok(drafts))
}
