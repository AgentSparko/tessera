//! Fused CUDA prefill rotated trellis MoE.

mod propose;
mod wg2;

use self::wg2::{
    COMMON_CUH, PF_FAST, PF_WG2_BM, PF_WG2_DOWN_STATIC, PF_WG2_FC1_STATIC, PF_WG2_THREADS, WG2_CUH,
    pf_load, pf_mx8_codes, pf_wg2_needs, prep_smem,
};
pub(crate) use self::wg2::{pf_pick, push_pf_prune};
use super::{
    Pick, cast_kernel, dtr_needs, elem, group_draft, is_q7x, max_tiles, meta_len, mx8_codes,
    pre_len, pre_needs, sm_arch, wide_k2_def,
};
use crate::{U32_MOST, cuda_rule, f32_only, scale_accepts, scale_elem_bytes, scale_mode};
use tessera_device::io::{BLOCK, THREADS, x_accepts};
use tessera_device::trellis_form::{global_experts, is_batched, pick_pf_bm};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree};
const MOE_PREFILL: &str = include_str!("moe_prefill.cu");
const PF_BM_DEFAULT: usize = 64;
const PF_X_BF16: u32 = 1 << 0;
const PF_HAS_SIGNS_IN: u32 = 1 << 1;
const PF_SIGNS_IN_BF16: u32 = 1 << 2;
const PF_GSU_SHIFT: u32 = 4;
const PF_USU_SHIFT: u32 = 6;
const PF_GSV_SHIFT: u32 = 6;
const PF_USV_SHIFT: u32 = 8;
const PF_DSU_SHIFT: u32 = 10;
const PF_HAS_SIGNS_OUT: u32 = 1 << 0;
const PF_SIGNS_OUT_BF16: u32 = 1 << 1;
const PF_W_BF16: u32 = 1 << 3;
const PF_ORDER: u32 = 1 << 6;
const PF_OUT_BF16: u32 = 1 << 7;
const PF_FCAST: u32 = 1 << 8;
const PF_BF16_DIRECT: u32 = 1 << 10;
const PF_DSV_SHIFT: u32 = 11;
const PF_ZERO_PHASE: u32 = 1 << 24;
tessera_device::device_module!(
    moe_prefill_source,
    moe_prefill_source_with = Cuda(
        "moe_prefill.kernel",
        MOE_PREFILL,
        &[
            (
                "moe_prefill_order.cuh",
                include_str!("moe_prefill_order.cuh")
            ),
            ("moe_prefill_common.cuh", COMMON_CUH),
            ("moe_prefill_wg2.cuh", WG2_CUH),
        ]
    )
);
tessera_lower::knob_table! {
    kernel "picked_trellis_moe_prefill" as PrefillMoeTune;
    dual_ob, knob 0..=1, unset;
    prep_min_blocks, knob 1..=16, unset;
    fc1_min_blocks, knob 1..=8, unset;
    down_min_blocks, knob 1..=8, unset;
    dn1_min_blocks, knob 1..=8, unset;
    evict, knob 0..=1, unset;
    ordered, knob 0..=1, unset;
    fuse_prep, knob 0..=2, unset;
    ordered_max_mb = 0, knob 0..=64;
    bm, knob 16..=128, unset;
    bm128_min_rpe = 0, knob 0..=4096;
    min_rows_per_expert = 0, knob 0..=1024;
    min_rows_per_expert_f16, knob 0..=1024, dynamic;
    down_swizzle = 0, knob 0..=16;
    swizzle_wide_mb = 20, knob 0..=64;
    mx8_f16 = 0, knob 0..=1;
    fused_cast = 0, knob 0..=1;
    single_ob_max_k = 0, knob 0..=4096;
    single_ob_max_mb = 0, knob 0..=64;
    single_ob_pick_mb = 8, knob 1..=64;
    single_ob_l2_mb = 0, knob 0..=128;
    single_ob_swizzle = 4, knob 1..=16;
    bm16_max_rpe = 0, knob 0..=32;
    bm32_max_rpe = 0, knob 0..=64;
    fuse_max_rpe = 24, knob 0..=64;
    fuse_f16_max_rpe, knob 1..=U32_MOST, unset;
    f2_ffn_min = 256, knob 0..=U32_MOST;
    f2_ffn_max = 512, knob 0..=U32_MOST;
    f2_x_max_mb = 16, knob 0..=U32_MOST;
    f2_min_rpe = 4, knob 0..=U32_MOST;
    bm_cap_rpe = 32, knob 0..=U32_MOST;
    bm_cap_f2_rpe = 48, knob 0..=U32_MOST;
    fuse_x_max_mb = 16, knob 0..=U32_MOST;
    fuse_pre_min_mb = 4, knob 0..=U32_MOST;
    swizzle_wide_mb_f16 = 16, knob 0..=U32_MOST;
    wide_swizzle = 4, knob 0..=16;
    wide_swizzle_f16 = 7, knob 0..=16;
    batch_bm16_max_rpe = 8, knob 0..=32;
    batch_bm32_max_rpe = 16, knob 0..=64;
    fuse_wide_max_rpe = 0, knob 0..=32;
    down_pipe_w = 0, knob 0..=1;
    down_btab_l1 = 0, knob 0..=1;
    down_acc = 0, knob 0..=2;
    fast_math = 1, knob 0..=1;
    fuse_q7x = 1, knob 0..=1;
    q7x_smem_max_bm = 0, knob 0..=64;
    q7x_fc1_blocks, knob 1..=4, unset;
    min_rows_per_expert_f16 = 2, chip "sm_70";
    bm = 32, chip "sm_70";
    min_rows_per_expert = 1, chip "sm_120";
    min_rows_per_expert_f16 = 2, chip "sm_120";
    bm16_max_rpe = 3, chip "sm_120";
    bm32_max_rpe = 6, chip "sm_120";
    fuse_f16_max_rpe = 24, chip "sm_120";
    min_rows_per_expert = 2, chip "sm_121";
    down_swizzle = 1, chip "sm_121";
    swizzle_wide_mb = 10, chip "sm_121";
    fused_cast = 1, chip "sm_121";
    single_ob_max_k = 1536, chip "sm_121";
    single_ob_max_mb = 12, chip "sm_121";
    single_ob_l2_mb = 24, chip "sm_121";
    bm16_max_rpe = 11, chip "sm_121";
    bm32_max_rpe = 28, chip "sm_121";
    fuse_max_rpe = 32, chip "sm_121";
    fuse_wide_max_rpe = 24, chip "sm_121";
    down_pipe_w = 1, chip "sm_121";
    down_btab_l1 = 1, chip "sm_121";
    fuse_q7x = 0, chip "sm_121";
    q7x_smem_max_bm = 32, chip "sm_121";
    q7x_fc1_blocks = 3, chip "sm_121";
}

#[derive(Clone, Copy, Debug)]
struct PfBase {
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
    mx8: bool,
    q7x_act: u8,
    down_opts: u8,
    flags: u32,
    min_blocks: Option<u32>,
    evict: Option<u8>,
}
impl PfBase {
    fn key(self) -> ([usize; 4], u16, u32, Option<u32>, Option<u8>) {
        (
            [self.rows, self.count, self.first, self.bm],
            u16::from(self.mx8) | (u16::from(self.down_opts) << 1) | (u16::from(self.q7x_act) << 8),
            self.flags,
            self.min_blocks,
            self.evict,
        )
    }
    fn has(self, mask: u32) -> bool {
        (self.flags & mask) != 0
    }
    fn wg2(self) -> bool {
        self.mx8 && self.bm == PF_WG2_BM
    }
    fn threads(self) -> usize {
        if self.wg2() { PF_WG2_THREADS } else { THREADS }
    }
}
fn exp_tiles(rows: usize, count: usize, bm: usize) -> usize {
    let active = count.min(rows).max(1);
    let (q, rem) = (rows / active, rows % active);
    (rem * (q + 1).div_ceil(bm) + (active - rem) * q.div_ceil(bm)).max(1)
}
fn routed_shape(b: PfBase, ep_total: usize) -> (usize, usize, usize) {
    let local = b.rows.saturating_mul(b.count).div_ceil(ep_total.max(1));
    (
        local,
        exp_tiles(local, b.count, 8) * 8,
        exp_tiles(local, b.count, b.bm),
    )
}
fn pf_needs(mx8: bool, bytes: usize) -> Needs {
    if mx8 {
        pre_needs(bytes)
    } else {
        dtr_needs(bytes)
    }
}
/// Rotates routed prefill inputs into interleaved gate/up slots.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.b.mx8 { "picked_trellis_pf_prep2" } else { "picked_trellis_pf_prep2_f16" },
    order = Order::PerConfig,
    source = pf_source(1, Pick::new(if self.b.mx8 { "pf_prep2" } else { "pf_prep2_f16" }, 0, 0, None), &[], self.b, 0, None),
    launches = prep2_launches,
    load = prep2_load,
    load_key = tessera_lower::load_key((self.b.key(), self.hidden, self.repeat)),
    needs = pf_needs(self.b.mx8, prep_smem(self.b.mx8, self.b.bm)),
    accepts = prep2_accepts,
    emits = f32_only,
    sizes = [self.b.rows, self.hidden, self.b.bm],
    work = 2 * self.b.rows * self.hidden,
    shared,
    unproven,
)]
struct PfPrep2 {
    b: PfBase,
    hidden: usize,
    repeat: usize,
    su_firsts: [usize; 2],
}
fn prep2_accepts(p: &PfPrep2, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(p.b.has(PF_X_BF16), form),
        1 => form.name() == "u32",
        2 => scale_accepts(p.b.flags, PF_GSU_SHIFT, form),
        3 => scale_accepts(p.b.flags, PF_USU_SHIFT, form),
        4 if p.b.has(PF_HAS_SIGNS_IN) => x_accepts(p.b.has(PF_SIGNS_IN_BF16), form),
        _ => false,
    }
}
fn prep2_launches(p: &PfPrep2, step: &Step) -> Vec<Launch> {
    let (tiles, nblk) = (max_tiles(p.b.rows, p.b.count, p.b.bm), p.hidden / BLOCK);
    let x_bytes = (p.b.rows / p.repeat) * p.hidden * elem(p.b.has(PF_X_BF16));
    let dims = if x_bytes >= 16 << 20 {
        (tiles, nblk)
    } else {
        (nblk, tiles)
    };
    let mut args = vec![
        step.read(0),
        step.read(1),
        Arg::at(step.reads[2], p.su_firsts[0] * p.hidden),
        Arg::at(step.reads[3], p.su_firsts[1] * p.hidden),
        step.read(if p.b.has(PF_HAS_SIGNS_IN) { 4 } else { 0 }),
        step.out(),
    ];
    args.extend([p.b.rows, p.hidden, p.b.count, p.repeat, p.b.first].map(Arg::count));
    args.push(Arg::value(&p.b.flags));
    crate::one_launch(args, Shape::grid(dims, THREADS))
}
fn prep2_load(p: &PfPrep2, _: usize) -> Option<Load> {
    let mut reads = vec![
        (elem(p.b.has(PF_X_BF16)) * (p.b.rows / p.repeat) * p.hidden) as f64,
        (4 * meta_len(p.b.rows, p.b.count, p.b.bm)) as f64,
        scale_elem_bytes(p.b.flags, PF_GSU_SHIFT) * (p.b.count * p.hidden) as f64,
        scale_elem_bytes(p.b.flags, PF_USU_SHIFT) * (p.b.count * p.hidden) as f64,
    ];
    if p.b.has(PF_HAS_SIGNS_IN) {
        reads.push((elem(p.b.has(PF_SIGNS_IN_BF16)) * p.hidden) as f64);
    }
    Some(Load {
        reads,
        written: (2 * if p.b.mx8 { 1 } else { 2 } * p.b.rows * p.hidden) as f64,
        threads: (p.hidden / BLOCK) * max_tiles(p.b.rows, p.b.count, p.b.bm) * THREADS,
        group: THREADS,
        trips: 1.0,
        flight: 512.0,
        group_bytes: prep_smem(p.b.mx8, p.b.bm) as f64,
        ..Load::default()
    })
}

fn pf_source(
    kind: usize,
    p: Pick,
    codes: &[(u32, u32)],
    b: PfBase,
    extra: u32,
    dn1_blk: Option<u32>,
) -> Source {
    let mut defs = vec![("PF_ONLY_KIND", kind)];
    let mut add = |cond: bool, k: &'static str, v: usize| {
        if cond {
            defs.push((k, v));
        }
    };
    add(!b.mx8, "PF_FORCE_FP16", 1);
    add(b.q7x_act != 0, "PF_Q7X_ACT", b.q7x_act as usize);
    add(
        (b.down_opts & 8) != 0 && b.mx8 && kind >= 2 && !b.wg2(),
        "PF_Q7X_SMEM",
        1,
    );
    add(b.bm != PF_BM_DEFAULT, "PF_BM", b.bm);
    add(b.wg2() && kind >= 2, "PF_THREADS", PF_WG2_THREADS);
    add(extra != 0 && kind == 2, "PF_FUSE_PREP", 1);
    add(extra >= 2 && kind == 2, "PF_FC1_DUAL", 1);
    add(extra != 0 && kind != 2, "PF_DOWN_SWIZZLE", extra as usize);
    let (o, m) = (b.down_opts, b.mx8);
    add(o & 1 != 0 && m && kind == 3 && b.bm >= 64, "PF_PIPE_W", 1);
    add(o & 2 != 0 && m && kind >= 3, "PF_BTAB_CA", 1);
    if kind > 1 && p.k2_gen {
        let (k2, book) = codes[0];
        let same_b = codes.iter().all(|&(_, b)| b == book);
        let same_k = k2 != 0 && codes.iter().all(|&(k, _)| k == k2);
        add(true, "PF_ONLY_K2_GEN", 1);
        if let Some((def, _, _)) = wide_k2_def(codes) {
            add(true, def, 1);
        }
        add(same_b, "PF_K2_BOOK", book as usize);
        add(same_k, "PF_K2_BITS", k2 as usize);
    } else if kind > 1 {
        push_pf_prune(&mut defs, p);
    }
    if let Some(ev) = b.evict.filter(|_| kind > 1) {
        defs.push(("PF_W_EVICT", ev as usize));
    }
    if kind == 2 {
        defs.push(("PF_FAST_MATH", usize::from((b.down_opts & 4) != 0)));
    }
    if let Some(blk) = b.min_blocks {
        let name = ["PF_PREP_BLK", "PF_FC1_BLK", "PF_DOWN_BLK"][kind.min(3) - 1];
        defs.push((name, blk as usize));
    }
    let is_fast = |&(k, _): &(&str, usize)| matches!(k, "PF_ONLY_K2" | "PF_K2_BITS");
    if let Some(blk) = dn1_blk.filter(|_| kind == 3 && defs.iter().any(is_fast)) {
        defs.push(("PF_DN1_BLK", blk as usize));
    }
    moe_prefill_source_with(p.entry, defs)
}
fn fc1_entry(k: &PfFc1) -> Pick {
    pf_pick(
        k.fuse_prep as usize,
        &k.codes,
        k.b.mx8,
        k.b.bm,
        (k.b.down_opts & 8) != 0,
    )
}
fn fc1_key(k: &PfFc1) -> u64 {
    tessera_lower::load_key((
        k.b.key(),
        [k.hidden, k.ffn, k.ep_total, k.repeat],
        (k.fp8_cost, k.fuse_prep, k.prep_flags),
        (k.forms.0.name(), k.forms.1.name()),
    ))
}
fn fc1_needs(k: &PfFc1) -> Needs {
    let bytes = fc1_entry(k).smem;
    if k.b.wg2() {
        pf_wg2_needs(PF_WG2_FC1_STATIC, bytes)
    } else {
        pf_needs(
            k.b.mx8,
            bytes + usize::from(k.fuse_prep != 0) * (k.b.bm * 4 + 1024),
        )
    }
}

/// Fused prefill gate+up matmuls, SwiGLU, and down rotation.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_pf_fc1",
    order = Order::PerConfig,
    source = pf_source(2, fc1_entry(self), &self.codes, self.b, self.fuse_prep as u32, None),
    launches = fc1_launches,
    load = fc1_load,
    load_key = fc1_key(self),
    needs = fc1_needs(self),
    accepts = fc1_accepts,
    emits = f32_only,
    sizes = [self.b.rows, self.ffn, self.hidden],
    work = 2 * self.b.rows * self.ffn * self.hidden,
    unproven,
)]
struct PfFc1 {
    b: PfBase,
    forms: (&'static dyn Stored, &'static dyn Stored),
    codes: [(u32, u32); 2],
    caps: (f32, f32),
    fp8_cost: bool,
    fuse_prep: u8,
    prep_flags: u32,
    hidden: usize,
    ffn: usize,
    ep_total: usize,
    repeat: usize,
    scale_firsts: [usize; 3],
    su_firsts: [usize; 2],
}
fn fc1_accepts(k: &PfFc1, input: usize, form: &dyn Stored) -> bool {
    let f = form.name();
    match input {
        0 if k.fuse_prep != 0 => x_accepts((k.prep_flags & PF_X_BF16) != 0, form),
        0 => f == "f32",
        1 => f == "u32",
        2 => f == k.forms.0.name(),
        3 => scale_accepts(k.b.flags, PF_GSV_SHIFT, form),
        4 => f == k.forms.1.name(),
        5 => scale_accepts(k.b.flags, PF_USV_SHIFT, form),
        6 => scale_accepts(k.b.flags, PF_DSU_SHIFT, form),
        7 if k.fuse_prep != 0 => scale_accepts(k.prep_flags, PF_GSU_SHIFT, form),
        8 if k.fuse_prep != 0 => scale_accepts(k.prep_flags, PF_USU_SHIFT, form),
        9 if k.fuse_prep != 0 && (k.prep_flags & PF_HAS_SIGNS_IN) != 0 => {
            x_accepts((k.prep_flags & PF_SIGNS_IN_BF16) != 0, form)
        }
        _ => false,
    }
}
fn fc1_launches(k: &PfFc1, step: &Step) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        Arg::at(step.reads[3], k.scale_firsts[0] * k.ffn),
        step.read(4),
        Arg::at(step.reads[5], k.scale_firsts[1] * k.ffn),
        Arg::at(step.reads[6], k.scale_firsts[2] * k.ffn),
        step.out(),
    ];
    args.extend([k.b.rows, k.hidden, k.ffn, k.b.count, k.b.first].map(Arg::count));
    let [c0, c1] = k.codes;
    args.extend([c0.0, c0.1, c1.0, c1.1, k.b.flags].iter().map(Arg::value));
    args.extend([Arg::value(&k.caps.0), Arg::value(&k.caps.1)]);
    if k.fuse_prep != 0 {
        let sg = if (k.prep_flags & PF_HAS_SIGNS_IN) != 0 {
            9
        } else {
            0
        };
        args.extend([
            Arg::at(step.reads[7], k.su_firsts[0] * k.hidden),
            Arg::at(step.reads[8], k.su_firsts[1] * k.hidden),
            step.read(sg),
            Arg::count(k.repeat),
            Arg::value(&k.prep_flags),
        ]);
    }
    let across = (k.ffn / BLOCK).div_ceil(1 + usize::from(k.fuse_prep >= 2));
    let down = max_tiles(k.b.rows, k.b.count, k.b.bm);
    crate::one_launch(args, Shape::grid((across, down), k.b.threads()))
}
fn fc1_load(k: &PfFc1, _: usize) -> Option<Load> {
    let (_, packed_rows, tiles) = routed_shape(k.b, k.ep_total);
    let (bpe, fused) = (if k.b.mx8 { 1 } else { 2 }, k.fuse_prep != 0);
    let x_read = if fused {
        elem((k.prep_flags & PF_X_BF16) != 0) * (k.b.rows / k.repeat) * k.hidden
    } else {
        2 * bpe * packed_rows * k.hidden
    };
    let mut reads = vec![
        x_read as f64,
        (4 * meta_len(k.b.rows, k.b.count, k.b.bm)) as f64,
        k.forms.0.bytes(tiles * k.ffn * k.hidden) as f64,
        scale_elem_bytes(k.b.flags, PF_GSV_SHIFT) * (tiles * k.ffn) as f64,
        k.forms.1.bytes(tiles * k.ffn * k.hidden) as f64,
        scale_elem_bytes(k.b.flags, PF_USV_SHIFT) * (tiles * k.ffn) as f64,
        scale_elem_bytes(k.b.flags, PF_DSU_SHIFT) * (tiles * k.ffn) as f64,
    ];
    if fused {
        reads.extend([
            scale_elem_bytes(k.prep_flags, PF_GSU_SHIFT) * (k.b.count * k.hidden) as f64,
            scale_elem_bytes(k.prep_flags, PF_USU_SHIFT) * (k.b.count * k.hidden) as f64,
        ]);
        if (k.prep_flags & PF_HAS_SIGNS_IN) != 0 {
            reads.push((elem((k.prep_flags & PF_SIGNS_IN_BF16) != 0) * k.hidden) as f64);
        }
    }
    let across = (k.ffn / BLOCK).div_ceil(1 + usize::from(k.fuse_prep >= 2));
    let th = k.b.threads();
    let smem = fc1_entry(k).smem
        + if k.b.wg2() {
            PF_WG2_FC1_STATIC
        } else {
            usize::from(fused) * (k.b.bm * 4 + 1024)
        };
    pf_load(
        reads,
        (bpe * packed_rows * k.ffn) as f64,
        [
            across * tiles * th,
            th,
            k.hidden / BLOCK,
            smem,
            if k.fuse_prep >= 2 { 8 } else { 4 } * k.b.bm * BLOCK * BLOCK / th,
        ],
        k.fp8_cost,
    )
}
fn down_entry(k: &PfDown) -> Pick {
    pf_pick(
        3 + usize::from(k.dual_ob),
        &[k.code],
        k.b.mx8,
        k.b.bm,
        (k.b.down_opts & 8) != 0,
    )
}
fn down_key(k: &PfDown) -> u64 {
    tessera_lower::load_key((
        k.b.key(),
        [k.out_dim, k.ffn, k.k_top, k.ep_total],
        (
            k.down_swizzle,
            k.fp8_cost,
            k.dual_ob,
            k.dn1_blk,
            k.down_form.name(),
        ),
    ))
}
fn down_needs(k: &PfDown) -> Needs {
    let bytes = down_entry(k).smem;
    if k.b.wg2() {
        pf_wg2_needs(PF_WG2_DOWN_STATIC, bytes)
    } else {
        pf_needs(k.b.mx8, bytes)
    }
}

/// Fused prefill down projection and Mix scatter-add.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_pf_down",
    order = if self.b.has(PF_ORDER) { Order::PerConfig } else { Order::Any },
    source = pf_source(if self.dual_ob { 4 } else { 3 }, down_entry(self), &[self.code], self.b, self.down_swizzle, self.dn1_blk),
    launches = down_launches,
    load = down_load,
    load_key = down_key(self),
    needs = down_needs(self),
    accepts = down_accepts,
    emits = form.name() == if self.b.has(PF_OUT_BF16) { "bf16" } else { "f32" },
    sizes = [self.b.rows, self.out_dim, self.ffn],
    work = self.b.rows * self.out_dim * self.ffn,
    unproven,
)]
struct PfDown {
    b: PfBase,
    down_form: &'static dyn Stored,
    code: (u32, u32),
    down_swizzle: u32,
    dn1_blk: Option<u32>,
    fp8_cost: bool,
    dual_ob: bool,
    out_dim: usize,
    ffn: usize,
    ep_total: usize,
    k_top: usize,
    sv_first: usize,
}
fn down_accepts(k: &PfDown, input: usize, form: &dyn Stored) -> bool {
    let f = form.name();
    match input {
        0 => f == "f32",
        1 => f == "u32",
        2 => f == k.down_form.name(),
        3 => scale_accepts(k.b.flags, PF_DSV_SHIFT, form),
        4 => x_accepts(k.b.has(PF_W_BF16), form),
        5 if k.b.has(PF_HAS_SIGNS_OUT) => x_accepts(k.b.has(PF_SIGNS_OUT_BF16), form),
        _ => false,
    }
}
fn down_launches(k: &PfDown, step: &Step) -> Vec<Launch> {
    let (sg_slot, order, has_aux) = (
        if k.b.has(PF_HAS_SIGNS_OUT) { 5 } else { 0 },
        k.b.has(PF_ORDER),
        k.b.has(PF_ORDER) || k.b.has(PF_FCAST),
    );
    let args_with = |flags: u32| {
        let opt_out = |i| {
            if has_aux {
                step.out_at(i)
            } else {
                Arg::value(&0u64)
            }
        };
        let mut a = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            Arg::at(step.reads[3], k.sv_first * k.out_dim),
            step.read(4),
            step.read(sg_slot),
            step.out(),
            opt_out(1),
            opt_out(2),
        ];
        a.extend([k.b.rows, k.out_dim, k.ffn, k.b.count, k.k_top, k.b.first].map(Arg::count));
        a.extend([k.code.0, k.code.1, flags].iter().map(Arg::value));
        a
    };
    let mut launches = crate::down_two_phase(
        k.b.rows / k.k_top,
        k.out_dim,
        max_tiles(k.b.rows, k.b.count, k.b.bm),
        k.dual_ob,
        args_with(k.b.flags | PF_ZERO_PHASE),
        args_with(k.b.flags),
    );
    if k.b.wg2() {
        if let Shape::Grid {
            across, threads, ..
        } = &mut launches[0].shape
        {
            let per_v4 = if k.b.has(PF_BF16_DIRECT) { 8 } else { 4 };
            *across = ((k.b.rows / k.k_top) * k.out_dim / per_v4).div_ceil(PF_WG2_THREADS);
            *threads = PF_WG2_THREADS;
        }
        if let Shape::Grid { threads, .. } = &mut launches[1].shape {
            *threads = PF_WG2_THREADS;
        }
    } else if k.b.has(PF_BF16_DIRECT)
        && let Shape::Grid { across, .. } = &mut launches[0].shape
    {
        *across = ((k.b.rows / k.k_top) * k.out_dim / 8).div_ceil(THREADS);
    }
    // Ordered sums and fused-cast slices initialize in L2.
    if order || k.b.has(PF_FCAST) {
        launches.remove(0);
    }
    launches
}
fn down_load(k: &PfDown, _: usize) -> Option<Load> {
    let (local_rows, packed_rows, tiles) = routed_shape(k.b, k.ep_total);
    let n_ob = k.out_dim / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let bpe = |mask: u32| elem(k.b.has(mask));
    let mut reads = vec![
        (if k.b.mx8 { 1 } else { 2 } * packed_rows * k.ffn) as f64,
        (4 * meta_len(k.b.rows, k.b.count, k.b.bm)) as f64,
        k.down_form.bytes(tiles * k.out_dim * k.ffn) as f64,
        scale_elem_bytes(k.b.flags, PF_DSV_SHIFT) * (tiles * k.out_dim) as f64,
        (bpe(PF_W_BF16) * local_rows) as f64,
    ];
    if k.b.has(PF_HAS_SIGNS_OUT) {
        reads.push((bpe(PF_SIGNS_OUT_BF16) * k.out_dim) as f64);
    }
    let out_bytes = if !k.b.has(PF_ORDER) && k.b.has(PF_FCAST) {
        (4 + bpe(PF_OUT_BF16)) * (k.b.rows / k.k_top) * k.out_dim
    } else {
        bpe(PF_OUT_BF16) * (k.b.rows / k.k_top) * k.out_dim
    };
    let th = k.b.threads();
    pf_load(
        reads,
        out_bytes as f64,
        [
            across * tiles * th,
            th,
            k.ffn / BLOCK,
            down_entry(k).smem + usize::from(k.b.wg2()) * PF_WG2_DOWN_STATIC,
            if k.dual_ob { 4 } else { 2 } * k.b.bm * BLOCK * BLOCK / th,
        ],
        k.fp8_cost,
    )
}
cuda_rule!(
    "picked_trellis_moe_prefill",
    check = propose::propose_moe_prefill
);
