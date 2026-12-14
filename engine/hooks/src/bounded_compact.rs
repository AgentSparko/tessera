//! Periodic KV compaction and runtime bounded-frame state.

use crate::Error;
use crate::bounded_io::{
    KvFmt, KvMeta, RopeTables, apply_rope, decode_row, encode_row, fill_merged_k,
    for_each_parallel, kv_slot, phys_row, read_table, rotate_k_raw, shift_k_mapped, shift_v_mapped,
    stage_merge_download, stage_merge_upload, stream_bulk_layers,
};
use crate::bounded_kv::{
    BoundedKvConfig, BoundedKvMode, BoundedKvPlan, FRAME_CONTEXT, GlobalKvLayer,
};
use std::time::Instant;
use tessera_graph::{DimName, Graph, Role};
use tessera_interp::Tensor;
use tessera_lower::KeptInfo;
use tessera_run::Run;

/// Runtime telemetry for one bounded-KV sequence slot.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BoundedStats {
    pub compactions: u64,
    pub total_compact_ms: f64,
    pub max_compact_ms: f64,
    pub t_frame: usize,
    pub t_true: usize,
    pub global_kv_bytes: u64,
}

#[inline]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 8];
    let (ca, ra) = a.as_chunks::<8>();
    let (cb, rb) = b.as_chunks::<8>();
    for (xa, xb) in ca.iter().zip(cb.iter()) {
        for t in 0..8 {
            s[t] += xa[t] * xb[t];
        }
    }
    let mut sum = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for (&xa, &xb) in ra.iter().zip(rb.iter()) {
        sum += xa * xb;
    }
    sum
}

#[inline]
fn l2_norm(v: &[f32]) -> f32 {
    dot_f32(v, v).sqrt()
}

/// Reusable per-head scratch avoiding compaction heap allocations.
#[derive(Default)]
struct MergeScratch {
    norms: Vec<f32>,
    unit_k: Vec<f32>,
    dirty: Vec<bool>,
    cands: Vec<(f32, f32, u32, u32)>,
    used: Vec<bool>,
    removed: Vec<bool>,
    order: Vec<usize>,
    sk: Vec<f32>,
    sv: Vec<f32>,
    sw: Vec<f32>,
    sp: Vec<f32>,
    snorms: Vec<f32>,
    sunit: Vec<f32>,
    sdirty: Vec<bool>,
}

/// Shadow pre-RoPE merged pool state for one KV head.
pub(crate) struct HeadPool {
    pub(crate) keys: Vec<f32>,
    pub(crate) vals: Vec<f32>,
    pub(crate) weight: Vec<f32>,
    pub(crate) pos_true: Vec<f32>,
    kd: usize,
    vd: usize,
    scratch: MergeScratch,
}

impl HeadPool {
    pub(crate) fn new(m: usize, kd: usize, vd: usize) -> Self {
        Self {
            keys: vec![0.0; m * kd],
            vals: vec![0.0; m * vd],
            weight: vec![1.0; m],
            pos_true: vec![0.0; m],
            kd,
            vd,
            scratch: MergeScratch::default(),
        }
    }
}

#[inline]
fn cmp_cand(a: &(f32, f32, u32, u32), b: &(f32, f32, u32, u32)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0)
        .then_with(|| a.2.cmp(&b.2))
        .then_with(|| a.3.cmp(&b.3))
}

/// Runs in-place local-window cosine merge on pre-loaded `keys`/`vals`.
pub(crate) fn merge_head_loaded(pool: &mut HeadPool, spill_pos0: usize, cfg: &BoundedKvConfig) {
    let (m, h, kd, vd) = (cfg.merged, cfg.slack, pool.kd, pool.vd);
    let mut n = m + h;
    let use_penalty = cfg.weight_penalty != 0.0;
    let sc = &mut pool.scratch;

    pool.weight.truncate(m);
    pool.weight.resize(n, 1.0);
    pool.pos_true.truncate(m);
    pool.pos_true.reserve(h);
    for r in 0..h {
        pool.pos_true.push((spill_pos0 + r) as f32);
    }

    sc.norms.resize(n, 0.0);
    sc.unit_k.resize(n * kd, 0.0);
    sc.dirty.clear();
    sc.dirty.resize(n, true);
    sc.used.resize(n, false);
    sc.removed.resize(n, false);

    while n > m {
        for i in 0..n {
            if !sc.dirty[i] {
                continue;
            }
            let ks = &pool.keys[i * kd..(i + 1) * kd];
            let norm = l2_norm(ks);
            sc.norms[i] = norm;
            let inv = if norm > 1e-12 { norm.recip() } else { 0.0 };
            let us = &mut sc.unit_k[i * kd..(i + 1) * kd];
            for (u, &x) in us.iter_mut().zip(ks) {
                *u = x * inv;
            }
            sc.dirty[i] = false;
        }

        sc.cands.clear();
        sc.cands.reserve(n * cfg.r_nbr);
        for i in 0..n {
            let end = (i + 1 + cfg.r_nbr).min(n);
            let ui = &sc.unit_k[i * kd..(i + 1) * kd];
            let wi_cur = pool.weight[i];
            for j in (i + 1)..end {
                let cos = dot_f32(ui, &sc.unit_k[j * kd..(j + 1) * kd]);
                let score = if use_penalty {
                    cos - cfg.weight_penalty * (wi_cur + pool.weight[j]).ln()
                } else {
                    cos
                };
                sc.cands.push((score, cos, i as u32, j as u32));
            }
        }

        sc.used[..n].fill(false);
        sc.removed[..n].fill(false);
        let need = n - m;
        let mut merged = 0usize;
        let mut lo = 0usize;
        let mut step = (need * 4).max(256);
        while merged < need && lo < sc.cands.len() {
            let hi = (lo + step).min(sc.cands.len());
            if hi < sc.cands.len() {
                sc.cands[lo..].select_nth_unstable_by(hi - lo - 1, cmp_cand);
            }
            sc.cands[lo..hi].sort_unstable_by(cmp_cand);
            for &(_, cos_ij, i_u, j_u) in &sc.cands[lo..hi] {
                if merged == need {
                    break;
                }
                let (i, j) = (i_u as usize, j_u as usize);
                if sc.used[i] || sc.used[j] {
                    continue;
                }
                sc.used[i] = true;
                sc.used[j] = true;
                sc.removed[j] = true;
                sc.dirty[i] = true;
                merged += 1;

                let (wi_val, wj_val) = (pool.weight[i], pool.weight[j]);
                let w_sum = wi_val + wj_val;
                let (wi, wj) = (wi_val / w_sum, wj_val / w_sum);
                let (ki_off, kj_off) = (i * kd, j * kd);
                let (k_lo, k_hi) = pool.keys.split_at_mut(kj_off);
                for (d, &s) in k_lo[ki_off..ki_off + kd].iter_mut().zip(&k_hi[..kd]) {
                    *d = wi * *d + wj * s;
                }
                if let Some(gate) = cfg.cos_norm_gate
                    && cos_ij >= gate
                {
                    let target = wi * sc.norms[i] + wj * sc.norms[j];
                    let cur = l2_norm(&pool.keys[ki_off..ki_off + kd]);
                    if cur > 1e-12 {
                        let s = target / cur;
                        for x in &mut pool.keys[ki_off..ki_off + kd] {
                            *x *= s;
                        }
                    }
                }
                let (vi_off, vj_off) = (i * vd, j * vd);
                let (v_lo, v_hi) = pool.vals.split_at_mut(vj_off);
                for (d, &s) in v_lo[vi_off..vi_off + vd].iter_mut().zip(&v_hi[..vd]) {
                    *d = wi * *d + wj * s;
                }
                pool.pos_true[i] = wi * pool.pos_true[i] + wj * pool.pos_true[j];
                pool.weight[i] = w_sum;
            }
            lo = hi;
            step *= 2;
        }

        sc.order.clear();
        for (i, &rm) in sc.removed[..n].iter().enumerate() {
            if !rm {
                sc.order.push(i);
            }
        }
        sc.order.sort_unstable_by(|&a, &b| {
            pool.pos_true[a]
                .total_cmp(&pool.pos_true[b])
                .then_with(|| a.cmp(&b))
        });

        let final_round = sc.order.len() == m;
        sc.sk.clear();
        sc.sv.clear();
        sc.sw.clear();
        sc.sp.clear();
        sc.sk.reserve(sc.order.len() * kd);
        sc.sv.reserve(sc.order.len() * vd);
        if !final_round {
            sc.snorms.clear();
            sc.sunit.clear();
            sc.sdirty.clear();
            sc.sunit.reserve(sc.order.len() * kd);
        }
        for &idx in &sc.order {
            sc.sk
                .extend_from_slice(&pool.keys[idx * kd..(idx + 1) * kd]);
            sc.sv
                .extend_from_slice(&pool.vals[idx * vd..(idx + 1) * vd]);
            sc.sw.push(pool.weight[idx]);
            sc.sp.push(pool.pos_true[idx]);
            if !final_round {
                sc.snorms.push(sc.norms[idx]);
                sc.sunit
                    .extend_from_slice(&sc.unit_k[idx * kd..(idx + 1) * kd]);
                sc.sdirty.push(sc.dirty[idx]);
            }
        }
        std::mem::swap(&mut pool.keys, &mut sc.sk);
        std::mem::swap(&mut pool.vals, &mut sc.sv);
        std::mem::swap(&mut pool.weight, &mut sc.sw);
        std::mem::swap(&mut pool.pos_true, &mut sc.sp);
        if final_round {
            return;
        }
        std::mem::swap(&mut sc.norms, &mut sc.snorms);
        std::mem::swap(&mut sc.unit_k, &mut sc.sunit);
        std::mem::swap(&mut sc.dirty, &mut sc.sdirty);
        n = sc.order.len();
    }
}

/// Decodes one head's merged pool and spill rows.
#[allow(clippy::too_many_arguments)]
fn load_head(
    hp: &mut HeadPool,
    (k_buf, v_buf): (&[u8], &[u8]),
    (ki, kf, vi, vf): (&KeptInfo, KvFmt, &KeptInfo, KvFmt),
    mapped: Option<(Option<&[u32]>, usize)>,
    hi: usize,
    cfg: &BoundedKvConfig,
    rope: Option<&RopeTables>,
    need_init: bool,
) {
    let (s, m, h) = (cfg.sinks, cfg.merged, cfg.slack);
    let (kd, vd) = (hp.kd, hp.vd);
    let (k_rb, v_rb) = (
        ki.width as usize * kf.bytes(),
        vi.width as usize * vf.bytes(),
    );
    let (k_hb, v_hb) = (kd * kf.bytes(), vd * vf.bytes());
    hp.keys.resize((m + h) * kd, 0.0);
    hp.vals.resize((m + h) * vd, 0.0);
    let row_off = |pos: usize, bulk_i: usize, info: &KeptInfo, rb: usize, hb: usize| {
        let r = match mapped {
            Some((tbl, seq)) => phys_row(seq, pos, info, tbl),
            None => bulk_i,
        };
        r * rb + hi * hb
    };
    if need_init {
        for i in 0..m {
            let ko = row_off(s + i, i, ki, k_rb, k_hb);
            let vo = row_off(s + i, i, vi, v_rb, v_hb);
            let dst_k = &mut hp.keys[i * kd..(i + 1) * kd];
            decode_row(&k_buf[ko..ko + k_hb], kf, dst_k);
            if let Some(rt) = rope {
                apply_rope(dst_k, &rt.spec, rt.inv_slice(s + i));
            }
            decode_row(
                &v_buf[vo..vo + v_hb],
                vf,
                &mut hp.vals[i * vd..(i + 1) * vd],
            );
            hp.weight[i] = 1.0;
            hp.pos_true[i] = (s + i) as f32;
        }
    }
    let spill_base = if need_init { m } else { 0 };
    for r in 0..h {
        let ko = row_off(s + m + r, spill_base + r, ki, k_rb, k_hb);
        let vo = row_off(s + m + r, spill_base + r, vi, v_rb, v_hb);
        let dst_k = &mut hp.keys[(m + r) * kd..(m + r + 1) * kd];
        decode_row(&k_buf[ko..ko + k_hb], kf, dst_k);
        if let Some(rt) = rope {
            apply_rope(dst_k, &rt.spec, rt.inv_slice(s + m + r));
        }
        decode_row(
            &v_buf[vo..vo + v_hb],
            vf,
            &mut hp.vals[(m + r) * vd..(m + r + 1) * vd],
        );
    }
}

/// Re-rotates and packs merged K+V into bulk output slices.
fn pack_merged_bulk(
    heads: &[HeadPool],
    (k_out, v_out): (&mut [u8], &mut [u8]),
    (ki, kf, vi, vf): (&KeptInfo, KvFmt, &KeptInfo, KvFmt),
    m: usize,
    layer: &GlobalKvLayer,
    rope: Option<&RopeTables>,
) {
    let (kd, vd) = (layer.k_head_dim, layer.v_head_dim);
    let (k_rb, v_rb) = (
        ki.width as usize * kf.bytes(),
        vi.width as usize * vf.bytes(),
    );
    let mut k_row = vec![0.0f32; ki.width as usize];
    let mut v_row = vec![0.0f32; vi.width as usize];
    for i in 0..m {
        fill_merged_k(heads, i, kd, rope, &mut k_row);
        encode_row(&k_row, kf, &mut k_out[i * k_rb..(i + 1) * k_rb]);
        for (hi, hp) in heads.iter().enumerate() {
            v_row[hi * vd..(hi + 1) * vd].copy_from_slice(&hp.vals[i * vd..(i + 1) * vd]);
        }
        encode_row(&v_row, vf, &mut v_out[i * v_rb..(i + 1) * v_rb]);
    }
}

/// Copies and `-H`-rotates window K+V into bulk output slices.
#[allow(clippy::too_many_arguments)]
fn shift_win_bulk(
    (k_in, v_in): (&[u8], &[u8]),
    (k_out, v_out): (&mut [u8], &mut [u8]),
    (ki, kf, vi, vf): (&KeptInfo, KvFmt, &KeptInfo, KvFmt),
    cfg: &BoundedKvConfig,
    layer: &GlobalKvLayer,
    rope: Option<&RopeTables>,
    need_init: bool,
) {
    let (m, w, h) = (cfg.merged, cfg.window, cfg.slack);
    let (k_rb, v_rb) = (
        ki.width as usize * kf.bytes(),
        vi.width as usize * vf.bytes(),
    );
    let win_base = if need_init { m + h } else { h };
    k_out.copy_from_slice(&k_in[win_base * k_rb..(win_base + w) * k_rb]);
    if let Some(rt) = rope {
        rotate_k_raw(
            k_out,
            ki.width as usize,
            kf,
            layer,
            &rt.spec,
            &rt.shift_neg_h,
        );
    }
    v_out.copy_from_slice(&v_in[win_base * v_rb..(win_base + w) * v_rb]);
}

enum MappedShiftJob<'a> {
    K(usize, &'a mut [u8]),
    V(usize, &'a mut [u8]),
}

#[allow(clippy::too_many_arguments)]
fn run_mapped_shifts(
    bufs: &mut [&mut [u8]],
    meta: &[KvMeta],
    layers: &[GlobalKvLayer],
    tables: &[Option<RopeTables>],
    tbl_ref: Option<&[u32]>,
    slot: usize,
    cfg: &BoundedKvConfig,
    pools: Option<&[Vec<HeadPool>]>,
    max_threads: usize,
) {
    let mut jobs = Vec::with_capacity(meta.len() * 2);
    for (li, [k_buf, v_buf]) in bufs.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        jobs.push(MappedShiftJob::K(li, k_buf));
        jobs.push(MappedShiftJob::V(li, v_buf));
    }
    for_each_parallel(&mut jobs, max_threads, |job| match job {
        MappedShiftJob::K(li, k_buf) => {
            let (km, ps) = (&meta[*li], pools.map(|p| p[*li].as_slice()));
            shift_k_mapped(
                k_buf,
                (&km.1, km.2),
                tbl_ref,
                slot,
                cfg,
                &layers[*li],
                tables[*li].as_ref(),
                ps,
            );
        }
        MappedShiftJob::V(li, v_buf) => {
            let (km, ps) = (&meta[*li], pools.map(|p| p[*li].as_slice()));
            shift_v_mapped(v_buf, (&km.4, km.5), tbl_ref, slot, cfg, &layers[*li], ps);
        }
    });
}

enum BulkPackJob<'a> {
    Merged(usize, &'a mut [u8], &'a mut [u8]),
    Window(usize, &'a mut [u8], &'a mut [u8]),
}

/// Per-slot cursor, compaction telemetry, and shadow pool buffers.
pub struct SlotState {
    pub t_frame: usize,
    pub t_true: usize,
    pub compactions: u64,
    pub total_compact_ms: f64,
    pub max_compact_ms: f64,
    pool_ready: bool,
    pools: Vec<Vec<HeadPool>>,
}

impl SlotState {
    fn new(plan: &BoundedKvPlan) -> Self {
        let pools = if plan.config.mode == BoundedKvMode::Merge {
            plan.layers
                .iter()
                .map(|l| {
                    (0..l.kv_heads)
                        .map(|_| HeadPool::new(plan.config.merged, l.k_head_dim, l.v_head_dim))
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        Self {
            t_frame: 0,
            t_true: 0,
            compactions: 0,
            total_compact_ms: 0.0,
            max_compact_ms: 0.0,
            pool_ready: false,
            pools,
        }
    }

    fn reset(&mut self) {
        self.t_frame = 0;
        self.t_true = 0;
        self.compactions = 0;
        self.total_compact_ms = 0.0;
        self.max_compact_ms = 0.0;
        self.pool_ready = false;
        for layer in &mut self.pools {
            for head in layer {
                head.weight.fill(1.0);
                head.pos_true.fill(0.0);
            }
        }
    }
}

/// Reusable host staging buffers for non-mapped CUDA bulk transfers.
#[derive(Default)]
struct BulkStage {
    k_in: Vec<Vec<u8>>,
    v_in: Vec<Vec<u8>>,
    k_out: Vec<Vec<u8>>,
    v_out: Vec<Vec<u8>>,
}

impl BulkStage {
    fn ensure_layers(&mut self, n: usize) {
        if self.k_in.len() < n {
            self.k_in.resize_with(n, Vec::new);
            self.v_in.resize_with(n, Vec::new);
            self.k_out.resize_with(n, Vec::new);
            self.v_out.resize_with(n, Vec::new);
        }
    }
}

/// Runtime bounded-KV state shared across launches.
pub struct BoundedState {
    pub plan: BoundedKvPlan,
    tables: Vec<Option<RopeTables>>,
    pub slots: Vec<SlotState>,
    slot_bias: Vec<f32>,
    pub active_frame_pos: Vec<u32>,
    stage: BulkStage,
}

impl BoundedState {
    pub fn new(plan: BoundedKvPlan, num_slots: usize) -> Self {
        let tables = plan
            .layers
            .iter()
            .map(|l| l.rope.map(|spec| RopeTables::new(spec, &plan.config)))
            .collect();
        let slots = (0..num_slots).map(|_| SlotState::new(&plan)).collect();
        let bias_len = num_slots * plan.config.c_max() * plan.total_bias_heads;
        Self {
            plan,
            tables,
            slots,
            slot_bias: vec![0.0; bias_len],
            active_frame_pos: Vec::new(),
            stage: BulkStage::default(),
        }
    }

    /// Resets `slot`'s cursors, shadow pools, and bias entries.
    pub fn reset_slot(&mut self, slot: usize) {
        if slot < self.slots.len() {
            self.slots[slot].reset();
            self.zero_bias(slot);
        }
    }

    fn zero_bias(&mut self, slot: usize) {
        let heads = self.plan.total_bias_heads;
        if heads == 0 {
            return;
        }
        let stride = self.plan.config.c_max() * heads;
        self.slot_bias[slot * stride..(slot + 1) * stride].fill(0.0);
    }

    /// Packs `Role::FramePositions` or `Role::SlotBias` launch input.
    pub fn feed_port(
        &self,
        role: Role,
        num_slots: usize,
        filled: usize,
        order: Option<&[usize]>,
    ) -> Result<Tensor, Error> {
        match role {
            Role::FramePositions => {
                let fp = &self.active_frame_pos;
                let at = |i: usize| fp[i.min(fp.len() - 1)];
                let data = match order {
                    Some(perm) => perm.iter().map(|&i| at(i)).collect(),
                    None => (0..filled).map(at).collect(),
                };
                Ok(Tensor::u32(vec![filled], data))
            }
            Role::SlotBias => Ok(Tensor::f32(
                vec![
                    num_slots,
                    self.plan.config.c_max(),
                    self.plan.total_bias_heads,
                ],
                self.slot_bias.clone(),
            )),
            _ => Err(Error::Rows),
        }
    }

    /// Packs frame-indexed M-RoPE coordinates when `uses_mrope` is active.
    pub fn feed_mrope(&self, filled: usize, order: Option<&[usize]>) -> Option<Tensor> {
        if !self.plan.uses_mrope {
            return None;
        }
        let fp = &self.active_frame_pos;
        let at = |i: usize| fp[i.min(fp.len() - 1)];
        let mut data = Vec::with_capacity(filled * 3);
        for i in 0..filled {
            let p = at(order.map_or(i, |perm| perm[i]));
            data.extend_from_slice(&[p, p, p]);
        }
        Some(Tensor::u32(vec![filled, 3], data))
    }

    /// Resident bytes across owned global KV kept buffers.
    pub fn global_bytes(&self, runner: &dyn Run) -> u64 {
        let plan = runner.plan();
        let held = runner.held();
        let mut sum = 0u64;
        for layer in &self.plan.layers {
            for id in [layer.k_kept, layer.v_kept] {
                if let Some(&(_, slot)) = plan.kept.iter().find(|&&(k, _)| k == id) {
                    sum += held.span(slot) as u64;
                }
            }
        }
        sum
    }

    /// Telemetry snapshot for `slot`, if in range.
    pub fn stats(&self, slot: usize, runner: &dyn Run) -> Option<BoundedStats> {
        let st = self.slots.get(slot)?;
        Some(BoundedStats {
            compactions: st.compactions,
            total_compact_ms: st.total_compact_ms,
            max_compact_ms: st.max_compact_ms,
            t_frame: st.t_frame,
            t_true: st.t_true,
            global_kv_bytes: self.global_bytes(runner),
        })
    }

    /// Contiguous frame headroom for `slot` before compaction.
    pub fn chunk_cap(&self, slot: usize) -> Option<usize> {
        let cfg = self.plan.config;
        let tf = self.slots.get(slot)?.t_frame;
        let c_max = cfg.c_max();
        let cap = if tf >= c_max { cfg.slack } else { c_max - tf };
        Some(cap.max(1))
    }

    /// Runs one-shot compaction for `slot` when `t_frame == C_max`.
    pub fn compact_slot(&mut self, runner: &mut dyn Run, slot: usize) -> Result<(), Error> {
        self.compact_slot_with(runner, slot, usize::MAX)
    }

    /// Compacts `slot` using at most `max_threads` parallel workers.
    pub(crate) fn compact_slot_with(
        &mut self,
        runner: &mut dyn Run,
        slot: usize,
        max_threads: usize,
    ) -> Result<(), Error> {
        let table = read_table(runner)?;
        let tbl_ref = table.as_deref();
        let cfg = self.plan.config;
        let (s, m, w, h, c_max) = (cfg.sinks, cfg.merged, cfg.window, cfg.slack, cfg.c_max());

        // Drain any pending async GPU write before timing CPU compaction.
        let mut meta = Vec::with_capacity(self.plan.layers.len());
        let mut all_mapped = true;
        for layer in &self.plan.layers {
            let (ks, ki, kf) = kv_slot(runner, layer.k_kept)?;
            let (vs, vi, vf) = kv_slot(runner, layer.v_kept)?;
            if all_mapped
                && (runner.held_mut().mapped_slot(ks).is_none()
                    || runner.held_mut().mapped_slot(vs).is_none())
            {
                all_mapped = false;
            }
            meta.push((ks, ki, kf, vs, vi, vf));
        }

        let t0 = Instant::now();
        let mapped_reqs = |runner: &dyn Run| -> Vec<(u32, usize, usize)> {
            let held = runner.held();
            meta.iter()
                .flat_map(|&(ks, _, _, vs, _, _)| {
                    [
                        (ks.buffer, ks.start(), held.span(ks)),
                        (vs.buffer, vs.start(), held.span(vs)),
                    ]
                })
                .collect()
        };
        match cfg.mode {
            BoundedKvMode::Streaming => {
                if all_mapped && !meta.is_empty() {
                    let reqs = mapped_reqs(runner);
                    let mut bufs = runner.held_mut().mapped_mut(&reqs);
                    run_mapped_shifts(
                        &mut bufs,
                        &meta,
                        &self.plan.layers,
                        &self.tables,
                        tbl_ref,
                        slot,
                        &cfg,
                        None,
                        max_threads,
                    );
                } else if !meta.is_empty() {
                    self.stage.ensure_layers(meta.len());
                    stream_bulk_layers(
                        runner,
                        &meta,
                        &self.plan.layers,
                        &self.tables,
                        tbl_ref,
                        slot,
                        &cfg,
                        &mut self.stage.k_in,
                        &mut self.stage.v_in,
                        max_threads,
                    )?;
                }
                self.zero_bias(slot);
            }
            BoundedKvMode::Merge => {
                let need_init = !self.slots[slot].pool_ready;
                let spill_pos0 = self.slots[slot].t_true.saturating_sub(w + h);

                if all_mapped && !meta.is_empty() {
                    let reqs = mapped_reqs(runner);
                    let mut bufs = runner.held_mut().mapped_mut(&reqs);
                    let (layers, tables) = (&self.plan.layers, &self.tables);
                    {
                        let bufs_ref: &[&mut [u8]] = &bufs;
                        let mut head_jobs = Vec::with_capacity(self.plan.total_bias_heads);
                        for (li, heads) in self.slots[slot].pools.iter_mut().enumerate() {
                            for (hi, hp) in heads.iter_mut().enumerate() {
                                head_jobs.push((li, hi, hp));
                            }
                        }
                        for_each_parallel(
                            &mut head_jobs,
                            max_threads,
                            |&mut (li, hi, ref mut hp)| {
                                let km = &meta[li];
                                load_head(
                                    hp,
                                    (bufs_ref[2 * li], bufs_ref[2 * li + 1]),
                                    (&km.1, km.2, &km.4, km.5),
                                    Some((tbl_ref, slot)),
                                    hi,
                                    &cfg,
                                    tables[li].as_ref(),
                                    need_init,
                                );
                                merge_head_loaded(hp, spill_pos0, &cfg);
                            },
                        );
                    }
                    run_mapped_shifts(
                        &mut bufs,
                        &meta,
                        layers,
                        tables,
                        tbl_ref,
                        slot,
                        &cfg,
                        Some(&self.slots[slot].pools),
                        max_threads,
                    );
                    self.slots[slot].pool_ready = true;
                } else if !meta.is_empty() {
                    self.stage.ensure_layers(meta.len());
                    stage_merge_download(
                        runner,
                        &meta,
                        tbl_ref,
                        slot,
                        &cfg,
                        need_init,
                        &mut self.stage.k_in,
                        &mut self.stage.v_in,
                        &mut self.stage.k_out,
                        &mut self.stage.v_out,
                    )?;
                    let (layers, tables, k_in, v_in) = (
                        &self.plan.layers,
                        &self.tables,
                        &self.stage.k_in,
                        &self.stage.v_in,
                    );
                    let mut head_jobs = Vec::with_capacity(self.plan.total_bias_heads);
                    for (li, heads) in self.slots[slot].pools.iter_mut().enumerate() {
                        for (hi, hp) in heads.iter_mut().enumerate() {
                            head_jobs.push((li, hi, hp));
                        }
                    }
                    for_each_parallel(&mut head_jobs, max_threads, |&mut (li, hi, ref mut hp)| {
                        let km = &meta[li];
                        load_head(
                            hp,
                            (&k_in[li], &v_in[li]),
                            (&km.1, km.2, &km.4, km.5),
                            None,
                            hi,
                            &cfg,
                            tables[li].as_ref(),
                            need_init,
                        );
                        merge_head_loaded(hp, spill_pos0, &cfg);
                    });
                    let slot_pools = &self.slots[slot].pools;
                    let mut pack_jobs = Vec::with_capacity(meta.len() * 2);
                    for (li, ((ko, vo), km)) in self
                        .stage
                        .k_out
                        .iter_mut()
                        .zip(&mut self.stage.v_out)
                        .zip(&meta)
                        .enumerate()
                    {
                        let (k_rb, v_rb) = (
                            km.1.width as usize * km.2.bytes(),
                            km.4.width as usize * km.5.bytes(),
                        );
                        let (kg, kw) = ko.split_at_mut(m * k_rb);
                        let (vg, vw) = vo.split_at_mut(m * v_rb);
                        pack_jobs.push(BulkPackJob::Merged(li, kg, vg));
                        pack_jobs.push(BulkPackJob::Window(li, kw, vw));
                    }
                    for_each_parallel(&mut pack_jobs, max_threads, |job| match job {
                        BulkPackJob::Merged(li, kg, vg) => {
                            let km = &meta[*li];
                            pack_merged_bulk(
                                &slot_pools[*li],
                                (kg, vg),
                                (&km.1, km.2, &km.4, km.5),
                                m,
                                &layers[*li],
                                tables[*li].as_ref(),
                            );
                        }
                        BulkPackJob::Window(li, kw, vw) => {
                            let km = &meta[*li];
                            shift_win_bulk(
                                (&k_in[*li], &v_in[*li]),
                                (kw, vw),
                                (&km.1, km.2, &km.4, km.5),
                                &cfg,
                                &layers[*li],
                                tables[*li].as_ref(),
                                need_init,
                            );
                        }
                    });
                    self.slots[slot].pool_ready = true;
                    stage_merge_upload(
                        runner,
                        &meta,
                        tbl_ref,
                        slot,
                        &cfg,
                        &self.stage.k_out,
                        &self.stage.v_out,
                    )?;
                }

                self.zero_bias(slot);
                let scale = cfg.bias_scale;
                if scale != 0.0 {
                    let heads = self.plan.total_bias_heads;
                    for (li, layer) in self.plan.layers.iter().enumerate() {
                        for hi in 0..layer.kv_heads {
                            for i in 0..m {
                                let bias = self.slots[slot].pools[li][hi].weight[i].ln() * scale;
                                let idx = (slot * c_max + s + i) * heads + layer.bias_offset + hi;
                                self.slot_bias[idx] = bias;
                            }
                        }
                    }
                }
            }
        }

        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let st = &mut self.slots[slot];
        st.t_frame = cfg.c_keep();
        st.compactions += 1;
        st.total_compact_ms += ms;
        if ms > st.max_compact_ms {
            st.max_compact_ms = ms;
        }
        Ok(())
    }
}

/// Appends `(FrameContext, c_max)` to `sizes` when declared in `graph`.
pub fn add_frame_dim(graph: &Graph, sizes: &mut Vec<(DimName, u64)>) {
    if let Some(d) = graph.dims.iter().find(|d| d.name == FRAME_CONTEXT)
        && !sizes.iter().any(|(name, _)| *name == FRAME_CONTEXT)
    {
        sizes.push((FRAME_CONTEXT, d.size.max()));
    }
}
