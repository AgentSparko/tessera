//! Buffer I/O, RoPE tables, and row shifts for bounded KV.

use crate::bounded_compact::{BulkStage, HeadPool};
use crate::bounded_kv::{BoundedKvConfig, BoundedKvPlan, GlobalKvLayer, RopeSpec};
use tessera_engine_hooks::{Error, Row};
use tessera_graph::{Bf16, DType, E4M3, F16, Pairs};
use tessera_lower::{KeptInfo, Slot};
use tessera_run::{KvBulkOp, Run};

/// Per-layer K and V slot, layout metadata, and storage format.
pub(crate) type KvMeta = (Slot, KeptInfo, DType, Slot, KeptInfo, DType);

/// Precomputed `(sin, cos)` tables for one global layer's RoPE.
pub(crate) struct RopeTables {
    pub(crate) spec: RopeSpec,
    pub(crate) shift_neg_h: Vec<(f32, f32)>,
    inv_pos: Vec<(f32, f32)>,
    fwd_merged: Vec<(f32, f32)>,
}

impl RopeTables {
    pub(crate) fn new(spec: RopeSpec, cfg: &BoundedKvConfig) -> Self {
        let t = spec.turned;
        let c_max = cfg.c_max();
        let shift_neg_h = (0..t)
            .map(|j| spec.angle(-(cfg.slack as i64), j).sin_cos())
            .collect();
        let mut inv_pos = Vec::with_capacity(c_max * t);
        for p in 0..c_max {
            for j in 0..t {
                inv_pos.push(spec.angle(-(p as i64), j).sin_cos());
            }
        }
        let mut fwd_merged = Vec::with_capacity(cfg.merged * t);
        for i in 0..cfg.merged {
            let pos = (cfg.fixed() + i) as i64;
            for j in 0..t {
                fwd_merged.push(spec.angle(pos, j).sin_cos());
            }
        }
        Self {
            spec,
            shift_neg_h,
            inv_pos,
            fwd_merged,
        }
    }

    pub(crate) fn inv_slice(&self, pos: usize) -> &[(f32, f32)] {
        let t = self.spec.turned;
        &self.inv_pos[pos * t..(pos + 1) * t]
    }

    pub(crate) fn fwd_slice(&self, idx: usize) -> &[(f32, f32)] {
        let t = self.spec.turned;
        &self.fwd_merged[idx * t..(idx + 1) * t]
    }
}

#[inline]
pub(crate) fn apply_rope(head: &mut [f32], spec: &RopeSpec, sc: &[(f32, f32)]) {
    for (j, &(sin, cos)) in sc.iter().enumerate() {
        let (a, b) = spec.pair_idx(j);
        let (xa, xb) = (head[a], head[b]);
        head[a] = xa * cos - xb * sin;
        head[b] = xa * sin + xb * cos;
    }
}

/// Compile-time E4M3 byte-to-f32 lookup table (bit-exact).
const FP8_LUT: [f32; 256] = {
    let mut t = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = E4M3(i as u8).to_f32();
        i += 1;
    }
    t
};

/// Bounded worker thread count for `tasks` items.
pub(crate) fn worker_count(tasks: usize, cap: usize) -> usize {
    let avail = std::thread::available_parallelism().map_or(1, |n| n.get());
    tasks.min(avail).min(cap.max(1))
}

/// Runs `f` over `items` across up to `max_threads` scoped workers.
pub(crate) fn for_each_parallel<T: Send, F: Fn(&mut T) + Sync>(
    items: &mut [T],
    max_threads: usize,
    f: F,
) {
    let workers = worker_count(items.len(), max_threads);
    if workers <= 1 {
        for item in items {
            f(item);
        }
        return;
    }
    let chunk = items.len().div_ceil(workers);
    let mut chunks = items.chunks_mut(chunk);
    let Some(first) = chunks.next() else {
        return;
    };
    let f_ref = &f;
    std::thread::scope(|s| {
        for part in chunks {
            s.spawn(move || {
                for item in part {
                    f_ref(item);
                }
            });
        }
        for item in first {
            f_ref(item);
        }
    });
}

pub(crate) fn decode_row(src: &[u8], fmt: DType, dst: &mut [f32]) {
    match fmt {
        DType::F32 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                *d = f32::from_le_bytes(*c);
            }
        }
        DType::Bf16 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = Bf16(u16::from_le_bytes(*c)).to_f32();
            }
        }
        DType::F16 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = F16(u16::from_le_bytes(*c)).to_f32();
            }
        }
        DType::Fp8 => {
            for (d, &b) in dst.iter_mut().zip(src) {
                *d = FP8_LUT[b as usize];
            }
        }
        _ => unreachable!("KV slots require float storage"),
    }
}

pub(crate) fn encode_row(src: &[f32], fmt: DType, dst: &mut [u8]) {
    match fmt {
        DType::F32 => {
            for (&x, c) in src.iter().zip(dst.as_chunks_mut::<4>().0) {
                *c = x.to_le_bytes();
            }
        }
        DType::Bf16 => {
            for (&x, c) in src.iter().zip(dst.as_chunks_mut::<2>().0) {
                *c = Bf16::from(x).0.to_le_bytes();
            }
        }
        DType::F16 => {
            for (&x, c) in src.iter().zip(dst.as_chunks_mut::<2>().0) {
                *c = F16::from(x).0.to_le_bytes();
            }
        }
        DType::Fp8 => {
            for (&x, d) in src.iter().zip(dst) {
                *d = E4M3::from(x).0;
            }
        }
        _ => unreachable!("KV slots require float storage"),
    }
}

pub(crate) fn phys_row(slot: usize, pos: usize, info: &KeptInfo, table: Option<&[u32]>) -> usize {
    if let Some(tbl) = table
        && !info.interleaved
        && info.page_rows < info.context
    {
        let page = info.page_rows as usize;
        let pages_per_slot = (info.context as usize).div_ceil(page);
        let entry = tbl[slot * pages_per_slot + pos / page];
        let phys = (entry & 0x3fff_ffff) as usize;
        return phys * page + (pos % page);
    }
    if info.interleaved {
        pos * info.slots as usize + slot
    } else {
        slot * info.context as usize + pos
    }
}

pub(crate) fn kv_slot(runner: &dyn Run, kept_id: u32) -> Result<(Slot, KeptInfo, DType), Error> {
    let plan = runner.plan();
    let idx = plan
        .kept
        .iter()
        .position(|&(id, _)| id == kept_id)
        .ok_or(Error::Rows)?;
    let slot = plan.kept[idx].1;
    let info = plan.kept_info[idx];
    let fmt = DType::float_named(slot.form.name()).ok_or(Error::Rows)?;
    Ok((slot, info, fmt))
}

pub(crate) fn read_table(runner: &dyn Run) -> Result<Option<Vec<u32>>, Error> {
    let Some(tbl) = runner.plan().table else {
        return Ok(None);
    };
    Ok(Some(runner.held().read_u32s(tbl, tbl.len)?))
}

fn is_contiguous(info: &KeptInfo, table: Option<&[u32]>) -> bool {
    if info.interleaved {
        info.slots == 1
    } else {
        table.is_none() || info.page_rows >= info.context
    }
}

pub(crate) fn fill_merged_k(
    heads: &[HeadPool],
    i: usize,
    kd: usize,
    rope: Option<&RopeTables>,
    buf: &mut [f32],
) {
    for (hi, hp) in heads.iter().enumerate() {
        let dst = &mut buf[hi * kd..(hi + 1) * kd];
        dst.copy_from_slice(&hp.keys[i * kd..(i + 1) * kd]);
        if let Some(rt) = rope {
            apply_rope(dst, &rt.spec, rt.fwd_slice(i));
        }
    }
}

#[inline]
fn rotate_head_raw(
    head: &mut [u8],
    fmt: DType,
    spec: &RopeSpec,
    sc: &[(f32, f32)],
    va: &mut [f32],
    vb: &mut [f32],
) {
    let (eb, t) = (fmt.bytes(), spec.turned);
    match spec.pairs {
        Pairs::Halves => {
            let (lo, hi) = (spec.offset * eb, (spec.offset + spec.width / 2) * eb);
            let span = t * eb;
            decode_row(&head[lo..lo + span], fmt, &mut va[..t]);
            decode_row(&head[hi..hi + span], fmt, &mut vb[..t]);
            for (j, &(sin, cos)) in sc.iter().enumerate() {
                let (xa, xb) = (va[j], vb[j]);
                va[j] = xa * cos - xb * sin;
                vb[j] = xa * sin + xb * cos;
            }
            encode_row(&va[..t], fmt, &mut head[lo..lo + span]);
            encode_row(&vb[..t], fmt, &mut head[hi..hi + span]);
        }
        Pairs::Adjacent => {
            let (lo, span) = (spec.offset * eb, 2 * t * eb);
            decode_row(&head[lo..lo + span], fmt, &mut va[..2 * t]);
            for (j, &(sin, cos)) in sc.iter().enumerate() {
                let (xa, xb) = (va[2 * j], va[2 * j + 1]);
                va[2 * j] = xa * cos - xb * sin;
                va[2 * j + 1] = xa * sin + xb * cos;
            }
            encode_row(&va[..2 * t], fmt, &mut head[lo..lo + span]);
        }
    }
}

#[inline]
fn rotate_row_raw(
    row: &mut [u8],
    fmt: DType,
    layer: &GlobalKvLayer,
    spec: &RopeSpec,
    sc: &[(f32, f32)],
    va: &mut [f32],
    vb: &mut [f32],
) {
    let hb = layer.k_head_dim * fmt.bytes();
    for hi in 0..layer.kv_heads {
        rotate_head_raw(&mut row[hi * hb..(hi + 1) * hb], fmt, spec, sc, va, vb);
    }
}

/// Applies RoPE `(sin, cos)` slice `sc` to contiguous K rows.
pub(crate) fn rotate_k_raw(
    raw: &mut [u8],
    width: usize,
    fmt: DType,
    layer: &GlobalKvLayer,
    spec: &RopeSpec,
    sc: &[(f32, f32)],
) {
    let row_bytes = width * fmt.bytes();
    let mut va = vec![0.0f32; spec.turned * 2];
    let mut vb = vec![0.0f32; spec.turned];
    for row in raw.chunks_exact_mut(row_bytes) {
        rotate_row_raw(row, fmt, layer, spec, sc, &mut va, &mut vb);
    }
}

/// Copies and delta-rotates K rows inside mapped buffer.
fn shift_k_span_mapped(
    mapped: &mut [u8],
    (info, fmt): (&KeptInfo, DType),
    table: Option<&[u32]>,
    seq_slot: usize,
    (src0, dst0, count): (usize, usize, usize),
    layer: &GlobalKvLayer,
    rope: Option<(&RopeSpec, &[(f32, f32)])>,
) {
    if count == 0 {
        return;
    }
    let width = info.width as usize;
    let row_bytes = width * fmt.bytes();
    if is_contiguous(info, table) {
        let src_off = phys_row(seq_slot, src0, info, table) * row_bytes;
        let dst_off = phys_row(seq_slot, dst0, info, table) * row_bytes;
        let span = count * row_bytes;
        mapped.copy_within(src_off..src_off + span, dst_off);
        if let Some((spec, sc)) = rope {
            rotate_k_raw(
                &mut mapped[dst_off..dst_off + span],
                width,
                fmt,
                layer,
                spec,
                sc,
            );
        }
        return;
    }
    let turned = rope.map_or(0, |(sp, _)| sp.turned);
    let (mut va, mut vb) = (vec![0.0f32; turned * 2], vec![0.0f32; turned]);
    for j in 0..count {
        let src_off = phys_row(seq_slot, src0 + j, info, table) * row_bytes;
        let dst_off = phys_row(seq_slot, dst0 + j, info, table) * row_bytes;
        mapped.copy_within(src_off..src_off + row_bytes, dst_off);
        if let Some((spec, sc)) = rope {
            rotate_row_raw(
                &mut mapped[dst_off..dst_off + row_bytes],
                fmt,
                layer,
                spec,
                sc,
                &mut va,
                &mut vb,
            );
        }
    }
}

pub(crate) fn shift_k_mapped(
    mapped: &mut [u8],
    (info, fmt): (&KeptInfo, DType),
    (table, seq_slot): (Option<&[u32]>, usize),
    cfg: &BoundedKvConfig,
    layer: &GlobalKvLayer,
    rope: Option<&RopeTables>,
    pools: Option<&[HeadPool]>,
) {
    let width = info.width as usize;
    let row_bytes = width * fmt.bytes();
    let (s, m, w, h) = (cfg.fixed(), cfg.merged, cfg.window, cfg.slack);
    let kd = layer.k_head_dim;
    let neg_h = rope.map(|rt| (&rt.spec, rt.shift_neg_h.as_slice()));

    if let Some(heads) = pools {
        let mut buf = vec![0.0f32; width];
        for i in 0..m {
            fill_merged_k(heads, i, kd, rope, &mut buf);
            let off = phys_row(seq_slot, s + i, info, table) * row_bytes;
            encode_row(&buf, fmt, &mut mapped[off..off + row_bytes]);
        }
        shift_k_span_mapped(
            mapped,
            (info, fmt),
            table,
            seq_slot,
            (s + m + h, s + m, w),
            layer,
            neg_h,
        );
        return;
    }
    shift_k_span_mapped(
        mapped,
        (info, fmt),
        table,
        seq_slot,
        (s + h, s, m + w),
        layer,
        neg_h,
    );
}

pub(crate) fn shift_v_mapped(
    mapped: &mut [u8],
    (info, fmt): (&KeptInfo, DType),
    (table, seq_slot): (Option<&[u32]>, usize),
    cfg: &BoundedKvConfig,
    layer: &GlobalKvLayer,
    pools: Option<&[HeadPool]>,
) {
    let width = info.width as usize;
    let row_bytes = width * fmt.bytes();
    let (s, m, w, h) = (cfg.fixed(), cfg.merged, cfg.window, cfg.slack);
    let vd = layer.v_head_dim;
    let contig = is_contiguous(info, table);
    let copy_span = |buf: &mut [u8], src0: usize, dst0: usize, count: usize| {
        if count == 0 {
            return;
        }
        if contig {
            let src_off = phys_row(seq_slot, src0, info, table) * row_bytes;
            let dst_off = phys_row(seq_slot, dst0, info, table) * row_bytes;
            buf.copy_within(src_off..src_off + count * row_bytes, dst_off);
            return;
        }
        for j in 0..count {
            let src_off = phys_row(seq_slot, src0 + j, info, table) * row_bytes;
            let dst_off = phys_row(seq_slot, dst0 + j, info, table) * row_bytes;
            buf.copy_within(src_off..src_off + row_bytes, dst_off);
        }
    };

    if let Some(heads) = pools {
        let mut buf = vec![0.0f32; width];
        for i in 0..m {
            for (hi, hp) in heads.iter().enumerate() {
                buf[hi * vd..(hi + 1) * vd].copy_from_slice(&hp.vals[i * vd..(i + 1) * vd]);
            }
            let off = phys_row(seq_slot, s + i, info, table) * row_bytes;
            encode_row(&buf, fmt, &mut mapped[off..off + row_bytes]);
        }
        copy_span(mapped, s + m + h, s + m, w);
        return;
    }
    copy_span(mapped, s + h, s, m + w);
}

/// Attempts on-device KV row shift and delta-RoPE across layers.
pub(crate) fn try_shift_layers(
    runner: &mut dyn Run,
    meta: &[KvMeta],
    plan: &BoundedKvPlan,
    tables: &[Option<RopeTables>],
    (table, slot): (Option<&[u32]>, usize),
    (src0, dst0, count): (usize, usize, usize),
) -> Result<bool, Error> {
    if count == 0 || meta.is_empty() {
        return Ok(true);
    }
    let mut rows: Vec<(Vec<u32>, Vec<u32>, Vec<f32>)> = Vec::with_capacity(meta.len() * 2);
    for (li, km) in meta.iter().enumerate() {
        let mut k_src = Vec::with_capacity(count);
        let mut k_dst = Vec::with_capacity(count);
        let mut v_src = Vec::with_capacity(count);
        let mut v_dst = Vec::with_capacity(count);
        for j in 0..count {
            k_src.push(phys_row(slot, src0 + j, &km.1, table) as u32);
            k_dst.push(phys_row(slot, dst0 + j, &km.1, table) as u32);
            v_src.push(phys_row(slot, src0 + j, &km.4, table) as u32);
            v_dst.push(phys_row(slot, dst0 + j, &km.4, table) as u32);
        }
        let mut sc = Vec::new();
        if let Some(rt) = tables[li].as_ref() {
            sc.reserve(rt.shift_neg_h.len() * 2);
            for &(s, c) in &rt.shift_neg_h {
                sc.push(s);
                sc.push(c);
            }
        }
        rows.push((k_src, k_dst, sc));
        rows.push((v_src, v_dst, Vec::new()));
    }
    let mut ops = Vec::with_capacity(meta.len() * 2);
    for (li, km) in meta.iter().enumerate() {
        let layer = &plan.layers[li];
        let (k_src, k_dst, sc) = &rows[2 * li];
        let (v_src, v_dst, _) = &rows[2 * li + 1];
        let (ro, rw, rt, adj) = match tables[li].as_ref() {
            Some(t) => (
                t.spec.offset as u32,
                t.spec.width as u32,
                t.spec.turned as u32,
                u32::from(matches!(t.spec.pairs, Pairs::Adjacent)),
            ),
            None => (0, 0, 0, 0),
        };
        ops.push((
            km.0,
            km.2,
            [
                km.1.width,
                layer.kv_heads as u32,
                layer.k_head_dim as u32,
                ro,
                rw,
                rt,
                adj,
            ],
            sc.as_slice(),
            k_src.as_slice(),
            k_dst.as_slice(),
        ));
        ops.push((
            km.3,
            km.5,
            [
                km.4.width,
                layer.kv_heads as u32,
                layer.v_head_dim as u32,
                0,
                0,
                0,
                0,
            ],
            &[],
            v_src.as_slice(),
            v_dst.as_slice(),
        ));
    }
    Ok(runner.kv_bulk(KvBulkOp::Shift(&ops))?)
}

fn collect_dl_spans<'a>(
    (slot, info, fmt): (Slot, &KeptInfo, DType),
    (table, seq_slot): (Option<&[u32]>, usize),
    range: std::ops::Range<usize>,
    mut dst: &'a mut [u8],
    out: &mut Vec<(Slot, usize, &'a mut [u8])>,
) {
    let row_bytes = info.width as usize * fmt.bytes();
    let mut pos = range.start;
    while pos < range.end {
        let remaining = range.end - pos;
        let take = if is_contiguous(info, table) {
            remaining
        } else if info.interleaved {
            1
        } else {
            let page = info.page_rows as usize;
            remaining.min(page - pos % page)
        };
        let device = phys_row(seq_slot, pos, info, table) * row_bytes;
        let (head, tail) = dst.split_at_mut(take * row_bytes);
        out.push((slot, device, head));
        dst = tail;
        pos += take;
    }
}

fn collect_ul_spans<'a>(
    (slot, info, fmt): (Slot, &KeptInfo, DType),
    (table, seq_slot): (Option<&[u32]>, usize),
    range: std::ops::Range<usize>,
    src: &'a [u8],
    out: &mut Vec<(Slot, usize, &'a [u8])>,
) {
    let row_bytes = info.width as usize * fmt.bytes();
    let mut pos = range.start;
    while pos < range.end {
        let remaining = range.end - pos;
        let take = if is_contiguous(info, table) {
            remaining
        } else if info.interleaved {
            1
        } else {
            let page = info.page_rows as usize;
            remaining.min(page - pos % page)
        };
        let device = phys_row(seq_slot, pos, info, table) * row_bytes;
        let host = (pos - range.start) * row_bytes;
        out.push((slot, device, &src[host..host + take * row_bytes]));
        pos += take;
    }
}

/// Bulk-downloads `range` across all layers via batched pinned DMA.
pub(crate) fn batch_download_layers(
    runner: &mut dyn Run,
    meta: &[KvMeta],
    at: (Option<&[u32]>, usize),
    range: std::ops::Range<usize>,
    (k_bufs, v_bufs): (&mut [Vec<u8>], &mut [Vec<u8>]),
    row_off: usize,
) -> Result<(), Error> {
    if range.is_empty() {
        return Ok(());
    }
    let mut spans = Vec::new();
    for ((km, kb), vb) in meta.iter().zip(k_bufs.iter_mut()).zip(v_bufs.iter_mut()) {
        let (krb, vrb) = (
            km.1.width as usize * km.2.bytes(),
            km.4.width as usize * km.5.bytes(),
        );
        let k_len = range.len() * krb;
        let v_len = range.len() * vrb;
        collect_dl_spans(
            (km.0, &km.1, km.2),
            at,
            range.clone(),
            &mut kb[row_off * krb..row_off * krb + k_len],
            &mut spans,
        );
        collect_dl_spans(
            (km.3, &km.4, km.5),
            at,
            range.clone(),
            &mut vb[row_off * vrb..row_off * vrb + v_len],
            &mut spans,
        );
    }
    if runner.kv_bulk(KvBulkOp::Download(&mut spans))? {
        return Ok(());
    }
    for (s, off, dst) in spans {
        runner.held().download(s, off, dst)?;
    }
    Ok(())
}

/// Bulk-uploads `range` across all layers via batched pinned DMA.
pub(crate) fn batch_upload_layers(
    runner: &mut dyn Run,
    meta: &[KvMeta],
    at: (Option<&[u32]>, usize),
    range: std::ops::Range<usize>,
    (k_bufs, v_bufs): (&[Vec<u8>], &[Vec<u8>]),
) -> Result<(), Error> {
    if range.is_empty() {
        return Ok(());
    }
    let mut spans = Vec::new();
    for (li, km) in meta.iter().enumerate() {
        let (krb, vrb) = (
            km.1.width as usize * km.2.bytes(),
            km.4.width as usize * km.5.bytes(),
        );
        collect_ul_spans(
            (km.0, &km.1, km.2),
            at,
            range.clone(),
            &k_bufs[li][..range.len() * krb],
            &mut spans,
        );
        collect_ul_spans(
            (km.3, &km.4, km.5),
            at,
            range.clone(),
            &v_bufs[li][..range.len() * vrb],
            &mut spans,
        );
    }
    if runner.kv_bulk(KvBulkOp::Upload(&spans))? {
        return Ok(());
    }
    for (s, off, src) in spans {
        runner.held_mut().upload_at(s, off, src)?;
    }
    Ok(())
}

/// Bulk Streaming compaction across all layers for non-mapped devices.
pub(crate) fn stream_bulk_layers(
    runner: &mut dyn Run,
    meta: &[KvMeta],
    plan: &BoundedKvPlan,
    tables: &[Option<RopeTables>],
    at: (Option<&[u32]>, usize),
    stage: &mut BulkStage,
    max_threads: usize,
) -> Result<(), Error> {
    let (layers, cfg) = (&plan.layers, &plan.config);
    let (k_stage, v_stage) = (&mut stage.k_in, &mut stage.v_in);
    let (s, m, w, h) = (cfg.fixed(), cfg.merged, cfg.window, cfg.slack);
    let count = m + w;
    let (sr, dr) = (s + h..s + h + count, s..s + count);
    let splits = (worker_count(meta.len() * 4, max_threads) / meta.len().max(1)).max(1);
    for (li, km) in meta.iter().enumerate() {
        k_stage[li].resize(count * km.1.width as usize * km.2.bytes(), 0);
        v_stage[li].resize(count * km.4.width as usize * km.5.bytes(), 0);
    }
    batch_download_layers(runner, meta, at, sr, (k_stage, v_stage), 0)?;
    let mut jobs: Vec<(usize, &mut [u8])> = Vec::with_capacity(meta.len() * splits);
    for (li, kb) in k_stage[..meta.len()].iter_mut().enumerate() {
        if tables[li].is_none() {
            continue;
        }
        let rb = meta[li].1.width as usize * meta[li].2.bytes();
        let chunk_rows = count.div_ceil(splits).max(1);
        for part in kb.chunks_mut(chunk_rows * rb) {
            jobs.push((li, part));
        }
    }
    for_each_parallel(&mut jobs, max_threads, |&mut (li, ref mut raw)| {
        if let Some(rt) = tables[li].as_ref() {
            let (mw, mf) = (meta[li].1.width as usize, meta[li].2);
            rotate_k_raw(raw, mw, mf, &layers[li], &rt.spec, &rt.shift_neg_h);
        }
    });
    batch_upload_layers(runner, meta, at, dr, (k_stage, v_stage))?;
    Ok(())
}

/// Bulk-downloads merge inputs into per-layer staging buffers.
pub(crate) fn stage_merge_download(
    runner: &mut dyn Run,
    meta: &[KvMeta],
    at: (Option<&[u32]>, usize),
    cfg: &BoundedKvConfig,
    (need_init, with_window): (bool, bool),
    stage: &mut BulkStage,
) -> Result<(), Error> {
    let BulkStage {
        k_in,
        v_in,
        k_out,
        v_out,
    } = stage;
    let (s, m, w, h, c_max) = (cfg.fixed(), cfg.merged, cfg.window, cfg.slack, cfg.c_max());
    let spill_rows = if need_init { m + h } else { h };
    let dl_rows = spill_rows + if with_window { w } else { 0 };
    let up_rows = m + if with_window { w } else { 0 };
    let start = if need_init { s } else { s + m };
    let end = if with_window { c_max } else { s + m + h };
    for (li, km) in meta.iter().enumerate() {
        let (krb, vrb) = (
            km.1.width as usize * km.2.bytes(),
            km.4.width as usize * km.5.bytes(),
        );
        k_in[li].resize(dl_rows * krb, 0);
        v_in[li].resize(dl_rows * vrb, 0);
        k_out[li].resize(up_rows * krb, 0);
        v_out[li].resize(up_rows * vrb, 0);
    }
    batch_download_layers(runner, meta, at, start..end, (k_in, v_in), 0)?;
    Ok(())
}

/// Bulk-uploads merged pool and optional shifted window rows.
pub(crate) fn stage_merge_upload(
    runner: &mut dyn Run,
    meta: &[KvMeta],
    at: (Option<&[u32]>, usize),
    cfg: &BoundedKvConfig,
    with_window: bool,
    out: (&[Vec<u8>], &[Vec<u8>]),
) -> Result<(), Error> {
    let (s, m, w) = (cfg.fixed(), cfg.merged, cfg.window);
    let end = s + m + if with_window { w } else { 0 };
    batch_upload_layers(runner, meta, at, s..end, out)?;
    Ok(())
}

/// Resident bytes across owned global KV kept buffers.
pub fn global_kept_bytes(graph: &tessera_graph::Graph, runner: &dyn Run) -> u64 {
    let globals = crate::bounded_kv::global_kept_indices(graph);
    let held = runner.held();
    runner
        .plan()
        .kept
        .iter()
        .filter(|&&(kept_idx, _)| globals.contains(&(kept_idx as usize)))
        .map(|&(_, slot)| held.span(slot) as u64)
        .sum()
}

impl crate::BoundedState {
    /// Compacts full slots and returns next chunk end.
    pub fn prepare_chunk(
        &mut self,
        runner: &mut dyn Run,
        rows: &[Row],
        cursor: usize,
        ring_chunk: usize,
    ) -> Result<usize, Error> {
        let (c_max, num_slots) = (self.plan.config.c_max(), self.slots.len());
        let ring_cap = if ring_chunk > 0 {
            ring_chunk
        } else {
            usize::MAX
        };
        let mut seen_first = vec![false; num_slots];
        for r in &rows[cursor..] {
            let s = r.slot as usize;
            if s >= num_slots {
                return Err(Error::RowPlace);
            }
            if !seen_first[s] {
                seen_first[s] = true;
                if r.position == 0 && self.slots[s].t_true > 0 {
                    self.reset_slot(s);
                }
            }
        }
        for (s, &seen) in seen_first.iter().enumerate() {
            if seen && self.slots[s].t_frame >= c_max {
                self.compact_slot(runner, s)?;
            }
        }
        let mut cur_frame: Vec<usize> = self.slots.iter().map(|st| st.t_frame).collect();
        let mut per_slot_cnt = vec![0usize; num_slots];
        self.active_frame_pos.clear();
        let mut end = cursor;
        while end < rows.len() {
            let r = rows[end];
            let s = r.slot as usize;
            if r.position == 0 && end > cursor && per_slot_cnt[s] > 0 {
                break;
            }
            if cur_frame[s] >= c_max || per_slot_cnt[s] >= ring_cap {
                break;
            }
            self.active_frame_pos.push(cur_frame[s] as u32);
            cur_frame[s] += 1;
            per_slot_cnt[s] += 1;
            end += 1;
        }
        if end == cursor {
            return Err(Error::Rows);
        }
        Ok(end)
    }

    /// Advances slot frame and true cursors after a chunk finishes.
    pub fn commit_chunk(&mut self, chunk: &[Row]) {
        for (i, r) in chunk.iter().enumerate() {
            let st = &mut self.slots[r.slot as usize];
            st.t_frame = self.active_frame_pos[i] as usize + 1;
            st.t_true = st.t_true.max(r.position as usize + 1);
        }
        self.active_frame_pos.clear();
    }

    /// Advances cursors for each row where `keep[i]` is true.
    pub fn commit_masked(&mut self, chunk: &[Row], keep: &[bool]) {
        for (i, r) in chunk.iter().enumerate() {
            if keep.get(i).copied().unwrap_or(false) {
                let st = &mut self.slots[r.slot as usize];
                st.t_frame = self.active_frame_pos[i] as usize + 1;
                st.t_true = st.t_true.max(r.position as usize + 1);
            }
        }
    }
}

/// Maps global pick positions in `cur..end` to chunk-local indices.
pub fn chunk_picks(picks: &[u32], cur: usize, end: usize) -> (Vec<u32>, Vec<usize>) {
    let (mut local, mut idx) = (Vec::new(), Vec::new());
    for (k, &pos) in picks.iter().enumerate() {
        if (cur..end).contains(&(pos as usize)) {
            local.push((pos as usize - cur) as u32);
            idx.push(k);
        }
    }
    (local, idx)
}
