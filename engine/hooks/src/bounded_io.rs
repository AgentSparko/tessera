//! Buffer I/O, RoPE tables, and row shifts for bounded KV.

use crate::Error;
use crate::bounded_compact::HeadPool;
use crate::bounded_kv::{BoundedKvConfig, GlobalKvLayer, RopeSpec};
use tessera_graph::{Bf16, E4M3, F16, Pairs};
use tessera_lower::{KeptInfo, Slot};
use tessera_run::Run;

/// Per-layer K and V slot, layout metadata, and storage format.
pub(crate) type KvMeta = (Slot, KeptInfo, KvFmt, Slot, KeptInfo, KvFmt);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum KvFmt {
    F32,
    Bf16,
    F16,
    Fp8,
}

impl KvFmt {
    pub(crate) fn from_name(name: &str) -> Result<Self, Error> {
        match name {
            "f32" => Ok(Self::F32),
            "bf16" => Ok(Self::Bf16),
            "f16" => Ok(Self::F16),
            "fp8" | "e4m3" => Ok(Self::Fp8),
            _ => Err(Error::Rows),
        }
    }

    pub(crate) fn bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::Fp8 => 1,
        }
    }
}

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
            let pos = (cfg.sinks + i) as i64;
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

pub(crate) fn decode_row(src: &[u8], fmt: KvFmt, dst: &mut [f32]) {
    match fmt {
        KvFmt::F32 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
                *d = f32::from_le_bytes(*c);
            }
        }
        KvFmt::Bf16 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = Bf16(u16::from_le_bytes(*c)).to_f32();
            }
        }
        KvFmt::F16 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = F16(u16::from_le_bytes(*c)).to_f32();
            }
        }
        KvFmt::Fp8 => {
            for (d, &b) in dst.iter_mut().zip(src) {
                *d = FP8_LUT[b as usize];
            }
        }
    }
}

pub(crate) fn encode_row(src: &[f32], fmt: KvFmt, dst: &mut [u8]) {
    match fmt {
        KvFmt::F32 => {
            for (&x, c) in src.iter().zip(dst.as_chunks_mut::<4>().0) {
                *c = x.to_le_bytes();
            }
        }
        KvFmt::Bf16 => {
            for (&x, c) in src.iter().zip(dst.as_chunks_mut::<2>().0) {
                *c = Bf16::from(x).0.to_le_bytes();
            }
        }
        KvFmt::F16 => {
            for (&x, c) in src.iter().zip(dst.as_chunks_mut::<2>().0) {
                *c = F16::from(x).0.to_le_bytes();
            }
        }
        KvFmt::Fp8 => {
            for (&x, d) in src.iter().zip(dst) {
                *d = E4M3::from(x).0;
            }
        }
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

pub(crate) fn kv_slot(runner: &dyn Run, kept_id: u32) -> Result<(Slot, KeptInfo, KvFmt), Error> {
    let plan = runner.plan();
    let idx = plan
        .kept
        .iter()
        .position(|&(id, _)| id == kept_id)
        .ok_or(Error::Rows)?;
    let slot = plan.kept[idx].1;
    let info = plan.kept_info[idx];
    let fmt = KvFmt::from_name(slot.form.name())?;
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

/// Bulk-downloads `range` of logical rows into contiguous `out_raw`.
pub(crate) fn bulk_download_range(
    runner: &dyn Run,
    (slot, info, fmt): (Slot, &KeptInfo, KvFmt),
    table: Option<&[u32]>,
    seq_slot: usize,
    range: std::ops::Range<usize>,
    out_raw: &mut [u8],
) -> Result<(), Error> {
    if range.is_empty() {
        return Ok(());
    }
    let row_bytes = info.width as usize * fmt.bytes();
    if is_contiguous(info, table) {
        let dev_off = phys_row(seq_slot, range.start, info, table) * row_bytes;
        runner.held().download(slot, dev_off, out_raw)?;
        return Ok(());
    }
    if let Some(tbl) = table
        && !info.interleaved
        && info.page_rows < info.context
    {
        let page = info.page_rows as usize;
        let pages_per_slot = (info.context as usize).div_ceil(page);
        let mut p = range.start;
        while p < range.end {
            let in_page = p % page;
            let take = (page - in_page).min(range.end - p);
            let entry = tbl[seq_slot * pages_per_slot + p / page];
            let phys = (entry & 0x3fff_ffff) as usize;
            let dev_off = (phys * page + in_page) * row_bytes;
            let host_off = (p - range.start) * row_bytes;
            let len = take * row_bytes;
            runner
                .held()
                .download(slot, dev_off, &mut out_raw[host_off..host_off + len])?;
            p += take;
        }
        return Ok(());
    }
    for (k, pos) in range.enumerate() {
        let dev_off = phys_row(seq_slot, pos, info, table) * row_bytes;
        let host_off = k * row_bytes;
        runner
            .held()
            .download(slot, dev_off, &mut out_raw[host_off..host_off + row_bytes])?;
    }
    Ok(())
}

/// Bulk-uploads contiguous `src_raw` into `range` of logical rows.
pub(crate) fn bulk_upload_range(
    runner: &mut dyn Run,
    (slot, info, fmt): (Slot, &KeptInfo, KvFmt),
    table: Option<&[u32]>,
    seq_slot: usize,
    range: std::ops::Range<usize>,
    src_raw: &[u8],
) -> Result<(), Error> {
    if range.is_empty() {
        return Ok(());
    }
    let row_bytes = info.width as usize * fmt.bytes();
    if is_contiguous(info, table) {
        let dev_off = phys_row(seq_slot, range.start, info, table) * row_bytes;
        runner.held_mut().upload_at(slot, dev_off, src_raw)?;
        return Ok(());
    }
    if let Some(tbl) = table
        && !info.interleaved
        && info.page_rows < info.context
    {
        let page = info.page_rows as usize;
        let pages_per_slot = (info.context as usize).div_ceil(page);
        let mut p = range.start;
        while p < range.end {
            let in_page = p % page;
            let take = (page - in_page).min(range.end - p);
            let entry = tbl[seq_slot * pages_per_slot + p / page];
            let phys = (entry & 0x3fff_ffff) as usize;
            let dev_off = (phys * page + in_page) * row_bytes;
            let host_off = (p - range.start) * row_bytes;
            let len = take * row_bytes;
            runner
                .held_mut()
                .upload_at(slot, dev_off, &src_raw[host_off..host_off + len])?;
            p += take;
        }
        return Ok(());
    }
    for (k, pos) in range.enumerate() {
        let dev_off = phys_row(seq_slot, pos, info, table) * row_bytes;
        let host_off = k * row_bytes;
        runner
            .held_mut()
            .upload_at(slot, dev_off, &src_raw[host_off..host_off + row_bytes])?;
    }
    Ok(())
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
    fmt: KvFmt,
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
    fmt: KvFmt,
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
    fmt: KvFmt,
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
#[allow(clippy::too_many_arguments)]
fn shift_k_span_mapped(
    mapped: &mut [u8],
    (info, fmt): (&KeptInfo, KvFmt),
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn shift_k_mapped(
    mapped: &mut [u8],
    (info, fmt): (&KeptInfo, KvFmt),
    table: Option<&[u32]>,
    seq_slot: usize,
    cfg: &BoundedKvConfig,
    layer: &GlobalKvLayer,
    rope: Option<&RopeTables>,
    pools: Option<&[HeadPool]>,
) {
    let width = info.width as usize;
    let row_bytes = width * fmt.bytes();
    let (s, m, w, h) = (cfg.sinks, cfg.merged, cfg.window, cfg.slack);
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn shift_v_mapped(
    mapped: &mut [u8],
    (info, fmt): (&KeptInfo, KvFmt),
    table: Option<&[u32]>,
    seq_slot: usize,
    cfg: &BoundedKvConfig,
    layer: &GlobalKvLayer,
    pools: Option<&[HeadPool]>,
) {
    let width = info.width as usize;
    let row_bytes = width * fmt.bytes();
    let (s, m, w, h) = (cfg.sinks, cfg.merged, cfg.window, cfg.slack);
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

/// Bulk Streaming compaction across all layers for non-mapped devices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_bulk_layers(
    runner: &mut dyn Run,
    meta: &[KvMeta],
    layers: &[GlobalKvLayer],
    tables: &[Option<RopeTables>],
    table: Option<&[u32]>,
    slot: usize,
    cfg: &BoundedKvConfig,
    k_stage: &mut [Vec<u8>],
    v_stage: &mut [Vec<u8>],
    max_threads: usize,
) -> Result<(), Error> {
    let (s, m, w, h) = (cfg.sinks, cfg.merged, cfg.window, cfg.slack);
    let count = m + w;
    let (sr, dr) = (s + h..s + h + count, s..s + count);
    let splits = (worker_count(meta.len() * 4, max_threads) / meta.len().max(1)).max(1);
    for (li, km) in meta.iter().enumerate() {
        k_stage[li].resize(count * km.1.width as usize * km.2.bytes(), 0);
        v_stage[li].resize(count * km.4.width as usize * km.5.bytes(), 0);
        let (ks, vs) = ((km.0, &km.1, km.2), (km.3, &km.4, km.5));
        bulk_download_range(runner, ks, table, slot, sr.clone(), &mut k_stage[li])?;
        bulk_download_range(runner, vs, table, slot, sr.clone(), &mut v_stage[li])?;
    }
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
    for (li, km) in meta.iter().enumerate() {
        let (ks, vs) = ((km.0, &km.1, km.2), (km.3, &km.4, km.5));
        bulk_upload_range(runner, ks, table, slot, dr.clone(), &k_stage[li])?;
        bulk_upload_range(runner, vs, table, slot, dr.clone(), &v_stage[li])?;
    }
    Ok(())
}

/// Bulk-downloads merge inputs into per-layer staging buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stage_merge_download(
    runner: &dyn Run,
    meta: &[KvMeta],
    table: Option<&[u32]>,
    slot: usize,
    cfg: &BoundedKvConfig,
    need_init: bool,
    k_in: &mut [Vec<u8>],
    v_in: &mut [Vec<u8>],
    k_out: &mut [Vec<u8>],
    v_out: &mut [Vec<u8>],
) -> Result<(), Error> {
    let (s, m, w, h, c_max) = (cfg.sinks, cfg.merged, cfg.window, cfg.slack, cfg.c_max());
    let (dl_rows, up_rows) = (if need_init { m + h + w } else { h + w }, m + w);
    let start = if need_init { s } else { s + m };
    for (li, km) in meta.iter().enumerate() {
        let (krb, vrb) = (
            km.1.width as usize * km.2.bytes(),
            km.4.width as usize * km.5.bytes(),
        );
        k_in[li].resize(dl_rows * krb, 0);
        v_in[li].resize(dl_rows * vrb, 0);
        k_out[li].resize(up_rows * krb, 0);
        v_out[li].resize(up_rows * vrb, 0);
        let (ks, vs) = ((km.0, &km.1, km.2), (km.3, &km.4, km.5));
        bulk_download_range(runner, ks, table, slot, start..c_max, &mut k_in[li])?;
        bulk_download_range(runner, vs, table, slot, start..c_max, &mut v_in[li])?;
    }
    Ok(())
}

/// Bulk-uploads merged pool and shifted window rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stage_merge_upload(
    runner: &mut dyn Run,
    meta: &[KvMeta],
    table: Option<&[u32]>,
    slot: usize,
    cfg: &BoundedKvConfig,
    k_out: &[Vec<u8>],
    v_out: &[Vec<u8>],
) -> Result<(), Error> {
    let (s, m, w) = (cfg.sinks, cfg.merged, cfg.window);
    for (li, km) in meta.iter().enumerate() {
        let (ks, vs) = ((km.0, &km.1, km.2), (km.3, &km.4, km.5));
        bulk_upload_range(runner, ks, table, slot, s..s + m + w, &k_out[li])?;
        bulk_upload_range(runner, vs, table, slot, s..s + m + w, &v_out[li])?;
    }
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
        rows: &[crate::Row],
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
    pub fn commit_chunk(&mut self, chunk: &[crate::Row]) {
        for (i, r) in chunk.iter().enumerate() {
            let st = &mut self.slots[r.slot as usize];
            st.t_frame = self.active_frame_pos[i] as usize + 1;
            st.t_true = st.t_true.max(r.position as usize + 1);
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
