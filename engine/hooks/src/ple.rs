//! Host-side n-gram embedding tables for layer PLE / Engram inputs.

use crate::Row;
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use tessera_interp::Tensor;

mod format;
#[cfg(test)]
mod format_test;
mod pool;
#[cfg(test)]
mod pool_test;
mod shard;
pub use format::{HEAD_SHARD_MAX_ROWS, PleShard, engram_tables, ple_table_in};
use format::{check_shards, hash_all_tables, ple_disk_bytes, use_direct_io};
use pool::{BgWorker, MultiSpan, ReadPool, Span, StoreState, open_shard_files, read_multi};
pub use shard::{owned_slice, pack_f32_bytes, ple_is_owned, scatter_head_shards};
use tessera_kv::file_at::{RangeCache, check_extent, open_direct_map};
pub use tessera_mem::ple::{PleRowFormat, TrellisScales};
use tessera_mem::trellis::{self, Codebook};

/// Checks that inverse row map is injective and in bounds.
pub(super) fn valid_inv(rows_len: usize, filled: Option<usize>, inv: Option<&[u32]>) -> bool {
    let Some(inv) = inv else {
        return true;
    };
    if inv.len() != rows_len {
        return false;
    }
    let mut seen = std::collections::HashSet::with_capacity(inv.len());
    inv.iter().all(|&dst| {
        let dst = dst as usize;
        filled.is_none_or(|n| dst < n) && seen.insert(dst)
    })
}

/// Configuration for one on-disk n-gram embedding table.
#[derive(Clone, Debug)]
pub struct PleTable {
    /// Contiguous row shards covering logical rows `0..total_rows`.
    pub shards: Vec<PleShard>,
    pub format: PleRowFormat,
    /// One per n-gram place, the current token first.
    pub multipliers: Vec<i64>,
    /// Per head, its first row. Bigram heads come first.
    pub offsets: Vec<i64>,
    /// Per head, its row count.
    pub vocab_sizes: Vec<i64>,
    pub token_map: Option<Vec<i32>>,
    pub row_dim: Option<usize>,
    pub cache_rows: Option<usize>,
    pub trellis: Option<Arc<TrellisScales>>,
}

impl PleTable {
    pub fn heads(&self) -> usize {
        self.offsets.len()
    }

    fn misfit(&self, row_dim: usize) -> Option<String> {
        let heads = self.heads();
        if row_dim == 0 {
            return Some("PLE row_dim must be positive".into());
        }
        if self.vocab_sizes.len() != heads {
            return Some(format!(
                "{heads} offsets != {} vocab sizes",
                self.vocab_sizes.len()
            ));
        }
        if self.multipliers.is_empty() {
            if heads != 1 {
                return Some(format!("direct table requires 1 head, got {heads}"));
            }
        } else {
            let orders = self.multipliers.len().saturating_sub(1);
            if orders == 0 {
                return Some(format!(
                    "{} multipliers, want 2 or more",
                    self.multipliers.len()
                ));
            }
            if heads == 0 || !heads.is_multiple_of(orders) {
                return Some(format!(
                    "{heads} heads do not split over {orders} n-gram orders"
                ));
            }
        }
        if let Some(err) = self.format.validate(row_dim) {
            return Some(err);
        }
        let needed_rows = match check_shards(
            &self.shards,
            self.format,
            row_dim,
            &self.offsets,
            &self.vocab_sizes,
        ) {
            Ok(n) => n,
            Err(e) => return Some(e),
        };
        let is_trellis = matches!(self.format, PleRowFormat::RowTrellis { .. });
        match (is_trellis, &self.trellis) {
            (true, Some(sc)) if sc.suh.len() != row_dim => {
                Some(format!("trellis suh len {} != {row_dim}", sc.suh.len()))
            }
            (true, Some(sc)) if (sc.svh.len() as u64) < needed_rows => {
                Some(format!("trellis svh len {} < {needed_rows}", sc.svh.len()))
            }
            (true, None) => Some("row trellis requires scales".into()),
            (false, Some(_)) => Some("trellis scales require RowTrellis".into()),
            _ => None,
        }
    }
}

/// Configuration for on-disk PLE tables concatenated per row.
#[derive(Clone, Debug)]
pub struct PleConfig {
    pub tables: Vec<PleTable>,
    pub pad_token: i32,
    /// When true, tokens at or before `pad_token` read as `pad_token`.
    pub stop_at_eos: bool,
    pub row_dim: usize,
    pub cache_rows: usize,
}

impl PleConfig {
    /// Default cache size per table: 524,288 rows.
    pub const DEFAULT_CACHE_ROWS: usize = 1 << 19;

    /// Single-table config with EOS boundary stopping.
    pub fn single(table: PleTable, pad_token: i32, row_dim: usize, cache_rows: usize) -> Self {
        Self {
            tables: vec![table],
            pad_token,
            stop_at_eos: true,
            row_dim,
            cache_rows,
        }
    }

    /// Direct token embedding table indexed by token id.
    pub fn direct(
        path: PathBuf,
        data_offset: u64,
        format: PleRowFormat,
        vocab: usize,
        row_dim: usize,
        cache_rows: usize,
    ) -> Self {
        let table = PleTable {
            shards: vec![PleShard::new(path, data_offset, vocab as u64)],
            format,
            multipliers: Vec::new(),
            offsets: vec![0],
            vocab_sizes: vec![vocab as i64],
            token_map: None,
            row_dim: None,
            cache_rows: None,
            trellis: None,
        };
        Self {
            tables: vec![table],
            pad_token: 0,
            stop_at_eos: false,
            row_dim,
            cache_rows,
        }
    }

    /// Direct row-trellis embedding table indexed by token id.
    pub fn row_trellis(
        path: PathBuf,
        data_offset: u64,
        k: u32,
        codebook: Codebook,
        scales: Arc<TrellisScales>,
        cache_rows: usize,
    ) -> Self {
        let (vocab, row_dim) = (scales.svh.len(), scales.suh.len());
        let fmt = PleRowFormat::RowTrellis { k, codebook };
        let mut cfg = Self::direct(path, data_offset, fmt, vocab, row_dim, cache_rows);
        cfg.tables[0].trellis = Some(scales);
        cfg
    }

    pub fn heads(&self) -> usize {
        self.tables.iter().map(PleTable::heads).sum()
    }

    pub fn embed_dim(&self) -> usize {
        self.tables
            .iter()
            .map(|t| t.row_dim.unwrap_or(self.row_dim) * t.heads())
            .sum()
    }

    fn misfit(&self) -> Option<String> {
        if self.tables.is_empty() {
            return Some("PLE requires at least one table".into());
        }
        self.tables
            .iter()
            .find_map(|t| t.misfit(t.row_dim.unwrap_or(self.row_dim)))
    }

    #[cfg(test)]
    pub(crate) fn hash_token(&self, history: &[i32], ids: &mut [u64]) {
        hash_all_tables(
            self.tables.iter(),
            history,
            self.pad_token,
            self.stop_at_eos,
            ids,
        );
    }
}

/// Maximum byte span for coalesced disk reads.
const COALESCE_BYTES: u64 = 4096;

struct ShardEntry {
    file_idx: usize,
    data_offset: u64,
    scale_offset: u64,
    row_start: u64,
    row_end: u64,
    fp8_scale: f32,
}

struct ShardSpan {
    file_idx: usize,
    shard_idx: usize,
    span: Span,
    scale_at: u64,
    scale_bytes: usize,
    scale_buf_off: usize,
}

struct TableReader {
    files: Vec<Arc<File>>,
    direct_files: Vec<Option<Arc<File>>>,
    shards: Vec<ShardEntry>,
    uniform_scale: f32,
    has_shard_scales: bool,
    cfg: PleTable,
    row_dim: usize,
    disk_bytes: usize,
    scale_bytes: usize,
    cache_bytes: usize,
    scale_cache: Option<RangeCache>,
    tags: Vec<u64>,
    data: Vec<u8>,
    clock: Vec<u16>,
    ways: usize,
    way_mask: usize,
    set_mask: usize,
    read_buf: Vec<u8>,
    scale_buf: Vec<u8>,
    hits: Vec<(u64, usize, usize)>,
    misses: Vec<(u64, usize)>,
    spans: Vec<ShardSpan>,
}

impl TableReader {
    fn open(
        cfg: PleTable,
        row_dim: usize,
        cache_rows: usize,
        use_direct: bool,
        open_files: &mut HashMap<PathBuf, Arc<File>>,
        open_direct: &mut HashMap<PathBuf, Option<Arc<File>>>,
    ) -> io::Result<Self> {
        let (files, file_indices) = open_shard_files(&cfg.shards, open_files)?;
        let direct_files = if use_direct {
            let ent: Vec<_> = cfg
                .shards
                .iter()
                .zip(&file_indices)
                .map(|(s, &i)| (s.path.as_path(), s.file.is_some(), i))
                .collect();
            open_direct_map(&ent, &files, 0, open_direct)
        } else {
            vec![None; files.len()]
        };
        let mut shards = Vec::with_capacity(cfg.shards.len());
        let base_scale = match cfg.format {
            PleRowFormat::Fp8(s) => s,
            _ => 1.0,
        };
        let mut row_start = 0u64;
        for (s, file_idx) in cfg.shards.iter().zip(file_indices) {
            let row_end = row_start + s.rows;
            let (data_offset, scale_offset) = (s.data_offset, s.scale_offset.unwrap_or(0));
            let fp8_scale = s.fp8_scale.unwrap_or(base_scale);
            shards.push(ShardEntry {
                file_idx,
                data_offset,
                scale_offset,
                row_start,
                row_end,
                fp8_scale,
            });
            row_start = row_end;
        }
        let uniform_scale = shards[0].fp8_scale;
        let has_shard_scales = matches!(cfg.format, PleRowFormat::Fp8(_))
            && shards
                .iter()
                .any(|s| s.fp8_scale.to_bits() != uniform_scale.to_bits());
        let cap = cache_rows.max(1).next_power_of_two();
        let disk_bytes = cfg.format.disk_bytes(row_dim);
        let scale_bytes = cfg.format.scale_bytes(row_dim);
        let cache_bytes = cfg.format.cache_bytes(row_dim);
        let ways = cap.min(4);
        let sets = cap / ways;
        let read_buf = vec![0u8; COALESCE_BYTES.max(disk_bytes as u64) as usize];
        Ok(Self {
            files,
            direct_files,
            shards,
            uniform_scale,
            has_shard_scales,
            row_dim,
            disk_bytes,
            scale_bytes,
            cache_bytes,
            scale_cache: None,
            tags: vec![u64::MAX; cap],
            data: vec![0u8; cap * cache_bytes],
            clock: vec![0u16; sets],
            ways,
            way_mask: ways - 1,
            set_mask: sets - 1,
            read_buf,
            scale_buf: Vec::new(),
            hits: Vec::new(),
            misses: Vec::new(),
            spans: Vec::new(),
            cfg,
        })
    }

    fn shard_for(&self, row_id: u64) -> usize {
        if self.shards.len() == 1 {
            return 0;
        }
        self.shards.partition_point(|s| s.row_end <= row_id)
    }

    fn decode(&self, row_id: u64, raw: &[u8], fp8_scale: f32, dst: &mut [f32]) {
        if let PleRowFormat::RowTrellis { k, codebook } = self.cfg.format {
            let sc = self.cfg.trellis.as_ref().expect("trellis scales");
            trellis::decode_row(k, codebook, raw, &sc.suh, sc.svh[row_id as usize], dst)
                .expect("validated row trellis");
            return;
        }
        self.cfg.format.decode(self.row_dim, raw, fp8_scale, dst);
    }

    #[inline(always)]
    fn set_index(&self, row_id: u64) -> usize {
        (row_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize) & self.set_mask
    }

    #[inline(always)]
    fn lookup(&mut self, row_id: u64, consume: bool) -> Option<usize> {
        let set = self.set_index(row_id);
        let base = set * self.ways;
        for w in 0..self.ways {
            if self.tags[base + w] == row_id {
                if consume {
                    let wbit = 1u16 << (8 + w);
                    if (self.clock[set] & wbit) != 0 {
                        self.clock[set] &= !wbit;
                    } else {
                        self.clock[set] |= 1u16 << w;
                    }
                }
                return Some(base + w);
            }
        }
        None
    }

    #[inline(always)]
    fn insert_slot(&mut self, row_id: u64, warmed: bool) -> usize {
        let (set, ways) = (self.set_index(row_id), self.ways);
        let base = set * ways;
        if ways == 1 {
            return base;
        }
        for w in 0..ways {
            let tag = self.tags[base + w];
            if tag == row_id || tag == u64::MAX {
                let wbit = 1u16 << (8 + w);
                if tag == u64::MAX && warmed {
                    self.clock[set] |= wbit;
                } else if !warmed {
                    self.clock[set] &= !wbit;
                }
                return base + w;
            }
        }
        // Protect hot ways from scans, aging when almost full.
        let (state, wm) = (self.clock[set], (1u16 << ways) - 1);
        let (mut refs, hand) = (state & wm, ((state >> 4) as usize) & self.way_mask);
        let (mut age, mut wbits) = ((state >> 6) & 3, (state >> 8) & wm);
        let victim = if refs == wm {
            (refs, age) = (0, 0);
            hand
        } else {
            let mut v = hand;
            while (refs & (1u16 << v)) != 0 {
                v = (v + 1) & self.way_mask;
            }
            if refs.count_ones() as usize + 1 >= ways {
                age = (age + 1) & 3;
                if age == 0 {
                    refs &= !(1u16 << ((v + 1) & self.way_mask));
                }
            }
            v
        };
        if warmed {
            wbits |= 1u16 << victim;
        } else {
            wbits &= !(1u16 << victim);
        }
        let next = (victim + 1) & self.way_mask;
        self.clock[set] = (refs & wm) | ((next as u16) << 4) | (age << 6) | (wbits << 8);
        base + victim
    }

    #[inline(always)]
    fn prepare(&mut self, jobs: &[(u64, usize)], mut out: Option<&mut [f32]>) -> bool {
        let dim = self.row_dim;
        let consume = out.is_some();
        let par_hits = consume && jobs.len().saturating_mul(dim) >= format::PAR_DECODE_ELEMS;
        self.hits.clear();
        self.misses.clear();
        self.spans.clear();
        for &(row_id, dst_off) in jobs {
            if let Some(idx) = self.lookup(row_id, consume) {
                if par_hits {
                    self.hits.push((row_id, idx * self.cache_bytes, dst_off));
                } else if let Some(out) = out.as_deref_mut() {
                    let off = idx * self.cache_bytes;
                    let scale = if self.has_shard_scales {
                        self.shards[self.shard_for(row_id)].fp8_scale
                    } else {
                        self.uniform_scale
                    };
                    self.decode(
                        row_id,
                        &self.data[off..off + self.cache_bytes],
                        scale,
                        &mut out[dst_off..dst_off + dim],
                    );
                }
            } else {
                self.misses.push((row_id, dst_off));
            }
        }
        if par_hits
            && !self.hits.is_empty()
            && let Some(out) = out
        {
            format::decode_hits_par(self, &self.hits, out);
        }
        self.build_spans();
        !self.spans.is_empty()
    }

    fn build_spans(&mut self) {
        if self.misses.is_empty() {
            return;
        }
        self.misses.sort_unstable_by_key(|&(row_id, _)| row_id);
        let (rb, sb) = (self.disk_bytes as u64, self.scale_bytes as u64);
        let (max_span_rows, mut total_bytes, mut total_scale) =
            ((COALESCE_BYTES / rb).max(1), 0usize, 0usize);
        let (mut i, mut shard_idx) = (0, 0usize);
        while i < self.misses.len() {
            let r0 = self.misses[i].0;
            if r0 >= self.shards[shard_idx].row_end {
                shard_idx = self.shard_for(r0);
            }
            let shard = &self.shards[shard_idx];
            let mut j = i + 1;
            while j < self.misses.len()
                && self.misses[j].0 < shard.row_end
                && self.misses[j].0 - r0 < max_span_rows
            {
                j += 1;
            }
            let last_r = self.misses[j - 1].0;
            let (span_rows, off) = (last_r - r0 + 1, r0 - shard.row_start);
            let cached = self
                .scale_cache
                .as_ref()
                .is_some_and(|s| s.covers(r0, last_r));
            let (bytes, s_bytes) = (
                (span_rows * rb) as usize,
                if cached { 0 } else { (span_rows * sb) as usize },
            );
            self.spans.push(ShardSpan {
                file_idx: shard.file_idx,
                shard_idx,
                span: Span {
                    at: shard.data_offset + off * rb,
                    bytes,
                    buf_off: total_bytes,
                    start: i,
                    end: j,
                },
                scale_at: shard.scale_offset + off * sb,
                scale_bytes: s_bytes,
                scale_buf_off: total_scale,
            });
            (total_bytes, total_scale, i) = (total_bytes + bytes, total_scale + s_bytes, j);
        }
        self.read_buf
            .resize(self.read_buf.len().max(total_bytes), 0);
        self.scale_buf
            .resize(self.scale_buf.len().max(total_scale), 0);
    }

    #[inline(always)]
    fn finish(&mut self, mut out: Option<&mut [f32]>) {
        if self.spans.is_empty() {
            return;
        }
        let (dim, rb, sb) = (
            self.row_dim,
            self.disk_bytes as u64,
            self.scale_bytes as u64,
        );
        let par_misses =
            out.is_some() && self.misses.len().saturating_mul(dim) >= format::PAR_DECODE_ELEMS;
        for si in 0..self.spans.len() {
            let s = &self.spans[si];
            let (start, end, buf_off, s_off, disk_sc) = (
                s.span.start,
                s.span.end,
                s.span.buf_off,
                s.scale_buf_off,
                s.scale_bytes > 0,
            );
            let (r0, scale) = (self.misses[start].0, self.shards[s.shard_idx].fp8_scale);
            let (mut prev_cached, mut prev_at) = (u64::MAX, 0usize);
            for k in start..end {
                let (row_id, dst_off) = self.misses[k];
                let need_cache = row_id != prev_cached;
                if (out.is_none() || par_misses) && !need_cache {
                    continue;
                }
                if need_cache {
                    let at = self.insert_slot(row_id, out.is_none()) * self.cache_bytes;
                    let rel = buf_off + ((row_id - r0) * rb) as usize;
                    if sb == 0 {
                        self.data[at..at + self.cache_bytes]
                            .copy_from_slice(&self.read_buf[rel..rel + self.cache_bytes]);
                    } else {
                        let sc = if disk_sc {
                            let srel = s_off + ((row_id - r0) * sb) as usize;
                            &self.scale_buf[srel..srel + self.scale_bytes]
                        } else {
                            self.scale_cache
                                .as_ref()
                                .and_then(|c| c.get(row_id, self.scale_bytes))
                                .expect("cached PLE scale")
                        };
                        self.data[at..at + self.disk_bytes]
                            .copy_from_slice(&self.read_buf[rel..rel + self.disk_bytes]);
                        self.data[at + self.disk_bytes..at + self.cache_bytes].copy_from_slice(sc);
                    }
                    self.tags[at / self.cache_bytes] = row_id;
                    (prev_cached, prev_at) = (row_id, at);
                }
                if !par_misses && let Some(out) = out.as_deref_mut() {
                    let src = &self.data[prev_at..prev_at + self.cache_bytes];
                    self.decode(row_id, src, scale, &mut out[dst_off..dst_off + dim]);
                }
            }
        }
        if par_misses && let Some(out) = out {
            format::decode_misses_par(self, out);
        }
    }
}

struct PleInner {
    tables: Vec<TableReader>,
    pool: Option<ReadPool>,
    pad_token: i32,
    stop_at_eos: bool,
    embed_dim: usize,
    shard: Option<(usize, usize)>,
    tokens: Vec<Vec<i32>>,
    prev_pos: Vec<u32>,
    jobs: Vec<Vec<(u64, usize)>>,
    multi: Vec<MultiSpan>,
    cold: Vec<MultiSpan>,
    ids_buf: Vec<u64>,
    warm_hist: Vec<i32>,
    repeat_buf: Vec<Option<usize>>,
    last_slot_buf: Vec<Option<usize>>,
}

impl PleInner {
    fn run_spans(&mut self, mut out: Option<&mut [f32]>) -> io::Result<()> {
        self.multi.clear();
        for table in &mut self.tables {
            for s in &table.spans {
                let direct = table.direct_files[s.file_idx]
                    .as_deref()
                    .map(|f| f as *const File);
                self.multi.push(MultiSpan {
                    file: &*table.files[s.file_idx],
                    direct,
                    at: s.span.at,
                    bytes: s.span.bytes,
                    // SAFETY: Each span covers a disjoint slice of `table.read_buf`.
                    dst: unsafe { table.read_buf.as_mut_ptr().add(s.span.buf_off) },
                });
                if s.scale_bytes > 0 {
                    self.multi.push(MultiSpan {
                        file: &*table.files[s.file_idx],
                        direct,
                        at: s.scale_at,
                        bytes: s.scale_bytes,
                        // SAFETY: Disjoint slice of `table.scale_buf`.
                        dst: unsafe { table.scale_buf.as_mut_ptr().add(s.scale_buf_off) },
                    });
                }
            }
        }
        if !self.multi.is_empty() {
            read_multi(&mut self.pool, &self.multi, &mut self.cold)?;
            for table in &mut self.tables {
                table.finish(out.as_deref_mut());
            }
        }
        Ok(())
    }

    fn fetch_all(&mut self, out: &mut [f32]) -> io::Result<()> {
        for (table, jobs) in self.tables.iter_mut().zip(&self.jobs) {
            table.prepare(jobs, Some(out));
        }
        self.run_spans(Some(out))
    }
}

/// Set-associative host cache and reader for PLE tables.
pub struct PleStore {
    stateful: bool,
    direct: Option<(usize, usize, PleRowFormat)>,
    cache_len: usize,
    embed_dim: usize,
    can_shard: bool,
    head_meta: Vec<(usize, usize)>,
    state: StoreState,
    bg: Option<BgWorker>,
    hint: Option<Vec<Row>>,
    last_warm: Vec<Row>,
}

impl Drop for PleStore {
    fn drop(&mut self) {
        self.state.finish(self.bg.as_ref());
    }
}

impl PleInner {
    fn prewarm_direct(&mut self) -> io::Result<()> {
        for table in &mut self.tables {
            table.prewarm_direct()?;
        }
        Ok(())
    }

    fn ensure_slot(&mut self, slot: usize) {
        if slot < self.tokens.len() {
            return;
        }
        let n = slot + 1;
        self.tokens.resize_with(n, Vec::new);
        self.prev_pos.resize(n, u32::MAX);
    }

    fn seed(&mut self, slot: u32, prefix: &[u32]) {
        let s = slot as usize;
        self.ensure_slot(s);
        self.tokens[s].clear();
        self.tokens[s].extend(prefix.iter().map(|&t| t as i32));
        self.prev_pos[s] = u32::MAX;
    }

    fn total_heads(&self) -> usize {
        self.tables.iter().map(|t| t.cfg.heads()).sum()
    }

    fn queue_ids_buf(&mut self, row_base: Option<usize>, shard: Option<(usize, usize)>) {
        let (mut h_off, mut col_off) = (0, 0);
        for (ti, table) in self.tables.iter().enumerate() {
            let (heads, dim) = (table.cfg.heads(), table.row_dim);
            let (start, step) = shard.unwrap_or((0, 1));
            for (lh, h) in (start..heads).step_by(step).enumerate() {
                let id = self.ids_buf[h_off + h];
                if id != u64::MAX {
                    let dst_off = row_base.map_or(0, |b| b + col_off + lh * dim);
                    self.jobs[ti].push((id, dst_off));
                }
            }
            h_off += heads;
            col_off += (heads / step) * dim;
        }
    }

    fn prep_jobs(&mut self) {
        self.ids_buf.resize(self.total_heads(), 0);
        self.jobs.iter_mut().for_each(Vec::clear);
    }

    fn hash_into(&mut self, history: &[i32]) {
        hash_all_tables(
            self.tables.iter().map(|t| &t.cfg),
            history,
            self.pad_token,
            self.stop_at_eos,
            &mut self.ids_buf,
        );
    }

    fn fill_vec(
        &mut self,
        rows: &[Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
    ) -> io::Result<Vec<f32>> {
        if !valid_inv(rows.len(), Some(filled), inv) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid PLE inverse permutation",
            ));
        }
        let width = shard.map_or(self.embed_dim, |(_, w)| self.embed_dim / w);
        let (base, out_rows) = own.map_or((0, filled), |(lo, hi)| (lo, hi - lo));
        let mut out = vec![0.0f32; out_rows * width];
        self.prep_jobs();
        // Repeats count only within one launch.
        self.prev_pos.fill(u32::MAX);
        self.repeat_buf.clear();
        self.repeat_buf.resize(rows.len(), None);
        self.last_slot_buf.clear();
        self.last_slot_buf.resize(self.tokens.len(), None);
        let last_r = rows.len().saturating_sub(1);
        let need_last =
            inv.is_none() && own.is_some_and(|(_, hi)| hi > rows.len()) && !rows.is_empty();
        for (r, row) in rows.iter().enumerate() {
            let (s, pos, tok) = (row.slot as usize, row.position as usize, row.token as i32);
            self.ensure_slot(s);
            if self.last_slot_buf.len() <= s {
                self.last_slot_buf.resize(s + 1, None);
            }
            let dst = inv.map_or(r, |v| v[r] as usize);
            let in_slice = own.is_none_or(|(lo, hi)| (lo..hi).contains(&dst));
            let mine = in_slice || (need_last && r == last_r && out_rows > 0);
            let dst_r = if in_slice { dst - base } else { 0 };
            if row.position == self.prev_pos[s] && self.tokens[s].get(pos).copied() == Some(tok) {
                if !mine {
                    continue;
                }
                if let Some(src_d) = self.last_slot_buf[s] {
                    self.repeat_buf[r] = Some(src_d);
                    continue;
                }
            }
            if pos == 0 {
                self.tokens[s].clear();
            }
            if self.tokens[s].len() <= pos {
                self.tokens[s].resize(pos + 1, self.pad_token);
            }
            self.tokens[s][pos] = tok;
            if mine {
                hash_all_tables(
                    self.tables.iter().map(|t| &t.cfg),
                    &self.tokens[s][..=pos],
                    self.pad_token,
                    self.stop_at_eos,
                    &mut self.ids_buf,
                );
                self.queue_ids_buf(Some(dst_r * width), shard);
                (self.prev_pos[s], self.last_slot_buf[s]) = (row.position, Some(dst_r));
            } else {
                (self.prev_pos[s], self.last_slot_buf[s]) = (u32::MAX, None);
            }
        }
        self.fetch_all(&mut out)?;
        for (r, &src_d) in self.repeat_buf.iter().enumerate() {
            if let Some(src_d) = src_d {
                let dst = inv.map_or(r, |v| v[r] as usize);
                let dst_d = if own.is_none_or(|(lo, hi)| (lo..hi).contains(&dst)) {
                    dst - base
                } else {
                    0
                };
                out.copy_within(src_d * width..(src_d + 1) * width, dst_d * width);
            }
        }
        if inv.is_none() {
            format::pad_tail(&mut out, rows.len(), filled, width, own);
        }
        Ok(out)
    }

    fn fill(
        &mut self,
        rows: &[Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
    ) -> io::Result<Tensor> {
        let (width, out_rows) = (self.embed_dim, own.map_or(filled, |(lo, hi)| hi - lo));
        self.fill_vec(rows, filled, own, inv, None)
            .map(|out| Tensor::f32(vec![out_rows, width], out))
    }

    fn fill_tokens(&mut self, tokens: &[u32], filled: usize) -> io::Result<Tensor> {
        let width = self.embed_dim;
        let mut out = vec![0.0f32; filled * width];
        self.prep_jobs();
        for (r, &tok) in tokens.iter().enumerate() {
            self.hash_into(&[tok as i32]);
            self.queue_ids_buf(Some(r * width), None);
        }
        self.fetch_all(&mut out)?;
        format::pad_tail(&mut out, tokens.len(), filled, width, None);
        Ok(Tensor::f32(vec![filled, width], out))
    }
}

impl PleStore {
    pub fn open(cfg: PleConfig) -> io::Result<Self> {
        if let Some(why) = cfg.misfit() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, why));
        }
        let embed_dim = cfg.embed_dim();
        let stateful = cfg.tables.iter().any(|t| !t.multipliers.is_empty());
        let direct = match cfg.tables.as_slice() {
            [t] if t.multipliers.is_empty() && t.token_map.is_none() && t.offsets == [0] => {
                Some((t.vocab_sizes[0] as usize, embed_dim, t.format))
            }
            _ => None,
        };
        let use_direct = use_direct_io(ple_disk_bytes(&cfg), tessera_kv::mem_available());
        let n_tables = cfg.tables.len();
        let mut tables = Vec::with_capacity(n_tables);
        let (mut open_files, mut open_direct) = (HashMap::new(), HashMap::new());
        for table in cfg.tables {
            let (rd, cr) = (
                table.row_dim.unwrap_or(cfg.row_dim),
                table.cache_rows.unwrap_or(cfg.cache_rows),
            );
            tables.push(TableReader::open(
                table,
                rd,
                cr,
                use_direct,
                &mut open_files,
                &mut open_direct,
            )?);
        }
        let cache_len = cfg.cache_rows.max(1).next_power_of_two();
        Ok(Self {
            stateful,
            direct,
            cache_len,
            embed_dim,
            can_shard: false,
            head_meta: Vec::new(),
            state: StoreState::Idle(Box::new(PleInner {
                tables,
                pool: None,
                pad_token: cfg.pad_token,
                stop_at_eos: cfg.stop_at_eos,
                embed_dim,
                shard: None,
                tokens: Vec::new(),
                prev_pos: Vec::new(),
                jobs: vec![Vec::new(); n_tables],
                multi: Vec::new(),
                cold: Vec::new(),
                ids_buf: Vec::new(),
                warm_hist: Vec::new(),
                repeat_buf: Vec::new(),
                last_slot_buf: Vec::new(),
            })),
            bg: None,
            hint: None,
            last_warm: Vec::new(),
        })
    }

    /// Queues the next prefill chunk for background prefetch.
    pub fn set_hint(&mut self, rows: Vec<Row>) {
        self.hint = Some(rows);
    }

    /// Launches background prefetch for any queued prefill chunk.
    pub fn start_hint(&mut self, bucket: impl FnOnce(usize) -> usize) {
        self.start_hint_owned(bucket, |_| None);
    }

    /// Whether any table depends on prior token history (n-gram multipliers).
    pub fn is_stateful(&self) -> bool {
        self.stateful
    }

    /// Direct unmapped `(vocab, hidden, format)` for plain token embeddings.
    pub fn direct_spec(&self) -> Option<(usize, usize, PleRowFormat)> {
        self.direct
    }

    /// Cache capacity in rows (power of two).
    pub fn cache_len(&self) -> usize {
        self.cache_len
    }

    /// Verifies every open backing file covers its declared shard rows.
    pub fn check_extent(&mut self) -> io::Result<()> {
        for t in &self.state.reclaim(self.bg.as_ref()).tables {
            for s in &t.shards {
                let (f, n) = (&t.files[s.file_idx], s.row_end - s.row_start);
                check_extent(f, s.data_offset, n, t.disk_bytes)?;
                if t.scale_bytes > 0 {
                    check_extent(f, s.scale_offset, n, t.scale_bytes)?;
                }
            }
        }
        Ok(())
    }

    /// Sequentially fills the direct cache prefix from disk.
    pub fn prewarm_direct(&mut self) -> io::Result<()> {
        self.last_warm.clear();
        self.state.reclaim(self.bg.as_ref()).prewarm_direct()
    }

    /// Seeds `slot`'s token history with an adopted cached `prefix`.
    pub fn seed(&mut self, slot: u32, prefix: &[u32]) {
        self.last_warm.clear();
        self.state.reclaim(self.bg.as_ref()).seed(slot, prefix);
    }

    /// Fills `[filled, embed_dim]` embeddings for `rows`, padding tail.
    pub fn fill(&mut self, rows: &[Row], filled: usize) -> io::Result<Tensor> {
        self.fill_owned(rows, filled, None)
    }

    /// Fills `[filled, embed_dim]` direct embeddings for `tokens`.
    pub fn fill_tokens(&mut self, tokens: &[u32], filled: usize) -> io::Result<Tensor> {
        self.last_warm.clear();
        self.state
            .reclaim(self.bg.as_ref())
            .fill_tokens(tokens, filled)
    }

    #[cfg(test)]
    pub(crate) fn table_stats(&mut self, table: usize) -> (usize, usize) {
        let t = &self.state.reclaim(self.bg.as_ref()).tables[table];
        (t.files.len(), t.spans.len())
    }
}
