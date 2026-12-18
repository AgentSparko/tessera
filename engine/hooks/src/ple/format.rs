//! Parallel decoders, fixtures and rank-sharding for host PLE tables.

use std::io;
use tessera_graph::{Bf16, E4M3, F16};
use tessera_kv::file_at::RangeCache;
pub use tessera_kv::ple_io::PleShard;
pub(super) use tessera_kv::ple_io::pad_tail;
use tessera_mem::fitq;
use tessera_mem::ple::{PleRowFormat, decode_fp8_e8m0};

/// Maximum launch rows eligible for decode head-sharding.
pub const HEAD_SHARD_MAX_ROWS: usize = 256;
const DIRECT_MIN_BYTES: u64 = 1 << 30;
/// Cap on per-rank resident sharded scale tables (4 GiB).
const SCALE_RAM_CAP: u64 = 4 << 30;
/// Host RAM reserve kept above resident scales and cache.
const SCALE_RESERVE: u64 = 6 << 30;
/// Small scale tables load regardless of host reserve.
const SCALE_TINY_BYTES: u64 = 64 << 20;

/// Total on-disk data and scale bytes across PLE tables.
pub(super) fn ple_disk_bytes(cfg: &super::PleConfig) -> u64 {
    let mut total = 0u64;
    for t in &cfg.tables {
        let dim = t.row_dim.unwrap_or(cfg.row_dim);
        let row =
            (t.format.disk_bytes(dim) as u64).saturating_add(t.format.scale_bytes(dim) as u64);
        for s in &t.shards {
            total = total.saturating_add(s.rows.saturating_mul(row));
        }
    }
    total
}

/// Returns whether PLE tables exceed host page-cache headroom.
pub(super) fn use_direct_io(table_bytes: u64, mem_avail: Option<u64>) -> bool {
    if table_bytes < DIRECT_MIN_BYTES {
        return false;
    }
    let Some(avail) = mem_avail else {
        return true;
    };
    let need = table_bytes
        .saturating_mul(2)
        .max(table_bytes.saturating_add(SCALE_RESERVE));
    avail < need
}

/// Minimum decoded floats before fanning out across worker threads.
pub(super) const PAR_DECODE_ELEMS: usize = 524_288;
const MAX_DECODE_THREADS: usize = 16;

#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: Callers guarantee disjoint `[dst_off..dst_off + dim]` output slices.
unsafe impl Send for OutPtr {}
// SAFETY: Each item writes its own disjoint output slice.
unsafe impl Sync for OutPtr {}

fn decode_threads(items: usize, dim: usize) -> usize {
    if items.saturating_mul(dim) < PAR_DECODE_ELEMS {
        return 1;
    }
    let avail = std::thread::available_parallelism().map_or(1, usize::from);
    avail
        .min(MAX_DECODE_THREADS)
        .min(items.div_ceil(256))
        .max(1)
}

pub(super) fn decode_hits_par(
    t: &super::TableReader,
    hits: &[(u64, usize, usize)],
    out: &mut [f32],
) {
    let (dim, cb, nt) = (
        t.row_dim,
        t.cache_bytes,
        decode_threads(hits.len(), t.row_dim),
    );
    let one = |row_id: u64, off: usize, dst: &mut [f32]| {
        let sc = if t.has_shard_scales {
            t.shards[t.shard_for(row_id)].fp8_scale
        } else {
            t.uniform_scale
        };
        t.decode(row_id, &t.data[off..off + cb], sc, dst);
    };
    if nt <= 1 {
        for &(id, off, d) in hits {
            one(id, off, &mut out[d..d + dim]);
        }
        return;
    }
    for &(_, _, d) in hits {
        assert!(d + dim <= out.len(), "PLE hit output out of bounds");
    }
    let ptr = OutPtr(out.as_mut_ptr());
    std::thread::scope(|s| {
        for part in hits.chunks(hits.len().div_ceil(nt)) {
            s.spawn(move || {
                let p = ptr;
                for &(id, off, d) in part {
                    // SAFETY: Disjoint `d..d + dim` bounds-checked above.
                    one(id, off, unsafe {
                        std::slice::from_raw_parts_mut(p.0.add(d), dim)
                    });
                }
            });
        }
    });
}

pub(super) fn decode_misses_par(t: &super::TableReader, out: &mut [f32]) {
    let (dim, rb, sb) = (t.row_dim, t.disk_bytes as u64, t.scale_bytes as u64);
    let nt = decode_threads(t.misses.len(), dim);
    let one = |s: &super::ShardSpan, id: u64, rel: usize, dr: u64, sc: f32, dst: &mut [f32]| {
        if matches!(
            t.cfg.format,
            PleRowFormat::Fp8E8m0Group32 | PleRowFormat::FitqInt8Row
        ) {
            let sp = if s.scale_bytes > 0 {
                let o = s.scale_buf_off + (dr * sb) as usize;
                &t.scale_buf[o..o + t.scale_bytes]
            } else {
                t.scale_cache
                    .as_ref()
                    .and_then(|c| c.get(id, t.scale_bytes))
                    .expect("PLE scale")
            };
            if matches!(t.cfg.format, PleRowFormat::FitqInt8Row) {
                let scale = F16(u16::from_le_bytes([sp[0], sp[1]]));
                fitq::decode_int8_row(&t.read_buf[rel..rel + t.disk_bytes], scale, dst);
            } else {
                decode_fp8_e8m0(&t.read_buf[rel..rel + t.disk_bytes], sp, dst);
            }
        } else {
            t.decode(id, &t.read_buf[rel..rel + t.cache_bytes], sc, dst);
        }
    };
    if nt <= 1 {
        for s in &t.spans {
            let (st, en, bo) = (s.span.start, s.span.end, s.span.buf_off);
            let (r0, sc) = (t.misses[st].0, t.shards[s.shard_idx].fp8_scale);
            for &(id, d) in &t.misses[st..en] {
                one(
                    s,
                    id,
                    bo + ((id - r0) * rb) as usize,
                    id - r0,
                    sc,
                    &mut out[d..d + dim],
                );
            }
        }
        return;
    }
    for &(_, d) in &t.misses {
        assert!(d + dim <= out.len(), "PLE miss output out of bounds");
    }
    let (ptr, per, mut cur, mut acc) =
        (OutPtr(out.as_mut_ptr()), t.misses.len().div_ceil(nt), 0, 0);
    let mut ranges = Vec::with_capacity(nt);
    for (si, s) in t.spans.iter().enumerate() {
        acc += s.span.end - s.span.start;
        if acc >= per || si + 1 == t.spans.len() {
            ranges.push(cur..si + 1);
            (cur, acc) = (si + 1, 0);
        }
    }
    std::thread::scope(|sc_t| {
        for range in ranges {
            sc_t.spawn(move || {
                let p = ptr;
                for s in &t.spans[range] {
                    let (st, en, bo) = (s.span.start, s.span.end, s.span.buf_off);
                    let (r0, sc) = (t.misses[st].0, t.shards[s.shard_idx].fp8_scale);
                    for &(id, d) in &t.misses[st..en] {
                        // SAFETY: Disjoint `d..d + dim` bounds-checked above.
                        let dst = unsafe { std::slice::from_raw_parts_mut(p.0.add(d), dim) };
                        one(s, id, bo + ((id - r0) * rb) as usize, id - r0, sc, dst);
                    }
                }
            });
        }
    });
}

/// Validates shard extents and returns required rows.
pub(super) fn check_shards(
    shards: &[PleShard],
    format: PleRowFormat,
    row_dim: usize,
    offsets: &[i64],
    vocab_sizes: &[i64],
) -> Result<u64, String> {
    let (disk, scale) = (
        format.disk_bytes(row_dim) as u64,
        format.scale_bytes(row_dim) as u64,
    );
    let is_fp8 = matches!(format, PleRowFormat::Fp8(_));
    tessera_kv::ple_io::check_shards(shards, disk, scale, is_fp8, offsets, vocab_sizes)
}

/// Writes a small single-table BF16 PLE fixture into `dir`.
pub fn ple_table_in(dir: &std::path::Path) -> (std::path::PathBuf, super::PleConfig) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(format!("ple-{id}.bin"));
    let rows = 128usize;
    let row_dim = 1usize;
    let mut bytes = Vec::with_capacity(rows * row_dim * 2);
    for r in 0..rows {
        let v = ((r as f32) * 0.037).sin() * 0.2;
        bytes.extend_from_slice(&Bf16::from(v).0.to_le_bytes());
    }
    std::fs::write(&path, &bytes).unwrap();
    let table = super::PleTable {
        shards: vec![PleShard::new(path.clone(), 0, rows as u64)],
        format: PleRowFormat::Bf16,
        multipliers: vec![100003, 200003, 300007],
        offsets: (0..16).map(|h| h * 8).collect(),
        vocab_sizes: vec![8; 16],
        token_map: None,
        row_dim: None,
        cache_rows: None,
        trellis: None,
    };
    (path, super::PleConfig::single(table, 15, row_dim, 64))
}

/// Writes `n_tables` Engram PLE tables into `dir`.
pub fn engram_tables(dir: &std::path::Path, n_tables: usize) -> super::PleConfig {
    std::fs::create_dir_all(dir).unwrap();
    let row_dim = 4usize;
    let stride = 128usize;
    let heads = 4usize;
    let vocab_sizes = vec![7i64, 11, 13, 17];
    let mut offsets = Vec::with_capacity(heads);
    let mut total_rows = 0i64;
    for &v in &vocab_sizes {
        offsets.push(total_rows);
        total_rows += v;
    }
    let mut tables = Vec::with_capacity(n_tables);
    for t in 0..n_tables {
        let path = dir.join(format!("engram_{t}.bin"));
        let mut raw = vec![0u8; total_rows as usize * stride];
        for r in 0..total_rows as usize {
            let off = r * stride;
            let scale = Bf16::from(0.05 + (r % 7) as f32 * 0.02 + t as f32 * 0.01);
            for d in 0..row_dim {
                let v = (((r * 13 + d * 5 + t * 3) % 29) as f32 - 14.0) * 0.25;
                raw[off + d] = E4M3::from(v).0;
            }
            raw[off + row_dim..off + row_dim + 2].copy_from_slice(&scale.0.to_le_bytes());
        }
        std::fs::write(&path, &raw).unwrap();
        let token_map: Vec<i32> = (0..32).map(|i| (i * 3 + t as i32) % 23).collect();
        tables.push(super::PleTable {
            shards: vec![PleShard::new(path, 0, total_rows as u64)],
            format: PleRowFormat::Fp8RowScale { stride },
            multipliers: vec![101 + t as i64 * 2, 211 + t as i64 * 2, 307 + t as i64 * 2],
            offsets: offsets.clone(),
            vocab_sizes: vocab_sizes.clone(),
            token_map: Some(token_map),
            row_dim: None,
            cache_rows: None,
            trellis: None,
        });
    }
    super::PleConfig {
        tables,
        pad_token: 31,
        stop_at_eos: false,
        row_dim,
        cache_rows: 16,
    }
}

impl super::PleStore {
    /// Configures rank-owned head sharding and loads owned scale tables.
    pub fn set_rank_shard(&mut self, rank: usize, world: usize) {
        let inner = self.state.reclaim(self.bg.as_ref());
        let ok = world > 1
            && rank < world
            && !inner.tables.is_empty()
            && inner
                .tables
                .iter()
                .all(|t| t.cfg.heads() >= world && t.cfg.heads().is_multiple_of(world));
        inner.shard = ok.then_some((rank, world));
        self.head_meta = inner
            .tables
            .iter()
            .map(|t| (t.cfg.heads(), t.row_dim))
            .collect();
        self.can_shard = ok;
        if !ok {
            return;
        }
        let sum = |r, w| {
            inner.tables.iter().try_fold(0u64, |a, t| {
                a.checked_add(RangeCache::strided_bytes(
                    &t.cfg.vocab_sizes,
                    t.scale_bytes,
                    r,
                    w,
                )?)
            })
        };
        let Some(sharded_bytes) = sum(rank, world).filter(|&n| n > 0 && n <= SCALE_RAM_CAP) else {
            return;
        };
        let cache_bytes: u64 = inner
            .tables
            .iter()
            .map(|t| {
                (t.tags.len() as u64)
                    .saturating_mul(8)
                    .saturating_add(t.data.len() as u64)
                    .saturating_add((t.clock.len() as u64).saturating_mul(2))
            })
            .sum();
        let has_room = sharded_bytes <= SCALE_TINY_BYTES
            || tessera_kv::mem_available().is_some_and(|m| {
                m >= sharded_bytes
                    .saturating_add(cache_bytes)
                    .saturating_add(SCALE_RESERVE)
            });
        if !has_room {
            return;
        }
        for t in &mut inner.tables {
            if t.scale_bytes == 0 {
                continue;
            }
            let sh: Vec<_> = t
                .shards
                .iter()
                .map(|s| (s.row_start, s.row_end, s.file_idx, s.scale_offset))
                .collect();
            let heads = (t.cfg.offsets.as_slice(), t.cfg.vocab_sizes.as_slice());
            t.scale_cache =
                RangeCache::load_strided(&t.files, &sh, heads, t.scale_bytes, (rank, world)).ok();
        }
    }

    /// Resident host RAM footprint for cache and loaded scales.
    pub fn host_bytes(&mut self) -> u64 {
        let inner = self.state.reclaim(self.bg.as_ref());
        inner
            .tables
            .iter()
            .map(|t| {
                let cache = (t.tags.len() as u64)
                    .saturating_mul(8)
                    .saturating_add(t.data.len() as u64)
                    .saturating_add((t.clock.len() as u64).saturating_mul(2));
                let scales = t.scale_cache.as_ref().map_or(0, RangeCache::bytes);
                cache.saturating_add(scales)
            })
            .fold(0u64, u64::saturating_add)
    }

    /// Whether decode head-sharding is enabled across `world` ranks.
    pub fn can_head_shard(&self, world: usize) -> bool {
        self.can_shard
            && world > 1
            && self
                .head_meta
                .iter()
                .all(|&(h, _)| h >= world && h.is_multiple_of(world))
    }

    /// Per-table `(heads, row_dim)` metadata and total `embed_dim`.
    pub fn shard_layout(&self) -> (&[(usize, usize)], usize) {
        (&self.head_meta, self.embed_dim)
    }

    /// Fills this rank's owned head shard as `f32` values.
    pub fn fill_head_shard(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        rank: usize,
        world: usize,
    ) -> io::Result<Vec<f32>> {
        self.last_warm.clear();
        self.state
            .reclaim(self.bg.as_ref())
            .fill_vec(rows, filled, None, None, Some((rank, world)))
    }
}

pub(super) fn hash_all_tables<'a>(
    tables: impl IntoIterator<Item = &'a super::PleTable>,
    history: &[i32],
    pad_token: i32,
    stop_at_eos: bool,
    ids: &mut [u64],
) {
    let mut off = 0;
    for table in tables {
        let heads = table.heads();
        tessera_kv::ple_io::hash_token(
            &table.multipliers,
            &table.offsets,
            &table.vocab_sizes,
            table.token_map.as_deref(),
            history,
            (pad_token, stop_at_eos),
            &mut ids[off..off + heads],
        );
        off += heads;
    }
}
