//! Append-only disk-backed record store and fenced-code chunker.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const MAGIC: &[u8; 4] = b"TRCL";
const HDR_LEN: u64 = 8;

/// Persisted `(doc_idx, session, turn, text)` records loaded on reopen.
pub(super) type Loaded = Vec<(usize, u64, u32, String)>;

/// Serialized record payload stored inside `records.bin`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Record {
    pub id: u32,
    #[serde(default)]
    pub session: u64,
    pub turn: u32,
    pub hash: u64,
    pub text: String,
}

/// Compact in-RAM offset entry for one disk record.
#[derive(Clone, Copy, Debug)]
pub(super) struct RecordMeta {
    pub offset: u64,
    pub len: u32,
}

/// Cumulative I/O and memory footprint telemetry.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RecallStats {
    pub records: usize,
    pub disk_bytes: u64,
    pub ram_index_bytes: usize,
    pub lru_bytes: usize,
    pub disk_reads: u64,
}

/// FNV-1a 64-bit hash for record deduplication.
pub(super) fn content_hash(text: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in text.trim().as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Append-only paged record store using direct `pread` reads.
pub(super) struct RecallStore {
    path: PathBuf,
    file: File,
    metas: Vec<RecordMeta>,
    seen: HashSet<(u64, u64)>,
    max_lru: usize,
    lru_bytes: usize,
    lru_order: VecDeque<usize>,
    lru_map: HashMap<usize, String>,
    disk_bytes: u64,
    disk_reads: u64,
}

impl RecallStore {
    /// Opens or creates `<dir>/records.bin`, returning any persisted texts.
    pub fn open(dir: &Path, max_lru: usize) -> io::Result<(Self, Loaded)> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join("records.bin");
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&path)?;
        let mut store = Self {
            path,
            file,
            metas: Vec::new(),
            seen: HashSet::new(),
            max_lru,
            lru_bytes: 0,
            lru_order: VecDeque::new(),
            lru_map: HashMap::new(),
            disk_bytes: 0,
            disk_reads: 0,
        };
        let loaded = store.scan_existing()?;
        Ok((store, loaded))
    }

    fn scan_existing(&mut self) -> io::Result<Loaded> {
        let len = self.file.metadata()?.len();
        self.file.seek(SeekFrom::Start(0))?;
        let mut pos = 0u64;
        let mut out = Vec::new();
        while pos + HDR_LEN <= len {
            let mut hdr = [0u8; 8];
            self.file.read_exact(&mut hdr)?;
            if &hdr[..4] != MAGIC {
                break;
            }
            let plen = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
            let pay_off = pos + HDR_LEN;
            if pay_off + u64::from(plen) > len {
                break;
            }
            let mut buf = vec![0u8; plen as usize];
            self.file.read_exact(&mut buf)?;
            if let Ok(rec) = serde_json::from_slice::<Record>(&buf) {
                let idx = self.metas.len();
                self.metas.push(RecordMeta {
                    offset: pay_off,
                    len: plen,
                });
                self.seen.insert((rec.session, rec.hash));
                out.push((idx, rec.session, rec.turn, rec.text));
            }
            pos = pay_off + u64::from(plen);
        }
        self.disk_bytes = pos;
        self.file.seek(SeekFrom::Start(pos))?;
        Ok(out)
    }

    /// Appends one unique record for `session`, returning its index.
    pub fn append(&mut self, session: u64, turn: u32, text: &str) -> io::Result<Option<usize>> {
        let clean = text.trim();
        if clean.is_empty() {
            return Ok(None);
        }
        let hash = content_hash(clean);
        if !self.seen.insert((session, hash)) {
            return Ok(None);
        }
        let idx = self.metas.len();
        let rec = Record {
            id: idx as u32,
            session,
            turn,
            hash,
            text: clean.to_string(),
        };
        let payload =
            serde_json::to_vec(&rec).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let plen = u32::try_from(payload.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "record too large"))?;
        let offset = self.disk_bytes + HDR_LEN;
        self.file.seek(SeekFrom::Start(self.disk_bytes))?;
        self.file.write_all(MAGIC)?;
        self.file.write_all(&plen.to_le_bytes())?;
        self.file.write_all(&payload)?;
        self.file.flush()?;
        self.disk_bytes = offset + u64::from(plen);
        self.metas.push(RecordMeta { offset, len: plen });
        if self.max_lru > 0 {
            self.cache_put(idx, rec.text);
        }
        Ok(Some(idx))
    }

    /// Fetches one record text via LRU or cold `pread`.
    pub fn read_text(&mut self, idx: usize) -> io::Result<(String, f64)> {
        if let Some(hit) = self.lru_map.get(&idx) {
            return Ok((hit.clone(), 0.0));
        }
        let meta = self.metas[idx];
        let mut buf = vec![0u8; meta.len as usize];
        let t0 = Instant::now();
        read_exact_at(&self.file, meta.offset, &mut buf)?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        self.disk_reads += 1;
        let rec: Record = serde_json::from_slice(&buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if self.max_lru > 0 {
            self.cache_put(idx, rec.text.clone());
        }
        Ok((rec.text, ms))
    }

    fn cache_put(&mut self, idx: usize, text: String) {
        let sz = text.len();
        if sz > self.max_lru || self.lru_map.contains_key(&idx) {
            return;
        }
        while self.lru_bytes + sz > self.max_lru {
            let Some(old) = self.lru_order.pop_front() else {
                break;
            };
            if let Some(prev) = self.lru_map.remove(&old) {
                self.lru_bytes = self.lru_bytes.saturating_sub(prev.len());
            }
        }
        self.lru_bytes += sz;
        self.lru_order.push_back(idx);
        self.lru_map.insert(idx, text);
    }

    pub fn len(&self) -> usize {
        self.metas.len()
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn stats(&self) -> RecallStats {
        RecallStats {
            records: self.metas.len(),
            disk_bytes: self.disk_bytes,
            ram_index_bytes: self.metas.len() * std::mem::size_of::<RecordMeta>(),
            lru_bytes: self.lru_bytes,
            disk_reads: self.disk_reads,
        }
    }
}

#[cfg(unix)]
fn read_exact_at(file: &File, mut off: u64, mut buf: &mut [u8]) -> io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, off)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short pread"));
        }
        off += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(not(unix))]
fn read_exact_at(mut file: &File, off: u64, buf: &mut [u8]) -> io::Result<()> {
    file.seek(SeekFrom::Start(off))?;
    file.read_exact(buf)
}

/// Splits text into sharp prose chunks and header-attached code blocks.
pub(super) fn chunk_text(text: &str, max_words: usize) -> Vec<String> {
    let cap = max_words.max(24);
    let mut blocks: Vec<(bool, String)> = Vec::new();
    let mut cur = String::new();
    let mut in_fence = false;
    let mut cur_code = false;
    for line in text.lines() {
        let trimmed = line.trim();
        let fence = trimmed.starts_with("```");
        if fence {
            in_fence = !in_fence;
            cur_code = true;
        }
        if !in_fence && trimmed.is_empty() {
            if !cur.trim().is_empty() {
                blocks.push((cur_code, std::mem::take(&mut cur)));
                cur_code = false;
            }
            continue;
        }
        if !cur.is_empty() {
            cur.push('\n');
        }
        cur.push_str(line);
    }
    if !cur.trim().is_empty() {
        blocks.push((cur_code, cur));
    }
    let mut joined: Vec<String> = Vec::new();
    let mut i = 0;
    while i < blocks.len() {
        let (is_code, ref body) = blocks[i];
        if !is_code && i + 1 < blocks.len() && blocks[i + 1].0 && word_count(body) <= 32 {
            let combined = format!("{body}\n\n{}", blocks[i + 1].1);
            joined.push(combined);
            i += 2;
        } else {
            joined.push(body.clone());
            i += 1;
        }
    }
    let mut out = Vec::new();
    for block in joined {
        split_long(&block, cap, &mut out);
    }
    out
}

fn word_count(s: &str) -> usize {
    s.split_whitespace().count()
}

fn file_header(block: &str) -> Option<&str> {
    let mut lines = block.lines().map(str::trim).filter(|l| !l.is_empty());
    let first = lines.next()?;
    let cand = if first.starts_with("```") {
        lines.next()?
    } else {
        first
    };
    if cand.len() > 160 {
        return None;
    }
    let low = cand.to_ascii_lowercase();
    let is_hdr = low.starts_with("--- source file:")
        || low.starts_with("--- file:")
        || low.starts_with("=== file:")
        || low.starts_with("// file:")
        || low.starts_with("# file:")
        || low.starts_with("/* file:")
        || low.starts_with("file:");
    is_hdr.then_some(cand)
}

fn push_chunk(out: &mut Vec<String>, hdr: Option<&str>, chunk: &str) {
    let t = chunk.trim();
    if t.is_empty() {
        return;
    }
    match hdr {
        Some(h) if !t.starts_with(h) => out.push(format!("{h}\n{t}")),
        _ => out.push(t.to_string()),
    }
}

fn split_long(block: &str, cap: usize, out: &mut Vec<String>) {
    if word_count(block) <= cap {
        let t = block.trim();
        if !t.is_empty() {
            out.push(t.to_string());
        }
        return;
    }
    let hdr = file_header(block);
    let mut cur = String::new();
    let mut cur_w = 0usize;
    for line in block.lines() {
        let lw = word_count(line);
        if cur_w > 0 && cur_w + lw > cap {
            push_chunk(out, hdr, &cur);
            cur.clear();
            cur_w = 0;
        }
        if lw > cap {
            for word in line.split_whitespace() {
                if cur_w >= cap {
                    push_chunk(out, hdr, &cur);
                    cur.clear();
                    cur_w = 0;
                }
                if !cur.is_empty() {
                    cur.push(' ');
                }
                cur.push_str(word);
                cur_w += 1;
            }
            continue;
        }
        if !cur.is_empty() {
            cur.push('\n');
        }
        cur.push_str(line);
        cur_w += lw;
    }
    push_chunk(out, hdr, &cur);
}
