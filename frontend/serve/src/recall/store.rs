//! Append-only disk-backed record store.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const MAGIC: &[u8; 4] = b"TRCL";
const HDR_LEN: u64 = 8;

/// Serialized record payload stored inside `records.bin`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Record {
    pub id: u32,
    #[serde(default)]
    pub chain: u64,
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
    pub fn open(dir: &Path, max_lru: usize) -> io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join("records.bin");
        let mut options = OpenOptions::new();
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let file = options.create(true).read(true).write(true).open(&path)?;
        file.try_lock()?;
        Ok(Self {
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
        })
    }

    /// Rebuild the index one record at a time.
    pub fn next_record(&mut self) -> io::Result<Option<Record>> {
        let mut hdr = [0u8; 8];
        match self.file.read_exact(&mut hdr) {
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                self.file.set_len(self.disk_bytes)?;
                return Ok(None);
            }
            result => result?,
        }
        if &hdr[..4] != MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid recall header",
            ));
        }
        let len = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        let offset = self.disk_bytes + HDR_LEN;
        let mut buf = Vec::new();
        (&mut self.file)
            .take(u64::from(len))
            .read_to_end(&mut buf)?;
        if buf.len() != len as usize {
            self.file.set_len(self.disk_bytes)?;
            return Ok(None);
        }
        let rec: Record = serde_json::from_slice(&buf)?;
        self.metas.push(RecordMeta { offset, len });
        self.seen.insert((rec.chain, rec.hash));
        self.disk_bytes = offset + u64::from(len);
        Ok(Some(rec))
    }

    /// Appends one unique record for `chain`, returning its index.
    pub fn append(&mut self, chain: u64, turn: u32, text: &str) -> io::Result<Option<usize>> {
        let clean = text.trim();
        if clean.is_empty() {
            return Ok(None);
        }
        let hash = content_hash(clean);
        if self.seen.contains(&(chain, hash)) {
            return Ok(None);
        }
        let idx = self.metas.len();
        let rec = Record {
            id: idx as u32,
            chain,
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
        self.seen.insert((chain, hash));
        self.disk_bytes = offset + u64::from(plen);
        self.file.set_len(self.disk_bytes)?;
        self.metas.push(RecordMeta { offset, len: plen });
        if self.max_lru > 0 {
            self.cache_put(idx, rec.text);
        }
        Ok(Some(idx))
    }

    /// Fetches one record text via LRU or cold `pread`.
    pub fn read_text(&mut self, idx: usize) -> io::Result<(String, f64)> {
        if let Some(hit) = self.lru_map.get(&idx) {
            self.lru_order.retain(|&i| i != idx);
            self.lru_order.push_back(idx);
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
