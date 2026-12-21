//! Append-only disk-backed record store.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const MAGIC: &[u8; 4] = b"TRCL";
const VEC_MAGIC: &[u8; 4] = b"TVEC";
const HDR_LEN: u64 = 8;

#[inline]
fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// Append-only BF16 dense-vector sidecar (`vecs.bin`) avoiding reopen re-embedding.
pub(super) struct VecStore {
    file: File,
    bytes: u64,
}

impl VecStore {
    pub fn open(dir: &Path) -> io::Result<(Self, HashMap<usize, Vec<f32>>)> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join("vecs.bin");
        let mut options = OpenOptions::new();
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut file = options.create(true).read(true).write(true).open(&path)?;
        let mut loaded = HashMap::new();
        let mut bytes = 0u64;
        loop {
            let mut hdr = [0u8; 10];
            match file.read_exact(&mut hdr) {
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
                res => res?,
            }
            if &hdr[..4] != VEC_MAGIC {
                break;
            }
            let id = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]) as usize;
            let dim = u16::from_le_bytes([hdr[8], hdr[9]]) as usize;
            let payload_len = dim * 2;
            let mut raw = vec![0u8; payload_len];
            if file.read_exact(&mut raw).is_err() {
                break;
            }
            let vec: Vec<f32> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
                .collect();
            loaded.insert(id, vec);
            bytes += 10 + payload_len as u64;
        }
        Ok((Self { file, bytes }, loaded))
    }

    pub fn append(&mut self, id: usize, vec: &[f32]) -> io::Result<()> {
        let Ok(id_u32) = u32::try_from(id) else {
            return Ok(());
        };
        let Ok(dim) = u16::try_from(vec.len()) else {
            return Ok(());
        };
        if dim == 0 {
            return Ok(());
        }
        let mut buf = Vec::with_capacity(10 + vec.len() * 2);
        buf.extend_from_slice(VEC_MAGIC);
        buf.extend_from_slice(&id_u32.to_le_bytes());
        buf.extend_from_slice(&dim.to_le_bytes());
        for &v in vec {
            buf.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        self.file.seek(SeekFrom::Start(self.bytes))?;
        self.file.write_all(&buf)?;
        self.file.flush()?;
        self.bytes += buf.len() as u64;
        Ok(())
    }
}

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

/// Append-only paged or RAM-resident record store.
pub(super) struct RecallStore {
    path: Option<PathBuf>,
    file: Option<File>,
    mem: Vec<String>,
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
    /// Creates a pure sysmem store without touching disk.
    pub fn in_memory() -> Self {
        Self {
            path: None,
            file: None,
            mem: Vec::new(),
            metas: Vec::new(),
            seen: HashSet::new(),
            max_lru: 0,
            lru_bytes: 0,
            lru_order: VecDeque::new(),
            lru_map: HashMap::new(),
            disk_bytes: 0,
            disk_reads: 0,
        }
    }

    pub fn open(dir: &Path, max_lru: usize) -> io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join("records.bin");
        let mut options = OpenOptions::new();
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let file = options.create(true).read(true).write(true).open(&path)?;
        file.try_lock()?;
        Ok(Self {
            path: Some(path),
            file: Some(file),
            mem: Vec::new(),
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
        let Some(file) = self.file.as_mut() else {
            return Ok(None);
        };
        let mut hdr = [0u8; 8];
        match file.read_exact(&mut hdr) {
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                file.set_len(self.disk_bytes)?;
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
        file.take(u64::from(len)).read_to_end(&mut buf)?;
        if buf.len() != len as usize {
            file.set_len(self.disk_bytes)?;
            return Ok(None);
        }
        let rec: Record = serde_json::from_slice(&buf)?;
        self.metas.push(RecordMeta { offset, len });
        self.seen.insert((rec.chain, rec.hash));
        self.disk_bytes = offset + u64::from(len);
        if self.max_lru == usize::MAX {
            self.cache_put(self.metas.len() - 1, rec.text.clone());
        }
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
        if self.file.is_none() {
            self.mem.push(clean.to_string());
            self.seen.insert((chain, hash));
            self.metas.push(RecordMeta {
                offset: 0,
                len: clean.len() as u32,
            });
            return Ok(Some(idx));
        }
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
        let file = self.file.as_mut().expect("disk file");
        file.seek(SeekFrom::Start(self.disk_bytes))?;
        file.write_all(MAGIC)?;
        file.write_all(&plen.to_le_bytes())?;
        file.write_all(&payload)?;
        file.flush()?;
        self.disk_bytes = offset + u64::from(plen);
        file.set_len(self.disk_bytes)?;
        self.seen.insert((chain, hash));
        self.metas.push(RecordMeta { offset, len: plen });
        if self.max_lru > 0 {
            self.cache_put(idx, rec.text);
        }
        Ok(Some(idx))
    }

    /// Fetches one record text via sysmem, LRU, or cold `pread`.
    pub fn read_text(&mut self, idx: usize) -> io::Result<(String, f64)> {
        if self.file.is_none() {
            return Ok((self.mem[idx].clone(), 0.0));
        }
        if let Some(hit) = self.lru_map.get(&idx) {
            self.lru_order.retain(|&i| i != idx);
            self.lru_order.push_back(idx);
            return Ok((hit.clone(), 0.0));
        }
        let meta = self.metas[idx];
        let mut buf = vec![0u8; meta.len as usize];
        let file = self.file.as_ref().expect("disk file");
        let t0 = Instant::now();
        read_exact_at(file, meta.offset, &mut buf)?;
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

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn stats(&self) -> RecallStats {
        let mem_bytes: usize = self.mem.iter().map(String::len).sum();
        RecallStats {
            records: self.metas.len(),
            disk_bytes: self.disk_bytes,
            ram_index_bytes: self.metas.len() * std::mem::size_of::<RecordMeta>() + mem_bytes,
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
