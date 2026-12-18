//! Content-addressed on-disk cache for whole KV pages.

use std::collections::{HashMap, VecDeque};
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Drops Linux page cache for `file`, flushing if `dirty`.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
fn drop_page_cache(file: &fs::File, dirty: bool) {
    use std::ffi::{c_int, c_uint};
    use std::os::fd::AsRawFd;

    const POSIX_FADV_DONTNEED: c_int = 4;
    const SYNC_FILE_RANGE_WAIT_BEFORE: c_uint = 1;
    const SYNC_FILE_RANGE_WRITE: c_uint = 2;
    const SYNC_FILE_RANGE_WAIT_AFTER: c_uint = 4;

    unsafe extern "C" {
        fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
        fn sync_file_range(fd: c_int, offset: i64, nbytes: i64, flags: c_uint) -> c_int;
    }

    let fd = file.as_raw_fd();
    // SAFETY: `file` owns `fd` for both calls.
    unsafe {
        if dirty {
            let flags =
                SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER;
            let _ = sync_file_range(fd, 0, 0, flags);
        }
        let _ = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
fn drop_page_cache(_file: &fs::File, _dirty: bool) {}

fn write_page(path: &Path, data: &[u8]) -> io::Result<()> {
    let mut file = fs::File::create(path)?;
    if let Err(err) = file.write_all(data) {
        drop(file);
        let _ = fs::remove_file(path);
        return Err(err);
    }
    drop_page_cache(&file, true);
    Ok(())
}

const K0: u64 = 0x736f6d6570736575;
const K1: u64 = 0x646f72616e646f6d;
const K2: u64 = 0x6c7967656e657261;
const K3: u64 = 0x7465646279746573;

/// Content hash of one KV page and its prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PageKey(pub [u64; 2]);

impl PageKey {
    /// Lowercase 32-character hex encoding.
    pub fn hex(self) -> String {
        format!("{:016x}{:016x}", self.0[0], self.0[1])
    }

    /// Parses a 32-character lowercase or uppercase hex key.
    pub fn from_hex(s: &str) -> Option<Self> {
        if s.len() != 32 {
            return None;
        }
        let a = u64::from_str_radix(&s[..16], 16).ok()?;
        let b = u64::from_str_radix(&s[16..], 16).ok()?;
        Some(Self([a, b]))
    }
}

#[inline(always)]
fn sip_round(v: &mut [u64; 4]) {
    v[0] = v[0].wrapping_add(v[1]);
    v[1] = v[1].rotate_left(13) ^ v[0];
    v[0] = v[0].rotate_left(32);
    v[2] = v[2].wrapping_add(v[3]);
    v[3] = v[3].rotate_left(16) ^ v[2];
    v[0] = v[0].wrapping_add(v[3]);
    v[3] = v[3].rotate_left(21) ^ v[0];
    v[2] = v[2].wrapping_add(v[1]);
    v[1] = v[1].rotate_left(17) ^ v[2];
    v[2] = v[2].rotate_left(32);
}

#[inline(always)]
fn sip_absorb(va: &mut [u64; 4], vb: &mut [u64; 4], m: u64) {
    va[3] ^= m;
    vb[3] ^= m;
    sip_round(va);
    sip_round(vb);
    sip_round(va);
    sip_round(vb);
    va[0] ^= m;
    vb[0] ^= m;
}

/// Runs two independent SipHash-2-4 passes in lockstep over `chunk`.
fn siphash_pair(cur: [u64; 2], chunk: &[u32]) -> [u64; 2] {
    let mut va = [cur[0] ^ K0, cur[1] ^ K1, cur[0] ^ K2, cur[1] ^ K3];
    let (bk0, bk1) = (cur[1] ^ K1, cur[0] ^ K2);
    let mut vb = [bk0 ^ K0, bk1 ^ K1, bk0 ^ K2, bk1 ^ K3];
    sip_absorb(&mut va, &mut vb, chunk.len() as u64);
    let (pairs, rem) = chunk.as_chunks::<2>();
    for &[lo, hi] in pairs {
        let m = u64::from(lo) | (u64::from(hi) << 32);
        sip_absorb(&mut va, &mut vb, m);
    }
    if let [tail] = rem {
        sip_absorb(&mut va, &mut vb, u64::from(*tail));
    }
    let n_words = 1 + chunk.len().div_ceil(2);
    let last = ((n_words as u64) & 0xff) << 56;
    sip_absorb(&mut va, &mut vb, last);
    va[2] ^= 0xff;
    vb[2] ^= 0xff;
    for _ in 0..4 {
        sip_round(&mut va);
        sip_round(&mut vb);
    }
    [va[0] ^ va[1] ^ va[2] ^ va[3], vb[0] ^ vb[1] ^ vb[2] ^ vb[3]]
}

/// Chained content keys for each full `page` of `tokens`.
pub fn page_keys(seed: [u64; 2], tokens: &[u32], page: usize) -> Vec<PageKey> {
    if page == 0 {
        return Vec::new();
    }
    let mut cur = seed;
    let mut out = Vec::with_capacity(tokens.len() / page);
    for chunk in tokens.chunks_exact(page) {
        cur = siphash_pair(cur, chunk);
        out.push(PageKey(cur));
    }
    out
}

/// Chained content keys for shifted-token pages (`tokens[0..=(p + 1) * page]`).
pub(crate) fn shifted_page_keys(seed: [u64; 2], tokens: &[u32], page: usize) -> Vec<PageKey> {
    if page == 0 || tokens.len() <= page {
        return Vec::new();
    }
    let full = (tokens.len() - 1) / page;
    let mut cur = seed;
    let mut out = Vec::with_capacity(full);
    for p in 0..full {
        cur = siphash_pair(cur, &tokens[p * page..(p + 1) * page]);
        out.push(PageKey(siphash_pair(cur, &[tokens[(p + 1) * page]])));
    }
    out
}

/// Counters for one on-disk KV page store.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreStats {
    pub pages: usize,
    pub bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub saves: u64,
    pub evictions: u64,
}

/// Stamp-based LRU order shared by RAM and disk stores.
#[derive(Default)]
pub(crate) struct LruClock {
    stamps: HashMap<PageKey, u64>,
    order: VecDeque<(PageKey, u64)>,
    tick: u64,
}

impl LruClock {
    /// Marks `key` as most recently used.
    pub(crate) fn touch(&mut self, key: PageKey) {
        self.tick += 1;
        let t = self.tick;
        self.stamps.insert(key, t);
        self.order.push_back((key, t));
        let cap = self.stamps.len().saturating_mul(2).max(64);
        if self.order.len() > cap {
            self.order.retain(|(k, s)| self.stamps.get(k) == Some(s));
        }
    }

    /// Removes `key` from live tracking.
    pub(crate) fn remove(&mut self, key: &PageKey) {
        self.stamps.remove(key);
    }

    /// Pops the oldest live key.
    pub(crate) fn pop_oldest(&mut self) -> Option<PageKey> {
        while let Some((key, stamp)) = self.order.pop_front() {
            if self.stamps.get(&key) == Some(&stamp) {
                return Some(key);
            }
        }
        None
    }

    /// Clears all entries.
    pub(crate) fn clear(&mut self) {
        self.stamps.clear();
        self.order.clear();
    }
}

/// LRU-bounded directory of immutable KV page files.
pub struct PageStore {
    dir: PathBuf,
    max_bytes: u64,
    used_bytes: u64,
    entries: HashMap<PageKey, u64>,
    lru: LruClock,
    dirs: [u64; 4],
    hits: u64,
    misses: u64,
    saves: u64,
    evictions: u64,
}

impl PageStore {
    /// Opens or creates a persistent page store bounded to `max_bytes`.
    pub fn open(dir: &Path, max_bytes: u64) -> io::Result<Self> {
        Self::open_mode(dir, max_bytes, true)
    }

    /// Opens a page store, clearing existing pages when `!persist`.
    pub fn open_mode(dir: &Path, max_bytes: u64, persist: bool) -> io::Result<Self> {
        fs::create_dir_all(dir)?;
        let mut found: Vec<(SystemTime, PageKey, u64)> = Vec::new();
        for bucket in fs::read_dir(dir)? {
            let bucket = bucket?;
            if !bucket.file_type()?.is_dir() {
                continue;
            }
            for item in fs::read_dir(bucket.path())? {
                let item = item?;
                let name = item.file_name();
                let Some(stem) = name.to_str().and_then(|s| s.strip_suffix(".kv")) else {
                    continue;
                };
                let Some(key) = PageKey::from_hex(stem) else {
                    continue;
                };
                let meta = item.metadata()?;
                if !meta.is_file() {
                    continue;
                }
                if !persist {
                    let _ = fs::remove_file(item.path());
                    continue;
                }
                let when = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                found.push((when, key, meta.len()));
            }
        }
        found.sort_by_key(|&(when, _, _)| when);
        let mut store = Self {
            dir: dir.to_path_buf(),
            max_bytes,
            used_bytes: 0,
            entries: HashMap::new(),
            lru: LruClock::default(),
            dirs: [0; 4],
            hits: 0,
            misses: 0,
            saves: 0,
            evictions: 0,
        };
        for (_, key, len) in found {
            store.record(key, len);
        }
        store.evict_for(0);
        Ok(store)
    }

    /// Whether `key` exists on disk.
    pub fn has(&self, key: PageKey) -> bool {
        self.entries.contains_key(&key)
    }

    /// Contiguous leading keys present on disk.
    pub fn prefix(&self, keys: &[PageKey]) -> usize {
        keys.iter().take_while(|k| self.has(**k)).count()
    }

    /// Reads `key` into `dst`. False on miss.
    pub fn load(&mut self, key: PageKey, dst: &mut [u8]) -> io::Result<bool> {
        let Some(&len) = self.entries.get(&key) else {
            self.misses += 1;
            return Ok(false);
        };
        if len != dst.len() as u64 {
            self.drop_key(key);
            self.misses += 1;
            return Ok(false);
        }
        let path = self.page_path(key);
        let Ok(mut file) = fs::File::open(&path) else {
            self.drop_key(key);
            self.misses += 1;
            return Ok(false);
        };
        let Ok(meta) = file.metadata() else {
            self.drop_key(key);
            self.misses += 1;
            return Ok(false);
        };
        if meta.len() != dst.len() as u64 || file.read_exact(dst).is_err() {
            self.drop_key(key);
            self.misses += 1;
            return Ok(false);
        }
        drop_page_cache(&file, false);
        self.lru.touch(key);
        self.hits += 1;
        Ok(true)
    }

    /// Saves `data` under `key` unless already stored.
    pub fn save(&mut self, key: PageKey, data: &[u8]) -> io::Result<bool> {
        let len = data.len() as u64;
        if len == 0 || len > self.max_bytes {
            return Ok(false);
        }
        if self.entries.get(&key) == Some(&len) {
            self.lru.touch(key);
            return Ok(false);
        }
        self.evict_for(len);
        let path = self.page_path(key);
        let bucket = (key.0[0] >> 56) as usize;
        let bit = 1u64 << (bucket & 63);
        if self.dirs[bucket >> 6] & bit == 0 {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent)?;
            }
            self.dirs[bucket >> 6] |= bit;
        }
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        if let Err(err) = write_page(&tmp, data) {
            if err.kind() == io::ErrorKind::NotFound
                && let Some(parent) = path.parent()
            {
                fs::create_dir_all(parent)?;
                write_page(&tmp, data)?;
            } else {
                return Err(err);
            }
        }
        if let Err(err) = fs::rename(&tmp, &path) {
            let _ = fs::remove_file(&tmp);
            return Err(err);
        }
        self.record(key, len);
        self.saves += 1;
        Ok(true)
    }

    /// Current page count, bytes, and hit/miss counters.
    pub fn stats(&self) -> StoreStats {
        StoreStats {
            pages: self.entries.len(),
            bytes: self.used_bytes,
            hits: self.hits,
            misses: self.misses,
            saves: self.saves,
            evictions: self.evictions,
        }
    }

    fn page_path(&self, key: PageKey) -> PathBuf {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut buf = [0u8; 35];
        for (w, &val) in key.0.iter().enumerate() {
            for i in 0..16 {
                buf[w * 16 + i] = HEX[((val >> (60 - i * 4)) & 0xf) as usize];
            }
        }
        buf[32] = b'.';
        buf[33] = b'k';
        buf[34] = b'v';
        // SAFETY: `buf` contains only ASCII hex digits and `.kv`.
        let name = unsafe { std::str::from_utf8_unchecked(&buf) };
        let mut path = PathBuf::with_capacity(self.dir.as_os_str().len() + 39);
        path.push(&self.dir);
        path.push(&name[..2]);
        path.push(name);
        path
    }

    fn record(&mut self, key: PageKey, len: u64) {
        if let Some(prev) = self.entries.insert(key, len) {
            self.used_bytes = self.used_bytes.saturating_sub(prev);
        }
        self.used_bytes += len;
        self.lru.touch(key);
    }

    fn drop_key(&mut self, key: PageKey) {
        if let Some(len) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(len);
            self.lru.remove(&key);
            let _ = fs::remove_file(self.page_path(key));
        }
    }

    fn evict_for(&mut self, need: u64) {
        while self.used_bytes.saturating_add(need) > self.max_bytes {
            let Some(key) = self.lru.pop_oldest() else {
                break;
            };
            self.drop_key(key);
            self.evictions += 1;
        }
    }
}

/// Wire tag for rank-0 disk prefix query.
const TAG_PREFIX: u32 = 0x444b_0001;
/// Wire tag for rank-0 disk load command.
const TAG_LOAD: u32 = 0x444b_0002;
/// Wire tag for rank-0 disk save command.
const TAG_SAVE: u32 = 0x444b_0003;

/// Decoded rank-0 disk cache control message.
pub enum DiskMsg {
    Prefix(Vec<PageKey>),
    Load(Vec<(u32, PageKey)>),
    Save(Vec<(u32, PageKey)>),
}

impl DiskMsg {
    /// Whether this message is empty.
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Prefix(k) => k.is_empty(),
            Self::Load(p) | Self::Save(p) => p.is_empty(),
        }
    }

    /// Encodes this control message for follower ranks.
    pub fn encode(&self) -> Vec<u8> {
        match self {
            Self::Prefix(keys) => encode_prefix(keys),
            Self::Load(pairs) => encode_pairs(true, pairs),
            Self::Save(pairs) => encode_pairs(false, pairs),
        }
    }
}

/// Computes layout fingerprint and byte size per physical page.
fn layout_seed(
    rank: u32,
    ranks: u32,
    page: usize,
    kept: &[(u32, u32, usize, &str)],
) -> Option<([u64; 2], usize)> {
    let mut words: Vec<u32> = vec![rank, ranks, page as u32];
    let mut total = 0usize;
    for &(index, width, bytes, name) in kept {
        total += bytes;
        words.extend([index, width, bytes as u32]);
        words.extend(name.bytes().map(u32::from));
    }
    if total == 0 {
        return None;
    }
    let key = page_keys(
        [0x6b765f6469736b31, 0x7465737365726131],
        &words,
        words.len(),
    )[0];
    Some((key.0, total))
}

/// Encodes a disk prefix query for follower ranks.
fn encode_prefix(keys: &[PageKey]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + keys.len() * 16);
    out.extend(TAG_PREFIX.to_le_bytes());
    out.extend((keys.len() as u32).to_le_bytes());
    for k in keys {
        out.extend(k.0[0].to_le_bytes());
        out.extend(k.0[1].to_le_bytes());
    }
    out
}

/// Encodes a disk load or save message for follower ranks.
fn encode_pairs(load: bool, pairs: &[(u32, PageKey)]) -> Vec<u8> {
    let tag = if load { TAG_LOAD } else { TAG_SAVE };
    let mut out = Vec::with_capacity(8 + pairs.len() * 20);
    out.extend(tag.to_le_bytes());
    out.extend((pairs.len() as u32).to_le_bytes());
    for &(page, k) in pairs {
        out.extend(page.to_le_bytes());
        out.extend(k.0[0].to_le_bytes());
        out.extend(k.0[1].to_le_bytes());
    }
    out
}

fn take_u32(src: &mut &[u8]) -> Option<u32> {
    let (h, rest) = src.split_first_chunk::<4>()?;
    *src = rest;
    Some(u32::from_le_bytes(*h))
}

fn take_key(src: &mut &[u8]) -> Option<PageKey> {
    let (a, r) = src.split_first_chunk::<8>()?;
    let (b, r) = r.split_first_chunk::<8>()?;
    *src = r;
    Some(PageKey([u64::from_le_bytes(*a), u64::from_le_bytes(*b)]))
}

/// Decodes a disk control message if the tag matches.
pub fn decode_msg(mut bytes: &[u8]) -> Option<DiskMsg> {
    let tag = take_u32(&mut bytes)?;
    if tag == TAG_PREFIX {
        let n = take_u32(&mut bytes)? as usize;
        if bytes.len() != n.checked_mul(16)? {
            return None;
        }
        let keys = (0..n)
            .map(|_| take_key(&mut bytes))
            .collect::<Option<_>>()?;
        return Some(DiskMsg::Prefix(keys));
    }
    if tag == TAG_LOAD || tag == TAG_SAVE {
        let n = take_u32(&mut bytes)? as usize;
        if bytes.len() != n.checked_mul(20)? {
            return None;
        }
        let pairs = (0..n)
            .map(|_| Some((take_u32(&mut bytes)?, take_key(&mut bytes)?)))
            .collect::<Option<_>>()?;
        return Some(if tag == TAG_LOAD {
            DiskMsg::Load(pairs)
        } else {
            DiskMsg::Save(pairs)
        });
    }
    None
}

/// Open multi-tier KV page cache bound to one engine layout.
pub struct DiskKv {
    store: crate::tier::TieredStore,
    base_seed: [u64; 2],
    pub seed: [u64; 2],
    enabled: bool,
    pub page: usize,
    page_bytes: usize,
    scratch: Vec<u8>,
}

impl DiskKv {
    /// Opens a tiered cache from `cfg` for `rank`/`ranks` and layout.
    pub fn open_config(
        cfg: &crate::spec::KvConfig,
        rank: u32,
        ranks: u32,
        page: usize,
        meta: &[(u32, u32, usize, &str)],
    ) -> Option<io::Result<Self>> {
        if cfg.disabled || cfg.tiers.is_empty() {
            return None;
        }
        let (seed, page_bytes) = layout_seed(rank, ranks, page, meta)?;
        Some(
            crate::tier::TieredStore::open(cfg, rank, ranks).map(|store| Self {
                store,
                base_seed: seed,
                seed,
                enabled: true,
                page,
                page_bytes,
                scratch: Vec::new(),
            }),
        )
    }

    /// Derives seed from layout seed and tag, or disables reuse.
    pub fn reseed(&mut self, tag: Option<&[u32]>) {
        match tag {
            Some(words) => {
                self.enabled = true;
                self.seed = if words.is_empty() {
                    self.base_seed
                } else {
                    siphash_pair(self.base_seed, words)
                };
            }
            None => self.enabled = false,
        }
    }

    /// Cache statistics snapshot.
    pub fn stats(&self) -> StoreStats {
        self.store.stats()
    }

    /// Contiguous leading keys present on disk.
    pub fn prefix(&self, keys: &[PageKey]) -> usize {
        if !self.enabled {
            return 0;
        }
        self.store.prefix(keys)
    }

    /// Local prefix match past `skip`: `(vram_pages, hit_pages)`.
    pub fn prefix_local(&self, tokens: &[u32], skip: usize, shifted: bool) -> (usize, usize) {
        let (vram, keys) = self.missing_keys_with(tokens, skip, shifted);
        (vram, self.prefix(&keys))
    }

    fn keys_for(&self, tokens: &[u32], shifted: bool) -> Vec<PageKey> {
        if shifted {
            shifted_page_keys(self.seed, tokens, self.page)
        } else {
            page_keys(self.seed, tokens, self.page)
        }
    }

    /// Disk keys for full pages past `skip` cached rows.
    pub fn missing_keys(&self, tokens: &[u32], skip: usize) -> (usize, Vec<PageKey>) {
        self.missing_keys_with(tokens, skip, false)
    }

    /// Disk keys past `skip` cached rows, optionally shifted.
    pub fn missing_keys_with(
        &self,
        tokens: &[u32],
        skip: usize,
        shifted: bool,
    ) -> (usize, Vec<PageKey>) {
        let vram = skip / self.page;
        if !self.enabled {
            return (vram, Vec::new());
        }
        let keys = self.keys_for(tokens, shifted);
        let rest = if keys.len() > vram {
            keys[vram..].to_vec()
        } else {
            Vec::new()
        };
        (vram, rest)
    }

    /// Physical-page and key pairs to spill for `history`.
    pub fn spill_pairs(&self, pages: &[u32], history: &[u32]) -> Vec<(u32, PageKey)> {
        self.spill_pairs_with(pages, history, false)
    }

    /// Physical-page and key pairs to spill for `history`, optionally shifted.
    pub fn spill_pairs_with(
        &self,
        pages: &[u32],
        history: &[u32],
        shifted: bool,
    ) -> Vec<(u32, PageKey)> {
        if !self.enabled {
            return Vec::new();
        }
        pages
            .iter()
            .copied()
            .zip(self.keys_for(history, shifted))
            .collect()
    }

    /// Physical-page and key pairs for `hit` pages past `vram`.
    pub fn load_pairs_slice(
        pages: &[u32],
        keys: Vec<PageKey>,
        vram: usize,
        hit: usize,
    ) -> Vec<(u32, PageKey)> {
        pages[vram..vram + hit]
            .iter()
            .copied()
            .zip(keys.into_iter().take(hit))
            .collect()
    }

    /// Loads `count` KV pages past `vram` matching `tokens` into `pages`.
    pub fn load_pages_for<E>(
        &mut self,
        pages: &[u32],
        tokens: &[u32],
        vram: usize,
        count: usize,
        io_err: impl FnMut(io::Error) -> E,
        write: impl FnMut(&[u32], usize, &mut [u8]) -> Result<(), E>,
    ) -> Result<usize, E> {
        self.load_pages_for_with(pages, tokens, vram, count, false, io_err, write)
    }

    /// Loads `count` KV pages past `vram` matching `tokens`, optionally shifted.
    #[allow(clippy::too_many_arguments)]
    pub fn load_pages_for_with<E>(
        &mut self,
        pages: &[u32],
        tokens: &[u32],
        vram: usize,
        count: usize,
        shifted: bool,
        io_err: impl FnMut(io::Error) -> E,
        write: impl FnMut(&[u32], usize, &mut [u8]) -> Result<(), E>,
    ) -> Result<usize, E> {
        if count == 0 {
            return Ok(0);
        }
        let (got_vram, keys) = self.missing_keys_with(tokens, vram * self.page, shifted);
        if got_vram != vram || keys.len() < count {
            return Ok(0);
        }
        let pairs = Self::load_pairs_slice(pages, keys, vram, count);
        self.load_pairs(&pairs, io_err, write)
    }

    /// Runs `msg` against this local store, returning `(count, sync)`.
    pub fn exec<E>(
        &mut self,
        msg: &DiskMsg,
        io_err: impl FnMut(io::Error) -> E,
        mut io: impl FnMut(bool, &[u32], usize, &mut [u8]) -> Result<(), E>,
    ) -> Result<(u32, bool), E> {
        if !self.enabled {
            let sync = !matches!(msg, DiskMsg::Save(_));
            return Ok((0, sync));
        }
        match msg {
            DiskMsg::Prefix(k) => Ok((self.prefix(k) as u32, true)),
            DiskMsg::Load(p) => Ok((
                self.load_pairs(p, io_err, |a, g, b| io(true, a, g, b))? as u32,
                true,
            )),
            DiskMsg::Save(p) => {
                self.save_pairs(p, io_err, |a, g, b| io(false, a, g, b))?;
                Ok((0, false))
            }
        }
    }

    /// Loads `pairs` from disk into `write` in batches.
    pub fn load_pairs<E>(
        &mut self,
        pairs: &[(u32, PageKey)],
        mut io_err: impl FnMut(io::Error) -> E,
        mut write: impl FnMut(&[u32], usize, &mut [u8]) -> Result<(), E>,
    ) -> Result<usize, E> {
        if !self.enabled || pairs.is_empty() || self.page_bytes == 0 {
            return Ok(0);
        }
        let batch = ((64 << 20) / self.page_bytes).max(1).min(pairs.len());
        let need = batch * self.page_bytes;
        if self.scratch.len() < need {
            self.scratch.resize(need, 0);
        }
        let mut phys = Vec::with_capacity(batch);
        let mut done = 0usize;
        for chunk in pairs.chunks(batch) {
            phys.clear();
            let mut n = 0usize;
            for &(p, key) in chunk {
                let dst = &mut self.scratch[n * self.page_bytes..(n + 1) * self.page_bytes];
                if !self.store.load(key, dst).map_err(&mut io_err)? {
                    break;
                }
                phys.push(p);
                n += 1;
            }
            if n > 0 {
                write(&phys, self.page, &mut self.scratch[..n * self.page_bytes])?;
                done += n;
            }
            if n < chunk.len() {
                break;
            }
        }
        Ok(done)
    }

    /// Spills missing pages read through `read` in batches.
    pub fn save_pairs<E>(
        &mut self,
        pairs: &[(u32, PageKey)],
        mut io_err: impl FnMut(io::Error) -> E,
        mut read: impl FnMut(&[u32], usize, &mut [u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        if !self.enabled || pairs.is_empty() || self.page_bytes == 0 {
            return Ok(());
        }
        let todo: Vec<(u32, PageKey)> = pairs
            .iter()
            .copied()
            .filter(|&(_, key)| self.store.should_save(key))
            .collect();
        if todo.is_empty() {
            return Ok(());
        }
        let batch = ((64 << 20) / self.page_bytes).max(1).min(todo.len());
        let need = batch * self.page_bytes;
        if self.scratch.len() < need {
            self.scratch.resize(need, 0);
        }
        let mut phys = Vec::with_capacity(batch);
        for chunk in todo.chunks(batch) {
            phys.clear();
            phys.extend(chunk.iter().map(|&(p, _)| p));
            let slice = &mut self.scratch[..chunk.len() * self.page_bytes];
            read(&phys, self.page, slice)?;
            for (i, &(_, key)) in chunk.iter().enumerate() {
                let page_buf = &slice[i * self.page_bytes..(i + 1) * self.page_bytes];
                self.store.save_seen(key, page_buf).map_err(&mut io_err)?;
            }
        }
        Ok(())
    }
}
