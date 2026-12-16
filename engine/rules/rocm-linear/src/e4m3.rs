//! E4M3 copies of PMCGX/MUL1/PMUL1X-F16 prefill experts, made on first use.

use std::collections::HashMap;
use std::ffi::CStr;
use std::sync::Mutex;
use tessera_gpukit::Error;
use tessera_gpukit::launch::{Handle, INTERPOSERS, Interposer, KernelArgs, LaunchSpec, Raw};
use tessera_registry::register;

const TRELLIS_PAGED: u32 = 0x8000_0000;
const RESERVE_DIV: u64 = 8;
/// Output rows one decode block packs.
const TILE: u32 = 128;
/// Threads in one decode block.
const BLOCK: u32 = 256;

register!([INTERPOSERS]: ByName<fn() -> Box<dyn Interposer>>, "rocm" => made);

fn made() -> Box<dyn Interposer> {
    Box::new(E4m3Cache::default())
}

/// Maps compute-bound prefill entries to `(pf_slot, book_slot)` indices.
fn pf_slot(name: &str) -> Option<(usize, usize)> {
    match name {
        "rocm_pick_pf64_pmcgx" => Some((0, 0)),
        "rocm_pick_pf128_pmcgx" => Some((1, 0)),
        "rocm_pick_pf64_mul1" => Some((0, 1)),
        "rocm_pick_pf128_mul1" => Some((1, 1)),
        "rocm_pick_pf64_p16" => Some((0, 2)),
        "rocm_pick_pf128_p16" => Some((1, 2)),
        _ => None,
    }
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct CacheKey {
    w_ptr: u64,
    n: u32,
    k: u32,
    count: u32,
    bits: u32,
    book: u8,
}

#[derive(Clone, Copy)]
struct CachedBuf {
    ptr: u64,
    w_end: u64,
    bytes: u64,
    last_used: u64,
    pinned: bool,
}

#[derive(Clone, Copy)]
struct ModuleFns {
    decode: [Handle; 3],
    pf: [Handle; 2],
}

// Handles run only under the cache mutex and context.
unsafe impl Send for ModuleFns {}

/// Per-context cache of tile-packed E4M3 prefill expert weights.
struct E4m3Cache {
    inner: Mutex<State>,
}

struct State {
    prep_stream: usize,
    prep_dirty: bool,
    clock: u64,
    allocs: HashMap<u64, usize>,
    pinned: HashMap<u64, (u64, usize)>,
    modules: HashMap<usize, Option<ModuleFns>>,
    entries: HashMap<CacheKey, Option<CachedBuf>>,
}

impl Default for E4m3Cache {
    fn default() -> Self {
        Self {
            inner: Mutex::new(State {
                prep_stream: 0,
                prep_dirty: false,
                clock: 0,
                allocs: HashMap::new(),
                pinned: HashMap::new(),
                modules: HashMap::new(),
                entries: HashMap::new(),
            }),
        }
    }
}

fn trellis_max_bytes(key: CacheKey) -> u64 {
    let bits = if key.bits == 0 { 4u64 } else { key.bits as u64 };
    let head = if key.bits == 0 {
        24u64.saturating_add((key.count as u64).saturating_mul(16))
    } else {
        16u64
    };
    let weights = (key.count as u64)
        .saturating_mul(key.n as u64)
        .saturating_mul(key.k as u64);
    head.saturating_add(weights.saturating_mul(bits) / 8).max(1)
}

impl State {
    /// Upper bound of the allocation holding `ptr`, if tracked.
    fn owner_end(&self, ptr: u64) -> Option<u64> {
        for (&base, &size) in &self.allocs {
            let end = base.saturating_add(size as u64);
            if ptr >= base && ptr < end {
                return Some(end);
            }
        }
        for &(base, size) in self.pinned.values() {
            let end = base.saturating_add(size as u64);
            if ptr >= base && ptr < end {
                return Some(end);
            }
        }
        None
    }

    fn evict_range(&mut self, raw: &dyn Raw, start: u64, size: usize, is_free: bool) {
        if self.entries.is_empty() || size == 0 {
            return;
        }
        let end = start.saturating_add(size as u64);
        let mut drop_keys = Vec::new();
        for (&key, val) in &self.entries {
            let hit = match (is_free, val) {
                (true, _) => key.w_ptr >= start && key.w_ptr < end,
                (false, Some(buf)) => key.w_ptr < end && start < buf.w_end,
                (false, None) => key.w_ptr >= start && key.w_ptr < end,
            };
            if hit {
                drop_keys.push(key);
            }
        }
        if !drop_keys.is_empty() && self.prep_dirty && self.prep_stream != 0 {
            let _ = raw.wait(self.prep_stream as Handle);
            self.prep_dirty = false;
        }
        for key in drop_keys {
            if let Some(Some(buf)) = self.entries.remove(&key) {
                raw.free(buf.ptr);
            }
        }
    }

    fn prep_stream(&mut self, raw: &dyn Raw) -> Result<Handle, Error> {
        if self.prep_stream == 0 {
            self.prep_stream = raw.stream()? as usize;
        }
        Ok(self.prep_stream as Handle)
    }

    /// Reads header flags directly from pinned host memory when mapped.
    fn pinned_flags(&self, ptr: u64) -> Option<u32> {
        for (&host, &(dev, size)) in &self.pinned {
            let end = dev.saturating_add(size as u64);
            if ptr >= dev && ptr.saturating_add(12) <= end {
                let addr = (host + (ptr - dev) + 8) as *const u32;
                return Some(unsafe { std::ptr::read_unaligned(addr) });
            }
        }
        None
    }

    fn resolve_fns(&mut self, raw: &dyn Raw, module: Handle) -> Option<ModuleFns> {
        let key = module as usize;
        if let Some(&cached) = self.modules.get(&key) {
            return cached;
        }
        const NAMES: [&CStr; 5] = [
            c"rocm_decode_e4m3",
            c"rocm_decode_e4m3_mul1",
            c"rocm_decode_e4m3_p16",
            c"rocm_pick_pf64_e4m3",
            c"rocm_pick_pf128_e4m3",
        ];
        let mut handles = [std::ptr::null_mut(); 5];
        for (i, name) in NAMES.iter().enumerate() {
            let Ok(h) = raw.function(module, name) else {
                self.modules.insert(key, None);
                return None;
            };
            handles[i] = h;
        }
        let fns = ModuleFns {
            decode: [handles[0], handles[1], handles[2]],
            pf: [handles[3], handles[4]],
        };
        self.modules.insert(key, Some(fns));
        Some(fns)
    }
}

fn reserve_bytes(total: u64) -> u64 {
    total / RESERVE_DIV
}

fn fits_budget(need: u64, free: u64, total: u64) -> bool {
    free >= need.saturating_add(reserve_bytes(total))
}

/// Picks oldest non-pinned entries totaling at least `deficit` bytes.
fn lru_victims(
    entries: &HashMap<CacheKey, Option<CachedBuf>>,
    deficit: u64,
) -> Option<Vec<CacheKey>> {
    if deficit == 0 {
        return Some(Vec::new());
    }
    let mut cands: Vec<(u64, CacheKey, u64)> = Vec::new();
    for (&key, val) in entries {
        if let Some(buf) = val
            && !buf.pinned
        {
            cands.push((buf.last_used, key, buf.bytes));
        }
    }
    cands.sort_unstable_by_key(|&(stamp, _, _)| stamp);
    let mut victims = Vec::new();
    let mut freed = 0u64;
    for (_, key, bytes) in cands {
        victims.push(key);
        freed = freed.saturating_add(bytes);
        if freed >= deficit {
            return Some(victims);
        }
    }
    None
}

impl E4m3Cache {
    /// Drains async decode kernels before graph replay or use.
    fn sync_prep(&self, raw: &dyn Raw) -> Result<(), Error> {
        let stream = {
            let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if !s.prep_dirty || s.prep_stream == 0 {
                return Ok(());
            }
            s.prep_dirty = false;
            s.prep_stream as Handle
        };
        raw.wait(stream)
    }
}

impl Interposer for E4m3Cache {
    fn on_alloc(&self, ptr: u64, size: usize) {
        if let Ok(mut s) = self.inner.lock() {
            s.allocs.insert(ptr, size);
        }
    }

    fn on_free(&self, raw: &dyn Raw, ptr: u64) {
        if let Ok(mut s) = self.inner.lock() {
            let size = s.allocs.remove(&ptr).unwrap_or(1);
            s.evict_range(raw, ptr, size, true);
        }
    }

    fn on_pin(&self, host: u64, dev: u64, size: usize) {
        if let Ok(mut s) = self.inner.lock() {
            s.pinned.insert(host, (dev, size));
        }
    }

    fn on_unpin(&self, raw: &dyn Raw, host: u64) {
        if let Ok(mut s) = self.inner.lock()
            && let Some((dev, size)) = s.pinned.remove(&host)
        {
            s.evict_range(raw, dev, size, true);
        }
    }

    fn on_write(&self, raw: &dyn Raw, ptr: u64, size: usize) {
        if let Ok(mut s) = self.inner.lock() {
            s.evict_range(raw, ptr, size, false);
        }
    }

    fn before_replay(&self, raw: &dyn Raw) -> Result<(), Error> {
        self.sync_prep(raw)
    }

    fn close(&self, raw: &dyn Raw) {
        if let Ok(mut s) = self.inner.lock() {
            if s.prep_dirty && s.prep_stream != 0 {
                let _ = raw.wait(s.prep_stream as Handle);
                s.prep_dirty = false;
            }
            for (_, val) in s.entries.drain() {
                if let Some(buf) = val {
                    raw.free(buf.ptr);
                }
            }
            if s.prep_stream != 0 {
                raw.destroy_stream(s.prep_stream as Handle);
                s.prep_stream = 0;
            }
        }
    }

    /// Launches the cached E4M3 prefill kernel when available.
    fn launch(
        &self,
        raw: &dyn Raw,
        (name, module): (&str, Handle),
        spec: LaunchSpec,
        args: &mut KernelArgs,
    ) -> Result<bool, Error> {
        let Some((slot, book)) = pf_slot(name) else {
            return Ok(false);
        };
        let (Some(w_ptr), Some(n), Some(k), Some(count), Some(bits)) = (
            args.ptr_at(1),
            args.u32_at(7),
            args.u32_at(8),
            args.u32_at(9),
            args.u32_at(10),
        ) else {
            return Ok(false);
        };
        if n == 0 || k == 0 || count == 0 || !n.is_multiple_of(TILE) || !k.is_multiple_of(TILE) {
            return Ok(false);
        }
        let key = CacheKey {
            w_ptr,
            n,
            k,
            count,
            bits,
            book: book as u8,
        };
        let capturing = raw.capturing();
        let (pf_fn, e4m3_ptr) = {
            let mut s = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let Some(fns) = s.resolve_fns(raw, module) else {
                return Ok(false);
            };
            let stamp = s.clock.wrapping_add(1);
            if let Some(entry) = s.entries.get_mut(&key) {
                match entry {
                    Some(buf) => {
                        buf.last_used = stamp;
                        buf.pinned |= capturing;
                        let ptr = buf.ptr;
                        s.clock = stamp;
                        (fns.pf[slot], ptr)
                    }
                    None => return Ok(false),
                }
            } else {
                let stream = s.prep_stream(raw)?;
                let flags = match s.pinned_flags(w_ptr) {
                    Some(f) => f,
                    None => {
                        let mut hdr = [0u8; 12];
                        raw.download_async(w_ptr, &mut hdr, stream)?;
                        raw.wait(stream)?;
                        u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]])
                    }
                };
                if (flags & TRELLIS_PAGED) != 0 {
                    s.entries.insert(key, None);
                    return Ok(false);
                }
                let need = (count as u64)
                    .saturating_mul(n as u64)
                    .saturating_mul(k as u64);
                let Some((free, total)) = raw.mem_info() else {
                    return Ok(false);
                };
                let res = reserve_bytes(total);
                if need.saturating_add(res) > total {
                    return Ok(false);
                }
                if !fits_budget(need, free, total) {
                    let deficit = need.saturating_add(res).saturating_sub(free);
                    let Some(victims) = lru_victims(&s.entries, deficit) else {
                        return Ok(false);
                    };
                    if s.prep_dirty && s.prep_stream != 0 {
                        raw.wait(s.prep_stream as Handle)?;
                        s.prep_dirty = false;
                    }
                    if !capturing {
                        raw.wait(spec.stream)?;
                    }
                    for vk in victims {
                        if let Some(Some(buf)) = s.entries.remove(&vk) {
                            raw.free(buf.ptr);
                        }
                    }
                }
                let Ok(need_usize) = usize::try_from(need) else {
                    return Ok(false);
                };
                let Ok(ptr) = raw.alloc(need_usize) else {
                    return Ok(false);
                };
                let mut dec_args = KernelArgs::new();
                dec_args
                    .device_ptr(w_ptr)
                    .device_ptr(ptr)
                    .u32(n)
                    .u32(k)
                    .u32(count)
                    .u32(bits);
                let decode = LaunchSpec {
                    grid: [n / TILE, count, 1],
                    block: [BLOCK, 1, 1],
                    shared_bytes: 0,
                    stream,
                };
                if let Err(e) = raw.launch(fns.decode[book], decode, &mut dec_args) {
                    raw.free(ptr);
                    return Err(e);
                }
                s.prep_dirty = true;
                s.clock = stamp;
                let raw_end = key.w_ptr.saturating_add(trellis_max_bytes(key));
                let w_end = s.owner_end(key.w_ptr).map_or(raw_end, |e| raw_end.min(e));
                s.entries.insert(
                    key,
                    Some(CachedBuf {
                        ptr,
                        w_end,
                        bytes: need,
                        last_used: stamp,
                        pinned: capturing,
                    }),
                );
                (fns.pf[slot], ptr)
            }
        };
        // Non-captured launches run immediately and must wait on prep.
        if !capturing {
            self.sync_prep(raw)?;
        }
        let prev = args.set_ptr_at(1, e4m3_ptr).expect("weight arg");
        let res = raw.launch(pf_fn, spec, args);
        args.set_ptr_at(1, prev);
        res?;
        Ok(true)
    }
}
