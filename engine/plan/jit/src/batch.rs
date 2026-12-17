//! Stateless compiled-plan replay over shared weights and private scratch.

use crate::{Arg, Buf, Ctx, Entry};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use tessera_codegen::Precision;

const INLINE: usize = 32;
const SPREAD: f64 = 65536.0;

/// Workers with room for a body's lane arrays.
pub fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .stack_size(32 << 20)
            .build()
            .expect("a thread pool")
    })
}

fn dispatch_plan(groups: usize, work: f64, cores: usize) -> (usize, usize) {
    let workers = if work >= SPREAD && groups > 1 {
        cores.min(groups).max(1)
    } else {
        1
    };
    let grain = if workers <= 1 {
        groups
    } else {
        (groups / (workers * 4)).max(1)
    };
    (workers, grain)
}

struct Shared(Ctx);
impl Shared {
    fn get(&self) -> &Ctx {
        &self.0
    }
}
// SAFETY: every field points at memory that outlives the launch.
unsafe impl Sync for Shared {}

/// Runs `entry` over `0..groups`.
/// # Safety
/// Entry must match `ctx` layout.
pub unsafe fn run_groups(entry: Entry, ctx: Ctx, groups: usize, work: f64) {
    if groups == 0 {
        return;
    }
    let shared = Shared(ctx);
    let p = pool();
    if p.current_thread_index().is_some() {
        // SAFETY: caller guarantees entry matches ctx.
        unsafe { entry(shared.get(), 0, groups) };
        return;
    }
    let (workers, grain) = dispatch_plan(groups, work, p.current_num_threads());
    if workers <= 1 {
        // SAFETY: caller guarantees entry matches ctx.
        unsafe { entry(shared.get(), 0, groups) };
        return;
    }
    let next = AtomicUsize::new(0);
    let steal = || loop {
        let lo = next.fetch_add(grain, Ordering::Relaxed);
        if lo >= groups {
            break;
        }
        let hi = (lo + grain).min(groups);
        // SAFETY: caller guarantees entry matches ctx.
        unsafe { entry(shared.get(), lo, hi) };
    };
    p.scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|_| steal());
        }
    });
}

struct Weights<'a>(&'a [(*const u8, usize)]);
impl Weights<'_> {
    fn get(&self) -> &[(*const u8, usize)] {
        self.0
    }
}
// SAFETY: weight slices stay read-only across workers.
unsafe impl Sync for Weights<'_> {}

/// Buffer backing for one slice in a stateless batch plan.
#[derive(Clone, Copy)]
pub enum BatchSrc {
    Weight(usize),
    Scratch(usize),
}

/// One pre-resolved launch in a stateless batch plan.
pub struct BatchLaunch {
    pub slices: Vec<(BatchSrc, usize, usize)>,
    pub args: Vec<Arg>,
    pub groups: usize,
    pub threads: usize,
}

/// One compiled step in a stateless batch plan.
pub struct BatchStep {
    pub entry: Entry,
    pub lanes: usize,
    pub launches: Vec<BatchLaunch>,
}

/// Pre-resolved stateless plan ready for thread-private replay.
pub struct BatchPlan {
    pub scratch: Vec<usize>,
    pub inputs: Vec<(usize, usize, usize)>,
    pub outputs: Vec<(usize, usize, usize)>,
    pub steps: Vec<BatchStep>,
}

/// Runs `plan`.
unsafe fn exec_plan(
    plan: &BatchPlan,
    ins: &[&[u8]],
    weights: &[(*const u8, usize)],
    bank: &mut Vec<Vec<u64>>,
    prec: &Precision,
) -> Vec<Vec<u8>> {
    if bank.len() < plan.scratch.len() {
        bank.resize_with(plan.scratch.len(), Vec::new);
    }
    for (buf, &bytes) in bank.iter_mut().zip(&plan.scratch) {
        let words = bytes.div_ceil(8);
        if buf.len() < words {
            buf.resize(words, 0);
        }
    }
    for (&(idx, off, len), src) in plan.inputs.iter().zip(ins) {
        // SAFETY: `bank[idx]` is sized for `off + len` and thread-private.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(bank[idx].as_mut_ptr().cast::<u8>(), bank[idx].len() * 8)
        };
        dst[off..off + len].copy_from_slice(src);
    }
    let mut stack = [const {
        Buf {
            ptr: std::ptr::null_mut(),
            len: 0,
        }
    }; INLINE];
    let mut heap = Vec::new();
    for step in &plan.steps {
        for launch in &step.launches {
            let mut mk = |&(src, off, len): &(BatchSrc, usize, usize)| match src {
                // SAFETY: caller validated read-only weight and private scratch bounds.
                BatchSrc::Weight(a) => Buf {
                    ptr: unsafe { weights[a].0.add(off) }.cast_mut(),
                    len,
                },
                BatchSrc::Scratch(i) => Buf {
                    ptr: unsafe { bank[i].as_mut_ptr().cast::<u8>().add(off) },
                    len,
                },
            };
            let ptr = if launch.slices.len() <= INLINE {
                for (d, s) in stack.iter_mut().zip(&launch.slices) {
                    *d = mk(s);
                }
                stack.as_ptr()
            } else {
                heap.clear();
                heap.extend(launch.slices.iter().map(mk));
                heap.as_ptr()
            };
            let ctx = Ctx {
                bufs: ptr,
                args: launch.args.as_ptr(),
                threads: launch.threads,
                lanes: step.lanes,
                precision: prec,
            };
            // SAFETY: entry matches step args and scratch is thread-private.
            unsafe { (step.entry)(&ctx, 0, launch.groups) };
        }
    }
    plan.outputs
        .iter()
        .map(|&(idx, off, len)| {
            // SAFETY: `bank[idx]` is sized for `off + len`.
            let s = unsafe {
                std::slice::from_raw_parts(bank[idx].as_ptr().cast::<u8>(), bank[idx].len() * 8)
            };
            s[off..off + len].to_vec()
        })
        .collect()
}

/// Runs `jobs` across `pool()`.
/// # Safety
/// Valid pointers and matching args.
pub unsafe fn exec_many(
    plans: &[BatchPlan],
    jobs: &[(usize, Vec<&[u8]>)],
    weights: &[(*const u8, usize)],
    banks: &mut Vec<Vec<Vec<u64>>>,
    prec: &Precision,
) -> Vec<Vec<Vec<u8>>> {
    let p = pool();
    let workers = p.current_num_threads().min(jobs.len());
    if banks.len() < workers {
        banks.resize_with(workers, Vec::new);
    }
    let ws = Weights(weights);
    let (next, n) = (AtomicUsize::new(0), jobs.len());
    let res: Vec<Mutex<Option<Vec<Vec<u8>>>>> = (0..n).map(|_| Mutex::new(None)).collect();
    p.scope(|scope| {
        for bank in &mut banks[..workers] {
            scope.spawn(|_| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let (pi, ref ins) = jobs[i];
                    // SAFETY: caller validated pointers and bank is thread-private.
                    let out = unsafe { exec_plan(&plans[pi], ins, ws.get(), bank, prec) };
                    *res[i].lock().unwrap() = Some(out);
                }
            });
        }
    });
    res.into_iter()
        .map(|c| c.into_inner().unwrap().expect("job ran"))
        .collect()
}
