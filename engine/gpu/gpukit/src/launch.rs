//! Kernel arguments and launch helpers shared by CUDA and ROCm.

use crate::Error;
use crate::backend::Backend;
use std::ffi::{CStr, c_void};
use tessera_platform::limits::GRID_DOWN;
use tessera_registry_core::{ScatteredSlice, gather};

/// A raw driver handle.
pub type Handle = *mut c_void;

/// Grid, block, shared memory, and stream for one launch.
#[derive(Clone, Copy)]
pub struct LaunchSpec {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_bytes: u32,
    pub stream: Handle,
}

/// The runtime calls an interposer may make.
pub trait Raw {
    fn alloc(&self, size: usize) -> Result<u64, Error>;
    fn free(&self, ptr: u64);
    fn stream(&self) -> Result<Handle, Error>;
    fn destroy_stream(&self, stream: Handle);
    fn wait(&self, stream: Handle) -> Result<(), Error>;
    fn download_async(&self, ptr: u64, out: &mut [u8], stream: Handle) -> Result<(), Error>;
    /// Free and total device bytes.
    fn mem_info(&self) -> Option<(u64, u64)>;
    /// Whether this thread captures a graph now.
    fn capturing(&self) -> bool;
    fn function(&self, module: Handle, name: &CStr) -> Result<Handle, Error>;
    fn launch(&self, kernel: Handle, spec: LaunchSpec, args: &mut KernelArgs) -> Result<(), Error>;
}

/// Watches device memory and may launch in place of kernels.
pub trait Interposer: Send + Sync {
    fn on_alloc(&self, ptr: u64, size: usize);
    fn on_free(&self, raw: &dyn Raw, ptr: u64);
    fn on_pin(&self, host: u64, dev: u64, size: usize);
    fn on_unpin(&self, raw: &dyn Raw, host: u64);
    fn on_write(&self, raw: &dyn Raw, ptr: u64, size: usize);
    /// Runs before a graph replays.
    fn before_replay(&self, raw: &dyn Raw) -> Result<(), Error>;
    /// Runs after the modules unload.
    fn close(&self, raw: &dyn Raw);
    /// Launches in place of `name` from `module`, or returns false.
    fn launch(
        &self,
        raw: &dyn Raw,
        kernel: (&str, Handle),
        spec: LaunchSpec,
        args: &mut KernelArgs,
    ) -> Result<bool, Error>;
}

/// An interposer one crate links in for one backend.
pub struct Interposed {
    pub backend: Backend,
    pub make: fn() -> Box<dyn Interposer>,
}

gather! {
    /// Every interposer linked into this binary.
    #[gather]
    pub static INTERPOSERS: ScatteredSlice<Interposed>;
}

/// The interposer linked for `backend`. Panics when two are linked.
pub fn interposer(backend: Backend) -> Option<Box<dyn Interposer>> {
    let mut found = INTERPOSERS.iter().filter(|i| i.backend == backend);
    let first = found.next()?;
    assert!(
        found.next().is_none(),
        "two interposers linked for {backend:?}"
    );
    Some((first.make)())
}

fn div_up(value: usize, group: usize) -> usize {
    value.div_ceil(group)
}

/// Threads per block for the 1D helpers, as on Metal.
pub const THREADS_PER_BLOCK: u32 = 256;

/// A device context that can enqueue a kernel.
pub trait Launch {
    type Kernel;

    /// Enqueue a launch without waiting for it to finish.
    fn launch(
        &self,
        kernel: &Self::Kernel,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_bytes: u32,
        args: &mut KernelArgs,
    ) -> Result<(), Error>;

    /// Enqueues a launch on a stream of its own.
    fn launch_apart(
        &self,
        _kernel: &Self::Kernel,
        _grid: (u32, u32, u32),
        _block: (u32, u32, u32),
        _args: &mut KernelArgs,
    ) -> Result<Box<dyn Apart>, Error> {
        Err(Error::Gpu("this device has no separate streams"))
    }
}

/// A launch on its own stream.
pub trait Apart: Send {
    /// Waits for the launch to end.
    fn wait(&self) -> Result<(), Error>;
}

/// Typed kernel arguments in aligned slots.
#[derive(Default)]
pub struct KernelArgs {
    args: Vec<Arg>,
}

enum Arg {
    /// A device address.
    Pointer(u64),
    /// `len` bytes of a value, in 8-byte-aligned storage.
    Value { words: Box<[u64]>, len: usize },
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl Arg {
    fn as_mut_ptr(&mut self) -> *mut std::ffi::c_void {
        match self {
            Arg::Pointer(v) => std::ptr::from_mut(v).cast(),
            Arg::Value { words, .. } => words.as_mut_ptr().cast(),
        }
    }
}

/// One argument, as a backend binds it.
pub enum Bound<'a> {
    Pointer(u64),
    Bytes(&'a [u8]),
}

impl KernelArgs {
    pub fn new() -> Self {
        Self::default()
    }

    fn word(&mut self, word: u64, len: usize) -> &mut Self {
        let words = vec![word].into_boxed_slice();
        self.args.push(Arg::Value { words, len });
        self
    }

    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.word(v as u64, 4)
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub fn f32(&mut self, v: f32) -> &mut Self {
        self.word(v.to_bits() as u64, 4)
    }

    pub fn u64(&mut self, v: u64) -> &mut Self {
        self.word(v, 8)
    }

    /// Bind a device pointer (a kernel T* argument).
    pub fn device_ptr(&mut self, p: u64) -> &mut Self {
        self.args.push(Arg::Pointer(p));
        self
    }

    /// Bind a small value needing at most 8-byte alignment.
    pub fn bytes(&mut self, bytes: &[u8]) -> &mut Self {
        let mut words = vec![0u64; div_up(bytes.len(), 8)].into_boxed_slice();
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                words.as_mut_ptr().cast::<u8>(),
                bytes.len(),
            );
        }
        let len = bytes.len();
        self.args.push(Arg::Value { words, len });
        self
    }

    // Call only on a complete list, so slots stay put.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn pointers(&mut self) -> Vec<*mut std::ffi::c_void> {
        self.args.iter_mut().map(Arg::as_mut_ptr).collect()
    }

    pub fn ptr_at(&self, index: usize) -> Option<u64> {
        match self.args.get(index) {
            Some(Arg::Pointer(p)) => Some(*p),
            _ => None,
        }
    }

    pub fn u32_at(&self, index: usize) -> Option<u32> {
        match self.args.get(index) {
            Some(Arg::Value { words, len }) if *len == 4 => Some(words[0] as u32),
            _ => None,
        }
    }

    pub fn set_ptr_at(&mut self, index: usize, ptr: u64) -> Option<u64> {
        match self.args.get_mut(index) {
            Some(Arg::Pointer(slot)) => Some(std::mem::replace(slot, ptr)),
            _ => None,
        }
    }

    /// Each argument in order, for binding by index.
    pub fn bound(&self) -> impl Iterator<Item = Bound<'_>> {
        self.args.iter().map(|a| match a {
            Arg::Pointer(p) => Bound::Pointer(*p),
            Arg::Value { words, len } => {
                // The words are plain data, read as bytes in place.
                let at = words.as_ptr().cast::<u8>();
                Bound::Bytes(unsafe { std::slice::from_raw_parts(at, *len) })
            }
        })
    }
}

/// 1D grid, one thread per element (256-thread blocks).
pub fn launch_1d<C: Launch>(
    ctx: &C,
    kernel: &C::Kernel,
    count: usize,
    args: &mut KernelArgs,
) -> Result<(), Error> {
    let block = THREADS_PER_BLOCK.min(count.max(1) as u32);
    let grid = div_up(count, block as usize) as u32;
    ctx.launch(kernel, (grid, 1, 1), (block, 1, 1), 0, args)
}

/// 2D grid of blocks. Put the large axis on x.
pub fn launch_grid<C: Launch>(
    ctx: &C,
    kernel: &C::Kernel,
    width: usize,
    height: usize,
    block_width: u32,
    shared_bytes: u32,
    args: &mut KernelArgs,
) -> Result<(), Error> {
    assert!(
        height <= GRID_DOWN,
        "launch_grid height {height} exceeds the gridDim.y limit of {GRID_DOWN}"
    );
    ctx.launch(
        kernel,
        (width as u32, height as u32, 1),
        (block_width, 1, 1),
        shared_bytes,
        args,
    )
}
