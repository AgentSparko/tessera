//! An allocation in one zone, behind whatever backend holds it.

use crate::layout::Layout;
use crate::view::{View, ViewMut};
use crate::{Error, mismatch};
use std::any::Any;
use tessera_graph::DType;

/// Memory of one zone, however the backend holds it.
pub trait Backing: Any {
    fn bytes(&self) -> usize;
    /// The bytes, when the host can address them.
    fn mapped(&self) -> Option<&[u8]>;
    fn mapped_mut(&mut self) -> Option<&mut [u8]>;
    /// True when host access orders after queued device work.
    fn queue_safe(&self) -> bool {
        self.mapped().is_none()
    }
    /// Host to device, `at` bytes in. Synchronous.
    fn upload(&mut self, at: usize, bytes: &[u8]) -> Result<(), Error>;
    /// Device to host, `at` bytes in. Synchronous.
    fn download(&self, at: usize, out: &mut [u8]) -> Result<(), Error>;
    /// Moves owned `f32` host storage out without copying, when available.
    fn take_f32(&mut self) -> Option<Vec<f32>> {
        None
    }
    fn as_any(&self) -> &dyn Any;
}

/// Backing storage for host memory, keeping 4-byte alignment.
enum Store {
    Words(Vec<u32>),
    Floats(Vec<f32>),
    Signed(Vec<i32>),
}

/// Host memory in words. Four-byte views stay aligned.
pub struct Host(Store);

impl Host {
    /// Zeroed and touched: a device copy into fresh pages crawls.
    #[allow(clippy::slow_vector_initialization)]
    pub fn new(bytes: usize) -> Self {
        let mut words = Vec::with_capacity(bytes.div_ceil(4));
        words.resize(bytes.div_ceil(4), 0);
        Self(Store::Words(words))
    }

    /// Copies `bytes` into aligned host words without pre-zeroing.
    pub(crate) fn from_bytes(bytes: &[u8]) -> Self {
        let words = bytes.len().div_ceil(4);
        let mut out: Vec<u32> = Vec::with_capacity(words);
        if words > 0 {
            // Trailing pad word is zeroed before setting length.
            unsafe {
                if !bytes.len().is_multiple_of(4) {
                    *out.as_mut_ptr().add(words - 1) = 0;
                }
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast(), bytes.len());
                out.set_len(words);
            }
        }
        Self(Store::Words(out))
    }

    pub(crate) fn from_u32(words: Vec<u32>) -> Self {
        Self(Store::Words(words))
    }

    pub(crate) fn from_f32(floats: Vec<f32>) -> Self {
        Self(Store::Floats(floats))
    }

    /// Zeroed and touched `f32` storage for zero-copy host readback.
    #[allow(clippy::slow_vector_initialization)]
    pub(crate) fn zeros_f32(count: usize) -> Self {
        let mut floats = Vec::with_capacity(count);
        floats.resize(count, 0.0);
        Self(Store::Floats(floats))
    }

    pub(crate) fn from_i32(signed: Vec<i32>) -> Self {
        Self(Store::Signed(signed))
    }
}

impl Backing for Host {
    fn bytes(&self) -> usize {
        4 * match &self.0 {
            Store::Words(v) => v.len(),
            Store::Floats(v) => v.len(),
            Store::Signed(v) => v.len(),
        }
    }

    fn mapped(&self) -> Option<&[u8]> {
        let (ptr, bytes) = match &self.0 {
            Store::Words(v) => (v.as_ptr().cast::<u8>(), size_of_val(v.as_slice())),
            Store::Floats(v) => (v.as_ptr().cast::<u8>(), size_of_val(v.as_slice())),
            Store::Signed(v) => (v.as_ptr().cast::<u8>(), size_of_val(v.as_slice())),
        };
        // Plain 4-byte numeric data, read as bytes in place.
        Some(unsafe { std::slice::from_raw_parts(ptr, bytes) })
    }

    fn mapped_mut(&mut self) -> Option<&mut [u8]> {
        let (ptr, bytes) = match &mut self.0 {
            Store::Words(v) => (v.as_mut_ptr().cast::<u8>(), size_of_val(v.as_slice())),
            Store::Floats(v) => (v.as_mut_ptr().cast::<u8>(), size_of_val(v.as_slice())),
            Store::Signed(v) => (v.as_mut_ptr().cast::<u8>(), size_of_val(v.as_slice())),
        };
        Some(unsafe { std::slice::from_raw_parts_mut(ptr, bytes) })
    }

    fn upload(&mut self, at: usize, bytes: &[u8]) -> Result<(), Error> {
        let all = self.mapped_mut().expect("host memory is mapped");
        let Some(span) = all.get_mut(at..at + bytes.len()) else {
            return mismatch("a write past the end of host memory");
        };
        span.copy_from_slice(bytes);
        Ok(())
    }

    fn download(&self, at: usize, out: &mut [u8]) -> Result<(), Error> {
        let all = self.mapped().expect("host memory is mapped");
        let Some(span) = all.get(at..at + out.len()) else {
            return mismatch("a read past the end of host memory");
        };
        out.copy_from_slice(span);
        Ok(())
    }

    fn take_f32(&mut self) -> Option<Vec<f32>> {
        match &mut self.0 {
            Store::Floats(v) => Some(std::mem::take(v)),
            _ => None,
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// An allocation and its zone.
pub struct Buffer {
    pub zone: u32,
    backing: Box<dyn Backing>,
}

impl Buffer {
    pub fn new(zone: u32, backing: impl Backing) -> Self {
        Self {
            zone,
            backing: Box::new(backing),
        }
    }

    /// Zeroed host memory.
    pub fn host(zone: u32, bytes: usize) -> Self {
        Self::new(zone, Host::new(bytes))
    }

    pub(crate) fn host_bytes(zone: u32, bytes: &[u8]) -> Self {
        Self::new(zone, Host::from_bytes(bytes))
    }

    pub(crate) fn host_u32(zone: u32, words: Vec<u32>) -> Self {
        Self::new(zone, Host::from_u32(words))
    }

    pub(crate) fn host_f32(zone: u32, floats: Vec<f32>) -> Self {
        Self::new(zone, Host::from_f32(floats))
    }

    pub(crate) fn host_zeros_f32(zone: u32, count: usize) -> Self {
        Self::new(zone, Host::zeros_f32(count))
    }

    pub(crate) fn into_f32(mut self) -> Result<Vec<f32>, Self> {
        match self.backing.take_f32() {
            Some(v) => Ok(v),
            None => Err(self),
        }
    }

    pub(crate) fn host_i32(zone: u32, signed: Vec<i32>) -> Self {
        Self::new(zone, Host::from_i32(signed))
    }

    pub fn bytes(&self) -> usize {
        self.backing.bytes()
    }

    pub fn backing(&self) -> &dyn Backing {
        &*self.backing
    }

    pub fn backing_mut(&mut self) -> &mut dyn Backing {
        &mut *self.backing
    }

    /// A contiguous window `at` bytes in, shaped as `shape`.
    pub fn view(&self, at: usize, dtype: DType, shape: Vec<usize>) -> View<'_> {
        let layout = Layout::contiguous(shape);
        View {
            buffer: self,
            at,
            dtype,
            layout,
        }
    }

    pub fn view_mut(&mut self, at: usize, dtype: DType, shape: Vec<usize>) -> ViewMut<'_> {
        let layout = Layout::contiguous(shape);
        ViewMut {
            buffer: self,
            at,
            dtype,
            layout,
        }
    }
}
