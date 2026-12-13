//! An owned host value: a shape over packed bytes.

use crate::buffer::Buffer;
use crate::layout::Layout;
use crate::view::{View, ViewMut};
use crate::{Error, mismatch};
use std::fmt;
use tessera_graph::DType;

/// Row-major and contiguous, on the host.
pub struct Tensor {
    pub shape: Vec<usize>,
    dtype: DType,
    /// Elements held, whether or not the shape agrees.
    count: usize,
    layout: Layout,
    buffer: Buffer,
}

/// Branchless chunked range check for float-to-integer casts.
fn fits_range(src: &[f32], lo: f32, hi: f32, lo_inclusive: bool) -> bool {
    for chunk in src.chunks(64) {
        let mut ok = true;
        for &x in chunk {
            let low = if lo_inclusive { x >= lo } else { x > lo };
            ok &= low & (x < hi);
        }
        if !ok {
            return false;
        }
    }
    true
}

impl Tensor {
    fn wrap(shape: Vec<usize>, dtype: DType, count: usize, buffer: Buffer) -> Self {
        let layout = Layout::contiguous(shape.clone());
        Self {
            shape,
            dtype,
            count,
            layout,
            buffer,
        }
    }

    /// `bytes` as `dtype` elements, filling `shape`.
    pub fn from_bytes(shape: Vec<usize>, dtype: DType, bytes: &[u8]) -> Self {
        let count = bytes.len() / dtype.bytes();
        Self::wrap(shape, dtype, count, Buffer::host_bytes(0, bytes))
    }

    /// Zeroed host memory for `bytes` of `dtype`, under `shape`.
    fn blank(shape: Vec<usize>, dtype: DType, bytes: usize) -> Self {
        let count = bytes / dtype.bytes();
        let buf = match dtype {
            DType::F32 => Buffer::host_zeros_f32(0, count),
            _ => Buffer::host(0, bytes),
        };
        Self::wrap(shape, dtype, count, buf)
    }

    pub fn f32(shape: Vec<usize>, v: Vec<f32>) -> Self {
        let count = v.len();
        Self::wrap(shape, DType::F32, count, Buffer::host_f32(0, v))
    }

    pub fn u32(shape: Vec<usize>, v: Vec<u32>) -> Self {
        let count = v.len();
        Self::wrap(shape, DType::U32, count, Buffer::host_u32(0, v))
    }

    pub fn i32(shape: Vec<usize>, v: Vec<i32>) -> Self {
        let count = v.len();
        Self::wrap(shape, DType::I32, count, Buffer::host_i32(0, v))
    }

    pub fn zeros(shape: Vec<usize>, dtype: DType) -> Self {
        let bytes = dtype.bytes() * shape.iter().product::<usize>();
        Self::blank(shape, dtype, bytes)
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether the shape accounts for every element.
    pub fn filled(&self) -> bool {
        self.layout.len() == self.count
    }

    pub fn view(&self) -> View<'_> {
        View {
            buffer: &self.buffer,
            at: 0,
            dtype: self.dtype,
            layout: self.layout.clone(),
        }
    }

    pub fn view_mut(&mut self) -> ViewMut<'_> {
        ViewMut {
            buffer: &mut self.buffer,
            at: 0,
            dtype: self.dtype,
            layout: self.layout.clone(),
        }
    }

    pub fn bytes(&self) -> &[u8] {
        let span = self.dtype.bytes() * self.count;
        &self.buffer.backing().mapped().expect("host memory")[..span]
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        let span = self.dtype.bytes() * self.count;
        &mut self.buffer.backing_mut().mapped_mut().expect("host memory")[..span]
    }

    pub fn floats(&self) -> Result<&[f32], Error> {
        self.view().as_f32()
    }

    /// Unwraps an `f32` tensor into its vector without copying.
    pub fn into_f32(self) -> Result<Vec<f32>, Error> {
        if self.dtype != DType::F32 {
            return mismatch(format_args!("want F32, got {:?}", self.dtype));
        }
        match self.buffer.into_f32() {
            Ok(mut v) if v.len() >= self.count => {
                v.truncate(self.count);
                Ok(v)
            }
            Ok(v) => Ok(v),
            Err(buffer) => {
                let fallback = Self {
                    shape: self.shape,
                    dtype: self.dtype,
                    count: self.count,
                    layout: self.layout,
                    buffer,
                };
                Ok(fallback.floats()?.to_vec())
            }
        }
    }

    /// Indices as usize, from either integer type.
    pub fn indices(&self) -> Result<Vec<usize>, Error> {
        self.view().indices()
    }

    /// Size of the last axis, and how many such rows.
    pub fn rows(&self) -> (usize, usize) {
        let width = self.shape.last().copied().unwrap_or(1);
        let count = self.len() / width.max(1);
        (count, width)
    }

    /// The same bytes under another shape.
    pub fn reshaped(&self, shape: Vec<usize>) -> Self {
        Self::from_bytes(shape, self.dtype, self.bytes())
    }

    /// Elements by index, keeping the element type.
    pub fn pick(&self, shape: Vec<usize>, at: impl Iterator<Item = usize>) -> Self {
        let (all, size) = (self.bytes(), self.dtype.bytes());
        let cap = shape.iter().product::<usize>();
        if size == 4 {
            let src = all.as_chunks::<4>().0;
            let mut out = Vec::with_capacity(cap);
            for i in at {
                out.push(u32::from_ne_bytes(src[i]));
            }
            let count = out.len();
            return Self::wrap(shape, self.dtype, count, Buffer::host_u32(0, out));
        }
        let mut out = Vec::with_capacity(size * cap);
        for i in at {
            out.extend_from_slice(&all[i * size..(i + 1) * size]);
        }
        Self::from_bytes(shape, self.dtype, &out)
    }

    pub fn cast(&self, to: DType) -> Result<Self, Error> {
        let shape = self.shape.clone();
        match (self.dtype, to) {
            (DType::F32, DType::F32) => Ok(Self::f32(shape, self.floats()?.to_vec())),
            (DType::I32, DType::I32) => Ok(Self::i32(shape, self.view().as_i32()?.to_vec())),
            (DType::U32, DType::U32) => Ok(Self::u32(shape, self.view().as_u32()?.to_vec())),
            (DType::I32, DType::F32) => {
                let out = self.view().as_i32()?.iter().map(|&x| x as f32).collect();
                Ok(Self::f32(shape, out))
            }
            (DType::U32, DType::F32) => {
                let out = self.view().as_u32()?.iter().map(|&x| x as f32).collect();
                Ok(Self::f32(shape, out))
            }
            (DType::F32, DType::I32) => {
                let src = self.floats()?;
                let (lo, hi) = (-2_147_483_648.0f32, 2_147_483_648.0f32);
                if !fits_range(src, lo, hi, true) {
                    let bad = src.iter().copied().find(|&x| !(x >= lo && x < hi)).unwrap();
                    return mismatch(format_args!("{} does not fit {to:?}", f64::from(bad)));
                }
                let out = src.iter().map(|&x| x as i32).collect();
                Ok(Self::i32(shape, out))
            }
            (DType::F32, DType::U32) => {
                let src = self.floats()?;
                let (lo, hi) = (-1.0f32, 4_294_967_296.0f32);
                if !fits_range(src, lo, hi, false) {
                    let bad = src.iter().copied().find(|&x| !(x > lo && x < hi)).unwrap();
                    return mismatch(format_args!("{} does not fit {to:?}", f64::from(bad)));
                }
                let out = src.iter().map(|&x| x as u32).collect();
                Ok(Self::u32(shape, out))
            }
            (DType::U32, DType::I32) => {
                let src = self.view().as_u32()?;
                if let Some(&bad) = src.iter().find(|&&x| x > i32::MAX as u32) {
                    return mismatch(format_args!("{} does not fit {to:?}", f64::from(bad)));
                }
                let out = src.iter().map(|&x| x as i32).collect();
                Ok(Self::i32(shape, out))
            }
            (DType::I32, DType::U32) => {
                let src = self.view().as_i32()?;
                if let Some(&bad) = src.iter().find(|&&x| x < 0) {
                    return mismatch(format_args!("{} does not fit {to:?}", f64::from(bad)));
                }
                let out = src.iter().map(|&x| x as u32).collect();
                Ok(Self::u32(shape, out))
            }
            (from @ (DType::F32 | DType::I32 | DType::U32), other) => {
                let _ = from;
                mismatch(format_args!("cast to {other:?}"))
            }
            (other, _) => mismatch(format_args!("cast from {other:?}")),
        }
    }
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        Self::from_bytes(self.shape.clone(), self.dtype, self.bytes())
    }
}

impl PartialEq for Tensor {
    fn eq(&self, other: &Self) -> bool {
        self.shape == other.shape && self.dtype == other.dtype && self.bytes() == other.bytes()
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tensor {:?} {:?} ", self.dtype, self.shape)?;
        match self.dtype {
            DType::F32 => write!(f, "{:?}", self.floats().unwrap_or(&[])),
            DType::U32 | DType::I32 => write!(f, "{:?}", self.indices().unwrap_or_default()),
            _ => write!(f, "{} bytes", self.bytes().len()),
        }
    }
}
