//! Little-endian words, written and read in the same order.

/// Bytes that words append to.
#[derive(Clone, Debug, Default)]
pub struct Writer(pub Vec<u8>);

/// Words from the front of `bytes`. None past the end.
#[derive(Clone, Copy, Debug)]
pub struct Reader<'a>(pub &'a [u8]);

/// A writer and reader method per type, single and counted.
macro_rules! words {
    ($($one:ident $many:ident),*) => {
        impl Writer {
            $(
                pub fn $one(&mut self, value: $one) -> &mut Self {
                    self.0.extend_from_slice(&value.to_le_bytes());
                    self
                }

                /// The count, then each value.
                pub fn $many(&mut self, values: &[$one]) -> &mut Self {
                    let bytes = std::mem::size_of_val(values);
                    self.0.reserve(4 + bytes);
                    self.0.extend_from_slice(&(values.len() as u32).to_le_bytes());
                    #[cfg(target_endian = "little")]
                    // Plain numeric words in native little-endian order.
                    self.0.extend_from_slice(unsafe {
                        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), bytes)
                    });
                    #[cfg(not(target_endian = "little"))]
                    for &v in values {
                        self.0.extend_from_slice(&v.to_le_bytes());
                    }
                    self
                }
            )*
        }

        impl Reader<'_> {
            $(
                pub fn $one(&mut self) -> Option<$one> {
                    let (head, rest) = self.0.split_first_chunk()?;
                    self.0 = rest;
                    Some($one::from_le_bytes(*head))
                }

                pub fn $many(&mut self) -> Option<Vec<$one>> {
                    let count = self.u32()? as usize;
                    let bytes = self.take(count.checked_mul(std::mem::size_of::<$one>())?)?;
                    let (chunks, _) = bytes.as_chunks::<{ std::mem::size_of::<$one>() }>();
                    Some(chunks.iter().map(|c| $one::from_le_bytes(*c)).collect())
                }
            )*
        }
    };
}

words!(u32 u32s, u64 u64s, f64 f64s);

impl Writer {
    /// Bytes as they are, with no length.
    pub fn raw(&mut self, bytes: &[u8]) -> &mut Self {
        self.0.extend_from_slice(bytes);
        self
    }

    /// The length, then the bytes.
    pub fn bytes(&mut self, bytes: &[u8]) -> &mut Self {
        self.0.reserve(4 + bytes.len());
        self.u32(bytes.len() as u32).raw(bytes)
    }
}

impl<'a> Reader<'a> {
    /// The next `n` bytes.
    pub fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }

    /// Bytes `Writer::bytes` wrote.
    pub fn bytes(&mut self) -> Option<&'a [u8]> {
        let n = self.u32()?;
        self.take(n as usize)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
