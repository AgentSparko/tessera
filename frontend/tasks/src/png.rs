//! PNG files without compression, for small pictures.

use crate::api::Image;

const MAX_BLOCK: usize = 65_535;
const ADLER_MOD: u32 = 65_521;
/// Max bytes before `u32` Adler-32 `b` could overflow.
const ADLER_NMAX: usize = 5_552;

const CRC_TABLES: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut b = 0;
        while b < 8 {
            c = if c & 1 == 1 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            b += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut k = 1;
    while k < 8 {
        let mut i = 0;
        while i < 256 {
            let prev = t[k - 1][i];
            t[k][i] = t[0][(prev & 0xff) as usize] ^ (prev >> 8);
            i += 1;
        }
        k += 1;
    }
    t
};

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc_aarch64(bytes: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32b, __crc32d};
    let mut c = !0u32;
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &w in chunks {
        c = __crc32d(c, u64::from_le_bytes(w));
    }
    for &b in rem {
        c = __crc32b(c, b);
    }
    !c
}

fn crc(bytes: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("crc") {
        // Guarded by runtime detection of the ARMv8 CRC feature.
        return unsafe { crc_aarch64(bytes) };
    }
    let mut c = !0u32;
    let (chunks, rem) = bytes.as_chunks::<8>();
    for &w in chunks {
        let lo = c ^ u32::from_le_bytes([w[0], w[1], w[2], w[3]]);
        let hi = u32::from_le_bytes([w[4], w[5], w[6], w[7]]);
        c = CRC_TABLES[7][(lo & 0xff) as usize]
            ^ CRC_TABLES[6][((lo >> 8) & 0xff) as usize]
            ^ CRC_TABLES[5][((lo >> 16) & 0xff) as usize]
            ^ CRC_TABLES[4][(lo >> 24) as usize]
            ^ CRC_TABLES[3][(hi & 0xff) as usize]
            ^ CRC_TABLES[2][((hi >> 8) & 0xff) as usize]
            ^ CRC_TABLES[1][((hi >> 16) & 0xff) as usize]
            ^ CRC_TABLES[0][(hi >> 24) as usize];
    }
    for &b in rem {
        c = CRC_TABLES[0][((c ^ u32::from(b)) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

struct Adler32 {
    a: u32,
    b: u32,
    rem: usize,
}

impl Adler32 {
    fn new() -> Self {
        Self {
            a: 1,
            b: 0,
            rem: ADLER_NMAX,
        }
    }

    fn update(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            let take = bytes.len().min(self.rem);
            let (head, tail) = bytes.split_at(take);
            let (chunks, rem) = head.as_chunks::<16>();
            let (mut a, mut b) = (self.a, self.b);
            for c in chunks {
                let mut sum = 0u32;
                let mut weighted = 0u32;
                for (i, &x) in c.iter().enumerate() {
                    let v = u32::from(x);
                    sum += v;
                    weighted += v * (16 - i as u32);
                }
                b += a * 16 + weighted;
                a += sum;
            }
            for &x in rem {
                a += u32::from(x);
                b += a;
            }
            (self.a, self.b) = (a, b);
            self.rem -= take;
            if self.rem == 0 {
                self.a %= ADLER_MOD;
                self.b %= ADLER_MOD;
                self.rem = ADLER_NMAX;
            }
            bytes = tail;
        }
    }

    fn finish(self) -> u32 {
        ((self.b % ADLER_MOD) << 16) | (self.a % ADLER_MOD)
    }
}

fn write_chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(&kind);
    out.extend_from_slice(data);
    let check = crc(&out[start..]);
    out.extend_from_slice(&check.to_be_bytes());
}

fn open_block(out: &mut Vec<u8>, remaining: &mut usize) -> usize {
    let len = (*remaining).min(MAX_BLOCK);
    *remaining -= len;
    out.push(u8::from(*remaining == 0));
    let len16 = len as u16;
    out.extend_from_slice(&len16.to_le_bytes());
    out.extend_from_slice(&(!len16).to_le_bytes());
    len
}

/// An 8-bit RGBA PNG of `image`.
pub fn encode(image: &Image) -> Vec<u8> {
    let stride = image.width * 4;
    let rows = if stride == 0 {
        0
    } else {
        image.rgba.len().div_ceil(stride)
    };
    let raw_len = image.rgba.len() + rows;
    let blocks = raw_len.div_ceil(MAX_BLOCK);
    let zlib_len = 2 + raw_len + blocks * 5 + 4;
    let total = 8 + (12 + 13) + (12 + zlib_len) + 12;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut head = [0u8; 13];
    head[..4].copy_from_slice(&(image.width as u32).to_be_bytes());
    head[4..8].copy_from_slice(&(image.height as u32).to_be_bytes());
    head[8..13].copy_from_slice(&[8, 6, 0, 0, 0]);
    write_chunk(&mut out, *b"IHDR", &head);

    out.extend_from_slice(&(zlib_len as u32).to_be_bytes());
    let idat_start = out.len();
    out.extend_from_slice(b"IDAT");
    out.extend_from_slice(&[0x78, 0x01]);
    let mut adler = Adler32::new();
    let mut remaining = raw_len;
    let mut block_left = 0usize;
    if stride > 0 {
        for row in image.rgba.chunks(stride) {
            if block_left == 0 {
                block_left = open_block(&mut out, &mut remaining);
            }
            out.push(0);
            adler.update(&[0]);
            block_left -= 1;
            let mut slice = row;
            while !slice.is_empty() {
                if block_left == 0 {
                    block_left = open_block(&mut out, &mut remaining);
                }
                let take = slice.len().min(block_left);
                let (head, tail) = slice.split_at(take);
                out.extend_from_slice(head);
                adler.update(head);
                block_left -= take;
                slice = tail;
            }
        }
    }
    out.extend_from_slice(&adler.finish().to_be_bytes());
    let check = crc(&out[idat_start..]);
    out.extend_from_slice(&check.to_be_bytes());

    write_chunk(&mut out, *b"IEND", &[]);
    out
}
