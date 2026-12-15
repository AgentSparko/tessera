//! Warp-parallel lossless rANS-32 codec for OCP MXINT8 weights.

mod device;

pub use device::{DecodeLaunchSpec, GemvLaunchSpec, PackedDeviceEcMxInt8, RansError, RansTileDesc};
use std::mem::size_of;

pub(crate) const MX_BLOCK: usize = 32;
pub(crate) const WARP_LANES: usize = 32;
pub(crate) const WARPS_PER_BLOCK: u32 = 4;
/// Exact 1D thread block width for `rans32_mxint8.cu`.
pub const BLOCK_THREADS: u32 = WARPS_PER_BLOCK * (WARP_LANES as u32);
/// Default rows decoded per warp stream tile.
pub const DEFAULT_ROWS_PER_TILE: usize = 8;

pub(crate) const RANS_L: u32 = 1 << 16;
pub(crate) const Q_PROB_BITS: u32 = 12;
/// LUT entry count for int8 code plane.
pub const Q_PROB_SCALE: u32 = 1 << Q_PROB_BITS;
pub(crate) const S_PROB_BITS: u32 = 10;
/// LUT entry count for E8M0 scale plane.
pub const S_PROB_SCALE: u32 = 1 << S_PROB_BITS;

/// Planar OCP MXINT8 matrix `[rows, cols]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MxInt8 {
    pub rows: usize,
    pub cols: usize,
    /// Signed int8 codes stored row-major `[rows, cols]`.
    pub q: Vec<i8>,
    /// E8M0 scales stored row-major `[rows, cols / 32]`.
    pub s: Vec<u8>,
}

/// Encodes f32 scale to OCP E8M0 matching `scalar.rs`.
#[inline]
pub fn e8m0_encode(x: f32) -> u8 {
    if x.is_nan() {
        return 0xFF;
    }
    let ax = x.abs();
    let bits = ax.to_bits();
    let exp = (bits >> 23) as i32;
    let man = bits & 0x7F_FFFF;
    let up = exp + i32::from(man != 0);
    up.clamp(0, 254) as u8
}

/// Decodes OCP E8M0 byte to f32 matching `scalar.rs`.
#[inline]
pub fn e8m0_decode(e: u8) -> f32 {
    let bits = match e {
        0 => 0x0040_0000,
        0xFF => 0x7fc0_0000,
        n => u32::from(n) << 23,
    };
    f32::from_bits(bits)
}

impl MxInt8 {
    /// Quantizes row-major f32 weights `[rows, cols]` into MXINT8.
    pub fn quantize(w: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w.len(), rows * cols, "weight shape mismatch");
        assert_eq!(cols % MX_BLOCK, 0, "cols must be a multiple of 32");
        let groups_per_row = cols / MX_BLOCK;
        let mut q = Vec::with_capacity(rows * cols);
        let mut s = Vec::with_capacity(rows * groups_per_row);
        for chunk in w.as_chunks::<MX_BLOCK>().0 {
            let amax = chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let e = e8m0_encode(amax / 127.0);
            s.push(e);
            let scale = e8m0_decode(e);
            let inv = if scale.is_finite() && scale > 0.0 {
                1.0 / scale
            } else {
                0.0
            };
            for &x in chunk {
                let scaled = x * inv;
                let code = if scaled.is_nan() {
                    0i8
                } else {
                    scaled.round_ties_even().clamp(-127.0, 127.0) as i8
                };
                q.push(code);
            }
        }
        Self { rows, cols, q, s }
    }

    /// Dequantizes MXINT8 weights back to f32.
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.rows * self.cols);
        for (chunk, &e) in self.q.as_chunks::<MX_BLOCK>().0.iter().zip(&self.s) {
            let scale = e8m0_decode(e);
            for &code in chunk {
                out.push(scale * (code as f32));
            }
        }
        out
    }

    /// Raw OCP MXINT8 wire size in bytes.
    pub fn raw_bytes(&self) -> usize {
        self.q.len() + self.s.len()
    }

    /// Serial column-order f32 GEMV reference `y = W x`.
    pub fn gemv_serial_ref(&self, x: &[f32], m: usize) -> Vec<f32> {
        assert_eq!(x.len(), m * self.cols);
        let groups_per_row = self.cols / MX_BLOCK;
        let mut y = vec![0.0f32; m * self.rows];
        for r in 0..self.rows {
            let mut acc = vec![0.0f32; m];
            for g in 0..groups_per_row {
                let scale = e8m0_decode(self.s[r * groups_per_row + g]);
                let q_base = r * self.cols + g * MX_BLOCK;
                for l in 0..MX_BLOCK {
                    let wv = scale * (self.q[q_base + l] as f32);
                    for (row_m, a) in acc.iter_mut().enumerate() {
                        *a += wv * x[row_m * self.cols + g * MX_BLOCK + l];
                    }
                }
            }
            for (row_m, &a) in acc.iter().enumerate() {
                y[row_m * self.rows + r] = a;
            }
        }
        y
    }

    /// CUDA-matching warp-FMA and butterfly-reduction GEMV oracle.
    pub fn gemv_warp_ref(&self, x: &[f32], m: usize) -> Vec<f32> {
        assert_eq!(x.len(), m * self.cols);
        let groups_per_row = self.cols / MX_BLOCK;
        let mut y = vec![0.0f32; m * self.rows];
        for r in 0..self.rows {
            let mut lanes = vec![[0.0f32; WARP_LANES]; m];
            for g in 0..groups_per_row {
                let scale = e8m0_decode(self.s[r * groups_per_row + g]);
                let q_base = r * self.cols + g * MX_BLOCK;
                for lane in 0..WARP_LANES {
                    let wv = scale * (self.q[q_base + lane] as f32);
                    let col = g * MX_BLOCK + lane;
                    for (row_m, lane_acc) in lanes.iter_mut().enumerate() {
                        lane_acc[lane] = wv.mul_add(x[row_m * self.cols + col], lane_acc[lane]);
                    }
                }
            }
            for (row_m, lane_acc) in lanes.iter_mut().enumerate() {
                y[row_m * self.rows + r] = warp_reduce_down(lane_acc);
            }
        }
        y
    }
}

/// Warp butterfly reduction matching `__shfl_down_sync`.
#[inline]
pub(crate) fn warp_reduce_down(lanes: &mut [f32; WARP_LANES]) -> f32 {
    let mut offset = 16usize;
    while offset > 0 {
        for lane in 0..offset {
            lanes[lane] += lanes[lane + offset];
        }
        offset >>= 1;
    }
    lanes[0]
}

/// Empirical Shannon entropy in bits per symbol.
pub fn shannon_entropy_bytes(data: &[u8]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let n = data.len() as f64;
    let mut h = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = (c as f64) / n;
            h -= p * p.log2();
        }
    }
    h
}

/// Quantizes byte histogram to exact sum `prob_scale`.
fn quantize_freqs(counts: &[u64; 256], prob_scale: u32) -> [u16; 256] {
    let total: u64 = counts.iter().sum();
    let mut freqs = [0u16; 256];
    if total == 0 {
        freqs[0] = prob_scale as u16;
        return freqs;
    }
    let active = counts.iter().filter(|&&c| c > 0).count() as u32;
    assert!(active <= prob_scale, "active symbols exceed prob_scale");

    let (scale_f, total_f) = (prob_scale as f64, total as f64);
    let mut sum = 0u32;
    let mut frac = [(0.0f64, 0usize); 256];
    for i in 0..256 {
        if counts[i] == 0 {
            continue;
        }
        let exact = (counts[i] as f64) * scale_f / total_f;
        let base = (exact.floor() as u32).max(1);
        freqs[i] = base as u16;
        sum += base;
        frac[i] = (exact - (base as f64), i);
    }

    if sum < prob_scale {
        let mut rem = (prob_scale - sum) as usize;
        let mut order: Vec<(f64, usize)> = (0..256)
            .filter(|&i| counts[i] > 0)
            .map(|i| frac[i])
            .collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut idx = 0usize;
        while rem > 0 {
            freqs[order[idx % order.len()].1] += 1;
            rem -= 1;
            idx += 1;
        }
    } else if sum > prob_scale {
        let mut excess = (sum - prob_scale) as usize;
        let mut order: Vec<(f64, usize)> = (0..256)
            .filter(|&i| freqs[i] > 1)
            .map(|i| (frac[i].0, i))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        while excess > 0 {
            let mut reduced = false;
            for &(_, sym) in &order {
                if excess == 0 {
                    break;
                }
                if freqs[sym] > 1 {
                    freqs[sym] -= 1;
                    excess -= 1;
                    reduced = true;
                }
            }
            assert!(reduced, "cannot reduce frequencies to prob_scale");
        }
    }
    assert_eq!(freqs.iter().map(|&f| f as u32).sum::<u32>(), prob_scale);
    freqs
}

fn build_cdfs(freqs: &[u16; 256]) -> [u16; 256] {
    let mut cdfs = [0u16; 256];
    let mut acc = 0u16;
    for i in 0..256 {
        cdfs[i] = acc;
        acc += freqs[i];
    }
    cdfs
}

fn build_packed_lut(freqs: &[u16; 256], prob_scale: usize) -> Vec<u32> {
    let mut lut = vec![0u32; prob_scale];
    let mut slot = 0usize;
    for (sym, &freq) in freqs.iter().enumerate() {
        let f = freq as usize;
        if f == 0 {
            continue;
        }
        let f_m1 = (f - 1) as u32;
        for bias in 0..f {
            lut[slot] = ((sym as u32) << 24) | (f_m1 << 12) | (bias as u32);
            slot += 1;
        }
    }
    assert_eq!(slot, prob_scale);
    lut
}

/// Host metadata for one warp-decoded row tile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RansTile {
    pub row_start: usize,
    pub row_count: usize,
    pub q_init: [u32; WARP_LANES],
    pub q_word_off: usize,
    pub q_word_len: usize,
    pub s_init: u32,
    pub s_word_off: usize,
    pub s_word_len: usize,
}

/// Lossless warp-interleaved rANS-32 encoded MXINT8 tensor.
#[derive(Clone, Debug)]
pub struct EcMxInt8 {
    pub rows: usize,
    pub cols: usize,
    pub rows_per_tile: usize,
    pub q_freqs: [u16; 256],
    pub s_freqs: [u16; 256],
    pub tiles: Vec<RansTile>,
    pub q_words: Vec<u16>,
    pub s_words: Vec<u16>,
}

fn encode_warp_rans(
    bytes: &[u8],
    freqs: &[u16; 256],
    cdfs: &[u16; 256],
    prob_bits: u32,
) -> ([u32; WARP_LANES], Vec<u16>) {
    assert_eq!(bytes.len() % WARP_LANES, 0);
    let steps = bytes.len() / WARP_LANES;
    let mut st = [RANS_L; WARP_LANES];
    let mut rev_words = Vec::new();
    let shift_base = (RANS_L as u64 >> prob_bits) << 16;

    for step in (0..steps).rev() {
        let base = step * WARP_LANES;
        for lane in (0..WARP_LANES).rev() {
            let sym = bytes[base + lane] as usize;
            let (f, c) = (freqs[sym] as u32, cdfs[sym] as u32);
            debug_assert!(f > 0);
            if (st[lane] as u64) >= shift_base * (f as u64) {
                rev_words.push((st[lane] & 0xFFFF) as u16);
                st[lane] >>= 16;
            }
            st[lane] = ((st[lane] / f) << prob_bits) + (st[lane] % f) + c;
        }
    }
    rev_words.reverse();
    (st, rev_words)
}

fn encode_scalar_rans(
    bytes: &[u8],
    freqs: &[u16; 256],
    cdfs: &[u16; 256],
    prob_bits: u32,
) -> (u32, Vec<u16>) {
    let mut st = RANS_L;
    let mut rev_words = Vec::new();
    let shift_base = (RANS_L as u64 >> prob_bits) << 16;

    for &b in bytes.iter().rev() {
        let sym = b as usize;
        let (f, c) = (freqs[sym] as u32, cdfs[sym] as u32);
        debug_assert!(f > 0);
        if (st as u64) >= shift_base * (f as u64) {
            rev_words.push((st & 0xFFFF) as u16);
            st >>= 16;
        }
        st = ((st / f) << prob_bits) + (st % f) + c;
    }
    rev_words.reverse();
    (st, rev_words)
}

impl EcMxInt8 {
    /// Compresses OCP MXINT8 tensor into warp-interleaved `EcMxInt8`.
    pub fn encode(src: &MxInt8, rows_per_tile: usize) -> Self {
        assert!(rows_per_tile > 0, "rows_per_tile must be > 0");
        assert!(src.rows > 0 && src.cols > 0 && src.cols.is_multiple_of(MX_BLOCK));
        assert_eq!(src.q.len(), src.rows * src.cols);
        assert_eq!(src.s.len(), src.rows * (src.cols / MX_BLOCK));

        let mut q_counts = [0u64; 256];
        for &qv in &src.q {
            q_counts[(qv as u8) as usize] += 1;
        }
        let mut s_counts = [0u64; 256];
        for &sv in &src.s {
            s_counts[sv as usize] += 1;
        }

        let q_freqs = quantize_freqs(&q_counts, Q_PROB_SCALE);
        let s_freqs = quantize_freqs(&s_counts, S_PROB_SCALE);
        let (q_cdfs, s_cdfs) = (build_cdfs(&q_freqs), build_cdfs(&s_freqs));

        let groups_per_row = src.cols / MX_BLOCK;
        let (mut tiles, mut q_words, mut s_words) = (Vec::new(), Vec::new(), Vec::new());

        let mut row_start = 0usize;
        while row_start < src.rows {
            let row_count = (src.rows - row_start).min(rows_per_tile);
            let q_slice_u8: Vec<u8> = src.q
                [row_start * src.cols..(row_start + row_count) * src.cols]
                .iter()
                .map(|&v| v as u8)
                .collect();
            let s_slice =
                &src.s[row_start * groups_per_row..(row_start + row_count) * groups_per_row];
            let (q_init, qw) = encode_warp_rans(&q_slice_u8, &q_freqs, &q_cdfs, Q_PROB_BITS);
            let (s_init, sw) = encode_scalar_rans(s_slice, &s_freqs, &s_cdfs, S_PROB_BITS);

            let (q_word_off, q_word_len) = (q_words.len(), qw.len());
            q_words.extend_from_slice(&qw);
            let (s_word_off, s_word_len) = (s_words.len(), sw.len());
            s_words.extend_from_slice(&sw);

            tiles.push(RansTile {
                row_start,
                row_count,
                q_init,
                q_word_off,
                q_word_len,
                s_init,
                s_word_off,
                s_word_len,
            });
            row_start += row_count;
        }

        Self {
            rows: src.rows,
            cols: src.cols,
            rows_per_tile,
            q_freqs,
            s_freqs,
            tiles,
            q_words,
            s_words,
        }
    }

    /// Packs into validated 160-byte-descriptor device layout.
    pub fn pack_device(&self) -> Result<PackedDeviceEcMxInt8, RansError> {
        let rows = u32::try_from(self.rows)
            .map_err(|_| RansError::InvalidDimensions("rows exceeds u32"))?;
        let cols = u32::try_from(self.cols)
            .map_err(|_| RansError::InvalidDimensions("cols exceeds u32"))?;
        let mut desc_tiles = Vec::with_capacity(self.tiles.len());
        for t in &self.tiles {
            desc_tiles.push(RansTileDesc {
                row_start: u32::try_from(t.row_start)
                    .map_err(|_| RansError::OffsetOverflow("row_start exceeds u32"))?,
                row_count: u32::try_from(t.row_count)
                    .map_err(|_| RansError::OffsetOverflow("row_count exceeds u32"))?,
                q_word_off: u32::try_from(t.q_word_off)
                    .map_err(|_| RansError::OffsetOverflow("q_word_off exceeds u32"))?,
                q_word_len: u32::try_from(t.q_word_len)
                    .map_err(|_| RansError::OffsetOverflow("q_word_len exceeds u32"))?,
                s_word_off: u32::try_from(t.s_word_off)
                    .map_err(|_| RansError::OffsetOverflow("s_word_off exceeds u32"))?,
                s_word_len: u32::try_from(t.s_word_len)
                    .map_err(|_| RansError::OffsetOverflow("s_word_len exceeds u32"))?,
                s_init: t.s_init,
                _pad: 0,
                q_init: t.q_init,
            });
        }
        let packed = PackedDeviceEcMxInt8 {
            rows,
            cols,
            q_lut: build_packed_lut(&self.q_freqs, Q_PROB_SCALE as usize),
            s_lut: build_packed_lut(&self.s_freqs, S_PROB_SCALE as usize),
            tiles: desc_tiles,
            q_words: self.q_words.clone(),
            s_words: self.s_words.clone(),
        };
        packed.validate_metadata()?;
        Ok(packed)
    }

    /// Compact serialized wire size in bytes.
    pub fn serialized_bytes(&self) -> usize {
        let header = 2 * 256 * 2 + 16;
        let tile_meta = self.tiles.len() * (7 * 4 + WARP_LANES * 4);
        let stream_bytes = (self.q_words.len() + self.s_words.len()) * 2;
        header + tile_meta + stream_bytes
    }

    /// GPU-resident footprint in bytes including 160B tile descriptors.
    pub fn device_bytes(&self) -> usize {
        let luts = ((Q_PROB_SCALE + S_PROB_SCALE) as usize) * size_of::<u32>();
        let tile_descs = self.tiles.len() * size_of::<RansTileDesc>();
        let stream_bytes = (self.q_words.len() + self.s_words.len()) * size_of::<u16>();
        luts + tile_descs + stream_bytes
    }

    /// Raw uncompressed MXINT8 size in bytes.
    pub fn raw_mxint8_bytes(&self) -> usize {
        let elems = self.rows * self.cols;
        elems + elems / MX_BLOCK
    }

    /// Compact serialized bits per weight.
    pub fn serialized_bits_per_elem(&self) -> f64 {
        (self.serialized_bytes() as f64) * 8.0 / ((self.rows * self.cols) as f64)
    }

    /// GPU-resident bits per weight including LUTs and descriptors.
    pub fn device_bits_per_elem(&self) -> f64 {
        (self.device_bytes() as f64) * 8.0 / ((self.rows * self.cols) as f64)
    }

    /// GPU-resident compression ratio vs raw MXINT8.
    pub fn device_compression_ratio(&self) -> f64 {
        (self.raw_mxint8_bytes() as f64) / (self.device_bytes() as f64)
    }

    /// Analytical peak-bandwidth projection from device byte ratio.
    pub fn projected_effective_gbs(&self, peak_gbs: f64) -> f64 {
        peak_gbs * self.device_compression_ratio()
    }

    /// Checked decode through the packed device layout.
    pub fn decode_checked(&self) -> Result<MxInt8, RansError> {
        self.pack_device()?.decode_checked()
    }

    /// Checked fused decode and warp-FMA GEMV matching CUDA.
    pub fn gemv_warp_checked(&self, x: &[f32], m: usize) -> Result<Vec<f32>, RansError> {
        self.pack_device()?.gemv_warp_checked(x, m)
    }
}

/// Maximum ULP distance between two f32 slices.
pub fn max_ulp_diff_f32(a: &[f32], b: &[f32]) -> u32 {
    assert_eq!(a.len(), b.len());
    let mut worst = 0u32;
    for (&x, &y) in a.iter().zip(b) {
        if x.to_bits() == y.to_bits() {
            continue;
        }
        if x.is_nan() || y.is_nan() {
            return u32::MAX;
        }
        let ordered = |v: f32| -> i64 {
            let bits = v.to_bits() as i32;
            if bits < 0 {
                (0x8000_0000u32 as i32).wrapping_sub(bits) as i64
            } else {
                bits as i64
            }
        };
        let d = (ordered(x) - ordered(y)).unsigned_abs();
        worst = worst.max(u32::try_from(d).unwrap_or(u32::MAX));
    }
    worst
}

/// Relative L2 difference between two f32 slices.
pub fn rel_l2_diff_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let d = (x as f64) - (y as f64);
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    num.sqrt() / den.sqrt().max(1e-12)
}

/// Maximum absolute difference between two f32 slices.
pub fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// Deterministic Xoshiro PRNG for synthetic weight benchmarks.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    pub fn next_f64(&mut self) -> f64 {
        let v = self.next_u64() >> 11;
        ((v as f64) + 0.5) / ((1u64 << 53) as f64)
    }

    /// Standard normal sample via Box-Muller transform.
    pub fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Laplace(0, 1) sample via inverse CDF.
    pub fn laplace(&mut self) -> f64 {
        let u = self.next_f64() - 0.5;
        let sgn = if u < 0.0 { -1.0 } else { 1.0 };
        -sgn * (1.0 - 2.0 * u.abs()).max(1e-12).ln()
    }

    /// Student-t sample with `nu` degrees of freedom.
    pub fn student_t(&mut self, nu: usize) -> f64 {
        let z = self.normal();
        let mut chi2 = 0.0f64;
        for _ in 0..nu {
            let g = self.normal();
            chi2 += g * g;
        }
        z / (chi2 / (nu as f64)).sqrt()
    }
}

/// Synthetic weight distribution family for benchmarking.
#[derive(Clone, Copy, Debug)]
pub enum WeightDist {
    Gaussian,
    StudentT6,
    StudentT4,
    Laplace,
    StudentT3,
}

impl WeightDist {
    pub fn name(self) -> &'static str {
        match self {
            Self::Gaussian => "Gaussian N(0,1)",
            Self::StudentT6 => "Student-t (nu=6)",
            Self::StudentT4 => "Student-t (nu=4)",
            Self::Laplace => "Laplace(0,1)",
            Self::StudentT3 => "Student-t (nu=3)",
        }
    }

    /// Generates `[rows, cols]` f32 weights with RMS scaling.
    pub fn sample(self, rows: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed);
        let scale = 0.02f64;
        let mut out = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            let v = match self {
                Self::Gaussian => rng.normal(),
                Self::StudentT6 => rng.student_t(6),
                Self::StudentT4 => rng.student_t(4),
                Self::Laplace => rng.laplace(),
                Self::StudentT3 => rng.student_t(3),
            };
            out.push((v * scale) as f32);
        }
        out
    }
}
