//! Warp-parallel lossless rANS-32 codec for OCP MXINT8 weights.

/// Elements per OCP MXINT8 block.
const MX_BLOCK: usize = 32;
/// CUDA warp width matching MXINT8 group size.
const WARP_LANES: usize = 32;
/// Default rows decoded per warp stream tile.
pub const DEFAULT_ROWS_PER_TILE: usize = 8;

/// rANS lower state bound for 16-bit renormalization.
const RANS_L: u32 = 1 << 16;
/// Frequency precision bits for int8 code plane.
const Q_PROB_BITS: u32 = 12;
/// Frequency sum for int8 code plane.
const Q_PROB_SCALE: u32 = 1 << Q_PROB_BITS;
/// Frequency precision bits for E8M0 scale plane.
const S_PROB_BITS: u32 = 10;
/// Frequency sum for E8M0 scale plane.
const S_PROB_SCALE: u32 = 1 << S_PROB_BITS;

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

/// Encodes an f32 scale to OCP E8M0 power of two.
#[inline]
fn e8m0_encode(x: f32) -> u8 {
    if x.is_nan() {
        return 0xFF;
    }
    let ax = x.abs();
    if ax == 0.0 {
        return 0;
    }
    let bits = ax.to_bits();
    let exp = (bits >> 23) as i32;
    let man = bits & 0x7F_FFFF;
    let up = exp + i32::from(man != 0);
    up.clamp(0, 254) as u8
}

/// Decodes an OCP E8M0 byte to its f32 scale.
#[inline]
fn e8m0_decode(e: u8) -> f32 {
    f32::from_bits((e as u32) << 23)
}

impl MxInt8 {
    /// Quantizes row-major f32 weights `[rows, cols]` into OCP MXINT8.
    pub fn quantize(w: &[f32], rows: usize, cols: usize) -> Self {
        assert_eq!(w.len(), rows * cols, "weight shape mismatch");
        assert_eq!(cols % MX_BLOCK, 0, "cols must be a multiple of 32");
        let groups_per_row = cols / MX_BLOCK;
        let mut q = Vec::with_capacity(rows * cols);
        let mut s = Vec::with_capacity(rows * groups_per_row);
        for chunk in w.as_chunks::<MX_BLOCK>().0 {
            let amax = chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let raw_scale = amax / 127.0;
            let e = e8m0_encode(raw_scale);
            s.push(e);
            let scale = e8m0_decode(e);
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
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

    /// Reference f32 GEMV `y = W x` for `[M, cols]` activations.
    pub fn gemv_ref(&self, x: &[f32], m: usize) -> Vec<f32> {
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
                    for row_m in 0..m {
                        acc[row_m] += wv * x[row_m * self.cols + g * MX_BLOCK + l];
                    }
                }
            }
            for row_m in 0..m {
                y[row_m * self.rows + r] = acc[row_m];
            }
        }
        y
    }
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

/// Quantizes byte histogram to exact sum `prob_scale` with nonzero support.
fn quantize_freqs(counts: &[u64; 256], prob_scale: u32) -> [u16; 256] {
    let total: u64 = counts.iter().sum();
    let mut freqs = [0u16; 256];
    if total == 0 {
        freqs[0] = prob_scale as u16;
        return freqs;
    }

    let mut active = 0u32;
    for &c in counts {
        if c > 0 {
            active += 1;
        }
    }
    assert!(
        active <= prob_scale,
        "active symbols {active} exceed prob_scale {prob_scale}"
    );

    let scale_f = prob_scale as f64;
    let total_f = total as f64;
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
            let sym = order[idx % order.len()].1;
            freqs[sym] += 1;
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

    let check: u32 = freqs.iter().map(|&f| f as u32).sum();
    assert_eq!(check, prob_scale);
    freqs
}

/// Builds cumulative frequency table `[0..256]` from quantized frequencies.
fn build_cdfs(freqs: &[u16; 256]) -> [u16; 256] {
    let mut cdfs = [0u16; 256];
    let mut acc = 0u16;
    for i in 0..256 {
        cdfs[i] = acc;
        acc += freqs[i];
    }
    cdfs
}

/// Builds packed 32-bit LUT `(sym << 24) | ((freq - 1) << 12) | bias`.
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

/// Metadata for one warp-decoded row tile.
#[derive(Clone, Debug)]
pub struct RansTile {
    pub row_start: usize,
    pub row_count: usize,
    /// Initial 32-lane rANS states for Q codes.
    pub q_init: [u32; WARP_LANES],
    /// Word offset into `q_words` for this tile.
    pub q_word_off: usize,
    /// Word count in `q_words` for this tile.
    pub q_word_len: usize,
    /// Initial 1-lane rANS state for E8M0 scales.
    pub s_init: u32,
    /// Word offset into `s_words` for this tile.
    pub s_word_off: usize,
    /// Word count in `s_words` for this tile.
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

/// Encodes `steps * 32` bytes into a warp-interleaved rANS-32 stream.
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
        // Descending lane order yields ascending lane order after reverse.
        for lane in (0..WARP_LANES).rev() {
            let sym = bytes[base + lane] as usize;
            let f = freqs[sym] as u32;
            let c = cdfs[sym] as u32;
            debug_assert!(f > 0);
            let x_max = shift_base * (f as u64);
            if (st[lane] as u64) >= x_max {
                rev_words.push((st[lane] & 0xFFFF) as u16);
                st[lane] >>= 16;
            }
            st[lane] = ((st[lane] / f) << prob_bits) + (st[lane] % f) + c;
        }
    }
    rev_words.reverse();
    (st, rev_words)
}

/// Encodes a byte slice into a 1-lane rANS stream.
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
        let f = freqs[sym] as u32;
        let c = cdfs[sym] as u32;
        debug_assert!(f > 0);
        let x_max = shift_base * (f as u64);
        if (st as u64) >= x_max {
            rev_words.push((st & 0xFFFF) as u16);
            st >>= 16;
        }
        st = ((st / f) << prob_bits) + (st % f) + c;
    }
    rev_words.reverse();
    (st, rev_words)
}

impl EcMxInt8 {
    /// Compresses an OCP MXINT8 tensor into warp-interleaved `EcMxInt8`.
    pub fn encode(src: &MxInt8, rows_per_tile: usize) -> Self {
        assert!(rows_per_tile > 0);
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
        let q_cdfs = build_cdfs(&q_freqs);
        let s_cdfs = build_cdfs(&s_freqs);

        let groups_per_row = src.cols / MX_BLOCK;
        let mut tiles = Vec::new();
        let mut q_words = Vec::new();
        let mut s_words = Vec::new();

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

            let q_word_off = q_words.len();
            let q_word_len = qw.len();
            q_words.extend_from_slice(&qw);

            let s_word_off = s_words.len();
            let s_word_len = sw.len();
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

    /// Exact serialized wire footprint in bytes including all metadata.
    pub fn total_bytes(&self) -> usize {
        // Header: two 256-entry u16 frequency tables plus dims.
        let header = 2 * 256 * 2 + 16;
        // Per tile: Q states, S state, and word offsets.
        let tile_meta = self.tiles.len() * (WARP_LANES * 4 + 4 + 8);
        let stream_bytes = (self.q_words.len() + self.s_words.len()) * 2;
        header + tile_meta + stream_bytes
    }

    /// Raw uncompressed MXINT8 wire size in bytes.
    pub fn raw_mxint8_bytes(&self) -> usize {
        let elems = self.rows * self.cols;
        elems + elems / MX_BLOCK
    }

    /// Achieved compressed bits per weight including all headers.
    pub fn bits_per_elem(&self) -> f64 {
        (self.total_bytes() as f64) * 8.0 / ((self.rows * self.cols) as f64)
    }

    /// Compression ratio relative to raw OCP MXINT8 (`8.25 b/elem`).
    pub fn compression_ratio(&self) -> f64 {
        (self.raw_mxint8_bytes() as f64) / (self.total_bytes() as f64)
    }

    /// Effective decompressed GB/s on a bus of `peak_gbs` GB/s.
    pub fn effective_gbs(&self, peak_gbs: f64) -> f64 {
        peak_gbs * self.compression_ratio()
    }

    /// Decodes back to bit-exact `MxInt8` using warp-ballot simulation.
    pub fn decode(&self) -> MxInt8 {
        let q_lut = build_packed_lut(&self.q_freqs, Q_PROB_SCALE as usize);
        let s_lut = build_packed_lut(&self.s_freqs, S_PROB_SCALE as usize);
        let groups_per_row = self.cols / MX_BLOCK;
        let q_mask = Q_PROB_SCALE - 1;
        let s_mask = S_PROB_SCALE - 1;

        let mut q = vec![0i8; self.rows * self.cols];
        let mut s = vec![0u8; self.rows * groups_per_row];

        for tile in &self.tiles {
            let mut st_q = tile.q_init;
            let mut ptr_q = tile.q_word_off;
            let mut st_s = tile.s_init;
            let mut ptr_s = tile.s_word_off;

            for r_off in 0..tile.row_count {
                let r = tile.row_start + r_off;
                for g in 0..groups_per_row {
                    // Lane 0 decodes E8M0 scale and broadcasts to warp.
                    let s_entry = s_lut[(st_s & s_mask) as usize];
                    let s_sym = (s_entry >> 24) as u8;
                    let s_freq = ((s_entry >> 12) & 0xFFF) + 1;
                    let s_bias = s_entry & 0xFFF;
                    st_s = s_freq * (st_s >> S_PROB_BITS) + s_bias;
                    if st_s < RANS_L {
                        st_s = (st_s << 16) | (self.s_words[ptr_s] as u32);
                        ptr_s += 1;
                    }
                    s[r * groups_per_row + g] = s_sym;

                    // All 32 warp lanes decode one MXINT8 group in lockstep.
                    let q_base = r * self.cols + g * MX_BLOCK;
                    let mut ballot = 0u32;
                    for lane in 0..WARP_LANES {
                        let entry = q_lut[(st_q[lane] & q_mask) as usize];
                        let sym = (entry >> 24) as u8 as i8;
                        let freq = ((entry >> 12) & 0xFFF) + 1;
                        let bias = entry & 0xFFF;
                        st_q[lane] = freq * (st_q[lane] >> Q_PROB_BITS) + bias;
                        q[q_base + lane] = sym;
                        if st_q[lane] < RANS_L {
                            ballot |= 1u32 << lane;
                        }
                    }
                    for (lane, st_lane) in st_q.iter_mut().enumerate() {
                        if (ballot & (1u32 << lane)) != 0 {
                            let rank = (ballot & ((1u32 << lane) - 1)).count_ones() as usize;
                            *st_lane = (*st_lane << 16) | (self.q_words[ptr_q + rank] as u32);
                        }
                    }
                    ptr_q += ballot.count_ones() as usize;
                }
            }

            debug_assert_eq!(ptr_q, tile.q_word_off + tile.q_word_len);
            debug_assert_eq!(ptr_s, tile.s_word_off + tile.s_word_len);
            debug_assert_eq!(st_q, [RANS_L; WARP_LANES]);
            debug_assert_eq!(st_s, RANS_L);
        }

        MxInt8 {
            rows: self.rows,
            cols: self.cols,
            q,
            s,
        }
    }

    /// Fused on-the-fly rANS-32 decode and f32 GEMV (`y = W x`).
    pub fn gemv_f32(&self, x: &[f32], m: usize) -> Vec<f32> {
        assert_eq!(x.len(), m * self.cols);
        let q_lut = build_packed_lut(&self.q_freqs, Q_PROB_SCALE as usize);
        let s_lut = build_packed_lut(&self.s_freqs, S_PROB_SCALE as usize);
        let groups_per_row = self.cols / MX_BLOCK;
        let q_mask = Q_PROB_SCALE - 1;
        let s_mask = S_PROB_SCALE - 1;
        let mut y = vec![0.0f32; m * self.rows];

        for tile in &self.tiles {
            let mut st_q = tile.q_init;
            let mut ptr_q = tile.q_word_off;
            let mut st_s = tile.s_init;
            let mut ptr_s = tile.s_word_off;

            for r_off in 0..tile.row_count {
                let r = tile.row_start + r_off;
                let mut acc = vec![0.0f32; m];
                for g in 0..groups_per_row {
                    let s_entry = s_lut[(st_s & s_mask) as usize];
                    let scale = e8m0_decode((s_entry >> 24) as u8);
                    let s_freq = ((s_entry >> 12) & 0xFFF) + 1;
                    let s_bias = s_entry & 0xFFF;
                    st_s = s_freq * (st_s >> S_PROB_BITS) + s_bias;
                    if st_s < RANS_L {
                        st_s = (st_s << 16) | (self.s_words[ptr_s] as u32);
                        ptr_s += 1;
                    }

                    let mut ballot = 0u32;
                    for lane in 0..WARP_LANES {
                        let entry = q_lut[(st_q[lane] & q_mask) as usize];
                        let qv = (entry >> 24) as u8 as i8;
                        let freq = ((entry >> 12) & 0xFFF) + 1;
                        let bias = entry & 0xFFF;
                        st_q[lane] = freq * (st_q[lane] >> Q_PROB_BITS) + bias;
                        if st_q[lane] < RANS_L {
                            ballot |= 1u32 << lane;
                        }
                        let wv = scale * (qv as f32);
                        let col = g * MX_BLOCK + lane;
                        for row_m in 0..m {
                            acc[row_m] += wv * x[row_m * self.cols + col];
                        }
                    }
                    for (lane, st_lane) in st_q.iter_mut().enumerate() {
                        if (ballot & (1u32 << lane)) != 0 {
                            let rank = (ballot & ((1u32 << lane) - 1)).count_ones() as usize;
                            *st_lane = (*st_lane << 16) | (self.q_words[ptr_q + rank] as u32);
                        }
                    }
                    ptr_q += ballot.count_ones() as usize;
                }
                for row_m in 0..m {
                    y[row_m * self.rows + r] = acc[row_m];
                }
            }
        }
        y
    }
}

/// Deterministic Xoshiro-style PRNG for reproducible synthetic weight benchmarks.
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

    /// Student-t sample with integer degrees of freedom `nu`.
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

    /// Generates `[rows, cols]` f32 weights with realistic RMS scaling.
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
