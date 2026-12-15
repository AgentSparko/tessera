//! Device-layout descriptors, launch contract validation, and checked rANS-32 execution.

use crate::{
    e8m0_decode, warp_reduce_down, MxInt8, BLOCK_THREADS, MX_BLOCK, Q_PROB_BITS, Q_PROB_SCALE,
    RANS_L, S_PROB_BITS, S_PROB_SCALE, WARPS_PER_BLOCK, WARP_LANES,
};
use std::fmt;
use std::mem::{align_of, offset_of, size_of};

/// Validation and launch errors for packed rANS-32 tensors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RansError {
    InvalidDimensions(&'static str),
    EmptyTiles,
    NullPointer(&'static str),
    UnalignedPointer(&'static str),
    BufferTooSmall(&'static str),
    OffsetOverflow(&'static str),
    InvalidTilePartition(&'static str),
    InvalidInitialState(&'static str),
    InvalidStreamSpan(&'static str),
    StreamUnderflow(&'static str),
    TrailingStreamWords(&'static str),
    CorruptFinalState(&'static str),
    InvalidLutSize(&'static str),
    InvalidLut(&'static str),
    InvalidState(&'static str),
    AliasedBuffers(&'static str),
    AllocationFailed(&'static str),
    InvalidBlockDim,
    InvalidGridDim,
    UnsupportedM(usize),
}

impl fmt::Display for RansError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RansError {}

/// Device tile descriptor matching `ling32_rans::RansTileDesc` in CUDA.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RansTileDesc {
    pub row_start: u32,
    pub row_count: u32,
    pub q_word_off: u32,
    pub q_word_len: u32,
    pub s_word_off: u32,
    pub s_word_len: u32,
    pub s_init: u32,
    pub _pad: u32,
    pub q_init: [u32; WARP_LANES],
}

const _: () = {
    assert!(size_of::<RansTileDesc>() == 160);
    assert!(align_of::<RansTileDesc>() == 16);
    assert!(offset_of!(RansTileDesc, row_start) == 0);
    assert!(offset_of!(RansTileDesc, row_count) == 4);
    assert!(offset_of!(RansTileDesc, q_word_off) == 8);
    assert!(offset_of!(RansTileDesc, q_word_len) == 12);
    assert!(offset_of!(RansTileDesc, s_word_off) == 16);
    assert!(offset_of!(RansTileDesc, s_word_len) == 20);
    assert!(offset_of!(RansTileDesc, s_init) == 24);
    assert!(offset_of!(RansTileDesc, q_init) == 32);
};

/// Host-side launch specification for `rans32_decode_mxint8_kernel`.
#[derive(Clone, Copy, Debug)]
pub struct DecodeLaunchSpec {
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub q_lut_ptr: usize,
    pub q_lut_bytes: u64,
    pub s_lut_ptr: usize,
    pub s_lut_bytes: u64,
    pub tiles_ptr: usize,
    pub tiles_bytes: u64,
    pub q_words_ptr: usize,
    pub q_words_bytes: u64,
    pub s_words_ptr: usize,
    pub s_words_bytes: u64,
    pub out_q_ptr: usize,
    pub out_q_bytes: u64,
    pub out_s_ptr: usize,
    pub out_s_bytes: u64,
}

/// Host-side launch specification for `rans32_mxint8_gemv_m{1,3,4}_f32`.
#[derive(Clone, Copy, Debug)]
pub struct GemvLaunchSpec {
    pub grid_dim: [u32; 3],
    pub block_dim: [u32; 3],
    pub m_rows: usize,
    pub q_lut_ptr: usize,
    pub q_lut_bytes: u64,
    pub s_lut_ptr: usize,
    pub s_lut_bytes: u64,
    pub tiles_ptr: usize,
    pub tiles_bytes: u64,
    pub q_words_ptr: usize,
    pub q_words_bytes: u64,
    pub s_words_ptr: usize,
    pub s_words_bytes: u64,
    pub x_ptr: usize,
    pub x_bytes: u64,
    pub y_ptr: usize,
    pub y_bytes: u64,
}

/// Host-to-device packed rANS-32 representation ready for CUDA upload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedDeviceEcMxInt8 {
    pub rows: u32,
    pub cols: u32,
    pub q_lut: Vec<u32>,
    pub s_lut: Vec<u32>,
    pub tiles: Vec<RansTileDesc>,
    pub q_words: Vec<u16>,
    pub s_words: Vec<u16>,
}

fn check_ptr(ptr: usize, align: usize, name: &'static str) -> Result<(), RansError> {
    if ptr == 0 {
        return Err(RansError::NullPointer(name));
    }
    if !ptr.is_multiple_of(align) {
        return Err(RansError::UnalignedPointer(name));
    }
    Ok(())
}

fn check_disjoint(
    a_ptr: usize,
    a_bytes: u64,
    b_ptr: usize,
    b_bytes: u64,
    label: &'static str,
) -> Result<(), RansError> {
    if a_bytes == 0 || b_bytes == 0 {
        return Ok(());
    }
    let a0 = a_ptr as u64;
    let b0 = b_ptr as u64;
    let a1 = a0
        .checked_add(a_bytes)
        .ok_or(RansError::OffsetOverflow("buffer address range overflow"))?;
    let b1 = b0
        .checked_add(b_bytes)
        .ok_or(RansError::OffsetOverflow("buffer address range overflow"))?;
    if a1 <= b0 || b1 <= a0 {
        Ok(())
    } else {
        Err(RansError::AliasedBuffers(label))
    }
}

fn validate_lut(lut: &[u32], prob_scale: u32) -> Result<(), RansError> {
    let mut sym_freq = [0u16; 256];
    let mut sym_seen = [0u16; 256];
    for &entry in lut {
        let sym = (entry >> 24) as usize;
        let freq = ((entry >> 12) & 0xFFF) + 1;
        let bias = entry & 0xFFF;
        if freq > prob_scale || bias >= freq {
            return Err(RansError::InvalidLut("LUT freq or bias out of range"));
        }
        if sym_freq[sym] == 0 {
            sym_freq[sym] = freq as u16;
        } else if sym_freq[sym] != freq as u16 {
            return Err(RansError::InvalidLut("non-uniform symbol frequency"));
        }
        if bias != u32::from(sym_seen[sym]) {
            return Err(RansError::InvalidLut("non-contiguous symbol bias"));
        }
        sym_seen[sym] += 1;
    }
    let mut total = 0u32;
    for sym in 0..256 {
        if sym_seen[sym] != sym_freq[sym] {
            return Err(RansError::InvalidLut("incomplete symbol frequency"));
        }
        total += u32::from(sym_freq[sym]);
    }
    if total != prob_scale {
        return Err(RansError::InvalidLut("LUT total frequency mismatch"));
    }
    Ok(())
}

#[inline]
fn step_rans(state: u32, entry: u32, prob_bits: u32) -> Result<u32, RansError> {
    let freq = u64::from(((entry >> 12) & 0xFFF) + 1);
    let bias = u64::from(entry & 0xFFF);
    let next = freq * u64::from(state >> prob_bits) + bias;
    u32::try_from(next).map_err(|_| RansError::InvalidState("rANS state overflow"))
}

fn try_alloc_zeroed<T: Copy>(len: usize, zero: T, name: &'static str) -> Result<Vec<T>, RansError> {
    let _bytes = len
        .checked_mul(size_of::<T>())
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or(RansError::OffsetOverflow(name))?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| RansError::AllocationFailed(name))?;
    buf.resize(len, zero);
    Ok(buf)
}

impl PackedDeviceEcMxInt8 {
    /// Exact GPU-resident byte footprint including LUTs and 160B descriptors.
    pub fn device_bytes(&self) -> usize {
        self.q_lut.len() * size_of::<u32>()
            + self.s_lut.len() * size_of::<u32>()
            + self.tiles.len() * size_of::<RansTileDesc>()
            + (self.q_words.len() + self.s_words.len()) * size_of::<u16>()
    }

    /// Required grid dimension `[ceil(num_tiles / 4), 1, 1]`.
    pub fn grid_dim(&self) -> [u32; 3] {
        [(self.tiles.len() as u32).div_ceil(WARPS_PER_BLOCK), 1, 1]
    }

    /// Validates dimensions, LUT lengths, tile partition, and stream spans.
    pub fn validate_metadata(&self) -> Result<(), RansError> {
        if self.rows == 0 || self.cols == 0 || !(self.cols as usize).is_multiple_of(MX_BLOCK) {
            return Err(RansError::InvalidDimensions(
                "rows and cols must be > 0 and cols divisible by 32",
            ));
        }
        let rows = usize::try_from(self.rows)
            .map_err(|_| RansError::OffsetOverflow("rows exceeds usize"))?;
        let cols = usize::try_from(self.cols)
            .map_err(|_| RansError::OffsetOverflow("cols exceeds usize"))?;
        let elems = rows
            .checked_mul(cols)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(RansError::OffsetOverflow("rows * cols exceeds isize::MAX"))?;
        let _ = elems;
        if self.q_lut.len() != Q_PROB_SCALE as usize {
            return Err(RansError::InvalidLutSize("q_lut must have 4096 entries"));
        }
        if self.s_lut.len() != S_PROB_SCALE as usize {
            return Err(RansError::InvalidLutSize("s_lut must have 1024 entries"));
        }
        validate_lut(&self.q_lut, Q_PROB_SCALE)?;
        validate_lut(&self.s_lut, S_PROB_SCALE)?;
        if self.tiles.is_empty() {
            return Err(RansError::EmptyTiles);
        }
        let num_tiles = u32::try_from(self.tiles.len()).map_err(|_| RansError::InvalidGridDim)?;
        if num_tiles.div_ceil(WARPS_PER_BLOCK) > 0x7FFF_FFFF {
            return Err(RansError::InvalidGridDim);
        }
        let q_len = u32::try_from(self.q_words.len())
            .map_err(|_| RansError::OffsetOverflow("q_words len exceeds u32"))?;
        let s_len = u32::try_from(self.s_words.len())
            .map_err(|_| RansError::OffsetOverflow("s_words len exceeds u32"))?;

        let mut expected_row = 0u32;
        for td in &self.tiles {
            if td.row_start != expected_row || td.row_count == 0 {
                return Err(RansError::InvalidTilePartition(
                    "tiles must be contiguous with row_count > 0",
                ));
            }
            expected_row = expected_row
                .checked_add(td.row_count)
                .filter(|&r| r <= self.rows)
                .ok_or(RansError::InvalidTilePartition("tile exceeds rows"))?;
            let q_end = td
                .q_word_off
                .checked_add(td.q_word_len)
                .ok_or(RansError::OffsetOverflow("q_word span overflow"))?;
            if q_end > q_len {
                return Err(RansError::InvalidStreamSpan("q_word span exceeds q_words"));
            }
            let s_end = td
                .s_word_off
                .checked_add(td.s_word_len)
                .ok_or(RansError::OffsetOverflow("s_word span overflow"))?;
            if s_end > s_len {
                return Err(RansError::InvalidStreamSpan("s_word span exceeds s_words"));
            }
            if td.s_init < RANS_L || td.q_init.iter().any(|&st| st < RANS_L) {
                return Err(RansError::InvalidInitialState("initial rANS state < L"));
            }
        }
        if expected_row != self.rows {
            return Err(RansError::InvalidTilePartition(
                "tiles do not cover all rows",
            ));
        }
        Ok(())
    }

    fn validate_common_launch(
        &self,
        grid_dim: [u32; 3],
        block_dim: [u32; 3],
        ptrs: [(usize, usize, &'static str); 3],
        q_words_ptr: usize,
        s_words_ptr: usize,
        extents: [(u64, u64, &'static str); 5],
    ) -> Result<(), RansError> {
        self.validate_metadata()?;
        if block_dim != [BLOCK_THREADS, 1, 1] {
            return Err(RansError::InvalidBlockDim);
        }
        if grid_dim != self.grid_dim() {
            return Err(RansError::InvalidGridDim);
        }
        for (ptr, align, name) in ptrs {
            check_ptr(ptr, align, name)?;
        }
        if !self.q_words.is_empty() {
            check_ptr(q_words_ptr, align_of::<u16>(), "q_words")?;
        } else if q_words_ptr != 0 && !q_words_ptr.is_multiple_of(align_of::<u16>()) {
            return Err(RansError::UnalignedPointer("q_words"));
        }
        if !self.s_words.is_empty() {
            check_ptr(s_words_ptr, align_of::<u16>(), "s_words")?;
        } else if s_words_ptr != 0 && !s_words_ptr.is_multiple_of(align_of::<u16>()) {
            return Err(RansError::UnalignedPointer("s_words"));
        }
        for (have, need, name) in extents {
            if have < need {
                return Err(RansError::BufferTooSmall(name));
            }
        }
        Ok(())
    }

    /// Validates pointers, alignments, dims, and buffer extents for decode.
    pub fn validate_decode_launch(&self, spec: &DecodeLaunchSpec) -> Result<(), RansError> {
        let need_q_lut = (Q_PROB_SCALE as u64) * (size_of::<u32>() as u64);
        let need_s_lut = (S_PROB_SCALE as u64) * (size_of::<u32>() as u64);
        let need_tiles = (self.tiles.len() as u64)
            .checked_mul(size_of::<RansTileDesc>() as u64)
            .ok_or(RansError::OffsetOverflow("tiles byte extent overflow"))?;
        let need_qw = (self.q_words.len() as u64) * (size_of::<u16>() as u64);
        let need_sw = (self.s_words.len() as u64) * (size_of::<u16>() as u64);
        self.validate_common_launch(
            spec.grid_dim,
            spec.block_dim,
            [
                (spec.q_lut_ptr, align_of::<u32>(), "q_lut"),
                (spec.s_lut_ptr, align_of::<u32>(), "s_lut"),
                (spec.tiles_ptr, align_of::<RansTileDesc>(), "tiles"),
            ],
            spec.q_words_ptr,
            spec.s_words_ptr,
            [
                (spec.q_lut_bytes, need_q_lut, "q_lut"),
                (spec.s_lut_bytes, need_s_lut, "s_lut"),
                (spec.tiles_bytes, need_tiles, "tiles"),
                (spec.q_words_bytes, need_qw, "q_words"),
                (spec.s_words_bytes, need_sw, "s_words"),
            ],
        )?;
        check_ptr(spec.out_q_ptr, 1, "out_q")?;
        check_ptr(spec.out_s_ptr, 1, "out_s")?;
        let need_out_q = (self.rows as u64)
            .checked_mul(self.cols as u64)
            .ok_or(RansError::OffsetOverflow("out_q extent overflow"))?;
        let need_out_s = (self.rows as u64)
            .checked_mul((self.cols as u64) / (MX_BLOCK as u64))
            .ok_or(RansError::OffsetOverflow("out_s extent overflow"))?;
        if spec.out_q_bytes < need_out_q {
            return Err(RansError::BufferTooSmall("out_q"));
        }
        if spec.out_s_bytes < need_out_s {
            return Err(RansError::BufferTooSmall("out_s"));
        }
        check_disjoint(
            spec.out_q_ptr,
            need_out_q,
            spec.out_s_ptr,
            need_out_s,
            "out_q overlaps out_s",
        )?;
        let ro = [
            (spec.q_lut_ptr, need_q_lut, "q_lut"),
            (spec.s_lut_ptr, need_s_lut, "s_lut"),
            (spec.tiles_ptr, need_tiles, "tiles"),
            (spec.q_words_ptr, need_qw, "q_words"),
            (spec.s_words_ptr, need_sw, "s_words"),
        ];
        for (ptr, len, name) in ro {
            check_disjoint(spec.out_q_ptr, need_out_q, ptr, len, name)?;
            check_disjoint(spec.out_s_ptr, need_out_s, ptr, len, name)?;
        }
        Ok(())
    }

    /// Validates pointers, alignments, dims, and buffer extents for GEMV.
    pub fn validate_gemv_launch(&self, spec: &GemvLaunchSpec) -> Result<(), RansError> {
        if !matches!(spec.m_rows, 1 | 3 | 4) {
            return Err(RansError::UnsupportedM(spec.m_rows));
        }
        let need_q_lut = (Q_PROB_SCALE as u64) * (size_of::<u32>() as u64);
        let need_s_lut = (S_PROB_SCALE as u64) * (size_of::<u32>() as u64);
        let need_tiles = (self.tiles.len() as u64)
            .checked_mul(size_of::<RansTileDesc>() as u64)
            .ok_or(RansError::OffsetOverflow("tiles byte extent overflow"))?;
        let need_qw = (self.q_words.len() as u64) * (size_of::<u16>() as u64);
        let need_sw = (self.s_words.len() as u64) * (size_of::<u16>() as u64);
        self.validate_common_launch(
            spec.grid_dim,
            spec.block_dim,
            [
                (spec.q_lut_ptr, align_of::<u32>(), "q_lut"),
                (spec.s_lut_ptr, align_of::<u32>(), "s_lut"),
                (spec.tiles_ptr, align_of::<RansTileDesc>(), "tiles"),
            ],
            spec.q_words_ptr,
            spec.s_words_ptr,
            [
                (spec.q_lut_bytes, need_q_lut, "q_lut"),
                (spec.s_lut_bytes, need_s_lut, "s_lut"),
                (spec.tiles_bytes, need_tiles, "tiles"),
                (spec.q_words_bytes, need_qw, "q_words"),
                (spec.s_words_bytes, need_sw, "s_words"),
            ],
        )?;
        check_ptr(spec.x_ptr, align_of::<f32>(), "x")?;
        check_ptr(spec.y_ptr, align_of::<f32>(), "y")?;
        let need_x = (spec.m_rows as u64)
            .checked_mul(self.cols as u64)
            .and_then(|v| v.checked_mul(size_of::<f32>() as u64))
            .ok_or(RansError::OffsetOverflow("x byte extent overflow"))?;
        let need_y = (spec.m_rows as u64)
            .checked_mul(self.rows as u64)
            .and_then(|v| v.checked_mul(size_of::<f32>() as u64))
            .ok_or(RansError::OffsetOverflow("y byte extent overflow"))?;
        if spec.x_bytes < need_x {
            return Err(RansError::BufferTooSmall("x"));
        }
        if spec.y_bytes < need_y {
            return Err(RansError::BufferTooSmall("y"));
        }
        check_disjoint(spec.y_ptr, need_y, spec.x_ptr, need_x, "y overlaps x")?;
        let ro = [
            (spec.q_lut_ptr, need_q_lut, "q_lut"),
            (spec.s_lut_ptr, need_s_lut, "s_lut"),
            (spec.tiles_ptr, need_tiles, "tiles"),
            (spec.q_words_ptr, need_qw, "q_words"),
            (spec.s_words_ptr, need_sw, "s_words"),
        ];
        for (ptr, len, name) in ro {
            check_disjoint(spec.y_ptr, need_y, ptr, len, name)?;
        }
        Ok(())
    }

    /// Checked warp-ballot decode from packed device descriptors.
    pub fn decode_checked(&self) -> Result<MxInt8, RansError> {
        self.validate_metadata()?;
        let (rows, cols) = (self.rows as usize, self.cols as usize);
        let groups_per_row = cols / MX_BLOCK;
        let (q_mask, s_mask) = (Q_PROB_SCALE - 1, S_PROB_SCALE - 1);
        let q_len = rows
            .checked_mul(cols)
            .ok_or(RansError::OffsetOverflow("decode q extent overflow"))?;
        let s_len = rows
            .checked_mul(groups_per_row)
            .ok_or(RansError::OffsetOverflow("decode s extent overflow"))?;
        let mut q = try_alloc_zeroed(q_len, 0i8, "decode q")?;
        let mut s = try_alloc_zeroed(s_len, 0u8, "decode s")?;

        for td in &self.tiles {
            let mut st_q = td.q_init;
            let (mut ptr_q, q_end) = (
                td.q_word_off as usize,
                (td.q_word_off + td.q_word_len) as usize,
            );
            let mut st_s = td.s_init;
            let (mut ptr_s, s_end) = (
                td.s_word_off as usize,
                (td.s_word_off + td.s_word_len) as usize,
            );

            for r_off in 0..(td.row_count as usize) {
                let r = (td.row_start as usize) + r_off;
                for g in 0..groups_per_row {
                    let se = self.s_lut[(st_s & s_mask) as usize];
                    let s_sym = (se >> 24) as u8;
                    st_s = step_rans(st_s, se, S_PROB_BITS)?;
                    if st_s < RANS_L {
                        if ptr_s >= s_end {
                            return Err(RansError::StreamUnderflow("s_words underflow"));
                        }
                        st_s = (st_s << 16) | (self.s_words[ptr_s] as u32);
                        ptr_s += 1;
                    }
                    s[r * groups_per_row + g] = s_sym;

                    let q_base = r * cols + g * MX_BLOCK;
                    let mut ballot = 0u32;
                    for lane in 0..WARP_LANES {
                        let qe = self.q_lut[(st_q[lane] & q_mask) as usize];
                        let sym = (qe >> 24) as u8 as i8;
                        st_q[lane] = step_rans(st_q[lane], qe, Q_PROB_BITS)?;
                        q[q_base + lane] = sym;
                        if st_q[lane] < RANS_L {
                            ballot |= 1u32 << lane;
                        }
                    }
                    let pop = ballot.count_ones() as usize;
                    if pop > q_end - ptr_q {
                        return Err(RansError::StreamUnderflow("q_words underflow"));
                    }
                    for (lane, st_lane) in st_q.iter_mut().enumerate() {
                        if (ballot & (1u32 << lane)) != 0 {
                            let rank = (ballot & ((1u32 << lane) - 1)).count_ones() as usize;
                            *st_lane = (*st_lane << 16) | (self.q_words[ptr_q + rank] as u32);
                        }
                    }
                    ptr_q += pop;
                }
            }

            if ptr_q != q_end {
                return Err(RansError::TrailingStreamWords("unconsumed q_words in tile"));
            }
            if ptr_s != s_end {
                return Err(RansError::TrailingStreamWords("unconsumed s_words in tile"));
            }
            if st_q != [RANS_L; WARP_LANES] || st_s != RANS_L {
                return Err(RansError::CorruptFinalState("final rANS state != L"));
            }
        }
        Ok(MxInt8 { rows, cols, q, s })
    }

    /// Checked fused decode and warp-FMA GEMV matching CUDA.
    pub fn gemv_warp_checked(&self, x: &[f32], m: usize) -> Result<Vec<f32>, RansError> {
        self.validate_metadata()?;
        let (rows, cols) = (self.rows as usize, self.cols as usize);
        let need_x = m
            .checked_mul(cols)
            .ok_or(RansError::OffsetOverflow("m * cols overflow"))?;
        if x.len() != need_x {
            return Err(RansError::InvalidDimensions("x length != m * cols"));
        }
        let groups_per_row = cols / MX_BLOCK;
        let (q_mask, s_mask) = (Q_PROB_SCALE - 1, S_PROB_SCALE - 1);
        let y_len = m
            .checked_mul(rows)
            .ok_or(RansError::OffsetOverflow("m * rows overflow"))?;
        let mut y = try_alloc_zeroed(y_len, 0.0f32, "gemv y")?;
        let mut lanes = try_alloc_zeroed(m, [0.0f32; WARP_LANES], "gemv lanes")?;

        for td in &self.tiles {
            let mut st_q = td.q_init;
            let (mut ptr_q, q_end) = (
                td.q_word_off as usize,
                (td.q_word_off + td.q_word_len) as usize,
            );
            let mut st_s = td.s_init;
            let (mut ptr_s, s_end) = (
                td.s_word_off as usize,
                (td.s_word_off + td.s_word_len) as usize,
            );

            for r_off in 0..(td.row_count as usize) {
                let r = (td.row_start as usize) + r_off;
                lanes.fill([0.0f32; WARP_LANES]);

                for g in 0..groups_per_row {
                    let se = self.s_lut[(st_s & s_mask) as usize];
                    let scale = e8m0_decode((se >> 24) as u8);
                    st_s = step_rans(st_s, se, S_PROB_BITS)?;
                    if st_s < RANS_L {
                        if ptr_s >= s_end {
                            return Err(RansError::StreamUnderflow("s_words underflow"));
                        }
                        st_s = (st_s << 16) | (self.s_words[ptr_s] as u32);
                        ptr_s += 1;
                    }

                    let mut ballot = 0u32;
                    for lane in 0..WARP_LANES {
                        let qe = self.q_lut[(st_q[lane] & q_mask) as usize];
                        let qv = (qe >> 24) as u8 as i8;
                        st_q[lane] = step_rans(st_q[lane], qe, Q_PROB_BITS)?;
                        if st_q[lane] < RANS_L {
                            ballot |= 1u32 << lane;
                        }
                        let wv = scale * (qv as f32);
                        let col = g * MX_BLOCK + lane;
                        for (row_m, lane_acc) in lanes.iter_mut().enumerate() {
                            lane_acc[lane] = wv.mul_add(x[row_m * cols + col], lane_acc[lane]);
                        }
                    }
                    let pop = ballot.count_ones() as usize;
                    if pop > q_end - ptr_q {
                        return Err(RansError::StreamUnderflow("q_words underflow"));
                    }
                    for (lane, st_lane) in st_q.iter_mut().enumerate() {
                        if (ballot & (1u32 << lane)) != 0 {
                            let rank = (ballot & ((1u32 << lane) - 1)).count_ones() as usize;
                            *st_lane = (*st_lane << 16) | (self.q_words[ptr_q + rank] as u32);
                        }
                    }
                    ptr_q += pop;
                }

                for (row_m, lane_acc) in lanes.iter_mut().enumerate() {
                    y[row_m * rows + r] = warp_reduce_down(lane_acc);
                }
            }

            if ptr_q != q_end {
                return Err(RansError::TrailingStreamWords("unconsumed q_words in tile"));
            }
            if ptr_s != s_end {
                return Err(RansError::TrailingStreamWords("unconsumed s_words in tile"));
            }
            if st_q != [RANS_L; WARP_LANES] || st_s != RANS_L {
                return Err(RansError::CorruptFinalState("final rANS state != L"));
            }
        }
        Ok(y)
    }
}
