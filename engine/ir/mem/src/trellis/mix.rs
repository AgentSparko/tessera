//! Mixed-width trellis sets: a width for each matrix.

use super::*;

/// Codes at one width for each matrix of a set.
pub struct TrellisMix {
    pub name: &'static str,
    pub codebook: Codebook,
}

/// Checks tile and 128-channel entry geometry for mixed sets.
fn mixed_shape_ok(shape: &Shape) -> bool {
    if shape.inp == 0 || shape.out == 0 || shape.side > INPUT_SIDE {
        return false;
    }
    let input_side = (shape.side & 0xFFFF) == INPUT_SIDE;
    shape.inp.is_multiple_of(16)
        && shape.out.is_multiple_of(16)
        && (shape.inp <= 16 || shape.out.is_multiple_of(ENTRY))
        && !(input_side && shape.out > ENTRY && !shape.inp.is_multiple_of(ENTRY))
}

/// A mixed set's table: each matrix's offset and width.
fn table(bytes: &[u8]) -> Vec<(usize, usize)> {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
    let row = |m: usize| {
        let at = MIX_TABLE + MIX_ROW * m;
        let offset = u64::from(word(at)) | u64::from(word(at + 4)) << 32;
        (offset as usize, word(at + 8) as usize)
    };
    (0..word(HEAD) as usize).map(row).collect()
}

/// Code `j` of a tile `k4 / 4` bits wide.
fn code_at(book: Codebook, k4: usize, tile: &[u8], j: u32) -> f32 {
    match k4 {
        8 => code::<8>(book, tile, j),
        12 => code::<12>(book, tile, j),
        16 => code::<16>(book, tile, j),
        _ => panic!("no mixed trellis codes are {k4}/4 bits wide"),
    }
}

impl TrellisMix {
    /// Start and quarter-bit width of `T[row][col]`'s tile.
    fn place(shape: &Shape, table: &[(usize, usize)], row: usize, col: usize) -> (usize, usize) {
        let (at, k) = table[col / shape.out];
        (at + shape.local(row, col % shape.out) * 32 * k, 4 * k)
    }
}

impl Form for TrellisMix {
    coded_form!();
    /// An upper bound: 4-bit codes, each tile a matrix.
    fn bytes(&self, elements: usize) -> usize {
        (MIX_TABLE + MIX_ROW * (elements / 256)).next_multiple_of(16) + elements / 2
    }
    fn checks_bytes(&self) -> bool {
        true
    }
    fn count(&self, bytes: &[u8]) -> Option<usize> {
        let shape = Shape::read_checked(bytes)?;
        let n = read_u32(bytes, HEAD)? as usize;
        let elements = n.checked_mul(shape.inp)?.checked_mul(shape.out)?;
        self.fits(elements, bytes).then_some(elements)
    }
    fn fits_size(&self, elements: usize, bytes: usize) -> bool {
        let min = MIX_TABLE.next_multiple_of(16) + elements / 4;
        bytes >= min && bytes <= self.bytes(elements)
    }
    fn fits_shape(&self, shape: &[usize], bytes: &[u8]) -> bool {
        let (count, out, inp) = match *shape {
            [count, out, inp] => (count, out, inp),
            [out, inp] => (1, out, inp),
            _ => return false,
        };
        let Some(elements) = count.checked_mul(out).and_then(|n| n.checked_mul(inp)) else {
            return false;
        };
        if !self.fits(elements, bytes) {
            return false;
        }
        let hdr = Shape::read(bytes);
        read_u32(bytes, HEAD).is_some_and(|n| n as usize == count)
            && hdr.out == out
            && hdr.inp == inp
    }
    fn fits(&self, elements: usize, bytes: &[u8]) -> bool {
        (|| -> Option<()> {
            let shape = self
                .fits_size(elements, bytes.len())
                .then(|| Shape::read(bytes))?;
            let count = mixed_shape_ok(&shape).then(|| read_u32(bytes, HEAD))?? as usize;
            let matrix_elems = shape.inp.checked_mul(shape.out)?;
            (count > 0 && count.checked_mul(matrix_elems) == Some(elements)).then_some(())?;
            let head = count
                .checked_mul(MIX_ROW)?
                .checked_add(MIX_TABLE)?
                .checked_next_multiple_of(16)?;
            (bytes.len() >= head).then_some(())?;
            let tiles = matrix_elems / 256;
            for m in 0..count {
                let at = MIX_TABLE + MIX_ROW * m;
                let (lo, hi, k) = (
                    read_u32(bytes, at)?,
                    read_u32(bytes, at + 4)?,
                    read_u32(bytes, at + 8)?,
                );
                let offset = (2..=4)
                    .contains(&k)
                    .then(|| usize::try_from(u64::from(lo) | u64::from(hi) << 32).ok())??;
                let end = offset.checked_add(tiles.checked_mul(32 * k as usize)?)?;
                (offset >= head && offset.is_multiple_of(16) && end <= bytes.len()).then_some(())?;
            }
            Some(())
        })()
        .is_some()
    }
    fn offset(&self, index: usize) -> usize {
        if index == 0 { 0 } else { self.bytes(index) }
    }
    fn elements(&self, offset: usize) -> usize {
        offset.saturating_sub(MIX_TABLE.next_multiple_of(16)) * 16 / 9
    }
    fn element_bytes(&self) -> f64 {
        0.5
    }
    /// Random codes at widths 2, 3 and 4 in turn.
    fn draw(&self, shape: &[usize], word: &mut dyn FnMut() -> u32) -> Option<Vec<u8>> {
        let ([count, out, inp], side) = draw_dims(shape, word)?;
        let widths: Vec<u32> = (0..count).map(|m| [2, 3, 4][m % 3]).collect();
        Some(drawn_mixed([out, inp], side, &widths, word))
    }
    fn unpack(&self, bytes: &[u8], index: usize) -> f32 {
        let shape = Shape::read(bytes);
        let (col, row) = (index / shape.inp, index % shape.inp);
        let (at, k4) = Self::place(&shape, &table(bytes), row, col);
        let j = position(row % 16, col % 16) as u32;
        code_at(self.codebook, k4, &bytes[at..at + 8 * k4], j)
    }
    fn unpack_all(&self, bytes: &[u8]) -> Vec<f32> {
        let (shape, table) = (Shape::read(bytes), table(bytes));
        let n = table.len() * shape.inp * shape.out;
        let place = |row, col| Self::place(&shape, &table, row, col);
        decode_tiles(self.codebook, bytes, [shape.inp, n], place)
    }
    /// Whole matrices of a set, or whole entries of each.
    fn share(
        &self,
        bytes: &[u8],
        [outer, _, inner]: [usize; 3],
        [first, count]: [usize; 2],
    ) -> Option<Vec<u8>> {
        self.count(bytes)?;
        let (shape, table) = (Shape::read(bytes), table(bytes));
        let widths = |t: &[(usize, usize)]| t.iter().map(|e| e.1 as u32).collect::<Vec<u32>>();
        if (outer, inner) == (1, shape.inp * shape.out) {
            let kept = table.get(first..first.checked_add(count)?)?;
            let (mut out, at) = alloc_mixed(shape.inp, shape.out, shape.side, &widths(kept));
            for (to, (from, k)) in at.iter().zip(kept) {
                let len = shape.inp * shape.out * k / 8;
                out[*to..to + len].copy_from_slice(&bytes[*from..from + len]);
            }
            return Some(out);
        }
        if !first.is_multiple_of(ENTRY) || !count.is_multiple_of(ENTRY) {
            return None;
        }
        let outputs = match (outer, inner) {
            (m, i) if i == shape.inp && m == table.len() => true,
            (o, 1) if o == table.len() * shape.out => false,
            _ => return None,
        };
        let limit = if outputs { shape.out } else { shape.inp };
        if count == 0 || first.checked_add(count)? > limit {
            return None;
        }
        let tiles = cut(&shape, outputs, [first, count]);
        let part = narrowed(shape, outputs, count);
        let (mut out, _) = alloc_mixed(part.inp, part.out, part.side, &widths(&table));
        out.truncate(MIX_TABLE + MIX_ROW * table.len());
        out.resize(out.len().next_multiple_of(16), 0);
        for (from, k) in table {
            runs(&mut out, bytes, from, 32 * k, tiles);
        }
        Some(out)
    }
}

/// Byte size of a mixed-width expert set.
pub fn mixed_bytes(inp: usize, out: usize, widths: &[u32]) -> usize {
    let bits: usize = widths.iter().map(|&k| k as usize).sum();
    (MIX_TABLE + MIX_ROW * widths.len()).next_multiple_of(16) + inp * out / 8 * bits
}

/// A mixed set's buffer, and each matrix's offset.
pub fn alloc_mixed(inp: usize, out: usize, side: u32, widths: &[u32]) -> (Vec<u8>, Vec<usize>) {
    let mut end = (MIX_TABLE + MIX_ROW * widths.len()).next_multiple_of(16);
    let mut at = Vec::with_capacity(widths.len());
    for &k in widths {
        at.push(end);
        end += inp * out * k as usize / 8;
    }
    let mut bytes = alloc_packed(inp, out, side, end - HEAD);
    bytes[HEAD..HEAD + 4].copy_from_slice(&(widths.len() as u32).to_le_bytes());
    for (m, (&off, &k)) in at.iter().zip(widths).enumerate() {
        let row = MIX_TABLE + MIX_ROW * m;
        bytes[row..row + 8].copy_from_slice(&(off as u64).to_le_bytes());
        bytes[row + 8..row + 12].copy_from_slice(&k.to_le_bytes());
    }
    (bytes, at)
}

/// A mixed set of codes from `word`, at `widths` bits.
pub fn drawn_mixed(
    [out, inp]: [usize; 2],
    side: u32,
    widths: &[u32],
    word: &mut dyn FnMut() -> u32,
) -> Vec<u8> {
    let (mut bytes, at) = alloc_mixed(inp, out, side, widths);
    for (&off, &k) in at.iter().zip(widths) {
        bytes[off..off + inp * out * k as usize / 8].fill_with(|| word() as u8);
    }
    bytes
}

/// The mixed-width forms for `$each`, each with its `form_kind`.
#[macro_export]
macro_rules! trellis_mixes {
    ($each:ident) => {
        $each! {
            (Mcg, "", TRELLIS_MIX, 19),
            (Mul1, "_mul1", TRELLIS_MIX_MUL1, 20),
            (Pmcgx, "_pmcgx", TRELLIS_MIX_PMCGX, 21),
            (Pmul1xF16, "_pmul1x_f16", TRELLIS_MIX_PMUL1X_F16, 26),
            (Pmul1x, "_pmul1x", TRELLIS_MIX_PMUL1X, 38),
        }
    };
}

macro_rules! define_mixes {
    ($(($book:ident, $suffix:literal, $mix:ident, $kind:literal),)*) => {
        $(
            #[doc = concat!("exlr8 at a width for each matrix, ", stringify!($book), ".")]
            pub const $mix: TrellisMix = TrellisMix {
                name: concat!("trellis_mix", $suffix),
                codebook: Codebook::$book,
            };
            form!(concat!("trellis_mix", $suffix) => $mix);
        )*

        /// The mixed-width form in `codebook`.
        pub fn mixed_for(codebook: Codebook) -> Option<&'static dyn Form> {
            match codebook {
                $(Codebook::$book => Some(&$mix),)*
                _ => None,
            }
        }
    };
}

crate::trellis_mixes!(define_mixes);
