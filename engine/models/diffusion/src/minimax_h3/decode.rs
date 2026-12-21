//! MiniMax-H3's video VAE on the host: tiles and chunks.

use std::ops::Range;
use tessera_models_core::keys::Keys;

/// Values `[channel][frame][row][column]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Cube {
    pub dims: [usize; 4],
    pub data: Vec<f32>,
}

impl Cube {
    pub fn new(dims: [usize; 4], data: Vec<f32>) -> Self {
        assert_eq!(dims.iter().product::<usize>(), data.len());
        Self { dims, data }
    }

    fn at(&self, i: [usize; 4]) -> usize {
        let d = self.dims;
        ((i[0] * d[1] + i[1]) * d[2] + i[2]) * d[3] + i[3]
    }

    /// The frames, rows and columns in `ranges`.
    pub fn crop(&self, ranges: [Range<usize>; 3]) -> Cube {
        let [t, y, x] = ranges;
        let dims = [self.dims[0], t.len(), y.len(), x.len()];
        let mut data = Vec::with_capacity(dims.iter().product());
        for c in 0..dims[0] {
            for a in t.clone() {
                for b in y.clone() {
                    let start = self.at([c, a, b, x.start]);
                    data.extend_from_slice(&self.data[start..start + x.len()]);
                }
            }
        }
        Cube { dims, data }
    }

    /// Everything along `axis` (1 to 3) in `range`.
    fn part(&self, axis: usize, range: Range<usize>) -> Cube {
        let mut r = [0..self.dims[1], 0..self.dims[2], 0..self.dims[3]];
        r[axis - 1] = range;
        self.crop(r)
    }

    /// `parts` end to end along `axis`.
    pub fn join(parts: &[Cube], axis: usize) -> Cube {
        let mut dims = parts[0].dims;
        dims[axis] = parts.iter().map(|p| p.dims[axis]).sum();
        let runs: Vec<usize> = parts
            .iter()
            .map(|p| p.dims[axis..].iter().product())
            .collect();
        let outer: usize = dims[..axis].iter().product();
        let mut data = Vec::with_capacity(dims.iter().product());
        for o in 0..outer {
            for (p, run) in parts.iter().zip(&runs) {
                data.extend_from_slice(&p.data[o * run..(o + 1) * run]);
            }
        }
        Cube { dims, data }
    }

    /// `a`'s tail fading into `b`'s head.
    fn blend(a: &Cube, b: &Cube, extent: usize, axis: usize) -> Cube {
        let extent = extent.min(a.dims[axis]).min(b.dims[axis]);
        if extent == 0 {
            return b.clone();
        }
        let tail = a.part(axis, a.dims[axis] - extent..a.dims[axis]);
        let mut head = b.part(axis, 0..extent);
        let inner: usize = head.dims[axis + 1..].iter().product();
        for (n, (run, from)) in head
            .data
            .chunks_mut(inner)
            .zip(tail.data.chunks(inner))
            .enumerate()
        {
            let w = (n % extent) as f32 / extent as f32;
            for (v, a) in run.iter_mut().zip(from) {
                *v = a * (1.0 - w) + *v * w;
            }
        }
        if extent == b.dims[axis] {
            return head;
        }
        Cube::join(&[head, b.part(axis, extent..b.dims[axis])], axis)
    }
}

/// The geometry the video VAE decodes by.
pub struct Vae {
    /// Pixels a voxel spans, and frames it spans.
    pub ratio: [usize; 2],
    /// Pixel frames one encoder chunk spans.
    pub clip: usize,
    /// Latent frames each chunk loses.
    pub drop: usize,
    /// Tile size and least overlap in pixels, `[height, width]` each.
    pub tile: [[usize; 2]; 2],
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
}

/// Tile starts, lengths and overlaps over `length` pixels.
fn tiles(
    length: usize,
    tile: usize,
    least: usize,
    step: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    if tile >= length {
        return (vec![0], vec![length], vec![]);
    }
    let mut n = length.div_ceil(tile);
    while tile * n < least * (n - 1) + length {
        n += 1;
    }
    let mut overlaps = vec![least; n - 1];
    let slack = tile * n - overlaps.iter().sum::<usize>() - length;
    for i in 0..slack / step {
        overlaps[i % (n - 1)] += step;
    }
    let mut starts = vec![0];
    for o in &overlaps {
        starts.push(starts[starts.len() - 1] + tile - o);
    }
    (starts, vec![tile; n], overlaps)
}

impl Vae {
    /// The geometry `k` describes, with the reference's tiles.
    pub fn read(k: &mut Keys) -> Self {
        let product =
            |k: &mut Keys, key: &str| k.need::<Vec<usize>>(&[key]).iter().product::<usize>();
        Self {
            ratio: [
                product(k, "spatial_downsample_factors"),
                product(k, "temporal_downsample_factors"),
            ],
            clip: k.need(&["clip_length"]),
            drop: k.need(&["token_drop"]),
            tile: [[256, 256], [64, 64]],
            mean: k.need(&["latents_mean"]),
            std: k.need(&["latents_std"]),
        }
    }

    /// Latent frames one chunk keeps.
    pub fn chunk(&self) -> usize {
        self.clip.div_ceil(self.ratio[1])
    }

    /// Pixel and latent frames of a chunk.
    pub fn per(&self) -> [usize; 2] {
        [self.clip, self.chunk()]
    }

    fn stitch(grid: &[Vec<Cube>], [down, across]: [&[usize]; 2]) -> Cube {
        let mut rows = Vec::new();
        for (i, row) in grid.iter().enumerate() {
            let mut cells = Vec::new();
            for (j, cell) in row.iter().enumerate() {
                let mut cell = cell.clone();
                if i > 0 {
                    cell = Cube::blend(&grid[i - 1][j], &cell, down[i - 1], 2);
                }
                if j > 0 {
                    cell = Cube::blend(&row[j - 1], &cell, across[j - 1], 3);
                }
                if i + 1 < grid.len() {
                    cell = cell.part(2, 0..cell.dims[2] - down[i]);
                }
                if j + 1 < row.len() {
                    cell = cell.part(3, 0..cell.dims[3] - across[j]);
                }
                cells.push(cell);
            }
            rows.push(Cube::join(&cells, 3));
        }
        Cube::join(&rows, 2)
    }

    /// A chunk of latent frames, decoded tile by tile.
    fn clip<E>(
        &self,
        z: &Cube,
        decode: &mut dyn FnMut(&Cube) -> Result<Cube, E>,
    ) -> Result<Cube, E> {
        let r = self.ratio[0];
        let [_, _, h, w] = z.dims;
        let [size, least] = self.tile;
        let (ys, ylen, yover) = tiles(h * r, size[0], least[0], r);
        let (xs, xlen, xover) = tiles(w * r, size[1], least[1], r);
        let mut grid = Vec::new();
        for (y, ny) in ys.iter().zip(&ylen) {
            let mut row = Vec::new();
            for (x, nx) in xs.iter().zip(&xlen) {
                let cut = z.crop([0..z.dims[1], y / r..y / r + ny / r, x / r..x / r + nx / r]);
                row.push(decode(&cut)?);
            }
            grid.push(row);
        }
        Ok(Self::stitch(&grid, [&yover, &xover]))
    }

    /// Latents `z` as pixels, tile by tile.
    pub fn decode<E>(
        &self,
        z: &Cube,
        decode: &mut dyn FnMut(&Cube) -> Result<Cube, E>,
    ) -> Result<Cube, E> {
        let (frames, chunk) = (self.ratio[1], self.chunk());
        if frames == 0 || chunk == 0 {
            return self.clip(&z.part(1, 0..0), decode);
        }
        let pre = (frames - self.clip % frames) % frames;
        let overlap_tokens = (chunk - self.drop % chunk) % chunk;
        let overlap_frames = (overlap_tokens * frames).saturating_sub(pre);
        let tokens = z.dims[1] + self.drop;
        let pad = (chunk - tokens % chunk) % chunk;
        let kept = usize::from(self.drop > 0);
        let chunks = (tokens + pad) / chunk - kept;
        if z.dims[1] == 0 || chunks == 0 {
            // Decode an empty tile when no complete chunk exists.
            return self.clip(&z.part(1, 0..0), decode);
        }
        let mut z = z.clone();
        if pad > 0 {
            let last = z.part(1, z.dims[1] - 1..z.dims[1]);
            z = Cube::join(&[z, Cube::join(&vec![last; pad], 1)], 1);
        }
        let (mut out, mut tail) = (Vec::new(), None);
        for i in 0..chunks {
            let start = i * chunk;
            let part = z.part(1, start..(start + chunk + overlap_tokens).min(z.dims[1]));
            let pixels = self.clip(&part, decode)?;
            for j in 0..=kept {
                let from = (j * chunk * frames).min(pixels.dims[1]);
                let to = (from + chunk * frames).min(pixels.dims[1]);
                let frames = pixels.part(1, from..to);
                let frames = frames.part(1, pre.min(frames.dims[1])..frames.dims[1]);
                if j == 0 {
                    out.push(match &tail {
                        Some(before) => Cube::blend(before, &frames, overlap_frames, 1),
                        None => frames,
                    });
                } else {
                    tail = Some(frames);
                }
            }
        }
        out.extend(tail);
        let mut video = Cube::join(&out, 1);
        if pad > 0 {
            let left = z.dims[1] - pad;
            let rest = self.clip % frames;
            let extra: usize = (0..pad)
                .map(|k| {
                    if rest > 0 && (left + k).is_multiple_of(chunk) {
                        rest
                    } else {
                        frames
                    }
                })
                .sum();
            video = video.part(1, 0..video.dims[1] - extra);
        }
        Ok(video)
    }
}

#[cfg(test)]
mod decode_test;
