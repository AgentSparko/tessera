//! FLUX.2 and FLUX.3 host times, positions and pipeline settings.

use crate::flux2::{AXES, TIME};
use tessera_models_core::keys::Keys;

/// Cosines then sines of `1000 * t`, matching diffusers.
pub fn sinusoids(t: f32) -> Vec<f32> {
    let half = TIME as usize / 2;
    let at = |i: usize| t * 1000.0 * (-(10_000f32).ln() * i as f32 / half as f32).exp();
    let cos = (0..half).map(|i| at(i).cos());
    cos.chain((0..half).map(|i| at(i).sin())).collect()
}

/// FLUX.2 positions by axis: text by index, then the grid.
pub fn positions(text: usize, [h, w]: [usize; 2]) -> [Vec<u32>; AXES] {
    let mut ids: [Vec<u32>; AXES] = Default::default();
    let text_rows = (0..text).map(|l| [0, 0, 0, l]);
    let grid = (0..h).flat_map(|y| (0..w).map(move |x| [0, y, x, 0]));
    for row in text_rows.chain(grid) {
        for (axis, v) in ids.iter_mut().zip(row) {
            axis.push(v as u32);
        }
    }
    ids
}

/// Scales FLUX.3's image row positions.
const IMAGE_SCALE: f32 = 0.5;

/// Each row's FLUX.3 `(t, h, w, l)` positions.
pub fn positions_3(text: usize, [h, w]: [usize; 2]) -> Vec<[f32; AXES]> {
    let text = (0..text).map(|l| [0.0, 0.0, 0.0, l as f32]);
    let grid = (0..h).flat_map(move |y| {
        (0..w).map(move |x| [0.0, y as f32 * IMAGE_SCALE, x as f32 * IMAGE_SCALE, 0.0])
    });
    text.chain(grid).collect()
}

/// Diffusers' fitted shift for `tokens` rows over `steps`.
fn mu(tokens: usize, steps: usize) -> f64 {
    let (a1, b1, a2, b2) = (8.738_095_24e-5, 1.898_333_33, 0.000_169_27, 0.456_666_66);
    let n = tokens as f64;
    if n > 4300.0 {
        return a2 * n + b2;
    }
    let (m200, m10) = (a2 * n + b2, a1 * n + b1);
    let a = (m200 - m10) / 190.0;
    a * steps as f64 + (m200 - 200.0 * a)
}

/// Times from 1 to 0, shifted toward noise by `shift`.
pub fn shifted(shift: f64, steps: usize) -> Vec<f32> {
    let mut out: Vec<f32> = (0..steps)
        .map(|i| 1.0 - i as f64 * (1.0 - 1.0 / steps as f64) / (steps - 1).max(1) as f64)
        .map(|s| (shift / (shift + (1.0 / s - 1.0))) as f32)
        .collect();
    out.push(0.0);
    out
}

/// Times for `tokens` rows, by diffusers' fitted shift.
pub fn sigmas(tokens: usize, steps: usize) -> Vec<f32> {
    shifted(mu(tokens, steps).exp(), steps)
}

/// Which FLUX generation the transformer is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Two,
    Three,
}

impl Kind {
    /// The generation of a diffusers transformer class.
    pub fn of(class: &str) -> Self {
        match class {
            "Flux3Transformer2DModel" => Kind::Three,
            _ => Kind::Two,
        }
    }
}

/// The recipe's `[config.pipeline]` table.
#[derive(Clone)]
pub struct Pipeline {
    pub kind: Kind,
    /// The text model's layers the transformer reads.
    pub layers: Vec<u64>,
    /// Text rows each prompt pads to, at most.
    pub rows: usize,
    pub steps: usize,
    /// Classifier-free guidance scale (`1.0` disables CFG).
    pub guidance: f32,
    /// FLUX.3's constant time shift.
    pub shift: f64,
    /// FLUX.3 prompts pad to a multiple of this.
    pub multiple: usize,
}

impl Pipeline {
    /// The table for `kind`, with defaults for a `distilled` model.
    pub fn read(k: &mut Keys, kind: Kind, distilled: bool) -> Self {
        let distilled = kind == Kind::Three || distilled;
        let steps = match (kind, distilled) {
            (Kind::Three, _) => 16,
            (_, true) => 4,
            _ => 50,
        };
        let (layers, rows) = match kind {
            Kind::Two => (vec![9, 18, 27], 512),
            Kind::Three => ((1..=8).map(|i| 4 * i).collect(), 1024),
        };
        let p = Pipeline {
            kind,
            layers: k.or(&["text_layers"], layers),
            rows: k.or(&["text_rows"], rows),
            steps: k.or(&["steps"], steps),
            guidance: k.or(&["guidance"], if distilled { 1.0 } else { 4.0 }),
            shift: k.or(&["shift"], 6.93),
            multiple: k.or(&["text_multiple"], 80),
        };
        for (key, value) in [("text_rows", p.rows), ("steps", p.steps)] {
            if value == 0 {
                k.misfit(key, "must be positive");
            }
        }
        if kind == Kind::Three && p.guidance != 1.0 {
            k.misfit("guidance", "FLUX.3 runs without guidance");
        }
        p
    }
}
