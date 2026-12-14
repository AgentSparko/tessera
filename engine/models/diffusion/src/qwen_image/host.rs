//! The host's prompt, times and positions for Qwen-Image 2.1.

use serde_json::json;
use tessera_models_core::keys::Keys;

/// The system turn every prompt follows.
const SYSTEM: &str = "Comprehend and analyze the provided prompt.";

/// The system turn in the chat template.
pub fn system() -> String {
    format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n")
}

/// The prompt in the checkpoint's template.
pub fn prompt(text: &str) -> String {
    let text = if text.is_empty() { " " } else { text };
    format!(
        "{}<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n",
        system()
    )
}

/// Cosines then sines of `1000 * t`.
pub fn sinusoids(t: f32) -> Vec<f32> {
    let half = super::TIME as usize / 2;
    let at = |i: usize| t * 1000.0 * (-(10_000f32).ln() * i as f32 / half as f32).exp();
    let cos = (0..half).map(|i| at(i).cos());
    cos.chain((0..half).map(|i| at(i).sin())).collect()
}

/// The flow sampler's time grid, from `scheduler_config.json`.
pub struct Schedule {
    /// Latent rows at which the shift is `base`, then `max`.
    rows: [f64; 2],
    shift: [f64; 2],
    /// The last time before zero, stretched to.
    terminal: Option<f64>,
}

impl Schedule {
    pub fn read(k: &mut Keys) -> Self {
        k.fixed("time_shift_type", json!("exponential"));
        k.fixed("use_dynamic_shifting", json!(true));
        k.fixed("shift", json!(1.0));
        for flag in ["invert_sigmas", "stochastic_sampling", "use_beta_sigmas"] {
            k.fixed(flag, json!(false));
        }
        for flag in ["use_exponential_sigmas", "use_karras_sigmas"] {
            k.fixed(flag, json!(false));
        }
        Self {
            rows: [
                k.need(&["base_image_seq_len"]),
                k.need(&["max_image_seq_len"]),
            ],
            shift: [k.need(&["base_shift"]), k.need(&["max_shift"])],
            terminal: k.or(&["shift_terminal"], None),
        }
    }

    /// Times for `rows` image tokens: `steps`, then zero.
    pub fn times(&self, rows: usize, steps: usize) -> Vec<f32> {
        let (a, b) = (self.rows, self.shift);
        let slope = (b[1] - b[0]) / (a[1] - a[0]);
        let mu = rows as f64 * slope + b[0] - slope * a[0];
        let last = (steps - 1).max(1) as f64;
        let line = |i: usize| 1.0 - i as f64 * (1.0 - 1.0 / steps as f64) / last;
        let shifted: Vec<f64> = (0..steps)
            .map(|i| mu.exp() / (mu.exp() + 1.0 / line(i) - 1.0))
            .collect();
        let stretch = self.terminal.map_or(1.0, |t| {
            let end = 1.0 - shifted[steps - 1];
            end / (1.0 - t)
        });
        let times = shifted.iter().map(|s| (1.0 - (1.0 - s) / stretch) as f32);
        times.chain([0.0]).collect()
    }
}

/// Frame, height and width positions of each joint row.
pub fn ids(text: usize, [h, w]: [usize; 2]) -> [Vec<u32>; 3] {
    // Text counts up, and image rows share the next frame.
    let head = |n: usize| n - n / 2;
    let lift = head(h).max(head(w));
    let (top, left) = (lift - head(h), lift - head(w));
    let text_rows = (0..text).map(|t| [t, t + lift, t + lift]);
    let grid = (0..h).flat_map(|y| (0..w).map(move |x| [text, y + top, x + left]));
    let all: Vec<[usize; 3]> = text_rows.chain(grid).collect();
    [0, 1, 2].map(|a| all.iter().map(|r| r[a] as u32).collect())
}

/// Causal key lists for `n` unpadded rows.
pub fn causal_lists(n: usize) -> Vec<u32> {
    let row = |r: usize| (0..n).map(move |j| if j <= r { j as u32 } else { n as u32 });
    (0..n).flat_map(row).collect()
}

/// Packed `[-1, 1]` RGBA floats as 8-bit bytes.
pub fn rgba_bytes(pixels: &[f32]) -> Vec<u8> {
    let byte = |v: &f32| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
    pixels.iter().map(byte).collect()
}

/// The recipe's `[config.pipeline]` table.
pub struct Pipeline {
    pub layer: u64,
    pub rows: usize,
    pub steps: usize,
    pub guidance: f32,
}

impl Pipeline {
    pub fn read(k: &mut Keys) -> Self {
        let p = Self {
            layer: k.or(&["text_layer"], 36),
            rows: k.or(&["text_rows"], 1024),
            steps: k.or(&["steps"], 40),
            guidance: k.or(&["guidance"], 1.0),
        };
        if p.layer == 0 {
            k.misfit("text_layer", "must be positive");
        }
        if p.rows == 0 {
            k.misfit("text_rows", "must be positive");
        }
        if p.steps == 0 {
            k.misfit("steps", "must be positive");
        }
        if !p.guidance.is_finite() {
            k.misfit("guidance", "must be finite");
        }
        p
    }
}
