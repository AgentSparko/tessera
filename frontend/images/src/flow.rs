//! FLUX.2 and FLUX.3 transformers as velocity fields over latent rows.

use serde_json::Value;
use std::path::Path;
use tessera_bundle::family::flux2::transformer;
use tessera_bundle::family::flux3;
use tessera_bundle::{LoraSpec, Overrides, Weights};
use tessera_engine::flux2::{AXES, LATENT, TIME};
use tessera_engine::flux3::rope;
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::{Graph, Model, Pins, Settings, Tensor};
use tessera_script::Array;
use tessera_tasks::Error;

pub use tessera_engine::Lower;

/// The model for a streamed graph, lowered and loaded.
pub fn load_with(
    (graph, weights, pins): (Graph, Weights, Pins),
    label: &str,
    lower: &Lower,
    settings: &Settings,
    progress: &Progress,
) -> Result<Model, Error> {
    let count = graph.weights.len() as u32;
    let mut model = lower.open(label, graph, pins, settings, progress)?;
    weights.each_counted(progress, count, |_| None, |at, w| model.load_one(at, w))?;
    Ok(model)
}

pub struct Flow {
    model: Model,
    /// Text rows per canvas, pads included.
    text: usize,
}

/// The timestep's sinusoids, cosines first, matching diffusers.
pub(crate) fn sinusoids(t: f32) -> Vec<f32> {
    let half = TIME as usize / 2;
    let at = |i: usize| t * 1000.0 * (-(10_000f32).ln() * i as f32 / half as f32).exp();
    let cos = (0..half).map(|i| at(i).cos());
    cos.chain((0..half).map(|i| at(i).sin())).collect()
}

/// Each axis's positions: text by index, then `[h, w]` grid.
pub(crate) fn positions(text: usize, [h, w]: [usize; 2]) -> [Vec<u32>; AXES] {
    let mut ids: [Vec<u32>; AXES] = Default::default();
    for l in 0..text {
        [0, 0, 0, l]
            .iter()
            .zip(&mut ids)
            .for_each(|(&v, a)| a.push(v as u32));
    }
    for y in 0..h {
        for x in 0..w {
            [0, y, x, 0]
                .iter()
                .zip(&mut ids)
                .for_each(|(&v, a)| a.push(v as u32));
        }
    }
    ids
}

impl Flow {
    /// The diffusers model in `dir`, sized for one launch.
    pub fn open(
        dir: &Path,
        settings: &Settings,
        [seqs, text, rows]: [usize; 3],
        (config, lower): (&Overrides, &Lower),
        loras: &[LoraSpec],
        progress: &Progress,
    ) -> Result<Self, Error> {
        let reading = progress.step("read model", Unit::Items, None);
        let s = [seqs as u64, text as u64, rows as u64];
        let t = transformer(dir, s, config, loras, lower.diffusers_manifest(dir, true))?;
        reading.finish();
        let built = (t.graph, t.weights, t.pins);
        let model = load_with(built, "transformer", lower, settings, progress)?;
        Ok(Self { model, text })
    }

    /// Velocity for `[height, width]` latents at time `t`.
    pub fn velocity(
        &mut self,
        latents: &[f32],
        text: &[f32],
        grid: [usize; 2],
        t: f32,
    ) -> Result<Vec<f32>, Error> {
        let rows = grid[0] * grid[1];
        let n = latents.len() / (rows * LATENT as usize);
        let width = text.len() / (n * self.text);
        let joint = self.text + rows;
        let mut inputs = vec![
            Tensor::f32(vec![n, rows, LATENT as usize], latents.to_vec()),
            Tensor::f32(vec![n, self.text, width], text.to_vec()),
            Tensor::f32(vec![n, TIME as usize], sinusoids(t).repeat(n)),
        ];
        for axis in positions(self.text, grid) {
            inputs.push(Tensor::u32(vec![n, joint], axis.repeat(n)));
        }
        Ok(self.model.run(&inputs)?[0].floats()?.to_vec())
    }
}

/// Scales the image row positions.
const IMAGE_SCALE: f32 = 0.5;

/// FLUX.3's transformer as a velocity field over latent rows.
pub(crate) struct Flow3 {
    model: Model,
    axes: [u64; AXES],
    theta: f32,
    /// Width of a text row.
    width: usize,
}

/// Each row's `(t, h, w, l)` positions.
pub(crate) fn positions_3(text: usize, [h, w]: [usize; 2]) -> Vec<[f32; AXES]> {
    let text = (0..text).map(|l| [0.0, 0.0, 0.0, l as f32]);
    let grid = (0..h).flat_map(move |y| {
        (0..w).map(move |x| [0.0, y as f32 * IMAGE_SCALE, x as f32 * IMAGE_SCALE, 0.0])
    });
    text.chain(grid).collect()
}

impl Flow3 {
    /// The model in `dir`, sized for one launch.
    pub fn open(
        dir: &Path,
        settings: &Settings,
        [seqs, text, rows]: [usize; 3],
        (config, lower): (&Overrides, &Lower),
        progress: &Progress,
    ) -> Result<Self, Error> {
        let reading = progress.step("read model", Unit::Items, None);
        let sizes = [seqs as u64, text as u64, rows as u64, 0];
        let t = flux3::transformer(dir, sizes, config, lower.diffusers_manifest(dir, true))?;
        reading.finish();
        let built = (t.graph, t.weights, t.pins);
        let model = load_with(built, "transformer", lower, settings, progress)?;
        let (axes, theta, width) = (t.config.axes, t.config.theta, t.config.text_dim as usize);
        Ok(Self {
            model,
            axes,
            theta,
            width,
        })
    }

    /// Velocity at `t`, on the way to `next`.
    pub fn velocity(
        &mut self,
        latents: &[f32],
        text: &[f32],
        grid: [usize; 2],
        [t, next]: [f32; 2],
    ) -> Result<Vec<f32>, Error> {
        let rows = grid[0] * grid[1];
        let n = latents.len() / (rows * LATENT as usize);
        let words = text.len() / (n * self.width);
        let ids = positions_3(words, grid);
        let [cos, sin] = rope(self.axes, self.theta, &ids);
        let joint = vec![n, words + rows, cos.len() / ids.len()];
        let time = |t: f32| Tensor::f32(vec![n, TIME as usize], sinusoids(t).repeat(n));
        let inputs = [
            Tensor::f32(vec![n, rows, LATENT as usize], latents.to_vec()),
            Tensor::f32(vec![n, words, self.width], text.to_vec()),
            time(t),
            time(0.0),
            time(next),
            Tensor::f32(joint.clone(), cos.repeat(n)),
            Tensor::f32(joint, sin.repeat(n)),
        ];
        Ok(self.model.run(&inputs)?[0].floats()?.to_vec())
    }
}

/// Where the flow loop is, for a [`Hook`].
pub struct Step {
    pub index: usize,
    pub steps: usize,
    pub sigma: f32,
    /// The time this step moves to, which `after` may change.
    pub next: f32,
    /// Latent `[height, width]` tokens.
    pub grid: [usize; 2],
    /// Values per latent token.
    pub channels: usize,
}

/// Code that runs around each velocity call.
pub trait Hook {
    fn before(&mut self, step: &Step, latents: &mut [f32]) -> Result<(), Error>;
    fn after(
        &mut self,
        step: &mut Step,
        latents: &mut [f32],
        velocity: &mut [f32],
    ) -> Result<(), Error>;
}

/// Guided velocity: `neg` moved toward `pos` by `scale`.
pub(crate) fn guide(pos: &[f32], mut neg: Vec<f32>, scale: f32) -> Vec<f32> {
    for (b, p) in neg.iter_mut().zip(pos) {
        *b += scale * (p - *b);
    }
    neg
}

/// Euler steps from `x` over `sigmas`, through `velocity`.
pub(crate) fn euler(
    x: &mut [f32],
    sigmas: &mut [f32],
    grid: [usize; 2],
    mut hook: Option<&mut dyn Hook>,
    mut velocity: impl FnMut(&[f32], [f32; 2]) -> Result<Vec<f32>, Error>,
) -> Result<(), Error> {
    let steps = sigmas.len() - 1;
    let channels = x.len() / (grid[0] * grid[1]).max(1);
    for index in 0..steps {
        let (sigma, next) = (sigmas[index], sigmas[index + 1]);
        let mut step = Step {
            index,
            steps,
            sigma,
            next,
            grid,
            channels,
        };
        if let Some(hook) = hook.as_deref_mut() {
            hook.before(&step, x)?;
        }
        let mut v = velocity(x, [sigma, next])?;
        if let Some(hook) = hook.as_deref_mut() {
            hook.after(&mut step, x, &mut v)?;
            if !step.next.is_finite() {
                return Err(format!("step {index}: the hook set time {}", step.next).into());
            }
            sigmas[index + 1] = step.next;
        }
        x.iter_mut()
            .zip(&v)
            .for_each(|(x, v)| *x += (sigmas[index + 1] - sigma) * v);
    }
    Ok(())
}

/// Moves masked tokens on a straight path to known latents.
pub struct Hold {
    /// Whether each latent token is held.
    pub mask: Vec<bool>,
    /// Latents the held tokens end at.
    pub known: Vec<f32>,
    /// The first time and latents.
    start: (f32, Vec<f32>),
}

impl Hold {
    pub fn new(mask: Vec<bool>, known: Vec<f32>) -> Self {
        let start = (1.0, Vec::new());
        Self { mask, known, start }
    }
}

impl Hook for Hold {
    fn before(&mut self, step: &Step, latents: &mut [f32]) -> Result<(), Error> {
        if step.index == 0 {
            self.start = (step.sigma, latents.to_vec());
        }
        Ok(())
    }

    fn after(&mut self, step: &mut Step, _: &mut [f32], v: &mut [f32]) -> Result<(), Error> {
        let (sigma, start) = (self.start.0, &self.start.1);
        for (token, _) in self.mask.iter().enumerate().filter(|m| *m.1) {
            for i in token * step.channels..(token + 1) * step.channels {
                v[i] = (start[i] - self.known[i]) / sigma;
            }
        }
        Ok(())
    }
}

/// A script's `step` function as a [`Hook`].
pub struct Scripted(tessera_script::Script);

impl Scripted {
    /// The script at `path`.
    pub fn open(path: &Path) -> Result<Self, Error> {
        let script = tessera_script::Script::open(path, Default::default())?;
        let named = Self::new(script);
        named.map_err(|e| format!("{}: {e}", path.display()).into())
    }

    /// A loaded script. It must export `step`.
    pub fn new(mut script: tessera_script::Script) -> Result<Self, String> {
        match script.has("step") {
            true => Ok(Self(script)),
            false => Err("exports no function `step`".into()),
        }
    }

    /// Calls `step`, and returns what it gave back.
    fn call(&mut self, phase: &str, step: &Step, arrays: &mut [Array]) -> Result<Value, Error> {
        let context = serde_json::json!({
            "phase": phase,
            "index": step.index,
            "steps": step.steps,
            "sigma": step.sigma,
            "next": step.next,
            "height": step.grid[0],
            "width": step.grid[1],
            "side": step.grid[1],
            "channels": step.channels,
        });
        Ok(self.0.call("step", &context, arrays)?)
    }
}

impl Hook for Scripted {
    fn before(&mut self, step: &Step, latents: &mut [f32]) -> Result<(), Error> {
        // Each picture starts with fresh script state.
        if step.index == 0 {
            self.0.reset()?;
        }
        self.call("before", step, &mut [("latents", latents)])?;
        Ok(())
    }

    fn after(&mut self, step: &mut Step, x: &mut [f32], v: &mut [f32]) -> Result<(), Error> {
        let back = self.call("after", step, &mut [("latents", x), ("velocity", v)])?;
        if let Some(next) = back.get("next").and_then(Value::as_f64) {
            step.next = next as f32;
        }
        Ok(())
    }
}
