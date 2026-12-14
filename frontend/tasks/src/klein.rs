//! FLUX.2 klein: a prompt to a picture.

use crate::Error;
use crate::api::{GenerateImage, Image, Sizes, Tokens};
use crate::features::Features;
use crate::flow::{Flow, Flow3, Hook, Scripted, euler};
use crate::pictures::Pictures;
use crate::worker::Worker;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::path::{Path, PathBuf};
use tessera_bundle::family::vae;
use tessera_bundle::{LoraSpec, Overrides};
use tessera_engine::Settings;
use tessera_engine::progress::{Progress, Unit};
use tessera_tokenize::hf::Hf;

/// Channels per latent token.
const LATENT: usize = tessera_engine::flux2::LATENT as usize;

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
pub(crate) fn shifted(shift: f64, steps: usize) -> Vec<f32> {
    let mut out: Vec<f32> = (0..steps)
        .map(|i| 1.0 - i as f64 * (1.0 - 1.0 / steps as f64) / (steps - 1).max(1) as f64)
        .map(|s| (shift / (shift + (1.0 / s - 1.0))) as f32)
        .collect();
    out.push(0.0);
    out
}

/// Times for `tokens` rows, by diffusers' fitted shift.
pub(crate) fn sigmas(tokens: usize, steps: usize) -> Vec<f32> {
    shifted(mu(tokens, steps).exp(), steps)
}

/// Standard normal values from a seed, by Box-Muller.
pub fn noise(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut uniform = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let one = |u: &mut dyn FnMut() -> f64| {
        let (r, a) = ((-2.0 * u().ln()).sqrt(), std::f64::consts::TAU * u());
        (r * a.cos()) as f32
    };
    (0..n).map(|_| one(&mut uniform)).collect()
}

/// Which FLUX generation the transformer is.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Two,
    Three,
}

/// The recipe's `[config.pipeline]` table.
#[derive(Clone)]
struct Pipeline {
    kind: Kind,
    /// The text model's layers the transformer reads.
    layers: Vec<u64>,
    /// Text rows each prompt pads to, at most.
    rows: usize,
    steps: usize,
    /// Classifier-free guidance scale (`1.0` disables CFG).
    guidance: f32,
    /// FLUX.3's constant time shift.
    shift: f64,
    /// FLUX.3 prompts pad to a multiple of this.
    multiple: usize,
}

fn is_distilled(dir: &Path, config: &Overrides) -> bool {
    let index = dir.join("model_index.json");
    let path = index.is_file().then_some(index.as_path());
    config
        .read("model_index.json", path, |k| k.or(&["is_distilled"], false))
        .unwrap_or(false)
}

/// The transformer class names the generation.
fn kind(dir: &Path, config: &Overrides) -> Result<Kind, Error> {
    const FILE: &str = "transformer/config.json";
    let path = dir.join(FILE);
    let class = config.read(FILE, Some(&path), |k| k.need::<String>(&["_class_name"]))?;
    Ok(match class.as_str() {
        "Flux3Transformer2DModel" => Kind::Three,
        _ => Kind::Two,
    })
}

impl Pipeline {
    fn read(dir: &Path, config: &Overrides) -> Result<Self, Error> {
        let kind = kind(dir, config)?;
        let distilled = kind == Kind::Three || is_distilled(dir, config);
        let default_steps = match (kind, distilled) {
            (Kind::Three, _) => 16,
            (_, true) => 4,
            _ => 50,
        };
        let default_guidance = if distilled { 1.0 } else { 4.0 };
        let layers = match kind {
            Kind::Two => vec![9, 18, 27],
            Kind::Three => (1..=8).map(|i| 4 * i).collect(),
        };
        let rows = if kind == Kind::Two { 512 } else { 1024 };
        let read = config.read("pipeline", None, |k| Pipeline {
            kind,
            layers: k.or(&["text_layers"], layers),
            rows: k.or(&["text_rows"], rows),
            steps: k.or(&["steps"], default_steps),
            guidance: k.or(&["guidance"], default_guidance),
            shift: k.or(&["shift"], 6.93),
            multiple: k.or(&["text_multiple"], 80),
        });
        let pipeline = read.map_err(|e| format!("klein [config.pipeline]:\n{e}"))?;
        if kind == Kind::Three && pipeline.guidance != 1.0 {
            return Err("klein [config.pipeline]: FLUX.3 runs without guidance".into());
        }
        Ok(pipeline)
    }
}

/// The transformer of either generation.
enum Field {
    Two(Flow),
    Three(Flow3),
}

impl Field {
    fn velocity(
        &mut self,
        x: &[f32],
        text: &[f32],
        side: usize,
        at: [f32; 2],
    ) -> Result<Vec<f32>, Error> {
        match self {
            Field::Two(f) => f.velocity(x, text, side, at[0]),
            Field::Three(f) => f.velocity(x, text, side, at),
        }
    }
}

/// The folder holding the tokenizer.
fn words(dir: &Path) -> PathBuf {
    let own = dir.join("tokenizer");
    if own.is_dir() {
        own
    } else {
        dir.join("text_encoder")
    }
}

/// Total safetensors bytes across text encoder, transformer and VAE.
pub(crate) fn weight_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    for sub in ["text_encoder", "transformer", "vae"] {
        let Ok(entries) = std::fs::read_dir(dir.join(sub)) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "safetensors")
                && let Ok(meta) = entry.metadata()
            {
                total = total.saturating_add(meta.len());
            }
        }
    }
    total
}

/// The models, loaded once or per stage on small devices.
pub struct Klein {
    /// The diffusers repository, in Hugging Face's layout.
    dir: PathBuf,
    settings: Settings,
    config: Overrides,
    loras: Vec<LoraSpec>,
    pipeline: Pipeline,
    tokenizer: Hf,
    features: Option<Features>,
    flow: Option<Field>,
    pictures: HashMap<usize, Pictures>,
    /// Drop earlier stages between encode, flow, and decode.
    offload: bool,
    /// Latent tokens a side, at most.
    largest: usize,
    /// Pixels a side per latent token.
    patch: usize,
    pub steps: usize,
    /// Runs around each velocity call.
    pub hook: Option<Box<dyn Hook>>,
}

impl Klein {
    fn open_features(&self, progress: &Progress) -> Result<Features, Error> {
        let words = [self.dir.join("text_encoder"), words(&self.dir)];
        let encoding = progress.step("text encoder", Unit::Items, None);
        let seqs = if self.pipeline.guidance > 1.0 { 2 } else { 1 };
        let mut features = Features::open(
            words.each_ref().map(|d| d.as_path()),
            &self.settings,
            &self.pipeline.layers,
            [seqs, self.pipeline.rows],
            &self.config.under("text_encoder"),
            &encoding.progress(),
        )?;
        encoding.finish();
        if self.pipeline.kind == Kind::Three {
            features.multiple = Some(self.pipeline.multiple);
            // The reference model gives pad rows position one.
            features.pad_position = Some(1);
        }
        Ok(features)
    }

    fn open_flow(&self, progress: &Progress) -> Result<Field, Error> {
        let sizes = [1, self.pipeline.rows, self.largest * self.largest];
        let flowing = progress.step("transformer", Unit::Items, None);
        let (dir, settings, config) = (&self.dir, &self.settings, &self.config);
        let flow = match self.pipeline.kind {
            Kind::Two => {
                let loras = &self.loras;
                Field::Two(Flow::open(
                    dir,
                    settings,
                    sizes,
                    config,
                    loras,
                    &flowing.progress(),
                )?)
            }
            Kind::Three => Field::Three(Flow3::open(
                dir,
                settings,
                sizes,
                config,
                &flowing.progress(),
            )?),
        };
        flowing.finish();
        Ok(flow)
    }

    /// The repository in `dir`, up to `largest` pixels a side.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        largest: usize,
        config: Overrides,
        loras: Vec<LoraSpec>,
        progress: &Progress,
    ) -> Result<Self, Error> {
        let patch = vae::config(&dir, [1, 1], &config)?.scale() as usize;
        let largest = largest / patch;
        let pipeline = Pipeline::read(&dir, &config)?;
        if pipeline.kind == Kind::Three && !loras.is_empty() {
            return Err("FLUX.3 klein rejects LoRA adapters".into());
        }
        let tokenizer = Hf::open(&words(&dir).join("tokenizer.json"))?;
        let counting = tessera_engine::sizer::counting();
        let platform = tessera_engine::sizer::platform(&settings);
        let bytes = weight_bytes(&dir);
        let offload =
            platform.integrated && bytes > 0 && platform.memory <= bytes.saturating_mul(2);
        if offload && !settings.weight_streaming {
            let memory = platform.memory;
            let why = format!(
                "klein keeps one stage loaded on a device with {memory} bytes. \
                 --allow-weight-streaming loads each stage per picture"
            );
            return Err(why.into());
        }
        let steps = pipeline.steps;
        let mut klein = Self {
            dir,
            settings,
            config,
            loras,
            pipeline,
            tokenizer,
            features: None,
            flow: None,
            pictures: HashMap::new(),
            offload,
            largest,
            patch,
            steps,
            hook: None,
        };
        if offload {
            if counting {
                drop(klein.open_features(progress)?);
                drop(klein.open_flow(progress)?);
                drop(Pictures::open(
                    &klein.dir,
                    &klein.settings,
                    [largest, 1],
                    &klein.config,
                )?);
            }
        } else {
            klein.features = Some(klein.open_features(progress)?);
            klein.flow = Some(klein.open_flow(progress)?);
            if counting {
                let _ = Pictures::open(&klein.dir, &klein.settings, [largest, 1], &klein.config)?;
            }
        }
        Ok(klein)
    }

    /// The text model's tokenizer.
    pub fn tokenizer(&self) -> &Hf {
        &self.tokenizer
    }

    /// A picture `patch * side` pixels a side, from `noise` latents.
    pub fn paint(&mut self, prompt: &str, side: usize, noise: &[f32]) -> Result<Image, Error> {
        let rows = side * side;
        if side > self.largest || noise.len() != rows * LATENT {
            return Err(format!("{} noise values for {rows} tokens", noise.len()).into());
        }
        let quiet = Progress::default();
        if self.offload {
            self.flow = None;
            self.pictures.clear();
        }
        let guidance = self.pipeline.guidance;
        let encode = |f: &mut Features| -> Result<(Vec<f32>, Option<Vec<f32>>), Error> {
            if guidance > 1.0 {
                let mut both = f.encode(&[prompt, ""])?;
                let neg = both.remove(1);
                return Ok((both.remove(0), Some(neg)));
            }
            Ok((f.encode(&[prompt])?.remove(0), None))
        };
        let (text, neg) = match &mut self.features {
            Some(f) => encode(f)?,
            None => {
                let mut f = self.open_features(&quiet)?;
                let pair = encode(&mut f)?;
                if !self.offload {
                    self.features = Some(f);
                }
                pair
            }
        };
        if self.offload {
            self.features = None;
        }
        let mut x = noise.to_vec();
        let mut times = match self.pipeline.kind {
            Kind::Two => sigmas(rows, self.steps),
            Kind::Three => shifted(self.pipeline.shift, self.steps),
        };
        let flow = match &mut self.flow {
            Some(f) => f,
            None => self.flow.insert(self.open_flow(&quiet)?),
        };
        let hook = self.hook.as_mut().map(|h| h.as_mut() as &mut dyn Hook);
        let velocity = |x: &[f32], at| {
            let pos = flow.velocity(x, &text, side, at)?;
            let Some(neg) = &neg else {
                return Ok(pos);
            };
            let mut base = flow.velocity(x, neg, side, at)?;
            for (b, p) in base.iter_mut().zip(&pos) {
                *b += guidance * (p - *b);
            }
            Ok(base)
        };
        euler(&mut x, &mut times, side, hook, velocity)?;
        if self.offload {
            self.flow = None;
        }
        let pictures = match self.pictures.entry(side) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(Pictures::open(
                &self.dir,
                &self.settings,
                [side, 1],
                &self.config,
            )?),
        };
        let image = pictures.decode(&x)?.remove(0);
        if self.offload {
            self.pictures.clear();
        }
        Ok(image)
    }
}

impl Worker<Klein> {
    /// Opens klein on a new thread, with a step script.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        largest: usize,
        config: Overrides,
        loras: Vec<LoraSpec>,
        script: Option<PathBuf>,
        progress: Progress,
    ) -> Result<Self, Error> {
        Worker::spawn(move || {
            // The script runtime is not `Send`, so it opens here.
            let hook = script.as_deref().map(Scripted::open).transpose()?;
            let mut klein = Klein::open(dir, settings, largest, config, loras, &progress)?;
            klein.hook = hook.map(|h| Box::new(h) as Box<dyn Hook>);
            progress.note("klein loaded");
            Ok(klein)
        })
    }
}

/// A pipeline that paints square pictures from prompts.
pub(crate) trait Paint: 'static {
    /// Pixels a token, most tokens a side, default size.
    fn extent(&self) -> [usize; 3];
    /// Tokens a side per size step.
    const STEP: usize;
    /// Values per latent token.
    const WIDTH: usize;
    fn words(&self) -> &Hf;
    fn picture(&mut self, prompt: &str, side: usize, noise: &[f32]) -> Result<Image, Error>;
}

impl Paint for Klein {
    const STEP: usize = 1;
    const WIDTH: usize = LATENT;

    fn extent(&self) -> [usize; 3] {
        [self.patch, self.largest, 512]
    }

    fn words(&self) -> &Hf {
        self.tokenizer()
    }

    fn picture(&mut self, prompt: &str, side: usize, noise: &[f32]) -> Result<Image, Error> {
        self.paint(prompt, side, noise)
    }
}

impl<T: Paint> GenerateImage for Worker<T> {
    fn sizes(&self) -> Sizes {
        let [patch, largest, size] = self.run(|p| p.extent()).unwrap_or([1; 3]);
        let largest = largest * patch;
        Sizes {
            step: patch * T::STEP,
            largest,
            default: largest.min(size),
        }
    }

    fn generate(
        &self,
        prompt: &str,
        n: usize,
        seed: u32,
        size: usize,
    ) -> Result<Vec<Image>, Error> {
        let prompt = prompt.to_string();
        self.run(move |p| {
            let side = size / p.extent()[0];
            let one = |i: usize| noise(u64::from(seed) + i as u64, side * side * T::WIDTH);
            (0..n).map(|i| p.picture(&prompt, side, &one(i))).collect()
        })?
    }
}

impl<T: Paint> Tokens for Worker<T> {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        let text = text.to_string();
        self.run(move |p| p.words().encode_special(&text))?
    }

    fn decode(&self, ids: &[u32]) -> String {
        let ids = ids.to_vec();
        self.run(move |p| p.words().decode(&ids))
            .unwrap_or_default()
    }
}
