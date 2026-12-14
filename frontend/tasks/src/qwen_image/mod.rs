//! Qwen-Image 2.1: a prompt to a picture.

use crate::Error;
use crate::api::Image;
use crate::flow::load;
use crate::klein::{Paint, weight_bytes};
use crate::pictures::neighbours;
use crate::worker::Worker;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use tessera_bundle::Overrides;
use tessera_bundle::family::qwen_image::{schedule, transformer};
use tessera_bundle::family::qwen_image_vae::{config as vae_config, decoder as vae_decoder};
use tessera_bundle::taps::tapped;
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::qwen_image::host::{
    Pipeline, Schedule, causal_lists, ids, prompt, rgba_bytes, sinusoids, system,
};
use tessera_engine::qwen_image::{LATENT, TIME};
use tessera_engine::vae::TAPS;
use tessera_engine::{Model, Recipe, Settings, Tensor};
use tessera_tokenize::hf::Hf;

/// Text encoder, tokenizer, dropped system rows, max prompt rows.
struct Text(Model, Hf, usize, usize);

impl Text {
    fn encode(&mut self, text: &str) -> Result<(Vec<f32>, usize), Error> {
        let ids = self.1.encode_special(&prompt(text))?;
        let n = ids.len();
        if n <= self.2 || n > self.3 {
            return Err(format!("prompt takes {n} rows (max {})", self.3).into());
        }
        let inputs = [
            Tensor::u32(vec![1, n], ids),
            Tensor::u32(vec![1, n], (0..n as u32).collect()),
            Tensor::u32(vec![1, n, n], causal_lists(n)),
        ];
        let out = self.0.run(&inputs)?[0].floats()?.to_vec();
        let width = out.len() / n;
        Ok((out[self.2 * width..].to_vec(), width))
    }
}

/// VAE decoder, neighbour lists, latent count, pixel side.
struct Pictures(Model, Vec<Tensor>, usize, usize);

impl Pictures {
    fn open(dir: &Path, settings: &Settings, side: usize, cfg: &Overrides) -> Result<Self, Error> {
        let (graph, weights, sides) = vae_decoder(dir, side as u64, cfg)?;
        let mut model = Model::open(graph, &Recipe::default(), settings)?;
        model.load(&weights)?;
        let list = |&[s, _]: &[u64; 2]| {
            Tensor::u32(
                vec![(s * s) as usize, TAPS as usize],
                neighbours(s as usize),
            )
        };
        let out = sides.last().map_or(1, |s| s[0] as usize);
        Ok(Self(
            model,
            sides.iter().map(list).collect(),
            side * side,
            out,
        ))
    }

    fn decode(&mut self, tokens: &[f32]) -> Result<Image, Error> {
        let mut inputs = vec![Tensor::f32(
            vec![1, self.2, tokens.len() / self.2],
            tokens.to_vec(),
        )];
        inputs.extend(self.1.iter().cloned());
        let rgba = rgba_bytes(self.0.run(&inputs)?[0].floats()?);
        Ok(Image {
            width: self.3,
            height: self.3,
            rgba,
        })
    }
}

fn velocity(
    model: &mut Model,
    latents: &[f32],
    (text, width): (&[f32], usize),
    side: usize,
    t: f32,
) -> Result<Vec<f32>, Error> {
    let (rows, words) = (side * side, text.len() / width);
    let time = |t| Tensor::f32(vec![1, TIME as usize], sinusoids(t));
    let mut inputs = vec![
        Tensor::f32(vec![1, rows, LATENT as usize], latents.to_vec()),
        Tensor::f32(vec![1, words, width], text.to_vec()),
        time(t),
        time(0.0),
    ];
    for axis in ids(words, [side, side]) {
        inputs.push(Tensor::u32(vec![1, words + rows], axis));
    }
    Ok(model.run(&inputs)?[0].floats()?.to_vec())
}

/// The models, loaded once or per stage on small devices.
pub struct QwenImage {
    dir: PathBuf,
    settings: Settings,
    config: Overrides,
    pipeline: Pipeline,
    schedule: Schedule,
    tokenizer: Hf,
    text: Option<Text>,
    flow: Option<Model>,
    pictures: HashMap<usize, Pictures>,
    offload: bool,
    largest: usize,
    patch: usize,
}

impl QwenImage {
    fn open_text(&self, progress: &Progress) -> Result<Text, Error> {
        let step = progress.step("text encoder", Unit::Items, None);
        let dirs = [self.dir.join("text_encoder"), self.dir.join("processor")];
        let (layer, rows) = (self.pipeline.layer, self.pipeline.rows);
        let t = tapped(
            dirs.each_ref().map(PathBuf::as_path),
            [1, rows as u64],
            &[layer],
            &self.config.under("text_encoder"),
        )?;
        let (settings, shown) = (&self.settings, step.progress());
        let model = load((t.graph, t.weights, t.pins), settings, &shown)?;
        let skip = t.tokenizer.encode_special(&system())?.len();
        step.finish();
        Ok(Text(model, t.tokenizer, skip, rows))
    }

    fn open_flow(&self, progress: &Progress) -> Result<Model, Error> {
        let step = progress.step("transformer", Unit::Items, None);
        let (rows, side) = (self.pipeline.rows as u64, self.largest as u64);
        let built = transformer(&self.dir, [1, rows, side * side], &self.config)?;
        let model = load(built, &self.settings, &step.progress())?;
        step.finish();
        Ok(model)
    }

    /// The repository in `dir`, up to `largest` pixels a side.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        largest: usize,
        config: Overrides,
        progress: &Progress,
    ) -> Result<Self, Error> {
        let patch = vae_config(&dir, [1, 1], 1, &config)?
            .sides()
            .last()
            .map_or(1, |s| s[0] as usize);
        let largest = largest / patch;
        if largest == 0 {
            return Err("image size is smaller than one latent token".into());
        }
        let pipeline = config.read("pipeline", None, Pipeline::read)?;
        let schedule = schedule(&dir, &config)?;
        let tokenizer = Hf::open(&dir.join("processor/tokenizer.json"))?;
        let (counting, platform, bytes) = (
            tessera_engine::sizer::counting(),
            tessera_engine::sizer::platform(&settings),
            weight_bytes(&dir),
        );
        let offload =
            platform.integrated && bytes > 0 && platform.memory <= bytes.saturating_mul(2);
        if offload && !settings.weight_streaming {
            return Err("qwen image needs --allow-weight-streaming on this device".into());
        }
        let mut qwen = Self {
            dir,
            settings,
            config,
            pipeline,
            schedule,
            tokenizer,
            text: None,
            flow: None,
            pictures: HashMap::new(),
            offload,
            largest,
            patch,
        };
        if !offload {
            (qwen.text, qwen.flow) = (
                Some(qwen.open_text(progress)?),
                Some(qwen.open_flow(progress)?),
            );
        } else if counting {
            drop((qwen.open_text(progress)?, qwen.open_flow(progress)?));
        }
        if counting {
            drop(Pictures::open(
                &qwen.dir,
                &qwen.settings,
                largest,
                &qwen.config,
            )?);
        }
        Ok(qwen)
    }

    /// A picture `patch * side` pixels a side, from `noise` latents.
    pub fn paint(&mut self, prompt: &str, side: usize, noise: &[f32]) -> Result<Image, Error> {
        let rows = side * side;
        if side == 0 || side > self.largest || noise.len() != rows * LATENT as usize {
            return Err(format!("{} noise values for {rows} tokens", noise.len()).into());
        }
        let (quiet, guidance) = (Progress::default(), self.pipeline.guidance);
        if self.offload {
            (self.flow, _) = (None, self.pictures.clear());
        }
        let stage = match &mut self.text {
            Some(t) => t,
            None => self.text.insert(self.open_text(&quiet)?),
        };
        let (text, neg) = (
            stage.encode(prompt)?,
            (guidance > 1.0).then(|| stage.encode("")).transpose()?,
        );
        if self.offload {
            self.text = None;
        }
        let times = self.schedule.times(rows, self.pipeline.steps);
        let flow = match &mut self.flow {
            Some(f) => f,
            None => self.flow.insert(self.open_flow(&quiet)?),
        };
        let mut x = noise.to_vec();
        for w in times.windows(2) {
            let mut v = velocity(flow, &x, (&text.0, text.1), side, w[0])?;
            if let Some((rows, width)) = &neg {
                let base = velocity(flow, &x, (rows, *width), side, w[0])?;
                v.iter_mut()
                    .zip(&base)
                    .for_each(|(v, b)| *v = b + guidance * (*v - b));
            }
            let dt = w[1] - w[0];
            x.iter_mut().zip(&v).for_each(|(x, v)| *x += dt * v);
        }
        if self.offload {
            self.flow = None;
        }
        if !self.pictures.contains_key(&side) {
            let p = Pictures::open(&self.dir, &self.settings, side, &self.config)?;
            self.pictures.insert(side, p);
        }
        let image = self.pictures.get_mut(&side).expect("vae").decode(&x)?;
        if self.offload {
            self.pictures.clear();
        }
        Ok(image)
    }
}

impl Worker<QwenImage> {
    /// Opens the pipeline on a new thread.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        largest: usize,
        config: Overrides,
        progress: Progress,
    ) -> Result<Self, Error> {
        Worker::spawn(move || {
            let qwen = QwenImage::open(dir, settings, largest, config, &progress)?;
            progress.note("qwen image loaded");
            Ok(qwen)
        })
    }
}

impl Paint for QwenImage {
    // Pictures are a multiple of two tokens.
    const STEP: usize = 2;
    const WIDTH: usize = LATENT as usize;

    fn extent(&self) -> [usize; 3] {
        [self.patch, self.largest, 1024]
    }

    fn words(&self) -> &Hf {
        &self.tokenizer
    }

    fn picture(&mut self, prompt: &str, side: usize, noise: &[f32]) -> Result<Image, Error> {
        self.paint(prompt, side, noise)
    }
}
