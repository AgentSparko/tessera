//! Qwen-Image 2.1: a prompt to a picture.

use crate::flow::{Lower, euler, guide, load_with};
use crate::klein::{Paint, Painting};
use crate::pictures::{neighbours, open_bf16_vae};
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
use tessera_engine::{Model, Settings, Tensor};
use tessera_tasks::Error;
use tessera_tasks::api::Image;
use tessera_tasks::worker::{Words, Worker};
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

/// VAE decoder, neighbour lists, latent count, output height and width.
struct Pictures(Model, Vec<Tensor>, usize, [usize; 2]);

impl Pictures {
    fn open(
        dir: &Path,
        settings: &Settings,
        grid: [usize; 2],
        (cfg, lower): (&Overrides, &Lower),
        progress: &Progress,
    ) -> Result<Self, Error> {
        let (graph, weights, sides) = vae_decoder(dir, grid.map(|n| n as u64), cfg)?;
        let model = open_bf16_vae(graph, weights, lower, settings, progress)?;
        let list = |&[h, w]: &[u64; 2]| {
            let [h, w] = [h as usize, w as usize];
            Tensor::u32(vec![h * w, TAPS as usize], neighbours([h, w]))
        };
        let out = sides.last().map_or([1, 1], |s| s.map(|n| n as usize));
        Ok(Self(
            model,
            sides.iter().map(list).collect(),
            grid[0] * grid[1],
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
            width: self.3[1],
            height: self.3[0],
            rgba,
        })
    }
}

/// Cached image axis coordinates and text K/V stacks.
struct TextKv([Tensor; 3], Tensor, Tensor);

fn cache_text(
    model: &mut Model,
    (text, width): (&[f32], usize),
    grid: [usize; 2],
) -> Result<TextKv, Error> {
    let (rows, words) = (grid[0] * grid[1], text.len() / width);
    let axes = ids(words, grid);
    let [t0, t1, t2] = axes
        .each_ref()
        .map(|a| Tensor::u32(vec![1, words], a[..words].to_vec()));
    let img_ids = axes.map(|a| Tensor::u32(vec![1, rows], a[words..].to_vec()));
    let txt = Tensor::f32(vec![1, words, width], text.to_vec());
    let zero = Tensor::f32(vec![1, TIME as usize], sinusoids(0.0));
    let out = model.run_entry_static(1, &[&txt, &zero, &t0, &t1, &t2], 0)?;
    let (layers, hidden) = (out.len() / 2, out[0].floats()?.len() / words);
    let stack = |slice: &[Tensor]| -> Result<Tensor, Error> {
        let mut flat = Vec::with_capacity(layers * words * hidden);
        for t in slice {
            flat.extend_from_slice(t.floats()?);
        }
        Ok(Tensor::f32(vec![layers, 1, words, hidden], flat))
    };
    Ok(TextKv(
        img_ids,
        stack(&out[..layers])?,
        stack(&out[layers..])?,
    ))
}

fn velocity(
    model: &mut Model,
    latents: &[f32],
    kv: &TextKv,
    rows: usize,
    t: f32,
    keep: usize,
) -> Result<Vec<f32>, Error> {
    let img = Tensor::f32(vec![1, rows, LATENT as usize], latents.to_vec());
    let time = Tensor::f32(vec![1, TIME as usize], sinusoids(t));
    let [i0, i1, i2] = &kv.0;
    let inputs = [i0, i1, i2, &kv.1, &kv.2, &img, &time];
    Ok(model.run_entry_static(2, &inputs, keep)?[0]
        .floats()?
        .to_vec())
}

/// The models, loaded once or per stage on small devices.
pub struct QwenImage {
    dir: PathBuf,
    settings: Settings,
    config: Overrides,
    lower: Lower,
    pipeline: Pipeline,
    schedule: Schedule,
    tokenizer: Hf,
    text: Option<Text>,
    flow: Option<Model>,
    pictures: Option<([usize; 2], Pictures)>,
    offload: bool,
    largest: usize,
    patch: usize,
}

impl QwenImage {
    fn open_text(&self, progress: &Progress) -> Result<Text, Error> {
        let step = progress.step("text encoder", Unit::Items, None);
        let dirs = [self.dir.join("text_encoder"), self.dir.join("processor")];
        let (layer, rows) = (self.pipeline.layer, self.pipeline.rows);
        let (cfg, sizes) = (&self.config.under("text_encoder"), [1, rows as u64]);
        let m = self.lower.diffusers_manifest(&self.dir, false);
        let paths = dirs.each_ref().map(PathBuf::as_path);
        let t = tapped(paths, sizes, &[layer], cfg, m)?;
        let (built, p) = ((t.graph, t.weights, t.pins), step.progress());
        let model = load_with(built, "text encoder", &self.lower, &self.settings, &p)?;
        let skip = t.tokenizer.encode_special(&system())?.len();
        step.finish();
        Ok(Text(model, t.tokenizer, skip, rows))
    }

    fn open_flow(&self, progress: &Progress) -> Result<Model, Error> {
        let step = progress.step("transformer", Unit::Items, None);
        let (rows, side) = (self.pipeline.rows as u64, self.largest as u64);
        let m = self.lower.diffusers_manifest(&self.dir, true);
        let built = transformer(&self.dir, [1, rows, side * side], &self.config, m)?;
        let p = step.progress();
        let model = load_with(built, "transformer", &self.lower, &self.settings, &p)?;
        step.finish();
        Ok(model)
    }

    /// The repository in `dir`, up to `largest` pixels a side.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        largest: usize,
        (config, lower): (Overrides, Lower),
        progress: &Progress,
    ) -> Result<Self, Error> {
        let sides = vae_config(&dir, [1, 1], 1, &config)?.sides();
        let patch = sides.last().map_or(1, |s| s[0] as usize);
        let largest = largest / patch;
        if largest == 0 {
            return Err("image size is smaller than one latent token".into());
        }
        let pipeline = config.read("pipeline", None, Pipeline::read)?;
        let schedule = schedule(&dir, &config)?;
        let tokenizer = Hf::open(&dir.join("processor/tokenizer.json"))?;
        let counting = tessera_engine::sizer::counting();
        let (offload, _) = tessera_engine::diffusers_offload(&dir, &settings);
        if offload && !settings.weight_streaming {
            return Err("qwen image needs --allow-weight-streaming on this device".into());
        }
        let mut qwen = Self {
            dir,
            settings,
            config,
            lower,
            pipeline,
            schedule,
            tokenizer,
            text: None,
            flow: None,
            pictures: None,
            offload,
            largest,
            patch,
        };
        if !offload {
            qwen.text = Some(qwen.open_text(progress)?);
            qwen.flow = Some(qwen.open_flow(progress)?);
        } else if counting {
            drop((qwen.open_text(progress)?, qwen.open_flow(progress)?));
        }
        if counting {
            let (d, s, p) = (&qwen.dir, &qwen.settings, (&qwen.config, &qwen.lower));
            drop(Pictures::open(d, s, [largest, largest], p, progress)?);
        }
        Ok(qwen)
    }

    /// A picture of `grid` (`[height, width]`) latent tokens from `noise`.
    pub fn paint(&mut self, prompt: &str, grid: [usize; 2], noise: &[f32]) -> Result<Image, Error> {
        let [h, w] = grid;
        let max_side = self.largest.saturating_mul(2);
        let rows = (h > 0 && w > 0 && h <= max_side && w <= max_side)
            .then(|| h.checked_mul(w))
            .flatten()
            .filter(|&r| r <= self.largest.saturating_mul(self.largest));
        let Some(rows) = rows.filter(|&r| noise.len() == r * LATENT as usize) else {
            return Err(format!("{} noise values for {h}x{w} tokens", noise.len()).into());
        };
        let (quiet, guidance) = (Progress::default(), self.pipeline.guidance);
        if self.offload {
            (self.flow, self.pictures) = (None, None);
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
        let mut times = self.schedule.times(rows, self.pipeline.steps);
        let flow = match &mut self.flow {
            Some(f) => f,
            None => self.flow.insert(self.open_flow(&quiet)?),
        };
        let pos_kv = cache_text(flow, (&text.0, text.1), grid)?;
        let neg_kv = neg
            .as_ref()
            .map(|(n, w)| cache_text(flow, (n, *w), grid))
            .transpose()?;
        flow.clear_static();
        let keep = if neg_kv.is_none() { 5 } else { 0 };
        let mut x = noise.to_vec();
        let field = |x: &[f32], [t, _]: [f32; 2]| {
            let pos = velocity(flow, x, &pos_kv, rows, t, keep)?;
            match &neg_kv {
                Some(neg) => Ok(guide(&pos, velocity(flow, x, neg, rows, t, 0)?, guidance)),
                None => Ok(pos),
            }
        };
        euler(&mut x, &mut times, grid, None, field)?;
        if self.offload {
            self.flow = None;
        }
        if self.pictures.as_ref().is_none_or(|(g, _)| *g != grid) {
            self.pictures = None;
            let pair = (&self.config, &self.lower);
            let p = Pictures::open(&self.dir, &self.settings, grid, pair, &quiet)?;
            self.pictures = Some((grid, p));
        }
        let image = self.pictures.as_mut().expect("vae").1.decode(&x)?;
        if self.offload {
            self.pictures = None;
        }
        Ok(image)
    }
}

impl Painting<QwenImage> {
    /// Opens the pipeline on a new thread.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        largest: usize,
        (config, lower): (Overrides, Lower),
        progress: Progress,
    ) -> Result<Self, Error> {
        Worker::spawn(move || {
            let qwen = QwenImage::open(dir, settings, largest, (config, lower), &progress)?;
            progress.note("qwen image loaded");
            Ok(qwen)
        })
        .map(Painting)
    }
}

impl Words for QwenImage {
    fn words(&self) -> &Hf {
        &self.tokenizer
    }
}

impl Paint for QwenImage {
    // Pictures are a multiple of two tokens.
    const STEP: usize = 2;
    const WIDTH: usize = LATENT as usize;
    const RECTANGULAR: bool = true;

    fn extent(&self) -> [usize; 3] {
        [self.patch, self.largest, 1024]
    }

    fn picture(&mut self, prompt: &str, grid: [usize; 2], noise: &[f32]) -> Result<Image, Error> {
        self.paint(prompt, grid, noise)
    }
}
