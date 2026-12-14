//! Qwen-Image 2.1: a prompt to a picture.

use crate::Error;
use crate::api::Image;
use crate::flow::{euler, guide, load};
use crate::klein::Paint;
use crate::pictures::neighbours;
use crate::worker::{Words, Worker};
use std::path::{Path, PathBuf};
use tessera_bundle::Overrides;
use tessera_bundle::family::qwen_image::{schedule, transformer};
use tessera_bundle::family::qwen_image_vae::{config as vae_config, decoder as vae_decoder};
use tessera_bundle::taps::tapped;
use tessera_engine::form::BF16_FORM;
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::qwen_image::host::{
    Pipeline, Schedule, causal_lists, ids, prompt, rgba_bytes, sinusoids, system,
};
use tessera_engine::qwen_image::{LATENT, TIME};
use tessera_engine::vae::TAPS;
use tessera_engine::{Compute, Model, PathSeg, Pins, Recipe, Settings, Tensor, Weight};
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
        let (graph, mut weights, sides) = vae_decoder(dir, side as u64, cfg)?;
        let mut pins = Pins::default().activations(BF16_FORM);
        for (meta, weight) in graph.weights.iter().zip(&mut weights) {
            if meta.ty.shape.0.len() >= 2
                && let Weight::Floats(tensor) = weight
            {
                let name = PathSeg::dotted(&meta.path);
                let packed = BF16_FORM.pack(tensor.floats()?);
                *weight = Weight::Packed(BF16_FORM, packed);
                pins = pins.pin(&name, BF16_FORM);
            }
        }
        let recipe = Recipe {
            pins,
            compute: Compute::Bf16,
            ..Recipe::default()
        };
        let mut model = Model::open(graph, &recipe, settings)?;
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

/// Cached image axis coordinates and text K/V stacks.
struct TextKv([Tensor; 3], Tensor, Tensor);

fn cache_text(
    model: &mut Model,
    (text, width): (&[f32], usize),
    side: usize,
) -> Result<TextKv, Error> {
    let (rows, words) = (side * side, text.len() / width);
    let axes = ids(words, [side, side]);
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
    side: usize,
    t: f32,
    keep: usize,
) -> Result<Vec<f32>, Error> {
    let img = Tensor::f32(vec![1, side * side, LATENT as usize], latents.to_vec());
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
    pipeline: Pipeline,
    schedule: Schedule,
    tokenizer: Hf,
    text: Option<Text>,
    flow: Option<Model>,
    pictures: Option<(usize, Pictures)>,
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
        let counting = tessera_engine::sizer::counting();
        let (offload, _) = tessera_engine::diffusers_offload(&dir, &settings);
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
            pictures: None,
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
        let pos_kv = cache_text(flow, (&text.0, text.1), side)?;
        let neg_kv = neg
            .as_ref()
            .map(|(n, w)| cache_text(flow, (n, *w), side))
            .transpose()?;
        flow.clear_static();
        let keep = if neg_kv.is_none() { 5 } else { 0 };
        let mut x = noise.to_vec();
        let field = |x: &[f32], [t, _]: [f32; 2]| {
            let pos = velocity(flow, x, &pos_kv, side, t, keep)?;
            match &neg_kv {
                Some(neg) => Ok(guide(&pos, velocity(flow, x, neg, side, t, 0)?, guidance)),
                None => Ok(pos),
            }
        };
        euler(&mut x, &mut times, side, None, field)?;
        if self.offload {
            self.flow = None;
        }
        if self.pictures.as_ref().is_none_or(|(s, _)| *s != side) {
            self.pictures = None;
            let p = Pictures::open(&self.dir, &self.settings, side, &self.config)?;
            self.pictures = Some((side, p));
        }
        let image = self.pictures.as_mut().expect("vae").1.decode(&x)?;
        if self.offload {
            self.pictures = None;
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

impl Words for QwenImage {
    fn words(&self) -> &Hf {
        &self.tokenizer
    }
}

impl Paint for QwenImage {
    // Pictures are a multiple of two tokens.
    const STEP: usize = 2;
    const WIDTH: usize = LATENT as usize;

    fn extent(&self) -> [usize; 3] {
        [self.patch, self.largest, 1024]
    }

    fn picture(&mut self, prompt: &str, side: usize, noise: &[f32]) -> Result<Image, Error> {
        self.paint(prompt, side, noise)
    }
}
