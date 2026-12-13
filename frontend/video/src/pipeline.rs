//! MiniMax-H3: a prompt to video frames and a stereo soundtrack.

use std::path::{Path, PathBuf};
use tessera_bundle::Overrides;
use tessera_bundle::family::{minimax_h3, minimax_h3_audio, minimax_h3_vae};
use tessera_bundle::taps::tapped;
use tessera_engine::minimax_h3::decode::{Cube, Vae};
use tessera_engine::minimax_h3::plan::{self, Clip};
use tessera_engine::minimax_h3::{Config, rope_tables, vae};
use tessera_engine::progress::Progress;
use tessera_engine::{Model, Recipe, Settings, Tensor};
use tessera_tasks::Error;
use tessera_tasks::api::{Image, Video, VideoRequest};
use tessera_tokenize::hf::Hf;

/// Latent frames, and rows a prompt may add, for the model's own default clip.
const FRAMES: usize = 124;
/// The width of a timestep's sinusoids.
const TIME: usize = 256;
/// Samples one audio latent frame spans.
const HOP: usize = 800;
/// Samples a second.
const RATE: u32 = 32_000;

/// The recipe's `[config.pipeline]` table.
struct Knobs {
    steps: usize,
    /// Time shifts of the video and audio schedules.
    shifts: [f32; 2],
    /// Pixels the short side aims at, and the most pixels in a frame.
    canvas: [u64; 2],
    /// The decoder layer whose rows condition the transformer.
    layer: u64,
    /// The shortest and longest clip, in seconds.
    seconds: [f64; 2],
}

impl Knobs {
    fn read(config: &Overrides) -> Result<Self, Error> {
        let read = config.read("pipeline", None, |k| Knobs {
            steps: k.or(&["steps"], 50),
            shifts: [k.or(&["video_shift"], 12.0), k.or(&["audio_shift"], 3.0)],
            canvas: [k.or(&["short_edge"], 768), k.or(&["max_pixels"], 768 * 1344)],
            layer: k.or(&["text_layer"], 50),
            seconds: [k.or(&["min_seconds"], 5.0), k.or(&["max_seconds"], 15.0)],
        });
        read.map_err(|e| format!("minimax-h3 [config.pipeline]:\n{e}").into())
    }
}

pub struct Pipeline {
    dir: PathBuf,
    settings: Settings,
    config: Overrides,
    knobs: Knobs,
    tokenizer: Hf,
    vae: Vae,
    /// The transformer's `[t, h, w]` patch.
    patch: [usize; 3],
    /// Mean and standard deviation of each audio latent channel.
    audio: [Vec<f32>; 2],
}

/// The recipe's `file` under `dir`, read by `build`.
fn read<T>(
    config: &Overrides,
    dir: &Path,
    file: &str,
    build: impl FnOnce(&mut tessera_engine::keys::Keys) -> T,
) -> Result<T, Error> {
    config.read(file, Some(&dir.join(file)), build)
}

/// A runner for `graph` with `weights` loaded.
fn open(
    graph: tessera_engine::Graph,
    weights: &[tessera_engine::Weight],
    pins: tessera_engine::Pins,
    settings: &Settings,
) -> Result<Model, Error> {
    let recipe = Recipe {
        pins,
        ..Recipe::default()
    };
    let mut model = Model::open(graph, &recipe, settings)?;
    model.load(weights)?;
    Ok(model)
}

impl Pipeline {
    /// The repository in `dir`.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        config: Overrides,
        progress: &Progress,
    ) -> Result<Self, Error> {
        let knobs = Knobs::read(&config)?;
        let tokenizer = Hf::open(&dir.join("tokenizer/tokenizer.json"))?;
        let vae = read(&config, &dir, "vae/config.json", Vae::read)?;
        let patch: Vec<usize> = read(&config, &dir, "transformer/config.json", |k| {
            k.need(&["patch_size"])
        })?;
        let [mean, std] = read(&config, &dir, "audio_vae/config.json", |k| {
            [k.need(&["latents_mean"]), k.need(&["latents_std"])]
        })?;
        let patch: [usize; 3] = patch.try_into().map_err(|_| "a 3-axis `patch_size`")?;
        if patch[0] != 1 {
            return Err("the transformer patches over one latent frame".into());
        }
        progress.note("minimax-h3 ready");
        Ok(Self {
            dir,
            settings,
            config,
            knobs,
            tokenizer,
            vae,
            patch,
            audio: [mean, std],
        })
    }

    /// Rows of the conditioning layer for `ids`, `[ids.len(), width]`.
    fn encode(&self, ids: &[u32]) -> Result<Vec<f32>, Error> {
        let n = ids.len();
        let dirs = [self.dir.join("text_encoder"), self.dir.join("tokenizer")];
        let config = self.config.under("text_encoder");
        let t = tapped(dirs.each_ref().map(|d| d.as_path()), [1, n as u64], &[self.knobs.layer], &config)?;
        let recipe = Recipe {
            pins: t.pins,
            ..Recipe::default()
        };
        let count = t.graph.weights.len() as u32;
        let mut model = Model::open(t.graph, &recipe, &self.settings)?;
        let quiet = Progress::default();
        t.weights
            .each_counted(&quiet, count, |_| None, |at, w| model.load_one(at, w))?;
        // Each row reads the rows before it, and itself.
        let lists = (0..n).flat_map(|r| (0..n).map(move |j| if j <= r { j } else { n }));
        let inputs = [
            Tensor::u32(vec![1, n], ids.to_vec()),
            Tensor::u32(vec![1, n], (0..n as u32).collect()),
            Tensor::u32(vec![1, n, n], lists.map(|j| j as u32).collect()),
        ];
        Ok(model.run(&inputs)?[0].floats()?.to_vec())
    }

    /// Video and audio rows, denoised from seeded noise.
    fn denoise(&self, text: &[f32], clip: &Clip, seed: u32, steps: usize) -> Result<[Vec<f32>; 2], Error> {
        let rows = clip.video_rows(self.patch);
        let audio_rows = clip.audio * 2;
        let width = text.len() / (text.len() / TEXT_WIDTH.max(1)).max(1);
        let _ = width;
        let n = text.len() / self.text_width()?;
        let sizes = [1, n as u64, rows as u64, audio_rows as u64];
        let t = minimax_h3::transformer(&self.dir, sizes, &self.config)?;
        let [video_in, audio_in] = [24 * self.patch.iter().product::<usize>(), 32];
        let cfg = read(&self.config, &self.dir, "transformer/config.json", |k| {
            Config::read(k, 1, n as u64, [rows as u64, audio_rows as u64])
        })?;
        let recipe = Recipe {
            pins: t.pins,
            ..Recipe::default()
        };
        let count = t.graph.weights.len() as u32;
        let mut model = Model::open(t.graph, &recipe, &self.settings)?;
        let quiet = Progress::default();
        t.weights
            .each_counted(&quiet, count, |_| None, |at, w| model.load_one(at, w))?;
        let at = plan::positions(n, clip, self.patch, 2);
        let turned = cfg.turned() as usize;
        let [cos, sin] = rope_tables(&cfg, &at).map(|t| Tensor::f32(vec![1, at.len(), turned], t));
        let text = Tensor::f32(vec![1, n, self.text_width()?], text.to_vec());
        let mut video = plan::normals(u64::from(seed) * 2, rows * video_in);
        let mut audio = plan::normals(u64::from(seed) * 2 + 1, audio_rows * audio_in);
        let [sv, sa] = [0, 1].map(|i| plan::sigmas(steps, self.knobs.shifts[i]));
        if sv.len() != sa.len() {
            return Err("the video and audio schedules differ in length".into());
        }
        for i in 0..sv.len() - 1 {
            let [tv, ta] = [sv[i], sa[i]].map(|s| 1.0 - s);
            let times = [tv, tv, ta].iter().flat_map(|t| plan::sinusoids(*t, TIME)).collect();
            let inputs = [
                Tensor::f32(vec![1, rows, video_in], video.clone()),
                Tensor::f32(vec![1, audio_rows, audio_in], audio.clone()),
                text.clone(),
                Tensor::f32(vec![1, 3, TIME], times),
                cos.clone(),
                sin.clone(),
            ];
            let out = model.run(&inputs)?;
            plan::step(&mut video, out[0].floats()?, sv[i], sv[i + 1]);
            plan::step(&mut audio, out[1].floats()?, sa[i], sa[i + 1]);
        }
        Ok([video, audio])
    }
}
