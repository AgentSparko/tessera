//! MiniMax-H3: a prompt to video frames and a stereo soundtrack.

use std::path::{Path, PathBuf};
use tessera_bundle::Overrides;
use tessera_bundle::family::{minimax_h3, minimax_h3_audio, minimax_h3_vae};
use tessera_bundle::taps::tapped;
use tessera_engine::minimax_h3::decode::{Cube, Vae};
use tessera_engine::minimax_h3::plan::{self, Clip, FPS};
use tessera_engine::minimax_h3::{self as h3, Config, vae};
use tessera_engine::progress::Progress;
use tessera_engine::{Graph, Model, Pins, Settings, Tensor, Weight};
use tessera_images::flow::{self, Lower};
use tessera_images::klein::noise;
use tessera_tasks::api::{GenerateVideo, Image, Refused, Tokens, Video, VideoRequest};
use tessera_tasks::{Error, Worker};
use tessera_tokenize::hf::Hf;

/// Pixel frames of the model's own clip.
const FRAMES: usize = 124;
/// The picture shape a request may leave out.
const ASPECT: [f64; 2] = [16.0, 9.0];
/// ImageNet's channel means, then deviations.
const PIXELS: [[f32; 3]; 2] = [[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]];

/// The recipe's `[config.pipeline]` table.
struct Knobs {
    steps: usize,
    /// Time shifts of the video and audio schedules.
    shifts: [f32; 2],
    /// The short side's aim, and most pixels a frame.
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
            canvas: [
                k.or(&["short_edge"], 768),
                k.or(&["max_pixels"], 768 * 1344),
            ],
            layer: k.or(&["text_layer"], 50),
            seconds: [k.or(&["min_seconds"], 5.0), k.or(&["max_seconds"], 15.0)],
        });
        read.map_err(|e| format!("minimax-h3 [config.pipeline]:\n{e}").into())
    }
}

/// The audio decoder's latent statistics and sample rate.
struct Sound {
    mean: Vec<f32>,
    std: Vec<f32>,
    rate: u32,
}

struct Pipeline {
    dir: PathBuf,
    settings: Settings,
    config: Overrides,
    lower: Lower,
    progress: Progress,
    knobs: Knobs,
    tokenizer: Hf,
    vae: Vae,
    sound: Sound,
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
fn runner(
    (graph, weights, pins): (Graph, &[Weight], Pins),
    label: &str,
    lower: &Lower,
    settings: &Settings,
    progress: &Progress,
) -> Result<Model, Error> {
    let recipe = lower.stage(pins);
    let mut model = Model::open(graph, &recipe, settings)?;
    lower.check(label, &mut model, progress)?;
    model.load(weights)?;
    Ok(model)
}

/// A clip matching `asked` seconds within `[least, most]`.
pub(crate) fn clip_for(
    asked: f64,
    [least, most]: [f64; 2],
    [per, keep]: [usize; 2],
    canvas: [usize; 2],
    ratio: usize,
) -> Result<Clip, Refused> {
    if !(least..=most).contains(&asked) {
        return Err(Refused(
            format!("clips run {least} to {most} seconds, not {asked}"),
            "seconds",
        ));
    }
    let frames = (asked * FPS).ceil() as usize;
    let mut clip = Clip::new(frames, [per, keep], canvas, ratio);
    if clip.frames as f64 / FPS > most {
        // Step back one latent stride so `most` seconds stays valid.
        let down = clip.frames.saturating_sub(per);
        if down >= keep && down as f64 / FPS >= least {
            clip = Clip::new(down, [per, keep], canvas, ratio);
        }
    }
    let seconds = clip.frames as f64 / FPS;
    if seconds > most {
        return Err(Refused(
            format!("{asked} seconds round up to {seconds:.1}, past {most}"),
            "seconds",
        ));
    }
    Ok(clip)
}

impl Pipeline {
    /// The repository in `dir`.
    fn open(
        dir: PathBuf,
        settings: Settings,
        (config, lower): (Overrides, Lower),
        progress: Progress,
    ) -> Result<Self, Error> {
        let knobs = Knobs::read(&config)?;
        let tokenizer = Hf::open(&dir.join("tokenizer/tokenizer.json"))?;
        let vae = read(&config, &dir, "vae/config.json", Vae::read)?;
        let sound = read(&config, &dir, "audio_vae/config.json", |k| Sound {
            mean: k.need(&["latents_mean"]),
            std: k.need(&["latents_std"]),
            rate: k.need(&["sampling_rate"]),
        })?;
        let pipeline = Self {
            dir,
            settings,
            config,
            lower,
            progress,
            knobs,
            tokenizer,
            vae,
            sound,
        };
        if tessera_engine::sizer::counting() {
            pipeline.probe_size()?;
        }
        pipeline.progress.note("minimax-h3 ready");
        Ok(pipeline)
    }

    /// Probes each sequential stage so `tesserax size` counts weights.
    fn probe_size(&self) -> Result<(), Error> {
        let patch = self.patch_size()?;
        let multiple = (self.vae.ratio[0] * patch[2]) as u64;
        let canvas = plan::canvas(ASPECT, multiple, self.knobs.canvas[0], self.knobs.canvas[1])
            .map_err(|e| Error::from(Refused(e, "size")))?
            .map(|v| v as usize);
        let clip = Clip::new(FRAMES, self.vae.per(), canvas, self.vae.ratio[0]);
        let dirs = [self.dir.join("text_encoder"), self.dir.join("tokenizer")];
        let te_cfg = self.config.under("text_encoder");
        let t = tapped(
            dirs.each_ref().map(|d| d.as_path()),
            [1, 1],
            &[self.knobs.layer],
            &te_cfg,
            self.lower.diffusers_manifest(&self.dir, false),
        )?;
        drop(Model::open(
            t.graph,
            &self.lower.stage(t.pins),
            &self.settings,
        )?);

        let rows = clip.video_rows(patch) as u64;
        let audio_rows = (clip.audio * 2) as u64;
        let m = self.lower.diffusers_manifest(&self.dir, true);
        let (tf_graph, _, tf_pins) =
            minimax_h3::transformer(&self.dir, [1, 1, rows, audio_rows], &self.config, m)?;
        drop(Model::open(
            tf_graph,
            &self.lower.stage(tf_pins),
            &self.settings,
        )?);

        let [_, h, w] = clip.latent;
        let [per, chunk] = [self.vae.ratio[0], self.vae.chunk()];
        let tile = self.vae.tile[0].map(|side| side / per);
        let bound = 2 * chunk * tile[0].min(h) * tile[1].min(w);
        let vae_graph = minimax_h3_vae::graph(&self.dir, [1, bound as u64], &self.config)?;
        let (_, vae_pins) = minimax_h3_vae::weights(&self.dir, &vae_graph)?;
        drop(Model::open(
            vae_graph,
            &self.lower.stage(vae_pins),
            &self.settings,
        )?);

        let audio_graph = minimax_h3_audio::graph(&self.dir, [2, clip.audio as u64], &self.config)?;
        let (_, audio_pins) = minimax_h3_audio::weights(&self.dir, &audio_graph)?;
        drop(Model::open(
            audio_graph,
            &self.lower.stage(audio_pins),
            &self.settings,
        )?);
        Ok(())
    }

    fn patch_size(&self) -> Result<[usize; 3], Error> {
        let patch: Vec<usize> = read(&self.config, &self.dir, "transformer/config.json", |k| {
            k.need(&["patch_size"])
        })?;
        let patch: [usize; 3] = patch.try_into().map_err(|_| "a 3-axis `patch_size`")?;
        if patch[0] != 1 {
            return Err("the transformer patches over one latent frame".into());
        }
        Ok(patch)
    }

    /// Rows of the conditioning layer for `ids`, `[ids.len(), width]`.
    fn encode(&self, ids: &[u32]) -> Result<Vec<f32>, Error> {
        let n = ids.len();
        let dirs = [self.dir.join("text_encoder"), self.dir.join("tokenizer")];
        let config = self.config.under("text_encoder");
        let m = self.lower.diffusers_manifest(&self.dir, false);
        let t = tapped(
            dirs.each_ref().map(|d| d.as_path()),
            [1, n as u64],
            &[self.knobs.layer],
            &config,
            m,
        )?;
        let mut model = flow::load_with(
            (t.graph, t.weights, t.pins),
            "text_encoder",
            &self.lower,
            &self.settings,
            &self.progress,
        )?;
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
    fn denoise(
        &self,
        text: &[f32],
        n: usize,
        clip: &Clip,
        patch: [usize; 3],
        seed: u32,
        steps: usize,
    ) -> Result<[Vec<f32>; 2], Error> {
        let rows = clip.video_rows(patch);
        let audio_rows = clip.audio * 2;
        let sizes = [1, n as u64, rows as u64, audio_rows as u64];
        let m = self.lower.diffusers_manifest(&self.dir, true);
        let built = minimax_h3::transformer(&self.dir, sizes, &self.config, m)?;
        let config = read(&self.config, &self.dir, "transformer/config.json", |k| {
            Config::read(k, 1, n as u64, [rows as u64, audio_rows as u64])
        })?;
        let [width, video_in, audio_in] =
            [config.text_dim, config.patch, config.audio_in].map(|v| v as usize);
        let mut model = flow::load_with(
            built,
            "transformer",
            &self.lower,
            &self.settings,
            &self.progress,
        )?;
        let at = plan::positions(n, clip, patch, 2);
        let turned = config.turned() as usize;
        let [cos, sin] =
            h3::rope_tables(&config, &at).map(|t| Tensor::f32(vec![1, at.len(), turned], t));
        let text = Tensor::f32(vec![1, n, width], text.to_vec());
        let seed = u64::from(seed);
        let mut video = noise(seed * 2, rows * video_in);
        let mut audio = noise(seed * 2 + 1, audio_rows * audio_in);
        let [video_sigmas, audio_sigmas] =
            [0, 1].map(|i| plan::sigmas(steps, self.knobs.shifts[i]));
        if video_sigmas.len() != audio_sigmas.len() {
            return Err("the video and audio schedules differ in length".into());
        }
        for i in 0..video_sigmas.len() - 1 {
            // The text rows are timed with the video.
            let [tv, ta] = [video_sigmas[i], audio_sigmas[i]].map(|s| 1.0 - s);
            let times = [tv, tv, ta]
                .iter()
                .flat_map(|t| plan::sinusoids(*t, h3::TIME as usize))
                .collect();
            let inputs = [
                Tensor::f32(vec![1, rows, video_in], video.clone()),
                Tensor::f32(vec![1, audio_rows, audio_in], audio.clone()),
            ];
            let time = Tensor::f32(vec![1, 3, h3::TIME as usize], times);
            let out = model.run_refs(&[&inputs[0], &inputs[1], &text, &time, &cos, &sin])?;
            plan::step(
                &mut video,
                out[0].floats()?,
                video_sigmas[i],
                video_sigmas[i + 1],
            );
            plan::step(
                &mut audio,
                out[1].floats()?,
                audio_sigmas[i],
                audio_sigmas[i + 1],
            );
        }
        Ok([video, audio])
    }

    /// The frames of video rows `rows`, as pictures.
    fn frames(&self, rows: &[f32], clip: &Clip, patch: [usize; 3]) -> Result<Vec<Image>, Error> {
        let [frames, h, w] = clip.latent;
        let latents = plan::unpatchify(rows, self.vae.mean.len(), clip.latent, patch);
        let voxels = frames * h * w;
        let mut z = Cube::new([self.vae.mean.len(), frames, h, w], latents);
        for (c, plane) in z.data.chunks_mut(voxels).enumerate() {
            plane
                .iter_mut()
                .for_each(|v| *v = *v * self.vae.std[c] + self.vae.mean[c]);
        }
        let [per, chunk] = [self.vae.ratio[0], self.vae.chunk()];
        let tile = self.vae.tile[0].map(|side| side / per);
        let bound = 2 * chunk * tile[0].min(h) * tile[1].min(w);
        let config = read(&self.config, &self.dir, "vae/config.json", |k| {
            vae::Config::read(k, 1, bound as u64)
        })?;
        let graph = minimax_h3_vae::graph(&self.dir, [1, bound as u64], &self.config)?;
        let (weights, pins) = minimax_h3_vae::weights(&self.dir, &graph)?;
        let mut model = runner(
            (graph, &weights, pins),
            "vae",
            &self.lower,
            &self.settings,
            &self.progress,
        )?;
        let pixel = [3, self.vae.ratio[1], per];
        let mut decode = |z: &Cube| -> Result<Cube, Error> {
            let [c, f, h, w] = z.dims;
            let voxels = f * h * w;
            let mut rows = vec![0.0; voxels * c];
            for (ch, plane) in z.data.chunks(voxels).enumerate() {
                for (v, x) in plane.iter().enumerate() {
                    rows[v * c + ch] = *x;
                }
            }
            let tables = vae::rope_tables(&config, [f, h, w]);
            let [cos, sin] = tables.map(|t| {
                let len = t.len() / config.turned() as usize;
                Tensor::f32(vec![1, len, config.turned() as usize], t)
            });
            let latents = Tensor::f32(vec![1, voxels, c], rows);
            let out = model.run_refs(&[&latents, &cos, &sin])?;
            let dims = [f * pixel[1], h * pixel[2], w * pixel[2]];
            let data = plan::unpatchify(
                out[0].floats()?,
                pixel[0],
                dims,
                [pixel[1], pixel[2], pixel[2]],
            );
            Ok(Cube::new([pixel[0], dims[0], dims[1], dims[2]], data))
        };
        let video = self.vae.decode(&z, &mut decode)?;
        let [_, count, height, width] = video.dims;
        if count != clip.frames {
            return Err(format!("{count} decoded frames for {} asked", clip.frames).into());
        }
        let plane = height * width;
        let byte = |x: f32, c: usize| {
            let v = x * PIXELS[1][c] + PIXELS[0][c];
            (v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u8
        };
        Ok((0..count)
            .map(|f| {
                let mut rgba = Vec::with_capacity(plane * 4);
                for i in 0..plane {
                    let at = |c: usize| video.data[(c * count + f) * plane + i];
                    rgba.extend([byte(at(0), 0), byte(at(1), 1), byte(at(2), 2), 255]);
                }
                Image {
                    width,
                    height,
                    rgba,
                }
            })
            .collect())
    }

    /// Each stereo channel's samples for audio rows `rows`.
    fn waves(&self, rows: &[f32], clip: &Clip) -> Result<Vec<Vec<f32>>, Error> {
        let width = self.sound.mean.len();
        let latents: Vec<f32> = (rows.iter().enumerate())
            .map(|(i, v)| v * self.sound.std[i % width] + self.sound.mean[i % width])
            .collect();
        let graph = minimax_h3_audio::graph(&self.dir, [2, clip.audio as u64], &self.config)?;
        let (weights, pins) = minimax_h3_audio::weights(&self.dir, &graph)?;
        let mut model = runner(
            (graph, &weights, pins),
            "audio_vae",
            &self.lower,
            &self.settings,
            &self.progress,
        )?;
        let input = Tensor::f32(vec![2, clip.audio, width], latents);
        let out = model.run_refs(&[&input])?;
        let wave = out[0].floats()?;
        Ok(wave.chunks(wave.len() / 2).map(<[f32]>::to_vec).collect())
    }

    /// The clip `request` asks for.
    fn generate(&self, request: &VideoRequest) -> Result<Video, Error> {
        let patch = self.patch_size()?;
        let [per, keep] = self.vae.per();
        let multiple = (self.vae.ratio[0] * patch[2]) as u64;
        let [height, width] = plan::canvas(
            request.aspect.unwrap_or(ASPECT),
            multiple,
            self.knobs.canvas[0],
            self.knobs.canvas[1],
        )
        .map_err(|e| Error::from(Refused(e, "size")))?
        .map(|v| v as usize);
        let asked = request.seconds.unwrap_or(FRAMES as f64 / FPS);
        let clip = clip_for(
            asked,
            self.knobs.seconds,
            [per, keep],
            [height, width],
            self.vae.ratio[0],
        )?;
        let ids = self.tokenizer.encode_special(&request.prompt)?;
        if ids.is_empty() {
            return Err(Refused("the prompt has no tokens".into(), "prompt").into());
        }
        let text = self.encode(&ids)?;
        let steps = request.steps.unwrap_or(self.knobs.steps);
        let [video, audio] = self.denoise(&text, ids.len(), &clip, patch, request.seed, steps)?;
        Ok(Video {
            frames: self.frames(&video, &clip, patch)?,
            fps: FPS as u32,
            audio: self.waves(&audio, &clip)?,
            rate: self.sound.rate,
        })
    }
}

/// A pipeline on its own thread.
pub struct Clips(Worker<Pipeline>);

/// Opens the repository in `dir` on a new thread.
pub fn open(
    dir: PathBuf,
    settings: Settings,
    (config, lower): (Overrides, Lower),
    progress: Progress,
) -> Result<Clips, Error> {
    Worker::spawn(move || Pipeline::open(dir, settings, (config, lower), progress)).map(Clips)
}

impl GenerateVideo for Clips {
    fn generate(&self, request: &VideoRequest) -> Result<Video, Error> {
        let request = request.clone();
        self.0.run(move |p| p.generate(&request))?
    }
}

impl Tokens for Clips {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        let text = text.to_string();
        self.0.run(move |p| p.tokenizer.encode_special(&text))?
    }

    fn decode(&self, ids: &[u32]) -> String {
        let ids = ids.to_vec();
        self.0
            .run(move |p| p.tokenizer.decode(&ids))
            .unwrap_or_default()
    }
}
