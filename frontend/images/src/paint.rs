//! Prompts to 16x16 sprites by masked diffusion.

use crate::klein::Painting;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tessera_bundle::Overrides;
use tessera_bundle::sprite::{denoiser, text_tower};

use tessera_engine::wasm::Module;
use tessera_engine::{DimExpr, Graph, Model, Recipe, Settings, Tensor};
use tessera_tasks::Error;
use tessera_tasks::api::{GenerateImage, Image, Sizes};
use tessera_tokenize::hf::Hf;

/// Default output pixels a side per sprite pixel.
const DEFAULT_SCALE: usize = 16;
/// Pixels this sure skip the neighbour check.
const CERTAIN: f32 = 0.9;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub steps: usize,
    pub guidance: f32,
    /// Gumbel noise on commit order, fading to zero.
    pub choice: f32,
    pub seed: u32,
    /// Argmax colors and no noise.
    pub greedy: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            steps: 16,
            guidance: 3.0,
            choice: 2.0,
            seed: 0,
            greedy: false,
        }
    }
}

/// mulberry32, seeded like the sprite model's web demo.
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        ((t ^ (t >> 14)) as f64 / 4_294_967_296.0) as f32
    }
}

pub struct Painter {
    clip: Model,
    tokenizer: Arc<Hf>,
    denoiser: Model,
    /// RGB per palette id. Id 0 is transparent.
    pub palette: Vec<[u8; 3]>,
    /// The most canvases in one launch.
    most: usize,
    dims: Dims,
}

/// Sizes the denoiser graph fixes.
#[derive(Clone, Copy, Debug)]
struct Dims {
    /// Pixels a sprite side.
    grid: usize,
    pixels: usize,
    /// Palette ids. This value is also the mask id.
    palette: usize,
    /// Text tokens and the width of each text state.
    text: usize,
    width: usize,
}

impl Dims {
    /// The sizes from the denoiser's input ports.
    fn read(g: &Graph) -> Result<Self, Error> {
        let entry = g.entries.first().ok_or("the denoiser has no entry")?;
        let fixed = |port: usize, axis: usize| -> Result<usize, Error> {
            let input = entry.inputs.get(port);
            match input.and_then(|p| p.ty.shape.0.get(axis)) {
                Some(DimExpr::Const(n)) => Ok(*n as usize),
                _ => Err(format!("denoiser input {port} axis {axis} is not fixed").into()),
            }
        };
        let pixels = fixed(0, 1)?;
        let grid = pixels.isqrt();
        if grid * grid != pixels {
            return Err(format!("{pixels} sprite pixels do not make a square").into());
        }
        Ok(Self {
            grid,
            pixels,
            palette: fixed(5, 2)?,
            text: fixed(2, 1)?,
            width: fixed(2, 2)?,
        })
    }

    /// The sizes a painter with this grid makes.
    fn sizes(&self) -> Sizes {
        Sizes {
            step: self.grid,
            largest: PNG_SIDE - PNG_SIDE % self.grid,
            default: DEFAULT_SCALE * self.grid,
            rectangular: false,
        }
    }
}

/// Text states `[text, width]` and the pooled `[width]` row.
pub struct Prompt {
    pub states: Vec<f32>,
    pub pooled: Vec<f32>,
}

/// One canvas's state between steps.
struct Canvas {
    tokens: Vec<u32>,
    masked: Vec<bool>,
    /// Last step's guided probabilities, `[pixels, palette]`.
    draft: Vec<f32>,
}

impl Painter {
    /// `dir/sprite.safetensors`, CLIP in `clip` or `dir/clip`.
    pub fn open(
        dir: &Path,
        clip: Option<&Path>,
        module: Option<&Module>,
        settings: &Settings,
        most: usize,
        config: &Overrides,
    ) -> Result<Self, Error> {
        let d = denoiser(dir, 2 * most as u64, module)?;
        let dims = Dims::read(&d.graph)?;
        let clip_dir = clip.map_or_else(|| dir.join("clip"), Path::to_path_buf);
        let c = text_tower(&clip_dir, [1, dims.text as u64], config)?;
        let mut clip = Model::open(c.graph, &Recipe::default(), settings)?;
        clip.load(&c.weights)?;
        let mut denoiser = Model::open(d.graph, &Recipe::default(), settings)?;
        denoiser.load(&d.weights)?;
        Ok(Self {
            clip,
            tokenizer: Arc::new(c.tokenizer),
            denoiser,
            palette: d.palette,
            most,
            dims,
        })
    }

    pub fn device(&self) -> String {
        self.denoiser.device()
    }

    /// CLIP's view of `text`, padded with `<|endoftext|>`.
    pub fn encode(&mut self, text: &str) -> Result<Prompt, Error> {
        let Dims { text: n, width, .. } = self.dims;
        let mut ids = self.tokenizer.encode_special(text)?;
        let eos = *ids.last().ok_or("the tokenizer left out the end token")?;
        if ids.len() > n {
            ids.truncate(n - 1);
            ids.push(eos);
        }
        // CLIP pools the first end token.
        let end = ids.len() - 1;
        ids.resize(n, eos);
        let positions = (0..n as u32).collect();
        let inputs = [
            Tensor::u32(vec![1, n], ids.clone()),
            Tensor::u32(vec![1, n], positions),
        ];
        let states = self.clip.run(&inputs)?[0].floats()?.to_vec();
        let pooled = states[end * width..][..width].to_vec();
        Ok(Prompt { states, pooled })
    }

    /// Denoiser logits for each canvas, conditioned then not.
    fn predict(&mut self, p: &Prompt, canvases: &[Canvas]) -> Result<Vec<f32>, Error> {
        let Dims {
            pixels,
            palette,
            text,
            width,
            ..
        } = self.dims;
        let n = canvases.len();
        let rows = 2 * n;
        let (mut tokens, mut counts, mut draft) = (vec![], vec![], vec![]);
        for _ in 0..2 {
            for c in canvases {
                tokens.extend_from_slice(&c.tokens);
                counts.push(c.masked.iter().filter(|&&m| m).count() as u32);
                for (row, &m) in c.draft.chunks(palette).zip(&c.masked) {
                    match m {
                        true => draft.extend_from_slice(row),
                        false => draft.extend(std::iter::repeat_n(0.0, palette)),
                    }
                }
            }
        }
        let repeat = |v: &[f32]| v.repeat(rows);
        let guide = (0..rows).flat_map(|r| if r < n { [1.0, 0.0] } else { [0.0, 1.0] });
        let inputs = [
            Tensor::u32(vec![rows, pixels], tokens),
            Tensor::u32(vec![rows], counts),
            Tensor::f32(vec![rows, text, width], repeat(&p.states)),
            Tensor::f32(vec![rows, width], repeat(&p.pooled)),
            Tensor::f32(vec![rows, 2], guide.collect()),
            Tensor::f32(vec![rows, pixels, palette], draft),
        ];
        Ok(self.denoiser.run(&inputs)?[0].floats()?.to_vec())
    }

    /// `n` sprites, row-major palette ids. Launches take seeds in turn.
    pub fn paint(&mut self, text: &str, n: usize, o: &Options) -> Result<Vec<Vec<u32>>, Error> {
        let p = self.encode(text)?;
        let mut out = Vec::with_capacity(n);
        let mut seed = o.seed;
        while out.len() < n {
            let count = (n - out.len()).min(self.most);
            out.extend(self.sample(&p, count, &Options { seed, ..*o })?);
            seed = seed.wrapping_add(1);
        }
        Ok(out)
    }

    /// The sampling loop for an encoded prompt.
    pub fn sample(&mut self, p: &Prompt, n: usize, o: &Options) -> Result<Vec<Vec<u32>>, Error> {
        let mut rng = Rng(o.seed);
        let d = self.dims;
        let blank = || Canvas {
            tokens: vec![d.palette as u32; d.pixels],
            masked: vec![true; d.pixels],
            draft: vec![0.0; d.pixels * d.palette],
        };
        let mut canvases: Vec<Canvas> = (0..n).map(|_| blank()).collect();
        for k in 0..o.steps {
            let logits = self.predict(p, &canvases)?;
            let size = d.pixels * d.palette;
            for (b, c) in canvases.iter_mut().enumerate() {
                let cond = &logits[b * size..][..size];
                let free = &logits[(b + n) * size..][..size];
                step(c, [cond, free], (k, o, d), &mut rng);
            }
        }
        Ok(canvases.into_iter().map(|c| c.tokens).collect())
    }

    /// One sprite's picture. Id 0 is transparent.
    pub fn image(&self, tokens: &[u32]) -> Image {
        let mut rgba = Vec::with_capacity(tokens.len() * 4);
        for &t in tokens {
            let [r, g, b] = self
                .palette
                .get(t as usize)
                .copied()
                .unwrap_or([255, 0, 255]);
            let a = if t == 0 { 0 } else { 255 };
            rgba.extend_from_slice(&[r, g, b, a]);
        }
        Image {
            width: self.dims.grid,
            height: self.dims.grid,
            rgba,
        }
    }
}

/// The largest PNG side, `2^31 - 1` by the PNG spec.
const PNG_SIDE: usize = i32::MAX as usize;

impl Painting<Painter> {
    /// Opens the painter in `dir` on a new thread.
    pub fn open(
        dir: PathBuf,
        clip: Option<PathBuf>,
        module: Option<Arc<Module>>,
        settings: Settings,
        most: usize,
        config: Overrides,
    ) -> Result<Self, Error> {
        let open = move || {
            let module = module.as_deref();
            let painter = Painter::open(&dir, clip.as_deref(), module, &settings, most, &config)?;
            eprintln!("{}: painter loaded", painter.device());
            Ok(painter)
        };
        Painting::spawn(open, |p| (p.tokenizer.clone(), p.dims.sizes()))
    }
}

impl GenerateImage for Painting<Painter> {
    fn sizes(&self) -> Sizes {
        self.sizes
    }

    fn generate(
        &self,
        prompt: &str,
        n: usize,
        seed: u32,
        [width, _]: [usize; 2],
    ) -> Result<Vec<Image>, Error> {
        let prompt = prompt.to_string();
        self.worker.run(move |p| {
            let options = Options {
                seed,
                ..Options::default()
            };
            let sprites = p.paint(&prompt, n, &options)?;
            let scaled = |t: &Vec<u32>| p.image(t).scaled(width / p.dims.grid);
            sprites.iter().map(scaled).collect()
        })?
    }
}

/// Guided probabilities, then a pick and its probability per pixel.
fn choose(
    c: &mut Canvas,
    [cond, free]: [&[f32]; 2],
    (o, d): (&Options, Dims),
    rng: &mut Rng,
) -> Vec<(u32, f32)> {
    let palette = d.palette;
    let mut picks = Vec::with_capacity(d.pixels);
    for i in 0..d.pixels {
        let row = &mut c.draft[i * palette..][..palette];
        let (lc, lu) = (
            &cond[i * palette..][..palette],
            &free[i * palette..][..palette],
        );
        let mut max = f32::NEG_INFINITY;
        for j in 0..palette {
            row[j] = lu[j] + o.guidance * (lc[j] - lu[j]);
            max = max.max(row[j]);
        }
        let mut sum = 0.0;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        let mut pick = palette - 1;
        match o.greedy {
            true => {
                let best = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
                pick = best.map_or(0, |(j, _)| j);
            }
            false => {
                let mut u = rng.next() * sum;
                for (j, &v) in row.iter().enumerate() {
                    u -= v;
                    if u <= 0.0 {
                        pick = j;
                        break;
                    }
                }
            }
        }
        row.iter_mut().for_each(|v| *v /= sum);
        picks.push((pick as u32, row[pick]));
    }
    picks
}

/// Whether masked pixel `i` may commit before its neighbours.
fn eligible(c: &Canvas, picks: &[(u32, f32)], score: &[f32], (i, grid): (usize, usize)) -> bool {
    if picks[i].1 >= CERTAIN {
        return true;
    }
    let (r, col) = ((i / grid) as isize, (i % grid) as isize);
    let mut best = f32::NEG_INFINITY;
    for dr in -1..=1 {
        for dc in -1..=1 {
            let (rr, cc) = (r + dr, col + dc);
            if rr < 0 || cc < 0 || rr >= grid as isize || cc >= grid as isize {
                continue;
            }
            let j = (rr as usize) * grid + cc as usize;
            if c.masked[j] && picks[j].1 < CERTAIN {
                best = best.max(score[j]);
            }
        }
    }
    score[i] >= best
}

/// One decoding step on one canvas.
fn step(c: &mut Canvas, logits: [&[f32]; 2], (k, o, d): (usize, &Options, Dims), rng: &mut Rng) {
    let frac = (k + 1) as f32 / o.steps as f32;
    let picks = choose(c, logits, (o, d), rng);
    let masked = c.masked.iter().filter(|&&m| m).count();
    let left = match k + 1 == o.steps {
        true => 0,
        false => {
            (d.pixels as f64 * (std::f64::consts::FRAC_PI_2 * frac as f64).cos()).floor() as usize
        }
    };
    let commit = masked.saturating_sub(left).max(1).min(masked);
    let noise = if o.greedy {
        0.0
    } else {
        o.choice * (1.0 - frac)
    };
    let mut score = Vec::with_capacity(d.pixels);
    for &(_, p) in &picks {
        let u = rng.next().clamp(1e-10, 1.0 - 1e-10);
        let gumbel = -(-u.ln()).ln();
        score.push(p.max(1e-12).ln() + noise * gumbel);
    }
    let mut order: Vec<(f32, usize)> = Vec::new();
    for i in (0..d.pixels).filter(|&i| c.masked[i]) {
        let bonus = if eligible(c, &picks, &score, (i, d.grid)) {
            1e4
        } else {
            0.0
        };
        order.push((score[i] + bonus, i));
    }
    order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    for &(_, i) in order.iter().take(commit) {
        c.tokens[i] = picks[i].0;
        c.masked[i] = false;
    }
}
