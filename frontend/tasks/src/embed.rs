//! Texts and multimodal inputs to vectors.

mod waves;

use crate::Error;
use crate::api::{
    Embed, EmbedInfo, EmbedInput, EmbedMessage, EmbedOptions, EmbedPart, Embedded, OverBudget,
    Refused, Tokens, finish_vec,
};
use crate::vision::decode_image;
use crate::worker::spawn_ready;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Instant;
use tessera_bundle::Overrides;
use tessera_bundle::family::encoder::{self, Shape};
use tessera_engine::metrics::{PROMPT, QueuedGuard, RUNNING};
use tessera_engine::note;
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::qwen35_codec::{self as qwen35, EncodedImage, ImageSpan};
use tessera_engine::{
    Backend, Compute, DType, Knobs, Lower, Model, Pins, Recipe, Settings, Tensor,
};
use tessera_tokenize::hf::Hf;
pub(crate) use waves::pool;
use waves::{groups, pack_cpu_waves, pool_wave, wave_inputs};

const DEFAULT_SYSTEM: &str = "Represent the user's input.";

tessera_engine::metric_registry!(EMBED = "embed");
tessera_engine::metric!(BATCHES in EMBED = Counter "tessera:embed_batches_total", "Coalesced embedding batches executed.");
tessera_engine::metric!(
    REQUEST_SECONDS = "tessera:embed_request_seconds",
    "Embedding request duration in seconds.",
    1_000_000,
    [
        1_000, 5_000, 10_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 5_000_000
    ]
);

/// True when `err` is an engine memory-budget or allocation failure.
fn is_oom(err: &(dyn std::error::Error + 'static)) -> bool {
    err.downcast_ref::<OverBudget>().is_some()
        || err
            .downcast_ref::<tessera_engine::Error>()
            .is_some_and(tessera_engine::Error::is_oom)
}

/// Keeps `n` batched jobs counted in `RUNNING` until dropped.
struct BatchRunning(u64);

impl Drop for BatchRunning {
    fn drop(&mut self) {
        RUNNING.sub(self.0);
    }
}

/// Formats multimodal messages with the Qwen3-VL-Embedding chat template.
pub(crate) fn format_chat(
    messages: &[EmbedMessage],
    add_generation_prompt: bool,
) -> (String, Vec<&[u8]>) {
    let mut out = String::new();
    let mut images = Vec::new();
    let has_system = messages.first().is_some_and(|m| m.role == "system");
    out.push_str("<|im_start|>system\n");
    if has_system {
        for part in &messages[0].parts {
            if let EmbedPart::Text(t) = part {
                out.push_str(t);
            }
        }
    } else {
        out.push_str(DEFAULT_SYSTEM);
    }
    out.push_str("<|im_end|>\n");
    for msg in messages {
        if msg.role == "system" {
            continue;
        }
        out.push_str("<|im_start|>");
        out.push_str(&msg.role);
        out.push('\n');
        for part in &msg.parts {
            match part {
                EmbedPart::Text(t) => out.push_str(t),
                EmbedPart::Image(bytes) => {
                    images.push(bytes.as_slice());
                    out.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                }
            }
        }
        out.push_str("<|im_end|>\n");
    }
    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }
    (out, images)
}

/// Capacity bounds derived from the loaded model's plan.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    pub seqs: usize,
    pub rows: usize,
    pub merged: usize,
}

/// Shared immutable preprocessing state safe across HTTP handler threads.
struct Prep {
    tokenizer: Hf,
    shape: Shape,
    has_vision: bool,
    pos_grid: usize,
    min_pixels: usize,
    max_pixels: usize,
    image_token: u32,
    max_merged: usize,
    hidden: usize,
}

impl Prep {
    fn limits(&self) -> Limits {
        Limits {
            seqs: self.shape.seqs,
            rows: self.shape.rows,
            merged: self.max_merged,
        }
    }

    /// Tokenizes `text` with special tokens, truncating to `max_tokens`.
    fn tokens(&self, text: &str) -> Result<Vec<u32>, Error> {
        let mut ids = self.tokenizer.encode_special(text)?;
        let most = self.shape.max_tokens;
        if ids.len() > most {
            let eos = ids[ids.len() - 1];
            ids.truncate(most - 1);
            ids.push(eos);
        }
        Ok(ids)
    }

    /// Preprocesses texts and images off the GPU worker thread.
    fn prepare(&self, inputs: &[EmbedInput], options: EmbedOptions) -> Result<Prepared, Error> {
        if let Some(dim) = options.dimensions {
            if dim == 0 {
                return Err(Refused("dimensions must be positive".into(), "dimensions").into());
            }
            if self.hidden > 0 && dim > self.hidden {
                return Err(Refused(
                    format!("dimensions {dim} exceeds hidden size {}", self.hidden),
                    "dimensions",
                )
                .into());
            }
        }
        let mut ids = Vec::with_capacity(inputs.len());
        let mut spans = Vec::with_capacity(inputs.len());
        let mut imgs = Vec::with_capacity(inputs.len());
        let mut tokens = 0usize;
        let mut merged = 0usize;
        for (at, item) in inputs.iter().enumerate() {
            let (seq, sp, im) = match item {
                EmbedInput::Text(t) => (self.tokens(t)?, Vec::new(), Vec::new()),
                EmbedInput::Tokens(toks) => (toks.clone(), Vec::new(), Vec::new()),
                EmbedInput::Messages {
                    messages,
                    add_generation_prompt,
                } => {
                    let (prompt, raw_imgs) = format_chat(messages, *add_generation_prompt);
                    if !raw_imgs.is_empty() && !self.has_vision {
                        return Err(Refused(
                            "this model has no vision tower".into(),
                            "messages",
                        )
                        .into());
                    }
                    let mut encoded = Vec::with_capacity(raw_imgs.len());
                    for bytes in &raw_imgs {
                        let rgb = decode_image(bytes)
                            .map_err(|e| Refused(e.to_string(), "messages"))?;
                        encoded.push(
                            qwen35::encode_image(
                                &rgb,
                                self.min_pixels,
                                self.max_pixels,
                                self.pos_grid,
                            )
                            .map_err(|e| Refused(e.to_string(), "messages"))?,
                        );
                    }
                    let base = self.tokens(&prompt)?;
                    let (expanded, seq_spans) =
                        qwen35::expand_images(&base, self.image_token, &encoded)
                            .map_err(|e| Refused(e.to_string(), "messages"))?;
                    (expanded, seq_spans, encoded)
                }
            };
            if seq.is_empty() || seq.len() > self.shape.max_tokens {
                return Err(Refused(format!("text {at} has {} tokens", seq.len()), "input").into());
            }
            let seq_merged: usize = im.iter().map(EncodedImage::tokens).sum();
            if self.has_vision && seq_merged > self.max_merged {
                return Err(Refused(
                    format!("item {at} has {seq_merged} visual tokens"),
                    "messages",
                )
                .into());
            }
            tokens += seq.len();
            merged += seq_merged;
            ids.push(seq);
            spans.push(sp);
            imgs.push(im);
        }
        Ok(Prepared {
            ids,
            spans,
            imgs,
            tokens,
            merged,
        })
    }
}

/// Preprocessed embedding request ready for GPU execution.
struct Prepared {
    ids: Vec<Vec<u32>>,
    spans: Vec<Vec<ImageSpan>>,
    imgs: Vec<Vec<EncodedImage>>,
    tokens: usize,
    merged: usize,
}

/// Vision encoder state for multimodal packed causal models.
struct VisionRunner {
    model: Model,
    deepstack: usize,
    max_merged: usize,
    hidden: usize,
}

pub struct Embedder {
    model: Model,
    vision: Option<VisionRunner>,
    prep: Arc<Prep>,
    /// Texts of unlike length share launches, padded.
    padded: bool,
    gpu: bool,
}

/// GPU embedder knobs: int8 block scale on GB10.
const GPU_EMBED_KNOBS: [(&str, u64); 1] = [("trellis_turned:a8_scale,rows=1..512,chip=sm_121", 1)];

/// Builds an embedder lowering recipe, defaulting GPU compute to BF16.
pub(crate) fn embed_recipe(lower: &Lower, pins: Pins, gpu: bool) -> Recipe {
    let mut recipe = lower.stage(pins);
    let exact = recipe
        .scoped
        .iter()
        .rev()
        .find(|s| s.at == "*" && s.compute.is_some())
        .is_some_and(|s| s.compute == Some(Compute::Exact));
    if gpu && !exact && recipe.compute == Compute::Exact {
        recipe.compute = Compute::Bf16;
    }
    if gpu && recipe.compute == Compute::Bf16 {
        if recipe.pins.act_dtypes.dense == tessera_engine::form::ActDtype::Auto {
            recipe.pins.act_dtypes.dense = tessera_engine::form::ActDtype::Int8;
        }
        let mut base = Knobs::default();
        for (spot, value) in GPU_EMBED_KNOBS {
            base.set(spot, value).expect("GPU embed knob");
        }
        recipe.shape = tessera_engine::layer_knobs(&base, &recipe.shape);
    }
    recipe
}

/// Whether `backend` supports fast listed-key padded embedding batches.
pub(crate) fn use_padded(backend: Option<Backend>) -> bool {
    matches!(
        backend,
        None | Some(Backend::Metal | Backend::Cuda | Backend::Rocm)
    )
}

impl Embedder {
    /// Loads the model in `dir` where `settings` say.
    pub fn open(
        dir: &Path,
        settings: &Settings,
        config: &Overrides,
        progress: &Progress,
    ) -> Result<Self, Error> {
        Self::open_lower(dir, settings, config, &Lower::default(), progress)
    }

    /// Loads the model in `dir` under `lower` choices.
    pub fn open_lower(
        dir: &Path,
        settings: &Settings,
        config: &Overrides,
        lower: &Lower,
        progress: &Progress,
    ) -> Result<Self, Error> {
        let gpu = settings.gpu().is_some();
        let padded = use_padded(settings.gpu());
        let reading = progress.step("read model", Unit::Items, None);
        let (shape, e) = encoder::open(dir, padded, lower.manifest.as_deref(), config)?;
        reading.finish();
        let recipe = embed_recipe(lower, e.pins, gpu);
        let mut model = Model::open_loaded(e.graph, &recipe, settings, &e.weights, progress)?;
        lower.check("embed", &mut model, progress)?;
        let mut prep = Prep {
            tokenizer: e.tokenizer,
            shape,
            has_vision: false,
            pos_grid: 48,
            min_pixels: qwen35::MIN_PIXELS,
            max_pixels: qwen35::MAX_PIXELS,
            image_token: qwen35::IMAGE_TOKEN,
            max_merged: 0,
            hidden: e.hidden,
        };
        let mut vision = None;
        if let Some(v) = e.vision {
            let v_recipe = embed_recipe(lower, v.pins, gpu);
            let mut v_model =
                Model::open_loaded(v.graph, &v_recipe, settings, &v.weights, progress)?;
            lower.check("vision", &mut v_model, progress)?;
            prep = Prep {
                has_vision: true,
                pos_grid: v.pos_grid,
                min_pixels: v.min_pixels,
                max_pixels: v.max_pixels,
                image_token: v.image_token,
                max_merged: v.max_merged,
                ..prep
            };
            vision = Some(VisionRunner {
                model: v_model,
                deepstack: v.deepstack,
                max_merged: v.max_merged,
                hidden: e.hidden,
            });
        }
        let prep = Arc::new(prep);
        Ok(Self {
            model,
            vision,
            prep,
            padded,
            gpu,
        })
    }

    /// The backend and hardware the model runs on.
    pub fn device(&self) -> String {
        self.model.device()
    }

    /// Ids of `text` between `<bos>` and `<eos>`, cut to fit.
    pub fn tokens(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.prep.tokens(text)
    }

    /// Embeds text, token ids, or multimodal items with `options`.
    pub fn embed_inputs(
        &mut self,
        inputs: &[EmbedInput],
        options: EmbedOptions,
    ) -> Result<Embedded, Error> {
        let prep = self.prep.prepare(inputs, options)?;
        let mut done = self.run_coalesced(&[(&prep, options)])?;
        Ok(done.pop().unwrap())
    }

    /// Executes one or more preprocessed requests in a coalesced batch.
    fn run_coalesced(
        &mut self,
        batch: &[(&Prepared, EmbedOptions)],
    ) -> Result<Vec<Embedded>, Error> {
        let total_seqs: usize = batch.iter().map(|(p, _)| p.ids.len()).sum();
        if self.vision.is_some() {
            let mut seqs = Vec::with_capacity(total_seqs);
            let mut spans = Vec::with_capacity(total_seqs);
            let mut imgs = Vec::with_capacity(total_seqs);
            let mut opts = Vec::with_capacity(total_seqs);
            for &(p, opt) in batch {
                for i in 0..p.ids.len() {
                    seqs.push(p.ids[i].as_slice());
                    spans.push(p.spans[i].as_slice());
                    imgs.push(p.imgs[i].as_slice());
                    opts.push(opt);
                }
            }
            let flat = self.run_packed(&seqs, &spans, &imgs, &opts)?;
            let mut cursor = 0usize;
            let mut out = Vec::with_capacity(batch.len());
            for &(p, _) in batch {
                let n = p.ids.len();
                out.push(Embedded {
                    vectors: flat[cursor..cursor + n].to_vec(),
                    tokens: p.tokens,
                });
                cursor += n;
            }
            return Ok(out);
        }
        let mut all_ids = Vec::with_capacity(total_seqs);
        for &(p, _) in batch {
            all_ids.extend_from_slice(&p.ids);
        }
        let raw = self.embed_ids(&all_ids)?;
        let mut iter = raw.into_iter();
        let mut out = Vec::with_capacity(batch.len());
        for &(p, opt) in batch {
            let mut vectors = Vec::with_capacity(p.ids.len());
            for _ in 0..p.ids.len() {
                vectors.push(finish_vec(
                    iter.next().unwrap(),
                    opt.dimensions,
                    opt.normalize,
                )?);
            }
            out.push(Embedded {
                vectors,
                tokens: p.tokens,
            });
        }
        Ok(out)
    }

    /// Runs one packed causal text and optional vision chunk.
    fn run_packed_chunk(
        &mut self,
        ids: &[&[u32]],
        spans: &[&[ImageSpan]],
        imgs: &[&[EncodedImage]],
        opts: &[EmbedOptions],
        (deepstack, hidden): (usize, usize),
    ) -> Result<Vec<Vec<f32>>, Error> {
        let chunk_imgs: Vec<&EncodedImage> = imgs.iter().copied().flatten().collect();
        let merged: usize = chunk_imgs.iter().map(|i| i.tokens()).sum();
        let vis_outs: Vec<Tensor> = if chunk_imgs.is_empty() {
            (0..=deepstack)
                .map(|_| Tensor::zeros(vec![1, hidden], DType::F32))
                .collect()
        } else {
            let vis_in = qwen35::pack_vision(&chunk_imgs);
            let raw = self.vision.as_mut().unwrap().model.run(&vis_in)?;
            let reshape = |t: Tensor| t.reshaped(vec![merged, hidden]);
            raw.into_iter().map(reshape).collect()
        };
        let mut text_in = qwen35::pack_text(ids, spans);
        text_in.extend(vis_outs);
        let got = self.model.run(&text_in)?;
        let floats = got[0].floats()?;
        let mut out = Vec::with_capacity(ids.len());
        for (row, &opt) in floats.chunks(hidden).zip(opts) {
            out.push(finish_vec(row.to_vec(), opt.dimensions, opt.normalize)?);
        }
        Ok(out)
    }

    /// Runs packed text and vision launches, halving on OOM.
    fn run_packed(
        &mut self,
        ids: &[&[u32]],
        spans: &[&[ImageSpan]],
        imgs: &[&[EncodedImage]],
        opts: &[EmbedOptions],
    ) -> Result<Vec<Vec<f32>>, Error> {
        let Some(vis) = self.vision.as_ref() else {
            return Err("packed runner requires a multimodal embedder".into());
        };
        let (max_merged, deepstack, hidden) = (vis.max_merged, vis.deepstack, vis.hidden);
        let shape = self.prep.shape;
        let mut out = Vec::with_capacity(ids.len());
        let mut start = 0usize;
        while start < ids.len() {
            let mut end = start;
            let mut rows = 0usize;
            let mut merged = 0usize;
            while end < ids.len() {
                let r = ids[end].len();
                let m: usize = imgs[end].iter().map(EncodedImage::tokens).sum();
                if end > start
                    && (end - start >= shape.seqs
                        || rows + r > shape.rows
                        || merged + m > max_merged)
                {
                    break;
                }
                rows += r;
                merged += m;
                end += 1;
            }
            loop {
                match self.run_packed_chunk(
                    &ids[start..end],
                    &spans[start..end],
                    &imgs[start..end],
                    &opts[start..end],
                    (deepstack, hidden),
                ) {
                    Ok(chunk) => {
                        out.extend(chunk);
                        start = end;
                        break;
                    }
                    Err(e) if is_oom(&*e) && end - start > 1 => {
                        end = start + (end - start) / 2;
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(out)
    }

    /// The same for ids, a few texts per launch.
    pub fn embed_ids(&mut self, ids: &[Vec<u32>]) -> Result<Vec<Vec<f32>>, Error> {
        let shape = self.prep.shape;
        for (at, t) in ids.iter().enumerate() {
            if t.is_empty() || t.len() > shape.max_tokens {
                return Err(Refused(format!("text {at} has {} tokens", t.len()), "input").into());
            }
        }
        if self.vision.is_some() {
            let seqs: Vec<&[u32]> = ids.iter().map(Vec::as_slice).collect();
            let spans = vec![&[][..]; ids.len()];
            let imgs = vec![&[][..]; ids.len()];
            let opts = vec![EmbedOptions::default(); ids.len()];
            return self.run_packed(&seqs, &spans, &imgs, &opts);
        }
        let mut out = vec![Vec::new(); ids.len()];
        if self.padded && !self.gpu && ids.len() > 1 {
            let waves = pack_cpu_waves(ids, shape);
            if waves.len() > 1 {
                let batches: Vec<Vec<Tensor>> = waves.iter().map(|w| wave_inputs(ids, w)).collect();
                let results = self.model.run_batch(&batches)?;
                for (wave, got) in waves.iter().zip(&results) {
                    pool_wave(wave, got[0].floats()?, &mut out);
                }
                return Ok(out);
            }
            for wave in &waves {
                let inputs = wave_inputs(ids, wave);
                let got = self.model.run(&inputs)?;
                pool_wave(wave, got[0].floats()?, &mut out);
            }
            return Ok(out);
        }
        for group in groups(ids, self.padded, shape) {
            self.run_group(ids, &group, &mut out)?;
        }
        Ok(out)
    }

    /// Runs `group`, halving it on OOM before surfacing an error.
    fn run_group(
        &mut self,
        ids: &[Vec<u32>],
        group: &[usize],
        out: &mut [Vec<f32>],
    ) -> Result<(), Error> {
        match self.launch(ids, group) {
            Ok(got) => {
                for (&i, v) in group.iter().zip(got) {
                    out[i] = v;
                }
                Ok(())
            }
            Err(e) if is_oom(&*e) && group.len() > 1 => {
                let mid = group.len() / 2;
                self.run_group(ids, &group[..mid], out)?;
                self.run_group(ids, &group[mid..], out)
            }
            Err(e) => Err(e),
        }
    }

    /// One launch of `group`, padded to its longest text.
    fn launch(&mut self, ids: &[Vec<u32>], group: &[usize]) -> Result<Vec<Vec<f32>>, Error> {
        let lens: Vec<usize> = group.iter().map(|&i| ids[i].len()).collect();
        let (n, len) = (lens.len(), lens.iter().copied().max().unwrap_or(1));
        let mut tokens = vec![0; n * len];
        for (row, &i) in tokens.chunks_mut(len).zip(group) {
            row[..ids[i].len()].copy_from_slice(&ids[i]);
        }
        let positions = (0..n).flat_map(|_| 0..len as u32).collect();
        let shape = vec![n, len];
        let mut inputs = vec![
            Tensor::u32(shape.clone(), tokens),
            Tensor::u32(shape, positions),
        ];
        if self.padded {
            // Each row lists its own text's keys. `len` lists none.
            let mut lists = Vec::with_capacity(n * len * len);
            for &own in &lens {
                let own = own as u32;
                let list = (0..len as u32).map(|j| if j < own { j } else { len as u32 });
                let list: Vec<u32> = list.collect();
                (0..len).for_each(|_| lists.extend_from_slice(&list));
            }
            inputs.push(Tensor::u32(vec![n, len, len], lists));
        }
        let got = self.model.run(&inputs)?;
        Ok(pool(got[0].floats()?, &lens, len, self.padded))
    }
}

/// One queued request waiting for coalesced worker execution.
struct Job<P, R> {
    seqs: usize,
    rows: usize,
    merged: usize,
    payload: P,
    scope: Option<tessera_engine::check::Scope>,
    reply: mpsc::SyncSender<Result<R, Error>>,
    _queued: QueuedGuard,
}

struct QueueState<P, R> {
    pending: VecDeque<Job<P, R>>,
    closed: bool,
}

/// Drains one coalesced wave of queued jobs within `limits`.
fn drain_batch<P, R>(pending: &mut VecDeque<Job<P, R>>, limits: Limits) -> Vec<Job<P, R>> {
    let Some(first) = pending.pop_front() else {
        return Vec::new();
    };
    let mut seqs = first.seqs;
    let mut rows = first.rows;
    let mut merged = first.merged;
    let scoped = first.scope.is_some();
    let mut batch = vec![first];
    while let Some(next) = pending.front() {
        if scoped || next.scope.is_some() {
            break;
        }
        if seqs + next.seqs > limits.seqs
            || rows + next.rows > limits.rows
            || merged + next.merged > limits.merged
        {
            break;
        }
        let job = pending.pop_front().unwrap();
        seqs += job.seqs;
        rows += job.rows;
        merged += job.merged;
        batch.push(job);
    }
    batch
}

/// Closes the queue and fails its jobs when dropped.
struct Closer<P, R>(Arc<(Mutex<QueueState<P, R>>, Condvar)>);

impl<P, R> Drop for Closer<P, R> {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.0;
        if let Ok(mut guard) = lock.lock() {
            guard.closed = true;
            guard.pending.clear();
            cvar.notify_all();
        }
    }
}

/// Worker thread that dynamically coalesces concurrent requests into batches.
pub(crate) struct BatchWorker<P: Send + 'static, R: Send + 'static> {
    state: Closer<P, R>,
}

impl<P: Send + 'static, R: Send + 'static> BatchWorker<P, R> {
    /// Spawns a coalescing worker initialized by `open`.
    pub(crate) fn spawn<T: 'static, M: Send + 'static>(
        open: impl FnOnce() -> Result<(T, M, Limits), Error> + Send + 'static,
        mut run: impl FnMut(&mut T, &[P]) -> Result<Vec<R>, Error> + Send + 'static,
    ) -> Result<(Self, M), Error> {
        let state = Arc::new((
            Mutex::new(QueueState::<P, R> {
                pending: VecDeque::new(),
                closed: false,
            }),
            Condvar::new(),
        ));
        let worker_state = Closer(state.clone());
        let open = crate::worker::scoped(move || open().map(|(t, m, l)| ((t, l), m)));
        let meta = spawn_ready(
            "tessera-embed",
            open,
            move |(mut target, limits): (T, Limits)| {
                let (lock, cvar) = &*worker_state.0;
                loop {
                    let batch = {
                        let mut guard = match lock.lock() {
                            Ok(g) => g,
                            Err(_) => return,
                        };
                        while guard.pending.is_empty() && !guard.closed {
                            guard = match cvar.wait(guard) {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                        }
                        if guard.pending.is_empty() {
                            return;
                        }
                        drain_batch(&mut guard.pending, limits)
                    };
                    let scope = batch[0].scope.clone();
                    let count = batch.len() as u64;
                    let (payloads, replies): (Vec<P>, Vec<_>) =
                        batch.into_iter().map(|j| (j.payload, j.reply)).unzip();
                    RUNNING.add(count);
                    let _running = BatchRunning(count);
                    let res = match scope {
                        Some(scope) => scope.run(|| run(&mut target, &payloads)),
                        None => run(&mut target, &payloads),
                    };
                    drop(_running);
                    match res {
                        Ok(results) => {
                            for (reply, item) in replies.into_iter().zip(results) {
                                let _ = reply.send(Ok(item));
                            }
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            let refused = e.downcast_ref::<Refused>().map(|r| (r.0.clone(), r.1));
                            let oom = refused.is_none() && is_oom(&*e);
                            if refused.is_none() {
                                eprintln!("tesserax: embed: {msg}");
                            }
                            for reply in replies {
                                let err: Error = match &refused {
                                    Some((m, p)) => Refused(m.clone(), p).into(),
                                    None if oom => OverBudget(msg.clone()).into(),
                                    None => msg.clone().into(),
                                };
                                let _ = reply.send(Err(err));
                            }
                        }
                    }
                }
            },
        )?;
        let state = Closer(state);
        Ok((Self { state }, meta))
    }

    /// Enqueues a preprocessed job and waits for its coalesced result.
    pub(crate) fn submit(
        &self,
        seqs: usize,
        rows: usize,
        merged: usize,
        payload: P,
    ) -> Result<R, Error> {
        let (reply, answered) = mpsc::sync_channel(1);
        let (lock, cvar) = &*self.state.0;
        {
            let mut guard = lock.lock().map_err(|_| "the model stopped")?;
            if guard.closed {
                return Err("the model stopped".into());
            }
            guard.pending.push_back(Job {
                seqs,
                rows,
                merged,
                payload,
                scope: tessera_engine::check::current_scope(),
                reply,
                _queued: QueuedGuard::enter(),
            });
            cvar.notify_one();
        }
        answered.recv().map_err(|_| "the model stopped")?
    }

    #[cfg(test)]
    pub(crate) fn pending(&self) -> usize {
        self.state.0.0.lock().map(|g| g.pending.len()).unwrap_or(0)
    }
}

/// Coalescing embedder worker with off-worker preprocessing.
pub struct Threaded {
    prep: Arc<Prep>,
    worker: BatchWorker<(Prepared, EmbedOptions), Embedded>,
}

impl Threaded {
    /// Opens the model in `dir` on a new coalescing thread.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        config: Overrides,
        progress: Progress,
    ) -> Result<Self, Error> {
        Self::open_lower(dir, settings, config, Lower::default(), progress)
    }

    /// Opens the model in `dir` under `lower` choices.
    pub fn open_lower(
        dir: PathBuf,
        settings: Settings,
        config: Overrides,
        lower: Lower,
        progress: Progress,
    ) -> Result<Self, Error> {
        let (worker, prep) = BatchWorker::spawn(
            move || {
                let embedder = Embedder::open_lower(&dir, &settings, &config, &lower, &progress)?;
                note!(progress, "{}: embedder loaded", embedder.device());
                let prep = embedder.prep.clone();
                let limits = prep.limits();
                Ok((embedder, prep, limits))
            },
            |embedder, batch| {
                BATCHES.add(1);
                let refs: Vec<(&Prepared, EmbedOptions)> =
                    batch.iter().map(|(p, opt)| (p, *opt)).collect();
                embedder.run_coalesced(&refs)
            },
        )?;
        Ok(Self { prep, worker })
    }
}

impl Embed for Threaded {
    fn info(&self) -> Option<EmbedInfo> {
        Some(EmbedInfo {
            dimensions: self.prep.hidden,
            max_tokens: self.prep.shape.max_tokens,
            vision: self.prep.has_vision,
        })
    }

    fn embed(&self, texts: &[String]) -> Result<Embedded, Error> {
        let inputs: Vec<EmbedInput> = texts.iter().cloned().map(EmbedInput::Text).collect();
        self.embed_inputs(&inputs, EmbedOptions::default())
    }

    fn embed_inputs(
        &self,
        inputs: &[EmbedInput],
        options: EmbedOptions,
    ) -> Result<Embedded, Error> {
        let started = Instant::now();
        let prep = self.prep.prepare(inputs, options)?;
        let (seqs, rows, merged) = (prep.ids.len(), prep.tokens, prep.merged);
        PROMPT.add(prep.tokens as u64);
        let out = self.worker.submit(seqs, rows, merged, (prep, options))?;
        REQUEST_SECONDS.observe(started.elapsed().as_micros() as u64);
        Ok(out)
    }
}

impl Tokens for Threaded {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.prep.tokens(text)
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.prep.tokenizer.decode(ids)
    }
}
