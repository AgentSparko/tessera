//! The Clef-2 joint schema head beside its backbone.

use std::collections::{HashMap, VecDeque};
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};
use tessera_bundle_core::arch::Spot;
use tessera_bundle_core::names::repo;
use tessera_bundle_core::{Overrides, pull};
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::clef_head::{Config, program};
use tessera_engine::metrics::{Histogram, QueuedGuard, enter_request};
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::{
    Filed, Graph, Model, ModelInput, Pins, PleStore, Recipe, Row, Settings, StepInput, StepRunner,
    Tensor, Wants, Weight,
};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Read<T> = std::result::Result<T, CpError>;

const CONFIG: &str = "joint_head_config.json";
const WEIGHTS: &str = "joint_head.safetensors";

tessera_engine::metric_registry!(CLEF = "clef");

macro_rules! clef_counter {
    ($name:ident, $metric:literal, $help:literal) => {
        tessera_engine::metric!($name in CLEF = Counter $metric, $help);
    };
}

macro_rules! clef_hist {
    ($vis:vis $name:ident, $metric:literal, $help:literal, $bounds:expr) => {
        tessera_engine::metric!($vis $name = $metric, $help, 1_000_000, $bounds);
    };
}

clef_counter!(
    BATCHES,
    "tessera:clef_batches_total",
    "Clef-2 GPU batches launched."
);
clef_counter!(
    SOLO_CHUNKED,
    "tessera:clef_solo_chunked_total",
    "Clef-2 prompts exceeding chunk_rows that bypassed multi-slot batching."
);
clef_counter!(
    FIELDS,
    "tessera:clef_fields_total",
    "Clef-2 schema fields scored."
);
clef_counter!(
    OPTIONS,
    "tessera:clef_options_total",
    "Clef-2 schema options scored."
);
clef_hist!(
    pub REQUEST_SECONDS,
    "tessera:clef_request_seconds",
    "Seconds per full Clef-2 decide request.",
    [
        10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000,
        10_000_000, 20_000_000, 30_000_000, 60_000_000
    ]
);
clef_hist!(
    pub PREP_SECONDS,
    "tessera:clef_prep_seconds",
    "Seconds spent in Clef-2 caller-side prep.",
    [
        500, 1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000,
        5_000_000
    ]
);
clef_hist!(
    QUEUE_WAIT,
    "tessera:clef_queue_wait_seconds",
    "Seconds Clef-2 requests waited before GPU batch start.",
    [
        1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000,
        5_000_000, 10_000_000, 30_000_000, 60_000_000
    ]
);
clef_hist!(
    BATCH_SECONDS,
    "tessera:clef_batch_seconds",
    "Seconds per Clef-2 GPU score_batch execution.",
    [
        5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000,
        10_000_000, 30_000_000, 60_000_000
    ]
);

/// Observes elapsed microseconds into a histogram on drop.
pub struct ClefTimer(&'static Histogram, Instant);

impl ClefTimer {
    /// Starts timing a histogram from `started`.
    pub fn from(metric: &'static Histogram, started: Instant) -> Self {
        Self(metric, started)
    }
}

impl Drop for ClefTimer {
    fn drop(&mut self) {
        self.0.observe(self.1.elapsed().as_micros() as u64);
    }
}

tessera_bundle_core::arch!(
    "clef_head",
    [Spot::Class("ClefJointSchemaHead")],
    rules: include_str!("../../names/clef_head.json"),
);

/// The head graph with its weights and their forms.
pub struct Head {
    pub graph: Graph,
    pub weights: Vec<Weight>,
    pub pins: Pins,
}

/// Splits cross-attention `in_proj` tensors into Q and KV parts.
pub(crate) struct SplitCross {
    inner: Box<dyn Offer>,
    slices: Vec<Slice>,
    /// Mapped `(src_name, row_off, row_len, total_rows, row_elems, stored)`.
    map: HashMap<String, (String, usize, usize, usize, usize, Stored)>,
}

impl SplitCross {
    pub(crate) fn wrap(inner: Box<dyn Offer>, width: usize) -> Box<dyn Offer> {
        let total = width * 3;
        let (mut slices, mut map) = (Vec::new(), HashMap::new());
        for s in inner.slices() {
            let split = [
                (".attention.in_proj_weight", ".attention.", ".weight"),
                (
                    ".multihead_attn.in_proj_weight",
                    ".multihead_attn.",
                    ".weight",
                ),
                (".attention.in_proj_bias", ".attention.", ".bias"),
                (".multihead_attn.in_proj_bias", ".multihead_attn.", ".bias"),
            ]
            .into_iter()
            .find_map(|(suf, mid, tail)| {
                s.name
                    .strip_suffix(suf)
                    .map(|p| (format!("{p}{mid}"), tail))
            });
            let Some((pre, tail)) = split.filter(|_| s.shape.first() == Some(&total)) else {
                slices.push(s);
                continue;
            };
            let elems: usize = s.shape[1..].iter().product();
            for (tag, off, len) in [("q_proj", 0, width), ("kv_proj", width, width * 2)] {
                let mut shape = s.shape.clone();
                shape[0] = len;
                let name = format!("{pre}{tag}{tail}");
                map.insert(
                    name.clone(),
                    (s.name.clone(), off, len, total, elems, s.stored),
                );
                slices.push(Slice {
                    name,
                    shape,
                    stored: s.stored,
                });
            }
        }
        Box::new(Self { inner, slices, map })
    }
}

impl Offer for SplitCross {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn is_decoded_float(&self, name: &str) -> bool {
        match self.map.get(name) {
            Some((src, ..)) => self.inner.is_decoded_float(src),
            None => self.inner.is_decoded_float(name),
        }
    }
    fn share_align(&self, name: &str) -> Option<[usize; 2]> {
        match self.map.get(name) {
            Some((src, ..)) => self.inner.share_align(src),
            None => self.inner.share_align(name),
        }
    }
    fn input_scale(&self, name: &str) -> Option<f32> {
        let src = self.map.get(name).map_or(name, |m| &m.0);
        self.inner.input_scale(src)
    }
    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        let Some((src, off, len, _, elems, _)) = self.map.get(name) else {
            return self.inner.floats(name);
        };
        let all = self.inner.floats(src)?;
        let (start, end) = (off * elems, (off + len) * elems);
        all.get(start..end)
            .map(<[f32]>::to_vec)
            .ok_or_else(|| CpError::Format(format!("{name} slice exceeds {}", all.len())))
    }
    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        let Some((src, off, len, total, elems, stored)) = self.map.get(name) else {
            return self.inner.packed(name);
        };
        let raw = self.inner.packed(src)?;
        let Stored::Form(form) = *stored else {
            return Err(CpError::DType(format!("{src} has non-form storage")));
        };
        form.share(&raw, [1, *total, *elems], [*off, *len])
            .ok_or_else(|| CpError::Format(format!("{src} split cut {} blocks", form.name())))
    }
    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        (!self.map.contains_key(name))
            .then(|| self.inner.filed(name))
            .flatten()
    }
    fn origin(&self) -> Option<String> {
        self.inner.origin()
    }
    fn notes(&self) -> Vec<String> {
        self.inner.notes()
    }
}
/// The head in `dir`, bounded by `[rows, fields, options]`.
pub fn open(dir: &Path, bounds: [u64; 3], overrides: &Overrides) -> Result<Head> {
    let config = overrides.read(CONFIG, Some(&dir.join(CONFIG)), |k| Config::read(k, bounds))?;
    let graph = program(&config);
    let raw = tessera_checkpoint::open(&dir.join(WEIGHTS), None)?;
    let offer = SplitCross::wrap(raw, config.width as usize);
    let rules = repo("clef_head").unwrap_or_default();
    let (weights, pins) = pull(&graph, offer.as_ref(), 0, &[&rules])?;
    Ok(Head {
        graph,
        weights,
        pins,
    })
}

const OUTPUT: &str = "lm_head.weight";

/// Output embedding rows, one for each option word.
pub struct Lexicon {
    rows: Rows,
    vocab: usize,
    width: usize,
}

enum Rows {
    Disk(Box<dyn Offer>, Mutex<HashMap<u32, Box<[f32]>>>),
    Whole(Vec<f32>),
}

impl Lexicon {
    /// Opens the output embedding using an optional `manifest`.
    pub fn open_manifest(dir: &Path, manifest: Option<&str>) -> Result<Self> {
        let offer = tessera_bundle_core::offer(dir, manifest)?;
        let slice = (offer.slices().into_iter())
            .find(|s| s.name == OUTPUT)
            .ok_or("the backbone has no lm_head.weight")?;
        let vocab = *slice.shape.first().ok_or("lm_head.weight has no rows")?;
        let width = *slice.shape.last().ok_or("lm_head.weight has no shape")?;
        // A quantized head has no float rows: read it whole.
        let rows = match offer.float_rows(OUTPUT, (0, 1)) {
            Ok(_) => Rows::Disk(offer, Mutex::new(HashMap::new())),
            Err(_) => Rows::Whole(offer.floats(OUTPUT)?),
        };
        Ok(Self { rows, vocab, width })
    }

    /// The mean of the rows for `ids`.
    pub fn mean(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut sum = vec![0.0f32; self.width];
        match &self.rows {
            Rows::Disk(offer, cache) => {
                let mut map = cache.lock().map_err(|_| "lexicon cache poisoned")?;
                for &id in ids {
                    let at = id as usize;
                    if at >= self.vocab {
                        return Err(format!("token {id} exceeds vocab {}", self.vocab).into());
                    }
                    let row = match map.entry(id) {
                        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(offer.float_rows(OUTPUT, (at, 1))?.into_boxed_slice())
                        }
                    };
                    for (s, &v) in sum.iter_mut().zip(row.iter()) {
                        *s += v;
                    }
                }
            }
            Rows::Whole(all) => {
                for &id in ids {
                    let at = id as usize;
                    if at >= self.vocab {
                        return Err(format!("token {id} exceeds vocab {}", self.vocab).into());
                    }
                    let row = &all[at * self.width..(at + 1) * self.width];
                    for (s, &v) in sum.iter_mut().zip(row.iter()) {
                        *s += v;
                    }
                }
            }
        }
        let n = ids.len().max(1) as f32;
        for s in &mut sum {
            *s /= n;
        }
        Ok(sum)
    }
}

/// Scores added to options a field does not own.
const OFF: f32 = -1e30;
/// Minimum bucketed row, span, field, and option counts.
const ROWS_FLOOR: usize = 128;
const SPANS_FLOOR: usize = 32;
const FIELDS_FLOOR: usize = 4;
const OPTIONS_FLOOR: usize = 16;

/// Rounds `n` up to a power-of-two bucket within `max`.
fn bucket(n: usize, floor: usize, max: usize) -> usize {
    let p = n.max(1).checked_next_power_of_two().unwrap_or(max);
    p.max(floor).min(max).max(n)
}

/// Rounds `n` up to a half-step power-of-two bucket.
fn bucket_rows(n: usize, floor: usize, max: usize) -> usize {
    let p = n
        .max(1)
        .checked_next_power_of_two()
        .unwrap_or(max)
        .max(floor);
    let mid = p - (p >> 2);
    let target = if n <= mid && mid >= floor { mid } else { p };
    target.min(max).max(n)
}

/// Pads row-major `[r, c]` matrix to `[rb, cb]`.
fn pad_mat(src: Vec<f32>, [r, c]: [usize; 2], [rb, cb]: [usize; 2], fill: f32) -> Vec<f32> {
    if r == rb && c == cb {
        return src;
    }
    let mut out = vec![fill; rb * cb];
    for i in 0..r {
        out[i * cb..i * cb + c].copy_from_slice(&src[i * c..(i + 1) * c]);
    }
    out
}

/// Zero-pads `[r, width]` F32 tensor to `[rb, width]`.
fn pad_rows(rows: Tensor, rb: usize) -> Result<Tensor> {
    let [r, w] = rows.shape[..] else {
        return Err("head rows must be rank 2".into());
    };
    if r == rb {
        return Ok(rows);
    }
    let mut out = vec![0.0f32; rb * w];
    out[..r * w].copy_from_slice(rows.floats()?);
    Ok(Tensor::f32(vec![rb, w], out))
}

/// Schema-head buffers prepared off the GPU thread.
pub struct PreparedHead {
    span_ids: Vec<u32>,
    last_id: u32,
    fields: usize,
    options: usize,
    width: usize,
    pool_f: Vec<f32>,
    pool_o: Vec<f32>,
    lexical: Vec<f32>,
    owner: Vec<u32>,
    kinds: Vec<u32>,
    member: Vec<f32>,
}

impl PreparedHead {
    /// Pads the thirteen non-row head buffers within `bounds`.
    fn tail_inputs(mut self, bounds: [usize; 3]) -> ([Tensor; 13], usize) {
        let (spans, fields, options) = (self.span_ids.len(), self.fields, self.options);
        let spans_b = bucket(spans, SPANS_FLOOR, bounds[0]);
        let fields_b = bucket(fields, FIELDS_FLOOR, bounds[1]);
        let options_b = bucket(options, OPTIONS_FLOOR, bounds[2]);
        self.span_ids.resize(spans_b, 0);
        let pool_f = pad_mat(self.pool_f, [fields, spans], [fields_b, spans_b], 0.0);
        let pool_o = pad_mat(self.pool_o, [options, spans], [options_b, spans_b], 0.0);
        self.lexical.resize(options_b * self.width, 0.0);
        self.owner.resize(options_b, 0);
        self.kinds.resize(fields_b, 0);
        let mut member = pad_mat(self.member, [fields, options], [fields_b, options_b], OFF);
        for f in fields..fields_b {
            member[f * options_b] = 0.0;
        }
        let field_last = fields.saturating_sub(1) as u32;
        (
            [
                Tensor::u32(vec![spans_b], self.span_ids),
                Tensor::u32(vec![1], vec![self.last_id]),
                Tensor::f32(vec![fields_b, spans_b], pool_f),
                Tensor::f32(vec![options_b, spans_b], pool_o),
                Tensor::f32(vec![options_b, self.width], self.lexical),
                Tensor::u32(vec![options_b], self.owner),
                Tensor::u32(vec![fields_b], self.kinds),
                Tensor::f32(vec![fields_b, options_b], member),
                Tensor::u32(vec![options_b], vec![0; options_b]),
                Tensor::u32(vec![options_b], vec![self.last_id; options_b]),
                Tensor::u32(vec![fields_b], vec![0; fields_b]),
                Tensor::u32(vec![fields_b], vec![self.last_id; fields_b]),
                Tensor::u32(vec![fields_b], vec![field_last; fields_b]),
            ],
            options,
        )
    }
}

/// Packs spans, lexicon means, and field masks for one record.
pub fn prepare_head(
    lexicon: &Lexicon,
    ids: &[u32],
    questions: &[(usize, usize)],
    options: &[(usize, usize)],
    owner: &[u32],
    kinds: &[u32],
) -> Result<PreparedHead> {
    let (span_ids, pool_f, pool_o) = pack_spans(questions, options);
    let mut lexical = Vec::with_capacity(options.len() * lexicon.width);
    for &(from, to) in options {
        lexical.extend(lexicon.mean(&ids[from..to])?);
    }
    let mut member = vec![OFF; kinds.len() * options.len()];
    for (o, &f) in owner.iter().enumerate() {
        member[f as usize * options.len() + o] = 0.0;
    }
    Ok(PreparedHead {
        span_ids,
        last_id: (ids.len() - 1) as u32,
        fields: kinds.len(),
        options: options.len(),
        width: lexicon.width,
        pool_f,
        pool_o,
        lexical,
        owner: owner.to_vec(),
        kinds: kinds.to_vec(),
        member,
    })
}

/// The recipe's `[config.pipeline]` bounds for Clef-2.
#[derive(Clone, Copy)]
pub struct ClefLimits {
    /// Prompt tokens, the state cut to fit.
    pub rows: usize,
    pub fields: usize,
    /// Options over all fields.
    pub options: usize,
    /// Concurrent requests per ragged backbone launch.
    pub slots: usize,
    /// Backbone rows per single-request prefill chunk.
    pub chunk_rows: usize,
    /// Max combined rows per ragged multi-slot batch.
    pub batch_rows: usize,
}

impl ClefLimits {
    /// Reads `[config.pipeline]` bounds, applying server overrides.
    pub fn read(config: &Overrides, slots: Option<usize>, batch: Option<usize>) -> Result<Self> {
        let mut explicit_chunk: Option<usize> = None;
        let read = config.read("pipeline", None, |k| {
            explicit_chunk = k.or(&["chunk_rows"], None);
            let batch_rows = k.or(&["batch_rows"], 2048);
            Self {
                rows: k.or(&["rows"], 16384),
                fields: k.or(&["fields"], 64),
                options: k.or(&["options"], 512),
                slots: k.or(&["slots"], 4),
                chunk_rows: explicit_chunk.unwrap_or(batch_rows),
                batch_rows,
            }
        });
        let mut l = read.map_err(|e| format!("clef [config.pipeline]:\n{e}"))?;
        if let Some(s) = slots {
            l.slots = s;
        }
        if let Some(b) = batch {
            l.batch_rows = b;
            if explicit_chunk.is_none() {
                l.chunk_rows = b;
            }
        }
        let max = l.rows.max(1);
        l.slots = l.slots.clamp(1, 64);
        l.batch_rows = l.batch_rows.clamp(1, max);
        l.chunk_rows = l.chunk_rows.clamp(1, l.batch_rows);
        Ok(l)
    }
}

/// Max coalesce window when peer requests are preparing concurrently.
const COALESCE: Duration = Duration::from_millis(5);

struct Job {
    ids: Vec<u32>,
    head: PreparedHead,
    scope: Option<tessera_engine::check::Scope>,
    reply: mpsc::Sender<Result<Vec<f32>>>,
    enqueued: Instant,
    _queued: QueuedGuard,
}

type Queued = (Job, ClefFlight);

/// RAII in-flight request counter for adaptive micro-batch coalescing.
pub struct ClefFlight(Arc<AtomicUsize>);

impl Drop for ClefFlight {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Drains ready jobs and coalesces preparing peers into one batch.
fn collect(
    first: Job,
    queue: &mpsc::Receiver<Queued>,
    pending: &mut VecDeque<Job>,
    flight: &AtomicUsize,
    l: ClefLimits,
) -> Vec<Job> {
    let mut batch = vec![first];
    let mut rows = batch[0].ids.len();
    if rows > l.chunk_rows || l.slots <= 1 || batch[0].scope.is_some() {
        return batch;
    }
    let mut deferred = VecDeque::new();
    while let Some(next) = pending.pop_front() {
        let n = next.ids.len();
        if batch.len() < l.slots
            && next.scope.is_none()
            && n <= l.chunk_rows
            && rows + n <= l.batch_rows
        {
            rows += n;
            batch.push(next);
        } else {
            deferred.push_back(next);
        }
    }
    *pending = deferred;
    let deadline = Instant::now() + COALESCE;
    while batch.len() < l.slots && rows < l.batch_rows {
        let next = match queue.try_recv() {
            Ok((job, f)) => {
                drop(f);
                Some(job)
            }
            Err(mpsc::TryRecvError::Empty) => {
                if !pending.is_empty() || flight.load(Ordering::Acquire) == 0 {
                    None
                } else {
                    match deadline.checked_duration_since(Instant::now()) {
                        Some(rem) if !rem.is_zero() => {
                            queue.recv_timeout(rem).ok().map(|(j, f)| {
                                drop(f);
                                j
                            })
                        }
                        _ => None,
                    }
                }
            }
            Err(mpsc::TryRecvError::Disconnected) => None,
        };
        let Some(next) = next else {
            break;
        };
        let n = next.ids.len();
        if next.scope.is_none() && n <= l.chunk_rows && rows + n <= l.batch_rows {
            rows += n;
            batch.push(next);
        } else {
            pending.push_back(next);
        }
    }
    batch
}

/// Runs one collected batch and records its Clef-2 metrics.
fn run_batch(runner: &mut ClefRunner, mut batch: Vec<Job>, chunk_rows: usize) {
    let started = Instant::now();
    let count = batch.len();
    let solo_chunked = count == 1 && batch[0].ids.len() > chunk_rows;
    let scope = (count == 1).then(|| batch[0].scope.take()).flatten();
    let mut fields = 0u64;
    let mut options = 0u64;
    let mut inputs = Vec::with_capacity(count);
    let mut replies = Vec::with_capacity(count);
    let mut running = Vec::with_capacity(count);
    for job in batch {
        let wait_us = started.saturating_duration_since(job.enqueued).as_micros() as u64;
        QUEUE_WAIT.observe(wait_us);
        running.push(enter_request(job.ids.len(), true));
        fields += job.head.fields as u64;
        options += job.head.options as u64;
        inputs.push((job.ids, job.head));
        replies.push(job.reply);
    }
    BATCHES.add(1);
    FIELDS.add(fields);
    OPTIONS.add(options);
    if solo_chunked {
        SOLO_CHUNKED.add(1);
    }
    let _batch = ClefTimer::from(&BATCH_SECONDS, Instant::now());
    let out = match scope {
        Some(s) => s.run(|| runner.score_batch(inputs)),
        None => runner.score_batch(inputs),
    };
    drop(_batch);
    drop(running);
    for (reply, res) in replies.into_iter().zip(out) {
        let _ = reply.send(res);
    }
}

/// Dedicated GPU worker thread with ragged multi-slot batching.
pub struct ClefPool {
    work: Mutex<mpsc::Sender<Queued>>,
    flight: Arc<AtomicUsize>,
}

impl ClefPool {
    /// Spawns the Clef-2 GPU runner in the active sizer scope.
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        dir: PathBuf,
        l: ClefLimits,
        manifest: Option<String>,
        weight_dtype: Option<String>,
        recipe: Box<dyn FnOnce(Pins) -> Recipe + Send>,
        settings: Settings,
        config: Overrides,
        progress: Progress,
    ) -> Result<Self> {
        let (work, queue) = mpsc::channel::<Queued>();
        let (ready, opened) = mpsc::channel();
        let flight = Arc::new(AtomicUsize::new(0));
        let w_flight = Arc::clone(&flight);
        let scopes = tessera_engine::sizer::Scopes::current();
        std::thread::spawn(move || {
            scopes.run(move || {
                let bounds = [l.rows, l.fields, l.options];
                let mut runner = match ClefRunner::open(
                    &dir,
                    bounds,
                    l.slots,
                    l.chunk_rows,
                    manifest.as_deref(),
                    weight_dtype.as_deref(),
                    recipe,
                    &settings,
                    &config,
                    &progress,
                ) {
                    Ok(r) => r,
                    Err(e) => return drop(ready.send(Err(e))),
                };
                progress.note("clef loaded");
                if ready.send(Ok(())).is_err() {
                    return;
                }
                let mut pending = VecDeque::new();
                loop {
                    let first = match pending.pop_front() {
                        Some(job) => job,
                        None => match queue.recv() {
                            Ok((job, f)) => {
                                drop(f);
                                job
                            }
                            Err(_) => break,
                        },
                    };
                    let batch = collect(first, &queue, &mut pending, &w_flight, l);
                    run_batch(&mut runner, batch, l.chunk_rows);
                }
            });
        });
        opened.recv().map_err(|_| "the model thread stopped")??;
        Ok(Self {
            work: Mutex::new(work),
            flight,
        })
    }

    /// Marks one request entering caller-side prep for batch coalescing.
    pub fn enter(&self) -> ClefFlight {
        self.flight.fetch_add(1, Ordering::AcqRel);
        ClefFlight(Arc::clone(&self.flight))
    }

    /// Submits one prepared record to the GPU worker thread.
    pub fn score(&self, ids: Vec<u32>, head: PreparedHead, flight: ClefFlight) -> Result<Vec<f32>> {
        let scope = tessera_engine::check::current_scope();
        let (reply, answered) = mpsc::channel();
        let job = Job {
            ids,
            head,
            scope,
            reply,
            enqueued: Instant::now(),
            _queued: QueuedGuard::enter(),
        };
        let work = self.work.lock().map_err(|_| "the model stopped")?;
        work.send((job, flight)).map_err(|_| "the model stopped")?;
        drop(work);
        answered.recv().map_err(|_| "the model stopped")?
    }
}

/// Backbone and schema-head runner with ragged multi-slot batching.
struct ClefRunner {
    backbone: StepRunner,
    ple: Option<PleStore>,
    head: Model,
    bounds: [usize; 3],
    chunk_rows: usize,
}

/// Backbone hidden states for one record, on GPU or host.
enum RowSlice {
    Device {
        addr: u64,
        rows: usize,
        width: usize,
    },
    Host(Tensor),
}

impl ClefRunner {
    /// Opens the backbone step graph and schema head in `dir`.
    #[allow(clippy::too_many_arguments)]
    fn open(
        dir: &Path,
        bounds: [usize; 3],
        slots: usize,
        chunk_rows: usize,
        manifest: Option<&str>,
        weight_dtype: Option<&str>,
        recipe: impl FnOnce(Pins) -> Recipe,
        settings: &Settings,
        config: &Overrides,
        progress: &Progress,
    ) -> Result<Self> {
        let reading = progress.step("read model", Unit::Items, None);
        let h = tessera_bundle_core::hidden_step(
            dir,
            [slots as u64, bounds[0] as u64],
            config,
            manifest,
        )?
        .ok_or("model has no hidden-state step graph")?;
        let h = tessera_bundle_core::repack_hidden(h, weight_dtype)?;
        let head = open(dir, bounds.map(|n| n as u64), config)?;
        reading.finish();
        let (bb_rec, count) = (recipe(h.pins), h.graph.weights.len() as u32);
        let compiling = progress.step("compile", Unit::Items, None);
        let mut backbone = StepRunner::open(h.graph, bounds[0], &bb_rec, settings)?;
        compiling.finish();
        h.weights
            .each_counted(progress, count, |_| None, |at, w| backbone.load_one(at, w))?;
        let ple = h.ple.map(PleStore::open).transpose()?;
        let head_rec = Recipe {
            pins: head.pins,
            require_favored: false,
            ..bb_rec
        };
        let head = Model::open_loaded(head.graph, &head_rec, settings, &head.weights, progress)?;
        Ok(Self {
            backbone,
            ple,
            head,
            bounds,
            chunk_rows,
        })
    }

    fn chunk_inputs(&mut self, ids: &[u32], start: usize, end: usize) -> Result<Vec<Tensor>> {
        let len = end - start;
        let mut inputs = vec![
            Tensor::u32(vec![len], ids[start..end].to_vec()),
            Tensor::u32(vec![len], (start as u32..end as u32).collect()),
            Tensor::u32(vec![len], vec![0u32; len]),
        ];
        if let Some(ple) = &mut self.ple {
            let rs: Vec<Row> = (start..end)
                .map(|at| Row {
                    slot: 0,
                    token: ids[at],
                    position: at as u32,
                })
                .collect();
            inputs.push(ple.fill(&rs, len)?);
        }
        Ok(inputs)
    }

    fn rows(&mut self, ids: &[u32]) -> Result<RowSlice> {
        let (n, chunk) = (ids.len(), self.chunk_rows);
        if n <= chunk {
            let inputs = self.chunk_inputs(ids, 0, n)?;
            let step: Vec<StepInput<'_>> = inputs.iter().map(StepInput::Host).collect();
            let (outs, filled) =
                self.backbone
                    .launch_step(0, &step, n, n.saturating_sub(1), 1, Wants::ALL, true)?;
            let slot = outs[0];
            if let Some(addr) = self.backbone.output_addr(slot) {
                return Ok(RowSlice::Device {
                    addr,
                    rows: n,
                    width: slot.len / filled,
                });
            }
            let hidden = self.backbone.read_rows(slot, n, filled)?;
            let w = hidden.floats()?.len() / n;
            return Ok(RowSlice::Host(hidden.reshaped(vec![n, w])));
        }
        let rows_b = bucket_rows(n, ROWS_FLOOR, self.bounds[0]);
        let (mut all, mut width) = (Vec::new(), 0);
        for start in (0..n).step_by(chunk) {
            let end = (start + chunk).min(n);
            let len = end - start;
            let inputs = self.chunk_inputs(ids, start, end)?;
            let hidden = self
                .backbone
                .run_step(0, &inputs, len, end - 1, 1, Wants::ALL)?
                .remove(0);
            let chunk_f = hidden.floats()?;
            if width == 0 {
                width = chunk_f.len() / len;
                all.reserve(rows_b * width);
            }
            all.extend_from_slice(chunk_f);
        }
        all.resize(rows_b * width, 0.0);
        Ok(RowSlice::Host(Tensor::f32(vec![rows_b, width], all)))
    }

    fn rows_batch(&mut self, seqs: &[&[u32]]) -> Result<Vec<RowSlice>> {
        let total: usize = seqs.iter().map(|s| s.len()).sum();
        let (mut toks, mut pos, mut slots) = (
            Vec::with_capacity(total),
            Vec::with_capacity(total),
            Vec::with_capacity(total),
        );
        let mut ple_rows = self
            .ple
            .as_ref()
            .map(|_| Vec::with_capacity(total))
            .unwrap_or_default();
        let mut furthest = 0usize;
        for (idx, ids) in seqs.iter().enumerate() {
            let (s, n) = (idx as u32, ids.len());
            furthest = furthest.max(n.saturating_sub(1));
            toks.extend_from_slice(ids);
            pos.extend(0..n as u32);
            slots.extend(std::iter::repeat_n(s, n));
            if self.ple.is_some() {
                ple_rows.extend(ids.iter().enumerate().map(|(at, &token)| Row {
                    slot: s,
                    token,
                    position: at as u32,
                }));
            }
        }
        let mut inputs = vec![
            Tensor::u32(vec![total], toks),
            Tensor::u32(vec![total], pos),
            Tensor::u32(vec![total], slots),
        ];
        if let Some(ple) = &mut self.ple {
            inputs.push(ple.fill(&ple_rows, total)?);
        }
        let step: Vec<StepInput<'_>> = inputs.iter().map(StepInput::Host).collect();
        let (outs, filled) =
            self.backbone
                .launch_step(0, &step, total, furthest, seqs.len(), Wants::ALL, true)?;
        let slot = outs[0];
        if let Some(base) = self.backbone.output_addr(slot) {
            let width = slot.len / filled;
            let (mut at, mut out) = (0usize, Vec::with_capacity(seqs.len()));
            for ids in seqs {
                out.push(RowSlice::Device {
                    addr: base + (at * width * 4) as u64,
                    rows: ids.len(),
                    width,
                });
                at += ids.len();
            }
            return Ok(out);
        }
        let hidden = self.backbone.read_rows(slot, total, filled)?;
        let all = hidden.floats()?;
        let width = all.len() / total;
        let (mut at, mut out) = (0, Vec::with_capacity(seqs.len()));
        for ids in seqs {
            let next = at + ids.len() * width;
            out.push(RowSlice::Host(Tensor::f32(
                vec![ids.len(), width],
                all[at..next].to_vec(),
            )));
            at = next;
        }
        Ok(out)
    }

    fn score_one(&mut self, slice: RowSlice, head: PreparedHead) -> Result<Vec<f32>> {
        let (tail, keep) = head.tail_inputs(self.bounds);
        let host_rows;
        let first = match slice {
            RowSlice::Device { addr, rows, width } => ModelInput::DeviceRows {
                addr,
                rows,
                filled: bucket_rows(rows, ROWS_FLOOR, self.bounds[0]),
                width,
            },
            RowSlice::Host(tensor) => {
                let actual = *tensor.shape.first().ok_or("head rows must be rank 2")?;
                host_rows = pad_rows(tensor, bucket_rows(actual, ROWS_FLOOR, self.bounds[0]))?;
                ModelInput::Host(&host_rows)
            }
        };
        let mut ins = Vec::with_capacity(14);
        ins.push(first);
        ins.extend(tail.iter().map(ModelInput::Host));
        let got = self.head.run_inputs(&ins)?;
        Ok(got[0].floats()?[..keep].to_vec())
    }

    /// Runs the backbone and schema head over a ragged batch.
    fn score_batch(&mut self, items: Vec<(Vec<u32>, PreparedHead)>) -> Vec<Result<Vec<f32>>> {
        if items.len() == 1 {
            let (ids, head) = items.into_iter().next().expect("one");
            let res = self.rows(&ids).and_then(|rows| self.score_one(rows, head));
            return vec![res];
        }
        let seqs: Vec<&[u32]> = items.iter().map(|(ids, _)| ids.as_slice()).collect();
        let slices = match self.rows_batch(&seqs) {
            Ok(s) => s,
            Err(e) => {
                let msg = e.to_string();
                return (0..items.len()).map(|_| Err(msg.clone().into())).collect();
            }
        };
        items
            .into_iter()
            .zip(slices)
            .map(|((_, head), rows)| self.score_one(rows, head))
            .collect()
    }
}

/// Unique span row indices and compact mean-pool matrices.
fn pack_spans(
    questions: &[(usize, usize)],
    options: &[(usize, usize)],
) -> (Vec<u32>, Vec<f32>, Vec<f32>) {
    let (mut seen, mut ids) = (HashMap::<usize, usize>::new(), Vec::<u32>::new());
    for &(from, to) in questions.iter().chain(options) {
        for at in from..to {
            seen.entry(at).or_insert_with(|| {
                ids.push(at as u32);
                ids.len() - 1
            });
        }
    }
    let spans = ids.len();
    let pool = |list: &[(usize, usize)]| {
        let mut out = vec![0.0f32; list.len() * spans];
        for (row, &(from, to)) in out.chunks_mut(spans).zip(list) {
            let w = 1.0 / (to - from) as f32;
            for at in from..to {
                row[seen[&at]] = w;
            }
        }
        out
    };
    (ids, pool(questions), pool(options))
}
