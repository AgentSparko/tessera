//! YOLO26 object detection, pose, and open-vocab runner and server worker.

pub(crate) mod codec;
mod http;

use crate::Error;
use crate::api::{
    Detect, DetectInfo, DetectRequest, DetectResult, DetectTiming, Detection, Tokens,
};
use crate::vision::decode_image;
use codec::{
    FusedLevels, LetterboxMeta, LetterboxScratch, PromptBank, SharedBank, clean_labels,
    decode_full, default_labels, letterbox_rgb_into, resolve_classes, touch_lru,
};
pub use http::handle_detect;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;
use tessera_bundle::family::yolo26::{LoadedYolo26, Yolo26Variant, load_rect_batched};
use tessera_engine::form::F32_FORM;
use tessera_engine::progress::Progress;
use tessera_engine::yolo26::{Config, MAX_CLASSES, spatial_ids};
use tessera_engine::{DimName, Model, Profile, Recipe, Settings, Tensor};

thread_local! {
    static HTTP_SCRATCH: RefCell<LetterboxScratch> = RefCell::new(LetterboxScratch::default());
}

/// Notice text and rule counts returned by [`YoloRunner::explain_lowering`].
pub type LoweringExplain = (String, Vec<(String, usize)>);

type StaticOut = (Vec<f32>, Vec<f32>, Option<Vec<f32>>);

/// Default micro-batch ceiling for GPU HTTP serving.
const DEFAULT_GPU_MAX_BATCH: usize = 4;

/// Extra load options for YOLO26 detection, pose, and open-vocab models.
#[derive(Clone, Debug, Default)]
pub struct YoloOptions {
    pub weight_dtype: Option<String>,
    pub clip_path: Option<PathBuf>,
    pub classes: Vec<String>,
}

enum RunnerKind {
    Detect,
    Pose { kpts: usize, kpt_dim: usize },
    Yoloe { c3: usize, bank: SharedBank },
}

/// Synchronous single-resolution YOLO26 runner.
pub struct YoloRunner {
    model: Model,
    config: Config,
    labels: Vec<String>,
    ids: Vec<Tensor>,
    input: Tensor,
    batch_buf: Vec<f32>,
    max_batch: usize,
    scratch: LetterboxScratch,
    device: String,
    kind: RunnerKind,
}

impl YoloRunner {
    /// Opens a square YOLO26 runner (`imgsz x imgsz`).
    pub fn open(
        path: &Path,
        imgsz: u64,
        weight_dtype: Option<&str>,
        recipe: &Recipe,
        settings: &Settings,
        progress: &Progress,
    ) -> Result<Self, String> {
        let opts = YoloOptions {
            weight_dtype: weight_dtype.map(str::to_string),
            ..YoloOptions::default()
        };
        Self::open_with(path, imgsz, &opts, recipe, settings, progress)
    }

    /// Opens a square YOLO26/Pose26/YOLOE-26 runner with options.
    pub fn open_with(
        path: &Path,
        imgsz: u64,
        opts: &YoloOptions,
        recipe: &Recipe,
        settings: &Settings,
        progress: &Progress,
    ) -> Result<Self, String> {
        Self::open_inner(
            path, imgsz, imgsz, 1, opts, None, recipe, settings, progress,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_inner(
        path: &Path,
        img_h: u64,
        img_w: u64,
        want_batch: usize,
        opts: &YoloOptions,
        shared_bank: Option<SharedBank>,
        recipe: &Recipe,
        settings: &Settings,
        progress: &Progress,
    ) -> Result<Self, String> {
        let want_batch = want_batch.max(1) as u64;
        let LoadedYolo26 {
            config,
            variant,
            graph,
            weights,
            pins,
            labels,
        } = load_rect_batched(path, img_h, img_w, want_batch, opts.weight_dtype.as_deref())
            .map_err(|e| e.to_string())?;
        let (kind, labels) = match variant {
            Yolo26Variant::Detect => {
                let labels = if labels.is_empty() {
                    default_labels(config.nc as usize)
                } else {
                    labels
                };
                (RunnerKind::Detect, labels)
            }
            Yolo26Variant::Pose { kpts, kpt_dim } => {
                let labels = if labels.is_empty() {
                    vec!["person".into()]
                } else {
                    labels
                };
                (RunnerKind::Pose { kpts, kpt_dim }, labels)
            }
            Yolo26Variant::Yoloe(head) => {
                let c3 = head.c3;
                let bank = match shared_bank {
                    Some(b) => b,
                    None => Rc::new(RefCell::new(PromptBank::open(
                        path,
                        *head,
                        opts.clip_path.as_deref(),
                        &opts.classes,
                    )?)),
                };
                let labels = bank.borrow().default_labels.clone();
                (RunnerKind::Yoloe { c3, bank }, labels)
            }
        };
        let mut eff = recipe.clone();
        let mut merged = pins;
        if recipe.pins.activations.name() != F32_FORM.name() {
            merged = merged.activations(recipe.pins.activations);
        } else {
            merged = merged.activations(F32_FORM);
        }
        eff.pins = merged.kept(F32_FORM);
        let mut model = Model::open_loaded(graph, &eff, settings, &weights, progress)
            .map_err(|e| e.to_string())?;
        let device = model.device();
        let ids: Vec<Tensor> = spatial_ids(config.img_h, config.img_w)
            .tables
            .into_iter()
            .map(|(sh, data)| Tensor::u32(sh, data))
            .collect();
        let px = (config.img_h * config.img_w) as usize;
        let max_batch = if model.interpreted() {
            1
        } else {
            config.max_seqs as usize
        };
        let batch_buf = if max_batch > 1 {
            warm_batch_plans(&mut model, &ids, px, max_batch, &kind)?
        } else {
            if tessera_engine::sizer::counting() {
                let _ = warm_batch_plans(&mut model, &ids, px, 1, &kind)?;
            }
            Vec::new()
        };
        let input = Tensor::f32(vec![1, px, 3], vec![0.0f32; px * 3]);
        Ok(Self {
            model,
            config,
            labels,
            ids,
            input,
            batch_buf,
            max_batch,
            scratch: LetterboxScratch::default(),
            device,
            kind,
        })
    }

    /// Backend and hardware description for the loaded runner.
    pub fn device(&self) -> &str {
        &self.device
    }

    /// Model geometry and scale configuration.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Maximum dynamic batch size supported by this runner.
    pub(crate) fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// Serving task tag advertised on `/v1/models`.
    pub(crate) fn task(&self) -> &'static str {
        match self.kind {
            RunnerKind::Detect => "detect",
            RunnerKind::Pose { .. } => "pose",
            RunnerKind::Yoloe { .. } => "open_vocab",
        }
    }

    /// Toggles kernel-level profiling on the model runner.
    pub fn set_profiling(&mut self, on: bool) {
        self.model.set_profiling(on);
    }

    /// Takes the accumulated kernel profile, if enabled.
    pub fn take_profile(&mut self) -> Option<Profile> {
        self.model.take_profile()
    }

    /// Explains lowering and counts rules for batch-1.
    pub fn explain_lowering(&mut self) -> Result<Option<LoweringExplain>, Error> {
        let mut sizes = vec![(DimName::Seqs, 1)];
        if let RunnerKind::Yoloe { bank, .. } = &self.kind {
            sizes.push((
                DimName::named("Classes"),
                bank.borrow().default_labels.len() as u64,
            ));
        }
        let Some((report, plan)) = self.model.explain_launch(&sizes)? else {
            return Ok(None);
        };
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for step in &plan.steps {
            let key = format!("{} [{}]", step.kernel.name(), step.rule);
            *counts.entry(key).or_default() += 1;
        }
        let mut by_count: Vec<(String, usize)> = counts.into_iter().collect();
        by_count.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let notice = report
            .notice(true, "--explain-lowering")
            .unwrap_or_else(|| format!("fast-path clean ({} steps)", plan.steps.len()));
        Ok(Some((notice, by_count)))
    }

    /// Class labels for this model.
    pub(crate) fn labels(&self) -> &[String] {
        &self.labels
    }

    fn shared_bank(&self) -> Option<SharedBank> {
        match &self.kind {
            RunnerKind::Yoloe { bank, .. } => Some(bank.clone()),
            _ => None,
        }
    }

    fn detect_mode(&self) -> DetectMode {
        match self.kind {
            RunnerKind::Detect => DetectMode::Detect {
                nc: self.config.nc as usize,
            },
            RunnerKind::Pose { kpts, kpt_dim } => DetectMode::Pose {
                nc: self.config.nc as usize,
                kpts,
                kpt_dim,
            },
            RunnerKind::Yoloe { .. } => DetectMode::Yoloe,
        }
    }

    fn run_static_img(&mut self, img: &Tensor) -> Result<StaticOut, Error> {
        let mut inputs = Vec::with_capacity(self.ids.len() + 1);
        for t in &self.ids {
            inputs.push(t);
        }
        inputs.push(img);
        let outs = self.model.run_refs_static(&inputs, self.ids.len())?;
        let mut iter = outs.into_iter();
        let boxes = iter.next().ok_or("missing boxes output")?.into_f32()?;
        let scores = iter.next().ok_or("missing scores output")?.into_f32()?;
        let kpts = match iter.next() {
            Some(t) => Some(t.into_f32()?),
            None => None,
        };
        Ok((boxes, scores, kpts))
    }

    fn run_yoloe_img(
        &mut self,
        img: &Tensor,
        fused: FusedLevels,
        nc: usize,
        c3: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), Error> {
        let mut extra = Vec::with_capacity(6);
        for (w, b) in fused {
            extra.push(Tensor::f32(vec![nc, c3], w));
            extra.push(Tensor::f32(vec![nc], b));
        }
        let mut inputs = Vec::with_capacity(self.ids.len() + 1 + extra.len());
        for t in &self.ids {
            inputs.push(t);
        }
        inputs.push(img);
        for t in &extra {
            inputs.push(t);
        }
        let outs = self.model.run_refs_static(&inputs, self.ids.len())?;
        let mut iter = outs.into_iter();
        let boxes = iter.next().ok_or("missing boxes output")?.into_f32()?;
        let scores = iter.next().ok_or("missing scores output")?.into_f32()?;
        Ok((boxes, scores))
    }

    /// Runs a batch of `1..=max_batch` preprocessed NHWC `f32` frames.
    fn infer_batch_img(
        &mut self,
        img: &Tensor,
        batch: usize,
        classes: Option<&[String]>,
    ) -> Result<Vec<InferOut>, Error> {
        let (boxes, scores, kpts, labels, filter, inf_ms) = match &self.kind {
            RunnerKind::Yoloe { c3, bank } => {
                let c3 = *c3;
                let (fused, labels, filter) =
                    bank.borrow_mut().resolve(classes).map_err(Error::from)?;
                let nc = labels.len();
                let t_inf = Instant::now();
                let (boxes, scores) = self.run_yoloe_img(img, fused, nc, c3)?;
                let inf_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
                (boxes, scores, None, Some(labels), filter, inf_ms)
            }
            RunnerKind::Detect | RunnerKind::Pose { .. } => {
                let t_inf = Instant::now();
                let (boxes, scores, kpts) = self.run_static_img(img)?;
                let inf_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
                (boxes, scores, kpts, None, None, inf_ms)
            }
        };
        if batch == 1 {
            return Ok(vec![InferOut {
                boxes,
                scores,
                kpts,
                labels,
                filter,
                inf_ms,
            }]);
        }
        let box_n = boxes.len() / batch;
        let score_n = scores.len() / batch;
        let kpt_n = kpts.as_ref().map(|k| k.len() / batch).unwrap_or(0);
        let mut out = Vec::with_capacity(batch);
        for i in 0..batch {
            let b_slice = boxes[i * box_n..(i + 1) * box_n].to_vec();
            let s_slice = scores[i * score_n..(i + 1) * score_n].to_vec();
            let k_slice = kpts
                .as_ref()
                .map(|k| k[i * kpt_n..(i + 1) * kpt_n].to_vec());
            out.push(InferOut {
                boxes: b_slice,
                scores: s_slice,
                kpts: k_slice,
                labels: labels.clone(),
                filter: filter.clone(),
                inf_ms,
            });
        }
        Ok(out)
    }

    /// Runs `1..=max_batch` pooled pixel buffers in one forward call.
    fn infer_batch_jobs(
        &mut self,
        jobs: &mut [Job],
        classes: Option<&[String]>,
    ) -> Result<Vec<InferOut>, Error> {
        let px = (self.config.img_h * self.config.img_w) as usize;
        let frame_len = px * 3;
        for job in jobs.iter() {
            if job.pixels.len() != frame_len {
                return Err(
                    format!("expected {} floats, got {}", frame_len, job.pixels.len()).into(),
                );
            }
        }
        if jobs.len() == 1 {
            let raw = std::mem::take(&mut jobs[0].pixels);
            let img = Tensor::f32(vec![1, px, 3], raw);
            let res = self.infer_batch_img(&img, 1, classes);
            jobs[0].pixels = img.into_f32().unwrap_or_default();
            return res;
        }
        let batch = jobs.len();
        let mut packed = std::mem::take(&mut self.batch_buf);
        packed.clear();
        packed.reserve(batch * frame_len);
        for job in jobs.iter() {
            packed.extend_from_slice(&job.pixels);
        }
        let img = Tensor::f32(vec![batch, px, 3], packed);
        let res = self.infer_batch_img(&img, batch, classes);
        self.batch_buf = img.into_f32().unwrap_or_default();
        res
    }

    /// Runs letterbox, forward pass, and NMS-free postprocessing on RGB bytes.
    pub fn detect_rgb(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        req: &DetectRequest,
        decode_ms: f64,
    ) -> Result<DetectResult, Error> {
        if width == 0 || height == 0 || rgb.len() != width * height * 3 {
            return Err("invalid RGB image dimensions".into());
        }
        let mode = self.detect_mode();
        let filter = match mode {
            DetectMode::Yoloe => None,
            _ => resolve_classes(req.classes.as_deref(), &self.labels).map_err(Error::from)?,
        };
        let t_pre = Instant::now();
        let meta = {
            let mut view = self.input.view_mut();
            let dst = view.as_f32_mut()?;
            letterbox_rgb_into(
                rgb,
                width,
                height,
                self.config.img_w as usize,
                self.config.img_h as usize,
                dst,
                &mut self.scratch,
            )
        };
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let img = std::mem::replace(&mut self.input, Tensor::f32(vec![0], Vec::new()));
        let out_res = self.infer_batch_img(&img, 1, req.classes.as_deref());
        self.input = img;
        let out = out_res?.into_iter().next().ok_or("missing batch output")?;
        let t_post = Instant::now();
        let detections = decode_variant(mode, &out, &meta, req, &self.labels, filter.as_deref());
        let post_ms = t_post.elapsed().as_secs_f64() * 1000.0;
        Ok(DetectResult {
            width,
            height,
            detections,
            timing_ms: DetectTiming {
                decode: decode_ms,
                preprocess: pre_ms,
                inference: out.inf_ms,
                postprocess: post_ms,
                total: decode_ms + pre_ms + out.inf_ms + post_ms,
            },
        })
    }

    /// Decodes encoded image bytes and runs detection.
    #[cfg(test)]
    pub(crate) fn detect_bytes(&mut self, req: &DetectRequest) -> Result<DetectResult, Error> {
        let t_dec = Instant::now();
        let img = decode_image(&req.image)?;
        let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        self.detect_rgb(&img.pixels, img.width, img.height, req, dec_ms)
    }
}

/// Pre-plans `max_batch` then batch-1 to stabilize device buffers.
fn warm_batch_plans(
    model: &mut Model,
    ids: &[Tensor],
    px: usize,
    max_batch: usize,
    kind: &RunnerKind,
) -> Result<Vec<f32>, String> {
    let extra: Vec<Tensor> = match kind {
        RunnerKind::Yoloe { c3, bank } => {
            let nc = bank.borrow().default_labels.len();
            let mut v = Vec::with_capacity(6);
            for _ in 0..3 {
                v.push(Tensor::f32(vec![nc, *c3], vec![0.0f32; nc * *c3]));
                v.push(Tensor::f32(vec![nc], vec![0.0f32; nc]));
            }
            v
        }
        RunnerKind::Detect | RunnerKind::Pose { .. } => Vec::new(),
    };
    let mut plan_one = |img: &Tensor| -> Result<(), String> {
        let mut refs = Vec::with_capacity(ids.len() + 1 + extra.len());
        for t in ids {
            refs.push(t);
        }
        refs.push(img);
        for t in &extra {
            refs.push(t);
        }
        model.plan_for_refs(&refs).map_err(|e| e.to_string())
    };
    let big = Tensor::f32(vec![max_batch, px, 3], vec![0.0f32; max_batch * px * 3]);
    plan_one(&big)?;
    if max_batch > 1 {
        let one = Tensor::f32(vec![1, px, 3], vec![0.0f32; px * 3]);
        plan_one(&one)?;
    }
    Ok(big.into_f32().unwrap_or_default())
}

fn decode_variant(
    mode: DetectMode,
    out: &InferOut,
    meta: &LetterboxMeta,
    req: &DetectRequest,
    default_labels: &[String],
    filter: Option<&[usize]>,
) -> Vec<Detection> {
    match mode {
        DetectMode::Detect { nc } => decode_full(
            &out.boxes,
            &out.scores,
            nc,
            meta,
            req.conf,
            req.max_det,
            default_labels,
            filter,
            false,
            None,
        ),
        DetectMode::Pose { nc, kpts, kpt_dim } => decode_full(
            &out.boxes,
            &out.scores,
            nc,
            meta,
            req.conf,
            req.max_det,
            default_labels,
            filter,
            false,
            out.kpts
                .as_deref()
                .map(|raw| codec::ExtraKpts { raw, kpts, kpt_dim }),
        ),
        DetectMode::Yoloe => {
            let labels = out.labels.as_deref().unwrap_or(default_labels);
            decode_full(
                &out.boxes,
                &out.scores,
                labels.len(),
                meta,
                req.conf,
                req.max_det,
                labels,
                out.filter.as_deref(),
                true,
                None,
            )
        }
    }
}

struct InferOut {
    boxes: Vec<f32>,
    scores: Vec<f32>,
    kpts: Option<Vec<f32>>,
    labels: Option<Vec<String>>,
    filter: Option<Vec<usize>>,
    inf_ms: f64,
}

type InferReply = Result<InferOut, Error>;

struct Job {
    sz: u64,
    pixels: Vec<f32>,
    classes: Option<Vec<String>>,
    reply: mpsc::Sender<InferReply>,
}

#[derive(Clone, Copy)]
enum DetectMode {
    Detect {
        nc: usize,
    },
    Pose {
        nc: usize,
        kpts: usize,
        kpt_dim: usize,
    },
    Yoloe,
}

/// Maximum allowed dynamic detection resolution in pixels.
pub(crate) const MAX_IMGSZ: u64 = 2048;
/// Maximum number of non-default resolution runners cached concurrently.
const MAX_DYNAMIC_RUNNERS: usize = 2;
/// Maximum pooled pixel buffers per resolution.
const MAX_POOL_PER_SIZE: usize = 8;

pub(crate) type PixelPool = Arc<Mutex<HashMap<u64, Vec<Vec<f32>>>>>;

pub(crate) fn take_pixels(pool: &PixelPool, sz: u64) -> Vec<f32> {
    if let Ok(mut map) = pool.lock()
        && let Some(list) = map.get_mut(&sz)
        && let Some(buf) = list.pop()
    {
        return buf;
    }
    vec![0.0f32; (sz * sz * 3) as usize]
}

pub(crate) fn return_pixels(pool: &PixelPool, sz: u64, buf: Vec<f32>) {
    if let Ok(mut map) = pool.lock() {
        let list = map.entry(sz).or_default();
        if list.len() < MAX_POOL_PER_SIZE {
            list.push(buf);
        }
    }
}

pub(crate) fn evict_pixels(pool: &PixelPool, sz: u64) {
    if let Ok(mut map) = pool.lock() {
        map.remove(&sz);
    }
}

/// Multi-thread-safe YOLO26 detector worker for `tesserax serve`.
pub struct Detector {
    jobs: Arc<Mutex<mpsc::Sender<Job>>>,
    pool: PixelPool,
    default_sz: u64,
    mode: DetectMode,
    info: DetectInfo,
}

impl Detector {
    /// Opens a YOLO26/Pose26/YOLOE-26 detector with custom options.
    pub fn open_with(
        path: &Path,
        image_size: usize,
        opts: YoloOptions,
        recipe: &Recipe,
        settings: &Settings,
        progress: &Progress,
    ) -> Result<Self, String> {
        if image_size == 0 || !image_size.is_multiple_of(32) || image_size as u64 > MAX_IMGSZ {
            return Err(format!(
                "--image-size {image_size} must be a multiple of 32 in 32..={MAX_IMGSZ}"
            ));
        }
        let max_batch = if settings.gpu().is_some() {
            DEFAULT_GPU_MAX_BATCH
        } else {
            1
        };
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(DetectInfo, DetectMode), String>>();
        let pool: PixelPool = Arc::new(Mutex::new(HashMap::new()));
        let worker_pool = pool.clone();
        let path_owned = path.to_path_buf();
        let recipe_owned = recipe.clone();
        let settings_owned = settings.clone();
        let progress_owned = progress.clone();
        let default_sz = image_size as u64;
        let scopes = tessera_engine::sizer::Scopes::current();

        std::thread::Builder::new()
            .name("tessera-detect".into())
            .spawn(move || {
                let first = match scopes.run(|| {
                    YoloRunner::open_inner(
                        &path_owned,
                        default_sz,
                        default_sz,
                        max_batch,
                        &opts,
                        None,
                        &recipe_owned,
                        &settings_owned,
                        &progress_owned,
                    )
                }) {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                let shared_bank = first.shared_bank();
                let mode = first.detect_mode();
                let labels = first.labels().to_vec();
                let info = DetectInfo {
                    task: first.task(),
                    image_size,
                    classes: labels,
                };
                let _ = ready_tx.send(Ok((info, mode)));

                let mut runners: HashMap<u64, YoloRunner> = HashMap::new();
                runners.insert(default_sz, first);
                let mut dynamic_order: VecDeque<u64> = VecDeque::new();
                let worker_ctx = WorkerCtx {
                    path: path_owned,
                    opts,
                    max_batch,
                    shared_bank,
                    recipe: recipe_owned,
                    settings: settings_owned,
                    default_sz,
                };
                worker_loop(
                    rx,
                    &mut runners,
                    &mut dynamic_order,
                    &worker_pool,
                    &worker_ctx,
                );
            })
            .map_err(|e| format!("spawn detect worker: {e}"))?;

        let (info, mode) = ready_rx
            .recv()
            .map_err(|_| "detect worker exited before loading".to_string())??;
        Ok(Self {
            jobs: Arc::new(Mutex::new(tx)),
            pool,
            default_sz,
            mode,
            info,
        })
    }
}

struct WorkerCtx {
    path: PathBuf,
    opts: YoloOptions,
    max_batch: usize,
    shared_bank: Option<SharedBank>,
    recipe: Recipe,
    settings: Settings,
    default_sz: u64,
}

fn same_batch_key(a: &Job, b: &Job) -> bool {
    a.sz == b.sz && a.classes == b.classes
}

fn worker_loop(
    rx: mpsc::Receiver<Job>,
    runners: &mut HashMap<u64, YoloRunner>,
    dynamic_order: &mut VecDeque<u64>,
    pool: &PixelPool,
    ctx: &WorkerCtx,
) {
    let mut pending: Option<Job> = None;
    while let Some(first) = pending.take().or_else(|| rx.recv().ok()) {
        let sz = first.sz;
        let classes = first.classes.clone();
        let runner = match ensure_runner(runners, dynamic_order, pool, ctx, sz) {
            Ok(r) => r,
            Err(e) => {
                let _ = first.reply.send(Err(e));
                continue;
            }
        };
        let max_b = runner.max_batch();
        let mut batch = Vec::with_capacity(max_b);
        batch.push(first);
        while batch.len() < max_b {
            match rx.try_recv() {
                Ok(next) if same_batch_key(&batch[0], &next) => batch.push(next),
                Ok(other) => {
                    pending = Some(other);
                    break;
                }
                Err(_) => break,
            }
        }
        let res = runner.infer_batch_jobs(&mut batch, classes.as_deref());
        let keep_pixels = runners.contains_key(&sz);
        match res {
            Ok(outs) => {
                for (job, out) in batch.into_iter().zip(outs) {
                    if keep_pixels && !job.pixels.is_empty() {
                        return_pixels(pool, sz, job.pixels);
                    }
                    let _ = job.reply.send(Ok(out));
                }
            }
            Err(e) => {
                let msg = e.to_string();
                for job in batch {
                    if keep_pixels && !job.pixels.is_empty() {
                        return_pixels(pool, sz, job.pixels);
                    }
                    let _ = job.reply.send(Err(Error::from(msg.clone())));
                }
            }
        }
    }
}

fn ensure_runner<'a>(
    runners: &'a mut HashMap<u64, YoloRunner>,
    dynamic_order: &mut VecDeque<u64>,
    pool: &PixelPool,
    ctx: &WorkerCtx,
    sz: u64,
) -> Result<&'a mut YoloRunner, Error> {
    if !runners.contains_key(&sz) {
        if sz != ctx.default_sz {
            while dynamic_order.len() >= MAX_DYNAMIC_RUNNERS {
                if let Some(evict) = dynamic_order.pop_front() {
                    runners.remove(&evict);
                    evict_pixels(pool, evict);
                }
            }
        }
        let r = YoloRunner::open_inner(
            &ctx.path,
            sz,
            sz,
            ctx.max_batch,
            &ctx.opts,
            ctx.shared_bank.clone(),
            &ctx.recipe,
            &ctx.settings,
            &Progress::default(),
        )
        .map_err(Error::from)?;
        runners.insert(sz, r);
        if sz != ctx.default_sz {
            dynamic_order.push_back(sz);
        }
    } else if sz != ctx.default_sz {
        touch_lru(dynamic_order, &sz);
    }
    Ok(runners.get_mut(&sz).expect("cached runner"))
}

impl Detect for Detector {
    fn info(&self) -> DetectInfo {
        self.info.clone()
    }

    fn detect(&self, req: &DetectRequest) -> Result<DetectResult, Error> {
        let sz = req.imgsz.map(|n| n as u64).unwrap_or(self.default_sz);
        if sz == 0 || !sz.is_multiple_of(32) || sz > MAX_IMGSZ {
            return Err(format!("imgsz {sz} must be a multiple of 32 in 32..={MAX_IMGSZ}").into());
        }
        let filter = match self.mode {
            DetectMode::Detect { .. } | DetectMode::Pose { .. } => {
                resolve_classes(req.classes.as_deref(), &self.info.classes).map_err(Error::from)?
            }
            DetectMode::Yoloe => {
                if let Some(raw) = req.classes.as_deref() {
                    let cleaned = clean_labels(raw);
                    if cleaned.len() > MAX_CLASSES as usize {
                        return Err(format!(
                            "too many classes: {} exceeds max {MAX_CLASSES}",
                            cleaned.len()
                        )
                        .into());
                    }
                    if !cleaned.is_empty() && cleaned.iter().all(|s| s.parse::<usize>().is_ok()) {
                        let _ = resolve_classes(Some(&cleaned), &self.info.classes)
                            .map_err(Error::from)?;
                    }
                }
                None
            }
        };

        let t_dec = Instant::now();
        let img = decode_image(&req.image)?;
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

        let t_pre = Instant::now();
        let mut pixels = take_pixels(&self.pool, sz);
        let meta = HTTP_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            letterbox_rgb_into(
                &img.pixels,
                img.width,
                img.height,
                sz as usize,
                sz as usize,
                &mut pixels,
                &mut scratch,
            )
        });
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let classes = matches!(self.mode, DetectMode::Yoloe)
            .then(|| req.classes.clone())
            .flatten();
        let (reply, rx) = mpsc::channel();
        self.jobs
            .lock()
            .map_err(|_| "detect worker poisoned")?
            .send(Job {
                sz,
                pixels,
                classes,
                reply,
            })
            .map_err(|_| "detect worker stopped")?;
        let out = rx.recv().map_err(|_| "detect worker dropped reply")??;

        let t_post = Instant::now();
        let detections = decode_variant(
            self.mode,
            &out,
            &meta,
            req,
            &self.info.classes,
            filter.as_deref(),
        );
        let post_ms = t_post.elapsed().as_secs_f64() * 1000.0;

        Ok(DetectResult {
            width: img.width,
            height: img.height,
            detections,
            timing_ms: DetectTiming {
                decode: decode_ms,
                preprocess: pre_ms,
                inference: out.inf_ms,
                postprocess: post_ms,
                total: decode_ms + pre_ms + out.inf_ms + post_ms,
            },
        })
    }
}

impl Tokens for Detector {
    fn encode(&self, _: &str) -> Result<Vec<u32>, Error> {
        Err("detection models do not tokenize text".into())
    }

    fn decode(&self, _: &[u32]) -> String {
        String::new()
    }
}
