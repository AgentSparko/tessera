//! YOLO26 object detection, pose, and open-vocab runner and server worker.

pub(crate) mod codec;
mod http;

use crate::Error;
use crate::api::{
    Detect, DetectInfo, DetectRequest, DetectResult, DetectTiming, Detection, Tokens,
};
use crate::vision::decode_image;
use codec::{
    EmbedCache, ExtraKpts, LetterboxMeta, LetterboxScratch, clean_labels, decode_full,
    default_labels, letterbox_rgb_into, resolve_classes, touch_lru,
};
pub use http::handle_detect;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;
use tessera_bundle::family::mobileclip2::MobileClip2;
use tessera_bundle::family::yolo26::{LoadedYolo26, Yolo26Variant, YoloeHeadData, load_rect};
use tessera_engine::form::F32_FORM;
use tessera_engine::progress::Progress;
use tessera_engine::yolo26::{Config, MAX_CLASSES, spatial_ids};
use tessera_engine::{DimName, Model, Pick, Profile, Recipe, Settings, Tensor};

thread_local! {
    static HTTP_SCRATCH: RefCell<LetterboxScratch> = RefCell::new(LetterboxScratch::default());
}

/// Notice text and rule counts returned by [`YoloRunner::explain_lowering`].
pub type LoweringExplain = (String, Vec<(String, usize)>);

const EMBED_CACHE_CAP: usize = 512;
const FUSED_CACHE_CAP: usize = 32;

type FusedLevels = [(Vec<f32>, Vec<f32>); 3];
type ResolvedPrompts = (FusedLevels, Vec<String>, Option<Vec<usize>>);
type StaticOut = (Vec<f32>, Vec<f32>, Option<Vec<f32>>);
type SharedBank = Rc<RefCell<PromptBank>>;

/// Extra load options for YOLO26 detection, pose, and open-vocab models.
#[derive(Clone, Debug, Default)]
pub struct YoloOptions {
    pub weight_dtype: Option<String>,
    pub clip_path: Option<PathBuf>,
    pub classes: Vec<String>,
}

/// Shared CPU MobileCLIP2 encoder and LRU-cached YOLOE prompt projections.
struct PromptBank {
    head: YoloeHeadData,
    clip: MobileClip2,
    default_labels: Vec<String>,
    default_fused: FusedLevels,
    embeds: EmbedCache,
    fused: HashMap<Vec<String>, FusedLevels>,
    fused_lru: VecDeque<Vec<String>>,
}

impl PromptBank {
    fn open(
        model_path: &Path,
        head: YoloeHeadData,
        clip_path: Option<&Path>,
        classes: &[String],
    ) -> Result<Self, String> {
        let clip_src = find_clip(model_path, clip_path)?;
        let cpu = Settings {
            backend: Pick::Cpu,
            ..Settings::default()
        };
        let clip = MobileClip2::open(&clip_src, None, &cpu)
            .map_err(|e| format!("open MobileCLIP2 {}: {e}", clip_src.display()))?;
        let cleaned = clean_labels(classes);
        let default_labels = if cleaned.is_empty() {
            default_labels(80)
        } else {
            cleaned
        };
        if default_labels.len() > MAX_CLASSES as usize {
            return Err(format!(
                "too many classes: {} exceeds max {MAX_CLASSES}",
                default_labels.len()
            ));
        }
        let mut bank = Self {
            head,
            clip,
            default_labels: default_labels.clone(),
            default_fused: Default::default(),
            embeds: EmbedCache::new(EMBED_CACHE_CAP),
            fused: HashMap::new(),
            fused_lru: VecDeque::new(),
        };
        let tpes = bank.encode_labels(&default_labels)?;
        bank.default_fused = bank.head.fuse_prompts(&tpes).map_err(|e| e.to_string())?;
        Ok(bank)
    }

    fn encode_labels(&mut self, labels: &[String]) -> Result<Vec<Vec<f32>>, String> {
        let clip = &mut self.clip;
        let reprta = &self.head.reprta;
        self.embeds.get_or_encode(labels, |refs| {
            let raw = clip.encode(refs).map_err(|e| e.to_string())?;
            let Some(r) = reprta else {
                return Ok(raw);
            };
            raw.iter()
                .map(|v| {
                    if v.len() != r.dim {
                        return Err(format!(
                            "CLIP dim {} does not match RepRTA {}",
                            v.len(),
                            r.dim
                        ));
                    }
                    Ok(r.apply(v))
                })
                .collect()
        })
    }

    fn fuse_cached(&mut self, labels: &[String]) -> Result<FusedLevels, String> {
        let key = labels.to_vec();
        if let Some(hit) = self.fused.get(&key).cloned() {
            touch_lru(&mut self.fused_lru, &key);
            return Ok(hit);
        }
        let tpes = self.encode_labels(labels)?;
        let fused = self.head.fuse_prompts(&tpes).map_err(|e| e.to_string())?;
        if self.fused.len() >= FUSED_CACHE_CAP
            && let Some(old) = self.fused_lru.pop_front()
        {
            self.fused.remove(&old);
        }
        self.fused_lru.push_back(key.clone());
        self.fused.insert(key, fused.clone());
        Ok(fused)
    }

    fn resolve(&mut self, requested: Option<&[String]>) -> Result<ResolvedPrompts, String> {
        let labels = requested.map(clean_labels).unwrap_or_default();
        if labels.is_empty() {
            return Ok((
                self.default_fused.clone(),
                self.default_labels.clone(),
                None,
            ));
        }
        if let Ok(Some(ids)) = resolve_classes(Some(&labels), &self.default_labels) {
            return Ok((
                self.default_fused.clone(),
                self.default_labels.clone(),
                Some(ids),
            ));
        }
        if labels.iter().all(|s| s.parse::<usize>().is_ok()) {
            resolve_classes(Some(&labels), &self.default_labels)?;
        }
        if labels.len() > MAX_CLASSES as usize {
            return Err(format!(
                "too many classes: {} exceeds max {MAX_CLASSES}",
                labels.len()
            ));
        }
        let fused = self.fuse_cached(&labels)?;
        Ok((fused, labels, None))
    }
}

fn find_clip(model_path: &Path, explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    let dir = if model_path.is_dir() {
        model_path
    } else {
        model_path.parent().unwrap_or(model_path)
    };
    for name in ["mobileclip2_b.ts", "open_clip_model.safetensors", "clip"] {
        let p = dir.join(name);
        if p.exists() {
            return Ok(p);
        }
    }
    Err("YOLOE requires MobileCLIP2 weights: pass --clip <path> or set [weights.extra].clip".into())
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
        Self::open_inner(path, imgsz, imgsz, opts, None, recipe, settings, progress)
    }

    #[allow(clippy::too_many_arguments)]
    fn open_inner(
        path: &Path,
        img_h: u64,
        img_w: u64,
        opts: &YoloOptions,
        shared_bank: Option<SharedBank>,
        recipe: &Recipe,
        settings: &Settings,
        progress: &Progress,
    ) -> Result<Self, String> {
        let LoadedYolo26 {
            config,
            variant,
            graph,
            weights,
            pins,
            labels,
        } = load_rect(path, img_h, img_w, opts.weight_dtype.as_deref())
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
        let model = Model::open_loaded(graph, &eff, settings, &weights, progress)
            .map_err(|e| e.to_string())?;
        let device = model.device();
        let ids = spatial_ids(config.img_h, config.img_w)
            .tables
            .into_iter()
            .map(|(sh, data)| Tensor::u32(sh, data))
            .collect();
        let px = (config.img_h * config.img_w) as usize;
        let input = Tensor::f32(vec![1, px, 3], vec![0.0f32; px * 3]);
        Ok(Self {
            model,
            config,
            labels,
            ids,
            input,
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

    fn load_input(&mut self, pixels: &[f32]) -> Result<(), Error> {
        let px = (self.config.img_h * self.config.img_w) as usize;
        if pixels.len() != px * 3 {
            return Err(format!("expected {} floats, got {}", px * 3, pixels.len()).into());
        }
        self.input.view_mut().as_f32_mut()?.copy_from_slice(pixels);
        Ok(())
    }

    /// Runs standard or Pose26 forward pass on already-loaded `self.input`.
    fn infer_static_loaded(&mut self) -> Result<StaticOut, Error> {
        let mut inputs = Vec::with_capacity(1 + self.ids.len());
        inputs.push(&self.input);
        for t in &self.ids {
            inputs.push(t);
        }
        let outs = self.model.run_refs(&inputs)?;
        let boxes = outs[0].floats()?.to_vec();
        let scores = outs[1].floats()?.to_vec();
        let kpts = if outs.len() >= 3 {
            Some(outs[2].floats()?.to_vec())
        } else {
            None
        };
        Ok((boxes, scores, kpts))
    }

    /// Runs YOLOE-26 forward pass on already-loaded `self.input`.
    fn infer_yoloe_loaded(
        &mut self,
        fused: FusedLevels,
        nc: usize,
        c3: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), Error> {
        let mut extra = Vec::with_capacity(6);
        for (w, b) in fused {
            extra.push(Tensor::f32(vec![nc, c3], w));
            extra.push(Tensor::f32(vec![nc], b));
        }
        let mut inputs = Vec::with_capacity(1 + self.ids.len() + extra.len());
        inputs.push(&self.input);
        for t in &self.ids {
            inputs.push(t);
        }
        for t in &extra {
            inputs.push(t);
        }
        let outs = self.model.run_refs(&inputs)?;
        Ok((outs[0].floats()?.to_vec(), outs[1].floats()?.to_vec()))
    }

    /// Runs forward pass on already-loaded `self.input` for any variant.
    fn infer_loaded(&mut self, classes: Option<&[String]>) -> InferReply {
        match &self.kind {
            RunnerKind::Yoloe { c3, bank } => {
                let c3 = *c3;
                let (fused, labels, filter) =
                    bank.borrow_mut().resolve(classes).map_err(Error::from)?;
                let nc = labels.len();
                let t_inf = Instant::now();
                let (boxes, scores) = self.infer_yoloe_loaded(fused, nc, c3)?;
                let inf_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
                Ok(InferOut {
                    boxes,
                    scores,
                    kpts: None,
                    labels: Some(labels),
                    filter,
                    inf_ms,
                })
            }
            RunnerKind::Detect | RunnerKind::Pose { .. } => {
                let t_inf = Instant::now();
                let (boxes, scores, kpts) = self.infer_static_loaded()?;
                let inf_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
                Ok(InferOut {
                    boxes,
                    scores,
                    kpts,
                    labels: None,
                    filter: None,
                    inf_ms,
                })
            }
        }
    }

    /// Runs one worker inference job for any YOLO26/Pose26/YOLOE variant.
    fn infer_job(&mut self, pixels: &[f32], classes: Option<&[String]>) -> InferReply {
        self.load_input(pixels)?;
        self.infer_loaded(classes)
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
        let out = self.infer_loaded(req.classes.as_deref())?;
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
                .map(|raw| ExtraKpts { raw, kpts, kpt_dim }),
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
const MAX_POOL_PER_SIZE: usize = 4;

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
    /// Opens a YOLO26 detector on a dedicated inference worker thread.
    pub fn open(
        path: &Path,
        image_size: usize,
        weight_dtype: Option<&str>,
        recipe: &Recipe,
        settings: &Settings,
        progress: &Progress,
    ) -> Result<Self, String> {
        let opts = YoloOptions {
            weight_dtype: weight_dtype.map(str::to_string),
            ..YoloOptions::default()
        };
        Self::open_with(path, image_size, opts, recipe, settings, progress)
    }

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
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(DetectInfo, DetectMode), String>>();
        let pool: PixelPool = Arc::new(Mutex::new(HashMap::new()));
        let worker_pool = pool.clone();
        let path_owned = path.to_path_buf();
        let recipe_owned = recipe.clone();
        let settings_owned = settings.clone();
        let progress_owned = progress.clone();
        let default_sz = image_size as u64;

        std::thread::Builder::new()
            .name("tessera-detect".into())
            .spawn(move || {
                let first = match YoloRunner::open_with(
                    &path_owned,
                    default_sz,
                    &opts,
                    &recipe_owned,
                    &settings_owned,
                    &progress_owned,
                ) {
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
                    shared_bank,
                    recipe: recipe_owned,
                    settings: settings_owned,
                    default_sz,
                };
                while let Ok(job) = rx.recv() {
                    let res = run_job(
                        &mut runners,
                        &mut dynamic_order,
                        &worker_pool,
                        &worker_ctx,
                        job.sz,
                        &job.pixels,
                        job.classes.as_deref(),
                    );
                    if runners.contains_key(&job.sz) {
                        return_pixels(&worker_pool, job.sz, job.pixels);
                    }
                    let _ = job.reply.send(res);
                }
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
    shared_bank: Option<SharedBank>,
    recipe: Recipe,
    settings: Settings,
    default_sz: u64,
}

fn run_job(
    runners: &mut HashMap<u64, YoloRunner>,
    dynamic_order: &mut VecDeque<u64>,
    pool: &PixelPool,
    ctx: &WorkerCtx,
    sz: u64,
    pixels: &[f32],
    classes: Option<&[String]>,
) -> InferReply {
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
    runners
        .get_mut(&sz)
        .expect("cached runner")
        .infer_job(pixels, classes)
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
