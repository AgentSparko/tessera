//! YOLO26 object detection, pose, and open-vocab runner and server worker.

pub(crate) mod codec;
mod http;

use crate::Error;
use crate::api::{
    Detect, DetectInfo, DetectRequest, DetectResult, DetectTiming, Detection, Tokens,
};
use crate::vision::decode_image;
use codec::{
    ExtraKpts, LetterboxMeta, decode_full, default_labels, letterbox_rgb, resolve_classes,
};
pub use http::handle_detect;
use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;
use tessera_bundle::family::mobileclip2::MobileClip2;
use tessera_bundle::family::yolo26::{LoadedYolo26, Yolo26Variant, YoloeHeadData, load_rect};
use tessera_engine::form::F32_FORM;
use tessera_engine::progress::Progress;
use tessera_engine::yolo26::{Config, MAX_CLASSES, spatial_ids};
use tessera_engine::{Model, Pick, Recipe, Settings, Tensor};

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

/// Bounded LRU cache for encoded prompt embeddings.
pub(crate) struct EmbedCache {
    cap: usize,
    map: HashMap<String, Vec<f32>>,
    lru: VecDeque<String>,
}

impl EmbedCache {
    pub(crate) fn new(cap: usize) -> Self {
        Self {
            cap,
            map: HashMap::new(),
            lru: VecDeque::new(),
        }
    }

    pub(crate) fn get_or_encode(
        &mut self,
        labels: &[String],
        mut encode: impl FnMut(&[&str]) -> Result<Vec<Vec<f32>>, String>,
    ) -> Result<Vec<Vec<f32>>, String> {
        let mut missing: Vec<String> = Vec::new();
        for label in labels {
            if self.map.contains_key(label) {
                touch_lru(&mut self.lru, label);
            } else if !missing.contains(label) {
                missing.push(label.clone());
            }
        }
        if !missing.is_empty() {
            let refs: Vec<&str> = missing.iter().map(String::as_str).collect();
            let raw = encode(&refs)?;
            if raw.len() != missing.len() {
                return Err(format!(
                    "encoder returned {} embeddings for {} labels",
                    raw.len(),
                    missing.len()
                ));
            }
            for (label, vec) in missing.into_iter().zip(raw) {
                if self.map.len() >= self.cap
                    && !self.map.contains_key(&label)
                    && let Some(old) = self.lru.pop_front()
                {
                    self.map.remove(&old);
                }
                touch_lru(&mut self.lru, &label);
                self.map.insert(label, vec);
            }
        }
        let mut out = Vec::with_capacity(labels.len());
        for label in labels {
            let vec = self
                .map
                .get(label)
                .ok_or_else(|| format!("missing cached embedding for {label:?}"))?;
            out.push(vec.clone());
        }
        Ok(out)
    }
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

fn touch_lru<T: PartialEq + Clone>(lru: &mut VecDeque<T>, key: &T) {
    if let Some(pos) = lru.iter().position(|k| k == key) {
        lru.remove(pos);
    }
    lru.push_back(key.clone());
}

fn clean_labels(raw: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for item in raw {
        for part in item.split(',') {
            let s = part.trim();
            if !s.is_empty() && !out.iter().any(|x| x == s) {
                out.push(s.to_string());
            }
        }
    }
    out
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
        Ok(Self {
            model,
            config,
            labels,
            ids,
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

    /// Runs standard or Pose26 forward pass on NHWC f32 pixels.
    fn infer_static(&mut self, pixels: Vec<f32>) -> Result<StaticOut, Error> {
        let px = (self.config.img_h * self.config.img_w) as usize;
        if pixels.len() != px * 3 {
            return Err(format!("expected {} floats, got {}", px * 3, pixels.len()).into());
        }
        let img = Tensor::f32(vec![1, px, 3], pixels);
        let mut inputs = Vec::with_capacity(1 + self.ids.len());
        inputs.push(&img);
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

    /// Runs YOLOE-26 forward pass with fused `(w_cls, b_cls)` level tensors.
    fn infer_yoloe(
        &mut self,
        pixels: Vec<f32>,
        fused: FusedLevels,
        nc: usize,
        c3: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), Error> {
        let px = (self.config.img_h * self.config.img_w) as usize;
        if pixels.len() != px * 3 {
            return Err(format!("expected {} floats, got {}", px * 3, pixels.len()).into());
        }
        let img = Tensor::f32(vec![1, px, 3], pixels);
        let mut extra = Vec::with_capacity(6);
        for (w, b) in fused {
            extra.push(Tensor::f32(vec![nc, c3], w));
            extra.push(Tensor::f32(vec![nc], b));
        }
        let mut inputs = Vec::with_capacity(1 + self.ids.len() + extra.len());
        inputs.push(&img);
        for t in &self.ids {
            inputs.push(t);
        }
        for t in &extra {
            inputs.push(t);
        }
        let outs = self.model.run_refs(&inputs)?;
        Ok((outs[0].floats()?.to_vec(), outs[1].floats()?.to_vec()))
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
        let t_pre = Instant::now();
        let (pixels, meta) = letterbox_rgb(
            rgb,
            width,
            height,
            self.config.img_w as usize,
            self.config.img_h as usize,
        );
        let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let (detections, inf_ms, post_ms) = match &self.kind {
            RunnerKind::Yoloe { c3, bank } => {
                let c3 = *c3;
                let (fused, labels, filter) = bank
                    .borrow_mut()
                    .resolve(req.classes.as_deref())
                    .map_err(Error::from)?;
                let nc = labels.len();
                let t_inf = Instant::now();
                let (boxes, scores) = self.infer_yoloe(pixels, fused, nc, c3)?;
                let inf_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
                let t_post = Instant::now();
                let dets = decode_full(
                    &boxes,
                    &scores,
                    nc,
                    &meta,
                    req.conf,
                    req.max_det,
                    &labels,
                    filter.as_deref(),
                    true,
                    None,
                );
                let post_ms = t_post.elapsed().as_secs_f64() * 1000.0;
                (dets, inf_ms, post_ms)
            }
            RunnerKind::Detect => {
                let filter =
                    resolve_classes(req.classes.as_deref(), &self.labels).map_err(Error::from)?;
                let t_inf = Instant::now();
                let (boxes, scores, _) = self.infer_static(pixels)?;
                let inf_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
                let t_post = Instant::now();
                let dets = decode_full(
                    &boxes,
                    &scores,
                    self.config.nc as usize,
                    &meta,
                    req.conf,
                    req.max_det,
                    &self.labels,
                    filter.as_deref(),
                    false,
                    None,
                );
                let post_ms = t_post.elapsed().as_secs_f64() * 1000.0;
                (dets, inf_ms, post_ms)
            }
            RunnerKind::Pose { kpts, kpt_dim } => {
                let (kpts, kpt_dim) = (*kpts, *kpt_dim);
                let filter =
                    resolve_classes(req.classes.as_deref(), &self.labels).map_err(Error::from)?;
                let t_inf = Instant::now();
                let (boxes, scores, raw_kpts) = self.infer_static(pixels)?;
                let inf_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
                let t_post = Instant::now();
                let dets = self.postprocess_pose(
                    &boxes,
                    &scores,
                    raw_kpts.as_deref(),
                    (kpts, kpt_dim),
                    &meta,
                    req,
                    filter.as_deref(),
                );
                let post_ms = t_post.elapsed().as_secs_f64() * 1000.0;
                (dets, inf_ms, post_ms)
            }
        };

        Ok(DetectResult {
            width,
            height,
            detections,
            timing_ms: DetectTiming {
                decode: decode_ms,
                preprocess: pre_ms,
                inference: inf_ms,
                postprocess: post_ms,
                total: decode_ms + pre_ms + inf_ms + post_ms,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn postprocess_pose(
        &self,
        boxes: &[f32],
        scores: &[f32],
        raw_kpts: Option<&[f32]>,
        (kpts, kpt_dim): (usize, usize),
        meta: &LetterboxMeta,
        req: &DetectRequest,
        filter: Option<&[usize]>,
    ) -> Vec<Detection> {
        let extra = raw_kpts.map(|raw| ExtraKpts { raw, kpts, kpt_dim });
        decode_full(
            boxes,
            scores,
            self.config.nc as usize,
            meta,
            req.conf,
            req.max_det,
            &self.labels,
            filter,
            false,
            extra,
        )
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

struct Job {
    req: DetectRequest,
    reply: mpsc::Sender<Result<DetectResult, Error>>,
}

/// Maximum allowed dynamic detection resolution in pixels.
pub(crate) const MAX_IMGSZ: u64 = 2048;
/// Maximum number of non-default resolution runners cached concurrently.
const MAX_DYNAMIC_RUNNERS: usize = 2;

/// Multi-thread-safe YOLO26 detector worker for `tesserax serve`.
pub struct Detector {
    jobs: Arc<Mutex<mpsc::Sender<Job>>>,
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
        let (ready_tx, ready_rx) = mpsc::channel::<Result<DetectInfo, String>>();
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
                let labels = first.labels().to_vec();
                let info = DetectInfo {
                    task: first.task(),
                    image_size,
                    classes: labels.clone(),
                };
                let _ = ready_tx.send(Ok(info));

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
                    labels,
                };
                while let Ok(job) = rx.recv() {
                    let res = run_job(&mut runners, &mut dynamic_order, &worker_ctx, &job.req);
                    let _ = job.reply.send(res);
                }
            })
            .map_err(|e| format!("spawn detect worker: {e}"))?;

        let info = ready_rx
            .recv()
            .map_err(|_| "detect worker exited before loading".to_string())??;
        Ok(Self {
            jobs: Arc::new(Mutex::new(tx)),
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
    labels: Vec<String>,
}

fn run_job(
    runners: &mut HashMap<u64, YoloRunner>,
    dynamic_order: &mut VecDeque<u64>,
    ctx: &WorkerCtx,
    req: &DetectRequest,
) -> Result<DetectResult, Error> {
    let sz = req.imgsz.map(|n| n as u64).unwrap_or(ctx.default_sz);
    if sz == 0 || !sz.is_multiple_of(32) || sz > MAX_IMGSZ {
        return Err(format!("imgsz {sz} must be a multiple of 32 in 32..={MAX_IMGSZ}").into());
    }
    // Validate classes and decode image before compiling another resolution.
    if ctx.shared_bank.is_none() {
        let _ = resolve_classes(req.classes.as_deref(), &ctx.labels).map_err(Error::from)?;
    } else if let Some(raw) = req.classes.as_deref() {
        let cleaned = clean_labels(raw);
        if cleaned.len() > MAX_CLASSES as usize {
            return Err(format!(
                "too many classes: {} exceeds max {MAX_CLASSES}",
                cleaned.len()
            )
            .into());
        }
        if !cleaned.is_empty() && cleaned.iter().all(|s| s.parse::<usize>().is_ok()) {
            let _ = resolve_classes(Some(&cleaned), &ctx.labels).map_err(Error::from)?;
        }
    }
    let t_dec = Instant::now();
    let img = decode_image(&req.image)?;
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

    if !runners.contains_key(&sz) {
        if sz != ctx.default_sz {
            while dynamic_order.len() >= MAX_DYNAMIC_RUNNERS {
                if let Some(evict) = dynamic_order.pop_front() {
                    runners.remove(&evict);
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
    runners.get_mut(&sz).expect("cached runner").detect_rgb(
        &img.pixels,
        img.width,
        img.height,
        req,
        dec_ms,
    )
}

impl Detect for Detector {
    fn info(&self) -> DetectInfo {
        self.info.clone()
    }

    fn detect(&self, req: &DetectRequest) -> Result<DetectResult, Error> {
        let (reply, rx) = mpsc::channel();
        self.jobs
            .lock()
            .map_err(|_| "detect worker poisoned")?
            .send(Job {
                req: req.clone(),
                reply,
            })
            .map_err(|_| "detect worker stopped")?;
        rx.recv().map_err(|_| "detect worker dropped reply")?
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
