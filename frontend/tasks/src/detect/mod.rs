//! YOLO26 object detection runner and multi-thread server worker.

pub(crate) mod codec;
mod http;

use crate::Error;
use crate::api::{Detect, DetectInfo, DetectRequest, DetectResult, DetectTiming, Tokens};
use crate::vision::decode_image;
use codec::{
    LetterboxMeta, LetterboxScratch, decode_end2end, default_labels, letterbox_rgb_into,
    resolve_classes,
};
pub use http::handle_detect;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;
use tessera_bundle::family::yolo26::{LoadedYolo26, load_rect};
use tessera_engine::form::F32_FORM;
use tessera_engine::progress::Progress;
use tessera_engine::yolo26::{Config, spatial_ids};
use tessera_engine::{DimName, Model, Profile, Recipe, Settings, Tensor};

thread_local! {
    static HTTP_SCRATCH: RefCell<LetterboxScratch> = RefCell::new(LetterboxScratch::default());
}

/// Notice text and rule counts returned by [`YoloRunner::explain_lowering`].
pub type LoweringExplain = (String, Vec<(String, usize)>);

/// Synchronous single-resolution YOLO26 runner.
pub struct YoloRunner {
    model: Model,
    config: Config,
    labels: Vec<String>,
    ids: Vec<Tensor>,
    input: Tensor,
    scratch: LetterboxScratch,
    device: String,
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
        Self::open_rect(path, imgsz, imgsz, weight_dtype, recipe, settings, progress)
    }

    /// Opens a rectangular YOLO26 runner (`img_h x img_w`).
    pub(crate) fn open_rect(
        path: &Path,
        img_h: u64,
        img_w: u64,
        weight_dtype: Option<&str>,
        recipe: &Recipe,
        settings: &Settings,
        progress: &Progress,
    ) -> Result<Self, String> {
        let LoadedYolo26 {
            config,
            graph,
            weights,
            pins,
            labels,
        } = load_rect(path, img_h, img_w, weight_dtype).map_err(|e| e.to_string())?;
        let labels = if labels.is_empty() {
            default_labels(config.nc as usize)
        } else {
            labels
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
        let sizes = [(DimName::Seqs, 1)];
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

    /// Runs the graph on a slice of NHWC f32 pixels.
    pub(crate) fn infer_slice(&mut self, pixels: &[f32]) -> Result<(Vec<f32>, Vec<f32>), Error> {
        let px = (self.config.img_h * self.config.img_w) as usize;
        if pixels.len() != px * 3 {
            return Err(format!("expected {} floats, got {}", px * 3, pixels.len()).into());
        }
        {
            let mut view = self.input.view_mut();
            view.as_f32_mut()?.copy_from_slice(pixels);
        }
        let mut inputs = Vec::with_capacity(1 + self.ids.len());
        inputs.push(&self.input);
        for t in &self.ids {
            inputs.push(t);
        }
        let outs = self.model.run_refs(&inputs)?;
        let boxes = outs[0].floats()?.to_vec();
        let scores = outs[1].floats()?.to_vec();
        Ok((boxes, scores))
    }

    /// Runs the graph on NHWC f32 pixels, returning `(boxes, scores)`.
    #[allow(dead_code)]
    pub(crate) fn infer_raw(&mut self, pixels: Vec<f32>) -> Result<(Vec<f32>, Vec<f32>), Error> {
        self.infer_slice(&pixels)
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
        let filter = resolve_classes(req.classes.as_deref(), &self.labels).map_err(Error::from)?;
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

        let t_inf = Instant::now();
        let mut inputs = Vec::with_capacity(1 + self.ids.len());
        inputs.push(&self.input);
        for t in &self.ids {
            inputs.push(t);
        }
        let outs = self.model.run_refs(&inputs)?;
        let boxes = outs[0].floats()?.to_vec();
        let scores = outs[1].floats()?.to_vec();
        let inf_ms = t_inf.elapsed().as_secs_f64() * 1000.0;

        let t_post = Instant::now();
        let detections = self.postprocess(&boxes, &scores, &meta, req, filter.as_deref());
        let post_ms = t_post.elapsed().as_secs_f64() * 1000.0;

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

    fn postprocess(
        &self,
        boxes: &[f32],
        scores: &[f32],
        meta: &LetterboxMeta,
        req: &DetectRequest,
        filter: Option<&[usize]>,
    ) -> Vec<crate::api::Detection> {
        decode_end2end(
            boxes,
            scores,
            self.config.nc as usize,
            meta,
            req.conf,
            req.max_det,
            &self.labels,
            filter,
        )
    }
}

type InferReply = Result<(Vec<f32>, Vec<f32>, f64), Error>;

struct Job {
    sz: u64,
    pixels: Vec<f32>,
    reply: mpsc::Sender<InferReply>,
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
    nc: usize,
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
        if image_size == 0 || !image_size.is_multiple_of(32) || image_size as u64 > MAX_IMGSZ {
            return Err(format!(
                "--image-size {image_size} must be a multiple of 32 in 32..={MAX_IMGSZ}"
            ));
        }
        let (tx, rx) = mpsc::channel::<Job>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<(DetectInfo, usize), String>>();
        let pool: PixelPool = Arc::new(Mutex::new(HashMap::new()));
        let worker_pool = pool.clone();
        let path_owned = path.to_path_buf();
        let wd_owned = weight_dtype.map(str::to_string);
        let recipe_owned = recipe.clone();
        let settings_owned = settings.clone();
        let progress_owned = progress.clone();
        let default_sz = image_size as u64;

        std::thread::Builder::new()
            .name("tessera-detect".into())
            .spawn(move || {
                let first = match YoloRunner::open(
                    &path_owned,
                    default_sz,
                    wd_owned.as_deref(),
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
                let nc = first.config().nc as usize;
                let labels = first.labels().to_vec();
                let info = DetectInfo {
                    task: "detect",
                    image_size,
                    classes: labels,
                };
                let _ = ready_tx.send(Ok((info, nc)));

                let mut runners: HashMap<u64, YoloRunner> = HashMap::new();
                runners.insert(default_sz, first);
                let mut dynamic_order: VecDeque<u64> = VecDeque::new();
                let worker_ctx = WorkerCtx {
                    path: path_owned,
                    weight_dtype: wd_owned,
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
                    );
                    if runners.contains_key(&job.sz) {
                        return_pixels(&worker_pool, job.sz, job.pixels);
                    }
                    let _ = job.reply.send(res);
                }
            })
            .map_err(|e| format!("spawn detect worker: {e}"))?;

        let (info, nc) = ready_rx
            .recv()
            .map_err(|_| "detect worker exited before loading".to_string())??;
        Ok(Self {
            jobs: Arc::new(Mutex::new(tx)),
            pool,
            default_sz,
            nc,
            info,
        })
    }
}

struct WorkerCtx {
    path: PathBuf,
    weight_dtype: Option<String>,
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
        let r = YoloRunner::open(
            &ctx.path,
            sz,
            ctx.weight_dtype.as_deref(),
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
        dynamic_order.retain(|&x| x != sz);
        dynamic_order.push_back(sz);
    }
    let t_inf = Instant::now();
    let (boxes, scores) = runners
        .get_mut(&sz)
        .expect("cached runner")
        .infer_slice(pixels)?;
    let inf_ms = t_inf.elapsed().as_secs_f64() * 1000.0;
    Ok((boxes, scores, inf_ms))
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
        let filter =
            resolve_classes(req.classes.as_deref(), &self.info.classes).map_err(Error::from)?;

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

        let (reply, rx) = mpsc::channel();
        self.jobs
            .lock()
            .map_err(|_| "detect worker poisoned")?
            .send(Job { sz, pixels, reply })
            .map_err(|_| "detect worker stopped")?;
        let (boxes, scores, inf_ms) = rx.recv().map_err(|_| "detect worker dropped reply")??;

        let t_post = Instant::now();
        let detections = decode_end2end(
            &boxes,
            &scores,
            self.nc,
            &meta,
            req.conf,
            req.max_det,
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
                inference: inf_ms,
                postprocess: post_ms,
                total: decode_ms + pre_ms + inf_ms + post_ms,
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
