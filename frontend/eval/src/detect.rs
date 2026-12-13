//! Synthetic or image-backed latency benchmark for YOLO26 detection.

use crate::Failure;
use serde::Serialize;
use std::path::Path;
use std::time::Instant;
use tessera_engine::Recipe;
use tessera_engine::progress::Progress;
use tessera_tasks::api::{DetectRequest, Detection};
use tessera_tasks::detect::{YoloOptions, YoloRunner};

#[derive(Serialize)]
pub(crate) struct DetectBench {
    pub device: String,
    pub scale: &'static str,
    pub imgsz: u64,
    pub weight_dtype: String,
    pub warmup: usize,
    pub iters: usize,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub fps: f64,
    pub detections: Vec<Detection>,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 * p).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[idx]
}

/// Benchmarks YOLO26 on an image or synthetic frame.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bench(
    model: &Path,
    imgsz: u64,
    image: Option<&Path>,
    opts: &YoloOptions,
    recipe_path: Option<&Path>,
    warmup: usize,
    iters: usize,
) -> Result<DetectBench, Failure> {
    let settings = tessera_frontend_settings::read();
    let recipe = match recipe_path {
        Some(p) => Recipe::load(p)?,
        None => Recipe::default(),
    };
    let mut runner =
        YoloRunner::open_with(model, imgsz, opts, &recipe, &settings, &Progress::default())
            .map_err(Failure::from)?;

    let (rgb, width, height) = match image {
        Some(path) => {
            let bytes = std::fs::read(path)?;
            let img = tessera_engine::codec::decode_image(&bytes)?;
            (img.pixels, img.width, img.height)
        }
        None => {
            let s = imgsz as usize;
            let mut buf = vec![0u8; s * s * 3];
            for (i, b) in buf.iter_mut().enumerate() {
                *b = ((i * 31 + 17) & 0xff) as u8;
            }
            (buf, s, s)
        }
    };
    let req = DetectRequest::new(Vec::new());
    for _ in 0..warmup {
        let _ = runner.detect_rgb(&rgb, width, height, &req, 0.0)?;
    }

    let mut samples = Vec::with_capacity(iters.max(1));
    let mut last_dets = Vec::new();
    for _ in 0..iters.max(1) {
        let t = Instant::now();
        let res = runner.detect_rgb(&rgb, width, height, &req, 0.0)?;
        samples.push(t.elapsed().as_secs_f64() * 1000.0);
        last_dets = res.detections;
    }
    let mean_ms = samples.iter().sum::<f64>() / samples.len() as f64;
    samples.sort_by(f64::total_cmp);
    let p50_ms = percentile(&samples, 0.50);
    let p95_ms = percentile(&samples, 0.95);
    Ok(DetectBench {
        device: runner.device().to_string(),
        scale: runner.config().scale.tag(),
        imgsz,
        weight_dtype: opts.weight_dtype.as_deref().unwrap_or("f32").to_string(),
        warmup,
        iters: iters.max(1),
        mean_ms,
        p50_ms,
        p95_ms,
        fps: if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 },
        detections: last_dets,
    })
}
