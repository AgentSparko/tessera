//! Synthetic or image-backed latency benchmark for YOLO26 detection.

use crate::Failure;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;
use tessera_engine::progress::Progress;
use tessera_engine::{Profile, Recipe};
use tessera_tasks::api::{DetectRequest, Detection};
use tessera_tasks::detect::YoloRunner;

#[derive(Serialize)]
pub(crate) struct DetectBench {
    pub device: String,
    pub scale: &'static str,
    pub imgsz: u64,
    pub weight_dtype: String,
    pub warmup: usize,
    pub iters: usize,
    pub decode_ms: f64,
    pub preprocess_ms: f64,
    pub inference_ms: f64,
    pub postprocess_ms: f64,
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

fn print_profile(profile: &Profile, n: usize) {
    let rows = profile.ranked();
    let total: f64 = rows.iter().map(|(_, s)| s.seconds).sum();
    let mut by_rule: BTreeMap<String, (f64, u64, usize)> = BTreeMap::new();
    for (name, s) in &rows {
        let rule = name.split_whitespace().next().unwrap_or(name).to_string();
        let entry = by_rule.entry(rule).or_default();
        entry.0 += s.seconds;
        entry.1 += s.count / n as u64;
        entry.2 += 1;
    }
    let mut rule_rows: Vec<_> = by_rule.into_iter().collect();
    rule_rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    eprintln!(
        "profile ({n} iters, kernel total {:.3} ms/iter):",
        total * 1000.0 / n as f64
    );
    eprintln!("by rule:");
    for (rule, (secs, calls, ops)) in &rule_rows {
        let ms = secs * 1000.0 / n as f64;
        let pct = if total > 0.0 {
            100.0 * secs / total
        } else {
            0.0
        };
        eprintln!("  {ms:>7.3} ms ({pct:>5.1}%)  {ops:>3} ops ({calls:>3} calls)  {rule}");
    }
    eprintln!("top 20 ops:");
    for (name, s) in rows.iter().take(20) {
        let ms = s.seconds * 1000.0 / n as f64;
        let pct = if total > 0.0 {
            100.0 * s.seconds / total
        } else {
            0.0
        };
        let gflops = if s.seconds > 0.0 {
            s.work / s.seconds / 1e9
        } else {
            0.0
        };
        let gbps = if s.seconds > 0.0 {
            s.bytes / s.seconds / 1e9
        } else {
            0.0
        };
        eprintln!(
            "  {ms:>7.3} ms ({pct:>5.1}%)  x{:<4} {:>7.1} GF/s {:>6.1} GB/s  {name}",
            s.count / n as u64,
            gflops,
            gbps
        );
    }
}

/// Benchmarks YOLO26 on an image or synthetic frame.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bench(
    model: &Path,
    imgsz: u64,
    image: Option<&Path>,
    weight_dtype: Option<&str>,
    recipe_path: Option<&Path>,
    explain_lowering: bool,
    warmup: usize,
    iters: usize,
) -> Result<DetectBench, Failure> {
    let settings = tessera_frontend_settings::read();
    let recipe = match recipe_path {
        Some(p) => Recipe::load(p)?,
        None => Recipe::default(),
    };
    let mut runner = YoloRunner::open(
        model,
        imgsz,
        weight_dtype,
        &recipe,
        &settings,
        &Progress::default(),
    )
    .map_err(Failure::from)?;
    if explain_lowering && let Some((notice, rules)) = runner.explain_lowering()? {
        eprintln!("{notice}");
        eprintln!(
            "step rules ({} total):",
            rules.iter().map(|(_, c)| *c).sum::<usize>()
        );
        for (name, count) in rules {
            eprintln!("  {count:>4}x  {name}");
        }
    }

    let (rgb, width, height, decode_ms) = match image {
        Some(path) => {
            let bytes = std::fs::read(path)?;
            let t = Instant::now();
            let img = tessera_engine::codec::decode_image(&bytes)?;
            (
                img.pixels,
                img.width,
                img.height,
                t.elapsed().as_secs_f64() * 1000.0,
            )
        }
        None => {
            let s = imgsz as usize;
            let mut buf = vec![0u8; s * s * 3];
            for (i, b) in buf.iter_mut().enumerate() {
                *b = ((i * 31 + 17) & 0xff) as u8;
            }
            (buf, s, s, 0.0)
        }
    };
    let req = DetectRequest::new(Vec::new());
    for _ in 0..warmup {
        let _ = runner.detect_rgb(&rgb, width, height, &req, 0.0)?;
    }

    let want_profile = settings.profile.is_some();
    if want_profile {
        runner.set_profiling(true);
    }
    let n = iters.max(1);
    let mut samples = Vec::with_capacity(n);
    let (mut sum_pre, mut sum_inf, mut sum_post) = (0.0, 0.0, 0.0);
    let mut last_dets = Vec::new();
    for _ in 0..n {
        let t = Instant::now();
        let res = runner.detect_rgb(&rgb, width, height, &req, 0.0)?;
        samples.push(t.elapsed().as_secs_f64() * 1000.0);
        sum_pre += res.timing_ms.preprocess;
        sum_inf += res.timing_ms.inference;
        sum_post += res.timing_ms.postprocess;
        last_dets = res.detections;
    }
    if want_profile && let Some(profile) = runner.take_profile() {
        print_profile(&profile, n);
    }
    let mean_ms = samples.iter().sum::<f64>() / samples.len() as f64;
    samples.sort_by(f64::total_cmp);
    let p50_ms = percentile(&samples, 0.50);
    let p95_ms = percentile(&samples, 0.95);
    Ok(DetectBench {
        device: runner.device().to_string(),
        scale: runner.config().scale.tag(),
        imgsz,
        weight_dtype: weight_dtype.unwrap_or("f32").to_string(),
        warmup,
        iters: n,
        decode_ms,
        preprocess_ms: sum_pre / n as f64,
        inference_ms: sum_inf / n as f64,
        postprocess_ms: sum_post / n as f64,
        mean_ms,
        p50_ms,
        p95_ms,
        fps: if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 },
        detections: last_dets,
    })
}
