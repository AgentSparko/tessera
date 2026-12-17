//! `tessera-eval --model <path> [--recipe <json>] [--m 1,4]`: JSON out.

mod detect;
mod embed;
mod forward;
#[cfg(test)]
mod forward_test;

use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
use tessera_engine::{Engine, Pins, PleStore, Recipe, Row, Steps};

/// Anything that stops a run.
type Failure = Box<dyn std::error::Error + Send + Sync>;

const USAGE: &str = "usage: tessera-eval --model <path> [--recipe <json>] [--require-favored] [--explain-lowering] [--require-fast-path] [--allow-weight-streaming] [--m <list>] [--new <n>] \
[--prompt <text>] [--reference <dir>] [--context <rows>] [--slices <json>] [--head-dtype <form>] \
[--embed <texts.json> [--vectors <file>]] [--embed-bench <list>] [--detect-bench <imgsz>] [--image <path>] [--weight-dtype <form>] [--clip <path>] [--classes <csv>] [--warmup <n>] [--iters <n>] [--dimensions <n>] [--forward <texts.json>]";

/// A checkpoint's slices, as a manifest for the model tests.
fn manifest(model: &Path) -> Result<String, Failure> {
    let offer = tessera_checkpoint::open(model, None)?;
    // One slice a line, so a manifest diffs by tensor.
    let mut lines = Vec::new();
    for s in offer.slices() {
        let entry = serde_json::json!(
            {"name": s.name, "shape": s.shape, "stored": s.stored.name()});
        lines.push(format!("  {}", serde_json::to_string(&entry)?));
    }
    Ok(format!("[\n{}\n]\n", lines.join(",\n")))
}

struct Args {
    model: PathBuf,
    manifest: Option<String>,
    recipe: Option<PathBuf>,
    /// Sequences decoded side by side, one run per value.
    m: Vec<usize>,
    /// Tokens decoded after the prompt.
    new: usize,
    prompt: String,
    /// A directory with `tokens.txt` and `logits.f32` to check against.
    reference: Option<PathBuf>,
    context: usize,
    /// Write the file's slices as JSON, then stop.
    slices: Option<PathBuf>,
    /// Embed these texts with an exlr8 release, then stop.
    embed: Option<PathBuf>,
    /// Run synthetic embedding benchmark scenarios, then stop.
    embed_bench: Option<String>,
    /// Run YOLO26 detection benchmark at this image size.
    detect_bench: Option<u64>,
    /// Optional image file for `--detect-bench`.
    image: Option<PathBuf>,
    /// Optional weight dtype (`f32`, `f16`, `bf16`) for `--detect-bench`.
    weight_dtype: Option<String>,
    /// Optional MobileCLIP2 weights path for YOLOE `--detect-bench`.
    clip: Option<PathBuf>,
    /// Optional comma-separated classes for YOLOE `--detect-bench`.
    classes: Vec<String>,
    /// Warmup passes for `--embed-bench`.
    warmup: usize,
    /// Timed iterations for `--embed-bench`.
    iters: usize,
    /// Optional Matryoshka dimension count for embedding runs.
    dimensions: Option<usize>,
    /// Where the embeddings go, as little-endian f32.
    vectors: Option<PathBuf>,
    /// Run each text forward through the model, then stop.
    forward: Option<PathBuf>,
    /// Fail lowering unless the favored rule covers a step.
    require_favored: bool,
    /// Print top slow or unfused lowering sites on boot.
    explain_lowering: bool,
    /// Refuse to run when lowering falls off the fast path.
    require_fast_path: bool,
    /// Weights may page from the host.
    allow_weight_streaming: bool,
    /// Repacks the untied head projection into this form.
    head_dtype: Option<String>,
}

fn args() -> Option<Args> {
    let mut args = Args {
        model: PathBuf::new(),
        manifest: None,
        recipe: None,
        m: vec![1],
        new: 32,
        prompt: "The capital of France is".into(),
        reference: None,
        context: 4096,
        slices: None,
        embed: None,
        embed_bench: None,
        detect_bench: None,
        image: None,
        weight_dtype: None,
        clip: None,
        classes: Vec::new(),
        warmup: 3,
        iters: 10,
        dimensions: None,
        vectors: None,
        forward: None,
        require_favored: false,
        explain_lowering: false,
        require_fast_path: false,
        allow_weight_streaming: false,
        head_dtype: None,
    };
    let mut given = std::env::args().skip(1);
    while let Some(flag) = given.next() {
        if flag == "--require-favored" {
            args.require_favored = true;
            continue;
        }
        if flag == "--explain-lowering" {
            args.explain_lowering = true;
            continue;
        }
        if flag == "--require-fast-path" {
            args.require_fast_path = true;
            continue;
        }
        if flag == "--allow-weight-streaming" {
            args.allow_weight_streaming = true;
            continue;
        }
        let value = given.next()?;
        match flag.as_str() {
            "--model" => args.model = value.into(),
            "--manifest" => args.manifest = Some(value),
            "--recipe" => args.recipe = Some(value.into()),
            "--m" => {
                args.m = value
                    .split(',')
                    .map(|v| v.parse())
                    .collect::<Result<_, _>>()
                    .ok()?
            }
            "--new" => args.new = value.parse().ok()?,
            "--prompt" => args.prompt = value,
            "--reference" => args.reference = Some(value.into()),
            "--context" => args.context = value.parse().ok()?,
            "--slices" => args.slices = Some(value.into()),
            "--embed" => args.embed = Some(value.into()),
            "--embed-bench" => args.embed_bench = Some(value),
            "--detect-bench" => args.detect_bench = Some(value.parse().ok()?),
            "--image" => args.image = Some(value.into()),
            "--weight-dtype" => args.weight_dtype = Some(value),
            "--clip" => args.clip = Some(value.into()),
            "--classes" => args.classes.push(value),
            "--warmup" => args.warmup = value.parse().ok()?,
            "--iters" => args.iters = value.parse().ok()?,
            "--dimensions" => args.dimensions = Some(value.parse().ok()?),
            "--vectors" => args.vectors = Some(value.into()),
            "--forward" => args.forward = Some(value.into()),
            "--head-dtype" => {
                if value == "native" {
                    args.head_dtype = Some("native".into());
                } else {
                    let form = tessera_engine::form::named(&value)?;
                    if (!form.packs() && form.name() != "ec_mxfp8") || form.name() == "int4" {
                        return None;
                    }
                    args.head_dtype = Some(form.name().into());
                }
            }
            _ => return None,
        }
    }
    (!args.model.as_os_str().is_empty()).then_some(args)
}

/// One batch size's measurements.
#[derive(Serialize)]
struct Run {
    m: usize,
    prefill_ms: f64,
    decode_tokens_per_s: f64,
    per_token_ms: f64,
    kernels: BTreeMap<&'static str, usize>,
}

/// How many prefill positions picked the reference's top token.
#[derive(Serialize)]
struct Parity {
    positions: usize,
    matched: usize,
}

#[derive(Serialize)]
struct Report {
    device: String,
    recipe: Recipe,
    prompt_tokens: usize,
    runs: Vec<Run>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parity: Option<Parity>,
}

/// `prompt` in `m` slots, then `new` rows each, timed twice.
fn run(
    engine: &mut Engine,
    prompt: &[u32],
    m: usize,
    new: usize,
) -> Result<Run, tessera_engine::Error> {
    let row = |slot: usize, token: u32, position: usize| Row {
        slot: slot as u32,
        token,
        position: position as u32,
    };
    let mut report = None;
    // The first pass compiles what the plans newly pick.
    for _ in 0..2 {
        let rows: Vec<Row> = (0..m)
            .flat_map(|s| prompt.iter().enumerate().map(move |(p, t)| row(s, *t, p)))
            .collect();
        let start = Instant::now();
        // Each slot's last prompt row chooses its first token.
        let mut last = engine.last(&rows)?;
        let prefill = start.elapsed().as_secs_f64();
        let start = Instant::now();
        for i in 0..new {
            let rows: Vec<Row> = (0..m).map(|s| row(s, last[s], prompt.len() + i)).collect();
            last = engine.step(&rows)?;
        }
        let decode = start.elapsed().as_secs_f64();
        report = Some(Run {
            m,
            prefill_ms: prefill * 1e3,
            decode_tokens_per_s: (m * new) as f64 / decode,
            per_token_ms: decode * 1e3 / new as f64,
            kernels: engine.kernels(),
        });
    }
    Ok(report.expect("two passes"))
}

/// The reference prompt, and each position's top token.
fn reference(dir: &Path) -> Result<(Vec<u32>, Vec<u32>), Failure> {
    let tokens: Vec<u32> = std::fs::read_to_string(dir.join("tokens.txt"))?
        .split_whitespace()
        .map(|t| t.parse())
        .collect::<Result<_, _>>()?;
    let bytes = std::fs::read(dir.join("logits.f32"))?;
    let wide = |b: &[u8; 4]| f32::from_le_bytes(*b);
    let logits: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(wide).collect();
    let vocab = logits.len() / tokens.len();
    let best = |row: &[f32]| {
        let top = |a: &(usize, &f32), b: &(usize, &f32)| a.1.total_cmp(b.1);
        row.iter()
            .enumerate()
            .max_by(top)
            .map_or(0, |(i, _)| i as u32)
    };
    Ok((tokens, logits.chunks(vocab).map(best).collect()))
}

fn evaluate(args: &Args) -> Result<Report, Failure> {
    let slots = args.m.iter().copied().max().unwrap_or(1) as u64;
    let mut settings = tessera_frontend_settings::read();
    settings.weight_streaming |= args.allow_weight_streaming;
    let rules = match &settings.names {
        Some(path) => tessera_bundle::names::rules(&std::fs::read_to_string(path)?)?,
        None => Vec::new(),
    };
    let mut loaded = tessera_bundle::load_named(
        &args.model,
        [slots, args.context as u64],
        &rules,
        Steps::Plain,
        &Default::default(),
        args.manifest.as_deref(),
    )?;
    if let Some(form) = args.head_dtype.as_deref() {
        loaded = tessera_bundle::repack_head(loaded, form, 1)?;
    }
    let mut recipe = match &args.recipe {
        Some(path) => Recipe::load(path)?,
        None => Recipe {
            pins: loaded
                .pins
                .unwrap_or_else(|| Pins::all(tessera_engine::form::BF16_FORM)),
            ..Recipe::default()
        },
    };
    if args.require_favored {
        recipe.require_favored = true;
    }
    if recipe.config.is_none() {
        recipe.config = loaded.config;
    }
    let mut engine = Engine::open(loaded.graph, args.context, &recipe, &settings)?;
    if let Some(ple) = loaded.ple {
        engine.set_ple(PleStore::open(ple)?);
    }
    (loaded.weights).each(|at, w| engine.load_weight(at, w))?;
    engine.ready()?;
    if let Ok(report) = engine.lowering_report(1) {
        if let Some(text) = report.notice(args.explain_lowering, "--explain-lowering") {
            eprintln!("{text}");
        }
        if report.has_fallbacks() && args.require_fast_path {
            return Err("lowering fell off fast path and --require-fast-path is set".into());
        }
    }
    let (prompt, wanted) = match &args.reference {
        Some(dir) => {
            let (tokens, best) = reference(dir)?;
            (tokens, Some(best))
        }
        None => (loaded.tokenizer.encode(args.prompt.as_str())?, None),
    };
    let parity = match wanted {
        Some(best) => {
            let rows: Vec<Row> = prompt
                .iter()
                .enumerate()
                .map(|(p, t)| Row {
                    slot: 0,
                    token: *t,
                    position: p as u32,
                })
                .collect();
            let got = engine.step(&rows)?;
            let matched = got.iter().zip(&best).filter(|(g, w)| g == w).count();
            Some(Parity {
                positions: prompt.len(),
                matched,
            })
        }
        None => None,
    };
    let mut runs = Vec::new();
    for m in &args.m {
        runs.push(run(&mut engine, &prompt, *m, args.new)?);
    }
    Ok(Report {
        device: engine.device(),
        recipe,
        prompt_tokens: prompt.len(),
        runs,
        parity,
    })
}

fn main() -> ExitCode {
    // SAFETY: called on the main thread before spawning workers.
    unsafe { tessera_engine::configure_heap() };
    let Some(args) = args() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    if let Some(out) = &args.slices {
        return match manifest(&args.model).and_then(|text| Ok(std::fs::write(out, text)?)) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("tessera-eval: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let backend = tessera_frontend_settings::read().backend;
    eprintln!("backend: {}", backend.name());
    let report = if let Some(imgsz) = args.detect_bench {
        let opts = tessera_tasks::detect::YoloOptions {
            weight_dtype: args.weight_dtype.clone(),
            clip_path: args.clip.clone(),
            classes: args.classes.clone(),
        };
        detect::bench(
            &args.model,
            imgsz,
            args.image.as_deref(),
            &opts,
            args.recipe.as_deref(),
            args.explain_lowering,
            args.warmup,
            args.iters,
        )
        .map(|b| serde_json::to_string_pretty(&b))
    } else {
        match (&args.embed, &args.embed_bench) {
            (Some(texts), _) => embed::embed(
                &args.model,
                args.manifest.as_deref(),
                texts,
                args.vectors.as_deref(),
                args.dimensions,
            )
            .map(|s| serde_json::to_string_pretty(&s)),
            (None, Some(spec)) => embed::bench(
                &args.model,
                args.manifest.as_deref(),
                spec,
                args.warmup,
                args.iters,
                args.dimensions,
            )
            .map(|b| serde_json::to_string_pretty(&b)),
            (None, None) => match &args.forward {
                Some(texts) => {
                    forward::forward(&args.model, texts).map(|p| serde_json::to_string_pretty(&p))
                }
                None => evaluate(&args).map(|r| serde_json::to_string_pretty(&r)),
            },
        }
    };
    match report {
        Ok(json) => {
            println!("{}", json.expect("plain data"));
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("tessera-eval: {e}");
            ExitCode::FAILURE
        }
    }
}
