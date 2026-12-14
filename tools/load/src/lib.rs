//! Concurrent streamed completions against tessera-serve.

mod http;
pub mod live;

use http::Sample;
use serde::Serialize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

pub type Failure = Box<dyn std::error::Error + Send + Sync>;

pub const USAGE: &str = "usage: tessera-load [--url <http://host:port>] [--clients <list>] \
[--requests <n>] [--rounds <n>] [--prompt-words <n>] [--prompt <text>] \
[--max-tokens <n>] [--warmup <n>] [--detect] [--image <path>] [--conf <f>] [--imgsz <n>] \
[--classes <csv>]";

#[derive(Debug, Clone)]
pub struct Config {
    pub url: String,
    pub clients: Vec<usize>,
    pub requests: Option<usize>,
    pub rounds: usize,
    pub prompt_words: usize,
    pub prompt: Option<String>,
    pub max_tokens: usize,
    pub warmup: usize,
    pub detect: bool,
    pub image: Option<PathBuf>,
    pub conf: Option<f32>,
    pub imgsz: Option<usize>,
    pub classes: Option<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:8080".into(),
            clients: vec![1],
            requests: None,
            rounds: 4,
            prompt_words: 32,
            prompt: None,
            max_tokens: 40,
            warmup: 1,
            detect: false,
            image: None,
            conf: None,
            imgsz: None,
            classes: None,
        }
    }
}

impl Config {
    pub fn parse(args: impl IntoIterator<Item = String>) -> Option<Self> {
        let mut config = Self::default();
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            if flag == "--detect" {
                config.detect = true;
                continue;
            }
            let value = args.next()?;
            match flag.as_str() {
                "--url" => config.url = value,
                "--clients" => {
                    config.clients = value
                        .split(',')
                        .map(str::parse)
                        .collect::<Result<_, _>>()
                        .ok()?;
                }
                "--requests" => config.requests = Some(value.parse().ok()?),
                "--rounds" => config.rounds = value.parse().ok()?,
                "--prompt-words" => config.prompt_words = value.parse().ok()?,
                "--prompt" => config.prompt = Some(value),
                "--max-tokens" => config.max_tokens = value.parse().ok()?,
                "--warmup" => config.warmup = value.parse().ok()?,
                "--image" => {
                    config.detect = true;
                    config.image = Some(value.into());
                }
                "--conf" => config.conf = Some(value.parse().ok()?),
                "--imgsz" => config.imgsz = Some(value.parse().ok()?),
                "--classes" => {
                    config.detect = true;
                    config.classes = Some(value);
                }
                _ => return None,
            }
        }
        config.validate().ok()?;
        Some(config)
    }

    fn validate(&self) -> Result<(), Failure> {
        if self.clients.is_empty() || self.clients.contains(&0) {
            return Err("clients must be positive".into());
        }
        if self.requests == Some(0) || (self.requests.is_none() && self.rounds == 0) {
            return Err("request count must be positive".into());
        }
        if self.requests.is_none()
            && self
                .clients
                .iter()
                .any(|c| c.checked_mul(self.rounds).is_none())
        {
            return Err("request count is too large".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Span {
    pub p50: f64,
    pub p95: f64,
}

impl Span {
    pub fn samples(mut values: Vec<f64>) -> Self {
        let n = values.len();
        if n == 0 {
            return Self { p50: 0.0, p95: 0.0 };
        }
        let rank = |p: f64| {
            ((p * n as f64).ceil() as usize)
                .saturating_sub(1)
                .min(n - 1)
        };
        let i50 = rank(0.50);
        let i95 = rank(0.95);
        let p95 = *values.select_nth_unstable_by(i95, f64::total_cmp).1;
        let p50 = if i50 == i95 {
            p95
        } else {
            *values[..i95].select_nth_unstable_by(i50, f64::total_cmp).1
        };
        Self { p50, p95 }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Run {
    pub clients: usize,
    pub requests: usize,
    pub tokens: usize,
    pub elapsed_s: f64,
    pub tokens_per_s: f64,
    pub ttft_ms: Span,
    pub latency_ms: Span,
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub url: String,
    pub prompt_words: usize,
    pub prompt_chars: usize,
    pub max_tokens: usize,
    pub runs: Vec<Run>,
}

const SENTENCE: &str =
    "The quiet river flows through green fields while birds sing in the morning light.";
const WORDS: [&str; 14] = [
    "The", "quiet", "river", "flows", "through", "green", "fields", "while", "birds", "sing", "in",
    "the", "morning", "light.",
];

pub fn prompt(words: usize) -> String {
    if words == 0 {
        return String::new();
    }
    let full = words / WORDS.len();
    let rem = words % WORDS.len();
    let rem_bytes: usize =
        WORDS[..rem].iter().map(|w| w.len()).sum::<usize>() + rem.saturating_sub(1);
    let cap = full * SENTENCE.len()
        + full.saturating_sub(1)
        + rem_bytes
        + usize::from(full > 0 && rem > 0);
    let mut out = String::with_capacity(cap);
    if full > 0 {
        out.push_str(SENTENCE);
        for _ in 1..full {
            out.push(' ');
            out.push_str(SENTENCE);
        }
    }
    for (i, w) in WORDS[..rem].iter().enumerate() {
        if full > 0 || i > 0 {
            out.push(' ');
        }
        out.push_str(w);
    }
    out
}

/// Runs `clients` workers executing `call` in parallel.
fn sweep_with(
    config: &Config,
    clients: usize,
    call: impl Fn() -> Result<Sample, Failure> + Sync,
) -> Result<Run, Failure> {
    let left = AtomicUsize::new(config.requests.unwrap_or(0));
    let more = |done: usize| match config.requests {
        Some(_) => {
            (left.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))).is_ok()
        }
        None => done < config.rounds,
    };
    let worker = || -> Result<Vec<Sample>, Failure> {
        let mut samples = Vec::new();
        while more(samples.len()) {
            samples.push(call()?);
        }
        Ok(samples)
    };
    let start = Instant::now();
    let results = thread::scope(|s| {
        let mut workers = Vec::new();
        for _ in 0..clients {
            workers.push(s.spawn(worker));
        }
        let mut results = Vec::new();
        for w in workers {
            results.push(w.join().expect("a worker panicked"));
        }
        results
    });
    let elapsed_s = start.elapsed().as_secs_f64();
    let mut samples = Vec::new();
    for result in results {
        samples.extend(result?);
    }
    let tokens = samples.iter().map(|s| s.tokens).sum();
    let rate = if config.detect {
        samples.len() as f64 / elapsed_s
    } else {
        tokens as f64 / elapsed_s
    };
    Ok(Run {
        clients,
        requests: samples.len(),
        tokens,
        elapsed_s,
        tokens_per_s: rate,
        ttft_ms: Span::samples(samples.iter().map(|s| s.ttft_ms).collect()),
        latency_ms: Span::samples(samples.iter().map(|s| s.latency_ms).collect()),
    })
}

fn encode_query(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        let keep = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b',');
        if keep {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn detect_url(base: &str, config: &Config) -> String {
    let mut url = format!("{base}/v1/detect");
    let mut sep = '?';
    if let Some(conf) = config.conf {
        url.push_str(&format!("{sep}conf={conf}"));
        sep = '&';
    }
    if let Some(imgsz) = config.imgsz {
        url.push_str(&format!("{sep}imgsz={imgsz}"));
        sep = '&';
    }
    if let Some(classes) = &config.classes {
        url.push_str(&format!("{sep}classes={}", encode_query(classes)));
    }
    url
}

fn image_mime(path: Option<&PathBuf>) -> &'static str {
    let ext = path
        .and_then(|p| p.extension())
        .and_then(|e| e.to_str())
        .unwrap_or("png");
    match ext.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        _ => "image/png",
    }
}

/// Checks health, warms up, then sweeps each client count.
pub fn run(config: &Config) -> Result<Report, Failure> {
    config.validate()?;
    let agent = tessera_http::client::builder()
        .timeout_connect(Duration::from_secs(5))
        .timeout_write(Duration::from_secs(10))
        .build();
    let url = config.url.trim_end_matches('/');
    http::health(&agent, url)?;
    if config.detect {
        let bytes = match &config.image {
            Some(path) => std::fs::read(path)?,
            None => http::FALLBACK_PNG.to_vec(),
        };
        let mime = image_mime(config.image.as_ref());
        let endpoint = detect_url(url, config);
        for _ in 0..config.warmup {
            http::detect(&agent, &endpoint, mime, &bytes)?;
        }
        let mut runs = Vec::new();
        for clients in &config.clients {
            runs.push(sweep_with(config, *clients, || {
                http::detect(&agent, &endpoint, mime, &bytes)
            })?);
        }
        return Ok(Report {
            url: config.url.clone(),
            prompt_words: 0,
            prompt_chars: bytes.len(),
            max_tokens: 0,
            runs,
        });
    }
    let prompt = config
        .prompt
        .clone()
        .unwrap_or_else(|| prompt(config.prompt_words));
    let body = serde_json::json!({
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": config.max_tokens,
        "stream": true,
    })
    .to_string();
    for _ in 0..config.warmup {
        http::complete(&agent, url, &body)?;
    }
    let mut runs = Vec::new();
    for clients in &config.clients {
        runs.push(sweep_with(config, *clients, || {
            http::complete(&agent, url, &body)
        })?);
    }
    Ok(Report {
        url: config.url.clone(),
        prompt_words: prompt.split_whitespace().count(),
        prompt_chars: prompt.len(),
        max_tokens: config.max_tokens,
        runs,
    })
}
