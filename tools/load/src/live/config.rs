use super::score::Wait;
use crate::Failure;
use std::path::PathBuf;

pub const USAGE: &str = "usage: tessera-live-bench --wav <file.wav> [--url <ws://host:port>] \
[--reference <text> | --reference-file <path>] [--lookahead <list>] [--runs <n>] [--warmup <n>] \
[--conversation] [--first-audio-only] [--baseline] [--api-key-file <path>] [--chunk-ms <n>] [--tail-ms <n>] [--turn-gap-ms <n>] [--voiced-db <dBFS>] \
[--timeout-ms <n>] [--session <json>]";

/// Redacts the bearer token in debug output.
#[derive(Clone)]
pub struct Secret(pub String);

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Secret(..)")
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    /// `host:port` of the server.
    pub addr: String,
    pub wav: PathBuf,
    pub reference: Option<String>,
    /// Chunk ms is 80 times one plus lookahead.
    pub lookahead: Vec<usize>,
    pub runs: usize,
    pub warmup: usize,
    /// Times first reply audio or explicitly requested text.
    pub conversation: bool,
    /// Stop waiting at first reply audio, not `response.done`.
    pub first_audio_only: bool,
    /// Legacy speech-to-speech server: no intent, no lookahead, no echo checks.
    pub baseline: bool,
    /// From `--api-key-file`. Sent as a bearer token.
    pub bearer: Option<Secret>,
    pub chunk_ms: usize,
    pub tail_ms: usize,
    pub turn_gap_ms: usize,
    pub voiced_db: f64,
    pub timeout_ms: u64,
    /// Merged into the `session.update` that opens every run.
    pub session: Option<serde_json::Value>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            addr: "127.0.0.1:8080".into(),
            wav: PathBuf::new(),
            reference: None,
            lookahead: vec![0, 3],
            runs: 5,
            warmup: 1,
            conversation: false,
            first_audio_only: false,
            baseline: false,
            bearer: None,
            chunk_ms: 20,
            tail_ms: 2000,
            turn_gap_ms: 1000,
            voiced_db: -45.0,
            timeout_ms: 10_000,
            session: None,
        }
    }
}

fn number<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T, Failure> {
    value
        .parse()
        .map_err(|_| format!("{flag}: invalid value `{value}`").into())
}

fn address(url: &str) -> Result<String, Failure> {
    let rest = ["ws://", "http://"]
        .iter()
        .find_map(|scheme| url.strip_prefix(scheme))
        .ok_or("--url must start with ws:// (TLS is not supported)")?;
    let host = rest.trim_end_matches('/');
    if host.is_empty() || host.contains('/') {
        return Err("--url must be ws://host:port with no path".into());
    }
    Ok(host.to_string())
}

impl Config {
    pub fn wait(&self) -> Wait {
        if !self.conversation {
            return Wait::Transcript;
        }
        if self.first_audio_only {
            return Wait::FirstAudio;
        }
        if let Some(session) = &self.session
            && let Some(modes) = session
                .get("output_modalities")
                .or_else(|| session.get("modalities"))
            && matches!(modes.as_array().map(Vec::as_slice), Some([mode]) if mode == "text")
        {
            return Wait::TextDone;
        }
        Wait::ResponseDone
    }

    pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Self, Failure> {
        let mut config = Self::default();
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            if flag == "--first-audio-only" {
                config.first_audio_only = true;
                continue;
            }
            if flag == "--conversation" || flag == "--baseline" {
                config.conversation = true;
                config.baseline |= flag == "--baseline";
                continue;
            }
            let value = args.next().ok_or_else(|| format!("{flag} needs a value"))?;
            match flag.as_str() {
                "--url" => config.addr = address(&value)?,
                "--wav" => config.wav = value.into(),
                "--reference" => config.reference = Some(value),
                "--reference-file" => config.reference = Some(std::fs::read_to_string(&value)?),
                "--lookahead" => {
                    config.lookahead = value
                        .split(',')
                        .map(|v| number(&flag, v))
                        .collect::<Result<_, _>>()?;
                }
                "--runs" => config.runs = number(&flag, &value)?,
                "--warmup" => config.warmup = number(&flag, &value)?,
                "--chunk-ms" => config.chunk_ms = number(&flag, &value)?,
                "--tail-ms" => config.tail_ms = number(&flag, &value)?,
                "--turn-gap-ms" => config.turn_gap_ms = number(&flag, &value)?,
                "--voiced-db" => config.voiced_db = number(&flag, &value)?,
                "--timeout-ms" => config.timeout_ms = number(&flag, &value)?,
                "--api-key-file" => {
                    let key = std::fs::read_to_string(&value)?.trim().to_string();
                    if key.is_empty() {
                        return Err("--api-key-file is empty".into());
                    }
                    config.bearer = Some(Secret(key));
                }
                "--session" => config.session = Some(serde_json::from_str(&value)?),
                _ => return Err(format!("unknown flag {flag}").into()),
            }
        }
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), Failure> {
        if self.wav.as_os_str().is_empty() {
            return Err("--wav is required".into());
        }
        if self.lookahead.is_empty() || self.runs == 0 || self.timeout_ms == 0 {
            return Err("lookahead, runs and timeout must be positive".into());
        }
        if self.chunk_ms == 0 || !self.voiced_db.is_finite() {
            return Err("chunk-ms must be positive and voiced-db finite".into());
        }
        if self.session.as_ref().is_some_and(|s| !s.is_object()) {
            return Err("--session must be a JSON object".into());
        }
        Ok(())
    }
}
