//! Paced realtime WebSocket replay benchmark.

pub mod audio;
mod config;
mod replay;
pub mod score;
pub mod wer;

use crate::{Failure, Span};
use audio::{RATE, parse_wav, voiced_turns};
pub use config::{Config, Secret, USAGE};
use replay::replay;
use score::{Event, TurnReport, Wait, score};
use serde::Serialize;
use std::collections::BTreeMap;
use wer::{Wer, wer, words};

/// Nearest-rank percentiles and the longest observation.
#[derive(Debug, Clone, Serialize)]
pub struct Dist {
    pub n: usize,
    #[serde(flatten)]
    pub span: Span,
    pub max: f64,
}

fn dist(values: Vec<f64>) -> Option<Dist> {
    let n = values.len();
    let max = values.iter().copied().max_by(f64::total_cmp)?;
    Some(Dist {
        n,
        span: Span::samples(values),
        max,
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct RunReport {
    pub run: usize,
    /// Run-level failure: connect, session, send, close or server error.
    pub error: Option<String>,
    /// Final transcripts against the reference.
    pub wer: Option<Wer>,
    /// Concatenated transcript deltas against the reference.
    pub tentative_wer: Option<Wer>,
    pub pace_lag_ms: Option<Dist>,
    pub server_errors: Vec<String>,
    pub turns: Vec<TurnReport>,
}

impl RunReport {
    fn failed(&self) -> bool {
        self.error.is_some() || self.turns.iter().any(|t| t.error.is_some())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    pub turns: usize,
    pub wer: Option<Dist>,
    pub tentative_wer: Option<Dist>,
    pub first_partial_ms: Option<Dist>,
    pub text_complete_ms: Option<Dist>,
    pub speech_stopped_ms: Option<Dist>,
    pub final_ms: Option<Dist>,
    pub first_text_ms: Option<Dist>,
    pub first_audio_ms: Option<Dist>,
    pub response_done_ms: Option<Dist>,
    pub pace_lag_ms: Option<Dist>,
    /// Responses that were cancelled, failed or incomplete.
    pub bad_responses: usize,
    /// Server timings over successful turns only, like client timings.
    pub server: BTreeMap<String, Dist>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Profile {
    /// `None` for the baseline server.
    pub lookahead: Option<usize>,
    pub asr_chunk_ms: Option<usize>,
    pub failed_runs: usize,
    pub failed_turns: usize,
    pub summary: Summary,
    pub runs: Vec<RunReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub addr: String,
    pub conversation: bool,
    pub wait: Wait,
    pub baseline: bool,
    pub audio_ms: f64,
    pub tail_ms: usize,
    pub chunk_ms: usize,
    pub voiced_db: f64,
    pub turn_gap_ms: usize,
    pub voiced_turns: usize,
    pub reference_words: Option<usize>,
    pub profiles: Vec<Profile>,
}

impl Report {
    pub fn failed(&self) -> bool {
        self.profiles
            .iter()
            .any(|p| p.failed_runs > 0 || p.failed_turns > 0)
    }
}

fn run_once(
    cfg: &Config,
    audio: (&[i16], &[audio::Voiced]),
    lookahead: Option<usize>,
    reference: Option<&[String]>,
    run: usize,
) -> RunReport {
    let mut report = RunReport {
        run,
        error: None,
        wer: None,
        tentative_wer: None,
        pace_lag_ms: None,
        server_errors: Vec::new(),
        turns: Vec::new(),
    };
    let capture = match replay(cfg, lookahead, audio) {
        Ok(capture) => capture,
        Err(e) => {
            report.error = Some(e);
            return report;
        }
    };
    report.turns = score(&capture.anchors, &capture.seen, cfg.wait());
    report.pace_lag_ms = dist(capture.lag_ms);
    for s in &capture.seen {
        if let Event::Error(message) = &s.event {
            report.server_errors.push(message.clone());
        }
    }
    if let Some(reference) = reference {
        let mut transcript = String::new();
        let mut partial = String::new();
        for t in &report.turns {
            transcript.push_str(&t.transcript);
            transcript.push(' ');
            partial.push_str(&t.partial);
            partial.push(' ');
        }
        report.wer = Some(wer(reference, &words(&transcript)));
        report.tentative_wer = Some(wer(reference, &words(&partial)));
    }
    let incomplete = report.turns.iter().any(|t| t.error.is_some());
    report.error = match (capture.closed, report.server_errors.first()) {
        (Some(why), _) if incomplete => Some(format!("closed: {why}")),
        (_, Some(message)) => Some(format!("server_error: {message}")),
        _ => None,
    };
    report
}

/// Canceled replies can precede the last voiced sample.
fn timed_turns(runs: &[RunReport]) -> impl Iterator<Item = &TurnReport> {
    runs.iter()
        .filter(|r| r.error.is_none())
        .flat_map(|r| &r.turns)
        .filter(|t| t.error.is_none())
}

fn turn_dist(runs: &[RunReport], pick: fn(&TurnReport) -> Option<f64>) -> Option<Dist> {
    dist(timed_turns(runs).filter_map(pick).collect())
}

fn run_dist(runs: &[RunReport], pick: fn(&RunReport) -> Option<f64>) -> Option<Dist> {
    dist(runs.iter().filter_map(pick).collect())
}

fn server_dist(runs: &[RunReport]) -> BTreeMap<String, Dist> {
    let mut values: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for turn in timed_turns(runs) {
        let Some(server) = &turn.server else {
            continue;
        };
        for (key, ms) in &server.ms {
            values.entry(key.clone()).or_default().push(*ms);
        }
        if let Some(rtf) = server.tts_rtf {
            values.entry("tts_rtf".into()).or_default().push(rtf);
        }
    }
    let mut out = BTreeMap::new();
    for (key, v) in values {
        out.extend(dist(v).map(|d| (key, d)));
    }
    out
}

fn summarize(runs: &[RunReport]) -> Summary {
    Summary {
        bad_responses: runs
            .iter()
            .flat_map(|r| &r.turns)
            .map(|t| t.bad_responses)
            .sum(),
        server: server_dist(runs),
        turns: runs.iter().map(|r| r.turns.len()).sum(),
        wer: run_dist(runs, |r| r.wer.as_ref().map(|w| w.rate)),
        tentative_wer: run_dist(runs, |r| r.tentative_wer.as_ref().map(|w| w.rate)),
        first_partial_ms: turn_dist(runs, |t| t.first_partial_ms),
        text_complete_ms: turn_dist(runs, |t| t.text_complete_ms),
        speech_stopped_ms: turn_dist(runs, |t| t.speech_stopped_ms),
        final_ms: turn_dist(runs, |t| t.final_ms),
        first_text_ms: turn_dist(runs, |t| t.first_text_ms),
        first_audio_ms: turn_dist(runs, |t| t.first_audio_ms),
        response_done_ms: turn_dist(runs, |t| t.response_done_ms),
        pace_lag_ms: run_dist(runs, |r| r.pace_lag_ms.as_ref().map(|d| d.span.p95)),
    }
}

/// Replays the WAV file named by `cfg`.
pub fn run(cfg: &Config) -> Result<Report, Failure> {
    run_pcm(cfg, parse_wav(&std::fs::read(&cfg.wav)?)?)
}

/// Replays 16 kHz mono samples for each lookahead profile.
pub fn run_pcm(cfg: &Config, mut pcm: Vec<i16>) -> Result<Report, Failure> {
    let turns = voiced_turns(&pcm, cfg.voiced_db, cfg.turn_gap_ms);
    if turns.is_empty() {
        return Err("no voiced audio found; check --voiced-db".into());
    }
    let audio_ms = pcm.len() as f64 * 1e3 / RATE as f64;
    pcm.resize(pcm.len() + cfg.tail_ms * RATE / 1000, 0);
    let reference = cfg.reference.as_deref().map(words);
    if reference.as_ref().is_some_and(Vec::is_empty) {
        return Err("reference has no words".into());
    }
    let audio = (pcm.as_slice(), turns.as_slice());
    let mut profiles = Vec::new();
    let keys: Vec<Option<usize>> = if cfg.baseline {
        vec![None]
    } else {
        cfg.lookahead.iter().map(|&n| Some(n)).collect()
    };
    for lookahead in keys {
        for _ in 0..cfg.warmup {
            let warm = run_once(cfg, audio, lookahead, None, 0);
            if let Some(e) = warm.error {
                return Err(format!("warmup failed at lookahead {lookahead:?}: {e}").into());
            }
        }
        let mut runs = Vec::new();
        for run in 1..=cfg.runs {
            runs.push(run_once(cfg, audio, lookahead, reference.as_deref(), run));
        }
        profiles.push(Profile {
            lookahead,
            asr_chunk_ms: lookahead.map(|n| (n + 1) * 80),
            failed_runs: runs.iter().filter(|r| r.failed()).count(),
            failed_turns: runs
                .iter()
                .flat_map(|r| &r.turns)
                .filter(|t| t.error.is_some())
                .count(),
            summary: summarize(&runs),
            runs,
        });
    }
    Ok(Report {
        addr: cfg.addr.clone(),
        conversation: cfg.conversation,
        wait: cfg.wait(),
        baseline: cfg.baseline,
        audio_ms,
        tail_ms: cfg.tail_ms,
        chunk_ms: cfg.chunk_ms,
        voiced_db: cfg.voiced_db,
        turn_gap_ms: cfg.turn_gap_ms,
        voiced_turns: turns.len(),
        reference_words: reference.map(|r| r.len()),
        profiles,
    })
}
