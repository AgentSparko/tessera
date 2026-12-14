//! Turn timings as counters: a count and a microsecond sum.

use crate::vad::TurnMarks;
use std::time::{Duration, Instant};
use tessera_engine::metrics::{Histogram, Metric};

tessera_engine::metric_registry!(pub(crate) REALTIME = "realtime");
tessera_engine::metric!(pub(crate) ENDPOINTS in REALTIME = Counter "tessera:realtime_endpoint_total", "Turns ended by server VAD.");
tessera_engine::metric!(pub(crate) ENDPOINT_US in REALTIME = Counter "tessera:realtime_endpoint_us_total", "Microseconds from arrival of the last voiced append to the stop decision. Includes the silence window.");
tessera_engine::metric!(pub(crate) PARTIALS in REALTIME = Counter "tessera:realtime_partial_total", "Transcript deltas sent while audio streamed in.");
tessera_engine::metric!(pub(crate) PARTIAL_US in REALTIME = Counter "tessera:realtime_partial_us_total", "Microseconds from receipt of the event that fed the audio to sending each delta. Not speech start to first partial.");
tessera_engine::metric!(pub(crate) TRANSCRIBES in REALTIME = Counter "tessera:realtime_transcribe_total", "Turns that sent a completed transcript.");
tessera_engine::metric!(pub(crate) TRANSCRIBE_US in REALTIME = Counter "tessera:realtime_transcribe_us_total", "Microseconds from the stop decision, or commit receipt without VAD, to the completed transcript.");

tessera_engine::metric!(pub(crate) TTFT in REALTIME = Counter "tessera:realtime_llm_ttft_total", "Generations that produced a first token.");
tessera_engine::metric!(pub(crate) TTFT_US in REALTIME = Counter "tessera:realtime_llm_ttft_us_total", "Microseconds from generation start to its first token.");
tessera_engine::metric!(pub(crate) CLAUSES in REALTIME = Counter "tessera:realtime_first_clause_total", "Generations that produced a speakable clause.");
tessera_engine::metric!(pub(crate) CLAUSE_US in REALTIME = Counter "tessera:realtime_first_clause_us_total", "Microseconds from generation start to the first speakable clause.");
tessera_engine::metric!(pub(crate) TTFAS in REALTIME = Counter "tessera:realtime_tts_ttfa_total", "Replies that synthesized audio.");
tessera_engine::metric!(pub(crate) TTFA_US in REALTIME = Counter "tessera:realtime_tts_ttfa_us_total", "Microseconds from the first clause to the first PCM.");
tessera_engine::metric!(pub(crate) VOICE_E2E in REALTIME = Counter "tessera:realtime_voice_e2e_total", "VAD turns whose first audio was sent.");
tessera_engine::metric!(pub(crate) VOICE_E2E_US in REALTIME = Counter "tessera:realtime_voice_e2e_us_total", "Microseconds from the last voiced append to the first audio sent.");
tessera_engine::metric!(pub(crate) TTS_SYNTH_US in REALTIME = Counter "tessera:realtime_tts_synth_us_total", "Estimated synthesis microseconds of completed replies. Divide by the audio total for real-time factor.");
tessera_engine::metric!(pub(crate) TTS_AUDIO_US in REALTIME = Counter "tessera:realtime_tts_audio_us_total", "Microseconds of audio sent in completed replies.");
tessera_engine::metric!(pub(crate) BARGE_INS in REALTIME = Counter "tessera:realtime_barge_in_total", "Replies interrupted by the user.");
tessera_engine::metric!(pub(crate) SPECULATIVE in REALTIME = Counter "tessera:realtime_speculative_total", "Generations started before the turn was committed.");
tessera_engine::metric!(pub(crate) SPEC_COMMITTED in REALTIME = Counter "tessera:realtime_speculative_committed_total", "Speculative generations kept by the commit.");
tessera_engine::metric!(pub(crate) SPEC_REOPENED in REALTIME = Counter "tessera:realtime_speculative_reopened_total", "Speculative generations voided by resumed speech.");

tessera_engine::metric!(
    pub(crate) PARTIAL_SECONDS = "tessera:realtime_partial_seconds",
    "Seconds from receipt of the event that fed the audio to sending each delta. Not speech start to first partial.",
    1_000_000,
    [10_000, 20_000, 40_000, 80_000, 160_000, 320_000, 640_000, 1_280_000, 2_560_000]
);
tessera_engine::metric!(
    pub(crate) TTFT_SECONDS = "tessera:realtime_llm_ttft_seconds",
    "Seconds from generation start to its first token.",
    1_000_000,
    [50_000, 100_000, 200_000, 300_000, 500_000, 750_000, 1_000_000, 2_000_000, 5_000_000]
);
tessera_engine::metric!(
    pub(crate) VOICE_E2E_SECONDS = "tessera:realtime_voice_to_voice_seconds",
    "Seconds from the last voiced append to the first audio sent.",
    1_000_000,
    [200_000, 300_000, 400_000, 500_000, 600_000, 800_000, 1_000_000, 1_500_000, 2_000_000, 3_000_000, 5_000_000]
);
tessera_engine::metric!(
    pub(crate) TTS_RTF = "tessera:realtime_tts_real_time_factor",
    "Synthesis time per second of audio in completed replies. Below 1 is faster than real time.",
    1_000,
    [100, 250, 500, 750, 1_000, 1_500, 2_000, 4_000]
);

fn seconds(hist: &Histogram, elapsed: Duration) {
    hist.observe(elapsed.as_micros() as u64);
}

fn span(count: &Metric, us: &Metric, elapsed: Duration) {
    count.add(1);
    us.add(elapsed.as_micros() as u64);
}

/// Times last voiced arrival to the stop decision.
pub(crate) fn endpoint(marks: &TurnMarks) {
    let elapsed = marks.endpoint.saturating_duration_since(marks.last_voiced);
    span(&ENDPOINTS, &ENDPOINT_US, elapsed);
}

/// Times event arrival to a sent transcript delta.
pub(crate) fn partial(arrived: Instant) {
    let elapsed = arrived.elapsed();
    span(&PARTIALS, &PARTIAL_US, elapsed);
    seconds(&PARTIAL_SECONDS, elapsed);
}

/// Times a turn start to its completed transcript.
pub(crate) fn transcribed(since: Instant) {
    span(&TRANSCRIBES, &TRANSCRIBE_US, since.elapsed());
}

/// Reserved response metadata key.
const LATENCY_KEY: &str = "speech_to_speech.turn_latency";
/// Realtime's metadata value limit.
const MAX_VALUE: usize = 512;

#[derive(Clone, Copy, Default, PartialEq)]
enum Spec {
    #[default]
    None,
    Pending,
    Committed,
    Reopened,
}

/// Timestamps and counters of one turn.
#[derive(Default)]
pub(crate) struct Spans {
    marks: Option<TurnMarks>,
    transcribed: Option<Instant>,
    started: Option<Instant>,
    first_token: Option<Instant>,
    first_clause: Option<Instant>,
    first_pcm: Option<Instant>,
    first_sent: Option<Instant>,
    generated: Option<Instant>,
    tokens: u32,
    clauses: u32,
    pcm: u32,
    audio: Duration,
    /// Count overlapping clauses once. Exclude intentional playback waits.
    pending: u32,
    busy: Option<Instant>,
    synth: Duration,
    e2e_counted: bool,
    interrupts: u32,
    reopens: u32,
    spec: Spec,
}

impl Spans {
    /// Keeps the first call.
    pub(crate) fn start(&mut self) {
        self.started.get_or_insert_with(Instant::now);
    }

    /// May follow a speculative `start`.
    pub(crate) fn commit(&mut self, marks: Option<TurnMarks>, transcribed: Instant) {
        self.marks = marks;
        self.transcribed = Some(transcribed);
        if self.spec == Spec::Pending {
            self.spec = Spec::Committed;
            SPEC_COMMITTED.add(1);
        }
    }

    pub(crate) fn token(&mut self) {
        self.tokens += 1;
        if self.first_token.is_none() {
            let now = Instant::now();
            self.first_token = Some(now);
            if let Some(t) = self.started {
                let d = now.saturating_duration_since(t);
                span(&TTFT, &TTFT_US, d);
                seconds(&TTFT_SECONDS, d);
            }
        }
    }

    pub(crate) fn clause(&mut self) {
        self.clauses += 1;
        self.pending += 1;
        let now = Instant::now();
        self.busy.get_or_insert(now);
        if self.first_clause.is_none() {
            self.first_clause = Some(now);
            if let Some(t) = self.started {
                span(&CLAUSES, &CLAUSE_US, now.saturating_duration_since(t));
            }
        }
    }

    pub(crate) fn clause_done(&mut self) {
        self.pending -= 1;
        if self.pending == 0 {
            self.synth += self.busy.take().expect("queued clause").elapsed();
        }
    }

    pub(crate) fn pcm(&mut self) {
        self.pcm += 1;
        if self.first_pcm.is_none() {
            let now = Instant::now();
            self.first_pcm = Some(now);
            if let Some(t) = self.first_clause {
                span(&TTFAS, &TTFA_US, now.saturating_duration_since(t));
            }
        }
    }

    /// Mono PCM16 sent to the client.
    pub(crate) fn sent(&mut self, bytes: usize, rate: u32) {
        if rate == 0 || bytes == 0 {
            return;
        }
        let now = Instant::now();
        self.audio += Duration::from_secs_f64(bytes as f64 / 2.0 / f64::from(rate));
        if self.first_sent.is_none() {
            self.first_sent = Some(now);
        }
        if !self.e2e_counted
            && let Some(d) = self.e2e()
        {
            self.e2e_counted = true;
            span(&VOICE_E2E, &VOICE_E2E_US, d);
            seconds(&VOICE_E2E_SECONDS, d);
        }
    }

    pub(crate) fn generated(&mut self) {
        self.generated = Some(Instant::now());
    }

    pub(crate) fn interrupted(&mut self) {
        self.interrupts += 1;
        BARGE_INS.add(1);
    }

    /// Voids the speculative generation.
    pub(crate) fn reopened(&mut self) {
        SPEC_REOPENED.add(1);
        let (reopens, interrupts) = (self.reopens + 1, self.interrupts);
        *self = Self::default();
        (self.reopens, self.interrupts, self.spec) = (reopens, interrupts, Spec::Reopened);
    }

    /// Generation began before the commit.
    pub(crate) fn speculative(&mut self) {
        self.spec = Spec::Pending;
        SPECULATIVE.add(1);
    }

    /// Last voiced append to the first audio sent.
    fn e2e(&self) -> Option<Duration> {
        self.first_sent?
            .checked_duration_since(self.marks?.last_voiced)
    }

    /// Entry for `response.metadata`.
    pub(crate) fn metadata(&self, id: &str, status: &str) -> serde_json::Value {
        let gap = |a: Option<Instant>, b: Option<Instant>| a?.checked_duration_since(b?);
        let m = self.marks;
        let secs = |d: Option<Duration>| match d {
            Some(d) => serde_json::json!((d.as_secs_f64() * 1e3).round() / 1e3),
            None => serde_json::Value::Null,
        };
        let spec = match self.spec {
            Spec::None => "none",
            Spec::Pending => "pending",
            Spec::Committed => "committed",
            Spec::Reopened => "reopened",
        };
        let rtf = (status == "completed" && !self.audio.is_zero()).then(|| {
            let ratio = self.synth.div_duration_f64(self.audio);
            TTS_AUDIO_US.add(self.audio.as_micros() as u64);
            TTS_SYNTH_US.add(self.synth.as_micros() as u64);
            TTS_RTF.observe((ratio * 1e3) as u64);
            (ratio * 1e3).round() / 1e3
        });
        let mut v = serde_json::json!({
            "turn_id": id,
            "status": status,
            "version": 2,
            "vad_decision_s": secs(m.and_then(|m| gap(Some(m.endpoint), Some(m.last_voiced)))),
            "hold_s": secs(gap(self.started, self.transcribed)),
            "smart_status": spec,
            "stt_s": secs(m.and_then(|m| gap(self.transcribed, Some(m.endpoint)))),
            "ttft_s": secs(gap(self.first_token, self.started)),
            "clause_s": secs(gap(self.first_clause, self.started)),
            "tts_ttfa_s": secs(gap(self.first_pcm, self.first_clause)),
            "llm_s": secs(gap(self.generated, self.started)),
            "e2e_s": secs(self.e2e()),
            "tts_rtf": rtf,
            "audio_s": secs(Some(self.audio)),
            "tokens": self.tokens,
            "clauses": self.clauses,
            "pcm": self.pcm,
            "barge_ins": self.interrupts,
            "reopens": self.reopens,
            "speculative": spec,
        });
        let map = v.as_object_mut().expect("object literal");
        let mut text = map_text(map);
        // Drop counters first to fit.
        for key in [
            "pcm",
            "clauses",
            "tokens",
            "audio_s",
            "reopens",
            "barge_ins",
            "turn_id",
        ] {
            if text.len() <= MAX_VALUE {
                break;
            }
            map.remove(key);
            text = map_text(map);
        }
        let mut out = serde_json::Map::new();
        out.insert(LATENCY_KEY.into(), text.into());
        out.into()
    }
}

fn map_text(map: &serde_json::Map<String, serde_json::Value>) -> String {
    serde_json::to_string(map).expect("json object serializes")
}
