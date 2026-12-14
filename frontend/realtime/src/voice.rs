//! Stream reply clauses into paced PCM with playback offsets.

use crate::audio::Resampler;
use std::collections::VecDeque;
use std::mem;
use std::ops::ControlFlow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};
use tessera_tasks::Error;
use tessera_tasks::api::{Generator, Speech, SpeechClauses, SpeechParams, SpeechStep};

/// Words after which the first clause ends without punctuation.
const FIRST_WORDS: usize = 4;
/// Clauses held by the engine: one running and one ready.
const DEPTH: usize = 2;

/// One step of a spoken reply, in delivery order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Event {
    Queued,
    /// A clause begins with its slice of the reply.
    Start {
        clause: usize,
        text: String,
    },
    /// PCM16LE at the configured output rate.
    Audio {
        clause: usize,
        pcm: Vec<u8>,
    },
    /// A clause is complete. Offsets are cumulative.
    End {
        clause: usize,
        end_ms: u64,
        text_end: usize,
    },
    Failed(String),
    /// The reply is complete. `tail` is unspoken trailing text.
    Finished {
        tail: String,
    },
}

pub(crate) struct VoiceConfig {
    pub voice: Option<String>,
    pub params: SpeechParams,
    pub rate: u32,
    /// Most audio the engine may synthesize ahead of real-time playback.
    pub ahead_ms: u64,
}

enum Cmd {
    Text(String),
    Finish,
    Hold,
    Release,
    Step(usize, SpeechStep),
    Cancel,
}

/// Handle to one reply. Dropping it cancels and joins.
pub(crate) struct Voice {
    tx: mpsc::Sender<Cmd>,
    stop: Arc<AtomicBool>,
    handle: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
    finished: bool,
}

impl Voice {
    /// Starts the pipeline thread. `emit` runs there.
    pub fn open(
        speech: &dyn Speech,
        generator: Arc<dyn Generator>,
        cfg: VoiceConfig,
        emit: impl FnMut(Event) -> bool + Send + 'static,
    ) -> Result<Self, Error> {
        if cfg.rate == 0 || !cfg.params.emit_pcm {
            return Err("voice needs a positive rate and PCM output".into());
        }
        let clauses = speech.open_clauses(cfg.voice.as_deref(), cfg.params)?;
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let pipe = Pipe {
            generator,
            rx,
            tx: tx.clone(),
            stop: stop.clone(),
            clauses,
            emit: Box::new(emit),
            clauser: Clauser::default(),
            queue: VecDeque::new(),
            flight: VecDeque::new(),
            next: 0,
            text_done: false,
            tail: String::new(),
            resampler: Resampler::new(speech.info().sample_rate, cfg.rate),
            rate: u64::from(cfg.rate),
            emitted: 0,
            text_end: 0,
            origin: Instant::now(),
            pace: Pace::default(),
            ahead: Duration::from_millis(cfg.ahead_ms),
        };
        let handle = std::thread::Builder::new()
            .name("realtime-voice".into())
            .spawn(move || pipe.run())?;
        Ok(Self {
            tx,
            stop,
            handle: std::sync::Mutex::new(Some(handle)),
            finished: false,
        })
    }

    /// Feeds the next piece of reply text.
    pub fn text(&mut self, delta: &str) -> Result<(), Error> {
        if self.finished {
            return Err("voice text after finish".into());
        }
        self.send(Cmd::Text(delta.into()))
    }

    /// Ends the reply text. Remaining clauses still play out.
    pub fn finish(&mut self) -> Result<(), Error> {
        self.finished = true;
        self.send(Cmd::Finish)
    }

    /// Counts audio as unplayed until `release`.
    pub fn hold(&self) -> Result<(), Error> {
        self.send(Cmd::Hold)
    }

    pub fn release(&self) {
        let _ = self.tx.send(Cmd::Release);
    }

    pub fn cancel(&self) {
        self.stop.store(true, Ordering::Release);
        let _ = self.tx.send(Cmd::Cancel);
        if let Some(handle) = self.handle.lock().ok().and_then(|mut g| g.take()) {
            let _ = handle.join();
        }
    }

    fn send(&self, cmd: Cmd) -> Result<(), Error> {
        if self.stop.load(Ordering::Acquire) {
            return Err("voice cancelled".into());
        }
        self.tx.send(cmd).map_err(|_| Error::from("voice closed"))
    }
}

impl Drop for Voice {
    fn drop(&mut self) {
        self.cancel();
    }
}

struct Flight {
    id: usize,
    len: usize,
    text: String,
    started: bool,
}

struct Pipe {
    generator: Arc<dyn Generator>,
    rx: mpsc::Receiver<Cmd>,
    tx: mpsc::Sender<Cmd>,
    stop: Arc<AtomicBool>,
    clauses: Box<dyn SpeechClauses>,
    emit: Box<dyn FnMut(Event) -> bool + Send>,
    clauser: Clauser,
    queue: VecDeque<String>,
    flight: VecDeque<Flight>,
    next: usize,
    text_done: bool,
    tail: String,
    resampler: Resampler,
    rate: u64,
    emitted: u64,
    text_end: usize,
    origin: Instant,
    pace: Pace,
    ahead: Duration,
}

/// Tracks synthesized audio ahead of playback.
#[derive(Default)]
pub(crate) struct Pace {
    end: Duration,
    /// Queued audio while playback has not started.
    held: Option<Duration>,
}

impl Pace {
    pub(crate) fn lead(&self, now: Duration) -> Duration {
        self.held.unwrap_or_else(|| self.end.saturating_sub(now))
    }

    pub(crate) fn add(&mut self, now: Duration, audio: Duration) {
        if let Some(queued) = &mut self.held {
            *queued += audio;
        } else {
            self.end = self.end.max(now) + audio;
        }
    }

    pub(crate) fn hold(&mut self, now: Duration) {
        self.held = Some(self.lead(now));
    }

    pub(crate) fn release(&mut self, now: Duration) {
        if let Some(queued) = self.held.take() {
            self.end = now + queued;
        }
    }
}

impl Pipe {
    fn run(mut self) {
        let _ = self.drive();
        self.clauses.cancel();
    }

    fn drive(&mut self) -> ControlFlow<()> {
        let mut priority = None;
        loop {
            let lead = self.pace.lead(self.origin.elapsed());
            if lead <= self.ahead {
                self.submit()?;
            }
            if self.text_done && self.queue.is_empty() && self.flight.is_empty() {
                let pcm = encode(&self.resampler.drain());
                if !pcm.is_empty() {
                    self.audio(self.next.saturating_sub(1), pcm)?;
                }
                let tail = mem::take(&mut self.tail);
                self.deliver(Event::Finished { tail })?;
                return ControlFlow::Break(());
            }
            // Never block text while waiting for another clause.
            if self.flight.is_empty() || lead > self.ahead {
                priority = None;
            } else if priority.is_none() {
                priority = self.generator.speech_priority();
            }
            let got = if self.pace.held.is_none() && lead > self.ahead {
                self.rx.recv_timeout(lead - self.ahead)
            } else {
                self.rx.recv().map_err(|_| RecvTimeoutError::Disconnected)
            };
            match got {
                Ok(cmd) => self.apply(cmd)?,
                Err(RecvTimeoutError::Timeout) => (),
                Err(RecvTimeoutError::Disconnected) => return ControlFlow::Break(()),
            }
        }
    }

    fn apply(&mut self, cmd: Cmd) -> ControlFlow<()> {
        match cmd {
            Cmd::Text(delta) => self.clauser.push(&delta, &mut self.queue),
            Cmd::Finish => {
                let (rest, speakable) = self.clauser.finish();
                if speakable {
                    self.queue.push_back(rest);
                } else {
                    self.tail = rest;
                }
                self.text_done = true;
            }
            Cmd::Hold => self.pace.hold(self.origin.elapsed()),
            Cmd::Release => self.pace.release(self.origin.elapsed()),
            Cmd::Step(id, step) => return self.step(id, step),
            Cmd::Cancel => return ControlFlow::Break(()),
        }
        ControlFlow::Continue(())
    }

    fn deliver(&mut self, event: Event) -> ControlFlow<()> {
        if self.stop.load(Ordering::Acquire) || !(self.emit)(event) {
            return ControlFlow::Break(());
        }
        ControlFlow::Continue(())
    }

    fn fail(&mut self, message: String) -> ControlFlow<()> {
        let _ = self.deliver(Event::Failed(message));
        ControlFlow::Break(())
    }

    fn submit(&mut self) -> ControlFlow<()> {
        while self.flight.len() < DEPTH
            && let Some(text) = self.queue.pop_front()
        {
            let id = self.next;
            self.next += 1;
            let (tx, stop) = (self.tx.clone(), self.stop.clone());
            let sink = Box::new(move |step| {
                !stop.load(Ordering::Acquire) && tx.send(Cmd::Step(id, step)).is_ok()
            });
            self.deliver(Event::Queued)?;
            if let Err(e) = self.clauses.say(text.trim(), sink) {
                return self.fail(e.to_string());
            }
            self.flight.push_back(Flight {
                id,
                len: text.len(),
                text,
                started: false,
            });
        }
        ControlFlow::Continue(())
    }

    fn step(&mut self, id: usize, step: SpeechStep) -> ControlFlow<()> {
        if self.flight.front().is_none_or(|f| f.id != id) {
            return self.fail("speech clauses finished out of order".into());
        }
        match step {
            SpeechStep::Chunk(chunk) => {
                self.begin(id)?;
                if !chunk.pcm.len().is_multiple_of(2) {
                    return self.fail("speech chunk has an odd byte length".into());
                }
                let pcm = if self.resampler.is_identity() {
                    chunk.pcm
                } else {
                    encode(&self.resampler.process(&decode(&chunk.pcm), false))
                };
                self.audio(id, pcm)
            }
            SpeechStep::Done { .. } => {
                self.begin(id)?;
                if self.text_done && self.queue.is_empty() && self.flight.len() == 1 {
                    let pcm = encode(&self.resampler.drain());
                    self.audio(id, pcm)?;
                }
                let Some(done) = self.flight.pop_front() else {
                    return ControlFlow::Break(());
                };
                self.text_end += done.len;
                self.deliver(Event::End {
                    clause: id,
                    end_ms: (self.emitted * 1000).div_ceil(self.rate),
                    text_end: self.text_end,
                })
            }
            SpeechStep::Error { status, message } => {
                self.fail(format!("speech failed with status {status}: {message}"))
            }
        }
    }

    fn begin(&mut self, id: usize) -> ControlFlow<()> {
        let Some(front) = self.flight.front_mut() else {
            return ControlFlow::Break(());
        };
        if mem::replace(&mut front.started, true) {
            return ControlFlow::Continue(());
        }
        let text = mem::take(&mut front.text);
        self.deliver(Event::Start { clause: id, text })
    }

    fn audio(&mut self, clause: usize, pcm: Vec<u8>) -> ControlFlow<()> {
        if pcm.is_empty() {
            return ControlFlow::Continue(());
        }
        let samples = (pcm.len() / 2) as u64;
        self.emitted += samples;
        let audio = Duration::from_micros(samples * 1_000_000 / self.rate);
        self.pace.add(self.origin.elapsed(), audio);
        self.deliver(Event::Audio { clause, pcm })
    }
}

fn decode(pcm: &[u8]) -> Vec<f32> {
    pcm.as_chunks::<2>()
        .0
        .iter()
        .map(|&bytes| f32::from(i16::from_le_bytes(bytes)) / 32768.0)
        .collect()
}

fn encode(samples: &[f32]) -> Vec<u8> {
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for s in samples {
        let v = (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        pcm.extend_from_slice(&v.to_le_bytes());
    }
    pcm
}

/// Scan state of the text since the last clause end.
#[derive(Clone, Copy, Default)]
struct Scan {
    words: usize,
    in_word: bool,
    spoken: bool,
    /// Pending boundary punctuation: `true` for strong stops.
    stop: Option<bool>,
}

impl Scan {
    /// Returns true when the clause ends before whitespace `c`.
    fn ends(&mut self, c: char, first: bool) -> bool {
        if !c.is_whitespace() {
            self.in_word = true;
            if c.is_alphanumeric() {
                self.spoken = true;
                self.stop = None;
            } else if matches!(c, '.' | '!' | '?' | ';' | ':') {
                self.stop = Some(true);
            } else if c == ',' {
                self.stop = Some(false);
            } else if !matches!(c, '"' | '\'' | ')' | ']' | '\u{201d}' | '\u{2019}') {
                self.stop = None;
            }
            return false;
        }
        let word_end = mem::take(&mut self.in_word);
        self.words += usize::from(word_end);
        let stop = self.stop.take().is_some_and(|strong| strong || first);
        let long = first && word_end && self.words >= FIRST_WORDS;
        self.spoken && (c == '\n' || stop || long)
    }
}

pub(crate) struct Clauser {
    buf: String,
    scanned: usize,
    scan: Scan,
    first: bool,
}

impl Default for Clauser {
    fn default() -> Self {
        Self {
            buf: String::new(),
            scanned: 0,
            scan: Scan::default(),
            first: true,
        }
    }
}

impl Clauser {
    pub(crate) fn push(&mut self, delta: &str, out: &mut VecDeque<String>) {
        self.buf.push_str(delta);
        while let Some(at) = self.find() {
            let rest = self.buf.split_off(at);
            out.push_back(mem::replace(&mut self.buf, rest));
            self.scanned = 0;
            self.scan = Scan::default();
            self.first = false;
        }
    }

    fn find(&mut self) -> Option<usize> {
        let mut scan = self.scan;
        for (i, c) in self.buf[self.scanned..].char_indices() {
            if scan.ends(c, self.first) {
                return Some(self.scanned + i);
            }
        }
        self.scan = scan;
        self.scanned = self.buf.len();
        None
    }

    /// Remaining text and whether to speak it.
    pub(crate) fn finish(&mut self) -> (String, bool) {
        let spoken = self.scan.spoken;
        (mem::take(&mut self.buf), spoken)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reject {
    /// The reply was already truncated.
    Stale,
    /// The offset is past the audio delivered.
    OutOfRange,
    Gap,
}

/// Maps a client playback offset to fully played text.
pub(crate) struct Playback {
    rate: u64,
    text: String,
    ends: Vec<(u64, usize)>,
    samples: u64,
    complete: bool,
    sealed: bool,
}

impl Playback {
    pub fn new(rate: u32) -> Self {
        Self {
            rate: u64::from(rate),
            text: String::new(),
            ends: Vec::new(),
            samples: 0,
            complete: false,
            sealed: false,
        }
    }

    /// Records every event of the reply, in order.
    pub fn observe(&mut self, event: &Event) {
        match event {
            Event::Start { text, .. } => self.text.push_str(text),
            Event::Audio { pcm, .. } => self.samples += (pcm.len() / 2) as u64,
            Event::End {
                end_ms, text_end, ..
            } => self.ends.push((*end_ms, *text_end)),
            Event::Finished { tail } => {
                self.text.push_str(tail);
                self.complete = true;
            }
            Event::Queued | Event::Failed(_) => (),
        }
    }

    /// Returns the text played by `audio_end_ms`, once.
    pub fn truncate(&mut self, audio_end_ms: u64) -> Result<&str, Reject> {
        if self.sealed {
            return Err(Reject::Stale);
        }
        if audio_end_ms > (self.samples * 1000).div_ceil(self.rate) {
            return Err(Reject::OutOfRange);
        }
        let played = self.ends.partition_point(|&(ms, _)| ms <= audio_end_ms);
        let end = if self.complete && played == self.ends.len() {
            self.text.len()
        } else {
            played.checked_sub(1).map_or(0, |i| self.ends[i].1)
        };
        if !self.text.is_char_boundary(end) {
            return Err(Reject::Gap);
        }
        self.sealed = true;
        Ok(&self.text[..end])
    }
}
