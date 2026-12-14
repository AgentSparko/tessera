//! Text steps yield to ASR and low speech buffers.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Instant;
use tessera_tasks::Error;
use tessera_tasks::api::{
    AsrStream, DiarStream, StreamAsr, StreamAsrConfig, StreamAsrInfo, TranscriptDelta, VadDetector,
    WordTimestamp,
};

tessera_engine::metric_registry!(LIVE = "live");
tessera_engine::metric!(YIELDS in LIVE = Counter "tessera:live_yields_total", "Text model steps that waited for speech calls.");
tessera_engine::metric!(YIELD_US in LIVE = Counter "tessera:live_yield_us_total", "Microseconds text model steps waited for speech calls.");

#[derive(Default)]
struct Calls {
    next: u64,
    open: Vec<u64>,
}

/// Audio output waits only on input. Text waits on both.
#[derive(Default)]
pub struct Gates {
    pub input: Arc<Priority>,
    pub output: Arc<Priority>,
}

/// Pending speech work. Text model steps wait.
#[derive(Default)]
pub struct Priority {
    /// Calls in flight, read without the lock.
    pub(super) held: AtomicUsize,
    calls: Mutex<Calls>,
    done: Condvar,
}

/// A call in flight. Dropping it ends the call.
pub struct Held(Arc<Priority>, u64);

impl Priority {
    fn calls(&self) -> MutexGuard<'_, Calls> {
        self.calls.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Marks a call in flight until the guard drops.
    pub fn hold(self: &Arc<Self>) -> Held {
        let mut calls = self.calls();
        let id = calls.next;
        calls.next += 1;
        calls.open.push(id);
        self.held.store(calls.open.len(), Ordering::Release);
        Held(self.clone(), id)
    }

    /// Waits for calls now in flight, not later ones.
    pub fn yield_to(&self) {
        if self.held.load(Ordering::Acquire) == 0 {
            return;
        }
        let start = Instant::now();
        let mut calls = self.calls();
        let until = calls.next;
        while calls.open.iter().any(|&id| id < until) {
            calls = self.done.wait(calls).unwrap_or_else(|e| e.into_inner());
        }
        drop(calls);
        YIELDS.add(1);
        YIELD_US.add(start.elapsed().as_micros() as u64);
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        let mut calls = self.0.calls();
        calls.open.retain(|&id| id != self.1);
        self.0.held.store(calls.open.len(), Ordering::Release);
        drop(calls);
        self.0.done.notify_all();
    }
}

/// Speech input that runs ahead of the text model.
pub(crate) struct Prioritized {
    inner: Arc<dyn StreamAsr>,
    gate: Arc<Priority>,
}

impl Prioritized {
    pub fn wrap(inner: Arc<dyn StreamAsr>, gate: Arc<Priority>) -> Arc<dyn StreamAsr> {
        Arc::new(Self { inner, gate })
    }
}

/// A stream or detector whose steps hold the gate.
struct Gated<T: ?Sized> {
    inner: Box<T>,
    gate: Arc<Priority>,
}

impl StreamAsr for Prioritized {
    fn info(&self) -> StreamAsrInfo {
        self.inner.info()
    }

    fn open_stream(&self, config: &StreamAsrConfig) -> Result<Box<dyn AsrStream>, Error> {
        let inner = self.inner.open_stream(config)?;
        let gate = self.gate.clone();
        Ok(Box::new(Gated::<dyn AsrStream> { inner, gate }))
    }

    fn open_vad(&self) -> Option<Box<dyn VadDetector>> {
        let inner = self.inner.open_vad()?;
        let gate = self.gate.clone();
        Some(Box::new(Gated::<dyn VadDetector> { inner, gate }))
    }

    fn open_diarizer(&self) -> Option<Box<dyn DiarStream>> {
        self.inner.open_diarizer()
    }

    fn transcribe(&self, pcm_16k: &[f32], config: &StreamAsrConfig) -> Result<String, Error> {
        let _held = self.gate.hold();
        self.inner.transcribe(pcm_16k, config)
    }

    fn transcribe_words(
        &self,
        pcm_16k: &[f32],
        config: &StreamAsrConfig,
    ) -> Result<(String, Vec<WordTimestamp>), Error> {
        let _held = self.gate.hold();
        self.inner.transcribe_words(pcm_16k, config)
    }
}

impl AsrStream for Gated<dyn AsrStream> {
    fn push_pcm_16k(&mut self, pcm_16k: &[f32]) -> Result<Vec<TranscriptDelta>, Error> {
        let _held = self.gate.hold();
        self.inner.push_pcm_16k(pcm_16k)
    }

    fn flush(&mut self) -> Result<TranscriptDelta, Error> {
        let _held = self.gate.hold();
        self.inner.flush()
    }

    fn reset(&mut self) -> Result<(), Error> {
        self.inner.reset()
    }

    fn turn_words(&self, duration: f64) -> Vec<WordTimestamp> {
        self.inner.turn_words(duration)
    }
}

impl VadDetector for Gated<dyn VadDetector> {
    fn frame_samples(&self) -> usize {
        self.inner.frame_samples()
    }

    fn step(&mut self, pcm_16k: &[f32]) -> Result<f32, Error> {
        let _held = self.gate.hold();
        self.inner.step(pcm_16k)
    }

    fn reset(&mut self) {
        self.inner.reset();
    }
}
