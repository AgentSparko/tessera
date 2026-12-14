//! Chunk deadline counters for the streaming ASR worker.

use std::time::{Duration, Instant};

/// Microseconds per mel frame: 160 samples at 16 kHz.
const MEL_US: u64 = 10_000;

tessera_engine::metric_registry!(pub(super) ASR_STREAM = "asr_stream");
tessera_engine::metric!(pub(super) CHUNKS in ASR_STREAM = Counter "tessera:asr_stream_chunks_total", "Streaming chunks the ASR worker finished.");
tessera_engine::metric!(pub(super) CHUNK_US in ASR_STREAM = Counter "tessera:asr_stream_chunk_us_total", "Microseconds from chunk enqueue to worker finish, queue wait included.");
tessera_engine::metric!(pub(super) QUEUE_US in ASR_STREAM = Counter "tessera:asr_stream_chunk_queue_us_total", "Microseconds chunks waited before the worker started them.");
tessera_engine::metric!(pub(super) BUDGET_US in ASR_STREAM = Counter "tessera:asr_stream_chunk_budget_us_total", "Microseconds of audio between chunks, the deadline of each chunk.");
tessera_engine::metric!(pub(super) MISSES in ASR_STREAM = Counter "tessera:asr_stream_chunk_deadline_misses_total", "Chunks that took longer than the audio between chunks, queue wait included.");
tessera_engine::metric!(pub(super) BATCHES in ASR_STREAM = Counter "tessera:asr_stream_batches_total", "Encoder launches; chunks per launch is chunks_total over this.");
tessera_engine::metric!(
    pub(super) CHUNK_SECONDS = "tessera:asr_stream_chunk_seconds",
    "Seconds from chunk enqueue to worker finish, queue wait included.",
    1_000_000,
    [5_000, 10_000, 20_000, 40_000, 60_000, 80_000, 100_000, 160_000, 320_000, 640_000, 1_280_000]
);

/// Enqueue time and deadline of one chunk job.
#[derive(Clone, Copy)]
pub(super) struct Clock {
    enqueued: Instant,
    budget_us: u64,
}

impl Clock {
    /// Starts the clock for a chunk of `step_mels` frames.
    pub fn new(step_mels: usize) -> Self {
        Self {
            enqueued: Instant::now(),
            budget_us: step_mels as u64 * MEL_US,
        }
    }

    /// Counts a finished chunk picked up at `started`.
    pub fn finish(self, started: Instant) {
        let queued = started.saturating_duration_since(self.enqueued);
        chunk(self.budget_us, queued, self.enqueued.elapsed());
    }
}

/// Counts one finished chunk against its deadline.
pub(super) fn chunk(budget_us: u64, queued: Duration, total: Duration) {
    let total_us = total.as_micros() as u64;
    CHUNKS.add(1);
    CHUNK_US.add(total_us);
    CHUNK_SECONDS.observe(total_us);
    QUEUE_US.add(queued.as_micros() as u64);
    BUDGET_US.add(budget_us);
    if total_us > budget_us {
        MISSES.add(1);
    }
}
