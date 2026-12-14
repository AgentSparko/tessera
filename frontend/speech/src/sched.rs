//! Multi-slot streaming scheduler for autoregressive speech synthesis.

mod clauses;

use clauses::{Clauses, Cmd, Stream};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::thread::{self, JoinHandle};
use tessera_tasks::Error;
use tessera_tasks::api::{
    Finish, Speech, SpeechChunk, SpeechClauses, SpeechInfo, SpeechParams, SpeechSink, SpeechStep,
    Tokens,
};

/// Supported streaming codec strides ordered largest first for tail flushes.
const TAIL_STRIDES: [usize; 3] = [4, 2, 1];
/// Supported streaming codec strides ordered by bucket index.
const BUCKET_STRIDES: [usize; 3] = [1, 2, 4];
/// Default LCG seed when a request omits `seed`.
const DEFAULT_SEED: u64 = 0x1234_5678_9abc_def0;

/// Dual-AR model runner backing the speech scheduler.
pub(crate) trait Runner {
    fn prefill_slot(
        &mut self,
        slot: usize,
        rows: &[i32],
        num_rows: usize,
        params: &SpeechParams,
        seed: u64,
    ) -> Result<(), String>;

    /// Extends the slot after its last audio.
    fn append_rows(
        &mut self,
        slot: usize,
        rows: &[i32],
        num_rows: usize,
        params: &SpeechParams,
        seed: u64,
    ) -> Result<(), String>;

    fn step_tower(&mut self, slots: &[usize]) -> Result<Vec<[i32; 11]>, String>;

    fn step_backbone(&mut self, slots: &[usize]) -> Result<(), String>;

    fn deactivate_slot(&mut self, slot: usize);
}

/// Streaming neural audio codec backing the speech scheduler.
pub(crate) trait Codec {
    fn reset_slot(&mut self, slot: usize) -> Result<(), String>;

    fn decode_frames(
        &mut self,
        slots: &[usize],
        codes: &[i32],
        stride: usize,
    ) -> Result<Vec<i16>, String>;

    fn supports_overlap(&self) -> bool {
        false
    }

    fn launch_decode_frames(
        &mut self,
        slots: &[usize],
        codes: &[i32],
        stride: usize,
    ) -> Result<(), String> {
        let _ = (slots, codes, stride);
        Err("codec does not support async overlap".into())
    }

    fn finish_decode_frames(&mut self) -> Result<Vec<i16>, String> {
        Err("codec does not support async overlap".into())
    }

    fn encode_audio(&mut self, pcm_44k: &[f32]) -> Result<Vec<i32>, String>;
}

/// Parses a comma-separated stride schedule in `{1, 2, 4}`.
pub(crate) fn parse_strides(raw: Option<&str>) -> Result<Vec<usize>, String> {
    let Some(spec) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(vec![1, 1, 2, 4]);
    };
    let mut out = Vec::new();
    for part in spec.split(',') {
        let val = part
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("invalid --voc-strides entry: {part:?}"))?;
        if !BUCKET_STRIDES.contains(&val) {
            return Err(format!("--voc-strides entry {val} must be 1, 2, or 4"));
        }
        out.push(val);
    }
    if out.is_empty() {
        return Err("--voc-strides must list at least one stride".into());
    }
    Ok(out)
}

/// Returns the largest stride in `strides`.
pub(crate) fn max_stride(strides: &[usize]) -> usize {
    strides.iter().copied().max().unwrap_or(4)
}

fn stride_bucket(stride: usize) -> usize {
    match stride {
        1 => 0,
        2 => 1,
        _ => 2,
    }
}

fn next_lcg(state: &mut u64) -> u64 {
    let out = *state;
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    out
}

fn pcm_bytes(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

struct SpeechJob {
    rows: Vec<i32>,
    num_rows: usize,
    params: SpeechParams,
    sink: SpeechSink,
}

struct EncodeJob {
    pcm: Vec<f32>,
    reply: mpsc::SyncSender<Result<Vec<i32>, String>>,
}

struct QueueState {
    speech: VecDeque<SpeechJob>,
    encode: VecDeque<EncodeJob>,
    cmds: VecDeque<Cmd>,
    closed: bool,
}

struct Queue {
    before_step: OnceLock<Box<dyn Fn() + Send + Sync>>,
    state: Mutex<QueueState>,
    wake: Condvar,
}

impl Queue {
    fn new() -> Self {
        Self {
            before_step: OnceLock::new(),
            state: Mutex::new(QueueState {
                speech: VecDeque::new(),
                encode: VecDeque::new(),
                cmds: VecDeque::new(),
                closed: false,
            }),
            wake: Condvar::new(),
        }
    }

    fn push_cmd(&self, cmd: Cmd) -> Result<(), Error> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if g.closed {
            return Err("speech engine stopped".into());
        }
        g.cmds.push_back(cmd);
        self.wake.notify_one();
        Ok(())
    }

    fn pop_cmd(&self) -> Option<Cmd> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cmds
            .pop_front()
    }

    fn push_speech(&self, job: SpeechJob) -> Result<(), Error> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if g.closed {
            return Err("speech engine stopped".into());
        }
        g.speech.push_back(job);
        self.wake.notify_one();
        Ok(())
    }

    fn push_encode(&self, job: EncodeJob) -> Result<(), Error> {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if g.closed {
            return Err("speech engine stopped".into());
        }
        g.encode.push_back(job);
        self.wake.notify_one();
        Ok(())
    }

    fn pop_encode(&self) -> Option<EncodeJob> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .encode
            .pop_front()
    }

    fn pop_speech(&self) -> Option<SpeechJob> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .speech
            .pop_front()
    }

    fn wait_work(&self) -> bool {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while g.speech.is_empty() && g.encode.is_empty() && g.cmds.is_empty() && !g.closed {
            g = self.wake.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        !(g.speech.is_empty() && g.encode.is_empty() && g.cmds.is_empty() && g.closed)
    }

    fn close(&self) {
        let mut g = self.state.lock().unwrap_or_else(|e| e.into_inner());
        g.closed = true;
        self.wake.notify_all();
    }
}

struct Slot {
    params: SpeechParams,
    sink: SpeechSink,
    frames_done: usize,
    stride_idx: usize,
    pending: Vec<i32>,
}

struct Engine<R, C> {
    runner: R,
    codec: C,
    info: SpeechInfo,
    strides: Vec<usize>,
    slots: Vec<Option<Slot>>,
    streams: Vec<Option<Stream>>,
    next_seed: u64,
    next_stream: u64,
}

impl<R: Runner, C: Codec> Engine<R, C> {
    fn run(mut self, queue: Arc<Queue>) {
        loop {
            if let Some(wait) = queue.before_step.get() {
                wait();
            }
            self.service_encodes(&queue);
            self.service_cmds(&queue);
            let active: Vec<usize> = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.is_some().then_some(i))
                .collect();
            let (ready, mut need_bb, length_done) = if active.is_empty() {
                ([Vec::new(), Vec::new(), Vec::new()], Vec::new(), Vec::new())
            } else {
                self.step_tower_active(&active)
            };
            self.admit_slots(&queue, &mut need_bb);
            if !need_bb.is_empty() {
                need_bb.sort_unstable();
            }
            self.flush_and_backbone(&ready, &need_bb);
            for s in length_done {
                if self.slots[s].is_some() {
                    self.finish_slot(s, Finish::Length);
                }
            }
            let idle = !self.slots.iter().any(Option::is_some) && !self.has_queued();
            if idle && !queue.wait_work() {
                break;
            }
        }
        for s in 0..self.slots.len() {
            if let Some(mut st) = self.slots[s].take() {
                let _ = (st.sink)(SpeechStep::Error {
                    status: 503,
                    message: "speech engine stopped".into(),
                });
            }
            self.abort(s, Some((503, "speech engine stopped")));
        }
    }

    fn service_encodes(&mut self, queue: &Queue) {
        while let Some(job) = queue.pop_encode() {
            let res = self.codec.encode_audio(&job.pcm);
            let _ = job.reply.send(res);
        }
    }

    fn admit_slots(&mut self, queue: &Queue, need_bb: &mut Vec<usize>) {
        let had_active = self.slots.iter().any(Option::is_some);
        let immediate = self.strides.first() == Some(&1);
        for s in 0..self.slots.len() {
            if self.slots[s].is_some() {
                continue;
            }
            let Some(mut job) = self.next_job(queue, s) else {
                continue;
            };
            if job.params.max_frames == 0 {
                let _ = (job.sink)(SpeechStep::Done {
                    finish: Finish::Length,
                    frames: 0,
                });
                if had_active {
                    break;
                }
                continue;
            }
            let seed = job
                .params
                .seed
                .unwrap_or_else(|| next_lcg(&mut self.next_seed));
            if let Err(message) = self.load_job(s, &job, seed) {
                let _ = (job.sink)(SpeechStep::Error {
                    status: 500,
                    message: message.clone(),
                });
                self.abort(s, Some((500, &message)));
                if had_active {
                    break;
                }
                continue;
            }
            self.slots[s] = Some(Slot {
                params: job.params,
                sink: job.sink,
                frames_done: 0,
                stride_idx: 0,
                pending: Vec::new(),
            });
            if immediate && self.emit_first(s) {
                need_bb.push(s);
            }
            if had_active {
                break;
            }
        }
    }

    /// Runs Frame-0 tower + stride-1 decode, returning true if backbone follows.
    fn emit_first(&mut self, s: usize) -> bool {
        let rows = match self.runner.step_tower(&[s]) {
            Ok(r) if r.len() == 1 => r,
            Ok(r) => {
                self.fail_slot(
                    s,
                    format!("step_tower returned {} rows for 1 slot", r.len()),
                );
                return false;
            }
            Err(message) => {
                self.fail_slot(s, message);
                return false;
            }
        };
        let row = rows[0];
        if row[0] as u32 == self.info.eos_token {
            if let Some(mut st) = self.slots[s].take() {
                let _ = (st.sink)(SpeechStep::Done {
                    finish: Finish::Stop,
                    frames: 0,
                });
            }
            self.end_clause(s, 0);
            return false;
        }
        let cb = self.info.codebooks;
        let frame_codes = &row[1..1 + cb];
        let Some(st) = self.slots[s].as_ref() else {
            return false;
        };
        let want_pcm = st.params.emit_pcm;
        let pcm = if want_pcm {
            match self.codec.decode_frames(&[s], frame_codes, 1) {
                Ok(samples) => pcm_bytes(&samples),
                Err(message) => {
                    self.fail_slot(s, message);
                    return false;
                }
            }
        } else {
            Vec::new()
        };
        let Some(st) = self.slots[s].as_mut() else {
            return false;
        };
        st.frames_done = 1;
        if st.stride_idx + 1 < self.strides.len() {
            st.stride_idx += 1;
        }
        let codes = if st.params.emit_codes {
            frame_codes.to_vec()
        } else {
            Vec::new()
        };
        let keep = (st.sink)(SpeechStep::Chunk(SpeechChunk {
            frames: 1,
            pcm,
            codes,
        }));
        if !keep {
            self.slots[s] = None;
            self.abort(s, None);
            return false;
        }
        if st.frames_done >= st.params.max_frames {
            let frames = st.frames_done;
            let _ = (st.sink)(SpeechStep::Done {
                finish: Finish::Length,
                frames,
            });
            self.slots[s] = None;
            self.end_clause(s, frames);
            return false;
        }
        true
    }

    fn step_tower_active(&mut self, active: &[usize]) -> ([Vec<usize>; 3], Vec<usize>, Vec<usize>) {
        let mut ready: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut need_bb = Vec::new();
        let mut length_done = Vec::new();
        let rows = match self.runner.step_tower(active) {
            Ok(r) if r.len() == active.len() => r,
            Ok(r) => {
                let msg = format!(
                    "step_tower returned {} rows for {} slots",
                    r.len(),
                    active.len()
                );
                self.fail_slots(active, &msg);
                return (ready, need_bb, length_done);
            }
            Err(message) => {
                self.fail_slots(active, &message);
                return (ready, need_bb, length_done);
            }
        };
        let cb = self.info.codebooks;
        for (m, &s) in active.iter().enumerate() {
            let row = rows[m];
            if row[0] as u32 == self.info.eos_token {
                self.finish_slot(s, Finish::Stop);
                continue;
            }
            let Some(st) = self.slots[s].as_mut() else {
                continue;
            };
            st.pending.extend_from_slice(&row[1..1 + cb]);
            st.frames_done += 1;
            let target = self.strides[st.stride_idx.min(self.strides.len() - 1)];
            let unflushed = st.pending.len() / cb;
            let mut alive = true;
            let mut queued_pcm = false;
            if unflushed >= target {
                if st.params.emit_pcm {
                    ready[stride_bucket(target)].push(s);
                    queued_pcm = true;
                } else {
                    let take = target * cb;
                    let codes = if st.params.emit_codes {
                        st.pending.drain(..take).collect()
                    } else {
                        st.pending.drain(..take);
                        Vec::new()
                    };
                    if st.stride_idx + 1 < self.strides.len() {
                        st.stride_idx += 1;
                    }
                    alive = (st.sink)(SpeechStep::Chunk(SpeechChunk {
                        frames: target,
                        pcm: Vec::new(),
                        codes,
                    }));
                }
            }
            if !alive {
                self.slots[s] = None;
                self.abort(s, None);
            } else if st.frames_done >= st.params.max_frames {
                if queued_pcm {
                    length_done.push(s);
                } else {
                    self.finish_slot(s, Finish::Length);
                }
            } else {
                need_bb.push(s);
            }
        }
        (ready, need_bb, length_done)
    }

    /// Runs codec flushes and `step_backbone`, overlapping the heaviest bucket.
    fn flush_and_backbone(&mut self, ready: &[Vec<usize>; 3], need_bb: &[usize]) {
        let overlap_bucket = if !need_bb.is_empty() && self.codec.supports_overlap() {
            (0..BUCKET_STRIDES.len())
                .rev()
                .find(|&bi| !ready[bi].is_empty())
        } else {
            None
        };
        for (bi, &stride) in BUCKET_STRIDES.iter().enumerate() {
            if !ready[bi].is_empty() && Some(bi) != overlap_bucket {
                self.decode_batch(&ready[bi], stride);
            }
        }
        let Some(bi) = overlap_bucket else {
            if !need_bb.is_empty()
                && let Err(message) = self.runner.step_backbone(need_bb)
            {
                self.fail_slots(need_bb, &message);
            }
            return;
        };
        let batch = &ready[bi];
        let stride = BUCKET_STRIDES[bi];
        let codes = self.collect_codes(batch, stride);
        if let Err(message) = self.codec.launch_decode_frames(batch, &codes, stride) {
            self.fail_slots(batch, &message);
            let live_bb: Vec<usize> = need_bb
                .iter()
                .copied()
                .filter(|&s| self.slots[s].is_some())
                .collect();
            if !live_bb.is_empty()
                && let Err(bb_err) = self.runner.step_backbone(&live_bb)
            {
                self.fail_slots(&live_bb, &bb_err);
            }
            return;
        }
        let bb_res = self.runner.step_backbone(need_bb);
        let dec_res = self.codec.finish_decode_frames();
        if let Err(message) = bb_res {
            self.fail_slots(need_bb, &message);
        }
        match dec_res {
            Ok(samples) => self.deliver_decoded(batch, stride, &samples),
            Err(message) => self.fail_slots(batch, &message),
        }
    }

    fn collect_codes(&self, batch: &[usize], stride: usize) -> Vec<i32> {
        let take = stride * self.info.codebooks;
        let mut codes = Vec::with_capacity(batch.len() * take);
        for &s in batch {
            if let Some(st) = self.slots[s].as_ref() {
                codes.extend_from_slice(&st.pending[..take]);
            }
        }
        codes
    }

    fn deliver_decoded(&mut self, batch: &[usize], stride: usize, samples: &[i16]) {
        let take = stride * self.info.codebooks;
        let chunk_samples = stride * self.info.frame_samples;
        if samples.len() != batch.len() * chunk_samples {
            self.fail_slots(
                batch,
                &format!(
                    "codec returned {} samples, expected {}",
                    samples.len(),
                    batch.len() * chunk_samples
                ),
            );
            return;
        }
        for (i, &s) in batch.iter().enumerate() {
            let Some(st) = self.slots[s].as_mut() else {
                continue;
            };
            let pcm = pcm_bytes(&samples[i * chunk_samples..(i + 1) * chunk_samples]);
            let emit_codes = if st.params.emit_codes {
                st.pending.drain(..take).collect()
            } else {
                st.pending.drain(..take);
                Vec::new()
            };
            if st.stride_idx + 1 < self.strides.len() {
                st.stride_idx += 1;
            }
            let keep = (st.sink)(SpeechStep::Chunk(SpeechChunk {
                frames: stride,
                pcm,
                codes: emit_codes,
            }));
            if !keep {
                self.slots[s] = None;
                self.abort(s, None);
            }
        }
    }

    fn decode_batch(&mut self, batch: &[usize], stride: usize) {
        let codes = self.collect_codes(batch, stride);
        match self.codec.decode_frames(batch, &codes, stride) {
            Ok(samples) => self.deliver_decoded(batch, stride, &samples),
            Err(message) => self.fail_slots(batch, &message),
        }
    }

    fn finish_slot(&mut self, s: usize, finish: Finish) {
        let Some(mut st) = self.slots[s].take() else {
            return;
        };
        let cb = self.info.codebooks;
        let n_frames = st.pending.len() / cb;
        let mut ok = true;
        if n_frames > 0 {
            let mut pcm = Vec::new();
            if st.params.emit_pcm {
                let mut done = 0usize;
                while done < n_frames {
                    let rem = n_frames - done;
                    let stride = TAIL_STRIDES.into_iter().find(|&k| k <= rem).unwrap_or(1);
                    let slice = &st.pending[done * cb..(done + stride) * cb];
                    match self.codec.decode_frames(&[s], slice, stride) {
                        Ok(samples) => pcm.extend_from_slice(&pcm_bytes(&samples)),
                        Err(message) => {
                            let _ = (st.sink)(SpeechStep::Error {
                                status: 500,
                                message: message.clone(),
                            });
                            self.abort(s, Some((500, &message)));
                            return;
                        }
                    }
                    done += stride;
                }
            }
            let codes = if st.params.emit_codes {
                std::mem::take(&mut st.pending)
            } else {
                st.pending.clear();
                Vec::new()
            };
            ok = (st.sink)(SpeechStep::Chunk(SpeechChunk {
                frames: n_frames,
                pcm,
                codes,
            }));
        }
        if ok {
            let _ = (st.sink)(SpeechStep::Done {
                finish,
                frames: st.frames_done,
            });
            self.end_clause(s, st.frames_done);
        } else {
            self.abort(s, None);
        }
    }

    fn fail_slot(&mut self, s: usize, message: String) {
        if let Some(mut st) = self.slots[s].take() {
            let _ = (st.sink)(SpeechStep::Error {
                status: 500,
                message: message.clone(),
            });
        }
        self.abort(s, Some((500, &message)));
    }

    fn fail_slots(&mut self, slots: &[usize], message: &str) {
        for &s in slots {
            self.fail_slot(s, message.to_string());
        }
    }
}

/// Multi-slot speech backend driving one dedicated engine thread.
pub(crate) struct Scheduler {
    info: SpeechInfo,
    queue: Arc<Queue>,
    worker: Mutex<Option<JoinHandle<()>>>,
    tokens: Arc<dyn Tokens>,
    voices: PathBuf,
}

impl Scheduler {
    /// Spawns the engine thread, running `init` on that thread.
    pub(crate) fn spawn<R, C, F>(
        max_slots: usize,
        strides: Vec<usize>,
        tokens: Arc<dyn Tokens>,
        voices: PathBuf,
        init: F,
    ) -> Result<Self, String>
    where
        R: Runner,
        C: Codec,
        F: FnOnce() -> Result<(R, C, SpeechInfo), String> + Send + 'static,
    {
        if max_slots == 0 {
            return Err("speech scheduler requires at least 1 slot".into());
        }
        let queue = Arc::new(Queue::new());
        let q = queue.clone();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<SpeechInfo, String>>(1);
        let scopes = tessera_engine::sizer::Scopes::current();
        let handle = thread::Builder::new()
            .name("speech-engine".into())
            .stack_size(8 << 20)
            .spawn(move || {
                let (runner, codec, info) = match scopes.run(init) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                if ready_tx.send(Ok(info)).is_err() {
                    return;
                }
                let slots = (0..max_slots).map(|_| None).collect();
                let engine = Engine {
                    runner,
                    codec,
                    info,
                    strides,
                    slots,
                    streams: (0..max_slots).map(|_| None).collect(),
                    next_seed: DEFAULT_SEED,
                    next_stream: 0,
                };
                engine.run(q);
            })
            .map_err(|e| format!("spawn speech-engine: {e}"))?;
        let info = match ready_rx.recv() {
            Ok(Ok(info)) => info,
            Ok(Err(e)) => {
                let _ = handle.join();
                return Err(e);
            }
            Err(_) => {
                let _ = handle.join();
                return Err("speech engine exited during startup".into());
            }
        };
        Ok(Self {
            info,
            queue,
            worker: Mutex::new(Some(handle)),
            tokens,
            voices,
        })
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        self.queue.close();
        if let Some(handle) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

impl Speech for Scheduler {
    fn before_step(&self, wait: Box<dyn Fn() + Send + Sync>) -> Result<(), String> {
        self.queue
            .before_step
            .set(wait)
            .map_err(|_| "speech step hook already installed".into())
    }

    fn info(&self) -> SpeechInfo {
        self.info
    }

    fn tokens(&self) -> Option<Arc<dyn Tokens>> {
        Some(self.tokens.clone())
    }

    fn open_clauses(
        &self,
        voice: Option<&str>,
        params: SpeechParams,
    ) -> Result<Box<dyn SpeechClauses>, Error> {
        let shared = (&self.queue, &self.tokens, self.info);
        Clauses::open(shared, &self.voices, voice, params)
    }

    fn synthesize(
        &self,
        rows: Vec<i32>,
        num_rows: usize,
        params: SpeechParams,
        sink: SpeechSink,
    ) -> Result<(), Error> {
        self.queue.push_speech(SpeechJob {
            rows,
            num_rows,
            params,
            sink,
        })
    }

    fn encode_audio(&self, pcm_44k: &[f32]) -> Result<Vec<i32>, Error> {
        let (reply, rx) = mpsc::sync_channel(1);
        self.queue.push_encode(EncodeJob {
            pcm: pcm_44k.to_vec(),
            reply,
        })?;
        match rx.recv() {
            Ok(Ok(codes)) => Ok(codes),
            Ok(Err(msg)) => Err(msg.into()),
            Err(_) => Err("speech engine stopped".into()),
        }
    }
}
