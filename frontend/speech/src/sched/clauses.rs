//! Slots that take one reply's clauses in order.

use super::{Codec, Engine, Queue, Runner, SpeechJob};
use crate::prompt::{self, ReferenceItem};
use crate::voices;
use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Arc, mpsc};
use tessera_tasks::Error;
use tessera_tasks::api::{SpeechClauses, SpeechInfo, SpeechParams, SpeechSink, SpeechStep, Tokens};

/// Commands for slots bound to clause streams.
pub(super) enum Cmd {
    Open {
        params: SpeechParams,
        reply: mpsc::SyncSender<Result<u64, String>>,
    },
    Say {
        stream: u64,
        rows: Vec<i32>,
        num_rows: usize,
        sink: SpeechSink,
    },
    Close(u64),
}

pub(super) struct Clause {
    rows: Vec<i32>,
    num_rows: usize,
    sink: SpeechSink,
}

/// A slot kept between clauses. `rows` counts its cache rows.
pub(super) struct Stream {
    id: u64,
    params: SpeechParams,
    queued: VecDeque<Clause>,
    primed: bool,
    rows: usize,
}

impl<R: Runner, C: Codec> Engine<R, C> {
    pub(super) fn service_cmds(&mut self, queue: &Queue) {
        while let Some(cmd) = queue.pop_cmd() {
            match cmd {
                Cmd::Open { params, reply } => {
                    let free = (0..self.slots.len())
                        .find(|&s| self.slots[s].is_none() && self.streams[s].is_none());
                    let id = self.next_stream;
                    self.next_stream += 1;
                    let _ = reply.send(match free {
                        Some(s) => {
                            self.streams[s] = Some(Stream {
                                id,
                                params,
                                queued: VecDeque::new(),
                                primed: false,
                                rows: 0,
                            });
                            Ok(id)
                        }
                        None => Err("no free speech slot".into()),
                    });
                }
                Cmd::Say {
                    stream,
                    rows,
                    num_rows,
                    mut sink,
                } => match self.stream_slot(stream) {
                    Some(s) => self.streams[s].as_mut().unwrap().queued.push_back(Clause {
                        rows,
                        num_rows,
                        sink,
                    }),
                    None => {
                        let _ = sink(SpeechStep::Error {
                            status: 410,
                            message: "speech stream closed".into(),
                        });
                    }
                },
                Cmd::Close(stream) => {
                    if let Some(s) = self.stream_slot(stream) {
                        self.slots[s] = None;
                        self.abort(s, None);
                    }
                }
            }
        }
    }

    pub(super) fn has_queued(&self) -> bool {
        self.streams
            .iter()
            .flatten()
            .any(|st| !st.queued.is_empty())
    }

    fn stream_slot(&self, id: u64) -> Option<usize> {
        self.streams
            .iter()
            .position(|st| st.as_ref().is_some_and(|st| st.id == id))
    }

    /// Next job for free slot `s`.
    pub(super) fn next_job(&mut self, queue: &Queue, s: usize) -> Option<SpeechJob> {
        let Some(stream) = self.streams[s].as_mut() else {
            return queue.pop_speech();
        };
        let clause = stream.queued.pop_front()?;
        Some(SpeechJob {
            rows: clause.rows,
            num_rows: clause.num_rows,
            params: stream.params,
            sink: clause.sink,
        })
    }

    /// Prefills a job, or appends it to a held slot.
    pub(super) fn load_job(&mut self, s: usize, job: &SpeechJob, seed: u64) -> Result<(), String> {
        let Some(stream) = self.streams[s].as_mut() else {
            return self.codec.reset_slot(s).and_then(|()| {
                self.runner
                    .prefill_slot(s, &job.rows, job.num_rows, &job.params, seed)
            });
        };
        let need = stream.rows + job.num_rows + job.params.max_frames;
        if stream.primed && need > self.info.max_prompt_rows {
            return Err(format!(
                "speech context full: {need} rows needed, {} allowed",
                self.info.max_prompt_rows
            ));
        }
        if stream.primed {
            self.runner
                .append_rows(s, &job.rows, job.num_rows, &job.params, seed)?;
        } else {
            self.codec.reset_slot(s)?;
            self.runner
                .prefill_slot(s, &job.rows, job.num_rows, &job.params, seed)?;
        }
        stream.primed = true;
        stream.rows += job.num_rows;
        Ok(())
    }

    /// Frees the slot after a clause, keeping its stream.
    pub(super) fn end_clause(&mut self, s: usize, frames: usize) {
        self.runner.deactivate_slot(s);
        if let Some(stream) = self.streams[s].as_mut() {
            stream.rows += frames;
        }
    }

    /// Frees slot `s`, closes its stream, errors queued clauses.
    pub(super) fn abort(&mut self, s: usize, error: Option<(u16, &str)>) {
        self.runner.deactivate_slot(s);
        let Some(stream) = self.streams[s].take() else {
            return;
        };
        let Some((status, message)) = error else {
            return;
        };
        for mut clause in stream.queued {
            let _ = (clause.sink)(SpeechStep::Error {
                status,
                message: message.into(),
            });
        }
    }
}

/// Clauses of one reply, sent to one persistent slot.
pub(super) struct Clauses {
    queue: Arc<Queue>,
    stream: u64,
    tokens: Arc<dyn Tokens>,
    refs: Vec<ReferenceItem>,
    info: SpeechInfo,
    max_frames: usize,
    first: bool,
}

impl Clauses {
    /// Reserves a slot with the stored voice, if any.
    pub(super) fn open(
        (queue, tokens, info): (&Arc<Queue>, &Arc<dyn Tokens>, SpeechInfo),
        voices_dir: &Path,
        voice: Option<&str>,
        params: SpeechParams,
    ) -> Result<Box<dyn SpeechClauses>, Error> {
        if params.max_frames == 0 || !params.emit_pcm {
            return Err("clause params need max_frames > 0 and emit_pcm".into());
        }
        let mut refs = Vec::new();
        if let Some(name) = voice.filter(|&v| v != "default") {
            voices::validate_name(name)?;
            let rec = voices::load_voice(voices_dir, name)?
                .ok_or_else(|| format!("unknown voice {name:?}"))?;
            refs.push(ReferenceItem {
                text: rec.text,
                codes: rec.codes,
            });
        }
        let (reply, rx) = mpsc::sync_channel(1);
        queue.push_cmd(Cmd::Open { params, reply })?;
        let stream = rx.recv().map_err(|_| "speech engine stopped")??;
        Ok(Box::new(Self {
            queue: queue.clone(),
            stream,
            tokens: tokens.clone(),
            refs,
            info,
            max_frames: params.max_frames,
            first: true,
        }))
    }
}

impl SpeechClauses for Clauses {
    fn say(&mut self, text: &str, sink: SpeechSink) -> Result<(), Error> {
        let semantic_start = self.info.semantic_start as i32;
        let max_rows = self.info.max_prompt_rows.saturating_sub(self.max_frames);
        let (rows, num_rows) = if self.first {
            prompt::build_rows(
                text,
                self.tokens.as_ref(),
                &self.refs,
                &[],
                self.info.codebooks,
                semantic_start,
                max_rows,
            )
        } else {
            prompt::build_suffix_rows(
                text,
                self.tokens.as_ref(),
                self.info.codebooks,
                semantic_start,
                max_rows,
            )
        }?;
        self.queue.push_cmd(Cmd::Say {
            stream: self.stream,
            rows,
            num_rows,
            sink,
        })?;
        self.first = false;
        Ok(())
    }

    fn cancel(&mut self) {
        let _ = self.queue.push_cmd(Cmd::Close(self.stream));
    }
}

impl Drop for Clauses {
    fn drop(&mut self) {
        self.cancel();
    }
}
