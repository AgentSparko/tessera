//! Live sequences: commands to the engine thread's batch.

use super::{Answer, Generate, Job};
use crate::Error;
use crate::api::{LiveSequence, Params, Sink};
use std::sync::{Arc, mpsc};
use tessera_engine::{Batch, LiveId, LiveMark};

/// The engine thread's queue, and its wakeup.
#[derive(Clone)]
pub(super) struct Line {
    jobs: mpsc::Sender<Job>,
    sent: Option<Arc<dyn Fn() + Send + Sync>>,
}

impl Line {
    pub(super) fn new(jobs: mpsc::Sender<Job>, sent: Option<Arc<dyn Fn() + Send + Sync>>) -> Self {
        Self { jobs, sent }
    }

    pub(super) fn send(&self, job: Job) -> Result<(), Error> {
        self.jobs.send(job).map_err(|_| "the engine stopped")?;
        if let Some(sent) = &self.sent {
            sent();
        }
        Ok(())
    }

    /// Runs `f` on the engine thread. Waits for it.
    fn call<T: Send + 'static>(
        &self,
        compute: bool,
        f: impl FnOnce(&mut Batch<'_>) -> Result<T, tessera_engine::Error> + Send + 'static,
    ) -> Result<T, Error> {
        let (reply, result) = mpsc::channel();
        let run = Box::new(move |batch: &mut Batch<'_>| drop(reply.send(f(batch))));
        self.send(Job::command(run, compute))?;
        Ok(result.recv().map_err(|_| "the engine stopped")??)
    }
}

/// One live sequence in the engine thread's batch.
pub(super) struct Live {
    line: Line,
    generate: Arc<Generate>,
    id: LiveId,
    mark: Option<LiveMark>,
}

impl Live {
    pub(super) fn open(line: Line, generate: Arc<Generate>) -> Result<Self, Error> {
        let id = line.call(false, |batch| batch.live_open())?;
        Ok(Self {
            line,
            generate,
            id,
            mark: None,
        })
    }
}

impl LiveSequence for Live {
    fn set(&mut self, tokens: Vec<u32>) -> Result<usize, Error> {
        let id = self.id;
        self.line
            .call(true, move |batch| batch.live_set(id, &tokens))
    }

    fn peek(&mut self, ids: Vec<u32>) -> Result<Vec<f32>, Error> {
        let id = self.id;
        self.line
            .call(false, move |batch| batch.live_peek(id, &ids))
    }

    fn mark(&mut self) -> Result<(), Error> {
        let id = self.id;
        let mark = self.line.call(false, move |batch| batch.live_mark(id))?;
        if let Some(old) = self.mark.replace(mark) {
            // A rewind may have dropped the old mark.
            let _ = self
                .line
                .call(false, move |batch| batch.live_release(id, old));
        }
        Ok(())
    }

    fn rewind(&mut self) -> Result<(), Error> {
        let (id, mark) = (self.id, self.mark.ok_or("no mark to rewind to")?);
        self.line
            .call(false, move |batch| batch.live_rewind(id, mark))
    }

    fn generate(&mut self, params: Params, sink: Sink) -> Result<(), Error> {
        let request = self.generate.request(Vec::new(), &[], None, &params, 0)?;
        let sink = Answer::new(self.generate.clone(), params, sink, None).into_sink();
        let id = self.id;
        self.line
            .call(false, move |batch| batch.live_generate(id, request, sink))
    }

    fn cancel(&mut self) -> Result<(), Error> {
        let id = self.id;
        self.line.call(false, move |batch| batch.live_cancel(id))
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        let id = self.id;
        let close = Box::new(move |batch: &mut Batch<'_>| batch.live_close(id));
        // The engine already stopped when the send fails.
        let _ = self.line.send(Job::command(close, false));
    }
}
