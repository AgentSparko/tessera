//! The order in which queued jobs start.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use tessera_engine::turns::Asker;

/// Chooses the jobs a model starts before each step.
pub(crate) trait Intake<J> {
    /// `job` entered the queue.
    fn arrived(&mut self, job: J);
    /// Jobs to start now. `busy`: the model has work.
    fn start(&mut self, busy: bool) -> Vec<J>;
}

/// Starts every job in arrival order.
pub(crate) struct Arrival<J>(VecDeque<J>);

impl<J> Default for Arrival<J> {
    fn default() -> Self {
        Self(VecDeque::new())
    }
}

impl<J> Intake<J> for Arrival<J> {
    fn arrived(&mut self, job: J) {
        self.0.push_back(job);
    }

    fn start(&mut self, _busy: bool) -> Vec<J> {
        self.0.drain(..).collect()
    }
}

/// Wakes an idle `Feed::pull` when work or a flush arrives.
#[derive(Clone, Default)]
pub(super) struct Wake(Arc<(Mutex<bool>, Condvar)>);

impl Wake {
    /// Signals `Feed::pull` to wake up and check queues.
    pub fn notify(&self) {
        let mut pending = self.0.0.lock().unwrap_or_else(|e| e.into_inner());
        *pending = true;
        self.0.1.notify_one();
    }
}

/// Wakes a model's loop through its seat, else its feed.
#[derive(Clone)]
pub(super) enum Waker {
    Seat(Asker),
    Feed(Wake),
}

impl Waker {
    /// Work or a flush is waiting for the loop.
    pub fn asked(&self) {
        match self {
            Self::Seat(asker) => asker.asked(),
            Self::Feed(wake) => wake.notify(),
        }
    }
}

/// A job queue read through an intake policy.
pub(crate) struct Feed<J> {
    jobs: mpsc::Receiver<J>,
    intake: Box<dyn Intake<J>>,
    wake: Option<Wake>,
}

impl<J> Feed<J> {
    pub fn new(jobs: mpsc::Receiver<J>, intake: Box<dyn Intake<J>>) -> Self {
        Self {
            jobs,
            intake,
            wake: None,
        }
    }

    pub(super) fn with_wake(
        jobs: mpsc::Receiver<J>,
        intake: Box<dyn Intake<J>>,
        wake: Wake,
    ) -> Self {
        Self {
            jobs,
            intake,
            wake: Some(wake),
        }
    }

    /// Jobs to start now. Never waits.
    pub fn ready(&mut self, busy: bool) -> Vec<J> {
        for job in self.jobs.try_iter() {
            self.intake.arrived(job);
        }
        self.intake.start(busy)
    }

    /// As `ready`, but waits when idle. `None`: the queue closed.
    pub fn pull(&mut self, busy: bool) -> Option<Vec<J>> {
        let jobs = self.ready(busy);
        if busy || !jobs.is_empty() {
            return Some(jobs);
        }
        tessera_engine::trim_heap();
        let Some(wake) = &self.wake else {
            let job = self.jobs.recv().ok()?;
            self.intake.arrived(job);
            return Some(self.ready(false));
        };
        let mut pending = wake.0.0.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match self.jobs.try_recv() {
                Ok(job) => {
                    *pending = false;
                    drop(pending);
                    self.intake.arrived(job);
                    return Some(self.ready(false));
                }
                Err(mpsc::TryRecvError::Disconnected) => return None,
                Err(mpsc::TryRecvError::Empty) => {}
            }
            if *pending {
                *pending = false;
                return Some(Vec::new());
            }
            pending = wake.0.1.wait(pending).unwrap_or_else(|e| e.into_inner());
        }
    }
}
