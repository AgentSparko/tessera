//! How an idle loop waits for work.

use std::time::{Duration, Instant};

/// The next action of an idle loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    Spin,
    Poll,
    /// Poll, then sleep this long.
    Nap(Duration),
}

/// Paces a loop that looks for work.
pub(crate) trait Pace {
    /// The loop did work.
    fn worked(&mut self);
    /// The loop found none. `pending`: more arrives soon.
    fn idle(&mut self, pending: bool) -> Step;
}

/// Spins, polls at intervals, and naps after a quiet time.
pub(crate) struct Spinning {
    /// Idle turns between polls.
    pub every: u32,
    /// Quiet time before the first nap.
    pub awake: Duration,
    pub nap: Duration,
    spins: u32,
    busy: Instant,
    /// Napping until work or pending work arrives.
    quiet: bool,
}

impl Default for Spinning {
    fn default() -> Self {
        Self {
            every: 4096,
            awake: Duration::from_millis(200),
            nap: Duration::from_micros(200),
            spins: 0,
            busy: Instant::now(),
            quiet: false,
        }
    }
}

/// Paces one wait. The limit runs from the round's start.
pub(crate) struct Waiting {
    /// Idle turns between polls while awake.
    pub every: u32,
    /// Time waited before the first nap.
    pub awake: Duration,
    pub nap: Duration,
    limit: Duration,
    spins: u32,
    since: Instant,
    begun: Option<Instant>,
    quiet: bool,
}

impl Waiting {
    /// A wait that gives a begun round `limit`.
    pub(crate) fn new(limit: Duration) -> Self {
        Self {
            every: 1024,
            awake: Duration::from_millis(200),
            nap: Duration::from_micros(200),
            limit,
            spins: 0,
            since: Instant::now(),
            begun: None,
            quiet: false,
        }
    }

    /// Time spent waiting so far.
    pub(crate) fn elapsed(&self) -> Duration {
        self.since.elapsed()
    }

    /// The next step. None: a begun round is late.
    pub(crate) fn idle(&mut self, begun: impl FnOnce() -> bool) -> Option<Step> {
        self.spins = self.spins.wrapping_add(1);
        if !self.quiet && !self.spins.is_multiple_of(self.every) {
            return Some(Step::Spin);
        }
        if begun() && self.begun.get_or_insert_with(Instant::now).elapsed() > self.limit {
            return None;
        }
        self.quiet = self.since.elapsed() > self.awake;
        match self.quiet {
            true => Some(Step::Nap(self.nap)),
            false => Some(Step::Poll),
        }
    }
}

impl Pace for Spinning {
    fn worked(&mut self) {
        self.busy = Instant::now();
        self.spins = 0;
        self.quiet = false;
    }

    fn idle(&mut self, pending: bool) -> Step {
        self.spins = self.spins.wrapping_add(1);
        if self.quiet {
            if pending {
                self.quiet = false;
                self.busy = Instant::now();
                self.spins = 0;
                return Step::Poll;
            }
            return Step::Nap(self.nap);
        }
        if !self.spins.is_multiple_of(self.every) {
            return Step::Spin;
        }
        if pending {
            self.busy = Instant::now();
        } else if self.busy.elapsed() > self.awake {
            self.quiet = true;
            return Step::Nap(self.nap);
        }
        Step::Poll
    }
}
