//! Which steps must keep their order, on any lane.

use crate::plan::{Plan, Slot, Step};

/// The lane cross-rank steps run on beside compute.
pub const COMM_LANE: u8 = 1;
/// The lane host copies run on beside compute.
pub const COPY_LANE: u8 = 2;

/// True when `a` and `b` overlap in one buffer.
pub fn overlaps(a: Slot, b: Slot) -> bool {
    if a.buffer != b.buffer {
        return false;
    }
    let a_end = a.offset + a.bytes().max(1);
    let b_end = b.offset + b.bytes().max(1);
    a.offset < b_end && b.offset < a_end
}

fn writes(step: &Step) -> impl Iterator<Item = Slot> + '_ {
    std::iter::once(step.write).chain(step.also.iter().copied())
}

/// Whether `copy` names a weight `other` touches.
fn stages(copy: &Step, other: &Step) -> bool {
    let same = |a: Slot, b: Slot| a.buffer == b.buffer && a.offset == b.offset;
    let touched = || other.reads.iter().copied().chain(writes(other));
    writes(copy).any(|w| touched().any(|t| same(w, t)))
}

/// Whether `later` waits for `earlier`. `turns`: copies wait for sums.
pub fn hazards(earlier: &Step, later: &Step, turns: bool) -> bool {
    if earlier.kernel.crosses() && later.kernel.crosses() {
        return true;
    }
    if earlier.kernel.staged().is_some() {
        return (turns && later.kernel.crosses()) || stages(earlier, later);
    }
    if later.kernel.staged().is_some() {
        return (turns && earlier.kernel.crosses()) || stages(later, earlier);
    }
    let raw = writes(earlier).any(|w| later.reads.iter().any(|&r| overlaps(w, r)));
    let war = earlier
        .reads
        .iter()
        .any(|&r| writes(later).any(|w| overlaps(r, w)));
    let waw = writes(earlier).any(|w1| writes(later).any(|w2| overlaps(w1, w2)));
    raw || war || waw
}

/// The earliest place up to `at` for `step`.
pub fn earliest(steps: &[Step], step: &Step, at: usize, turns: bool) -> usize {
    let mut place = at;
    // Steps on one lane keep their order.
    while place > 0
        && steps[place - 1].lane != step.lane
        && !hazards(&steps[place - 1], step, turns)
    {
        place -= 1;
    }
    place
}

/// Tracks concurrent compute waves and when a barrier is required.
pub struct Waves {
    active: bool,
    kept: Vec<bool>,
    start: usize,
}

impl Waves {
    pub fn new(plan: &Plan, active: bool) -> Self {
        let mut kept = vec![false; if active { plan.buffers.len() } else { 0 }];
        for (_, slot) in &plan.kept {
            if let Some(flag) = kept.get_mut(slot.buffer as usize) {
                *flag = true;
            }
        }
        Self {
            active,
            kept,
            start: 0,
        }
    }

    pub fn active(&self) -> bool {
        self.active
    }

    /// True when `steps[at]` needs a barrier before running.
    pub fn before(&mut self, steps: &[&Step], at: usize, special: bool) -> bool {
        if !self.active || at <= self.start {
            return false;
        }
        let step = steps[at];
        let hit = special
            || (self.start..at).any(|j| {
                let prev = steps[j];
                hazards(prev, step, false)
                    || prev.reads.iter().any(|&a| {
                        self.kept.get(a.buffer as usize).copied().unwrap_or(false)
                            && step.reads.iter().any(|&b| overlaps(a, b))
                    })
            });
        if hit {
            self.start = at;
        }
        hit
    }

    /// Starts a new wave at `next` when active.
    pub fn reset(&mut self, next: usize) -> bool {
        if self.active {
            self.start = next;
        }
        self.active
    }
}

/// Maximum distinct execution lanes tracked per plan.
const MAX_LANES: usize = 4;

/// Event records and waits keeping cross-lane buffer hazards ordered.
#[derive(Debug, Default)]
pub struct LaneSync {
    pub active: bool,
    /// Initial `(lane, event)` forks for unsynced secondary lanes.
    pub forks: Vec<(u8, usize)>,
    /// Event slots `step.lane` must wait on before running.
    pub waits: Vec<Vec<usize>>,
    /// Event slot `step.lane` records after running, if any.
    pub records: Vec<Option<usize>>,
    /// Event slots lane `0` waits on after the final step.
    pub joins: Vec<usize>,
}

impl LaneSync {
    /// Derives minimal cross-lane event records and waits for `steps`.
    pub fn plan<'a>(steps: impl IntoIterator<Item = &'a Step>, turns: bool) -> Self {
        let steps: Vec<&Step> = steps.into_iter().collect();
        let lanes: Vec<u8> = steps.iter().map(|s| s.lane).collect();
        let wait_of = vec![None; steps.len()];
        Self::plan_with(&steps, &lanes, &wait_of, turns)
    }

    /// Derives minimal cross-lane event records and waits from `lanes`.
    pub fn plan_with(
        steps: &[&Step],
        lanes: &[u8],
        wait_of: &[Option<usize>],
        turns: bool,
    ) -> Self {
        if !lanes.iter().any(|&l| l != 0) {
            return Self::default();
        }
        let n = steps.len();
        let mut waits = vec![Vec::new(); n];
        let mut records: Vec<Option<usize>> = vec![None; n];
        // Slots 0..2 are reserved for cross-runner overlap events.
        let mut next_event = 2usize;
        let mut new_event = || {
            next_event += 1;
            next_event - 1
        };
        let mut forks = Vec::new();
        let mut forked = [false; MAX_LANES];
        forked[0] = true;
        let mut last_on: [Option<usize>; MAX_LANES] = [None; MAX_LANES];
        // Latest step on `src` that `dst` ordered after.
        let mut synced = [[None::<usize>; MAX_LANES]; MAX_LANES];
        let mut synced_at = vec![[None::<usize>; MAX_LANES]; n];

        for i in 0..n {
            let dst = lanes[i] as usize;
            assert!(dst < MAX_LANES, "lane {dst} exceeds {MAX_LANES}");
            let mut need = [None::<usize>; MAX_LANES];
            for j in (0..i).rev() {
                let src = lanes[j] as usize;
                if src == dst || need[src].is_some() {
                    continue;
                }
                if synced[dst][src].is_some_and(|s| s >= j) {
                    continue;
                }
                if step_hazards(steps, wait_of, j, i, turns) {
                    need[src] = Some(j);
                }
            }
            for src in 0..MAX_LANES {
                let Some(j) = need[src] else {
                    continue;
                };
                if synced[dst][src].is_some_and(|s| s >= j) {
                    continue;
                }
                let ev = *records[j].get_or_insert_with(&mut new_event);
                waits[i].push(ev);
                if src == 0 || forked[src] {
                    forked[dst] = true;
                }
                synced[dst][src] = Some(j);
                for k in 0..MAX_LANES {
                    if let Some(t) = synced_at[j][k] {
                        synced[dst][k] = Some(synced[dst][k].map_or(t, |cur| cur.max(t)));
                    }
                }
            }
            if !forked[dst] {
                forks.push((dst as u8, new_event()));
                forked[dst] = true;
            }
            synced[dst][dst] = Some(i);
            synced_at[i] = synced[dst];
            last_on[dst] = Some(i);
        }

        let mut joins = Vec::new();
        for lane in 1..MAX_LANES {
            let Some(last) = last_on[lane] else {
                continue;
            };
            if synced[0][lane].is_none_or(|s| s < last) {
                joins.push(*records[last].get_or_insert_with(&mut new_event));
            }
        }
        Self {
            active: true,
            forks,
            waits,
            records,
            joins,
        }
    }

    pub fn has_wait(&self, rel: usize) -> bool {
        self.active && self.waits.get(rel).is_some_and(|w| !w.is_empty())
    }
}

fn step_hazards(
    steps: &[&Step],
    wait_of: &[Option<usize>],
    j: usize,
    i: usize,
    turns: bool,
) -> bool {
    hazards(steps[j], steps[i], turns)
        || wait_of[j].is_some_and(|sj| hazards(steps[sj], steps[i], turns))
        || wait_of[i].is_some_and(|si| hazards(steps[j], steps[si], turns))
        || wait_of[j]
            .zip(wait_of[i])
            .is_some_and(|(sj, si)| hazards(steps[sj], steps[si], turns))
}
