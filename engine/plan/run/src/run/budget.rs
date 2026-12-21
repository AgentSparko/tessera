//! Memory budget, drafter reserve, and ledger methods on `Base`.

use super::Base;
use crate::Error;
use tessera_engine_settings::{Memory, Settings};
use tessera_gpukit::Platform;

/// Budget bytes charged for a `peak` reserve.
pub fn reserve_charge(memory: Memory, peak: u64, leased: u64) -> u64 {
    match memory {
        Memory::Device => peak.saturating_sub(leased.min(peak)),
        _ => peak,
    }
}

impl Base {
    /// Empty, with the plan budget `memory` gives on `platform`.
    pub fn new(memory: Memory, platform: &Platform) -> Self {
        // Discrete GPUs keep a tenth spare.
        let budget = match memory {
            Memory::Off => None,
            Memory::Bytes(bytes) => Some(bytes),
            Memory::Device if platform.memory == 0 => None,
            Memory::Device if platform.integrated => Some(platform.memory),
            Memory::Device => Some(platform.memory - platform.memory / 10),
        };
        Self {
            budget,
            device_memory: memory == Memory::Device,
            ..Self::default()
        }
    }

    /// Empty, sharing `settings.ledger` on `platform`.
    pub fn for_settings(settings: &Settings, platform: &Platform) -> Self {
        let mut base = Self::new(settings.memory, platform);
        base.lease = Some(settings.ledger.claim(&platform.backend));
        base
    }

    /// Peer ordinary and carveout bytes on this backend.
    pub fn other_pair(&self) -> (u64, u64) {
        self.lease.as_ref().map_or((0, 0), |l| l.others_pair())
    }

    /// Bytes currently reserved by this runner in the ledger.
    pub fn reserved_bytes(&self) -> u64 {
        self.lease.as_ref().map_or(0, |l| l.get())
    }

    /// Peer bytes charged against `self.budget`, floored by `reserve_charged`.
    pub fn peer_charge(&self) -> u64 {
        let (ord, attic) = self.other_pair();
        ord.max(self.reserve_charged)
            .saturating_add(attic.saturating_sub(self.attic_open))
    }

    /// Remaining budget after peers and reserved drafter peak.
    pub fn avail_budget(&self) -> Option<u64> {
        self.budget.map(|l| l.saturating_sub(self.peer_charge()))
    }

    /// Over-budget error when `local` plus peers exceeds `self.budget`.
    pub fn over_budget(&self, local: u64) -> Option<Error> {
        let (budget, planned) = (self.budget?, local.saturating_add(self.peer_charge()));
        (planned > budget).then_some(Error::OverBudget { planned, budget })
    }

    /// Atomically checks `self.budget` and reserves `local` bytes.
    pub fn try_reserve(&self, local: u64) -> Result<(), Error> {
        match &self.lease {
            Some(l) => l
                .try_reserve_floor(local, self.budget, self.reserve_charged, self.attic_open)
                .map(|_| ())
                .map_err(|(planned, budget)| Error::OverBudget { planned, budget }),
            None => self.over_budget(local).map_or(Ok(()), Err),
        }
    }

    /// Live bytes held or planned by this runner plus `extra`.
    pub fn live_bytes(&self, extra: u64) -> u64 {
        let held = self.held.total() + self.held.pending_var_bytes() + self.beside + self.stage;
        held.max(self.planned()).saturating_add(extra)
    }

    /// Updates this runner's reservation in the shared backend ledger.
    pub fn sync_ledger(&self, extra: u64) {
        self.sync_ledger_net(extra, 0);
    }

    /// Updates this runner's ordinary-memory reservation net of `attic` bytes.
    pub fn sync_ledger_net(&self, extra: u64, attic: u64) {
        if let Some(lease) = &self.lease {
            let live = self.live_bytes(extra);
            let credit = attic.min(live);
            lease.set_net(live - credit, credit);
        }
    }

    /// Extends a device-derived budget with external carveout bytes.
    pub fn extend_budget(&mut self, extra: u64) {
        self.budget = self.budget.map(|b| b.saturating_add(extra));
    }

    /// Sets device budget and reserve from `s` and `avail`.
    pub fn set_device_reserve(&mut self, s: &Settings, avail: u64) {
        if s.memory == Memory::Device {
            self.extend_budget(avail);
            self.attic_open = self.other_pair().1;
        } else {
            self.attic_open = 0;
        }
        let (m, p) = (s.memory, s.memory_reserve);
        let l = if m == Memory::Device {
            s.memory_reserve_attic.min(p)
        } else {
            0
        };
        self.record_reserve(p, s.memory_held, l, reserve_charge(m, p, l));
    }

    /// Records the reserve's parts without touching the raw budget.
    pub fn record_reserve(&mut self, peak: u64, held: u64, leased: u64, charged: u64) {
        (self.reserve, self.reserve_charged) = (peak, charged);
        (self.reserve_held, self.reserve_attic) = (held.min(peak), leased.min(peak));
    }

    /// Raw memory budget in bytes, if bounded.
    pub fn budget(&self) -> Option<u64> {
        self.budget
    }
}
