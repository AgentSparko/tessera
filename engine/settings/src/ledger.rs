//! Shared byte ledger for live runners under one settings scope.

use std::fmt;
use std::sync::{Arc, Mutex};

#[derive(Default)]
struct Entries {
    /// Live `(backend, ordinary, attic)` bytes by slot, `None` when released.
    slots: Vec<Option<(&'static str, u64, u64)>>,
    /// Free slot indices for reuse.
    free: Vec<usize>,
}

/// Shared reservation ledger cloned alongside `Settings`.
#[derive(Clone, Default)]
pub struct Ledger(Arc<Mutex<Entries>>);

impl fmt::Debug for Ledger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .slots
            .iter()
            .filter(|s| s.is_some())
            .count();
        f.debug_tuple("Ledger").field(&count).finish()
    }
}

fn intern(backend: &str) -> &'static str {
    match backend {
        "host" => "host",
        "cuda" => "cuda",
        "rocm" => "rocm",
        "metal" => "metal",
        "intel" => "intel",
        _ => "other",
    }
}

fn sum_others(g: &Entries, id: usize, backend: &'static str) -> (u64, u64) {
    let (mut ord, mut attic) = (0u64, 0u64);
    for (i, slot) in g.slots.iter().enumerate() {
        if i != id
            && let Some((be, o, a)) = *slot
            && be == backend
        {
            ord = ord.saturating_add(o);
            attic = attic.saturating_add(a);
        }
    }
    (ord, attic)
}

impl Ledger {
    /// Claims a slot on `backend` in this ledger.
    pub fn claim(&self, backend: &str) -> Lease {
        let backend = intern(backend);
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let id = match g.free.pop() {
            Some(at) => {
                g.slots[at] = Some((backend, 0, 0));
                at
            }
            None => {
                g.slots.push(Some((backend, 0, 0)));
                g.slots.len() - 1
            }
        };
        Lease {
            ledger: Arc::clone(&self.0),
            id,
            backend,
        }
    }
}

/// One live runner's reservation in the byte ledger.
pub struct Lease {
    ledger: Arc<Mutex<Entries>>,
    id: usize,
    backend: &'static str,
}

impl Lease {
    /// Updates this runner's ordinary and carveout reserved bytes.
    pub fn set_net(&self, ord: u64, attic: u64) {
        let mut g = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = g.slots.get_mut(self.id) {
            *slot = Some((self.backend, ord, attic));
        }
    }

    /// Bytes currently reserved by this runner.
    pub fn get(&self) -> u64 {
        let g = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        g.slots
            .get(self.id)
            .and_then(|s| s.map(|(_, o, _)| o))
            .unwrap_or(0)
    }

    /// Atomically checks `budget` and raises this slot to `bytes`.
    pub fn try_reserve(&self, bytes: u64, budget: Option<u64>) -> Result<u64, (u64, u64)> {
        self.try_reserve_floor(bytes, budget, 0, 0)
    }

    /// Atomically checks budget with peer floor and open attic.
    pub fn try_reserve_floor(
        &self,
        bytes: u64,
        budget: Option<u64>,
        floor: u64,
        attic_open: u64,
    ) -> Result<u64, (u64, u64)> {
        let mut g = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        let (o_ord, o_attic) = sum_others(&g, self.id, self.backend);
        let others = o_ord
            .max(floor)
            .saturating_add(o_attic.saturating_sub(attic_open));
        if let Some(limit) = budget {
            let planned = bytes.saturating_add(others);
            if planned > limit {
                return Err((planned, limit));
            }
        }
        let slot = &mut g.slots[self.id];
        let (prev_ord, prev_attic) = slot.map_or((0, 0), |(_, o, a)| (o, a));
        let need_ord = bytes.saturating_sub(prev_attic);
        *slot = Some((self.backend, prev_ord.max(need_ord), prev_attic));
        Ok(prev_ord)
    }

    /// Peer ordinary and carveout bytes on this backend.
    pub fn others_pair(&self) -> (u64, u64) {
        let g = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        sum_others(&g, self.id, self.backend)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut g = self.ledger.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(slot) = g.slots.get_mut(self.id) {
            *slot = None;
            g.free.push(self.id);
        }
    }
}
