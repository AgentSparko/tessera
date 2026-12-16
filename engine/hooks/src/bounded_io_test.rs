//! Unit tests for mapped vs bulk device I/O parity.

use crate::bounded_compact::BoundedState;
use crate::bounded_io::encode_row;
use crate::bounded_kv::{BoundedKvConfig, BoundedKvMode, BoundedKvPlan, GlobalKvLayer, RopeSpec};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_graph::{Pairs, Role};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, U32_FORM};
use tessera_lower::{KeptInfo, Plan, Slot};
use tessera_mem::{Backing, Buffer};
use tessera_run::{Held, Run};

pub(super) fn lcg_vec(mut x: u64, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((x >> 40) as f32) / ((1u64 << 24) as f32)) * 2.0 - 1.0
        })
        .collect()
}

struct CountBuf {
    bytes: Vec<u8>,
    mapped: bool,
    dl: Arc<AtomicUsize>,
    ul: Arc<AtomicUsize>,
}

impl Backing for CountBuf {
    fn bytes(&self) -> usize {
        self.bytes.len()
    }
    fn mapped(&self) -> Option<&[u8]> {
        self.mapped.then_some(&self.bytes)
    }
    fn mapped_mut(&mut self) -> Option<&mut [u8]> {
        self.mapped.then_some(&mut self.bytes)
    }
    fn queue_safe(&self) -> bool {
        true
    }
    fn upload(&mut self, at: usize, src: &[u8]) -> Result<(), tessera_mem::Error> {
        self.ul.fetch_add(1, Ordering::Relaxed);
        self.bytes[at..at + src.len()].copy_from_slice(src);
        Ok(())
    }
    fn download(&self, at: usize, out: &mut [u8]) -> Result<(), tessera_mem::Error> {
        self.dl.fetch_add(1, Ordering::Relaxed);
        out.copy_from_slice(&self.bytes[at..at + out.len()]);
        Ok(())
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub(super) const CAP: usize = 256;

pub(super) fn fixture(
    mode: BoundedKvMode,
    form: &'static dyn Load,
    page_rows: usize,
    heads: usize,
    dim: usize,
    ropes: &[RopeSpec],
) -> (Plan, BoundedKvPlan) {
    let width = heads * dim;
    let elems = CAP * width;
    let n = ropes.len() * 2;
    let info = KeptInfo {
        slots: 1,
        context: CAP as u32,
        width: width as u32,
        interleaved: false,
        page_rows: page_rows as u32,
        sparse: false,
        replicated: false,
    };
    let mut plan = Plan {
        buffers: vec![form.bytes(elems); n],
        zones: vec![0; n],
        kept_info: vec![info; n],
        ..Plan::default()
    };
    for id in 0..n as u32 {
        let mut slot = Slot::floats(id, elems);
        slot.form = form;
        plan.kept.push((id, slot));
    }
    if page_rows < CAP {
        let pages = CAP.div_ceil(page_rows);
        let mut table = Slot::floats(n as u32, pages);
        table.form = U32_FORM;
        plan.table = Some(table);
        plan.buffers.push(pages * 4);
        plan.zones.push(0);
    }
    let mut layers = Vec::with_capacity(ropes.len());
    for (i, &rope) in ropes.iter().enumerate() {
        layers.push(GlobalKvLayer {
            k_kept: (2 * i) as u32,
            v_kept: (2 * i + 1) as u32,
            kv_heads: heads,
            k_head_dim: dim,
            v_head_dim: dim,
            bias_offset: i * heads,
            rope: Some(rope),
            readers: 1,
        });
    }
    let config = BoundedKvConfig {
        mode,
        sinks: 64,
        merged: 64,
        window: 64,
        slack: 64,
        ..Default::default()
    };
    let bounded = BoundedKvPlan {
        config,
        layers,
        total_bias_heads: ropes.len() * heads,
        qsa_bypassed: 0,
        uses_mrope: false,
    };
    (plan, bounded)
}

pub(super) fn runner(
    plan: &Plan,
    mapped: bool,
) -> (Box<dyn Run>, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let (dl, ul) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let mut r =
        tessera_run::testing::lockstep(plan.clone(), &tessera_run::testing::host()).unwrap();
    *r.held_mut() = Held::default();
    let mut kept = plan.kept.iter().enumerate();
    r.held_mut()
        .bind(plan, |z, n, _| {
            let mut bytes = vec![0u8; n];
            let slot = kept.next();
            if let Some((i, (_, s))) = slot {
                let values = lcg_vec(100 + i as u64 * 17, CAP * plan.kept_info[i].width as usize);
                encode_row(&values, s.form.dtype(), &mut bytes);
            } else {
                let pages = n / 4;
                for (p, row) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    *row = ((pages - 1 - p) as u32).to_le_bytes();
                }
            }
            Ok(Buffer::new(
                z,
                CountBuf {
                    bytes,
                    mapped: mapped || slot.is_none(),
                    dl: Arc::clone(&dl),
                    ul: Arc::clone(&ul),
                },
            ))
        })
        .unwrap();
    (r, dl, ul)
}

pub(super) fn same(a: &dyn Run, b: &dyn Run, sa: &BoundedState, sb: &BoundedState) {
    for &(_, slot) in &a.plan().kept {
        assert_eq!(a.held().bytes(slot).unwrap(), b.held().bytes(slot).unwrap());
    }
    let bias = |s: &BoundedState| s.feed_port(Role::SlotBias, 1, 1, None).unwrap();
    assert_eq!(bias(sa).floats().unwrap(), bias(sb).floats().unwrap());
}

#[test]
fn bulk_io_parity() {
    let c_max = CAP;
    let rope = RopeSpec {
        offset: 0,
        width: 8,
        turned: 4,
        theta: 1e6,
        pairs: Pairs::Halves,
        mrope: None,
    };
    let cases: [(BoundedKvMode, &'static dyn Load, usize); 6] = [
        (BoundedKvMode::Streaming, F32_FORM, c_max),
        (BoundedKvMode::Streaming, FP8_FORM, c_max),
        (BoundedKvMode::Merge, F32_FORM, c_max),
        (BoundedKvMode::Merge, BF16_FORM, c_max),
        (BoundedKvMode::Merge, FP8_FORM, c_max),
        (BoundedKvMode::Merge, F32_FORM, 16),
    ];
    for (mode, form, page_rows) in cases {
        let paged = page_rows < c_max;
        let (plan, bplan) = fixture(mode, form, page_rows, 2, 8, &[rope]);
        let ((mut rm, _, _), (mut rb, dl, ul)) = (runner(&plan, true), runner(&plan, false));
        let (mut sm, mut sb) = (
            BoundedState::new(bplan.clone(), 1),
            BoundedState::new(bplan, 1),
        );
        for round in 0..2usize {
            for s in [&mut sm, &mut sb] {
                (s.slots[0].t_frame, s.slots[0].t_true) = (c_max, c_max + round * 64);
            }
            dl.store(0, Ordering::Relaxed);
            ul.store(0, Ordering::Relaxed);
            sm.compact_slot(rm.as_mut(), 0).unwrap();
            sb.compact_slot(rb.as_mut(), 0).unwrap();
            let want = if !paged {
                (2, 2)
            } else {
                (2 * if round == 0 { 12 } else { 8 }, 16)
            };
            assert_eq!(
                (dl.load(Ordering::Relaxed), ul.load(Ordering::Relaxed)),
                want
            );
            same(rm.as_ref(), rb.as_ref(), &sm, &sb);
        }
    }
}
