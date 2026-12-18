//! Unit tests for mapped vs bulk device I/O parity.

use crate::bounded_compact::BoundedState;
use crate::bounded_io::encode_row;
use crate::bounded_kv::{BoundedKvConfig, BoundedKvMode, BoundedKvPlan, GlobalKvLayer, RopeSpec};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_graph::{Pairs, Role};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, U32_FORM};
use tessera_lower::{KeptInfo, Plan, Slot};
use tessera_mem::Buffer;
use tessera_run::{Held, Run};
use tessera_testkit::TestBuf;

pub(super) fn lcg_vec(x: u64, len: usize) -> Vec<f32> {
    let mut noise = tessera_testkit::Noise(x);
    (0..len).map(|_| noise.draw()).collect()
}

pub(super) const CAP: usize = 256;

pub(super) fn rope(width: usize, turned: usize, theta: f32, pairs: Pairs) -> RopeSpec {
    RopeSpec {
        offset: 0,
        width,
        turned,
        theta,
        pairs,
        mrope: None,
    }
}

pub(super) fn small_cfg(mode: BoundedKvMode) -> BoundedKvConfig {
    BoundedKvConfig {
        mode,
        sinks: 64,
        merged: 64,
        window: 64,
        slack: 64,
        ..Default::default()
    }
}

/// Two fresh one-slot states for `plan`.
pub(super) fn states(plan: BoundedKvPlan) -> (BoundedState, BoundedState) {
    (
        BoundedState::new(plan.clone(), 1),
        BoundedState::new(plan, 1),
    )
}

/// Fills slot 0's frame in both states for compaction `round`.
pub(super) fn fill_frame(states: [&mut BoundedState; 2], round: usize) {
    for s in states {
        (s.slots[0].t_frame, s.slots[0].t_true) = (CAP, CAP + round * 64);
    }
}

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
    let bounded = BoundedKvPlan {
        layers,
        total_bias_heads: ropes.len() * heads,
        ..BoundedKvPlan::empty(small_cfg(mode))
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
                TestBuf {
                    downloads: Arc::clone(&dl),
                    uploads: Arc::clone(&ul),
                    ..TestBuf::new(bytes, mapped || slot.is_none())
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
    let rope = rope(8, 4, 1e6, Pairs::Halves);
    let cases: [(BoundedKvMode, &'static dyn Load, usize); 6] = [
        (BoundedKvMode::Streaming, F32_FORM, CAP),
        (BoundedKvMode::Streaming, FP8_FORM, CAP),
        (BoundedKvMode::Merge, F32_FORM, CAP),
        (BoundedKvMode::Merge, BF16_FORM, CAP),
        (BoundedKvMode::Merge, FP8_FORM, CAP),
        (BoundedKvMode::Merge, F32_FORM, 16),
    ];
    for (mode, form, page_rows) in cases {
        let paged = page_rows < CAP;
        let (plan, bplan) = fixture(mode, form, page_rows, 2, 8, &[rope]);
        let ((mut rm, _, _), (mut rb, dl, ul)) = (runner(&plan, true), runner(&plan, false));
        let (mut sm, mut sb) = states(bplan);
        for round in 0..2usize {
            fill_frame([&mut sm, &mut sb], round);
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
