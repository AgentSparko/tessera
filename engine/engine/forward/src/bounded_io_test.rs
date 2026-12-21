//! Unit tests for mapped vs bulk device I/O parity.

use crate::bounded_compact::BoundedState;
use crate::bounded_io::{encode_row, rotate_k_raw};
use crate::bounded_kv::{BoundedKvConfig, BoundedKvMode, BoundedKvPlan, GlobalKvLayer, RopeSpec};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use tessera_graph::{Pairs, Role};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, U32_FORM};
use tessera_lower::{KeptInfo, Plan, Slot};
use tessera_mem::Buffer;
use tessera_run::testing::{host, lockstep};
use tessera_run::{Base, Error as RunError, Held, KvBulkOp, Platform, Precision, Run};
use tessera_testkit::TestBuf;

pub(super) const CAP: usize = 256;

pub(super) fn lcg_vec(x: u64, len: usize) -> Vec<f32> {
    let mut n = tessera_testkit::Noise(x);
    (0..len).map(|_| n.draw()).collect()
}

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
    let mut c = BoundedKvConfig::default();
    (c.mode, c.sinks, c.merged, c.window, c.slack) = (mode, 64, 64, 64, 64);
    c
}

pub(super) fn states(plan: BoundedKvPlan) -> (BoundedState, BoundedState) {
    let mk = |p| BoundedState::new(p, 1);
    (mk(plan.clone()), mk(plan))
}

pub(super) fn fill_frame(states: [&mut BoundedState; 2], round: usize) {
    for s in states {
        (s.slots[0].t_frame, s.slots[0].t_true) = (CAP, CAP + round * 64);
    }
}

fn kv_layer(i: usize, h: usize, d: usize, r: RopeSpec) -> GlobalKvLayer {
    GlobalKvLayer {
        k_kept: (2 * i) as u32,
        v_kept: (2 * i + 1) as u32,
        kv_heads: h,
        k_head_dim: d,
        v_head_dim: d,
        bias_offset: i * h,
        rope: Some(r),
        readers: 1,
    }
}

pub(super) fn fixture(
    mode: BoundedKvMode,
    form: &'static dyn Load,
    page_rows: usize,
    h: usize,
    d: usize,
    ropes: &[RopeSpec],
) -> (Plan, BoundedKvPlan) {
    let (w, elems, n) = (h * d, CAP * h * d, ropes.len() * 2);
    let mk = |id, f, e| {
        let mut s = Slot::floats(id, e);
        s.form = f;
        s
    };
    let info = KeptInfo {
        slots: 1,
        context: CAP as u32,
        width: w as u32,
        interleaved: false,
        page_rows: page_rows as u32,
        sparse: false,
        replicated: false,
    };
    let (mut plan, mut bplan) = (Plan::default(), BoundedKvPlan::empty(small_cfg(mode)));
    (plan.buffers, plan.zones, plan.kept_info) =
        (vec![form.bytes(elems); n], vec![0; n], vec![info; n]);
    plan.kept = (0..n as u32).map(|i| (i, mk(i, form, elems))).collect();
    if page_rows < CAP {
        let pages = CAP.div_ceil(page_rows);
        plan.table = Some(mk(n as u32, U32_FORM, pages));
        plan.buffers.push(pages * 4);
        plan.zones.push(0);
    }
    bplan.layers = (0..n / 2).map(|i| kv_layer(i, h, d, ropes[i])).collect();
    bplan.total_bias_heads = ropes.len() * h;
    (plan, bplan)
}

pub(super) fn runner(
    plan: &Plan,
    mapped: bool,
) -> (Box<dyn Run>, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let (dl, ul) = (Arc::default(), Arc::default());
    let mut r = lockstep(plan.clone(), &host()).unwrap();
    *r.held_mut() = Held::default();
    let mut kept = plan.kept.iter().enumerate();
    let bind = |z, n, _| {
        let (mut bytes, slot) = (vec![0u8; n], kept.next());
        if let Some((i, (_, s))) = slot {
            let v = lcg_vec(100 + i as u64 * 17, CAP * plan.kept_info[i].width as usize);
            encode_row(&v, s.form.dtype(), &mut bytes);
        } else if plan.table.is_some() {
            for (p, row) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *row = ((n / 4 - 1 - p) as u32).to_le_bytes();
            }
        }
        let mut buf = TestBuf::new(bytes, mapped || slot.is_none());
        (buf.downloads, buf.uploads) = (Arc::clone(&dl), Arc::clone(&ul));
        Ok(Buffer::new(z, buf))
    };
    r.held_mut().bind(plan, bind).unwrap();
    (r, dl, ul)
}

pub(super) fn same(a: &dyn Run, b: &dyn Run, sa: &BoundedState, sb: &BoundedState) {
    for &(_, slot) in &a.plan().kept {
        assert_eq!(a.held().bytes(slot).unwrap(), b.held().bytes(slot).unwrap());
    }
    if sa.plan.config.uses_slot_bias() {
        let bias = |s: &BoundedState| s.feed_port(Role::SlotBias, 1, 1, None).unwrap();
        assert_eq!(bias(sa).floats().unwrap(), bias(sb).floats().unwrap());
    } else {
        assert!(sa.feed_port(Role::SlotBias, 1, 1, None).is_err());
        assert!(sb.feed_port(Role::SlotBias, 1, 1, None).is_err());
    }
}

struct BulkRunner(Box<dyn Run>, bool, [usize; 3]);

macro_rules! fwd {
    ($($n:ident(&self) -> $r:ty;)* ; $($m:ident(&mut self $(, $a:ident: $t:ty)*) -> $mr:ty;)*) => {
        $(fn $n(&self) -> $r { self.0.$n() })*
        $(fn $m(&mut self $(, $a: $t)*) -> $mr { self.0.$m($($a),*) })*
    };
}

impl Run for BulkRunner {
    fwd! {
        base(&self) -> &Base; device(&self) -> String; platform(&self) -> Platform; precision(&self) -> Precision; ;
        base_mut(&mut self) -> &mut Base; replan(&mut self, p: &Plan) -> Result<(), RunError>;
        submit(&mut self, s: std::ops::Range<usize>) -> Result<(), RunError>; repeat(&mut self, s: usize, t: usize) -> Result<f64, RunError>;
    }
    fn validate_plan(&self, p: &Plan) -> Result<(), RunError> {
        self.0.validate_plan(p)
    }
    fn kv_bulk(&mut self, op: KvBulkOp<'_, '_>) -> Result<bool, RunError> {
        if !self.1 {
            return Ok(false);
        }
        match op {
            KvBulkOp::ProbeShift => {}
            KvBulkOp::Download(spans) => {
                for (s, off, d) in spans {
                    self.2[1] += d.len();
                    self.0.held().download(*s, *off, d)?;
                }
            }
            KvBulkOp::Upload(spans) => {
                for &(s, off, src) in spans {
                    self.2[2] += src.len();
                    self.0.held_mut().upload_at(s, off, src)?;
                }
            }
            KvBulkOp::Shift(ops) => {
                self.2[0] += ops.len();
                for &(slot, dt, [w, h, hd, ro, rw, rt, adj], sc_f, src, dst) in ops {
                    let (rb, held) = (w as usize * dt.bytes(), self.0.held());
                    let mut raw = vec![0u8; src.len() * rb];
                    for (j, &r) in src.iter().enumerate() {
                        held.download(slot, r as usize * rb, &mut raw[j * rb..(j + 1) * rb])?;
                    }
                    if rw > 0 && rt > 0 {
                        let p = [Pairs::Halves, Pairs::Adjacent][(adj != 0) as usize];
                        let mut spec = rope(rw as usize, rt as usize, 1.0, p);
                        spec.offset = ro as usize;
                        let c2 = sc_f.as_chunks::<2>().0;
                        let sc: Vec<_> = c2.iter().map(|&[s, c]| (s, c)).collect();
                        let lay = kv_layer(0, h as usize, hd as usize, spec);
                        rotate_k_raw(&mut raw, w as usize, dt, &lay, &spec, &sc);
                    }
                    let held = self.0.held_mut();
                    for (j, &r) in dst.iter().enumerate() {
                        held.upload_at(slot, r as usize * rb, &raw[j * rb..(j + 1) * rb])?;
                    }
                }
            }
        }
        Ok(true)
    }
}

#[test]
fn bulk_io_parity() {
    use BoundedKvMode::{Merge, Streaming};
    let rp = rope(8, 4, 1e6, Pairs::Halves);
    let cases: [(BoundedKvMode, &'static dyn Load, usize, bool); 10] = [
        (Streaming, F32_FORM, CAP, false),
        (Streaming, FP8_FORM, CAP, false),
        (Merge, F32_FORM, CAP, false),
        (Merge, BF16_FORM, CAP, false),
        (Merge, FP8_FORM, CAP, false),
        (Merge, F32_FORM, 16, false),
        (Streaming, BF16_FORM, CAP, true),
        (Streaming, BF16_FORM, 16, true),
        (Merge, BF16_FORM, CAP, true),
        (Merge, BF16_FORM, 16, true),
    ];
    for (mode, form, page_rows, bulk) in cases {
        let (plan, bplan) = fixture(mode, form, page_rows, 2, 8, &[rp]);
        let ((mut rm, _, _), (inner, dl, ul)) = (runner(&plan, true), runner(&plan, false));
        let (mut rb, (mut sm, mut sb)) = (BulkRunner(inner, bulk, [0; 3]), states(bplan));
        for round in 0..2usize {
            dl.store(0, Relaxed);
            ul.store(0, Relaxed);
            fill_frame([&mut sm, &mut sb], round);
            sm.compact_slot(rm.as_mut(), 0).unwrap();
            sb.compact_slot(&mut rb, 0).unwrap();
            if bulk {
                let want = [[2, 0, 0], [2, [8192, 4096][round], 4096]][(mode == Merge) as usize];
                assert_eq!(std::mem::take(&mut rb.2), want);
            } else {
                let want = [(2, 2), ([24, 16][round], 16)][(page_rows < CAP) as usize];
                assert_eq!((dl.swap(0, Relaxed), ul.swap(0, Relaxed)), want);
            }
            same(rm.as_ref(), &rb, &sm, &sb);
        }
    }
}
