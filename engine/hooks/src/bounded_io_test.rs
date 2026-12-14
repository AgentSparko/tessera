//! Unit tests for mapped vs bulk device I/O parity.

use crate::bounded_compact::BoundedState;
use crate::bounded_io::{KvFmt, encode_row};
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

pub(super) struct CountBuf {
    pub(super) bytes: Vec<u8>,
    pub(super) mapped: bool,
    pub(super) dl: Arc<AtomicUsize>,
    pub(super) ul: Arc<AtomicUsize>,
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

#[test]
fn bulk_io_parity() {
    let mk_slot = |b, len, form| {
        let mut s = Slot::floats(b, len);
        s.form = form;
        s
    };
    let (c_max, width) = (256usize, 16usize);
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
        let (paged, pages) = (page_rows < c_max, c_max.div_ceil(page_rows));
        let info = KeptInfo {
            slots: 1,
            context: c_max as u32,
            width: width as u32,
            interleaved: false,
            page_rows: page_rows as u32,
            sparse: false,
        };
        let (elems, bytes) = (c_max * width, form.bytes(c_max * width));
        let mut plan = Plan {
            buffers: vec![bytes, bytes],
            zones: vec![0, 0],
            kept: vec![(0, mk_slot(0, elems, form)), (1, mk_slot(1, elems, form))],
            kept_info: vec![info, info],
            table: paged.then(|| mk_slot(2, pages, U32_FORM)),
            ..Plan::default()
        };
        if paged {
            plan.buffers.push(pages * 4);
            plan.zones.push(0);
        }
        let enc = |seed| {
            let (fl, fmt, rb) = (
                lcg_vec(seed, elems),
                KvFmt::from_name(form.name()).unwrap(),
                form.bytes(width),
            );
            let mut out = vec![0u8; bytes];
            for r in 0..c_max {
                encode_row(
                    &fl[r * width..(r + 1) * width],
                    fmt,
                    &mut out[r * rb..(r + 1) * rb],
                );
            }
            out
        };
        let (init_k, init_v) = (enc(7), enc(13));
        let tbl: Vec<u32> = (0..pages).map(|p| (pages - 1 - p) as u32).collect();
        let build = |mapped: bool| -> (Box<dyn Run>, Arc<AtomicUsize>, Arc<AtomicUsize>) {
            let (dl, ul) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
            let mut r = tessera_run::testing::lockstep(plan.clone(), &tessera_run::testing::host())
                .unwrap();
            *r.held_mut() = Held::default();
            let idx = AtomicUsize::new(0);
            r.held_mut()
                .bind(&plan, |z, n, _| {
                    let bi = idx.fetch_add(1, Ordering::Relaxed);
                    let mut b = vec![0u8; n];
                    if bi == 0 {
                        b.copy_from_slice(&init_k);
                    } else if bi == 1 {
                        b.copy_from_slice(&init_v);
                    } else {
                        for (p, &v) in tbl.iter().enumerate() {
                            b[p * 4..(p + 1) * 4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    Ok(Buffer::new(
                        z,
                        CountBuf {
                            bytes: b,
                            mapped: mapped || bi == 2,
                            dl: Arc::clone(&dl),
                            ul: Arc::clone(&ul),
                        },
                    ))
                })
                .unwrap();
            (r, dl, ul)
        };
        let ((mut rm, _, _), (mut rb, dl, ul)) = (build(true), build(false));
        let mut cfg = BoundedKvConfig::default();
        (cfg.mode, cfg.sinks, cfg.merged, cfg.window, cfg.slack) = (mode, 64, 64, 64, 64);
        let bplan = BoundedKvPlan {
            config: cfg,
            layers: vec![GlobalKvLayer {
                k_kept: 0,
                v_kept: 1,
                kv_heads: 2,
                k_head_dim: 8,
                v_head_dim: 8,
                bias_offset: 0,
                rope: Some(rope),
                readers: 1,
            }],
            total_bias_heads: 2,
            qsa_bypassed: 0,
            uses_mrope: false,
        };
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
            for ki in 0..2 {
                let s = rm.plan().kept[ki].1;
                assert_eq!(rm.held().bytes(s).unwrap(), rb.held().bytes(s).unwrap());
            }
            assert_eq!(
                sm.feed_port(Role::SlotBias, 1, 1, None)
                    .unwrap()
                    .floats()
                    .unwrap(),
                sb.feed_port(Role::SlotBias, 1, 1, None)
                    .unwrap()
                    .floats()
                    .unwrap(),
            );
        }
    }
}
