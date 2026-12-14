//! Unit tests for fast merge exactness and parallel compaction parity.

use crate::bounded_compact::{BoundedState, HeadPool, dot_f32, merge_head_loaded};
use crate::bounded_io::{KvFmt, encode_row};
use crate::bounded_io_test::{CountBuf, lcg_vec};
use crate::bounded_kv::{BoundedKvConfig, BoundedKvMode, BoundedKvPlan, GlobalKvLayer, RopeSpec};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_graph::{Pairs, Role};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load};
use tessera_lower::{KeptInfo, Plan, Slot};
use tessera_mem::Buffer;
use tessera_run::{Held, Run};
use tessera_testkit::max_abs_diff;

#[test]
fn merge_head_exact() {
    let (m_sz, h, d) = (128usize, 64usize, 64usize);
    for (r_nbr, gate) in [(4usize, None), (8usize, Some(0.15f32))] {
        let mut cfg = BoundedKvConfig::default();
        (
            cfg.sinks,
            cfg.merged,
            cfg.window,
            cfg.slack,
            cfg.r_nbr,
            cfg.weight_penalty,
            cfg.cos_norm_gate,
        ) = (64, m_sz, 64, h, r_nbr, 0.05, gate);
        let mut fast = HeadPool::new(m_sz, d, d);
        (fast.keys, fast.vals) = (lcg_vec(1, m_sz * d), lcg_vec(2, m_sz * d));
        fast.pos_true = (0..m_sz).map(|i| (64 + i) as f32).collect();
        let (mut rk, mut rv, mut rw, mut rp) = (
            fast.keys.clone(),
            fast.vals.clone(),
            fast.weight.clone(),
            fast.pos_true.clone(),
        );
        for round in 0..3usize {
            let (bk, bv) = (
                lcg_vec(10 + round as u64 * 2, h * d),
                lcg_vec(11 + round as u64 * 2, h * d),
            );
            let pos0 = 64 + m_sz + round * h;
            fast.keys.truncate(m_sz * d);
            fast.keys.extend_from_slice(&bk);
            fast.vals.truncate(m_sz * d);
            fast.vals.extend_from_slice(&bv);
            merge_head_loaded(&mut fast, pos0, &cfg);
            let mut n = m_sz + h;
            let (mut k, mut v) = ([rk.as_slice(), &bk].concat(), [rv.as_slice(), &bv].concat());
            let (mut w, mut p) = (rw.clone(), rp.clone());
            w.resize(n, 1.0);
            p.extend((0..h).map(|r| (pos0 + r) as f32));
            while n > m_sz {
                let norms: Vec<f32> = (0..n)
                    .map(|i| dot_f32(&k[i * d..(i + 1) * d], &k[i * d..(i + 1) * d]).sqrt())
                    .collect();
                let mut unit = vec![0.0f32; n * d];
                for i in 0..n {
                    let inv = if norms[i] > 1e-12 {
                        norms[i].recip()
                    } else {
                        0.0
                    };
                    for t in 0..d {
                        unit[i * d + t] = k[i * d + t] * inv;
                    }
                }
                let mut cands = Vec::new();
                for i in 0..n {
                    for j in (i + 1)..(i + 1 + r_nbr).min(n) {
                        let cos = dot_f32(&unit[i * d..(i + 1) * d], &unit[j * d..(j + 1) * d]);
                        let sc = cos - cfg.weight_penalty * (w[i] + w[j]).ln();
                        cands.push((sc, cos, i as u32, j as u32));
                    }
                }
                cands.sort_unstable_by(|a, b| {
                    b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)).then(a.3.cmp(&b.3))
                });
                let (mut used, mut rem, need, mut merged) =
                    (vec![false; n], vec![false; n], n - m_sz, 0);
                for &(_, cos_ij, iu, ju) in &cands {
                    let (i, j) = (iu as usize, ju as usize);
                    if merged == need || used[i] || used[j] {
                        continue;
                    }
                    (used[i], used[j], rem[j], merged) = (true, true, true, merged + 1);
                    let w_sum = w[i] + w[j];
                    let (wi, wj) = (w[i] / w_sum, w[j] / w_sum);
                    for t in 0..d {
                        k[i * d + t] = wi * k[i * d + t] + wj * k[j * d + t];
                        v[i * d + t] = wi * v[i * d + t] + wj * v[j * d + t];
                    }
                    if gate.is_some_and(|gt| cos_ij >= gt) {
                        let cur = dot_f32(&k[i * d..(i + 1) * d], &k[i * d..(i + 1) * d]).sqrt();
                        if cur > 1e-12 {
                            let s = (wi * norms[i] + wj * norms[j]) / cur;
                            k[i * d..(i + 1) * d].iter_mut().for_each(|x| *x *= s);
                        }
                    }
                    (p[i], w[i]) = (wi * p[i] + wj * p[j], w_sum);
                }
                let mut ord: Vec<usize> = (0..n).filter(|&i| !rem[i]).collect();
                ord.sort_unstable_by(|&a, &b| p[a].total_cmp(&p[b]).then(a.cmp(&b)));
                k = ord
                    .iter()
                    .flat_map(|&i| k[i * d..(i + 1) * d].iter().copied())
                    .collect();
                v = ord
                    .iter()
                    .flat_map(|&i| v[i * d..(i + 1) * d].iter().copied())
                    .collect();
                w = ord.iter().map(|&i| w[i]).collect();
                p = ord.iter().map(|&i| p[i]).collect();
                n = ord.len();
            }
            (rk, rv, rw, rp) = (k, v, w, p);
            assert!(max_abs_diff(&fast.keys, &rk) < 1e-5 && max_abs_diff(&fast.vals, &rv) < 1e-5);
            assert_eq!((&fast.weight, &fast.pos_true), (&rw, &rp));
        }
    }
}

#[test]
fn parallel_serial_exact() {
    let (n_layers, kh, hd, c_max) = (4usize, 4usize, 16usize, 256usize);
    let width = kh * hd;
    let mk_rope = |width, turned, theta, pairs| RopeSpec {
        offset: 0,
        width,
        turned,
        theta,
        pairs,
        mrope: None,
    };
    let ropes = [
        mk_rope(16, 8, 1e4, Pairs::Halves),
        mk_rope(8, 4, 1e7, Pairs::Halves),
        mk_rope(16, 4, 1e6, Pairs::Halves),
        mk_rope(16, 8, 5e5, Pairs::Adjacent),
    ];
    type Case = (BoundedKvMode, &'static dyn Load, bool, f32, Option<f32>);
    let cases: [Case; 5] = [
        (BoundedKvMode::Streaming, F32_FORM, true, 0.0, None),
        (BoundedKvMode::Streaming, FP8_FORM, false, 0.0, None),
        (BoundedKvMode::Merge, F32_FORM, true, 0.0, None),
        (BoundedKvMode::Merge, BF16_FORM, false, 0.05, Some(0.2)),
        (BoundedKvMode::Merge, FP8_FORM, false, 0.0, None),
    ];
    for (mode, form, mapped, wp, gate) in cases {
        let (elems, bytes) = (c_max * width, form.bytes(c_max * width));
        let info = KeptInfo {
            slots: 1,
            context: c_max as u32,
            width: width as u32,
            interleaved: false,
            page_rows: c_max as u32,
            sparse: false,
        };
        let mut plan = Plan {
            buffers: vec![bytes; n_layers * 2],
            zones: vec![0; n_layers * 2],
            kept_info: vec![info; n_layers * 2],
            ..Plan::default()
        };
        let mut layers = Vec::with_capacity(n_layers);
        for (li, &rope) in ropes.iter().enumerate() {
            for off in 0..2 {
                let id = (li * 2 + off) as u32;
                let mut s = Slot::floats(id, elems);
                s.form = form;
                plan.kept.push((id, s));
            }
            layers.push(GlobalKvLayer {
                k_kept: (li * 2) as u32,
                v_kept: (li * 2 + 1) as u32,
                kv_heads: kh,
                k_head_dim: hd,
                v_head_dim: hd,
                bias_offset: li * kh,
                rope: Some(rope),
                readers: 1,
            });
        }
        let fmt = KvFmt::from_name(form.name()).unwrap();
        let rb = form.bytes(width);
        let init: Vec<Vec<u8>> = (0..n_layers * 2)
            .map(|bi| {
                let fl = lcg_vec(100 + bi as u64 * 17, elems);
                let mut out = vec![0u8; bytes];
                for r in 0..c_max {
                    encode_row(
                        &fl[r * width..(r + 1) * width],
                        fmt,
                        &mut out[r * rb..(r + 1) * rb],
                    );
                }
                out
            })
            .collect();
        let mk_run = || -> Box<dyn Run> {
            let mut r = tessera_run::testing::lockstep(plan.clone(), &tessera_run::testing::host())
                .unwrap();
            *r.held_mut() = Held::default();
            let idx = AtomicUsize::new(0);
            let zero = Arc::new(AtomicUsize::new(0));
            r.held_mut()
                .bind(&plan, |z, _, _| {
                    let bi = idx.fetch_add(1, Ordering::Relaxed);
                    Ok(Buffer::new(
                        z,
                        CountBuf {
                            bytes: init[bi].clone(),
                            mapped,
                            dl: Arc::clone(&zero),
                            ul: Arc::clone(&zero),
                        },
                    ))
                })
                .unwrap();
            r
        };
        let mut cfg = BoundedKvConfig::default();
        (cfg.mode, cfg.sinks, cfg.merged, cfg.window, cfg.slack) = (mode, 64, 64, 64, 64);
        (cfg.weight_penalty, cfg.cos_norm_gate) = (wp, gate);
        let bplan = BoundedKvPlan {
            config: cfg,
            layers,
            total_bias_heads: n_layers * kh,
            qsa_bypassed: 0,
            uses_mrope: false,
        };
        let (mut r_ser, mut r_par) = (mk_run(), mk_run());
        let (mut s_ser, mut s_par) = (
            BoundedState::new(bplan.clone(), 1),
            BoundedState::new(bplan, 1),
        );
        for round in 0..2usize {
            for s in [&mut s_ser, &mut s_par] {
                (s.slots[0].t_frame, s.slots[0].t_true) = (c_max, c_max + round * 64);
            }
            s_ser.compact_slot_with(r_ser.as_mut(), 0, 1).unwrap();
            s_par
                .compact_slot_with(r_par.as_mut(), 0, usize::MAX)
                .unwrap();
            for &(_, slot) in &plan.kept {
                assert_eq!(
                    r_ser.held().bytes(slot).unwrap(),
                    r_par.held().bytes(slot).unwrap()
                );
            }
            assert_eq!(
                s_ser
                    .feed_port(Role::SlotBias, 1, 1, None)
                    .unwrap()
                    .floats()
                    .unwrap(),
                s_par
                    .feed_port(Role::SlotBias, 1, 1, None)
                    .unwrap()
                    .floats()
                    .unwrap(),
            );
        }
        if mode == BoundedKvMode::Merge && mapped && wp == 0.0 {
            let mut zcfg = cfg;
            zcfg.bias_scale = -0.1;
            assert!(zcfg.validate().is_err());
            zcfg.bias_scale = 0.0;
            assert!(zcfg.validate().is_ok());
            s_ser.plan.config.bias_scale = 0.0;
            s_ser.slots[0].t_frame = c_max;
            s_ser.compact_slot_with(r_ser.as_mut(), 0, 1).unwrap();
            let sb = s_ser.feed_port(Role::SlotBias, 1, 1, None).unwrap();
            assert!(sb.floats().unwrap().iter().all(|&v| v == 0.0));
        }
    }
}
