//! Unit tests for fast merge exactness and parallel compaction parity.

use crate::bounded_compact::{BoundedState, HeadPool, dot_f32, merge_head_loaded};
use crate::bounded_io_test::{CAP, fixture, lcg_vec, runner, same};
use crate::bounded_kv::{BoundedKvConfig, BoundedKvMode, RopeSpec};
use tessera_graph::{Pairs, Role};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load};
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
    let c_max = CAP;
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
        let (plan, mut bplan) = fixture(mode, form, c_max, 4, 16, &ropes);
        (bplan.config.weight_penalty, bplan.config.cos_norm_gate) = (wp, gate);
        let (mut r_ser, mut r_par) = (runner(&plan, mapped).0, runner(&plan, mapped).0);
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
            same(r_ser.as_ref(), r_par.as_ref(), &s_ser, &s_par);
        }
        if mode == BoundedKvMode::Merge && mapped && wp == 0.0 {
            let mut zcfg = s_ser.plan.config;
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

#[test]
fn nvme_pool_exact() {
    let dir = tessera_testkit::scratch(&format!("bkv_pool_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let ropes = [RopeSpec {
        offset: 0,
        width: 16,
        turned: 8,
        theta: 1e4,
        pairs: Pairs::Halves,
        mrope: None,
    }];
    let (plan, bplan) = fixture(BoundedKvMode::Merge, F32_FORM, CAP, 1, 16, &ropes);
    let (mut r_mem, mut r_nvme) = (runner(&plan, true).0, runner(&plan, true).0);
    let (mut s_mem, mut s_nvme) = (
        BoundedState::new(bplan.clone(), 1),
        BoundedState::new(bplan, 1),
    );
    s_nvme.set_pool_dir(dir.clone()).unwrap();
    for round in 0..3usize {
        for s in [&mut s_mem, &mut s_nvme] {
            (s.slots[0].t_frame, s.slots[0].t_true) = (CAP, CAP + round * 64);
        }
        s_mem.compact_slot_with(r_mem.as_mut(), 0, 1).unwrap();
        s_nvme.compact_slot_with(r_nvme.as_mut(), 0, 1).unwrap();
        same(r_mem.as_ref(), r_nvme.as_ref(), &s_mem, &s_nvme);
    }
    assert!(dir.join("slot_0.pool").exists());
    s_nvme.reset_slot(0);
    assert!(!dir.join("slot_0.pool").exists());
    let _ = std::fs::remove_dir_all(&dir);
}
