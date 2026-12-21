//! End-to-end `shard_topk` to `dualhead` TP4 lowering and CPU oracle.

use tessera_cuda_head::{
    SCREEN_KERNEL as SK, SEED_KERNEL as SD, merge_global_floor, rescore_needed, seed_floor_exact,
};
use tessera_graph::{
    Bf16, DType::F32, Dim, DimName::Rows, F16, Parts, PathSeg::Field, TensorType as TT,
};
use tessera_lower::{Cluster, Device, Knobs, Pins, Platform, ZoneKind, form::named, lower};
use tessera_mem::{
    form::Form,
    screen::{GROUP, HEAD, Int4Bf16, RECORD, RECORD_BYTES, dot_slack, err_step},
};
use tessera_models_core::dflash_shard::shard;
use tessera_rules as _;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role};

fn better(v: f32, i: u32, bv: &mut f32, bi: &mut u32) {
    if v > f32::NEG_INFINITY && (v > *bv || (v == *bv && i < *bi)) {
        (*bv, *bi) = (v, i);
    }
}

/// Simulates dualhead TP4 screen, seed, rescore, and fold on CPU.
fn sim_dualhead_tp(
    packed: &[u8],
    x: &[f32],
    v: usize,
    k: usize,
    rks: usize,
    gf: bool,
) -> (Vec<Vec<u32>>, Vec<u32>, Vec<usize>) {
    let (per, rows, estep, slack) = (v / rks, x.len() / k, err_step(), dot_slack(k));
    let ms = 1.0f32 / (1u32 << 22) as f32;
    let le16 = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
    let edot = |b: &[u8], xr: &[f32], li: usize| -> f32 {
        (0..k).step_by(4).fold(0.0f32, |a, c| {
            (c..c + 4).rev().fold(a, |a, j| {
                f32::from(Bf16(le16(b, li * k * 2 + j * 2))).mul_add(xr[j], a)
            })
        })
    };

    let mut shs = Vec::with_capacity(rks);
    let mut ups = vec![vec![0.0f32; rows * per]; rks];
    let mut sds = vec![vec![f32::NEG_INFINITY; rows]; rks];
    for rk in 0..rks {
        let sh = Int4Bf16.share(packed, [1, v, k], [rk * per, per]).unwrap();
        let parts = Int4Bf16.split(&sh).unwrap();
        let (bf, recs) = (parts[0].to_vec(), parts[1].to_vec());
        let wmax = f32::from_le_bytes(recs[8..12].try_into().unwrap());
        for r in 0..rows {
            let (xr, mut lv, mut li) = (&x[r * k..(r + 1) * k], f32::NEG_INFINITY, per as u32);
            for i in 0..per {
                let (mut dot, mut rad) = (0.0f32, 0.0f32);
                for rc in 0..k / RECORD {
                    let off = HEAD + (i * (k / RECORD) + rc) * RECORD_BYTES;
                    for g in 0..8 {
                        let sc = f32::from(F16(le16(&recs, off + 128 + g * 2)));
                        let xg = &xr[rc * RECORD + g * GROUP..][..GROUP];
                        let gd: f32 = (0..GROUP)
                            .map(|j| {
                                let b = recs[off + g * 16 + j / 2];
                                (f32::from((b >> (4 * (j % 2))) & 15) - 8.0) * xg[j]
                            })
                            .sum();
                        dot += sc * gd;
                        let e = f32::from(recs[off + 144 + g]) * sc.abs().max(ms) * estep;
                        rad += (e + wmax * slack) * xg.iter().map(|&z| z * z).sum::<f32>().sqrt();
                    }
                }
                ups[rk][r * per + i] = dot + rad;
                better(dot - rad, i as u32, &mut lv, &mut li);
            }
            let z0 = if (li as usize) < per && lv.is_finite() {
                edot(&bf, xr, li as usize)
            } else {
                f32::NEG_INFINITY
            };
            sds[rk][r] = seed_floor_exact(lv, z0);
        }
        shs.push(bf);
    }
    let mut lids = vec![vec![0u32; rows]; rks];
    let mut gids = vec![v as u32; rows];
    let mut resc = vec![0usize; rks];
    for r in 0..rows {
        let row_seeds: Vec<_> = (0..rks).map(|rk| sds[rk][r]).collect();
        let (gfl, xr) = (merge_global_floor(&row_seeds), &x[r * k..(r + 1) * k]);
        let (mut gv, mut gi) = (f32::NEG_INFINITY, v as u32);
        for rk in 0..rks {
            let fl = if gf { gfl } else { sds[rk][r] };
            let (mut bv, mut bi) = (f32::NEG_INFINITY, per as u32);
            for i in 0..per {
                if rescore_needed(ups[rk][r * per + i], fl) {
                    resc[rk] += 1;
                    better(edot(&shs[rk], xr, i), i as u32, &mut bv, &mut bi);
                }
            }
            let gid = if (bi as usize) < per {
                (rk * per) as u32 + bi
            } else {
                v as u32
            };
            lids[rk][r] = gid;
            better(bv, gid, &mut gv, &mut gi);
        }
        gids[r] = gi;
    }
    (lids, gids, resc)
}

#[test]
fn shard_topk_dualhead_tp4() {
    use tessera_graph::{NodeId, Op, Output, Select, Stage as St};
    let (form, v, k, rks) = (named("int4_g32_bf16").unwrap(), 157_184, 4096, 4);
    let head_g = |vv: u64, kk: u64, lim: u64| {
        let m = Model::new(vec![Dim::bounded(Rows, lim)]);
        let [x] = m.entry(
            Forward,
            [Port {
                role: Role::Logits,
                ty: TT::new(vec![Rows.into(), kk.into()], F32),
            }],
        );
        let w = m.weight(
            &[Field("head".into())],
            TT::new(vec![vv.into(), kk.into()], F32),
        );
        m.finish([(Role::Tokens, &x.matmul(&Linear::of(w)).top_k(1u64))])
    };
    let (g, per, pins) = (head_g(v as u64, k as u64, 64), v / rks, Pins::all(form));
    assert!(pins.shares(&g)(0, &[v, k], 0, per) && !pins.shares(&g)(0, &[v, k], 1, k / 4));
    let sh = shard(&g, &Parts::even(rks), &pins.shares(&g)).unwrap();
    let ok = |_: u32, _: &[usize], _: usize, _: usize| true;
    let g_hi = shard(&head_g(16_777_224, 256, 64), &Parts::even(rks), &ok)
        .unwrap()
        .graph;
    let mut lk = sh.graph.clone();
    let av_i = lk
        .nodes
        .iter()
        .rposition(|n| matches!(n.op, Op::Select(Select::TopK { .. })))
        .unwrap();
    lk.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: lk.nodes[av_i].args[0],
    });
    let dev = Device::default()
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .pinned(pins)
        .favoring("cuda_screened_head")
        .zoned(Cluster::mesh(rks, ZoneKind::Gpu))
        .ranked(vec![0, 1, 2, 3]);
    let (mut kn, mut dgf) = (Knobs::default(), dev.clone());
    kn.parse("dualhead:global_floor=1").unwrap();
    dgf.set_knobs(&kn);
    let ks = |gr, d: &Device, r| {
        let p = lower(gr, 0, &[(Rows, 4)], &d.clone().as_rank(r as u32)).unwrap();
        let n: Vec<_> = p.steps.iter().map(|s| s.kernel.name()).collect();
        (p, n)
    };
    let (rs, fd, ag) = ("cuda_dh_rescore", "cuda_dh_fold", "all_gather");
    for r in 0..rks {
        assert!(!ks(&lk, &dgf, r).1.contains(&SK) && !ks(&g_hi, &dev, r).1.contains(&SK));
        let ((pl, kl), (_, kg)) = (ks(&sh.graph, &dev, r), ks(&sh.graph, &dgf, r));
        assert!(kl == [SK, SD, rs, fd, ag, fd] && kg == [SK, SD, ag, rs, fd, ag, fd]);
        assert_eq!(pl.weights.len(), 2);
        let want = (0, r * per, per, v, k);
        for l in &pl.weights {
            let s = l.share.unwrap();
            assert_eq!((s.axis, s.first, s.count, s.whole, s.inner), want);
        }
    }
    let (sv, sk, sper) = (8192usize, 256usize, 2048usize);
    let (mut w_ce, mut x_ce) = (vec![0.0f32; sv * sk], vec![0.0f32; sk]);
    (w_ce[0], x_ce[0]) = (8.0, 1.0);
    let p_ce = Int4Bf16.pack(&w_ce);
    let (loc_ce, glob_l, _) = sim_dualhead_tp(&p_ce, &x_ce, sv, sk, rks, false);
    let (loc_g, glob_g, res_g) = sim_dualhead_tp(&p_ce, &x_ce, sv, sk, rks, true);
    let exp: Vec<_> = (0..rks).map(|r| vec![(r * sper) as u32]).collect();
    let v32 = sv as u32;
    assert!(loc_ce == exp && loc_g == vec![vec![0], vec![v32], vec![v32], vec![v32]]);
    assert_eq!(
        (glob_l, glob_g, &res_g[1..]),
        (vec![0], vec![0], &[0, 0, 0][..])
    );
    let mut rng = Noise(19);
    let mut w_mr: Vec<f32> = (0..sv * sk)
        .map(|_| (rng.draw() * 64.0).round() / 256.0)
        .collect();
    for (r, c, v) in [
        (0, 0, 6.0),
        (sper + 17, 1, 6.25),
        (3 * sper + 5, 1, 6.25),
        (2 * sper + 9, 2, 5.5),
    ] {
        w_mr[r * sk..(r + 1) * sk].fill(0.0);
        w_mr[r * sk + c] = v;
    }
    let mut x_mr = vec![0.0f32; 4 * sk];
    (x_mr[0], x_mr[sk + 1], x_mr[2 * sk + 2]) = (1.0, 1.0, 1.0);
    (0..sk).for_each(|c| x_mr[3 * sk + c] = (rng.draw() * 4.0).round() / 16.0);
    let p_mr = Int4Bf16.pack(&w_mr);
    let (loc_mr, gl_mr, _) = sim_dualhead_tp(&p_mr, &x_mr, sv, sk, rks, false);
    let (_, gg_mr, _) = sim_dualhead_tp(&p_mr, &x_mr, sv, sk, rks, true);
    for row in 0..4 {
        let (mut gv, mut gi) = (f32::NEG_INFINITY, sv as u32);
        for (rk, loc_rk) in loc_mr.iter().enumerate() {
            let (mut lv, mut li) = (f32::NEG_INFINITY, sv as u32);
            for i in 0..sper {
                let gid = (rk * sper + i) as u32;
                let mut d = 0.0f32;
                for c in (0..sk).step_by(4) {
                    for j in (c..c + 4).rev() {
                        d = f32::from(Bf16::from(w_mr[gid as usize * sk + j]))
                            .mul_add(x_mr[row * sk + j], d);
                    }
                }
                better(d, gid, &mut lv, &mut li);
            }
            assert_eq!(loc_rk[row], li);
            better(lv, li, &mut gv, &mut gi);
        }
        assert_eq!((gl_mr[row], gg_mr[row]), (gi, gi));
    }
    assert_eq!(
        (gl_mr[1], gg_mr[1]),
        ((sper + 17) as u32, (sper + 17) as u32)
    );
    let mut x_nf = vec![0.0f32; sk];
    x_nf[0] = f32::NAN;
    let (_, gg_nf, res_nf) = sim_dualhead_tp(&p_ce, &x_nf, sv, sk, rks, true);
    assert!(gg_nf == [sv as u32] && res_nf.iter().all(|&c| c == sper));
    // Rank-0 -inf dots pick rank 1's first id.
    let (mut w_inf, mut x_inf) = (vec![0.0f32; sv * sk], vec![0.0f32; sk]);
    (0..sper).for_each(|r| w_inf[r * sk] = -2.0);
    (sper..sv).for_each(|r| w_inf[r * sk + 1] = -1.0);
    (x_inf[0], x_inf[1]) = (f32::MAX, 1.0);
    let p_inf = Int4Bf16.pack(&w_inf);
    let (loc_il, glob_il, _) = sim_dualhead_tp(&p_inf, &x_inf, sv, sk, rks, false);
    assert!(
        loc_il[0] == [sv as u32]
            && glob_il == [sper as u32]
            && sim_dualhead_tp(&p_inf, &x_inf, sv, sk, rks, true).1 == [sper as u32]
    );
    // Unfused Loopback TP4 on canonical masked vs unmasked counterexample.
    let sm = shard(&head_g(16, 4, 8), &Parts::even(rks), &ok)
        .unwrap()
        .graph;
    let mut su = sm.clone();
    let ai = su
        .nodes
        .iter()
        .position(|n| matches!(&n.op, Op::Row(r) if r.0 == [St::Add]))
        .unwrap();
    let raw = su.nodes[ai].args[0];
    for n in &mut su.nodes[ai + 1..] {
        n.args
            .iter_mut()
            .filter(|a| **a == NodeId(ai as u32))
            .for_each(|a| *a = raw);
    }
    let hd = Device::guess(&tessera_run::testing::host())
        .zoned(Cluster::mesh(rks, ZoneKind::Cpu))
        .ranked(vec![0, 1, 2, 3]);
    let mut wm = vec![0.0f32; 64];
    (0..4).for_each(|i| wm[i * 4] = -2.0);
    (4..16).for_each(|i| wm[i * 4 + 1] = -1.0);
    let (wt, xt) = (
        tessera_mem::Tensor::f32(vec![16, 4], wm),
        tessera_mem::Tensor::f32(vec![1, 4], vec![f32::MAX, 1., 0., 0.]),
    );
    let exec = |gr| {
        let ps: Vec<_> = (0..rks)
            .map(|r| lower(gr, 0, &[(Rows, 1)], &hd.clone().as_rank(r as u32)).unwrap())
            .collect();
        let mut lb = tessera_run::Loopback::open(&ps, &Default::default()).unwrap();
        lb.load(0, wt.view()).unwrap();
        lb.run(&[xt.view()]).unwrap()[0].indices().unwrap().to_vec()
    };
    assert_eq!((exec(&su), exec(&sm)), (vec![16], vec![4]));
}
