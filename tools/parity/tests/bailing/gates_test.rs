//! Downstream parity for Bailing factored gates, rotation, and TP=4.

use std::collections::HashMap;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Graph, Op, Parts, PathSeg, Placement, Stage, shard_mode, verify};
use tessera_interp::{Store, Tensor as T, run, run_kept, run_ranks};
use tessera_lower::{Cluster, Device, Platform, ZoneKind, lower};
use tessera_models::bailing::{
    Config, DenseBitPlan, FactoredF, FactoredG, Moe, RotatedMoe, mxint8_padded_bytes, program,
    program_with, stepper, stepper_with,
};
use tessera_models::shared::{PreRotated, ROTATION, Rotated, Stack};
use tessera_rules as _;
use tessera_testkit::{Noise, max_abs_diff, weights};
use tessera_trace::Linear;

fn rect_config() -> Config {
    let mut cfg = Config::small();
    // hidden=128, kv_heads=4, head_dim=64 -> v_dim=256 (rectangular).
    cfg.base.stack = Stack::sized([64, 128, 4, 4, 64, 128], 4, 16);
    cfg.base.dense_ffn = 128;
    cfg.base.nope = 32;
    cfg.base.rope = 32;
    cfg
}

fn u32t(shape: &[usize], data: &[u32]) -> T {
    T::u32(shape.to_vec(), data.to_vec())
}

fn logits(out: &[T], rows: usize) -> &[f32] {
    out.iter()
        .find(|t| t.shape == [rows, 64])
        .expect("logits tensor")
        .floats()
        .unwrap()
}

fn fwht(v: &mut [f32]) {
    let scale = (ROTATION as f32).sqrt().recip();
    for block in v.as_chunks_mut::<{ ROTATION as usize }>().0 {
        for k in 0..7 {
            let half = 1 << k;
            for pair in block.chunks_exact_mut(2 * half) {
                for j in 0..half {
                    let (a, b) = (pair[j], pair[j + half]);
                    pair[j] = a + b;
                    pair[j + half] = a - b;
                }
            }
        }
        block.iter_mut().for_each(|x| *x *= scale);
    }
}

fn conjugate_hadamard(t: &T) -> T {
    let (rows, cols) = (t.shape[0], t.shape[1]);
    let mut out = t.floats().unwrap().to_vec();
    out.chunks_exact_mut(cols).for_each(fwht);
    let mut col = vec![0.0; rows];
    for j in 0..cols {
        for i in 0..rows {
            col[i] = out[i * cols + j];
        }
        fwht(&mut col);
        for i in 0..rows {
            out[i * cols + j] = col[i];
        }
    }
    T::f32(t.shape.clone(), out)
}

fn conjugate_3d(t: &T) -> T {
    let (e, rows, cols) = (t.shape[0], t.shape[1], t.shape[2]);
    let stride = rows * cols;
    let src = t.floats().unwrap();
    let mut out = Vec::with_capacity(src.len());
    for s in 0..e {
        let slice = T::f32(vec![rows, cols], src[s * stride..(s + 1) * stride].to_vec());
        out.extend_from_slice(conjugate_hadamard(&slice).floats().unwrap());
    }
    T::f32(t.shape.clone(), out)
}

fn matmul_2d(b: &T, a: &T) -> T {
    let (out_dim, rank, in_dim) = (b.shape[0], b.shape[1], a.shape[1]);
    let (af, bf) = (a.floats().unwrap(), b.floats().unwrap());
    let mut prod = vec![0.0f32; out_dim * in_dim];
    for i in 0..out_dim {
        for r in 0..rank {
            let bv = bf[i * rank + r];
            for j in 0..in_dim {
                prod[i * in_dim + j] += bv * af[r * in_dim + j];
            }
        }
    }
    T::f32(vec![out_dim, in_dim], prod)
}

fn expand_weights(full: &Graph, alt: &Graph, alt_w: &[T]) -> Vec<T> {
    let by_name: HashMap<String, usize> = alt
        .weights
        .iter()
        .enumerate()
        .map(|(i, w)| (PathSeg::dotted(&w.path), i))
        .collect();
    full.weights
        .iter()
        .map(|wt| {
            let name = PathSeg::dotted(&wt.path);
            if let Some(&i) = by_name.get(&name) {
                if by_name.contains_key(&format!("{name}_su")) {
                    return conjugate_3d(&alt_w[i]);
                }
                return alt_w[i].clone();
            }
            if let Some(&i) = by_name.get(&format!("{name}.w")) {
                return conjugate_hadamard(&alt_w[i]);
            }
            if let Some(&ai) = by_name.get(&format!("{name}.a")) {
                return matmul_2d(&alt_w[by_name[&format!("{name}.b")]], &alt_w[ai]);
            }
            let a = conjugate_hadamard(&alt_w[by_name[&format!("{name}.a.w")]]);
            let b = conjugate_hadamard(&alt_w[by_name[&format!("{name}.b.w")]]);
            matmul_2d(&b, &a)
        })
        .collect()
}

fn check_step_seq(step: &Graph, w: &[T], toks: &[u32], want: &[f32], tol: f32) {
    let mut store = Store::default();
    for (p, &tok) in toks.iter().enumerate() {
        let inp = [
            u32t(&[1], &[tok]),
            u32t(&[1], &[p as u32]),
            u32t(&[1], &[0]),
        ];
        let out = run_kept(step, w, &mut store, 0, &inp).unwrap();
        let l = out.iter().find(|x| x.shape == [1, 64]).unwrap();
        assert_eq!(l.dtype(), DType::F32);
        let d = max_abs_diff(l.floats().unwrap(), &want[p * 64..][..64]);
        assert!(d < tol, "step pos {p}: max_abs_diff={d}");
    }
}

fn graph_stages(g: &Graph) -> Vec<Stage> {
    g.nodes
        .iter()
        .flat_map(|n| match &n.op {
            Op::Row(r) => r.0.as_slice(),
            _ => &[],
        })
        .cloned()
        .collect()
}

fn comm_stages(g: &Graph) -> Vec<Stage> {
    graph_stages(g)
        .into_iter()
        .filter(|s| {
            matches!(
                s,
                Stage::AllReduce | Stage::AllGather | Stage::ReduceScatter | Stage::GatherRows
            )
        })
        .collect()
}

fn check_factored_rectangular() {
    let base = rect_config();
    let low = base.clone().with_gate_ranks(16, 24);
    let (gf, sf) = (program::<Moe>(&base), stepper::<Moe>(&base));
    let gl = program_with::<Moe, Linear, FactoredF, FactoredG>(&low);
    let sl = stepper_with::<Moe, Linear, FactoredF, FactoredG>(&low);
    for g in [&gf, &sf, &gl, &sl] {
        verify(g).unwrap();
    }
    assert_eq!(sl.kept.len(), sf.kept.len());
    for (a, b) in sl.kept.iter().zip(&sf.kept) {
        assert_eq!((&a.shape, a.dtype), (&b.shape, b.dtype));
    }
    let wl = weights(&gl, &mut Noise(41));
    let wf = expand_weights(&gf, &gl, &wl);
    let (s0, s1) = ([2u32, 11, 7, 19, 3, 25], [5u32, 13, 9, 1, 17, 31]);
    let pos: Vec<u32> = (0..6).chain(0..6).collect();
    let fwd_in = [u32t(&[2, 6], &[s0, s1].concat()), u32t(&[2, 6], &pos)];
    let of = run(&gf, &wf, 0, &fwd_in).unwrap();
    let ol = run(&gl, &wl, 0, &fwd_in).unwrap();
    assert_eq!((&ol[0].shape, ol[0].dtype()), (&of[0].shape, DType::F32));
    let fref = of[0].floats().unwrap();
    assert!(max_abs_diff(ol[0].floats().unwrap(), fref) < 1e-4);

    let (mut kf, mut kl) = (Store::default(), Store::default());
    for t in 0..6 {
        let inp = [
            u32t(&[2], &[s0[t], s1[t]]),
            u32t(&[2], &[t as u32; 2]),
            u32t(&[2], &[0, 1]),
        ];
        let yf = run_kept(&sf, &wf, &mut kf, 0, &inp).unwrap();
        let yl = run_kept(&sl, &wl, &mut kl, 0, &inp).unwrap();
        assert_eq!(yl.len(), yf.len());
        for (a, b) in yl.iter().zip(&yf) {
            assert_eq!((&a.shape, a.dtype()), (&b.shape, b.dtype()));
        }
        for k in 0..sf.kept.len() {
            assert_eq!(kl.len(k), kf.len(k));
            let (a, b) = (kl.kept(k).unwrap(), kf.kept(k).unwrap());
            assert_eq!((&a.shape, a.dtype()), (&b.shape, b.dtype()));
            if a.dtype() == DType::F32 {
                assert!(
                    max_abs_diff(a.floats().unwrap(), b.floats().unwrap()) < 1e-4,
                    "step {t} kept[{k}] content mismatch"
                );
            } else {
                assert_eq!(a.bytes(), b.bytes(), "step {t} kept[{k}] bytes mismatch");
            }
        }
        let (lf, ll) = (logits(&yf, 2), logits(&yl, 2));
        assert!(max_abs_diff(ll, lf) < 1e-4);
        assert!(max_abs_diff(&ll[..64], &fref[t * 64..][..64]) < 1e-4);
        assert!(max_abs_diff(&ll[64..], &fref[(6 + t) * 64..][..64]) < 1e-4);
    }
}

fn check_factored_tp4() {
    let base = rect_config();
    let low = base.clone().with_gate_ranks(16, 24);
    let (gf, sf) = (program::<Moe>(&base), stepper::<Moe>(&base));
    let gl = program_with::<Moe, Linear, FactoredF, FactoredG>(&low);
    let sl = stepper_with::<Moe, Linear, FactoredF, FactoredG>(&low);
    let sh = |g: &Graph| {
        shard_mode(g, &Parts::even(4), &|_, _, _, _| true, true)
            .unwrap()
            .graph
    };
    let (spf, ssf, spl, ssl) = (sh(&gf), sh(&sf), sh(&gl), sh(&sl));

    let (mut na, mut nb) = (0usize, 0usize);
    for w in &ssl.weights {
        let d = PathSeg::dotted(&w.path);
        if d.ends_with(".f.a") || d.ends_with(".g.a") {
            assert_eq!(w.ty.placement, Placement::Replicated, "{d}");
            na += 1;
        }
        if d.ends_with(".f.b") || d.ends_with(".g.b") {
            assert!(matches!(w.ty.placement, Placement::Split { .. }), "{d}");
            nb += 1;
        }
    }
    assert!(na > 0 && na == nb);
    assert_eq!(comm_stages(&spl), comm_stages(&spf));
    assert_eq!(comm_stages(&ssl), comm_stages(&ssf));

    let gpu = Platform::preset("cuda", "sm_121").expect("GB10 preset");
    let mesh = Cluster::mesh(4, ZoneKind::Gpu);
    let wired_low = ssl.clone().wired(DType::F32);
    let wired_full = ssf.clone().wired(DType::F32);
    let dims = [(Seqs, 2), (Rows, 4), (Context, 16)];
    let collect_comms = |g: &Graph, rank: u32| {
        let dev = Device::default()
            .on(gpu.clone())
            .zoned(mesh.clone())
            .ranked(vec![0, 1, 2, 3])
            .as_rank(rank);
        let plan = lower(g, 0, &dims, &dev).unwrap();
        assert_eq!((plan.ranks, plan.rank), (4, rank));
        plan.steps
            .iter()
            .filter_map(|s| {
                let c = s.kernel.crossing()?;
                assert!(c.len > 0 && !s.reads.is_empty());
                let reads: Vec<_> = s
                    .reads
                    .iter()
                    .map(|r| (r.len, r.bytes(), r.form.name()))
                    .collect();
                let write = (s.write.len, s.write.bytes(), s.write.form.name());
                Some((
                    s.kernel.name(),
                    c,
                    s.kernel.wire(),
                    s.kernel.sizes(),
                    s.zone,
                    reads,
                    write,
                ))
            })
            .collect::<Vec<_>>()
    };
    let mut low_comms = Vec::new();
    let mut full_comms = Vec::new();
    for rank in 0..4u32 {
        low_comms.push(collect_comms(&wired_low, rank));
        full_comms.push(collect_comms(&wired_full, rank));
    }
    assert!(!low_comms[0].is_empty());
    assert!(low_comms[0].iter().all(|(n, ..)| {
        matches!(
            *n,
            "all_reduce" | "all_gather" | "reduce_scatter" | "gather_rows"
        )
    }));
    assert!(low_comms.iter().all(|p| p == &low_comms[0]));
    assert_eq!(low_comms, full_comms);

    let wl = weights(&gl, &mut Noise(41));
    let wf = expand_weights(&gf, &gl, &wl);
    let toks = [2u32, 11, 7, 19, 3];
    let pos = [0u32, 1, 2, 3, 4];
    let fwd_in = [u32t(&[1, 5], &toks), u32t(&[1, 5], &pos)];
    let ref_out = run(&gf, &wf, 0, &fwd_in).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    let tp_fwd = run_ranks(&spl, &wl, 0, &fwd_in, 4).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    assert!(max_abs_diff(&tp_fwd, &ref_out) < 1e-4);
    let step_in = [u32t(&[5], &toks), u32t(&[5], &pos), u32t(&[5], &[0; 5])];
    let tp_step = run_ranks(&ssl, &wl, 0, &step_in, 4).unwrap();
    assert!(max_abs_diff(logits(&tp_step, 5), &ref_out) < 1e-4);
}

fn check_rotated_hybrid() {
    let base = rect_config();
    let low = base.clone().with_gate_ranks(16, 24);
    let gf = program::<Moe>(&base);
    let wf = weights(&gf, &mut Noise(53));
    let toks = [2u32, 11, 7, 19, 3];
    let pos = [0u32, 1, 2, 3, 4];
    let fwd_in = [u32t(&[1, 5], &toks), u32t(&[1, 5], &pos)];
    let fref = run(&gf, &wf, 0, &fwd_in).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();

    let gr = program_with::<Moe, Rotated, Rotated, Rotated>(&base);
    let gpre = program_with::<Moe, PreRotated, PreRotated, PreRotated>(&base);
    let had_count = |g: &Graph| {
        graph_stages(g)
            .into_iter()
            .filter(|s| matches!(s, Stage::Hadamard { block: ROTATION }))
            .count()
    };
    assert!(had_count(&gpre) < had_count(&gr));

    let idx: HashMap<String, usize> = gf
        .weights
        .iter()
        .enumerate()
        .map(|(i, w)| (PathSeg::dotted(&w.path), i))
        .collect();
    for (gt, st) in [
        (&gr, stepper_with::<Moe, Rotated, Rotated, Rotated>(&base)),
        (
            &gpre,
            stepper_with::<Moe, PreRotated, PreRotated, PreRotated>(&base),
        ),
    ] {
        let wt: Vec<T> = gt
            .weights
            .iter()
            .map(|w| {
                let n = PathSeg::dotted(&w.path);
                if let Some(&i) = idx.get(&n) {
                    wf[i].clone()
                } else if let Some(b) = n.strip_suffix(".w") {
                    conjugate_hadamard(&wf[idx[b]])
                } else {
                    let len = w.ty.shape.0[0].value(&gt.dims, &|_| None).unwrap() as usize;
                    T::f32(vec![len], vec![1.0; len])
                }
            })
            .collect();
        let got = run(gt, &wt, 0, &fwd_in).unwrap()[0]
            .floats()
            .unwrap()
            .to_vec();
        assert!(max_abs_diff(&got, &fref) < 1e-3);
        check_step_seq(&st, &wt, &toks, &fref, 1e-3);
    }

    let gh = program_with::<Moe, PreRotated, FactoredF, FactoredG>(&low);
    let sh = stepper_with::<Moe, PreRotated, FactoredF, FactoredG>(&low);
    let mut wh = weights(&gh, &mut Noise(71));
    for (i, w) in gh.weights.iter().enumerate() {
        let n = PathSeg::dotted(&w.path);
        if n.ends_with(".suh") || n.ends_with(".svh") {
            wh[i] = T::f32(vec![wh[i].shape[0]], vec![1.0; wh[i].shape[0]]);
        }
    }
    let href = run(&gf, &expand_weights(&gf, &gh, &wh), 0, &fwd_in).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    let hgot = run(&gh, &wh, 0, &fwd_in).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    assert!(max_abs_diff(&hgot, &href) < 1e-3);
    check_step_seq(&sh, &wh, &toks, &href, 1e-3);

    let full_rot = base.with_gate_ranks(128, 128);
    let ga = program_with::<RotatedMoe, PreRotated, FactoredF<PreRotated>, FactoredG<PreRotated>>(
        &full_rot,
    );
    let sa = stepper_with::<RotatedMoe, PreRotated, FactoredF<PreRotated>, FactoredG<PreRotated>>(
        &full_rot,
    );
    let mut wa = weights(&ga, &mut Noise(97));
    for (i, w) in ga.weights.iter().enumerate() {
        let n = PathSeg::dotted(&w.path);
        if n.ends_with(".suh")
            || n.ends_with(".svh")
            || n.ends_with(".signs_in")
            || n.ends_with(".signs_out")
            || n.ends_with("_su")
            || n.ends_with("_sv")
        {
            wa[i] = T::f32(wa[i].shape.clone(), vec![1.0; wa[i].len()]);
        }
    }
    let aref = run(&gf, &expand_weights(&gf, &ga, &wa), 0, &fwd_in).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    let agot = run(&ga, &wa, 0, &fwd_in).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    assert!(max_abs_diff(&agot, &aref) < 1e-3);
    check_step_seq(&sa, &wa, &toks, &aref, 1e-3);
}

fn check_dense_bytes() {
    let f = Config::ling32_flash(4, 4096);
    let base = DenseBitPlan::baseline_mxint8();
    assert!(f.try_dense_bytes(0, &base).is_err());
    assert!(f.try_dense_bytes(3, &base).is_err());
    let mut bad = base;
    bad.dense_mlp_bpw = f64::NAN;
    assert!(f.try_dense_bytes(4, &bad).is_err());
    let bad_rank = DenseBitPlan::exlr8_mixed_asvd(0, 256, 0.0);
    assert!(f.try_dense_bytes(4, &bad_rank).is_err());
    let ov_rank = DenseBitPlan::exlr8_mixed_asvd(u64::MAX, 256, 0.0);
    assert!(f.try_dense_bytes(4, &ov_rank).is_err());
    assert_eq!(
        mxint8_padded_bytes(1, 128).unwrap() + mxint8_padded_bytes(64, 1).unwrap(),
        260
    );
    assert!(mxint8_padded_bytes(u64::MAX, 32).is_err());

    let b = f.dense_bytes(4, &base);
    let m = f.dense_bytes(4, &DenseBitPlan::exlr8_mixed());
    let mut p = DenseBitPlan::exlr8_mixed_asvd(256, 256, 0.0);
    p.router_bpw = 3.0;
    p.head_draft_bpw = 1.0;
    let s = f.dense_bytes(4, &p);
    assert!((b.total_gb() - 5.089).abs() < 0.01);
    assert!((b.kda_fg_mb - 1090.0).abs() < 0.5);
    assert!((b.gb10_sol_ms() - 18.64).abs() < 0.05);
    assert!((m.total_gb() - 1.984).abs() < 0.02);
    assert!(m.gb10_sol_ms() < 7.35);
    assert!((s.total_gb() - 1.53).abs() < 0.06);
    assert!(b.total_gb() / s.total_gb() > 3.2);
}

/// Rectangular factored forward and stepper match exact W = B A.
#[test]
fn factored_rectangular_parity() {
    check_factored_rectangular();
}

/// TP=4 shards f.a/g.a replicated, f.b/g.b split, matching 4-rank parity.
#[test]
fn factored_tp4_parity() {
    check_factored_tp4();
}

/// Rotated, PreRotated, hybrid, and RotatedMoe execute with value parity.
#[test]
fn rotated_hybrid_parity() {
    check_rotated_hybrid();
}

/// Checked dense footprint rejects invalid TP and tracks budget savings.
#[test]
fn dense_bytes_checked() {
    check_dense_bytes();
}
