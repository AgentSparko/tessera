//! Reference forward pass and test grid packer for DeepSeek-V4.1 vision.

use tessera_engine::ds41::vision::{MERGED, TOKENS, VisionConfig, vision_program};
use tessera_graph::{Graph, PathSeg, verify};
use tessera_interp::{Tensor, run};
use tessera_lower::form::F32_FORM;
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff, weights_with};
use tessera_trace::Linear;

fn ref_mm(x: &[f32], k: usize, w: &[f32], b: Option<&[f32]>) -> Vec<f32> {
    let (m, n) = (x.len() / k, w.len() / k);
    let mut out = Vec::with_capacity(m * n);
    for r in 0..m {
        for c in 0..n {
            let dot: f32 = (0..k).map(|j| x[r * k + j] * w[c * k + j]).sum();
            out.push(dot + b.map_or(0.0, |v| v[c]));
        }
    }
    out
}

fn ref_rms(x: &[f32], d: usize, w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(d) {
        let rs = (row.iter().map(|v| v * v).sum::<f32>() / d as f32 + eps)
            .sqrt()
            .recip();
        out.extend(row.iter().zip(w).map(|(&v, &wv)| v * rs * wv));
    }
    out
}

/// Packs multi-image patch grids into the 5 vision entry tensors.
fn pack_grids(grids: &[(usize, usize)], pdim: usize) -> (usize, usize, [Tensor; 5]) {
    let (mut pat, mut rot, mut bnd) = (Vec::new(), Vec::new(), Vec::new());
    let (mut idx, mut msk) = (Vec::new(), Vec::new());
    let (mut off, mut merged) = (0usize, 0usize);
    for &(vh, vw) in grids {
        let np = vh * vw;
        for r in 0..vh {
            for c in 0..vw {
                let row = off + r * vw + c;
                for k in 0..pdim {
                    pat.push((((row * 7 + k * 3) % 29) as f32 - 14.0) * 0.05);
                }
                rot.extend_from_slice(&[r as u32, c as u32, 0]);
                bnd.extend_from_slice(&[off as u32, (off + np) as u32]);
            }
        }
        let (lh, lw) = (vh.div_ceil(3), vw.div_ceil(3));
        for bh in 0..lh {
            for bw in 0..lw {
                for kk in 0..9 {
                    let (r, q) = (bh * 3 + kk / 3, bw * 3 + kk % 3);
                    let ok = r < vh && q < vw;
                    idx.push(if ok {
                        (off + r * vw + q) as u32
                    } else {
                        off as u32
                    });
                    msk.push(if ok { 1.0f32 } else { 0.0 });
                }
            }
        }
        off += np;
        merged += lh * lw;
    }
    let ins = [
        Tensor::f32(vec![off, pdim], pat),
        Tensor::u32(vec![off, 3], rot),
        Tensor::u32(vec![off, 2], bnd),
        Tensor::u32(vec![merged, 9], idx),
        Tensor::f32(vec![merged, 9, 1], msk),
    ];
    (off, merged, ins)
}

/// Reference f32 ViT + aligner forward on 4x5 grid.
fn ref_vision(c: &VisionConfig, g: &Graph, ws: &[Tensor], pat: &[f32]) -> Vec<f32> {
    let wf = |nm: &str| {
        let i = g
            .weights
            .iter()
            .position(|w| PathSeg::dotted(&w.path) == nm);
        ws[i.unwrap()].floats().unwrap()
    };
    let (vh, vw, np) = (4usize, 5usize, 20usize);
    let (vd, vi, hn) = (c.hidden as usize, c.intermediate as usize, c.heads as usize);
    let (vhd, od, rf) = (
        c.head_dim() as usize,
        c.out_hidden as usize,
        c.head_dim() as usize / 4,
    );
    let mut x = ref_mm(
        pat,
        c.patch_dim() as usize,
        wf("patch_proj"),
        Some(wf("patch_bias")),
    );
    for l in 0..c.depth as usize {
        let p = format!("blocks.{l}");
        let h = ref_rms(&x, vd, wf(&format!("{p}.norm1")), c.eps);
        let qkv = ref_mm(
            &h,
            vd,
            wf(&format!("{p}.wqkv")),
            Some(wf(&format!("{p}.wqkv_bias"))),
        );
        let (mut q, mut k, mut v) = (vec![0.0; np * vd], vec![0.0; np * vd], vec![0.0; np * vd]);
        for i in 0..np {
            let s = &qkv[i * 3 * vd..(i + 1) * 3 * vd];
            q[i * vd..(i + 1) * vd].copy_from_slice(&s[..vd]);
            k[i * vd..(i + 1) * vd].copy_from_slice(&s[vd..2 * vd]);
            v[i * vd..(i + 1) * vd].copy_from_slice(&s[2 * vd..]);
        }
        for buf in [&mut q, &mut k] {
            for i in 0..np {
                let rc = [i / vw, i % vw];
                for hd in 0..hn {
                    let b = (i * hn + hd) * vhd;
                    for j in 0..vhd / 2 {
                        let inv = c
                            .rope_theta
                            .powf(-((2 * (j % rf)) as f32) / (2 * rf) as f32);
                        let (sn, cs) = (rc[usize::from(j >= rf)] as f32 * inv).sin_cos();
                        let (u, w) = (buf[b + j], buf[b + j + vhd / 2]);
                        (buf[b + j], buf[b + j + vhd / 2]) = (u * cs - w * sn, w * cs + u * sn);
                    }
                }
            }
        }
        let sc = (vhd as f32).sqrt().recip();
        let mut o = vec![0.0f32; np * vd];
        for hd in 0..hn {
            for qi in 0..np {
                let qh = &q[(qi * hn + hd) * vhd..][..vhd];
                let mut scores = [0.0f32; 20];
                for ki in 0..np {
                    let kh = &k[(ki * hn + hd) * vhd..][..vhd];
                    scores[ki] = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * sc;
                }
                let mx = scores.into_iter().fold(f32::NEG_INFINITY, f32::max);
                scores.iter_mut().for_each(|s| *s = (*s - mx).exp());
                let inv = scores.iter().sum::<f32>().recip();
                for ki in 0..np {
                    for d in 0..vhd {
                        let at = (qi * hn + hd) * vhd + d;
                        o[at] += scores[ki] * inv * v[(ki * hn + hd) * vhd + d];
                    }
                }
            }
        }
        let ao = ref_mm(
            &o,
            vd,
            wf(&format!("{p}.wo")),
            Some(wf(&format!("{p}.wo_bias"))),
        );
        x.iter_mut().zip(&ao).for_each(|(a, b)| *a += *b);
        let h2 = ref_rms(&x, vd, wf(&format!("{p}.norm2")), c.eps);
        let gu = ref_mm(&h2, vd, wf(&format!("{p}.mlp_w1")), None);
        let sw: Vec<f32> = gu
            .chunks_exact(2 * vi)
            .flat_map(|r| (0..vi).map(|j| (r[j] / (1.0 + (-r[j]).exp())) * r[vi + j]))
            .collect();
        let mo = ref_mm(&sw, vi, wf(&format!("{p}.mlp_w2")), None);
        x.iter_mut().zip(&mo).for_each(|(a, b)| *a += *b);
    }
    let hn_x = ref_rms(&x, vd, wf("norm"), c.eps);
    let mut uf = vec![0.0f32; 4 * vd * 9];
    for t in 0..4 {
        for ch in 0..vd {
            for kk in 0..9 {
                let (r, q) = ((t / 2) * 3 + kk / 3, (t % 2) * 3 + kk % 3);
                if r < vh && q < vw {
                    uf[t * vd * 9 + ch * 9 + kk] = hn_x[(r * vw + q) * vd + ch];
                }
            }
        }
    }
    let mut a1 = ref_mm(&uf, vd * 9, wf("aligner.w1"), Some(wf("aligner.w1_bias")));
    for v in &mut a1 {
        let z = *v * std::f32::consts::FRAC_1_SQRT_2;
        let t = 1.0 / (1.0 + 0.327_591_1 * z.abs());
        let p = ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_7) * t - 0.284_496_74) * t
            + 0.254_829_6)
            * t;
        *v = 0.5 * *v * (1.0 + (1.0 - p * (-z * z).exp()).copysign(z));
    }
    ref_mm(&a1, od, wf("aligner.w2"), Some(wf("aligner.w2_bias")))
}

/// Checks DS4.1 vision graph against reference, interpreter, and device.
pub fn check() {
    let rel = vision_program::<Linear>(&VisionConfig::ds41_flash(1024));
    verify(&rel).unwrap();
    assert_eq!(rel.weights.len(), 263);
    let sh = |nm: &str| -> Vec<u64> {
        let w = rel.weights.iter().find(|w| PathSeg::dotted(&w.path) == nm);
        w.unwrap()
            .ty
            .shape
            .0
            .iter()
            .map(|e| e.value(&rel.dims, &|_| None).unwrap())
            .collect()
    };
    assert_eq!(sh("patch_proj"), [1024, 588]);
    assert_eq!(sh("blocks.0.wqkv"), [3072, 1024]);
    assert_eq!(sh("blocks.31.mlp_w1"), [5632, 1024]);
    assert_eq!(sh("aligner.w1"), [5120, 9216]);

    let cfg = VisionConfig::small();
    let g = vision_program::<Linear>(&cfg);
    verify(&g).unwrap();
    let ws = weights_with(&g, &mut Noise(41), |_| (0.0, 0.25));
    let pdim = cfg.patch_dim() as usize;
    let (toks, merged, ins) = pack_grids(&[(4, 5), (3, 2)], pdim);
    let want = run(&g, &ws, 0, &ins).unwrap()[0].floats().unwrap().to_vec();
    let cut = 4 * cfg.out_hidden as usize;
    let ref_out = ref_vision(&cfg, &g, &ws, &ins[0].floats().unwrap()[..20 * pdim]);
    assert!(max_abs_diff(&want[..cut], &ref_out) < 1e-4);

    // Perturbing image 1 must not alter image 0 outputs.
    let mut alt_pat = ins[0].floats().unwrap().to_vec();
    for v in &mut alt_pat[20 * pdim..] {
        *v = -*v + 3.0;
    }
    let alt_in = [
        Tensor::f32(ins[0].shape.clone(), alt_pat),
        ins[1].clone(),
        ins[2].clone(),
        ins[3].clone(),
        ins[4].clone(),
    ];
    let alt = run(&g, &ws, 0, &alt_in).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    assert_eq!(&alt[..cut], &want[..cut]);
    assert_ne!(&alt[cut..], &want[cut..]);

    for s in runs() {
        let dev = Device::guess(&s).pinned(Pins::all(F32_FORM));
        let sizes = [(TOKENS, toks as u64), (MERGED, merged as u64)];
        let mut r = open(lower(&g, 0, &sizes, &dev).unwrap(), &s).unwrap();
        for (i, t) in ws.iter().enumerate() {
            r.load(i as u32, t.view()).unwrap();
        }
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = r.run(&views).unwrap()[0].floats().unwrap().to_vec();
        let err = max_abs_diff(&got, &want);
        let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
        let (rel, cos) = (err / scale, cosine_f32(&got, &want));
        assert!(
            err < 1e-4 && rel < 1e-4 && cos > 0.99999,
            "vision {:?} err={err} rel={rel} cos={cos}",
            s.backend.name()
        );
    }
}

/// Checks DS4.1 YOCO tail bound and bit-for-bit prefill truncation parity.
pub fn check_yoco() {
    use tessera_engine::ds41::{Config, Moe, stepper};
    use tessera_engine::testing::{collect_ids, open_engine, req, row};
    use tessera_engine::{Batch, Fair, Recipe, Row};
    use tessera_lower::{Wants, lower_upto, yoco_tail};
    use tessera_run_device::testing::host;
    use tessera_testkit::weights;
    use tessera_trace::DimName::{Context, Rows, Seqs};

    let rel = stepper::<Moe>(&Config::ds41_flash(1, 4096));
    assert_eq!(yoco_tail(&rel, 0), 20 * 127 + 1);
    let dev = Device::guess(&host());
    let sz = [(Seqs, 1), (Context, 4096), (Rows, 64)];
    let full = lower_upto(&rel, 0, Wants::NONE, &sz, &[], &dev).unwrap();
    let early = lower_upto(&rel, 0, Wants::EARLY, &sz, &[], &dev).unwrap();
    assert!(
        early.steps.len() * 100 < full.steps.len() * 60,
        "early={} vs full={}",
        early.steps.len(),
        full.steps.len()
    );

    let mut cfg = Config::ds41_small();
    cfg.stack.max_context = 32;
    let g = stepper::<Moe>(&cfg);
    assert_eq!(yoco_tail(&g, 0), 7);
    let ws = weights(&g, &mut Noise(4107));
    let prompt: Vec<u32> = (0..14u32).map(|i| (i * 7 + 3) % 64).collect();
    let rows_all: Vec<Row> = prompt
        .iter()
        .enumerate()
        .map(|(i, &t)| row(0, t, i as u32))
        .collect();

    for settings in runs() {
        let mut e_full = open_engine(&g, &ws, 32, &Recipe::default(), &settings);
        let mut e_yoco = open_engine(&g, &ws, 32, &Recipe::default(), &settings);
        assert_eq!(e_yoco.yoco_tail(), 7);
        e_full.fill(&rows_all[..7]).unwrap();
        let (want_logits, _) = e_full.last_logits(&rows_all[7..]).unwrap();
        e_yoco.fill_early(&rows_all[..7]).unwrap();
        let (got_logits, _) = e_yoco.last_logits(&rows_all[7..]).unwrap();
        let diff = max_abs_diff(&got_logits, &want_logits);
        assert_eq!(diff, 0.0, "yoco diff={diff} on {:?}", settings.backend);

        let next_tok = got_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        for step in 0..4u32 {
            let r = [row(0, (next_tok + step) % 64, 14 + step)];
            let (wl, _) = e_full.last_logits(&r).unwrap();
            let (gl, _) = e_yoco.last_logits(&r).unwrap();
            assert_eq!(max_abs_diff(&gl, &wl), 0.0, "decode step {step}");
        }

        let mut e_ref = open_engine(&g, &ws, 32, &Recipe::default(), &settings);
        let mut e_bat = open_engine(&g, &ws, 32, &Recipe::default(), &settings);
        let run_batch = |eng: &mut tessera_engine::Engine, budget: usize| {
            let mut b = Batch::new(eng, Box::new(Fair));
            b.budget(budget);
            let (tx, rx) = std::sync::mpsc::channel();
            b.submit(req(&prompt, 4), Box::new(move |e| tx.send(e).is_ok()));
            while b.step().unwrap() {}
            collect_ids(&rx.try_iter().collect::<Vec<_>>())
        };
        assert_eq!(run_batch(&mut e_bat, 4), run_batch(&mut e_ref, 32));
    }
}

/// Checks DS4.1 non-BOS router guard forward and TP=4 sharding parity.
pub fn check_bos_guard() {
    use tessera_engine::ds41::{Config, Moe, NonBosGuard, program, rope_tables, stepper};
    use tessera_graph::{DType, Parts, Placement};
    use tessera_graph_passes::{MoeShard, own_rows, shard_with};
    use tessera_interp::run_parts;
    use tessera_lower::{Cluster, ZoneKind};
    use tessera_testkit::weights;

    let g1214 = NonBosGuard::ds41_1214(0);
    let n: usize = g1214.layers.iter().map(|(_, ex)| ex.len()).sum();
    assert_eq!((g1214.layers.len(), n), (19, 22));
    assert!(g1214.experts_at(36).is_empty() && g1214.experts_at(35) == [282, 316, 364]);

    let mut base = Config::ds41_small();
    base.stack.ffn = 1024;
    let mut gcfg = base.clone();
    gcfg.non_bos_guard = Some(NonBosGuard {
        bos_token: 0,
        layers: vec![(1, vec![0])],
    });
    let (bf, gf) = (program::<Moe>(&base), program::<Moe>(&gcfg));
    let (bs, gs) = (stepper::<Moe>(&base), stepper::<Moe>(&gcfg));
    let parts = Parts::even(4);
    let any = |_: u32, _: &[usize], _: usize, _: usize| true;
    let gsh = shard_with(&gf, &parts, &any, MoeShard::Tp, 200_000_000).unwrap();
    let split_axis = |path: &str| {
        gsh.graph
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == path)
            .and_then(|w| match w.ty.placement {
                Placement::Split { axis, .. } => Some(axis),
                _ => None,
            })
    };
    assert_eq!(split_axis("layers.1.ffn.gate"), Some(1));
    assert_eq!(split_axis("layers.1.ffn.up"), Some(1));
    assert_eq!(split_axis("layers.1.ffn.down"), Some(2));
    let b_tp = own_rows(
        &shard_with(&bs, &parts, &any, MoeShard::Tp, 200_000_000)
            .unwrap()
            .graph,
    )
    .unwrap()
    .wired(DType::F32);
    let g_tp = own_rows(
        &shard_with(&gs, &parts, &any, MoeShard::Tp, 200_000_000)
            .unwrap()
            .graph,
    )
    .unwrap()
    .wired(DType::F32);
    verify(&g_tp).unwrap();

    let [[pc, ps], [yc, ys], [rc, rs]] = rope_tables(&base);
    let fill = |g: &Graph, cfg: &Config| {
        let mut ws = weights(g, &mut Noise(7));
        for (w, t) in g.weights.iter().zip(&mut ws) {
            let nm = PathSeg::dotted(&w.path);
            let ov = match nm.as_str() {
                "plain_cos" => Some(pc.clone()),
                "plain_sin" => Some(ps.clone()),
                "yarn_cos" => Some(yc.clone()),
                "yarn_sin" => Some(ys.clone()),
                "yarn_cos_r2" => Some(rc.clone()),
                "yarn_sin_r2" => Some(rs.clone()),
                _ if nm.ends_with(".scale") => Some(vec![0.1f32; t.len()]),
                _ if nm.ends_with(".router_guard") => cfg.non_bos_guard.as_ref().and_then(|gd| {
                    let l: usize = nm.split('.').nth(1).unwrap().parse().unwrap();
                    gd.table(l, cfg.experts as usize)
                }),
                _ => None,
            };
            if let Some(d) = ov {
                *t = Tensor::f32(t.shape.clone(), d);
            }
        }
        ws
    };

    let mut bws = fill(&bf, &base);
    let bi = bf
        .weights
        .iter()
        .position(|w| PathSeg::dotted(&w.path) == "layers.1.ffn.router_bias")
        .unwrap();
    let mut bv = bws[bi].floats().unwrap().to_vec();
    bv[0] = 50.0;
    bws[bi] = Tensor::f32(bws[bi].shape.clone(), bv);

    let mut gws = fill(&gf, &gcfg);
    for (gi, gw) in gf.weights.iter().enumerate() {
        if let Some(i) = bf.weights.iter().position(|bw| bw.path == gw.path) {
            gws[gi] = bws[i].clone();
        }
    }

    let ins = [
        Tensor::u32(vec![1, 4], vec![0, 7, 13, 0]),
        Tensor::u32(vec![1, 4], vec![0, 1, 2, 3]),
    ];
    let v = base.stack.vocab as usize;
    let bw = run(&bf, &bws, 0, &ins).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    let gw = run(&gf, &gws, 0, &ins).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    let gp4 = run_parts(&gsh.graph, &gws, 0, &ins, &parts).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    assert_eq!(&gw[..v], &bw[..v]);
    assert_ne!(&gw[v..2 * v], &bw[v..2 * v]);
    assert!(max_abs_diff(&gp4, &gw) < 1e-4);

    // Multi-rank TP=4 CUDA lowering adds zero extra steps.
    let mut plat = tessera_lower::LowerPlatform::host(tessera_lower::Limits::assumed());
    (plat.backend, plat.arch, plat.units, plat.bandwidth) =
        ("cuda".into(), "sm_121".into(), 48, 273e9);
    (
        plat.limits.lanes,
        plat.limits.group_bytes,
        plat.limits.compiler,
    ) = (32, 48 * 1024, true);
    let dev = Device::default().on(plat);
    let sz4 = [
        (tessera_graph::DimName::Seqs, base.stack.max_seqs),
        (tessera_graph::DimName::Context, base.stack.max_context),
        (tessera_graph::DimName::Rows, 4),
    ];
    let comm_steps =
        |p: &tessera_lower::Plan| p.steps.iter().filter(|s| s.kernel.crosses()).count();
    let tp_dev = dev
        .clone()
        .zoned(Cluster::mesh(4, ZoneKind::Gpu))
        .ranked((0..4).collect());
    for rank in 0..4u32 {
        let rdev = tp_dev.clone().as_rank(rank);
        let bp = lower(&b_tp, 0, &sz4, &rdev).unwrap();
        let gp = lower(&g_tp, 0, &sz4, &rdev).unwrap();
        assert_eq!(gp.steps.len(), bp.steps.len(), "rank={rank}");
        assert_eq!(comm_steps(&gp), comm_steps(&bp), "rank={rank}");
        let guarded: Vec<_> = gp
            .steps
            .iter()
            .filter(|s| s.kernel.name() == "cuda_ds41_route" && s.reads.len() == 4)
            .collect();
        assert_eq!(guarded.len(), 1, "rank={rank}");
        assert_eq!(guarded[0].reads[3], gp.inputs[0]);
    }

    let sz = [
        (tessera_graph::DimName::Seqs, base.stack.max_seqs),
        (tessera_graph::DimName::Context, base.stack.max_context),
        (tessera_graph::DimName::Rows, 1),
    ];
    let base_plan = lower(&bs, 0, &sz, &dev).unwrap();
    for bos_token in [0u32, 5] {
        let mut mcfg = base.clone();
        mcfg.non_bos_guard = Some(NonBosGuard {
            bos_token,
            layers: vec![(0, vec![0]), (1, vec![1])],
        });
        let plan = lower(&stepper::<Moe>(&mcfg), 0, &sz, &dev).unwrap();
        let guarded: Vec<_> = plan
            .steps
            .iter()
            .filter(|s| s.kernel.name() == "cuda_ds41_route" && s.reads.len() == 4)
            .collect();
        assert_eq!(guarded.len(), 2, "bos={bos_token}");
        for st in guarded {
            assert_eq!(st.reads[3], plan.inputs[0]);
        }
        assert_eq!(plan.steps.len(), base_plan.steps.len(), "bos={bos_token}");
    }
}
