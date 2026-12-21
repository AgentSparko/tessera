//! Qwen4 native MTP graph, sharding, and equation tests.

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{
    EntryKind, Graph, Op, Parts, PathSeg, Placement, Role, Row, Stage, TensorType, verify,
};
use tessera_graph_passes::{MoeShard, shard_mode};
use tessera_interp::{Tensor, run};
use tessera_lower::{Device, Limits, Platform, Settings, lower};
use tessera_models_core::Stack;
use tessera_models_dense::qwen4_exp::{
    Config, DenseMlp, Moe, RotatedMoe, mtp_config, mtp_stepper, mtp_stepper_host_embed,
    mtp_tap_layer, stepper,
};
use tessera_models_moe::mtp;
use tessera_rules as _;
use tessera_testkit::{Noise, max_abs_diff, weights};

fn has_field(g: &Graph, name: &str) -> bool {
    g.weights
        .iter()
        .any(|w| matches!(w.path.as_slice(), [PathSeg::Field(f)] if f == name))
}

fn last_width(g: &Graph, ty: &TensorType) -> u64 {
    ty.shape
        .0
        .last()
        .unwrap()
        .value(&g.dims, &|_| None)
        .unwrap()
}

fn rot_moe_cfg() -> Config {
    let mut c = Config::tiny();
    c.stack = Stack::sized([64, 128, 2, 4, 32, 128], 2, 16);
    c.kv_heads = 2;
    c.rotary = 8;
    c.hc_rank = 32;
    c.shared_ffn = 128;
    c.ple = None;
    c
}

#[test]
fn tapped_stepper_unembed() {
    let cases = [(Config::tiny(), true), (Config::dense_tiny(), false)];
    for (base, is_moe) in cases {
        let mut c = base.clone();
        c.stack.taps = vec![mtp_tap_layer(&c)];
        let g = if is_moe {
            stepper::<Moe>(&c)
        } else {
            stepper::<DenseMlp>(&c)
        };
        verify(&g).unwrap();
        let tap_out = g.entries[0]
            .outputs
            .iter()
            .find(|o| o.role == Role::Taps)
            .unwrap();
        assert_eq!(
            last_width(&g, &g.node(tap_out.node).ty),
            c.hc_count * c.stack.hidden
        );
        let u = g
            .entries
            .iter()
            .find(|e| e.kind == EntryKind::Forward)
            .unwrap();
        assert_eq!(u.inputs.len(), 1);
        assert_eq!(u.inputs[0].role, Role::Taps);
        assert_eq!(last_width(&g, &u.inputs[0].ty), c.stack.hidden);
        assert!(u.outputs.iter().any(|o| o.role == Role::Tokens));
        assert!(u.outputs.iter().any(|o| o.role == Role::Logits));

        // Combined DFlash layer tap + MTP hyper tap preserves both widths.
        let mut dual = base;
        dual.stack.taps = vec![1, mtp_tap_layer(&dual)];
        let dg = if is_moe {
            stepper::<Moe>(&dual)
        } else {
            stepper::<DenseMlp>(&dual)
        };
        verify(&dg).unwrap();
        let dtap = dg.entries[0]
            .outputs
            .iter()
            .find(|o| o.role == Role::Taps)
            .unwrap();
        assert_eq!(
            last_width(&dg, &dg.node(dtap.node).ty),
            dual.stack.hidden + dual.hc_count * dual.stack.hidden
        );
    }
}

#[test]
fn tapped_stepper_shards() {
    let mut moe = rot_moe_cfg();
    moe.stack.taps = vec![mtp_tap_layer(&moe)];
    let mut dense = Config::dense_tiny();
    dense.stack.taps = vec![mtp_tap_layer(&dense)];
    let parts = Parts::even(2);
    let gather = Op::Row(Row(vec![Stage::AllGather]));
    for (g, mode) in [
        (stepper::<RotatedMoe>(&moe), MoeShard::Ep),
        (stepper::<RotatedMoe>(&moe), MoeShard::Tp),
        (stepper::<DenseMlp>(&dense), MoeShard::Tp),
    ] {
        let sh = shard_mode(&g, &parts, &|_, _, _, _| true, mode).unwrap();
        verify(&sh.graph).unwrap();
        let head = sh
            .graph
            .weights
            .iter()
            .find(|w| PathSeg::dotted(&w.path) == "head")
            .unwrap();
        assert_eq!(head.ty.placement, Placement::split(0));
        for entry in &sh.graph.entries {
            let logits = entry
                .outputs
                .iter()
                .find(|o| o.role == Role::Logits)
                .unwrap();
            assert_eq!(sh.graph.node(logits.node).op, gather);
        }
    }
}

#[test]
fn mtp_steppers_shard() {
    let moe_cfg = mtp_config(&Config::tiny());
    let rot_cfg = mtp_config(&rot_moe_cfg());
    let dense_cfg = mtp_config(&Config::dense_tiny());
    assert!(moe_cfg.ple.is_none() && !moe_cfg.multimodal);
    assert_eq!(moe_cfg.stack.layers, 1);
    let parts = Parts::even(2);
    let cases = [
        (mtp_stepper::<Moe>(&moe_cfg), &moe_cfg, false, MoeShard::Ep),
        (
            mtp_stepper_host_embed::<Moe>(&moe_cfg),
            &moe_cfg,
            true,
            MoeShard::Tp,
        ),
        (
            mtp_stepper::<RotatedMoe>(&rot_cfg),
            &rot_cfg,
            false,
            MoeShard::Ep,
        ),
        (
            mtp_stepper_host_embed::<RotatedMoe>(&rot_cfg),
            &rot_cfg,
            true,
            MoeShard::Tp,
        ),
        (
            mtp_stepper::<DenseMlp>(&dense_cfg),
            &dense_cfg,
            false,
            MoeShard::Tp,
        ),
        (
            mtp_stepper_host_embed::<DenseMlp>(&dense_cfg),
            &dense_cfg,
            true,
            MoeShard::Tp,
        ),
    ];
    for (g, cfg, host, mode) in cases {
        verify(&g).unwrap();
        let e = &g.entries[0];
        assert_eq!(e.inputs.len(), if host { 6 } else { 5 });
        assert_eq!(e.inputs[3].role, Role::Taps);
        assert_eq!(
            last_width(&g, &e.inputs[3].ty),
            cfg.hc_count * cfg.stack.hidden
        );
        assert_eq!(e.inputs[4].role, Role::Taps);
        assert_eq!(last_width(&g, &e.inputs[4].ty), 1);
        if host {
            assert_eq!(e.inputs[5].role, Role::Ple);
            assert_eq!(last_width(&g, &e.inputs[5].ty), cfg.stack.hidden);
        }
        let outs = &e.outputs;
        assert_eq!(
            (outs.len(), outs[0].role, outs[1].role),
            (2, Role::Taps, Role::Taps)
        );
        let ws = [0, 1].map(|i| last_width(&g, &g.node(outs[i].node).ty));
        assert_eq!(ws, [cfg.stack.hidden, cfg.hc_count * cfg.stack.hidden]);
        assert_eq!(has_field(&g, "embed"), !host);
        assert!(!has_field(&g, "head"));
        let sh = mtp::shard(&g, &parts, &|_, _, _, _| true, mode).unwrap();
        verify(&sh.graph).unwrap();
        for f in ["fc_embedding", "fc_hidden"] {
            let wt = sh
                .graph
                .weights
                .iter()
                .find(|w| PathSeg::dotted(&w.path) == f);
            assert_eq!(wt.unwrap().ty.placement, Placement::split(0), "{f}");
        }
        assert!(sh.whole.iter().all(|w| !matches!(
            PathSeg::dotted(&sh.graph.weights[w.weight as usize].path).as_str(),
            "embed" | "fc_embedding" | "fc_hidden"
        )));
    }
}

fn rms_zero(x: &[f32], gain: &[f32], eps: f32) -> Vec<f32> {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let inv = (mean_sq + eps).sqrt().recip();
    x.iter()
        .zip(gain)
        .map(|(&v, &g)| v * inv * (1.0 + g))
        .collect()
}

fn grouped_zero(x: &[f32], gain: &[f32], hc: usize, h: usize, eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(hc * h);
    for s in 0..hc {
        out.extend(rms_zero(
            &x[s * h..(s + 1) * h],
            &gain[s * h..(s + 1) * h],
            eps,
        ));
    }
    out
}

fn linear(x: &[f32], w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..rows)
        .map(|r| (0..cols).map(|c| x[c] * w[r * cols + c]).sum::<f32>())
        .collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn rope_halves(x: &mut [f32], pos: u32, rot: usize, theta: f32) {
    let half = rot / 2;
    for i in 0..half {
        let freq = (pos as f32) / theta.powf((2 * i) as f32 / rot as f32);
        let (s, c) = freq.sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = b * c + a * s;
    }
}

fn w_by(g: &Graph, ws: &[Tensor], path: &str) -> Vec<f32> {
    let at = g
        .weights
        .iter()
        .position(|w| PathSeg::dotted(&w.path) == path)
        .unwrap_or_else(|| panic!("missing weight {path}"));
    ws[at].floats().unwrap().to_vec()
}

fn ref_hc_mix(
    hyper: &[f32],
    norm: &[f32],
    down: &[f32],
    up: &[f32],
    (hc, h, rank, eps): (usize, usize, usize, f32),
) -> (Vec<f32>, Vec<f32>) {
    let inv_hc = (hc as f32).recip();
    let hn = grouped_zero(hyper, norm, hc, h, eps);
    let mid: Vec<f32> = linear(&hn, down, rank, hc * h)
        .into_iter()
        .map(|v| silu(v * inv_hc))
        .collect();
    let mix_w: Vec<f32> = linear(&mid, up, hc * h, rank)
        .into_iter()
        .map(sigmoid)
        .collect();
    let mut mixed = vec![0.0f32; h];
    for s in 0..hc {
        for j in 0..h {
            mixed[j] += hn[s * h + j] * mix_w[s * h + j] * inv_hc;
        }
    }
    (hn, mixed)
}

fn ref_mtp_step(
    g: &Graph,
    ws: &[Tensor],
    c: &Config,
    tokens: &[u32],
    hidden: &[f32],
    scales: &[f32],
    flat_hnorm: bool,
) -> (Vec<f32>, Vec<f32>) {
    let (hc, h, rank) = (
        c.hc_count as usize,
        c.stack.hidden as usize,
        c.hc_rank as usize,
    );
    let (heads, kv_heads, hd) = (
        c.stack.heads as usize,
        c.kv_heads as usize,
        c.stack.head_dim as usize,
    );
    let (ffn, rot) = (c.stack.ffn as usize, c.rotary as usize);
    let embed = w_by(g, ws, "embed");
    let enorm = w_by(g, ws, "enorm");
    let hnorm = w_by(g, ws, "hnorm");
    let fc_e = w_by(g, ws, "fc_embedding");
    let fc_h = w_by(g, ws, "fc_hidden");
    let mut k_cache: Vec<Vec<f32>> = Vec::new();
    let mut v_cache: Vec<Vec<f32>> = Vec::new();
    let (mut samples, mut multis) = (Vec::new(), Vec::new());
    for (r, &tok) in tokens.iter().enumerate() {
        let emb_row = &embed[tok as usize * h..(tok as usize + 1) * h];
        let e_n: Vec<f32> = rms_zero(emb_row, &enorm, c.eps)
            .into_iter()
            .map(|v| v * scales[r])
            .collect();
        let hid_row = &hidden[r * hc * h..(r + 1) * hc * h];
        let h_n = if flat_hnorm {
            rms_zero(hid_row, &hnorm, c.eps)
        } else {
            grouped_zero(hid_row, &hnorm, hc, h, c.eps)
        };
        let e_proj = linear(&e_n, &fc_e, h, h);
        let mut hyper = vec![0.0f32; hc * h];
        for s in 0..hc {
            let hp = linear(&h_n[s * h..(s + 1) * h], &fc_h, h, h);
            for j in 0..h {
                hyper[s * h + j] = hp[j] + e_proj[j];
            }
        }
        let (hn, mixed) = ref_hc_mix(
            &hyper,
            &w_by(g, ws, "attn_hc.norm"),
            &w_by(g, ws, "attn_hc.down"),
            &w_by(g, ws, "attn_hc.up"),
            (hc, h, rank, c.eps),
        );
        let inj: Vec<f32> = linear(&hn, &w_by(g, ws, "attn_hc.inject"), hc, hc * h)
            .into_iter()
            .map(|v| sigmoid(v / hc as f32) * 2.0)
            .collect();
        let qg = linear(&mixed, &w_by(g, ws, "attn.q"), heads * hd * 2, h);
        let q_norm = w_by(g, ws, "attn.q_norm");
        let k_norm = w_by(g, ws, "attn.k_norm");
        let mut q_heads = Vec::with_capacity(heads);
        let mut gates = Vec::with_capacity(heads);
        for hi in 0..heads {
            let base = hi * hd * 2;
            let mut q = rms_zero(&qg[base..base + hd], &q_norm, c.eps);
            rope_halves(&mut q, r as u32, rot, c.rope_theta);
            let gate: Vec<f32> = qg[base + hd..base + 2 * hd]
                .iter()
                .map(|&v| sigmoid(v))
                .collect();
            q_heads.push(q);
            gates.push(gate);
        }
        let k_raw = linear(&mixed, &w_by(g, ws, "attn.k"), kv_heads * hd, h);
        let v_raw = linear(&mixed, &w_by(g, ws, "attn.v"), kv_heads * hd, h);
        let mut ks = Vec::with_capacity(kv_heads * hd);
        for ki in 0..kv_heads {
            let mut k = rms_zero(&k_raw[ki * hd..(ki + 1) * hd], &k_norm, c.eps);
            rope_halves(&mut k, r as u32, rot, c.rope_theta);
            ks.extend(k);
        }
        k_cache.push(ks);
        v_cache.push(v_raw);
        let scale = (hd as f32).sqrt().recip();
        let mut att_flat = vec![0.0f32; heads * hd];
        let gqa = heads / kv_heads;
        for hi in 0..heads {
            let ki = hi / gqa;
            let mut scores: Vec<f32> = (0..=r)
                .map(|t| {
                    let k = &k_cache[t][ki * hd..(ki + 1) * hd];
                    q_heads[hi].iter().zip(k).map(|(&a, &b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = scores
                .iter_mut()
                .map(|v| {
                    *v = (*v - mx).exp();
                    *v
                })
                .sum();
            for t in 0..=r {
                let p = scores[t] / sum;
                let v = &v_cache[t][ki * hd..(ki + 1) * hd];
                for d in 0..hd {
                    att_flat[hi * hd + d] += p * v[d];
                }
            }
            for d in 0..hd {
                att_flat[hi * hd + d] *= gates[hi][d];
            }
        }
        let attn_out = linear(&att_flat, &w_by(g, ws, "attn.o"), h, heads * hd);
        let mut mid = vec![0.0f32; hc * h];
        for s in 0..hc {
            for j in 0..h {
                mid[s * h + j] = hyper[s * h + j] + attn_out[j] * inj[s];
            }
        }
        let (mhn, mlp_in) = ref_hc_mix(
            &mid,
            &w_by(g, ws, "mlp_hc.norm"),
            &w_by(g, ws, "mlp_hc.down"),
            &w_by(g, ws, "mlp_hc.up"),
            (hc, h, rank, c.eps),
        );
        let mlp_inj: Vec<f32> = linear(&mhn, &w_by(g, ws, "mlp_hc.inject"), hc, hc * h)
            .into_iter()
            .map(|v| sigmoid(v / hc as f32) * 2.0)
            .collect();
        let mg = linear(&mlp_in, &w_by(g, ws, "mlp.gate"), ffn, h);
        let mu = linear(&mlp_in, &w_by(g, ws, "mlp.up"), ffn, h);
        let inner: Vec<f32> = mg.iter().zip(&mu).map(|(&a, &b)| silu(a) * b).collect();
        let mlp_out = linear(&inner, &w_by(g, ws, "mlp.down"), h, ffn);
        let mut out = vec![0.0f32; hc * h];
        for s in 0..hc {
            for j in 0..h {
                out[s * h + j] = mid[s * h + j] + mlp_out[j] * mlp_inj[s];
            }
        }
        let (_, sample) = ref_hc_mix(
            &out,
            &w_by(g, ws, "final_hc.norm"),
            &w_by(g, ws, "final_hc.down"),
            &w_by(g, ws, "final_hc.up"),
            (hc, h, rank, c.eps),
        );
        samples.extend(sample);
        multis.extend(out);
    }
    (samples, multis)
}

#[test]
fn mtp_equation_flat_norm() {
    let mut base = Config::dense_tiny();
    base.stack = Stack::sized([16, 8, 2, 2, 4, 8], 1, 8);
    base.kv_heads = 1;
    base.rotary = 2;
    base.hc_count = 4;
    base.hc_rank = 4;
    base.qsa = None;
    let cfg = mtp_config(&base);
    let g_dev = mtp_stepper::<DenseMlp>(&cfg);
    let g_host = mtp_stepper_host_embed::<DenseMlp>(&cfg);
    let ws = weights(&g_dev, &mut Noise(71));
    let (hc, h) = (cfg.hc_count as usize, cfg.stack.hidden as usize);
    let tokens = [3u32, 7];
    let scales = [0.0f32, 1.0];
    // Strongly non-uniform stream magnitudes separate flat vs grouped RMSNorm.
    let mut hidden = vec![0.0f32; 2 * hc * h];
    for r in 0..2 {
        for s in 0..hc {
            let amp = if s == 0 { 10.0 } else { 0.1 };
            for j in 0..h {
                let sign = if (r + s + j) % 2 == 0 { 1.0 } else { -1.0 };
                hidden[(r * hc + s) * h + j] = sign * amp * (1.0 + 0.1 * j as f32);
            }
        }
    }
    let feeds = [
        Tensor::u32(vec![2], tokens.to_vec()),
        Tensor::u32(vec![2], vec![0, 1]),
        Tensor::u32(vec![2], vec![0, 0]),
        Tensor::f32(vec![2, hc * h], hidden.clone()),
        Tensor::f32(vec![2, 1], scales.to_vec()),
    ];
    let got = run(&g_dev, &ws, 0, &feeds).unwrap();
    let got_sample = got[0].floats().unwrap();
    let got_multi = got[1].floats().unwrap();
    let (want_sample, want_multi) =
        ref_mtp_step(&g_dev, &ws, &cfg, &tokens, &hidden, &scales, true);
    let (_, grouped_multi) = ref_mtp_step(&g_dev, &ws, &cfg, &tokens, &hidden, &scales, false);
    assert!(max_abs_diff(got_sample, &want_sample) < 1e-4);
    assert!(max_abs_diff(got_multi, &want_multi) < 1e-4);
    assert!(
        max_abs_diff(got_multi, &grouped_multi) > 0.1,
        "flat HC*H RMSNorm must differ from grouped per-stream RMSNorm"
    );

    // Host-embed MTP graph matches device-embed output identically.
    let embed = ws[0].floats().unwrap();
    let mut ple = Vec::with_capacity(2 * h);
    for &t in &tokens {
        ple.extend_from_slice(&embed[t as usize * h..(t as usize + 1) * h]);
    }
    let mut host_feeds = feeds.to_vec();
    host_feeds.push(Tensor::f32(vec![2, h], ple));
    let got_host = run(&g_host, &ws[1..], 0, &host_feeds).unwrap();
    assert!(max_abs_diff(got_host[0].floats().unwrap(), got_sample) < 1e-6);
    assert!(max_abs_diff(got_host[1].floats().unwrap(), got_multi) < 1e-6);

    // Target tap L+1 plus Entry 1 matches Entry 0 logits.
    let mut tcfg = base;
    tcfg.stack.taps = vec![mtp_tap_layer(&tcfg)];
    let tg = stepper::<DenseMlp>(&tcfg);
    let tw = weights(&tg, &mut Noise(97));
    let tout = run(
        &tg,
        &tw,
        0,
        &[
            Tensor::u32(vec![2], tokens.to_vec()),
            Tensor::u32(vec![2], vec![0, 1]),
            Tensor::u32(vec![2], vec![0, 0]),
        ],
    )
    .unwrap();
    let logits0 = tout[1].floats().unwrap();
    let tap = tout[2].floats().unwrap();
    assert_eq!(tap.len(), 2 * hc * h);
    let mut final_h = Vec::with_capacity(2 * h);
    let (fn_w, fd_w, fu_w) = (
        w_by(&tg, &tw, "final_hc.norm"),
        w_by(&tg, &tw, "final_hc.down"),
        w_by(&tg, &tw, "final_hc.up"),
    );
    for r in 0..2 {
        let (_, s) = ref_hc_mix(
            &tap[r * hc * h..(r + 1) * hc * h],
            &fn_w,
            &fd_w,
            &fu_w,
            (hc, h, tcfg.hc_rank as usize, tcfg.eps),
        );
        final_h.extend(s);
    }
    let u_out = run(&tg, &tw, 1, &[Tensor::f32(vec![2, h], final_h)]).unwrap();
    assert!(max_abs_diff(u_out[1].floats().unwrap(), logits0) < 1e-4);
}

/// One- and two-layer mix taps, plus lone-tap copy checks.
fn mix_tap_rows(c: &Config) -> (Graph, Vec<Tensor>, Vec<f32>, Vec<f32>, bool) {
    let (mut c1, mut c2) = (c.clone(), c.clone());
    (c1.stack.layers, c1.layers) = (1, c.layers[..1].to_vec());
    let lowers = |g: &Graph, backend: &str| {
        let mut gpu = Platform::assumed(Limits::assumed());
        gpu.backend = backend.into();
        let dev = Device::stored(gpu, &Settings::default()).unwrap();
        lower(g, 0, &[(Seqs, 1u64), (Rows, 8u64), (Context, 64u64)], &dev).is_ok()
    };
    let mut copied = true;
    for (tap, backend) in [(3000, "cuda"), (3001, "metal")] {
        c1.stack.taps = vec![tap];
        let g = stepper::<Moe>(&c1);
        let lone = g.entries[0].outputs.iter().find(|o| o.role == Role::Taps);
        copied &= matches!(g.node(lone.unwrap().node).op, Op::Row(_)) && lowers(&g, backend);
    }
    (c1.stack.taps, c2.stack.taps) = (vec![3000, 3001, mtp_tap_layer(&c1)], vec![3001]);
    let (g1, g2) = (stepper::<Moe>(&c1), stepper::<Moe>(&c2));
    copied &= lowers(&g1, "cuda") && lowers(&g1, "metal");
    let w2 = weights(&g2, &mut Noise(61));
    let w1: Vec<Tensor> = (g1.weights.iter())
        .map(|w| w2[g2.weights.iter().position(|v| v.path == w.path).unwrap()].clone())
        .collect();
    let feeds = [vec![5, 9], vec![0, 1], vec![0, 0]].map(|v| Tensor::u32(vec![2], v));
    let tap = |g: &Graph, w: &[Tensor]| run(g, w, 0, &feeds).unwrap()[2].floats().unwrap().to_vec();
    let (inner, taps) = (tap(&g2, &w2), tap(&g1, &w1));
    (g2, w2, taps, inner, copied)
}

#[test]
fn next_mix_taps() {
    let c = rot_moe_cfg();
    let (hc, h) = (c.hc_count as usize, c.stack.hidden as usize);
    let (g, w, taps, inner, copied) = mix_tap_rows(&c);
    assert!(copied && taps.iter().chain(&inner).all(|v| v.is_finite()));
    assert_eq!((taps.len(), inner.len()), (2 * (2 + hc) * h, 2 * h));
    let mix = |at: &str, streams: &[f32]| {
        let w = |leaf: &str| w_by(&g, &w, &format!("{at}.{leaf}"));
        let dims = (hc, h, c.hc_rank as usize, c.eps);
        ref_hc_mix(streams, &w("norm"), &w("down"), &w("up"), dims).1
    };
    let embed = w_by(&g, &w, "embed");
    for ((row, next), t) in taps.chunks((2 + hc) * h).zip(inner.chunks(h)).zip([5, 9]) {
        let first = mix("layers.0.attn_hc", &embed[t * h..(t + 1) * h].repeat(hc));
        assert!(
            max_abs_diff(&row[..h], &first) < 1e-4,
            "token {t} first mix"
        );
        let last = mix("final_hc", &row[2 * h..]);
        assert!(
            max_abs_diff(&row[h..2 * h], &last) < 1e-4,
            "token {t} final mix"
        );
        let inner_mix = mix("layers.1.attn_hc", &row[2 * h..]);
        assert!(max_abs_diff(next, &inner_mix) < 1e-4, "token {t} next mix");
    }
}
