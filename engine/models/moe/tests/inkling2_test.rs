//! Inkling-2 graphs against a scalar reference, and their lowering.

use serde_json::json;
use std::collections::HashMap;
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Graph, Parts, PathSeg, Placement, Role};
use tessera_graph_passes::shard_mode;
use tessera_interp::{Store, Tensor, run, run_kept, run_ranks};
use tessera_lower::{Cluster, Device, Limits, lower};
use tessera_models_core::keys::{Keys, Offered};
use tessera_models_dense::dflash;
use tessera_models_moe::inkling2::{Coded, Config, Plain, program, stepper};
use tessera_rules as _;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff, weights, weights_with};
use tessera_trace::Norm as QkNorm;

type Mat = Vec<Vec<f32>>;

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn lin(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks(x.len()).map(|row| dot(row, x)).collect()
}

fn rows(w: &[f32], x: &Mat) -> Mat {
    x.iter().map(|r| lin(w, r)).collect()
}

fn rms(x: &[f32], eps: f32) -> Vec<f32> {
    let r = (dot(x, x) / x.len() as f32 + eps).sqrt().recip();
    x.iter().map(|v| v * r).collect()
}

fn rms_norm(x: &[f32], gain: &[f32], eps: f32) -> Vec<f32> {
    rms(x, eps).iter().zip(gain).map(|(v, g)| v * g).collect()
}

fn l2_clip(x: &[f32], threshold: f32, eps: f32) -> Vec<f32> {
    let by = (threshold / (dot(x, x).sqrt() + eps)).min(1.0);
    x.iter().map(|v| v * by).collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let top = x.iter().cloned().fold(f32::MIN, f32::max);
    let e: Vec<f32> = x.iter().map(|v| (v - top).exp()).collect();
    let sum: f32 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}

/// `x` plus taps over its past: `taps(t, c)[3 - lag]`.
fn sconv(x: &Mat, by: f32, taps: impl Fn(usize, usize) -> Vec<f32>) -> Mat {
    let each = |t: usize, c: usize| {
        let w = taps(t, c);
        let k = w.len();
        let past: f32 = (0..k.min(t + 1))
            .map(|lag| w[k - 1 - lag] * x[t - lag][c])
            .sum();
        (x[t][c] + past) * by
    };
    (0..x.len())
        .map(|t| (0..x[t].len()).map(|c| each(t, c)).collect())
        .collect()
}

struct Ref {
    c: Config,
    w: HashMap<String, Vec<f32>>,
}

impl Ref {
    fn new(c: &Config, g: &Graph, ws: &[Tensor]) -> Self {
        let w = g
            .weights
            .iter()
            .zip(ws)
            .map(|(w, t)| (PathSeg::dotted(&w.path), t.floats().unwrap().to_vec()))
            .collect();
        Self { c: c.clone(), w }
    }

    fn top(&self, name: &str) -> &[f32] {
        self.w
            .get(name)
            .unwrap_or_else(|| panic!("no weight {name}"))
    }

    fn at(&self, l: usize, name: &str) -> &[f32] {
        self.top(&format!("layers.{l}.{name}"))
    }

    fn static_conv(&self, l: usize, name: &str, x: &Mat) -> Mat {
        let w = self.at(l, name);
        let k = self.c.sconv_kernel as usize;
        sconv(x, 5f32.sqrt().recip(), |_, c| w[c * k..][..k].to_vec())
    }

    fn kv_conv(&self, l: usize, side: &str, x: &Mat, input: &Mat) -> Mat {
        if !self.c.global[l] {
            return self.static_conv(l, &format!("attn.{side}_sconv"), x);
        }
        let k = self.c.sconv_kernel as usize;
        let hd = self.c.stack.head_dim as usize;
        let fixed = self.at(l, &format!("attn.{side}_static"));
        let moved = rows(self.at(l, &format!("attn.{side}_wproj")), input);
        sconv(x, 1.0 / 3.0, |t, c| {
            let head = &moved[t][c / hd * k..][..k];
            (0..k).map(|j| fixed[c * k + j] + head[j]).collect()
        })
    }

    /// One blend over depth per query row.
    fn attn_res(&self, states: &[Mat], partial: &Mat, query: &[f32]) -> Vec<Mat> {
        let (eps, h) = (self.c.eps, self.c.stack.hidden as usize);
        let token = |t: usize, q: &[f32]| {
            let depth = states.iter().chain([partial]);
            let u: Mat = depth.map(|s| rms(&s[t], eps)).collect();
            let scores: Vec<f32> = u.iter().map(|r| dot(q, r) / (h as f32).sqrt()).collect();
            let p = softmax(&scores);
            (0..h)
                .map(|c| (0..u.len()).map(|d| p[d] * u[d][c]).sum())
                .collect()
        };
        let each = |q: &[f32]| (0..partial.len()).map(|t| token(t, q)).collect();
        query.chunks(h).map(each).collect()
    }

    fn gate(&self, l: usize, name: &str, x: &Mat, msg: &Mat) -> Mat {
        let eps = self.c.eps;
        let part = |tail: &str| self.at(l, &format!("ctrl.{name}.{tail}"));
        let one = |h: &Vec<f32>, m: &Vec<f32>| {
            let both = [rms(h, eps), rms(m, eps)].concat();
            let g = lin(part("down"), &both);
            let (fg, mg) = (lin(part("forget"), &g), lin(part("gain"), &g));
            (0..h.len())
                .map(|c| (1.0 - fg[c].tanh()) * h[c] + mg[c].tanh() * m[c])
                .collect()
        };
        x.iter().zip(msg).map(|(h, m)| one(h, m)).collect()
    }

    fn attention(&self, l: usize, [qi, ki, vi]: [&Mat; 3]) -> Mat {
        let (c, s) = (&self.c, &self.c.stack);
        let [nh, hd, rd] = [s.heads, s.head_dim, c.d_rel].map(|n| n as usize);
        let [kvh, win] = [c.kv_heads, c.rel_extent].map(|n| n as usize);
        let (glob, eps) = (c.global[l], c.eps);
        let part = |name: &str| self.at(l, &format!("attn.{name}"));
        let kc = self.kv_conv(l, "k", &rows(part("wk"), ki), ki);
        let vc = self.kv_conv(l, "v", &rows(part("wv"), vi), vi);
        let heads = |m: &Mat, f: &dyn Fn(&[f32]) -> Vec<f32>| -> Mat {
            m.iter()
                .map(|r| r.chunks(hd).flat_map(f).collect())
                .collect()
        };
        let keys = heads(&kc, &|k| l2_clip(k, c.qk_l2_clip, eps));
        let vals = heads(&vc, &|v| rms(v, eps));
        let clipped = |x: &[f32], [w, scale]: [&str; 2], width: usize, threshold: f32| {
            let scaled: Vec<f32> = lin(part(w), x)
                .iter()
                .zip(part(scale))
                .map(|(a, b)| a * b)
                .collect();
            let clip = |r: &[f32]| l2_clip(r, threshold, eps);
            scaled.chunks(width).flat_map(clip).collect::<Vec<f32>>()
        };
        let token = |p: usize| {
            let x = &qi[p];
            let tau = if glob {
                let over = ((p + 1) as f32 / c.log_scaling_n_floor).max(1.0);
                1.0 + c.log_scaling_alpha * over.ln()
            } else {
                1.0
            };
            let q = clipped(x, ["wq", "q_clip"], hd, c.qk_l2_clip);
            let r = clipped(x, ["wr", "rel_clip"], rd, c.rel_l2_clip);
            let (sinks, open) = (lin(part("sink"), x), lin(part("gate"), x));
            let lo = if glob {
                0
            } else {
                (p + 1).saturating_sub(c.sliding_window as usize)
            };
            let mut out = vec![0.0; nh * hd];
            for h in 0..nh {
                let qh: Vec<f32> = q[h * hd..][..hd].iter().map(|v| v * tau).collect();
                let rh: Vec<f32> = r[h * rd..][..rd].iter().map(|v| v * tau).collect();
                let kv = h / (nh / kvh) * hd;
                let mut scores = vec![sinks[h]];
                for (at, key) in keys.iter().enumerate().take(p + 1).skip(lo) {
                    let mut z = dot(&qh, &key[kv..][..hd]) / (hd as f32).sqrt();
                    if p - at < win {
                        z += dot(&rh, &part("rel_proj")[(p - at) * rd..][..rd]);
                    }
                    scores.push(z);
                }
                let probs = softmax(&scores);
                for d in 0..hd {
                    let seen = (lo..=p).map(|at| probs[at - lo + 1] * vals[at][kv + d]);
                    out[h * hd + d] = seen.sum::<f32>() * sigmoid(open[h * hd + d]);
                }
            }
            lin(part("wo"), &out)
        };
        (0..qi.len()).map(token).collect()
    }

    fn moe(&self, l: usize, x: &[f32]) -> Vec<f32> {
        let c = &self.c;
        let [h, ffn] = [c.stack.hidden, c.stack.ffn].map(|n| n as usize);
        let part = |name: &str| self.at(l, &format!("moe.{name}"));
        let score: Vec<f32> = lin(part("router"), x).into_iter().map(sigmoid).collect();
        let mut order: Vec<usize> = (0..score.len()).collect();
        let ranked = |e: usize| score[e] + part("router_bias")[e];
        order.sort_by(|&a, &b| ranked(b).total_cmp(&ranked(a)));
        order.truncate(c.top_k as usize);
        let sum: f32 = order.iter().map(|&e| score[e]).sum();
        let capped = |v: f32, cap: f32| cap * (v / cap).tanh();
        let mut out = vec![0.0; h];
        for e in order {
            let of =
                |name: &str, n: usize| &self.at(l, &format!("moe.experts.{name}"))[e * n..][..n];
            let (gate, up) = (lin(of("gate", ffn * h), x), lin(of("up", ffn * h), x));
            let inner: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| {
                    capped(g, c.mlp_gate_softcap) * sigmoid(g) * capped(u, c.mlp_up_softcap)
                })
                .collect();
            let weight = c.route_scale * score[e] / sum;
            for (o, d) in out.iter_mut().zip(lin(of("down", ffn * h), &inner)) {
                *o += weight * d;
            }
        }
        out
    }

    fn inputs(&self, l: usize, states: &[Mat], h: &Mat, msgs: Option<&[Mat; 4]>) -> [Mat; 3] {
        let (glob, eps) = (self.c.global[l], self.c.eps);
        let x = if l > 0 {
            self.attn_res(states, h, self.at(l, "attn_query"))
        } else {
            vec![h.clone()]
        };
        [("q", 0), ("k", 1), ("v", 2)].map(|(name, i)| {
            let side = &x[i.min(x.len() - 1)];
            let gated = match msgs {
                Some(m4) => self.gate(l, name, side, &m4[i]),
                None => side.clone(),
            };
            let norm = if glob {
                format!("{name}_norm")
            } else {
                "attn_norm".into()
            };
            let gain = self.at(l, &norm);
            gated.iter().map(|r| rms_norm(r, gain, eps)).collect()
        })
    }

    fn layer(&self, l: usize, states: &mut Vec<Mat>, h: &mut Mat, msgs: Option<&[Mat; 4]>) {
        let c = &self.c;
        let add = |a: &Mat, b: &Mat| -> Mat {
            let row =
                |(x, y): (&Vec<f32>, &Vec<f32>)| x.iter().zip(y).map(|(p, q)| p + q).collect();
            a.iter().zip(b).map(row).collect()
        };
        let [qi, ki, vi] = self.inputs(l, states, h, msgs);
        let att = self.attention(l, [&qi, &ki, &vi]);
        let a = self.static_conv(l, "attn_sconv", &att);
        let mid = if (l as u64).is_multiple_of(c.attn_res_block) {
            states.push(h.clone());
            a
        } else {
            add(h, &a)
        };
        let mut x = self
            .attn_res(states, &mid, self.at(l, "mlp_query"))
            .remove(0);
        if let Some(m4) = msgs {
            x = self.gate(l, "mlp", &x, &m4[3]);
        }
        let gain = self.at(l, "mlp_norm");
        let moe = |r: &Vec<f32>| self.moe(l, &rms_norm(r, gain, c.eps));
        let out: Mat = x.iter().map(moe).collect();
        *h = add(&mid, &self.static_conv(l, "mlp_sconv", &out));
    }

    /// Logits of one sequence from position zero.
    fn logits(&self, tokens: &[u32]) -> Mat {
        self.logits_taps(tokens, &[]).0
    }

    /// Logits and requested 1-based virtual-layer taps of one sequence.
    fn logits_taps(&self, tokens: &[u32], taps: &[u64]) -> (Mat, Vec<Mat>) {
        let c = &self.c;
        let [width, layers] = [c.stack.hidden, c.stack.layers].map(|n| n as usize);
        let [start, end] = [c.loop_start, c.loop_end].map(|n| n as usize);
        let embed = |&t: &u32| {
            let row = &self.top("embed")[t as usize * width..][..width];
            rms_norm(row, self.top("embed_norm"), c.eps)
        };
        let mut h: Mat = tokens.iter().map(embed).collect();
        let mut states = Vec::new();
        let mut taken: Vec<Option<Mat>> = vec![None; taps.len()];
        let mut record = |at: u64, x: &Mat| {
            for (slot, &want) in taken.iter_mut().zip(taps) {
                if want == at {
                    *slot = Some(x.clone());
                }
            }
        };
        let mut v = 0u64;
        for l in 0..start {
            record(v + 1, &h);
            self.layer(l, &mut states, &mut h, None);
            v += 1;
        }
        let (pre_h, pre_states) = (h.clone(), states.clone());
        for l in start..end {
            record(v + 1, &h);
            self.layer(l, &mut states, &mut h, None);
            v += 1;
        }
        for _ in 1..c.loop_passes {
            let prev = states.split_off(pre_states.len() + 1);
            assert!(!prev.is_empty(), "cross-pass needs multiple saved states");
            let prev_h = std::mem::replace(&mut h, pre_h.clone());
            states = pre_states.clone();
            for (j, l) in (start..end).enumerate() {
                let two = |name: &str| {
                    let query = &self.top(name)[2 * j * width..][..2 * width];
                    self.attn_res(&prev, &prev_h, query)
                };
                let [q, mlp] = <[Mat; 2]>::try_from(two("cross_pass_queries")).unwrap();
                let [k, v_msg] = <[Mat; 2]>::try_from(two("cross_pass_kv_queries")).unwrap();
                record(v + 1, &h);
                self.layer(l, &mut states, &mut h, Some(&[q, k, v_msg, mlp]));
                v += 1;
            }
        }
        for l in end..layers {
            record(v + 1, &h);
            self.layer(l, &mut states, &mut h, None);
            v += 1;
        }
        let x = self
            .attn_res(&states, &h, self.top("output_query"))
            .remove(0);
        let final_h: Mat = x
            .iter()
            .map(|r| rms_norm(r, self.top("norm"), c.eps))
            .collect();
        record(c.n_virtual_layers() as u64 + 1, &final_h);
        let cap = c.final_logit_softcap.unwrap();
        let head = &self.top("head")[..c.unpadded_vocab as usize * width];
        let token = |r: &Vec<f32>| {
            let scores = lin(head, r);
            scores.iter().map(|z| cap * (z / cap).tanh()).collect()
        };
        let logits = final_h.iter().map(token).collect();
        let out_taps = taken.into_iter().map(|t| t.expect("missing tap")).collect();
        (logits, out_taps)
    }
}

fn filled(g: &Graph) -> Vec<Tensor> {
    weights_with(g, &mut Noise(7), |w| {
        let last = w.path.last().map(|s| format!("{s:?}")).unwrap_or_default();
        if last.contains("norm") || last.contains("clip") {
            (1.0, 0.2)
        } else {
            (0.0, 0.4)
        }
    })
}

fn tokens(seq: u32, n: usize) -> Vec<u32> {
    (0..n as u32)
        .map(|t| (seq * 17 + t * 7 + t * t) % 60)
        .collect()
}

fn worst(got: &[f32], want: &Mat) -> f32 {
    let flat: Vec<f32> = want.iter().flatten().copied().collect();
    assert_eq!(got.len(), flat.len());
    max_abs_diff(got, &flat)
}

#[test]
fn forward_matches_reference() {
    let c = Config::small();
    let g = program::<Plain>(&c);
    let ws = filled(&g);
    let reference = Ref::new(&c, &g, &ws);
    let n = 12;
    let ids: Vec<u32> = (0..2).flat_map(|s| tokens(s, n)).collect();
    let pos: Vec<u32> = (0..2).flat_map(|_| 0..n as u32).collect();
    let feeds = [Tensor::u32(vec![2, n], ids), Tensor::u32(vec![2, n], pos)];
    let out = run(&g, &ws, 0, &feeds).unwrap();
    let got = out[0].floats().unwrap();
    let want: Mat = (0..2)
        .flat_map(|s| reference.logits(&tokens(s, n)))
        .collect();
    let err = worst(got, &want);
    assert!(err <= 1e-4, "forward off by {err}");
}

#[test]
fn step_matches_reference() {
    let c = Config::small();
    let g = stepper::<Plain>(&c);
    let ws = filled(&g);
    let reference = Ref::new(&c, &g, &ws);
    let n = 12;
    let want: Vec<Mat> = (0..2).map(|s| reference.logits(&tokens(s, n))).collect();
    let mut store = Store::default();
    // Uneven launches, the two slots interleaved.
    let launches: [&[(u32, usize)]; 5] = [
        &[(0, 0), (0, 1), (0, 2), (1, 0)],
        &[(1, 1), (0, 3), (1, 2), (1, 3), (1, 4)],
        &[(0, 4), (0, 5), (0, 6), (0, 7), (1, 5), (1, 6)],
        &[(0, 8), (1, 7), (0, 9), (1, 8), (1, 9), (0, 10)],
        &[(0, 11), (1, 10), (1, 11)],
    ];
    for rows in launches {
        let column = |f: &dyn Fn(u32, usize) -> u32| {
            Tensor::u32(
                vec![rows.len()],
                rows.iter().map(|&(s, t)| f(s, t)).collect(),
            )
        };
        let feeds = [
            column(&|s, t| tokens(s, n)[t]),
            column(&|_, t| t as u32),
            column(&|s, _| s),
        ];
        let out = run_kept(&g, &ws, &mut store, 0, &feeds).unwrap();
        let logits = out.iter().rev().find_map(|t| t.floats().ok()).unwrap();
        let rows: Mat = rows
            .iter()
            .map(|&(s, t)| want[s as usize][t].clone())
            .collect();
        let err = worst(logits, &rows);
        assert!(err <= 1e-4, "step off by {err}");
    }
}

fn metal() -> Platform {
    Platform::new(Asked {
        backend: "metal",
        arch: "apple9".into(),
        name: "apple9".into(),
        driver: String::new(),
        limits: tessera_gpukit::Limits::assumed(),
        units: 0,
        bandwidth: 0.0,
        integrated: true,
        memory: 0,
    })
}

fn mixed_pins() -> tessera_lower::Pins {
    let mixed = tessera_lower::form::named("trellis_mix_pmcgx").unwrap();
    ["gate", "up", "down"]
        .into_iter()
        .fold(tessera_lower::Pins::default(), |p, s| {
            p.pin(&format!("*.{s}"), mixed)
        })
}

/// Experts at mixed widths take fast CUDA and Metal launches.
#[test]
fn mixed_experts_fast() {
    let small = Config::small();
    let wide = Config {
        stack: tessera_models_core::Stack::sized([64, 128, small.stack.layers, 4, 4, 128], 2, 16),
        ..small
    };
    let g = stepper::<Coded>(&wide);
    let pins = mixed_pins();
    let cuda = Platform::new(Asked {
        backend: "cuda",
        arch: "sm_120".into(),
        name: "NVIDIA RTX PRO 6000".into(),
        driver: String::new(),
        limits: tessera_gpukit::Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            ..tessera_gpukit::Limits::assumed()
        },
        units: 188,
        bandwidth: 1792e9,
        integrated: false,
        memory: 96 << 30,
    });
    for (plat, want) in [(cuda, "ptr_pmcgx_t"), (metal(), "tm_pickmix_pmcgx_t")] {
        let device = Device::guess(&host()).on(plat).pinned(pins.clone());
        let plan = lower(&g, 0, &[(Seqs, 2), (Rows, 4), (Context, 16)], &device).unwrap();
        let fast = |s: &&tessera_lower::Step| matches!(s.kernel.source(), tessera_lower::Source::Fixed { entry, .. } if entry == want);
        let count = plan.steps.iter().filter(fast).count() as u64;
        assert!(count >= 3 * wide.stack.layers && count.is_multiple_of(3));
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(!names.iter().any(|n| n.ends_with("picked")), "{names:?}");
    }
}

/// Metal lowering compacts independent ops into concurrent waves.
#[test]
fn metal_waves_compact() {
    use tessera_lower::{assign, assign_waves, schedule, schedule_waves, select};
    use tessera_steps::hazard::{hazards, overlaps};

    let g = stepper::<Coded>(&Config::mini(1, 4096));
    let mut m4 = metal();
    (m4.name, m4.units, m4.bandwidth, m4.memory) = ("Apple M4 Pro".into(), 20, 273.0, 64 << 30);
    let device = Device::guess(&host()).on(m4).pinned(mixed_pins());
    let count_barriers = |plan: &tessera_lower::Plan| -> usize {
        let mut kept = vec![false; plan.buffers.len()];
        for (_, slot) in &plan.kept {
            kept[slot.buffer as usize] = true;
        }
        let step_haz = |a: &tessera_lower::Step, b: &tessera_lower::Step| {
            hazards(a, b, false)
                || a.reads
                    .iter()
                    .any(|&x| kept[x.buffer as usize] && b.reads.iter().any(|&y| overlaps(x, y)))
        };
        let (mut ws, mut barriers) = (0usize, 0usize);
        for i in 1..plan.steps.len() {
            if (ws..i).any(|j| step_haz(&plan.steps[j], &plan.steps[i])) {
                barriers += 1;
                ws = i;
            }
        }
        barriers
    };
    for rows in [1u64, 256] {
        let picked = select(&g, 0, &[(Seqs, 1), (Rows, rows), (Context, 4096)], &device).unwrap();
        let b_base = count_barriers(&assign(&picked, &schedule(&picked)));
        let b_wave = count_barriers(&assign_waves(&picked, &schedule_waves(&picked)));
        assert!(b_wave * 5 < b_base * 4, "drop: {b_base} -> {b_wave}");
    }
}

/// Block states join once, not once per reader.
#[test]
fn states_join_once() {
    let g = stepper::<Coded>(&Config::mini(1, 4096));
    let device = Device::guess(&host()).on(metal()).pinned(mixed_pins());
    let plan = lower(&g, 0, &[(Seqs, 1), (Rows, 1), (Context, 4096)], &device).unwrap();
    let joins = plan
        .steps
        .iter()
        .filter(|s| s.kernel.name().starts_with("join"))
        .count();
    assert!(joins < 250 && plan.steps.len() < 3900);
}

/// Virtual-layer and final-norm taps match the scalar reference.
#[test]
fn virtual_taps() {
    let mut c = Config::small();
    // 0-based [0, 2, 6, 10, 16]: prelude, passes, final norm.
    c.stack.taps = vec![1, 3, 7, 11, 17];
    let g = stepper::<Plain>(&c);
    let ws = filled(&g);
    let reference = Ref::new(&c, &g, &ws);
    let seq = tokens(0, 4);
    let (want_logits, want_taps) = reference.logits_taps(&seq, &c.stack.taps);
    assert_eq!(want_taps[1], want_taps[2], "pass-1 must reset to pre_h");
    let feeds = [
        Tensor::u32(vec![4], seq),
        Tensor::u32(vec![4], (0..4).collect()),
        Tensor::u32(vec![4], vec![0; 4]),
    ];
    let mut store = Store::default();
    let out = run_kept(&g, &ws, &mut store, 0, &feeds).unwrap();
    let roles: Vec<Role> = g.entries[0].outputs.iter().map(|o| o.role).collect();
    let tap_i = roles.iter().position(|&r| r == Role::Taps).unwrap();
    let log_i = roles.iter().position(|&r| r == Role::Logits).unwrap();
    let h = c.stack.hidden as usize;
    assert_eq!(out[tap_i].shape, vec![4, 5 * h]);
    assert!(worst(out[log_i].floats().unwrap(), &want_logits) <= 1e-4);
    let want_concat: Mat = (0..4)
        .map(|row| {
            want_taps
                .iter()
                .flat_map(|t| t[row].iter().copied())
                .collect()
        })
        .collect();
    let err = worst(out[tap_i].floats().unwrap(), &want_concat);
    assert!(err <= 1e-4, "virtual taps off by {err}");
}

/// DFlash2 valid_vocab, embed_norm, inclusive target_layer_ids, and after_correction softcap.
#[test]
fn dflash_selector() {
    let target = dflash::TargetSpec {
        vocab: 64,
        hidden: 32,
        layers: 16,
        tied: true,
    };
    let parse = |ids: &[u64], valid: u64, cap: Option<f32>, mode: Option<&str>| {
        let mut df: serde_json::Value = serde_json::from_str(
            r#"{"block_size":4,"mask_token_id":0,"selector_rank":8,"selector_top_k":4,"embed_norm":true}"#,
        )
        .unwrap();
        df["target_layer_ids"] = json!(ids);
        df["valid_vocab"] = json!(valid);
        if let Some(v) = cap {
            df["final_logit_softcapping"] = json!(v);
        }
        if let Some(m) = mode {
            df["selector_softcap_mode"] = json!(m);
        }
        let mut root: serde_json::Value = serde_json::from_str(
            r#"{"num_hidden_layers":1,"num_attention_heads":4,"head_dim":8,"intermediate_size":64,"num_key_value_heads":2,"rope_theta":10000,"rms_norm_eps":1e-6,"num_target_layers":16}"#,
        )
        .unwrap();
        root["dflash_config"] = df;
        let offers = [Offered::value("df", root)];
        let mut k = Keys::new(&offers);
        (dflash::Config::read(&mut k, &target, 1, 16), k.finish())
    };
    assert!(parse(&[2, 6, 10, 17], 60, Some(30.0), None).1.is_err());
    assert!(parse(&[2, 6, 10, 16], 65, Some(30.0), None).1.is_err());
    let (cfg_after, ok) = parse(&[2, 6, 10, 16], 60, Some(30.0), Some("after_correction"));
    ok.unwrap();
    assert_eq!(cfg_after.tap_layers(), [3, 7, 11, 17]);
    assert!(
        cfg_after.valid_vocab == Some(60)
            && cfg_after.embed_norm
            && cfg_after.softcap_after_correction
    );
    let (cfg_before, ok) = parse(&[2, 6, 10, 16], 60, Some(30.0), Some("before_correction"));
    ok.unwrap();
    let (cfg_none, ok) = parse(&[2, 6, 10, 16], 60, None, None);
    ok.unwrap();

    let g_after = dflash::stepper::<QkNorm>(&cfg_after);
    let g_before = dflash::stepper::<QkNorm>(&cfg_before);
    let g_none = dflash::stepper::<QkNorm>(&cfg_none);
    let w_shape = |path: &[&str]| -> Vec<u64> {
        let want: Vec<PathSeg> = path.iter().map(|&s| PathSeg::Field(s.into())).collect();
        let w = g_after.weights.iter().find(|w| w.path == want).unwrap();
        w.ty.shape
            .0
            .iter()
            .map(|d| d.value(&g_after.dims, &|_| None).unwrap())
            .collect()
    };
    assert_eq!(w_shape(&["embed_norm"]), [32]);
    assert_eq!(
        w_shape(&["candidate_selector", "predecessor_codebook"]),
        [60, 8]
    );
    assert_eq!(
        w_shape(&["candidate_selector", "successor_codebook"]),
        [60, 8]
    );

    let ws = weights_with(&g_after, &mut Noise(11), |w| {
        if w.path
            .last()
            .map(|p| format!("{p:?}"))
            .unwrap_or_default()
            .contains("norm")
        {
            (1.0, 0.2)
        } else {
            (0.0, 2.5)
        }
    });
    let taps_in: Vec<f32> = (0..2 * 4 * 32)
        .map(|i| ((i % 13) as f32 - 6.0) * 0.2)
        .collect();
    let feeds = [
        Tensor::u32(vec![4], vec![1, 0, 0, 0]),
        Tensor::u32(vec![4], vec![2, 3, 4, 5]),
        Tensor::u32(vec![4], vec![0; 4]),
        Tensor::u32(vec![4], vec![5; 4]),
        Tensor::f32(vec![2, 4 * 32], taps_in),
        Tensor::u32(vec![6], vec![0, 1, 2, 3, 4, 5]),
        Tensor::u32(vec![6], vec![0; 6]),
    ];
    let run_one = |g: &Graph| run_kept(g, &ws, &mut Store::default(), 0, &feeds).unwrap();
    let (out_after, out_before, out_none) =
        (run_one(&g_after), run_one(&g_before), run_one(&g_none));
    assert_eq!(out_after[2].shape, [3, 60]);
    assert!(
        out_before[1]
            .floats()
            .unwrap()
            .iter()
            .any(|&v| v.abs() > 30.0)
    );
    for (&a, &raw) in out_after[1]
        .floats()
        .unwrap()
        .iter()
        .zip(out_none[1].floats().unwrap())
    {
        assert!((a - 30.0 * (raw / 30.0).tanh()).abs() <= 1e-4);
    }
}

#[test]
fn inkling2_splice_runs() {
    let text_cfg = Config::small();
    let mut mm_cfg = Config::small();
    mm_cfg.multimodal = true;

    let tg = stepper::<Plain>(&text_cfg);
    let mg = stepper::<Plain>(&mm_cfg);
    let pg = program::<Plain>(&mm_cfg);
    assert_eq!(tg.weights.len(), mg.weights.len());
    assert_eq!(pg.weights.len(), mg.weights.len());

    let mut rng = Noise(17);
    let ws = weights(&tg, &mut rng);

    let toks = Tensor::u32(vec![3], vec![2, 5, 7]);
    let pos = Tensor::u32(vec![3], vec![0, 1, 2]);
    let slots = Tensor::u32(vec![3], vec![0, 0, 0]);
    let vis_zero = Tensor::f32(
        vec![3, text_cfg.stack.hidden as usize],
        vec![0.0; 3 * text_cfg.stack.hidden as usize],
    );
    let mask_all_text = Tensor::f32(vec![3, 1], vec![1.0, 1.0, 1.0]);

    let want = run_kept(
        &tg,
        &ws,
        &mut Store::default(),
        0,
        &[toks.clone(), pos.clone(), slots.clone()],
    )
    .unwrap();
    let got = run_kept(
        &mg,
        &ws,
        &mut Store::default(),
        0,
        &[
            toks.clone(),
            pos.clone(),
            slots.clone(),
            vis_zero.clone(),
            mask_all_text.clone(),
        ],
    )
    .unwrap();
    let diff = max_abs_diff(got[1].floats().unwrap(), want[1].floats().unwrap());
    assert!(diff < 1e-6, "multimodal mask=1 parity diff {diff}");

    let vis_inj = Tensor::f32(
        vec![3, text_cfg.stack.hidden as usize],
        (0..3 * text_cfg.stack.hidden as usize)
            .map(|i| if (16..32).contains(&i) { 0.35 } else { 0.0 })
            .collect(),
    );
    let mask_inj = Tensor::f32(vec![3, 1], vec![1.0, 0.0, 1.0]);
    let inj_interp = run_kept(
        &mg,
        &ws,
        &mut Store::default(),
        0,
        &[
            toks.clone(),
            pos.clone(),
            slots.clone(),
            vis_inj.clone(),
            mask_inj.clone(),
        ],
    )
    .unwrap();
    assert!(
        max_abs_diff(inj_interp[1].floats().unwrap(), want[1].floats().unwrap()) > 1e-2,
        "visual injection must affect logits"
    );

    let whole = [(Seqs, 2), (Context, 16)];
    let ragged = [(Seqs, 2), (Rows, 3), (Context, 16)];
    for settings in runs() {
        let dev = Device::guess(&settings);
        lower(&pg, 0, &whole, &dev).unwrap();
        lower(&mg, 0, &ragged, &dev).unwrap();
    }
}

#[test]
fn tp2_shards_attention() {
    let cfg = Config::small();
    let (pg, sg, parts) = (
        program::<Plain>(&cfg),
        stepper::<Plain>(&cfg),
        Parts::even(2),
    );
    let sh_pg = shard_mode(&pg, &parts, &|_, _, _, _| true, true).unwrap();
    let sh_sg = shard_mode(&sg, &parts, &|_, _, _, _| true, true).unwrap();
    for (label, sh) in [("program", &sh_pg), ("stepper", &sh_sg)] {
        for w in &sh.graph.weights {
            let dot = PathSeg::dotted(&w.path);
            let Some((_, tail)) = dot.rsplit_once(".attn.") else {
                continue;
            };
            let is_rep = w.ty.placement == Placement::Replicated;
            assert_eq!(is_rep, tail == "rel_proj", "{label}: {dot} {:?}", sh.whole);
        }
    }
    let kv_sharded = sh_sg
        .graph
        .kept
        .iter()
        .filter(|k| matches!(k.placement, Placement::Split { axis: 2, .. }))
        .count();
    assert!(kv_sharded >= cfg.n_virtual_layers() * 4, "kv {kv_sharded}");
    let ws = filled(&pg);
    let feeds = [
        Tensor::u32(vec![1, 5], vec![1, 4, 7, 2, 9]),
        Tensor::u32(vec![1, 5], vec![0, 1, 2, 3, 4]),
    ];
    let want_pg = run(&pg, &ws, 0, &feeds).unwrap();
    let got_pg = run_ranks(&sh_pg.graph, &ws, 0, &feeds, 2).unwrap();
    assert!(max_abs_diff(got_pg[0].floats().unwrap(), want_pg[0].floats().unwrap()) < 1e-4);
    let ins = [
        Tensor::u32(vec![5], vec![1, 4, 7, 2, 9]),
        Tensor::u32(vec![5], vec![0, 1, 2, 3, 4]),
        Tensor::u32(vec![5], vec![0; 5]),
    ];
    let want_sg = run_kept(&sg, &ws, &mut Store::default(), 0, &ins).unwrap();
    let got_sg = run_ranks(&sh_sg.graph, &ws, 0, &ins, 2).unwrap();
    assert!(max_abs_diff(got_sg[1].floats().unwrap(), want_sg[1].floats().unwrap()) < 1e-4);
    let gpu = Platform {
        backend: "cuda".into(),
        name: "Test GPU".into(),
        units: 48,
        bandwidth: 2.73e11,
        ..Platform::assumed(Limits::assumed())
    };
    let dev = Device::default()
        .on(gpu)
        .zoned(Cluster::two("gpu0", "gpu1"))
        .ranked(vec![0, 1])
        .as_rank(0);
    let wired = sh_sg.graph.wired(DType::F32);
    for rows in [1u64, 16] {
        lower(&wired, 0, &[(Seqs, 2), (Rows, rows), (Context, 32)], &dev).unwrap();
    }
}
