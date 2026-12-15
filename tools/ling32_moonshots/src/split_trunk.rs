//! Exact causal split-trunk L0..47 draft and L48..71 batched flush.

use crate::math::{Rng, dot_f32};
use crate::trunk_state::{
    KdaState, Mat, MlaState, TrunkConfig, TrunkState, apply_rope, conv_batch, conv_step,
    diff_states, l2_head_norm, rms_norm, sigmoid, silu,
};
use tessera_models_moe::bailing::Mixing;

struct KdaWeights {
    norm: Vec<f32>,
    wq: Mat,
    wk: Mat,
    wv: Mat,
    wf: Mat,
    dt_bias: Vec<f32>,
    a_log: Vec<f32>,
    wb: Mat,
    wg: Mat,
    wo: Mat,
    conv_q: Vec<f32>,
    conv_k: Vec<f32>,
    conv_v: Vec<f32>,
}

struct MlaWeights {
    norm: Vec<f32>,
    wq_nope: Mat,
    wq_rope: Mat,
    wkv_a: Mat,
    wkr: Mat,
    wuk: Mat,
    wuv: Mat,
    wgate: Mat,
    wo: Mat,
}

struct FfnWeights {
    norm: Vec<f32>,
    w_gate: Mat,
    w_up: Mat,
    w_down: Mat,
}

enum MixerWeights {
    Kda(KdaWeights),
    Mla(MlaWeights),
}

struct LayerWeights {
    mixer: MixerWeights,
    ffn: FfnWeights,
}

/// 72-layer hybrid Ling-style model for state-invariance proof.
pub(crate) struct SplitTrunkModel {
    pub cfg: TrunkConfig,
    embed: Vec<Vec<f32>>,
    layers: Vec<LayerWeights>,
    final_norm: Vec<f32>,
    lm_head: Mat,
    exit_head: Mat,
}

impl SplitTrunkModel {
    pub(crate) fn random(cfg: TrunkConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let h = cfg.hidden;
        let qkv = cfg.heads * cfg.head_dim;
        let scale = 0.15f32 / (h as f32).sqrt();

        let mut embed = Vec::with_capacity(cfg.vocab);
        for _ in 0..cfg.vocab {
            let mut e = Vec::with_capacity(h);
            for _ in 0..h {
                e.push(rng.normal() * 0.4);
            }
            embed.push(e);
        }

        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let mixer = match cfg.mixer(l) {
                Mixing::Kda => {
                    let mut dt_bias = Vec::with_capacity(qkv);
                    for _ in 0..qkv {
                        dt_bias.push(rng.normal() * 0.3);
                    }
                    let mut a_log = Vec::with_capacity(cfg.heads);
                    for _ in 0..cfg.heads {
                        a_log.push(rng.normal() * 0.25);
                    }
                    let rand_taps = |r: &mut Rng| {
                        let mut v = Vec::with_capacity(qkv * cfg.conv_window);
                        for _ in 0..(qkv * cfg.conv_window) {
                            v.push(r.normal() * 0.25);
                        }
                        v
                    };
                    MixerWeights::Kda(KdaWeights {
                        norm: vec![1.0f32; h],
                        wq: Mat::random(&mut rng, qkv, h, scale),
                        wk: Mat::random(&mut rng, qkv, h, scale),
                        wv: Mat::random(&mut rng, qkv, h, scale),
                        wf: Mat::random(&mut rng, qkv, h, scale),
                        dt_bias,
                        a_log,
                        wb: Mat::random(&mut rng, cfg.heads, h, scale),
                        wg: Mat::random(&mut rng, qkv, h, scale),
                        wo: Mat::random(&mut rng, h, qkv, scale),
                        conv_q: rand_taps(&mut rng),
                        conv_k: rand_taps(&mut rng),
                        conv_v: rand_taps(&mut rng),
                    })
                }
                Mixing::Mla => MixerWeights::Mla(MlaWeights {
                    norm: vec![1.0f32; h],
                    wq_nope: Mat::random(&mut rng, cfg.heads * cfg.nope, h, scale),
                    wq_rope: Mat::random(&mut rng, cfg.heads * cfg.rope, h, scale),
                    wkv_a: Mat::random(&mut rng, cfg.kv_latent, h, scale),
                    wkr: Mat::random(&mut rng, cfg.rope, h, scale),
                    wuk: Mat::random(&mut rng, cfg.heads * cfg.nope, cfg.kv_latent, scale),
                    wuv: Mat::random(&mut rng, cfg.heads * cfg.head_dim, cfg.kv_latent, scale),
                    wgate: Mat::random(&mut rng, cfg.heads, h, scale),
                    wo: Mat::random(&mut rng, h, qkv, scale),
                }),
            };

            let ffn = FfnWeights {
                norm: vec![1.0f32; h],
                w_gate: Mat::random(&mut rng, cfg.ffn, h, scale),
                w_up: Mat::random(&mut rng, cfg.ffn, h, scale),
                w_down: Mat::random(&mut rng, h, cfg.ffn, scale),
            };
            layers.push(LayerWeights { mixer, ffn });
        }

        let lm_head = Mat::random(&mut rng, cfg.vocab, h, 0.35);
        // Perturbed exit probe induces realistic draft mismatches.
        let mut exit_data = lm_head.data.clone();
        for v in &mut exit_data {
            *v += rng.normal() * 0.08;
        }
        let exit_head = Mat {
            rows: cfg.vocab,
            cols: h,
            data: exit_data,
        };

        Self {
            cfg,
            embed,
            layers,
            final_norm: vec![1.0f32; h],
            lm_head,
            exit_head,
        }
    }

    pub(crate) fn fresh_state(&self) -> TrunkState {
        TrunkState::new(&self.cfg)
    }

    fn step_layer(&self, l: usize, x: &[f32], pos: usize, state: &mut TrunkState) -> Vec<f32> {
        let lw = &self.layers[l];
        let attn = match &lw.mixer {
            MixerWeights::Kda(kw) => {
                let st = state.kda[l].as_mut().expect("kda state");
                self.kda_step(kw, x, st)
            }
            MixerWeights::Mla(mw) => {
                let st = state.mla[l].as_mut().expect("mla state");
                self.mla_step(mw, x, pos, st)
            }
        };
        let mut mid = vec![0.0f32; self.cfg.hidden];
        for d in 0..self.cfg.hidden {
            mid[d] = x[d] + attn[d];
        }
        let ffn_out = self.ffn_step(&lw.ffn, &mid);
        for d in 0..self.cfg.hidden {
            mid[d] += ffn_out[d];
        }
        mid
    }

    /// Batched layer pass using Chunked WY KDA or Batched MLA.
    fn batch_layer(
        &self,
        l: usize,
        xs: &[Vec<f32>],
        positions: &[usize],
        state: &mut TrunkState,
        accept: usize,
    ) -> Vec<Vec<f32>> {
        let lw = &self.layers[l];
        let attns = match &lw.mixer {
            MixerWeights::Kda(kw) => {
                let st = state.kda[l].as_mut().expect("kda state");
                self.kda_batch_wy(kw, xs, st, accept)
            }
            MixerWeights::Mla(mw) => {
                let st = state.mla[l].as_mut().expect("mla state");
                self.mla_batch(mw, xs, positions, st, accept)
            }
        };
        let mut outs = Vec::with_capacity(xs.len());
        for i in 0..xs.len() {
            let mut mid = vec![0.0f32; self.cfg.hidden];
            for d in 0..self.cfg.hidden {
                mid[d] = xs[i][d] + attns[i][d];
            }
            let ffn_out = self.ffn_step(&lw.ffn, &mid);
            for d in 0..self.cfg.hidden {
                mid[d] += ffn_out[d];
            }
            outs.push(mid);
        }
        outs
    }

    fn kda_step(&self, kw: &KdaWeights, x: &[f32], st: &mut KdaState) -> Vec<f32> {
        let h_in = rms_norm(x, &kw.norm, self.cfg.eps);
        let rq = kw.wq.mul_vec(&h_in);
        let rk = kw.wk.mul_vec(&h_in);
        let rv = kw.wv.mul_vec(&h_in);

        let mut q = conv_step(&rq, &kw.conv_q, &mut st.conv[0], self.cfg.conv_window);
        let mut k = conv_step(&rk, &kw.conv_k, &mut st.conv[1], self.cfg.conv_window);
        let v = conv_step(&rv, &kw.conv_v, &mut st.conv[2], self.cfg.conv_window);
        let d_f = self.cfg.head_dim as f32;
        l2_head_norm(&mut q, self.cfg.heads, self.cfg.head_dim, 1.0);
        l2_head_norm(
            &mut k,
            self.cfg.heads,
            self.cfg.head_dim,
            d_f.sqrt().recip(),
        );

        let fb = kw.wf.mul_vec(&h_in);
        let beta_raw = kw.wb.mul_vec(&h_in);
        let gate_z = kw.wg.mul_vec(&h_in);

        let heads = self.cfg.heads;
        let dim = self.cfg.head_dim;
        let mut o_all = vec![0.0f32; heads * dim];

        for (hd, &b_raw) in beta_raw.iter().enumerate() {
            let a_exp = kw.a_log[hd].exp();
            let beta = sigmoid(b_raw);
            let base = hd * dim;
            let mut g_vec = vec![0.0f32; dim];
            for i in 0..dim {
                let dec = self.cfg.gate_lower_bound
                    * sigmoid(a_exp * (fb[base + i] + kw.dt_bias[base + i]));
                g_vec[i] = dec.exp();
            }

            let s = &mut st.s[hd];
            for i in 0..dim {
                let gi = g_vec[i];
                for j in 0..dim {
                    s[i * dim + j] *= gi;
                }
            }

            let mut u = vec![0.0f32; dim];
            for j in 0..dim {
                let mut proj = 0.0f32;
                for i in 0..dim {
                    proj += s[i * dim + j] * k[base + i];
                }
                u[j] = beta * (v[base + j] - proj);
            }
            for i in 0..dim {
                let ki = k[base + i];
                for j in 0..dim {
                    s[i * dim + j] += ki * u[j];
                }
            }

            for j in 0..dim {
                let mut acc = 0.0f32;
                for i in 0..dim {
                    acc += s[i * dim + j] * q[base + i];
                }
                o_all[base + j] = (acc / d_f) * sigmoid(gate_z[base + j]);
            }
        }

        kw.wo.mul_vec(&o_all)
    }

    /// Exact Chunked Vector-Decay WY KDA (LS-09 Theorem C1).
    fn kda_batch_wy(
        &self,
        kw: &KdaWeights,
        xs: &[Vec<f32>],
        st: &mut KdaState,
        accept: usize,
    ) -> Vec<Vec<f32>> {
        let m = xs.len();
        let heads = self.cfg.heads;
        let dim = self.cfg.head_dim;
        let d_f = dim as f32;

        let mut rqs = Vec::with_capacity(m);
        let mut rks = Vec::with_capacity(m);
        let mut rvs = Vec::with_capacity(m);
        let mut fbs = Vec::with_capacity(m);
        let mut betas = Vec::with_capacity(m);
        let mut zs = Vec::with_capacity(m);

        for x in xs {
            let h_in = rms_norm(x, &kw.norm, self.cfg.eps);
            rqs.push(kw.wq.mul_vec(&h_in));
            rks.push(kw.wk.mul_vec(&h_in));
            rvs.push(kw.wv.mul_vec(&h_in));
            fbs.push(kw.wf.mul_vec(&h_in));
            betas.push(kw.wb.mul_vec(&h_in));
            zs.push(kw.wg.mul_vec(&h_in));
        }

        let mut qs = conv_batch(
            &rqs,
            &kw.conv_q,
            &mut st.conv[0],
            self.cfg.conv_window,
            accept,
        );
        let mut ks = conv_batch(
            &rks,
            &kw.conv_k,
            &mut st.conv[1],
            self.cfg.conv_window,
            accept,
        );
        let vs = conv_batch(
            &rvs,
            &kw.conv_v,
            &mut st.conv[2],
            self.cfg.conv_window,
            accept,
        );
        for t in 0..m {
            l2_head_norm(&mut qs[t], heads, dim, 1.0);
            l2_head_norm(&mut ks[t], heads, dim, d_f.sqrt().recip());
        }

        let mut o_rows = vec![vec![0.0f32; heads * dim]; m];

        for (hd, &a_val) in kw.a_log.iter().enumerate() {
            let a_exp = a_val.exp();
            let base = hd * dim;
            let s0 = &st.s[hd];

            // Non-positive cumulative log-decays guarantee `exp(C_t - C_j) <= 1`.
            let mut cum = vec![vec![0.0f64; dim]; m];
            for t in 0..m {
                for i in 0..dim {
                    let dec = f64::from(
                        self.cfg.gate_lower_bound
                            * sigmoid(a_exp * (fbs[t][base + i] + kw.dt_bias[base + i])),
                    );
                    cum[t][i] = if t == 0 { dec } else { cum[t - 1][i] + dec };
                }
            }

            // Solve unit lower-triangular `(I + L) U = RHS`.
            let mut u_mat = vec![vec![0.0f64; dim]; m];
            for t in 0..m {
                let beta = f64::from(sigmoid(betas[t][hd]));
                let mut rhs = vec![0.0f64; dim];
                for j in 0..dim {
                    let mut proj = 0.0f64;
                    for i in 0..dim {
                        let gam0 = cum[t][i].exp();
                        proj += gam0 * f64::from(s0[i * dim + j]) * f64::from(ks[t][base + i]);
                    }
                    rhs[j] = beta * (f64::from(vs[t][base + j]) - proj);
                }

                for r in 0..t {
                    let mut l_tr = 0.0f64;
                    for i in 0..dim {
                        let gam = (cum[t][i] - cum[r][i]).exp();
                        l_tr += f64::from(ks[t][base + i]) * gam * f64::from(ks[r][base + i]);
                    }
                    let coeff = beta * l_tr;
                    for j in 0..dim {
                        rhs[j] -= coeff * u_mat[r][j];
                    }
                }
                u_mat[t] = rhs;
            }

            // Compute outputs `O = (Q_tilde S_0 + M U) / d`.
            for t in 0..m {
                let mut out_t = vec![0.0f64; dim];
                for j in 0..dim {
                    let mut acc = 0.0f64;
                    for i in 0..dim {
                        let gam0 = cum[t][i].exp();
                        acc += gam0 * f64::from(s0[i * dim + j]) * f64::from(qs[t][base + i]);
                    }
                    out_t[j] = acc;
                }
                for r in 0..=t {
                    let mut m_tr = 0.0f64;
                    for i in 0..dim {
                        let gam = (cum[t][i] - cum[r][i]).exp();
                        m_tr += f64::from(qs[t][base + i]) * gam * f64::from(ks[r][base + i]);
                    }
                    for j in 0..dim {
                        out_t[j] += m_tr * u_mat[r][j];
                    }
                }
                for j in 0..dim {
                    o_rows[t][base + j] = ((out_t[j] as f32) / d_f) * sigmoid(zs[t][base + j]);
                }
            }

            // Commit exact rank-`accept` state update `S_a`.
            if accept > 0 {
                let a = accept - 1;
                let s_dst = &mut st.s[hd];
                for i in 0..dim {
                    let gam0 = cum[a][i].exp();
                    for j in 0..dim {
                        let mut val = gam0 * f64::from(s_dst[i * dim + j]);
                        for r in 0..=a {
                            let gam = (cum[a][i] - cum[r][i]).exp();
                            val += gam * f64::from(ks[r][base + i]) * u_mat[r][j];
                        }
                        s_dst[i * dim + j] = val as f32;
                    }
                }
            }
        }

        o_rows.iter().map(|o| kw.wo.mul_vec(o)).collect()
    }

    fn mla_step(&self, mw: &MlaWeights, x: &[f32], pos: usize, st: &mut MlaState) -> Vec<f32> {
        let h_in = rms_norm(x, &mw.norm, self.cfg.eps);
        let q_nope = mw.wq_nope.mul_vec(&h_in);
        let q_rope_raw = mw.wq_rope.mul_vec(&h_in);
        let c_kv = mw.wkv_a.mul_vec(&h_in);
        let k_pe = apply_rope(&mw.wkr.mul_vec(&h_in), pos);
        let gates = mw.wgate.mul_vec(&h_in);

        st.c_kv.push(c_kv);
        st.k_pe.push(k_pe);
        let seq_len = st.c_kv.len();
        self.mla_attend(
            mw,
            &q_nope,
            &q_rope_raw,
            &gates,
            pos,
            &st.c_kv,
            &st.k_pe,
            seq_len,
        )
    }

    /// Batched causal Gated MLA committing `accept` KV rows.
    fn mla_batch(
        &self,
        mw: &MlaWeights,
        xs: &[Vec<f32>],
        positions: &[usize],
        st: &mut MlaState,
        accept: usize,
    ) -> Vec<Vec<f32>> {
        let base_len = st.c_kv.len();
        let mut all_ckv = st.c_kv.clone();
        let mut all_kpe = st.k_pe.clone();
        let mut q_nopes = Vec::with_capacity(xs.len());
        let mut q_ropes = Vec::with_capacity(xs.len());
        let mut gates_all = Vec::with_capacity(xs.len());

        for (i, x) in xs.iter().enumerate() {
            let h_in = rms_norm(x, &mw.norm, self.cfg.eps);
            q_nopes.push(mw.wq_nope.mul_vec(&h_in));
            q_ropes.push(mw.wq_rope.mul_vec(&h_in));
            gates_all.push(mw.wgate.mul_vec(&h_in));
            all_ckv.push(mw.wkv_a.mul_vec(&h_in));
            all_kpe.push(apply_rope(&mw.wkr.mul_vec(&h_in), positions[i]));
        }

        let mut outs = Vec::with_capacity(xs.len());
        for i in 0..xs.len() {
            let ctx = base_len + i + 1;
            outs.push(self.mla_attend(
                mw,
                &q_nopes[i],
                &q_ropes[i],
                &gates_all[i],
                positions[i],
                &all_ckv,
                &all_kpe,
                ctx,
            ));
        }

        for i in 0..accept {
            st.c_kv.push(all_ckv[base_len + i].clone());
            st.k_pe.push(all_kpe[base_len + i].clone());
        }
        outs
    }

    #[allow(clippy::too_many_arguments)]
    fn mla_attend(
        &self,
        mw: &MlaWeights,
        q_nope: &[f32],
        q_rope_raw: &[f32],
        gates: &[f32],
        pos: usize,
        c_kv_cache: &[Vec<f32>],
        k_pe_cache: &[Vec<f32>],
        ctx_len: usize,
    ) -> Vec<f32> {
        let heads = self.cfg.heads;
        let nope = self.cfg.nope;
        let rope = self.cfg.rope;
        let dim = self.cfg.head_dim;
        let inv_scale = 1.0f32 / ((nope + rope) as f32).sqrt();

        let mut k_nopes = Vec::with_capacity(ctx_len);
        let mut vals = Vec::with_capacity(ctx_len);
        for c_kv in c_kv_cache.iter().take(ctx_len) {
            k_nopes.push(mw.wuk.mul_vec(c_kv));
            vals.push(mw.wuv.mul_vec(c_kv));
        }

        let mut out_all = vec![0.0f32; heads * dim];
        for hd in 0..heads {
            let qr = apply_rope(&q_rope_raw[hd * rope..(hd + 1) * rope], pos);
            let qn = &q_nope[hd * nope..(hd + 1) * nope];
            let mut scores = Vec::with_capacity(ctx_len);
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..ctx_len {
                let kn = &k_nopes[t][hd * nope..(hd + 1) * nope];
                let s = (dot_f32(qn, kn) + dot_f32(&qr, &k_pe_cache[t])) * inv_scale;
                if s > max_s {
                    max_s = s;
                }
                scores.push(s);
            }
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            let gate = sigmoid(gates[hd]);
            for j in 0..dim {
                let mut acc = 0.0f32;
                for t in 0..ctx_len {
                    acc += (scores[t] / sum_e) * vals[t][hd * dim + j];
                }
                out_all[hd * dim + j] = acc * gate;
            }
        }
        mw.wo.mul_vec(&out_all)
    }

    fn ffn_step(&self, fw: &FfnWeights, x: &[f32]) -> Vec<f32> {
        let h_in = rms_norm(x, &fw.norm, self.cfg.eps);
        let g = fw.w_gate.mul_vec(&h_in);
        let u = fw.w_up.mul_vec(&h_in);
        let mut mid = Vec::with_capacity(g.len());
        for i in 0..g.len() {
            mid.push(silu(g[i]) * u[i]);
        }
        fw.w_down.mul_vec(&mid)
    }

    pub(crate) fn final_logits(&self, h: &[f32]) -> Vec<f32> {
        let norm_h = rms_norm(h, &self.final_norm, self.cfg.eps);
        self.lm_head.mul_vec(&norm_h)
    }

    pub(crate) fn exit_logits(&self, h48: &[f32]) -> Vec<f32> {
        let norm_h = rms_norm(h48, &self.final_norm, self.cfg.eps);
        self.exit_head.mul_vec(&norm_h)
    }

    pub(crate) fn seq_step(&self, tok: u32, pos: usize, state: &mut TrunkState) -> (u32, Vec<f32>) {
        let mut h = self.embed[tok as usize].clone();
        for l in 0..self.cfg.layers {
            h = self.step_layer(l, &h, pos, state);
        }
        let logits = self.final_logits(&h);
        (argmax_f32(&logits), logits)
    }

    pub(crate) fn bottom_step(&self, tok: u32, pos: usize, state: &mut TrunkState) -> Vec<f32> {
        let mut h = self.embed[tok as usize].clone();
        for l in 0..self.cfg.split_layer {
            h = self.step_layer(l, &h, pos, state);
        }
        h
    }

    /// Deferred batched Top-Trunk flush over buffered `h_48` rows.
    pub(crate) fn flush_top(
        &self,
        h48_rows: &[Vec<f32>],
        positions: &[usize],
        state: &mut TrunkState,
        accept: usize,
    ) -> Vec<Vec<f32>> {
        let mut cur = h48_rows.to_vec();
        for l in self.cfg.split_layer..self.cfg.layers {
            cur = self.batch_layer(l, &cur, positions, state, accept);
        }
        cur.iter().map(|h| self.final_logits(h)).collect()
    }
}

fn argmax_f32(logits: &[f32]) -> u32 {
    let mut best_id = 0u32;
    let mut best = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best || (v == best && (i as u32) < best_id) {
            best = v;
            best_id = i as u32;
        }
    }
    best_id
}

/// Metrics proving state and token invariance vs sequential 72L decode.
#[derive(Clone, Copy, Debug)]
pub struct SplitTrunkAudit {
    pub schedule_matches_bailing: bool,
    pub total_tokens: usize,
    pub top_flushes: usize,
    pub rollbacks: usize,
    pub token_mismatches: usize,
    pub max_kda_state_diff: f32,
    pub max_conv_hist_diff: f32,
    pub max_mla_kv_diff: f32,
    pub max_logit_diff: f32,
}

/// Runs split-trunk deferred flush against sequential 72-layer reference decode.
pub fn audit_split_trunk(
    seed: u64,
    total_tokens: usize,
    flush_batch: usize,
    oracle_early_exit: bool,
) -> SplitTrunkAudit {
    let cfg = TrunkConfig::ling72_compact();
    let schedule_matches_bailing = cfg.matches_bailing();
    let model = SplitTrunkModel::random(cfg.clone(), seed);

    let mut seq_state = model.fresh_state();
    let mut seq_tokens = Vec::with_capacity(total_tokens);
    let mut seq_last_logits = Vec::new();
    let mut cur_tok = 3u32;
    for pos in 0..total_tokens {
        let (next, logits) = model.seq_step(cur_tok, pos, &mut seq_state);
        seq_tokens.push(next);
        seq_last_logits = logits;
        cur_tok = next;
    }

    let mut st_state = model.fresh_state();
    let mut emitted = Vec::with_capacity(total_tokens);
    let mut st_last_logits = Vec::new();
    let mut cur_input = 3u32;
    let mut pos = 0usize;
    let mut top_flushes = 0usize;
    let mut rollbacks = 0usize;

    while emitted.len() < total_tokens {
        let want_m = flush_batch.min(total_tokens - emitted.len());
        let mut h48_buf = Vec::with_capacity(want_m);
        let mut pos_buf = Vec::with_capacity(want_m);
        let mut draft_next = Vec::with_capacity(want_m);
        let mut snaps = Vec::with_capacity(want_m);

        let mut inp = cur_input;
        for step in 0..want_m {
            let p = pos + step;
            let h48 = model.bottom_step(inp, p, &mut st_state);
            // Snapshot bottom trunk after processing position `p`.
            snaps.push(st_state.snap_bottom(cfg.split_layer));
            let drafted = if oracle_early_exit {
                seq_tokens[p]
            } else {
                argmax_f32(&model.exit_logits(&h48))
            };
            h48_buf.push(h48);
            pos_buf.push(p);
            draft_next.push(drafted);
            inp = drafted;
        }

        // Probe Top Trunk in one batched pass before committing.
        let mut probe_top = st_state.clone();
        let batch_logits = model.flush_top(&h48_buf, &pos_buf, &mut probe_top, 0);
        top_flushes += 1;

        // Verify prefix against exact L71 argmax.
        let mut accept_len = want_m;
        let mut corrected = None;
        for step in 0..want_m {
            let target_tok = argmax_f32(&batch_logits[step]);
            if step + 1 < want_m && target_tok != draft_next[step] {
                // Mismatch stops acceptance after valid position `step`.
                accept_len = step + 1;
                corrected = Some(target_tok);
                break;
            }
            if step + 1 == want_m {
                corrected = Some(target_tok);
            }
        }

        // Commit exact `accept_len` rows into Top Trunk.
        let committed_logits = model.flush_top(&h48_buf, &pos_buf, &mut st_state, accept_len);

        // Restore Bottom Trunk snapshot when a mismatch occurred.
        if accept_len < want_m {
            st_state.restore_bottom(&snaps[accept_len - 1]);
            rollbacks += 1;
        }

        for row_logits in committed_logits.iter().take(accept_len) {
            let tok = argmax_f32(row_logits);
            emitted.push(tok);
            if emitted.len() == total_tokens {
                st_last_logits = row_logits.clone();
            }
        }
        cur_input = corrected.expect("at least one output token");
        pos += accept_len;
    }

    let mut token_mismatches = 0usize;
    for i in 0..total_tokens {
        if emitted[i] != seq_tokens[i] {
            token_mismatches += 1;
        }
    }
    let (max_kda_state_diff, max_conv_hist_diff, max_mla_kv_diff) =
        diff_states(&seq_state, &st_state);
    let mut max_logit_diff = 0.0f32;
    for i in 0..seq_last_logits.len() {
        max_logit_diff = max_logit_diff.max((seq_last_logits[i] - st_last_logits[i]).abs());
    }

    SplitTrunkAudit {
        schedule_matches_bailing,
        total_tokens,
        top_flushes,
        rollbacks,
        token_mismatches,
        max_kda_state_diff,
        max_conv_hist_diff,
        max_mla_kv_diff,
        max_logit_diff,
    }
}
