//! One encoder launch per group of same-shape chunks.

use super::super::metrics::BATCHES;
use super::greedy::{DecState, Lane};
use super::{ChunkReply, ChunkReq, WorkerState, sub_tensors};
use std::time::Instant;
use tessera_engine::Tensor;
use tessera_engine::nemotron_asr_stream::decode::{prompt_one_hot, stream_mask};

/// Interleaves per-stream `[layers, per]` blocks into `[layers, streams, per]`.
pub(super) fn stack_layers(mut parts: Vec<Vec<f32>>, layers: usize) -> Vec<f32> {
    if parts.len() == 1 {
        return parts.pop().expect("one part");
    }
    let per = parts[0].len() / layers;
    let mut out = Vec::with_capacity(parts.len() * parts[0].len());
    for l in 0..layers {
        for p in &parts {
            out.extend_from_slice(&p[l * per..(l + 1) * per]);
        }
    }
    out
}

/// Stream `s` of `[layers, streams, per]` as `[layers, per]`.
pub(super) fn unstack_layers(all: &[f32], layers: usize, streams: usize, s: usize) -> Vec<f32> {
    let per = all.len() / (layers * streams);
    let mut out = Vec::with_capacity(layers * per);
    for l in 0..layers {
        out.extend_from_slice(&all[(l * streams + s) * per..][..per]);
    }
    out
}

type Replies = Vec<Result<ChunkReply, String>>;

impl WorkerState {
    fn caches_valid(&self, r: &ChunkReq) -> bool {
        let e = &self.cfg.encoder;
        let kv = e.layers as usize * e.heads as usize * e.head_dim() as usize * e.cache_cap();
        let conv = e.layers as usize * (e.conv_kernel - 1) as usize * e.hidden as usize;
        let dh = self.cfg.decoder_hidden as usize;
        let st = self.cfg.decoder_layers as usize * dh;
        r.k_cache.len() == kv
            && r.v_cache.len() == kv
            && r.conv_cache.len() == conv
            && r.dec_out.len() == dh
            && r.h_state.len() == st
            && r.c_state.len() == st
    }

    /// Runs same-shape chunks together, answering each stream.
    pub fn run_chunks(&mut self, reqs: Vec<ChunkReq>) {
        let mut valid = Vec::with_capacity(reqs.len());
        for r in reqs {
            if self.caches_valid(&r) {
                valid.push(r);
            } else {
                let _ = r.reply.send(Err("asr stream cache length mismatch".into()));
            }
        }
        if valid.is_empty() {
            return;
        }
        let started = Instant::now();
        let to: Vec<_> = valid.iter().map(|r| (r.clock, r.reply.clone())).collect();
        match self.chunk_batch(valid) {
            Ok(outs) => {
                BATCHES.add(1);
                for ((clock, reply), out) in to.into_iter().zip(outs) {
                    if out.is_ok() {
                        clock.finish(started);
                    }
                    let _ = reply.send(out);
                }
            }
            Err(e) => {
                for (_, reply) in to {
                    let _ = reply.send(Err(e.clone()));
                }
            }
        }
    }

    fn chunk_batch(&mut self, reqs: Vec<ChunkReq>) -> Result<Replies, String> {
        let e = &self.cfg.encoder;
        let (ch, h, layers, heads, hd) = (
            e.subsampling_channels as usize,
            e.hidden as usize,
            e.layers as usize,
            e.heads as usize,
            e.head_dim() as usize,
        );
        let [_, _, f3] = e.sub_freq_dims().map(|v| v as usize);
        let cache_cap = e.cache_cap();
        let conv_pad = (e.conv_kernel - 1) as usize;
        let (dh, prompts) = (
            self.cfg.decoder_hidden as usize,
            self.cfg.num_prompts as usize,
        );
        let n = reqs.len();
        let q_len = reqs[0].sub.frames;
        debug_assert!(reqs.iter().all(|r| r.sub.frames == q_len));
        let k_len = cache_cap + q_len;

        // Subsampling and its Conv2d caches stay per stream.
        let mut embeds = Vec::with_capacity(n * q_len * h);
        let mut sub_caches = Vec::with_capacity(n);
        for r in &reqs {
            let sout = self
                .sub
                .run(&sub_tensors(&r.sub, ch, f3))
                .map_err(|err| err.to_string())?;
            embeds.extend_from_slice(sout[0].floats().map_err(|e| e.to_string())?);
            let c1 = sout[1].floats().map_err(|e| e.to_string())?.to_vec();
            let c2 = sout[2].floats().map_err(|e| e.to_string())?.to_vec();
            sub_caches.push((c1, c2));
        }

        let mask: Vec<f32> = reqs
            .iter()
            .flat_map(|r| stream_mask(q_len, cache_cap, r.valid_cache))
            .collect();
        let one_hot: Vec<f32> = reqs
            .iter()
            .flat_map(|r| prompt_one_hot(r.prompt_id, prompts))
            .collect();
        let (mut ks, mut vs, mut cs) = (Vec::new(), Vec::new(), Vec::new());
        let mut dec = Vec::with_capacity(n);
        for r in reqs {
            ks.push(r.k_cache);
            vs.push(r.v_cache);
            cs.push(r.conv_cache);
            let st = DecState {
                out: r.dec_out,
                h: r.h_state,
                c: r.c_state,
            };
            dec.push((r.sub.valid_frames, r.dec_ready, st));
        }

        let (pos_t, ids_t) = self.rel_tensors(n, q_len, k_len);
        let eout = self
            .enc
            .run(&[
                Tensor::f32(vec![n, q_len, h], embeds),
                pos_t,
                ids_t,
                Tensor::f32(vec![n, 1, q_len, k_len], mask),
                Tensor::f32(vec![n, q_len, 1], vec![1.0; n * q_len]),
                Tensor::f32(vec![n, 1, prompts], one_hot),
                Tensor::f32(
                    vec![layers, n, heads, hd, cache_cap],
                    stack_layers(ks, layers),
                ),
                Tensor::f32(
                    vec![layers, n, heads, hd, cache_cap],
                    stack_layers(vs, layers),
                ),
                Tensor::f32(vec![layers, n, conv_pad, h], stack_layers(cs, layers)),
            ])
            .map_err(|err| err.to_string())?;
        let floats = |i: usize| eout[i].floats().map_err(|e| e.to_string());
        let (hidden, proj) = (floats(0)?, floats(1)?);
        let (k_all, v_all, c_all) = (floats(2)?, floats(3)?, floats(4)?);

        let mut lanes: Vec<_> = dec
            .into_iter()
            .enumerate()
            .map(|(s, (valid, ready, st))| {
                Lane::new(&proj[s * q_len * dh..][..q_len * dh], valid, ready, st)
            })
            .collect();
        self.greedy_decode(&mut lanes)?;

        Ok(lanes
            .into_iter()
            .zip(sub_caches)
            .enumerate()
            .map(|(s, (lane, (sub_c1, sub_c2)))| {
                if let Some(err) = lane.err {
                    return Err(err);
                }
                Ok(ChunkReply {
                    enc_hidden: hidden[s * q_len * h..][..q_len * h].to_vec(),
                    enc_proj: proj[s * q_len * dh..][..q_len * dh].to_vec(),
                    sub_c1,
                    sub_c2,
                    k_cache: unstack_layers(k_all, layers, n, s),
                    v_cache: unstack_layers(v_all, layers, n, s),
                    conv_cache: unstack_layers(c_all, layers, n, s),
                    dec_out: lane.st.out,
                    h_state: lane.st.h,
                    c_state: lane.st.c,
                    tokens: lane.tokens,
                    token_frames: lane.frames,
                    valid_frames: lane.valid,
                })
            })
            .collect())
    }
}
