//! Lockstep greedy RNN-T decoding over independent streams.

use super::WorkerState;
use super::batch::{stack_layers, unstack_layers};
use tessera_engine::Tensor;

/// Predictor output and LSTM state of one stream.
pub(super) struct DecState {
    pub out: Vec<f32>,
    pub h: Vec<f32>,
    pub c: Vec<f32>,
}

/// One stream's encoder projection, predictor state, and emitted tokens.
pub(super) struct Lane<'a> {
    proj: &'a [f32],
    pub valid: usize,
    ready: bool,
    pub st: DecState,
    pub tokens: Vec<u32>,
    pub frames: Vec<usize>,
    /// Set when only this stream failed.
    pub err: Option<String>,
}

impl<'a> Lane<'a> {
    pub fn new(proj: &'a [f32], valid: usize, ready: bool, st: DecState) -> Self {
        Self {
            proj,
            valid,
            ready,
            st,
            tokens: Vec::new(),
            frames: Vec::new(),
            err: None,
        }
    }
}

impl WorkerState {
    /// Steps each `(lane, token)` predictor in one launch.
    fn step_decoders(
        &mut self,
        lanes: &mut [Lane<'_>],
        steps: &[(usize, u32)],
    ) -> Result<(), String> {
        let dh = self.cfg.decoder_hidden as usize;
        let dl = self.cfg.decoder_layers as usize;
        let mut rows = Vec::with_capacity(steps.len());
        let mut emb = Vec::with_capacity(steps.len() * dh);
        for &(i, tok) in steps {
            let off = tok as usize * dh;
            match self.embed.get(off..off + dh) {
                Some(row) => {
                    emb.extend_from_slice(row);
                    rows.push(i);
                }
                None => lanes[i].err = Some(format!("token id {tok} out of vocab")),
            }
        }
        let n = rows.len();
        if n == 0 {
            return Ok(());
        }
        let take = |lanes: &mut [Lane<'_>], pick: fn(&mut DecState) -> &mut Vec<f32>| {
            let parts = rows
                .iter()
                .map(|&i| std::mem::take(pick(&mut lanes[i].st)))
                .collect::<Vec<_>>();
            stack_layers(parts, dl)
        };
        let h = take(lanes, |s| &mut s.h);
        let c = take(lanes, |s| &mut s.c);
        let out = self
            .dec
            .run(&[
                Tensor::f32(vec![n, dh], emb),
                Tensor::f32(vec![dl, n, dh], h),
                Tensor::f32(vec![dl, n, dh], c),
            ])
            .map_err(|e| e.to_string())?;
        let floats = |t: &Tensor| t.floats().map(<[f32]>::to_vec).map_err(|e| e.to_string());
        let (o, h, c) = (floats(&out[0])?, floats(&out[1])?, floats(&out[2])?);
        for (r, &i) in rows.iter().enumerate() {
            let st = &mut lanes[i].st;
            st.out = o[r * dh..(r + 1) * dh].to_vec();
            st.h = unstack_layers(&h, dl, n, r);
            st.c = unstack_layers(&c, dl, n, r);
        }
        Ok(())
    }

    /// Joint argmax of frame `t` for each live lane.
    fn joint_tokens(
        &mut self,
        lanes: &[Lane<'_>],
        live: &[usize],
        t: usize,
    ) -> Result<Vec<u32>, String> {
        let dh = self.cfg.decoder_hidden as usize;
        let mut enc = Vec::with_capacity(live.len() * dh);
        let mut dec = Vec::with_capacity(live.len() * dh);
        for &i in live {
            enc.extend_from_slice(&lanes[i].proj[t * dh..(t + 1) * dh]);
            dec.extend_from_slice(&lanes[i].st.out);
        }
        let n = live.len();
        let out = self
            .joint
            .run(&[Tensor::f32(vec![n, dh], enc), Tensor::f32(vec![n, dh], dec)])
            .map_err(|e| e.to_string())?;
        let ids = out[0].indices().map_err(|e| e.to_string())?;
        Ok(ids.iter().map(|&t| t as u32).collect())
    }

    /// Greedy RNN-T decode of all lanes in lockstep.
    pub(super) fn greedy_decode(&mut self, lanes: &mut [Lane<'_>]) -> Result<(), String> {
        let blank = self.cfg.blank_token_id;
        let max_sym = self.cfg.max_symbols_per_step;
        let fresh: Vec<_> = (0..lanes.len())
            .filter(|&i| !lanes[i].ready)
            .map(|i| (i, blank))
            .collect();
        self.step_decoders(lanes, &fresh)?;
        let frames = lanes.iter().map(|l| l.valid).max().unwrap_or(0);
        for t in 0..frames {
            let mut live: Vec<usize> = (0..lanes.len())
                .filter(|&i| lanes[i].err.is_none() && t < lanes[i].valid)
                .collect();
            for _ in 0..max_sym {
                if live.is_empty() {
                    break;
                }
                let toks = self.joint_tokens(lanes, &live, t)?;
                let emit: Vec<(usize, u32)> = live
                    .iter()
                    .zip(toks)
                    .filter(|&(_, tok)| tok != blank)
                    .map(|(&i, tok)| (i, tok))
                    .collect();
                for &(i, tok) in &emit {
                    lanes[i].tokens.push(tok);
                    lanes[i].frames.push(t);
                }
                self.step_decoders(lanes, &emit)?;
                live = emit
                    .iter()
                    .map(|&(i, _)| i)
                    .filter(|&i| lanes[i].err.is_none())
                    .collect();
            }
        }
        Ok(())
    }
}
