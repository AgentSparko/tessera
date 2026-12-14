//! GPU worker: graphs, chunk batching, offline jobs.

mod batch;
mod greedy;

use super::metrics::Clock;
use super::offer::{AsrStreamOffer, dec_rules, enc_rules, joint_rules, sub_rules};
use super::words::OfflineOutput;
use greedy::{DecState, Lane};
use std::collections::VecDeque;
use std::path::Path;
use std::sync::mpsc;
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::pull;
use tessera_checkpoint::Offer;
use tessera_engine::nemotron_asr_stream::decode::{
    SubInputs, offline_mask, pack_offline, prompt_one_hot, rel_pos_embed, rel_shift_ids,
};
use tessera_engine::nemotron_asr_stream::{
    Config, decoder_program, encoder_program, joint_program, subsampling_program,
};
use tessera_engine::progress::Progress;
use tessera_engine::{Graph, Linear, Model, Recipe, Settings, Tensor};

/// One streaming chunk's intermediate outputs and updated states.
pub(super) struct ChunkReply {
    pub enc_hidden: Vec<f32>,
    pub enc_proj: Vec<f32>,
    pub sub_c1: Vec<f32>,
    pub sub_c2: Vec<f32>,
    pub k_cache: Vec<f32>,
    pub v_cache: Vec<f32>,
    pub conv_cache: Vec<f32>,
    pub dec_out: Vec<f32>,
    pub h_state: Vec<f32>,
    pub c_state: Vec<f32>,
    pub tokens: Vec<u32>,
    pub token_frames: Vec<usize>,
    pub valid_frames: usize,
}

pub(super) struct ChunkReq {
    pub sub: SubInputs,
    pub prompt_id: usize,
    pub valid_cache: usize,
    pub k_cache: Vec<f32>,
    pub v_cache: Vec<f32>,
    pub conv_cache: Vec<f32>,
    pub dec_ready: bool,
    pub dec_out: Vec<f32>,
    pub h_state: Vec<f32>,
    pub c_state: Vec<f32>,
    pub clock: Clock,
    pub reply: mpsc::Sender<Result<ChunkReply, String>>,
}

pub(super) struct OfflineReq {
    pub mel: Vec<f32>,
    pub valid_mel: usize,
    pub total_mel: usize,
    pub prompt_id: usize,
    pub lookahead: usize,
    pub reply: mpsc::Sender<Result<OfflineOutput, String>>,
}

pub(super) enum Job {
    Chunk(Box<ChunkReq>),
    Offline(Box<OfflineReq>),
}

fn open_graph(
    graph: Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[Rule],
    settings: &Settings,
) -> Result<Model, String> {
    let (weights, pins) = pull(&graph, offer, layers, &[rules]).map_err(|e| e.to_string())?;
    let recipe = Recipe {
        pins,
        ..Recipe::default()
    };
    Model::open_loaded(graph, &recipe, settings, &weights, &Progress::default())
        .map_err(|e| e.to_string())
}

pub(super) fn sub_tensors(s: &SubInputs, ch: usize, f3: usize) -> Vec<Tensor> {
    vec![
        Tensor::f32(vec![s.p0_in, 1], s.x0.clone()),
        Tensor::u32(vec![s.n1, 9], s.ids0.clone()),
        Tensor::f32(vec![s.n1, 1], s.mask1.clone()),
        Tensor::f32(vec![s.pad1_rows, ch], s.pad1.clone()),
        Tensor::u32(vec![s.n2, 9], s.ids1.clone()),
        Tensor::f32(vec![s.n2, 1], s.mask2.clone()),
        Tensor::f32(vec![s.pad2_rows, ch], s.pad2.clone()),
        Tensor::u32(vec![s.frames, f3, 9], s.ids2.clone()),
        Tensor::f32(vec![s.frames, f3, 1], s.mask3.clone()),
        Tensor::u32(vec![s.c1_ids.len()], s.c1_ids.clone()),
        Tensor::u32(vec![s.c2_ids.len()], s.c2_ids.clone()),
    ]
}

pub(super) struct WorkerState {
    pub sub: Model,
    pub enc: Model,
    pub dec: Model,
    pub joint: Model,
    pub embed: Vec<f32>,
    pub cfg: Config,
    rel_pos: Option<(usize, usize, Tensor)>,
    rel_ids: Option<(usize, usize, usize, Tensor)>,
}

impl WorkerState {
    pub fn open(
        dir: &Path,
        manifest: Option<&str>,
        cfg: Config,
        settings: &Settings,
    ) -> Result<Self, String> {
        let base = tessera_bundle_core::offer(dir, manifest).map_err(|e| e.to_string())?;
        let embed = base
            .floats("decoder.embedding.weight")
            .map_err(|e| format!("decoder.embedding.weight: {e}"))?;
        let offer = AsrStreamOffer::wrap(base.as_ref());
        let sub = open_graph(
            subsampling_program(&cfg.encoder),
            &offer,
            0,
            &sub_rules(),
            settings,
        )?;
        let enc = open_graph(
            encoder_program::<Linear>(&cfg),
            &offer,
            cfg.encoder.layers,
            &enc_rules(cfg.encoder.layers),
            settings,
        )?;
        let dec = open_graph(
            decoder_program(&cfg),
            &offer,
            cfg.decoder_layers,
            &dec_rules(cfg.decoder_layers),
            settings,
        )?;
        let joint = open_graph(joint_program(&cfg), &offer, 0, &joint_rules(), settings)?;
        Ok(Self {
            sub,
            enc,
            dec,
            joint,
            embed,
            cfg,
            rel_pos: None,
            rel_ids: None,
        })
    }

    /// Backend device labels for subsampler, encoder, decoder, and joint.
    pub fn devices(&self) -> [String; 4] {
        [
            self.sub.device(),
            self.enc.device(),
            self.dec.device(),
            self.joint.device(),
        ]
    }

    /// Relative-position table and shift ids for `streams` of one shape.
    pub fn rel_tensors(&mut self, streams: usize, q_len: usize, k_len: usize) -> (Tensor, Tensor) {
        let h = self.cfg.encoder.hidden as usize;
        let heads = self.cfg.encoder.heads as usize;
        let pos = match &self.rel_pos {
            Some((q, k, t)) if (*q, *k) == (q_len, k_len) => t.clone(),
            _ => {
                let t = Tensor::f32(vec![q_len + k_len - 1, h], rel_pos_embed(q_len, k_len, h));
                self.rel_pos = Some((q_len, k_len, t.clone()));
                t
            }
        };
        let ids = match &self.rel_ids {
            Some((n, q, k, t)) if (*n, *q, *k) == (streams, q_len, k_len) => t.clone(),
            _ => {
                // Shift ids repeat per head and per stream.
                let ids = rel_shift_ids(heads * streams, q_len, k_len);
                let t = Tensor::u32(vec![heads, streams, q_len, k_len], ids);
                self.rel_ids = Some((streams, q_len, k_len, t.clone()));
                t
            }
        };
        (pos, ids)
    }

    pub fn run_offline(&mut self, req: OfflineReq) -> Result<OfflineOutput, String> {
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
        let sub_in = pack_offline(e, &req.mel, req.total_mel, req.valid_mel);
        let frames = sub_in.frames;
        let valid_frames = sub_in.valid_frames;

        let sout = self
            .sub
            .run(&sub_tensors(&sub_in, ch, f3))
            .map_err(|err| err.to_string())?;
        let embeds = sout[0].floats().map_err(|e| e.to_string())?.to_vec();

        let k_len = 1 + frames;
        let (pos_t, ids_t) = self.rel_tensors(1, frames, k_len);
        let mut conv_mask = vec![0.0f32; frames];
        conv_mask[..valid_frames.min(frames)].fill(1.0);
        let prompts = self.cfg.num_prompts as usize;
        let oh = prompt_one_hot(req.prompt_id, prompts);
        let zero_kv = || {
            Tensor::f32(
                vec![layers, 1, heads, hd, 1],
                vec![0.0; layers * heads * hd],
            )
        };
        let eout = self
            .enc
            .run(&[
                Tensor::f32(vec![1, frames, h], embeds),
                pos_t,
                ids_t,
                Tensor::f32(
                    vec![1, 1, frames, k_len],
                    offline_mask(frames, valid_frames, cache_cap, req.lookahead),
                ),
                Tensor::f32(vec![1, frames, 1], conv_mask),
                Tensor::f32(vec![1, 1, prompts], oh),
                zero_kv(),
                zero_kv(),
                Tensor::f32(
                    vec![layers, 1, conv_pad, h],
                    vec![0.0; layers * conv_pad * h],
                ),
            ])
            .map_err(|err| err.to_string())?;
        let enc_hidden = eout[0].floats().map_err(|e| e.to_string())?.to_vec();
        let enc_proj = eout[1].floats().map_err(|e| e.to_string())?.to_vec();

        let dl = self.cfg.decoder_layers as usize;
        let dh = self.cfg.decoder_hidden as usize;
        let mut lane = [Lane::new(
            &enc_proj,
            valid_frames,
            false,
            DecState {
                out: vec![0.0; dh],
                h: vec![0.0; dl * dh],
                c: vec![0.0; dl * dh],
            },
        )];
        self.greedy_decode(&mut lane)?;
        let [lane] = lane;
        if let Some(err) = lane.err {
            return Err(err);
        }
        let (token_ids, token_frames) = (lane.tokens, lane.frames);
        Ok(OfflineOutput {
            mel: req.mel,
            mel_frames: req.total_mel,
            enc_hidden,
            enc_proj,
            enc_frames: frames,
            token_ids,
            token_frames,
            words: Vec::new(),
            text: String::new(),
        })
    }
}

/// Takes the front chunk and queued chunks of its shape.
fn take_batch(queue: &mut VecDeque<Job>, max: usize) -> Vec<ChunkReq> {
    let Some(Job::Chunk(front)) = queue.front() else {
        return Vec::new();
    };
    let frames = front.sub.frames;
    let mut batch = Vec::new();
    let mut rest = VecDeque::with_capacity(queue.len());
    for job in queue.drain(..) {
        match job {
            Job::Chunk(req) if batch.len() < max && req.sub.frames == frames => batch.push(*req),
            other => rest.push_back(other),
        }
    }
    *queue = rest;
    batch
}

/// Serves jobs in arrival order, never holding for batches.
pub(super) fn serve(mut state: WorkerState, rx: mpsc::Receiver<Job>) {
    let max = state.cfg.max_batch as usize;
    let mut queue = VecDeque::new();
    loop {
        if queue.is_empty() {
            match rx.recv() {
                Ok(job) => queue.push_back(job),
                Err(_) => return,
            }
        }
        queue.extend(rx.try_iter());
        if matches!(queue.front(), Some(Job::Chunk(_))) {
            state.run_chunks(take_batch(&mut queue, max));
        } else if let Some(Job::Offline(req)) = queue.pop_front() {
            let reply = req.reply.clone();
            let _ = reply.send(state.run_offline(*req));
        }
    }
}
