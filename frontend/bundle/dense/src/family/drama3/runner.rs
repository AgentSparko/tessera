//! Dual-AR backbone and codebook-MTP tower runner for Fish Audio Drama-3.

use super::prefix::{PREFIX_CACHE_SLOTS, PrefixCache};
use super::sample::{
    FrameSampling, RasRing, residual_sample_row, sample_main_ras, sample_residual,
};
use super::sliced::{ArcOffer, SlicedHeadOffer};
use super::{parse_config, rules_for};
use crate::family::host_rows::HostRows;
use crate::family::qwen4_exp::{SplitQkvOffer, prefix_of};
use std::error::Error;
use std::f32::consts::FRAC_1_SQRT_2;
use std::path::Path;
use std::sync::Arc;
use tessera_bundle_core::arch::{mlp_shared_layers, push_rules};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::{numbered, pins};
use tessera_checkpoint::Offer;
use tessera_engine::drama3::{
    Config, TowerConfig, tower_stepper, tts_stepper, tts_stepper_rotated,
};
use tessera_engine::shared::PlainExperts;
use tessera_engine::{
    Graph, Recipe, Role, Settings, StepInput, StepRunner, Tensor, Wants, trim_heap,
};
use tessera_tokenize::hf::Hf;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const ROW_WIDTH: usize = 11;
const PREFILL_CHUNK: usize = 128;
const WARM_PREFILL_BUCKETS: [usize; 18] = [
    2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 24, 32, 40, 48, 56, 64, 96, 128,
];

const TOWER_LAYER_MAP: &str = "\
    enorm=enorm hnorm=hnorm eh_proj=eh_proj \
    attn_norm=transformer_layer.attention_norm \
    wqkv=transformer_layer.attention.wqkv \
    q_norm=transformer_layer.attention.q_norm \
    k_norm=transformer_layer.attention.k_norm \
    wo=transformer_layer.attention.wo \
    ffn_norm=transformer_layer.ffn_norm \
    w1=transformer_layer.feed_forward.w1 \
    w2=transformer_layer.feed_forward.w2 \
    w3=transformer_layer.feed_forward.w3 \
    final_ln=final_layernorm";

/// Static Drama-3 tokenizer and codebook metadata.
#[derive(Clone, Debug)]
pub struct Drama3Meta {
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub semantic_start_id: u32,
    pub semantic_end_id: u32,
    pub num_codebooks: usize,
    pub vocab_size: usize,
}

#[derive(Clone)]
struct SlotState {
    active: bool,
    pos: usize,
    frame_idx: u32,
    sampling: FrameSampling,
    ras: RasRing,
    last_row: [i32; ROW_WIDTH],
    last_hidden: Vec<f32>,
    last_logits: Vec<f32>,
    /// Prompt rows are cached, so rows can follow.
    loaded: bool,
    /// `last_row` was sampled but not yet fed to the backbone.
    unfed: bool,
}

impl SlotState {
    fn empty(hidden: usize, head_rows: usize) -> Self {
        Self {
            active: false,
            loaded: false,
            unfed: false,
            pos: 0,
            frame_idx: 0,
            sampling: FrameSampling::default(),
            ras: RasRing::default(),
            last_row: [0; ROW_WIDTH],
            last_hidden: vec![0.0; hidden],
            last_logits: vec![0.0; head_rows],
        }
    }
}

/// Where `feed_rows` starts and its carried state.
struct Feed {
    /// Cache position of row 0 of the fed rows.
    base: usize,
    /// First row to compute.
    start: usize,
    /// Backbone hidden row before `start`, when `start > 0`.
    carry_hid: Option<Vec<f32>>,
    save_p: Option<usize>,
    save_slot: Option<usize>,
}

enum CarriedHidden {
    Device { addr: u64, width: usize },
    Host(Tensor),
}

impl CarriedHidden {
    fn as_input(&self) -> StepInput<'_> {
        match self {
            Self::Device { addr, width } => StepInput::Device {
                addr: *addr,
                width: *width,
            },
            Self::Host(t) => StepInput::Host(t),
        }
    }
}

pub(crate) fn tower_rules(shared: u64, residual: u64) -> Vec<Rule> {
    let mut rules = Vec::new();
    for i in 0..shared {
        let (dst, src) = (
            format!("layers.{i}"),
            format!("audio_decoder_mtp_shared.layers.{i}"),
        );
        rules.push((format!("{dst}.embed"), format!("{src}.semantic_embedding")));
        push_rules(&mut rules, &dst, &src, TOWER_LAYER_MAP);
    }
    for r in 0..residual {
        let idx = shared + r;
        let (dst, src) = (
            format!("layers.{idx}"),
            format!("audio_decoder_mtp.layers.{r}"),
        );
        rules.push((format!("{dst}.embed"), format!("{src}.codebook_embedding")));
        push_rules(&mut rules, &dst, &src, TOWER_LAYER_MAP);
        rules.push((format!("heads.{r}"), format!("audio_decoder_mtp.heads.{r}")));
    }
    rules
}

fn open_step_runner(
    graph: Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[Rule],
    max_model_len: usize,
    settings: &Settings,
) -> Result<StepRunner> {
    let p = pins(&graph, offer, layers, &[rules])?.default_native();
    let recipe = Recipe {
        pins: p,
        ..Recipe::default()
    };
    let mut runner = StepRunner::open(graph.clone(), max_model_len, &recipe, settings)?;
    // Preflight has tensor headers, not the expert payloads.
    if tessera_engine::sizer::counting() {
        return Ok(runner);
    }
    numbered(&graph, offer, &[rules], &|_| None, &mut |at, w| {
        runner.load_one(at, &w)?;
        Ok(())
    })?;
    trim_heap();
    Ok(runner)
}

/// Multi-slot Drama-3 Dual-AR backbone and unified 13-layer tower runner.
pub struct Drama3Runner {
    cfg: Config,
    meta: Drama3Meta,
    tokenizer: Hf,
    cand_ids: Vec<u32>,
    embed_tokens: HostRows,
    codebook_emb: HostRows,
    backbone: StepRunner,
    tower: StepRunner,
    prefix: PrefixCache,
    slots: Vec<SlotState>,
    max_context: usize,
}

impl Drama3Runner {
    /// Opens Drama-3 backbone and unified 13-layer codebook tower.
    pub fn open(
        dir: &Path,
        manifest: Option<&str>,
        max_slots: usize,
        max_model_len: usize,
        settings: &Settings,
    ) -> Result<Self> {
        let json = std::fs::read_to_string(dir.join("config.json"))?;
        let total_slots = max_slots + PREFIX_CACHE_SLOTS;
        let cfg = parse_config(&json, [total_slots as u64, max_model_len as u64])?;
        let tokenizer = Hf::open_dir(dir)?;
        let raw: Arc<dyn Offer> = Arc::from(tessera_bundle_core::offer(dir, manifest)?);
        Self::from_parts(cfg, tokenizer, raw, max_slots, max_model_len, settings)
    }

    pub(crate) fn from_parts(
        cfg: Config,
        tokenizer: Hf,
        raw: Arc<dyn Offer>,
        max_slots: usize,
        max_model_len: usize,
        settings: &Settings,
    ) -> Result<Self> {
        let slices = raw.slices();
        let lm = prefix_of(&slices);
        let mlp_shared = mlp_shared_layers(&slices, lm);
        let rotated = slices.iter().any(|s| s.name.ends_with(".signs_in"));

        let embed_tokens = HostRows::load(&*raw, &format!("{lm}.embed_tokens.weight"))?;
        let codebook_emb = HostRows::load(&*raw, "audio_decoder.codebook_embeddings.weight")?;
        let cand_ids = cfg.special.main_candidates();
        let head_rows = cfg.special.main_head_rows() as usize;

        let keys = (cfg.linear.key_heads * cfg.linear.key_dim) as usize;
        let values = (cfg.linear.value_heads * cfg.linear.value_dim) as usize;
        let split = SplitQkvOffer::wrap_sizes(Box::new(ArcOffer(Arc::clone(&raw))), keys, values);
        let bb_offer = SlicedHeadOffer::wrap(split, "lm_head.weight", &cand_ids, head_rows)?;
        let bb_graph = if rotated {
            tts_stepper_rotated(&cfg)
        } else {
            tts_stepper::<PlainExperts>(&cfg)
        };
        let bb_rules = rules_for(&cfg, rotated, lm, &mlp_shared, true);
        let backbone = open_step_runner(
            bb_graph,
            &*bb_offer,
            cfg.stack.layers,
            &bb_rules,
            max_model_len,
            settings,
        )?;

        let n_res = cfg.tower.residual_layers as usize;
        let head_targets: Vec<(String, usize)> = (0..n_res)
            .map(|r| {
                (
                    format!("audio_decoder_mtp.heads.{r}.weight"),
                    cfg.tower.residual_vocab as usize,
                )
            })
            .collect();
        let total_slots = (cfg.stack.max_seqs as usize).max(max_slots);
        let cache_slots = total_slots.saturating_sub(max_slots);
        let tw_offer =
            SlicedHeadOffer::wrap_prefixes(Box::new(ArcOffer(Arc::clone(&raw))), &head_targets)?;
        let tw_graph = tower_stepper(&cfg.tower, total_slots as u64, max_model_len as u64);
        let tw_rules = tower_rules(cfg.tower.shared_layers, cfg.tower.residual_layers);
        let total_tw = cfg.tower.shared_layers + cfg.tower.residual_layers;
        let tower = open_step_runner(
            tw_graph,
            &*tw_offer,
            total_tw,
            &tw_rules,
            max_model_len,
            settings,
        )?;

        let meta = Drama3Meta {
            eos_token_id: cfg.special.eos,
            pad_token_id: cfg.special.pad,
            semantic_start_id: cfg.special.semantic_start,
            semantic_end_id: cfg.special.semantic_end,
            num_codebooks: cfg.tower.num_codebooks as usize,
            vocab_size: cfg.stack.vocab as usize,
        };
        let hidden = cfg.stack.hidden as usize;
        let slots = vec![SlotState::empty(hidden, head_rows); max_slots];
        let mut runner = Self {
            cfg,
            meta,
            tokenizer,
            cand_ids,
            embed_tokens,
            codebook_emb,
            backbone,
            tower,
            prefix: PrefixCache::new(max_slots, cache_slots),
            slots,
            max_context: max_model_len,
        };
        runner.warm_plans()?;
        Ok(runner)
    }

    fn warm_plans(&mut self) -> Result<()> {
        let cap = PREFILL_CHUNK.min(self.max_context);
        let bb_taps = Wants::role(self.backbone.graph(), 0, Role::Taps);
        for &b in &WARM_PREFILL_BUCKETS {
            if b <= cap {
                self.backbone.warm_step(0, b, 1, bb_taps)?;
                self.tower.warm_step(0, b, 1, Wants::NONE)?;
            }
        }
        self.backbone.warm_step(0, 1, 1, Wants::NONE)?;
        self.backbone.warm_step(0, 1, 1, Wants::ALL)?;
        self.backbone.warm_step(1, 1, 1, Wants::ALL)?;
        self.tower.warm_step(0, 1, 1, Wants::NONE)?;
        let n_res = self.cfg.tower.residual_layers as usize;
        for entry in 1..=n_res {
            self.tower.warm_step(entry, 1, 1, Wants::ALL)?;
        }
        Ok(())
    }

    /// Static model token and codebook metadata.
    pub fn meta(&self) -> &Drama3Meta {
        &self.meta
    }

    /// Hugging Face tokenizer loaded from the model directory.
    pub fn tokenizer(&self) -> &Hf {
        &self.tokenizer
    }

    /// Marks `slot` inactive without clearing other slots.
    pub fn deactivate_slot(&mut self, slot: usize) {
        if let Some(st) = self.slots.get_mut(slot) {
            st.active = false;
        }
    }

    fn backbone_embed_rows(&self, rows: &[&[i32]]) -> Tensor {
        let h = self.embed_tokens.cols();
        let cb_vocab = self.cfg.tower.vocab as usize;
        let mut out = vec![0.0f32; rows.len() * h];
        for (i, row) in rows.iter().enumerate() {
            let main = row[0].max(0) as usize;
            let dst = &mut out[i * h..(i + 1) * h];
            self.embed_tokens.unpack_into(main, dst);
            if self.cfg.special.is_semantic(main as u32) {
                let c1 = row[2].clamp(0, cb_vocab as i32 - 1) as usize;
                self.codebook_emb
                    .add_scaled_into(cb_vocab + c1, dst, FRAC_1_SQRT_2);
            }
        }
        Tensor::f32(vec![rows.len(), h], out)
    }

    fn unseen_sum_rows(&self, prev_rows: &[&[i32]]) -> Tensor {
        let TowerConfig {
            hidden,
            vocab,
            vq_backbone_codebooks,
            num_codebooks,
            ..
        } = self.cfg.tower;
        let (h, cb_vocab) = (hidden as usize, vocab as usize);
        let first_cb = (1 + vq_backbone_codebooks) as usize;
        let end_cb = num_codebooks as usize;
        let mut out = vec![0.0f32; prev_rows.len() * h];
        for (m, row) in prev_rows.iter().enumerate() {
            let main = row[0];
            if main < 0 || !self.cfg.special.is_semantic(main as u32) {
                continue;
            }
            let dst = &mut out[m * h..(m + 1) * h];
            for cb in first_cb..end_cb {
                let code = row[1 + cb].clamp(0, cb_vocab as i32 - 1) as usize;
                self.codebook_emb
                    .add_scaled_into(cb * cb_vocab + code, dst, 1.0);
            }
        }
        Tensor::f32(vec![prev_rows.len(), h], out)
    }

    /// Prefills backbone `0..T` and tower `0..T-1`, caching Frame-0 state.
    pub fn prefill_slot(
        &mut self,
        slot: usize,
        rows_flat: &[i32],
        num_rows: usize,
        sampling: &FrameSampling,
    ) -> Result<()> {
        if slot >= self.slots.len() {
            return Err(format!("slot {slot} out of range {}", self.slots.len()).into());
        }
        if num_rows == 0 || num_rows > self.max_context {
            return Err(format!("invalid prompt rows {num_rows}").into());
        }
        if rows_flat.len() < num_rows * ROW_WIDTH {
            return Err("rows_flat shorter than num_rows * 11".into());
        }
        let (start, carry_hid) = match self.prefix.lookup(rows_flat, num_rows, ROW_WIDTH) {
            Some((cache_slot, hit_len, last_hid)) => {
                let bb_ok = self.backbone.copy_slot_prefix(cache_slot, slot, hit_len)?;
                let tw_ok = if hit_len > 1 {
                    self.tower.copy_slot_prefix(cache_slot, slot, hit_len - 1)?
                } else {
                    true
                };
                if bb_ok && tw_ok {
                    (hit_len, Some(last_hid))
                } else {
                    (0, None)
                }
            }
            None => (0, None),
        };

        let save_p = self.prefix.target_prefix(
            rows_flat,
            num_rows,
            ROW_WIDTH,
            self.cfg.special.eos as i32,
            start,
        );
        let save_slot = save_p.and_then(|p| self.prefix.alloc_slot(rows_flat, p, ROW_WIDTH));

        self.slots[slot].loaded = false;
        let out = self.feed_rows(
            slot,
            rows_flat,
            num_rows,
            Feed {
                base: 0,
                start,
                carry_hid,
                save_p,
                save_slot,
            },
        )?;
        self.prefix.note_prompt(rows_flat, num_rows, ROW_WIDTH);
        self.commit_rows(slot, (rows_flat, num_rows, 0), sampling, out);
        self.slots[slot]
            .ras
            .init_from_prompt(rows_flat, num_rows, ROW_WIDTH);
        Ok(())
    }

    /// Appends rows after the slot's audio, keeping its state.
    pub fn append_rows(
        &mut self,
        slot: usize,
        rows_flat: &[i32],
        num_rows: usize,
        sampling: &FrameSampling,
    ) -> Result<()> {
        let st = self
            .slots
            .get(slot)
            .filter(|st| st.loaded)
            .ok_or_else(|| format!("slot {slot} has no prompt to append to"))?;
        if num_rows == 0 || rows_flat.len() < num_rows * ROW_WIDTH {
            return Err(format!("invalid append rows {num_rows}").into());
        }
        let base = st.pos;
        let total = num_rows + 1;
        if base + total > self.max_context {
            return Err(format!(
                "context full: {} rows in slot, {num_rows} appended, {} allowed",
                base + 1,
                self.max_context
            )
            .into());
        }
        let mut ext = Vec::with_capacity(total * ROW_WIDTH);
        ext.extend_from_slice(&st.last_row);
        ext.extend_from_slice(&rows_flat[..num_rows * ROW_WIDTH]);
        // The last row is cached unless it was never fed.
        let (start, carry_hid) = if st.unfed {
            (0, None)
        } else {
            (1, Some(st.last_hidden.clone()))
        };
        self.slots[slot].loaded = false;
        let out = self.feed_rows(
            slot,
            &ext,
            total,
            Feed {
                base,
                start,
                carry_hid,
                save_p: None,
                save_slot: None,
            },
        )?;
        self.commit_rows(slot, (&ext, total, base), sampling, out);
        let ras = &mut self.slots[slot].ras;
        for r in 0..num_rows {
            ras.push(rows_flat[r * ROW_WIDTH]);
        }
        Ok(())
    }

    /// Marks `slot` ready to emit frames.
    fn commit_rows(
        &mut self,
        slot: usize,
        (rows_flat, num_rows, base): (&[i32], usize, usize),
        sampling: &FrameSampling,
        (last_hidden, last_logits): (Vec<f32>, Vec<f32>),
    ) {
        let last_idx = num_rows - 1;
        let st = &mut self.slots[slot];
        st.active = true;
        st.loaded = true;
        st.unfed = false;
        st.pos = base + last_idx;
        st.frame_idx = 0;
        st.sampling = *sampling;
        st.last_row
            .copy_from_slice(&rows_flat[last_idx * ROW_WIDTH..(last_idx + 1) * ROW_WIDTH]);
        st.last_hidden = last_hidden;
        st.last_logits = last_logits;
    }

    /// Feeds rows from `start`, returning last hidden and logits.
    fn feed_rows(
        &mut self,
        slot: usize,
        rows_flat: &[i32],
        num_rows: usize,
        feed: Feed,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let Feed {
            base,
            start,
            carry_hid,
            save_p,
            save_slot,
        } = feed;
        let (mut start, mut carry_hid) = (start, carry_hid);
        let cb_max = self.cfg.tower.vocab as i32 - 1;
        let n_res = self.cfg.tower.residual_layers as usize;
        let h = self.cfg.stack.hidden as usize;
        let bb_taps = Wants::role(self.backbone.graph(), 0, Role::Taps);
        let mut last_hidden = carry_hid.clone();

        while start < num_rows {
            let mut end = (start + PREFILL_CHUNK).min(num_rows);
            if let Some(p) = save_p
                && p > start
                && p < end
            {
                end = p;
            }
            let bb_len = end - start;
            let bb_refs: Vec<&[i32]> = (start..end)
                .map(|r| &rows_flat[r * ROW_WIDTH..(r + 1) * ROW_WIDTH])
                .collect();
            let ple = self.backbone_embed_rows(&bb_refs);
            let bb_pos = Tensor::u32(
                vec![bb_len],
                ((base + start) as u32..(base + end) as u32).collect(),
            );
            let bb_sl = Tensor::u32(vec![bb_len], vec![slot as u32; bb_len]);

            let tw_start = if carry_hid.is_some() {
                start - 1
            } else {
                start
            };
            let tw_end = end - 1;
            let tw_len = tw_end - tw_start;
            let (bb_slots, bb_filled) = self.backbone.launch_step(
                0,
                &[
                    StepInput::Host(&ple),
                    StepInput::Host(&bb_pos),
                    StepInput::Host(&bb_sl),
                ],
                bb_len,
                base + end - 1,
                1,
                bb_taps,
                tw_len == 0,
            )?;

            if tw_len > 0 {
                let bb_addr = self.backbone.output_addr(bb_slots[0]);
                let tw_hidden_host = if bb_addr.is_none() {
                    let tail_len = if carry_hid.is_some() {
                        bb_len - 1
                    } else {
                        tw_len
                    };
                    let mut buf = Vec::with_capacity(tw_len * h);
                    if let Some(prev) = &carry_hid {
                        buf.extend_from_slice(prev);
                    }
                    if tail_len > 0 {
                        let raw = self.backbone.read_rows(bb_slots[0], tail_len, bb_filled)?;
                        buf.extend_from_slice(raw.floats()?);
                    }
                    Some(Tensor::f32(vec![tw_len, h], buf))
                } else {
                    None
                };
                let tw_in_refs: Vec<&[i32]> = (tw_start..tw_end)
                    .map(|r| &rows_flat[r * ROW_WIDTH..(r + 1) * ROW_WIDTH])
                    .collect();
                let tw_nxt_refs: Vec<&[i32]> = (tw_start + 1..tw_end + 1)
                    .map(|r| &rows_flat[r * ROW_WIDTH..(r + 1) * ROW_WIDTH])
                    .collect();
                let unseen = self.unseen_sum_rows(&tw_in_refs);
                let is_sem_vals: Vec<f32> = tw_nxt_refs
                    .iter()
                    .map(|r| {
                        if r[0] >= 0 && self.cfg.special.is_semantic(r[0] as u32) {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let is_sem = Tensor::f32(vec![tw_len, 1], is_sem_vals);
                let tw_pos = Tensor::u32(
                    vec![tw_len],
                    ((base + tw_start) as u32..(base + tw_end) as u32).collect(),
                );
                let tw_sl = Tensor::u32(vec![tw_len], vec![slot as u32; tw_len]);
                let code_tensors: Vec<Tensor> = (0..n_res)
                    .map(|r| {
                        let vals: Vec<u32> = tw_nxt_refs
                            .iter()
                            .map(|row| row[1 + r].clamp(0, cb_max) as u32)
                            .collect();
                        Tensor::u32(vec![tw_len], vals)
                    })
                    .collect();
                let tw_hid_input = match (bb_addr, &carry_hid, &tw_hidden_host) {
                    (Some(addr), Some(prev), _) => StepInput::Prepend {
                        head: prev,
                        tail_addr: addr,
                        width: h,
                    },
                    (Some(addr), None, _) => StepInput::Device { addr, width: h },
                    (None, _, Some(t)) => StepInput::Host(t),
                    _ => unreachable!(),
                };
                let mut tw_in = Vec::with_capacity(5 + n_res);
                tw_in.push(tw_hid_input);
                tw_in.push(StepInput::Host(&unseen));
                tw_in.push(StepInput::Host(&is_sem));
                tw_in.push(StepInput::Host(&tw_pos));
                tw_in.push(StepInput::Host(&tw_sl));
                for ct in &code_tensors {
                    tw_in.push(StepInput::Host(ct));
                }
                let _ = self.tower.launch_step(
                    0,
                    &tw_in,
                    tw_len,
                    base + tw_end - 1,
                    1,
                    Wants::NONE,
                    true,
                )?;
            }

            let chunk_last = self.backbone.read_row(bb_slots[0], bb_len - 1, bb_filled)?;
            if let (Some(p), Some(cslot)) = (save_p, save_slot)
                && end == p
                && self.backbone.copy_slot_prefix(slot, cslot, p)?
                && (p <= 1 || self.tower.copy_slot_prefix(slot, cslot, p - 1)?)
            {
                self.prefix
                    .store(cslot, rows_flat, p, ROW_WIDTH, chunk_last.clone());
            }
            carry_hid = Some(chunk_last.clone());
            last_hidden = Some(chunk_last);
            start = end;
        }

        let last_hidden = last_hidden.ok_or("missing last hidden row")?;
        let h_in = Tensor::f32(vec![1, h], last_hidden.clone());
        let logits_out = self.backbone.run_step(1, &[h_in], 1, 0, 1, Wants::ALL)?;
        Ok((last_hidden, logits_out[0].floats()?.to_vec()))
    }

    /// Samples main tokens and runs the tower on active slots.
    pub fn step_tower(&mut self, slots: &[usize]) -> Result<Vec<[i32; ROW_WIDTH]>> {
        let mut results = vec![[0i32; ROW_WIDTH]; slots.len()];
        let mut live: Vec<(usize, usize, i32)> = Vec::with_capacity(slots.len());
        let vocab = self.cfg.tower.vocab;
        for (out_i, &s) in slots.iter().enumerate() {
            let st = &mut self.slots[s];
            if !st.active {
                results[out_i][0] = self.cfg.special.eos as i32;
                continue;
            }
            let (tok, c0, is_sem) = sample_main_ras(
                &st.last_logits,
                &self.cand_ids,
                &mut st.ras,
                &st.sampling,
                st.frame_idx,
                &self.cfg.special,
                vocab,
            );
            results[out_i][0] = tok;
            results[out_i][1] = c0;
            if !is_sem || tok == self.cfg.special.eos as i32 {
                st.active = false;
            } else {
                live.push((out_i, s, c0));
            }
        }
        if live.is_empty() {
            return Ok(results);
        }

        let m = live.len();
        let h = self.cfg.stack.hidden as usize;
        let mut h_flat = Vec::with_capacity(m * h);
        let mut c0_vec = Vec::with_capacity(m);
        let mut pos_vec = Vec::with_capacity(m);
        let mut sl_vec = Vec::with_capacity(m);
        let mut prev_rows = Vec::with_capacity(m);
        for &(_, s, c0) in &live {
            let st = &self.slots[s];
            h_flat.extend_from_slice(&st.last_hidden);
            c0_vec.push(c0 as u32);
            pos_vec.push(st.pos as u32);
            sl_vec.push(s as u32);
            prev_rows.push(&st.last_row[..]);
        }
        let furthest = pos_vec.iter().copied().max().unwrap_or(0) as usize;
        let unseen = self.unseen_sum_rows(&prev_rows);
        let h_in = Tensor::f32(vec![m, h], h_flat);
        let c0_t = Tensor::u32(vec![m], c0_vec);
        let pos_t = Tensor::u32(vec![m], pos_vec);
        let sl_t = Tensor::u32(vec![m], sl_vec);

        let n_res = self.cfg.tower.residual_layers as usize;
        let res_vocab = self.cfg.tower.residual_vocab as usize;

        // Entry 1: fused shared layers + residual layer 0.
        let (out0, filled0) = self.tower.launch_step(
            1,
            &[
                StepInput::Host(&h_in),
                StepInput::Host(&c0_t),
                StepInput::Host(&unseen),
                StepInput::Host(&pos_t),
                StepInput::Host(&sl_t),
            ],
            m,
            furthest,
            m,
            Wants::ALL,
            false,
        )?;
        let (mut carried, logits0_slot) = if n_res > 1 {
            let carried = match self.tower.stage_rows(out0[0], 0, m, filled0)? {
                Some((addr, width)) => Some(CarriedHidden::Device { addr, width }),
                None => Some(CarriedHidden::Host(
                    self.tower.read_rows(out0[0], m, filled0)?,
                )),
            };
            (carried, out0[1])
        } else {
            (None, out0[0])
        };
        let params_for = |slots_state: &[SlotState], cb_idx: usize| -> Vec<_> {
            live.iter()
                .map(|&(_, s, _)| {
                    residual_sample_row(
                        &slots_state[s].sampling,
                        slots_state[s].frame_idx,
                        cb_idx as u32,
                    )
                })
                .collect()
        };
        let staged_meta = (n_res > 1)
            .then(|| self.tower.stage_inputs_u32(2, &[3, 4], m))
            .transpose()?
            .flatten();
        let stage = (n_res > 0)
            .then(|| self.tower.alloc_stage(1, n_res * m * 4))
            .transpose()?
            .flatten();
        let mut async_codes: Option<(u64, u64)> = None;
        let mut prev_codes = vec![0u32; m];
        let draw_layer = |tower: &mut StepRunner,
                          slots_state: &[SlotState],
                          logits_slot: tessera_engine::Slot,
                          filled: usize,
                          cb_idx: usize,
                          results: &mut [[i32; ROW_WIDTH]],
                          prev_codes: &mut [u32]|
         -> Result<()> {
            let params = params_for(slots_state, cb_idx);
            if let Some(drawn) = tower.sample_rows(logits_slot, res_vocab, &params)? {
                for (row_i, &(out_i, _, _)) in live.iter().enumerate() {
                    let code = drawn[row_i].min(res_vocab as u32 - 1);
                    results[out_i][1 + cb_idx] = code as i32;
                    prev_codes[row_i] = code;
                }
                return Ok(());
            }
            let logits = tower.read_rows(logits_slot, m, filled)?;
            let logits_f = logits.floats()?;
            for (row_i, &(out_i, s, _)) in live.iter().enumerate() {
                let st = &slots_state[s];
                let row = &logits_f[row_i * res_vocab..(row_i + 1) * res_vocab];
                let code = sample_residual(row, &st.sampling, st.frame_idx, cb_idx as u32);
                results[out_i][1 + cb_idx] = code;
                prev_codes[row_i] = code as u32;
            }
            Ok(())
        };

        let p0 = params_for(&self.slots, 1);
        if let Some((codes_ptr, codes_epoch)) = stage
            && self
                .tower
                .sample_rows_into(logits0_slot, res_vocab, &p0, codes_ptr, (0, n_res))?
        {
            async_codes = Some((codes_ptr, codes_epoch));
        } else {
            draw_layer(
                &mut self.tower,
                &self.slots,
                logits0_slot,
                filled0,
                1,
                &mut results,
                &mut prev_codes,
            )?;
        }

        // Entries 2..=R: residual layers chained on device.
        for r in 1..n_res {
            let prev_h = carried.take().expect("carried hidden");
            let code_t = async_codes
                .is_none()
                .then(|| Tensor::u32(vec![m], prev_codes.clone()));
            let code_in = match (&async_codes, &code_t) {
                (Some((codes_ptr, _)), _) => StepInput::DeviceU32 {
                    addr: codes_ptr + ((r - 1) * m * 4) as u64,
                },
                (None, Some(t)) => StepInput::Host(t),
                _ => unreachable!(),
            };
            let (pos_in, sl_in) = match staged_meta.as_deref() {
                Some([pos_addr, sl_addr]) => (
                    StepInput::DeviceU32 { addr: *pos_addr },
                    StepInput::DeviceU32 { addr: *sl_addr },
                ),
                _ => (StepInput::Host(&pos_t), StepInput::Host(&sl_t)),
            };
            let (out_r, filled_r) = self.tower.launch_step(
                1 + r,
                &[prev_h.as_input(), code_in, pos_in, sl_in],
                m,
                furthest,
                m,
                Wants::ALL,
                false,
            )?;
            let logits_slot = if r + 1 < n_res {
                carried = match self.tower.stage_rows(out_r[0], 0, m, filled_r)? {
                    Some((addr, width)) => Some(CarriedHidden::Device { addr, width }),
                    None => Some(CarriedHidden::Host(
                        self.tower.read_rows(out_r[0], m, filled_r)?,
                    )),
                };
                out_r[1]
            } else {
                out_r[0]
            };
            if let Some((codes_ptr, _)) = async_codes {
                let pr = params_for(&self.slots, r + 1);
                if !self.tower.sample_rows_into(
                    logits_slot,
                    res_vocab,
                    &pr,
                    codes_ptr + (r * m * 4) as u64,
                    (r, n_res),
                )? {
                    return Err("device sampler unavailable mid-tower".into());
                }
            } else {
                draw_layer(
                    &mut self.tower,
                    &self.slots,
                    logits_slot,
                    filled_r,
                    r + 1,
                    &mut results,
                    &mut prev_codes,
                )?;
            }
        }

        if let Some((_, codes_epoch)) = async_codes {
            let all = self.tower.read_stage_u32(1, codes_epoch, n_res * m)?;
            for r in 0..n_res {
                for (row_i, &(out_i, _, _)) in live.iter().enumerate() {
                    let code = all[r * m + row_i].min(res_vocab as u32 - 1);
                    results[out_i][2 + r] = code as i32;
                }
            }
        }

        for &(out_i, s, _) in &live {
            let st = &mut self.slots[s];
            st.last_row = results[out_i];
            st.pos = (st.pos + 1).min(self.max_context - 1);
            st.frame_idx += 1;
            st.unfed = true;
        }
        Ok(results)
    }

    /// Advances the 40-layer backbone one batched step on active slots.
    pub fn step_backbone(&mut self, slots: &[usize]) -> Result<()> {
        let live: Vec<usize> = slots
            .iter()
            .copied()
            .filter(|&s| self.slots.get(s).is_some_and(|st| st.active))
            .collect();
        if live.is_empty() {
            return Ok(());
        }
        let m = live.len();
        let row_refs: Vec<&[i32]> = live.iter().map(|&s| &self.slots[s].last_row[..]).collect();
        let ple = self.backbone_embed_rows(&row_refs);
        let pos_vec: Vec<u32> = live.iter().map(|&s| self.slots[s].pos as u32).collect();
        let sl_vec: Vec<u32> = live.iter().map(|&s| s as u32).collect();
        let furthest = pos_vec.iter().copied().max().unwrap_or(0) as usize;
        let out = self.backbone.run_step(
            0,
            &[
                ple,
                Tensor::u32(vec![m], pos_vec),
                Tensor::u32(vec![m], sl_vec),
            ],
            m,
            furthest,
            m,
            Wants::ALL,
        )?;
        let h_all = out[0].floats()?;
        let l_all = out[1].floats()?;
        let (h, l) = (
            self.cfg.stack.hidden as usize,
            self.cfg.special.main_head_rows() as usize,
        );
        for (i, &s) in live.iter().enumerate() {
            let st = &mut self.slots[s];
            st.last_hidden.copy_from_slice(&h_all[i * h..(i + 1) * h]);
            st.last_logits.copy_from_slice(&l_all[i * l..(i + 1) * l]);
            st.unfed = false;
        }
        Ok(())
    }

    /// Runs `step_tower` then `step_backbone` on active slots.
    pub fn step_frames(&mut self, slots: &[usize]) -> Result<Vec<[i32; ROW_WIDTH]>> {
        let rows = self.step_tower(slots)?;
        self.step_backbone(slots)?;
        Ok(rows)
    }
}
