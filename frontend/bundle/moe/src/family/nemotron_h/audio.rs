//! Nemotron-3.5-Transcribe multi-stage audio, Sortformer, projector, and CTC loaders.

use std::error::Error;
use tessera_bundle_core::arch::{Ask, parse_keys, push_rules};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::{DecoderAudio, Loaded, LoadedAudio, LoadedVision, pull_raw};
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::Linear;
use tessera_engine::nemotron_transcribe::dsp::{default_hann_bf16, default_mel_fb_bf16};
use tessera_engine::nemotron_transcribe::{
    AudioConfig, asr_program, ctc_program, diar_program, proj_program,
};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const PLAIN_LAYER: &str = "norm1 norm1_bias=norm1.bias qkv=attn.w_qkv out_proj=attn.out_proj \
    out_bias=attn.out_proj.bias norm2 norm2_bias=norm2.bias fc1=ffn.net.0 fc1_bias=ffn.net.0.bias \
    fc2=ffn.net.3 fc2_bias=ffn.net.3.bias";
const QK_LAYER: &str = "q_norm=attn.q_norm q_norm_bias=attn.q_norm.bias \
    k_norm=attn.k_norm k_norm_bias=attn.k_norm.bias";

/// True when `json` declares a Nemotron-3.5-Transcribe `audio_config`.
pub(crate) fn has_audio(json: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(json)
        .ok()
        .and_then(|v| v.get("audio_config").cloned())
        .is_some()
}

/// Builds the `DecoderAudio` descriptor when `ask` is `nemo_speechlm`.
pub(crate) fn descriptor(ask: &Ask) -> Result<Option<DecoderAudio>> {
    if !has_audio(ask.json) {
        return Ok(None);
    }
    let acfg = parse_keys(ask.json, |k| AudioConfig::read(k, 1024))?;
    let c = &acfg.diar.cache;
    let max_frames =
        (c.cache_length + c.fifo_length + c.chunk_left + c.chunk_length + c.chunk_right) as usize;
    Ok(Some(DecoderAudio {
        kind: "nemotron_transcribe",
        dir: ask.dir.to_path_buf(),
        manifest: ask.manifest.map(str::to_string),
        json: ask.json.to_string(),
        audio_token: acfg.audio_token_id,
        d_model: acfg.asr.hidden as usize,
        n_window: c.chunk_length as usize,
        n_window_infer: c.chunk_left as usize,
        max_frames,
    }))
}

/// Rules for ASR encoder, Sortformer diarizer, projector, and CTC head.
pub(crate) fn stage_rules(c: &AudioConfig) -> [Vec<Rule>; 4] {
    let mut asr = Vec::new();
    push_rules(
        &mut asr,
        "",
        "perception.encoder.asr_encoder",
        "pre_proj=pre_encode.proj embed_norm embed_norm_bias=embed_norm.bias \
         final_norm final_norm_bias=final_norm.bias",
    );
    for l in 0..c.asr.layers as usize {
        let (dst, src) = (
            format!("layers.{l}"),
            format!("perception.encoder.asr_encoder.layers.{l}"),
        );
        push_rules(&mut asr, &dst, &src, PLAIN_LAYER);
        push_rules(&mut asr, &dst, &src, QK_LAYER);
    }

    let mut diar = Vec::new();
    push_rules(
        &mut diar,
        "",
        "perception.encoder.diarization_model.encoder",
        "embed_norm embed_norm_bias=embed_norm.bias final_norm final_norm_bias=final_norm.bias",
    );
    for l in 0..c.diar.encoder.layers as usize {
        push_rules(
            &mut diar,
            &format!("layers.{l}"),
            &format!("perception.encoder.diarization_model.encoder.layers.{l}"),
            PLAIN_LAYER,
        );
    }
    push_rules(
        &mut diar,
        "",
        "perception.encoder.diarization_model.sortformer_modules",
        "encoder_proj encoder_proj_bias=encoder_proj.bias \
         subpixel=subpixel_upsample subpixel_bias=subpixel_upsample.bias \
         head_fc1=first_hidden_to_hidden head_fc1_bias=first_hidden_to_hidden.bias \
         head_out=single_hidden_to_spks head_out_bias=single_hidden_to_spks.bias",
    );

    let mut proj = Vec::new();
    push_rules(
        &mut proj,
        "",
        "perception",
        "asr_norm=encoder.asr_norm asr_norm_bias=encoder.asr_norm.bias \
         diar_norm=encoder.diar_norm diar_norm_bias=encoder.diar_norm.bias \
         proj proj_bias=proj.bias",
    );

    let mut ctc = Vec::new();
    push_rules(
        &mut ctc,
        "",
        "ctc_timestamp.decoder",
        "upsample upsample_bias=upsample.bias \
         embed_norm=transformer.embed_norm embed_norm_bias=transformer.embed_norm.bias \
         final_norm=transformer.final_norm final_norm_bias=transformer.final_norm.bias \
         head=decoder_layers.0 head_bias=decoder_layers.0.bias",
    );
    for l in 0..c.ctc.layers as usize {
        let (dst, src) = (
            format!("layers.{l}"),
            format!("ctc_timestamp.decoder.transformer.layers.{l}"),
        );
        push_rules(&mut ctc, &dst, &src, PLAIN_LAYER);
        push_rules(&mut ctc, &dst, &src, QK_LAYER);
    }
    [asr, diar, proj, ctc]
}

const CTC_UPSAMPLE: &str = "ctc_timestamp.decoder.upsample.weight";

/// Permutes `ConvTranspose1d` `[in_c, out_c, k]` into `[k * out_c, in_c]`.
pub(crate) struct CtcOffer<'a> {
    inner: &'a dyn Offer,
    slices: Vec<Slice>,
    dims: Option<[usize; 3]>,
}

impl<'a> CtcOffer<'a> {
    pub(crate) fn wrap(inner: &'a dyn Offer) -> Self {
        let mut slices = inner.slices();
        let mut dims = None;
        for s in &mut slices {
            if s.name == CTC_UPSAMPLE
                && let [ic, oc, k] = *s.shape.as_slice()
            {
                s.shape = vec![k * oc, ic];
                s.stored = Stored::F32;
                dims = Some([ic, oc, k]);
            }
        }
        Self {
            inner,
            slices,
            dims,
        }
    }
}

impl Offer for CtcOffer<'_> {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }

    fn floats(&self, name: &str) -> std::result::Result<Vec<f32>, CpError> {
        let raw = self.inner.floats(name)?;
        if name != CTC_UPSAMPLE {
            return Ok(raw);
        }
        let Some([ic, oc, k]) = self.dims else {
            return Ok(raw);
        };
        let mut out = vec![0.0f32; k * oc * ic];
        for i in 0..ic {
            for o in 0..oc {
                for t in 0..k {
                    out[(t * oc + o) * ic + i] = raw[(i * oc + o) * k + t];
                }
            }
        }
        Ok(out)
    }

    fn packed(&self, name: &str) -> std::result::Result<Vec<u8>, CpError> {
        if name == CTC_UPSAMPLE && self.dims.is_some() {
            let v = self.floats(name)?;
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for f in v {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
            return Ok(bytes);
        }
        self.inner.packed(name)
    }

    fn share_align(&self, name: &str) -> Option<[usize; 2]> {
        if name == CTC_UPSAMPLE && self.dims.is_some() {
            return None;
        }
        self.inner.share_align(name)
    }

    fn input_scale(&self, name: &str) -> Option<f32> {
        if name == CTC_UPSAMPLE && self.dims.is_some() {
            return None;
        }
        self.inner.input_scale(name)
    }
}

fn pull_stage(
    graph: tessera_engine::Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[Rule],
) -> Result<LoadedVision> {
    let (raw, pins) = pull_raw(&graph, offer, layers, &[rules], &|_| None)?;
    let weights = raw.into_iter().map(Loaded::into_weight).collect();
    Ok(LoadedVision {
        graph,
        weights,
        pins,
        newline: None,
        pos_embed: None,
    })
}

fn load_audio(aud: &DecoderAudio) -> Result<LoadedAudio> {
    let acfg = parse_keys(&aud.json, |k| AudioConfig::read(k, aud.max_frames as u64))?;
    let offer = tessera_bundle_core::offer(&aud.dir, aud.manifest.as_deref())?;
    let [asr_r, diar_r, proj_r, ctc_r] = stage_rules(&acfg);
    let asr = pull_stage(
        asr_program::<Linear>(&acfg.asr),
        offer.as_ref(),
        acfg.asr.layers,
        &asr_r,
    )?;
    let diar = pull_stage(
        diar_program::<Linear>(&acfg.diar),
        offer.as_ref(),
        acfg.diar.encoder.layers,
        &diar_r,
    )?;
    let proj = pull_stage(
        proj_program::<Linear>(&acfg.proj),
        offer.as_ref(),
        0,
        &proj_r,
    )?;
    let ctc_offer = CtcOffer::wrap(offer.as_ref());
    let ctc = pull_stage(
        ctc_program::<Linear>(&acfg.ctc),
        &ctc_offer,
        acfg.ctc.layers,
        &ctc_r,
    )?;
    let window = offer
        .floats("perception.preprocessor.featurizer.window")
        .unwrap_or_else(|_| default_hann_bf16());
    let fb = offer
        .floats("perception.preprocessor.featurizer.fb")
        .unwrap_or_else(|_| default_mel_fb_bf16());
    let diar_pre =
        offer.floats("perception.encoder.diarization_model.encoder.pre_encode.proj.weight")?;
    let silence = offer
        .floats("perception.encoder.diarization_model.sortformer_modules.learnable_sil_emb")
        .unwrap_or_else(|_| vec![0.0; acfg.diar.encoder.hidden as usize]);
    Ok(LoadedAudio {
        stages: vec![asr, diar, proj, ctc],
        tensors: vec![
            ("window".into(), window),
            ("fb".into(), fb),
            ("diar_pre_proj".into(), diar_pre),
            ("silence_embeds".into(), silence),
        ],
    })
}

tessera_bundle_core::audio!("nemotron_transcribe", load_audio);
