//! Wires Drama-3 runner and `modded_dac` codec to `Speech`.

use crate::sched::{self, Codec, Runner, Scheduler};
use crate::voices;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tessera_bundle::drama3::{Drama3Runner, FrameSampling};
use tessera_bundle::family::modded_dac::ModdedDac;
use tessera_engine::Settings;
use tessera_tasks::Error;
use tessera_tasks::api::{Speech, SpeechInfo, SpeechParams, Tokens};
use tessera_tokenize::hf::Hf;

struct HfTokens(Hf);

impl Tokens for HfTokens {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.0.encode(text)
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.0.decode(ids)
    }
}

struct Drama3Backend(Drama3Runner);

fn sampling(params: &SpeechParams, seed: u64) -> FrameSampling {
    FrameSampling {
        temperature: params.temperature,
        top_p: params.top_p,
        top_k: params.top_k,
        repetition_penalty: params.repetition_penalty,
        seed,
    }
}

impl Runner for Drama3Backend {
    fn prefill_slot(
        &mut self,
        slot: usize,
        rows: &[i32],
        num_rows: usize,
        params: &SpeechParams,
        seed: u64,
    ) -> Result<(), String> {
        self.0
            .prefill_slot(slot, rows, num_rows, &sampling(params, seed))
            .map_err(|e| e.to_string())
    }

    fn append_rows(
        &mut self,
        slot: usize,
        rows: &[i32],
        num_rows: usize,
        params: &SpeechParams,
        seed: u64,
    ) -> Result<(), String> {
        self.0
            .append_rows(slot, rows, num_rows, &sampling(params, seed))
            .map_err(|e| e.to_string())
    }

    fn step_tower(&mut self, slots: &[usize]) -> Result<Vec<[i32; 11]>, String> {
        self.0.step_tower(slots).map_err(|e| e.to_string())
    }

    fn step_backbone(&mut self, slots: &[usize]) -> Result<(), String> {
        self.0.step_backbone(slots).map_err(|e| e.to_string())
    }

    fn deactivate_slot(&mut self, slot: usize) {
        self.0.deactivate_slot(slot);
    }
}

struct DacBackend(ModdedDac);

impl Codec for DacBackend {
    fn reset_slot(&mut self, slot: usize) -> Result<(), String> {
        self.0.reset_slot(slot).map_err(|e| e.to_string())
    }

    fn decode_frames(
        &mut self,
        slots: &[usize],
        codes: &[i32],
        stride: usize,
    ) -> Result<Vec<i16>, String> {
        self.0
            .decode_frames(slots, codes, stride)
            .map_err(|e| e.to_string())
    }

    fn supports_overlap(&self) -> bool {
        self.0.supports_overlap()
    }

    fn launch_decode_frames(
        &mut self,
        slots: &[usize],
        codes: &[i32],
        stride: usize,
    ) -> Result<(), String> {
        self.0
            .launch_decode_frames(slots, codes, stride)
            .map_err(|e| e.to_string())
    }

    fn finish_decode_frames(&mut self) -> Result<Vec<i16>, String> {
        self.0.finish_decode_frames().map_err(|e| e.to_string())
    }

    fn encode_audio(&mut self, pcm_44k: &[f32]) -> Result<Vec<i32>, String> {
        self.0.encode_audio(pcm_44k).map_err(|e| e.to_string())
    }
}

/// Resolves the codec path from override or model directory.
fn resolve_codec(dir: &Path, override_path: Option<&Path>) -> Result<PathBuf, String> {
    let path = override_path
        .map(Path::to_path_buf)
        .unwrap_or_else(|| dir.join("codec").join("exlr8-codec.safetensors"));
    if !path.is_file() {
        return Err(format!("speech codec file not found: {}", path.display()));
    }
    Ok(path)
}

/// Loaded speech tokenizer and scheduler pair.
pub struct Loaded {
    pub tokens: Arc<dyn Tokens>,
    pub speech: Arc<dyn Speech>,
}

/// True when `config.json` in `dir` declares `model_type == "qwen3_tts"`.
fn is_qwen3_tts(dir: &Path) -> bool {
    let Ok(raw) = std::fs::read_to_string(dir.join("config.json")) else {
        return false;
    };
    serde_json::from_str::<serde_json::Value>(&raw)
        .ok()
        .and_then(|v| v.get("model_type")?.as_str().map(|s| s == "qwen3_tts"))
        .unwrap_or(false)
}

/// Opens Drama-3 or Qwen3-TTS speech model and streaming audio codec.
pub fn open(
    dir: &Path,
    manifest: Option<&str>,
    codec_path: Option<&Path>,
    voc_strides: Option<&str>,
    max_slots: usize,
    max_model_len: usize,
    settings: &Settings,
) -> Result<Loaded, String> {
    let strides = sched::parse_strides(voc_strides)?;
    let max_stride = sched::max_stride(&strides);
    let tokens: Arc<dyn Tokens> = Arc::new(HfTokens(Hf::open_dir(dir).map_err(|e| e.to_string())?));
    let speech: Arc<dyn Speech> = if is_qwen3_tts(dir) {
        crate::qwen3_tts::open(
            dir,
            manifest,
            codec_path,
            strides,
            max_stride,
            max_slots,
            max_model_len,
            settings,
        )?
    } else {
        let cpath = resolve_codec(dir, codec_path)?;
        let model_dir = dir.to_path_buf();
        let manifest = manifest.map(str::to_string);
        let settings = settings.clone();
        Arc::new(Scheduler::spawn(
            max_slots,
            strides,
            tokens.clone(),
            voices::default_dir(),
            move || {
                let runner = Drama3Runner::open(
                    &model_dir,
                    manifest.as_deref(),
                    max_slots,
                    max_model_len,
                    &settings,
                )
                .map_err(|e| e.to_string())?;
                let codec = ModdedDac::open(&cpath, max_slots, max_stride, &settings)
                    .map_err(|e| e.to_string())?;
                let meta = runner.meta();
                let codec_cb = codec.num_codebooks();
                if meta.num_codebooks != codec_cb {
                    return Err(format!(
                        "codebook count mismatch: model expects {}, codec has {codec_cb}",
                        meta.num_codebooks
                    ));
                }
                let info = SpeechInfo {
                    sample_rate: codec.sample_rate(),
                    codebooks: meta.num_codebooks,
                    frame_samples: codec.frame_samples(),
                    eos_token: meta.eos_token_id,
                    semantic_start: meta.semantic_start_id,
                    max_prompt_rows: max_model_len,
                    model: "drama-3",
                };
                Ok((Drama3Backend(runner), DacBackend(codec), info))
            },
        )?)
    };
    Ok(Loaded { tokens, speech })
}
