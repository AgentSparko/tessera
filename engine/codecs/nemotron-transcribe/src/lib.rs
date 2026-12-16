//! Nemotron transcription audio features, diarization and word alignment.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use tessera_codec::Error;
use tessera_codec::audio::{
    AudioCodec, Decode, Diarization, DiarizeRequest, Encode, Frames, Host, Plan, Profile, Session,
    Source, SpeakerSegment, Stages, Tower, language_name, push_word, run_job, split_language,
};
use tessera_mem::Tensor;
use tessera_models_core::keys::{Keys, Offered};
use tessera_models_encoders::nemotron_transcribe::align::{
    AlignedWord, DiarSpan, ctc_forced_align, diarization_segments, extract_speaker_turns,
    match_speakers, refine_word_timestamps, resample_probs,
};
use tessera_models_encoders::nemotron_transcribe::cache::SpeakerCache;
use tessera_models_encoders::nemotron_transcribe::dsp::{
    HOP_LEN, SAMPLE_RATE, chunk_windows, default_hann_bf16, default_mel_fb_bf16, nemo_log_mel,
    normalize_per_feature, pack_pre_encode, project_packed,
};
use tessera_models_encoders::nemotron_transcribe::{AudioConfig, speaker_table, subpixel_inputs};

const ASR: usize = 0;
const DIAR: usize = 1;
const PROJ: usize = 2;
const CTC: usize = 3;
const STAGES: &[&str] = &["asr", "diar", "proj", "ctc"];
const TEXT_MARK: &str = "<asr_text>";

struct NemotronJob {
    asr_mel: Vec<f32>,
    diar_all: Vec<f32>,
    valid_mel: usize,
    padded_mel: usize,
    need_ctc: bool,
}

struct NemotronOut {
    embeds: Vec<f32>,
    hidden: usize,
    frames: usize,
    valid_mel: usize,
    speaker_logits: Vec<f32>,
    ctc_logits: Option<Vec<f32>>,
}

/// Values that worker jobs read.
struct NemotronState {
    cfg: AudioConfig,
    silence: Vec<f32>,
    table: Vec<f32>,
}

/// One loaded Nemotron audio encoder.
struct NemotronPrep {
    state: Arc<NemotronState>,
    window: Vec<f32>,
    fb: Vec<f32>,
    diar_pre: Vec<f32>,
    align_tok: Option<Encode>,
}

fn packed_pos_bounds(frames: usize) -> (Tensor, Tensor) {
    let pos: Vec<u32> = (0..frames as u32).collect();
    let mut bounds = Vec::with_capacity(frames * 2);
    for _ in 0..frames {
        bounds.push(0);
        bounds.push(frames as u32);
    }
    (
        Tensor::u32(vec![frames], pos),
        Tensor::u32(vec![frames, 2], bounds),
    )
}

impl NemotronState {
    fn encode(&self, stages: &mut dyn Stages, job: &NemotronJob) -> Result<NemotronOut, Error> {
        let NemotronJob {
            ref asr_mel,
            ref diar_all,
            valid_mel,
            padded_mel,
            need_ctc,
        } = *job;
        let sub = self.cfg.asr.subsampling as usize;
        let n_mels = self.cfg.asr.mel_bins as usize;
        let num_frames = padded_mel / sub;
        let cache_cfg = &self.cfg.diar.cache;
        let (clen, left, right) = (
            cache_cfg.chunk_length as usize,
            cache_cfg.chunk_left as usize,
            cache_cfg.chunk_right as usize,
        );

        // 1. Chunked ASR encoder on per-feature normalized log-mel.
        let asr_h = self.cfg.asr.hidden as usize;
        let sub_in = sub * n_mels;
        let windows = chunk_windows(num_frames, clen, left, right);
        let single_win =
            windows.len() == 1 && windows[0].out_start == 0 && windows[0].out_end == num_frames;
        let asr_hidden = if single_win {
            let (pos, bounds) = packed_pos_bounds(num_frames);
            stages.run(
                ASR,
                &[
                    Tensor::f32(vec![num_frames, sub_in], asr_mel.to_vec()),
                    pos,
                    bounds,
                ],
            )?
        } else {
            let mut hidden = vec![0.0f32; num_frames * asr_h];
            for w in &windows {
                let len = w.ctx_end - w.ctx_start;
                let (pos, bounds) = packed_pos_bounds(len);
                let slice = asr_mel[w.ctx_start * sub_in..w.ctx_end * sub_in].to_vec();
                let out = stages.run(ASR, &[Tensor::f32(vec![len, sub_in], slice), pos, bounds])?;
                let dst = (w.ctx_start + w.out_start) * asr_h;
                let take = (w.out_end - w.out_start) * asr_h;
                hidden[dst..dst + take]
                    .copy_from_slice(&out[w.out_start * asr_h..w.out_start * asr_h + take]);
            }
            hidden
        };

        // 2. Chunked Sortformer diarizer with speaker cache on mel.
        let diar_h = self.cfg.diar.encoder.hidden as usize;
        let ns = self.cfg.diar.num_speakers as usize;
        let mut cache = SpeakerCache::new(cache_cfg, diar_h, ns, sub);
        let mut spk_logits = Vec::with_capacity(padded_mel * ns);
        let mut start = 0usize;
        while start < num_frames {
            let end = (start + clen).min(num_frames);
            let n_chunk = end - start;
            let ctx_s = start.saturating_sub(left);
            let lookback = start - ctx_s;
            let ctx_e = (end + right).min(num_frames);
            let cached = cache.get_embeds();
            let cached_len = cache.cached_len();
            let step_len = cached_len + (ctx_e - ctx_s);
            let mut step_e = Vec::with_capacity(step_len * diar_h);
            step_e.extend_from_slice(&cached);
            step_e.extend_from_slice(&diar_all[ctx_s * diar_h..ctx_e * diar_h]);
            let (pos, bounds) = packed_pos_bounds(step_len);
            let (cids, cmask) = subpixel_inputs(step_len);
            let logits = stages.run(
                DIAR,
                &[
                    Tensor::f32(vec![step_len, diar_h], step_e.clone()),
                    pos,
                    bounds,
                    Tensor::u32(vec![step_len, 3], cids),
                    Tensor::f32(vec![step_len, 3, 1], cmask),
                ],
            )?;
            let mut mask = vec![true; step_len];
            for j in 0..(ctx_e - ctx_s) {
                mask[cached_len + j] = (ctx_s + j) * sub < valid_mel;
            }
            cache.update(&step_e, &logits, &self.silence, n_chunk, &mask, lookback);
            let l0 = (cached_len + lookback) * sub * ns;
            let l1 = l0 + n_chunk * sub * ns;
            spk_logits.extend_from_slice(&logits[l0..l1]);
            start = end;
        }

        // 3. Speaker-fusion projector into LLM embedding space.
        let thr = self.cfg.proj.threshold;
        let inv_sub = 1.0 / sub as f32;
        let mut activity = vec![0.0f32; num_frames * ns];
        for f in 0..num_frames {
            for s in 0..ns {
                let mut sum = 0.0f32;
                for k in 0..sub {
                    let lg = spk_logits[(f * sub + k) * ns + s];
                    sum += 1.0 / (1.0 + (-lg).exp());
                }
                activity[f * ns + s] = if sum * inv_sub > thr { 1.0 } else { 0.0 };
            }
        }
        let llm_h = self.cfg.proj.out_dim as usize;
        let max_p = self.cfg.proj.max_frames as usize;
        let mut embeds = if num_frames <= max_p {
            stages.run(
                PROJ,
                &[
                    Tensor::f32(vec![num_frames, asr_h], asr_hidden.clone()),
                    Tensor::f32(vec![num_frames, ns], activity),
                    Tensor::f32(vec![ns, asr_h], self.table.clone()),
                ],
            )?
        } else {
            let mut all = Vec::with_capacity(num_frames * llm_h);
            let mut at = 0usize;
            while at < num_frames {
                let take = max_p.min(num_frames - at);
                let out = stages.run(
                    PROJ,
                    &[
                        Tensor::f32(
                            vec![take, asr_h],
                            asr_hidden[at * asr_h..(at + take) * asr_h].to_vec(),
                        ),
                        Tensor::f32(vec![take, ns], activity[at * ns..(at + take) * ns].to_vec()),
                        Tensor::f32(vec![ns, asr_h], self.table.clone()),
                    ],
                )?;
                all.extend_from_slice(&out);
                at += take;
            }
            all
        };
        let valid_enc = valid_mel.div_ceil(sub);
        embeds.truncate(valid_enc * llm_h);

        // 4. Optional chunked CTC word-timestamp head on raw ASR states.
        let ctc_logits = if need_ctc {
            let up = self.cfg.ctc.upsample as usize;
            let vocab = self.cfg.ctc.vocab as usize;
            if single_win {
                let up_len = num_frames * up;
                let (pos, bounds) = packed_pos_bounds(up_len);
                Some(stages.run(
                    CTC,
                    &[
                        Tensor::f32(vec![num_frames, asr_h], asr_hidden),
                        pos,
                        bounds,
                    ],
                )?)
            } else {
                let mut all = vec![0.0f32; num_frames * up * vocab];
                for w in &windows {
                    let len = w.ctx_end - w.ctx_start;
                    let up_len = len * up;
                    let (pos, bounds) = packed_pos_bounds(up_len);
                    let out = stages.run(
                        CTC,
                        &[
                            Tensor::f32(
                                vec![len, asr_h],
                                asr_hidden[w.ctx_start * asr_h..w.ctx_end * asr_h].to_vec(),
                            ),
                            pos,
                            bounds,
                        ],
                    )?;
                    let dst = (w.ctx_start + w.out_start) * up * vocab;
                    let take = (w.out_end - w.out_start) * up * vocab;
                    all[dst..dst + take].copy_from_slice(
                        &out[w.out_start * up * vocab..w.out_start * up * vocab + take],
                    );
                }
                Some(all)
            }
        } else {
            None
        };

        Ok(NemotronOut {
            embeds,
            hidden: llm_h,
            frames: valid_enc,
            valid_mel,
            speaker_logits: spk_logits,
            ctc_logits,
        })
    }
}

impl NemotronPrep {
    fn run_nemotron(
        &self,
        tower: &dyn Tower,
        pcm_16k: &[f32],
        need_ctc: bool,
    ) -> Result<NemotronOut, Error> {
        let cfg = &self.state.cfg;
        // Prep CPU features outside worker to overlap GPU stages.
        let sub = cfg.asr.subsampling as usize;
        let n_mels = cfg.asr.mel_bins as usize;
        let (mel, valid_mel, padded_mel) =
            nemo_log_mel(pcm_16k, &self.window, &self.fb, n_mels, sub);
        if valid_mel == 0 {
            return Err("audio clip is too short".into());
        }
        let num_frames = padded_mel / sub;
        let asr_mel = normalize_per_feature(&mel, valid_mel, padded_mel, n_mels);
        let diar_h = cfg.diar.encoder.hidden as usize;
        let diar_all = project_packed(&mel, &self.diar_pre, num_frames, diar_h, sub * n_mels);
        let job = NemotronJob {
            asr_mel,
            diar_all,
            valid_mel,
            padded_mel,
            need_ctc,
        };
        let state = self.state.clone();
        run_job(tower, move |stages| state.encode(stages, &job))
    }
}

impl Session for NemotronPrep {
    fn encode(&self, tower: &dyn Tower, pcm_16k: &[f32]) -> Result<Frames, Error> {
        let out = self.run_nemotron(tower, pcm_16k, false)?;
        Ok(Frames {
            embeds: out.embeds,
            hidden: out.hidden,
            frames: out.frames,
        })
    }

    /// Runs speaker diarization, attributed transcription, and CTC word alignment.
    fn diarize(
        &self,
        tower: &dyn Tower,
        req: &DiarizeRequest,
        decode: Decode<'_>,
    ) -> Result<Diarization, Error> {
        let cfg = &self.state.cfg;
        let align_tok = &self.align_tok;
        let need_ctc = req.timestamps || align_tok.is_some();
        let mut out = self.run_nemotron(tower, &req.pcm_16k, need_ctc)?;
        let n_spk = req
            .max_speakers
            .unwrap_or(4)
            .clamp(1, cfg.diar.num_speakers as usize);
        let tags: Vec<String> = (0..n_spk).map(|i| format!("<spk:{i}>")).collect();
        let mut instr = match req.prompt.as_deref() {
            Some(p) if !p.is_empty() => p.to_string(),
            _ => format!(
                "Transcribe this audio with punctuation and capitalization. Include all spoken \
                 words and verbal fillers. Write numbers in their standard written form. Put \
                 speaker tags {} on the transcription.",
                tags.join(" ")
            ),
        };
        if let Some(lang) = req.language.as_deref() {
            instr = format!("Language: {lang}. {instr}");
        }
        let prompt_str = format!(
            "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{instr} <|audio|><|im_end|>\n\
             <|im_start|>assistant\n<think></think>"
        );
        let frames = Frames {
            embeds: std::mem::take(&mut out.embeds),
            hidden: out.hidden,
            frames: out.frames,
        };
        let raw = decode(&prompt_str, frames)?;
        let cleaned = strip_control(&raw);

        let ns = cfg.diar.num_speakers as usize;
        let thr = cfg.proj.threshold;
        let hop_sec = HOP_LEN as f64 / SAMPLE_RATE as f64;
        let audio_dur = out.valid_mel as f64 * hop_sec;
        let diar = diarization_segments(
            &out.speaker_logits,
            out.valid_mel,
            ns,
            thr,
            hop_sec,
            audio_dur,
        );
        let turns = extract_speaker_turns(&cleaned);

        if let (Some(atok), Some(ctc_logits)) = (align_tok.as_ref(), out.ctc_logits.as_deref()) {
            let aligned = align_turns(atok, &turns, ctc_logits, &out, cfg, &diar, audio_dur);
            if !aligned.is_empty() {
                return Ok(build_diarization(
                    aligned,
                    req.duration,
                    req.language.clone(),
                    req.timestamps,
                ));
            }
        }
        // Fallback: return Sortformer speaker segments paired with text turns.
        let mut speakers = BTreeSet::new();
        let mut segments = Vec::with_capacity(diar.len());
        for d in &diar {
            let label = format!("SPEAKER_{:02}", d.speaker);
            speakers.insert(label.clone());
            segments.push(SpeakerSegment {
                speaker: label,
                start: d.start,
                end: d.end,
                text: None,
                words: None,
            });
        }
        let plain = turns
            .iter()
            .map(|(_, t)| t.as_str())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        Ok(Diarization {
            text: (!plain.is_empty()).then_some(plain),
            language: req.language.clone(),
            duration: req.duration,
            speakers: speakers.into_iter().collect(),
            segments,
        })
    }
}

fn strip_control(raw: &str) -> String {
    let mut s = raw.split("<|im_end|>").next().unwrap_or(raw);
    if let Some((_, after)) = s.rsplit_once("</think>") {
        s = after;
    }
    s.trim().to_string()
}

fn align_turns(
    atok: &Encode,
    turns: &[(Option<usize>, String)],
    ctc_logits: &[f32],
    out: &NemotronOut,
    cfg: &AudioConfig,
    diar: &[DiarSpan],
    audio_dur: f64,
) -> Vec<AlignedWord> {
    let up = cfg.ctc.upsample as usize;
    let vocab = cfg.ctc.vocab as usize;
    let blank_id = cfg.ctc.blank_id as u32;
    let sub = cfg.asr.subsampling as usize;
    let ns = cfg.diar.num_speakers as usize;
    let n_ctc = out.frames * up;
    if n_ctc == 0 || ctc_logits.len() < n_ctc * vocab {
        return Vec::new();
    }
    let frame_dur = audio_dur / n_ctc as f64;
    let mut by_tag: BTreeMap<Option<usize>, Vec<(String, Vec<u32>)>> = BTreeMap::new();
    for (tag, text) in turns {
        let key = if turns.len() == 1 && tag.is_none() {
            Some(0)
        } else {
            *tag
        };
        for word in text.replace('—', " ").split_whitespace() {
            let Ok(ids) = atok(&format!(" {word}")) else {
                continue;
            };
            if ids.is_empty() || ids.iter().any(|&id| id >= blank_id) {
                continue;
            }
            by_tag.entry(key).or_default().push((word.to_string(), ids));
        }
    }
    if by_tag.is_empty() {
        return Vec::new();
    }
    // Raw CTC logits match log-softmax for argmax and Viterbi.
    let scores = &ctc_logits[..n_ctc * vocab];
    let inv_sub = 1.0 / sub as f32;
    let mut enc_probs = vec![0.0f32; out.frames * ns];
    for f in 0..out.frames {
        for s in 0..ns {
            let mut sum = 0.0f32;
            for k in 0..sub {
                let lg = out.speaker_logits[(f * sub + k) * ns + s];
                sum += 1.0 / (1.0 + (-lg).exp());
            }
            enc_probs[f * ns + s] = sum * inv_sub;
        }
    }
    let spk_probs = resample_probs(&enc_probs, out.frames, n_ctc, ns);
    let tags: Vec<Option<usize>> = by_tag.keys().copied().collect();
    let streams: Vec<Vec<u32>> = tags
        .iter()
        .map(|k| {
            by_tag[k]
                .iter()
                .flat_map(|(_, ids)| ids.iter().copied())
                .collect()
        })
        .collect();
    let matched = match_speakers(
        scores,
        [n_ctc, vocab, ns],
        &streams,
        &spk_probs,
        cfg.proj.threshold,
        blank_id,
    );
    let mut all_words = Vec::new();
    for (ti, tag) in tags.iter().enumerate() {
        let Some(spk) = matched[ti] else {
            continue;
        };
        let p_col: Vec<f32> = (0..n_ctc).map(|f| spk_probs[f * ns + spk]).collect();
        let Some(spans) = ctc_forced_align(scores, n_ctc, vocab, &streams[ti], &p_col, blank_id)
        else {
            continue;
        };
        let mut cursor = 0usize;
        let mut words = Vec::new();
        for (w, ids) in &by_tag[tag] {
            let first = spans[cursor].0;
            let last = spans[cursor + ids.len() - 1].1;
            cursor += ids.len();
            let start = first as f64 * frame_dur;
            let end = (last as f64 * frame_dur).min(start + 1.0);
            words.push(AlignedWord {
                text: w.clone(),
                start,
                end,
                tag: *tag,
            });
        }
        let segs: Vec<(f64, f64)> = diar
            .iter()
            .filter(|d| d.speaker == spk)
            .map(|d| (d.start, d.end))
            .collect();
        refine_word_timestamps(&mut words, &segs, frame_dur, 12 * up);
        all_words.extend(words);
    }
    all_words.sort_by(|a, b| {
        a.start
            .total_cmp(&b.start)
            .then_with(|| a.end.total_cmp(&b.end))
    });
    all_words
}

fn build_diarization(
    words: Vec<AlignedWord>,
    duration: f64,
    language: Option<String>,
    include_words: bool,
) -> Diarization {
    let mut speakers = BTreeSet::new();
    let mut segments: Vec<SpeakerSegment> = Vec::new();
    let full_text = words
        .iter()
        .map(|w| w.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    for w in words {
        let label = match w.tag {
            Some(s) => format!("SPEAKER_{s:02}"),
            None => "SPEAKER_00".into(),
        };
        push_word(
            &mut segments,
            &label,
            w.text,
            [w.start, w.end],
            include_words,
        );
        speakers.insert(label);
    }
    Diarization {
        text: Some(full_text),
        language,
        duration,
        speakers: speakers.into_iter().collect(),
        segments,
    }
}

fn build_nemotron_prompt(prompt: Option<&str>, language: Option<&str>) -> String {
    let clean = |s: &str| s.replace("<|im_start|>", "").replace("<|im_end|>", "");
    let instr = match prompt.map(clean).filter(|s| !s.is_empty()) {
        Some(p) => p,
        None => {
            let lang = language.unwrap_or("as spoken");
            format!(
                "Audio transcription. Language: {lang}. Wording: verbatim, including fillers \
                 and repetitions. Formatting: punctuation and capitalization. Output: transcript only."
            )
        }
    };
    format!(
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{instr} <|audio|><|im_end|>\n\
         <|im_start|>assistant\n<think></think>"
    )
}

/// Registered Nemotron transcription audio codec.
struct NemotronTranscribe;

impl AudioCodec for NemotronTranscribe {
    fn kind(&self) -> &'static str {
        "nemotron_transcribe"
    }

    fn profile(&self) -> Profile {
        Profile {
            model: "nemotron_transcribe",
            diarizer: Some("nemotron_transcribe"),
            chunk_samples: None,
            max_tokens: None,
            placeholder: Some(0),
        }
    }

    fn language(&self, raw: &str) -> Option<&'static str> {
        language_name(raw)
    }

    fn prompt(&self, prompt: Option<&str>, language: Option<&str>) -> String {
        build_nemotron_prompt(prompt, language)
    }

    fn parse(&self, raw: &str, forced: Option<&str>) -> (Option<String>, String) {
        split_language(raw, forced, TEXT_MARK)
    }

    fn open(&self, source: &Source<'_>, host: &mut dyn Host) -> Result<Box<dyn Session>, Error> {
        let tok_path = Path::new("alignment_tokenizer").join("tokenizer.json");
        let align_tok = host.tokenizer(&tok_path)?;
        let off = [Offered::parse("config.json", source.json)?];
        let mut keys = Keys::new(&off);
        let cfg = AudioConfig::read(&mut keys, source.max_frames as u64);
        keys.finish().map_err(|e| e.to_string())?;
        let tensors = host.start(Plan {
            thread: "tessera-audio-nemotron",
            stages: STAGES,
            f32_operands: false,
            largest: None,
        })?;
        let find = |k: &str| tensors.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        let window = find("window").unwrap_or_else(default_hann_bf16);
        let fb = find("fb").unwrap_or_else(default_mel_fb_bf16);
        let raw_pre = find("diar_pre_proj").ok_or("missing diar pre_encode proj")?;
        let diar_h = cfg.diar.encoder.hidden as usize;
        let sub_in = (cfg.asr.subsampling * cfg.asr.mel_bins) as usize;
        let diar_pre = pack_pre_encode(&raw_pre, diar_h, sub_in);
        let silence = find("silence_embeds").unwrap_or_else(|| vec![0.0; diar_h]);
        let table = speaker_table(cfg.proj.num_speakers as usize, cfg.proj.hidden as usize);
        Ok(Box::new(NemotronPrep {
            state: Arc::new(NemotronState {
                cfg,
                silence,
                table,
            }),
            window,
            fb,
            diar_pre,
            align_tok,
        }))
    }
}

tessera_codec::audio_codec!("nemotron_transcribe" => NemotronTranscribe, NemotronPrep);
