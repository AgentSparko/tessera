//! HTTP handlers for `/v1/audio/speech` and `/v1/audio/voices`.

use crate::prompt::{
    self, CHUNK_BYTES, CHUNK_MAX_FRAMES, CHUNK_MAX_SPEAKERS, Drama3History, HISTORY_RECENT,
    ReferenceItem,
};
use crate::qwen3_tts;
use crate::voices::{self, VoiceRecord};
use crate::wav;
use serde_json::{Map, Value, json};
use std::path::Path;
use std::sync::{Arc, mpsc};
use tessera_http::{Body, Request, Response, decode_pct};
use tessera_tasks::api::{
    Model, Speech, SpeechInfo, SpeechParams, SpeechStep, TextSpeechReq, Tokens,
};
use tessera_tasks::vision::decode_base64;

const DEFAULT_TEMPERATURE: f32 = 0.7;
const DEFAULT_TOP_P: f32 = 0.7;
const DEFAULT_TOP_K: usize = 30;
const DEFAULT_REP_PENALTY: f32 = 1.0;

fn is_qwen3_tts(info: SpeechInfo) -> bool {
    info.model == "qwen3-tts"
}

fn fail(status: u16, message: impl Into<String>, param: Option<&str>) -> Response {
    let kind = match status {
        404 => "NotFoundError",
        405 => "MethodNotAllowedError",
        503 => "ServiceUnavailableError",
        500 => "InternalServerError",
        _ => "BadRequestError",
    };
    Response::json(
        status,
        &json!({"error": {
            "message": message.into(),
            "type": kind,
            "param": param,
            "code": status,
        }}),
    )
}

fn bad(message: impl Into<String>, param: &str) -> Response {
    fail(400, message, Some(param))
}

fn parse_body(bytes: &[u8]) -> Result<Map<String, Value>, Response> {
    serde_json::from_slice::<Map<String, Value>>(bytes).map_err(|e| fail(400, e.to_string(), None))
}

fn check_model(model: &Model, body: &Map<String, Value>) -> Result<(), Response> {
    if let Some(v) = body.get("model")
        && !v.is_null()
    {
        let asked = v
            .as_str()
            .ok_or_else(|| bad("`model` must be a string", "model"))?;
        if asked != model.info.name {
            return Err(fail(
                404,
                format!("The model `{asked}` does not exist."),
                Some("model"),
            ));
        }
    }
    Ok(())
}

fn require_speech<'a>(model: &'a Model, route: &str) -> Result<&'a Arc<dyn Speech>, Response> {
    model
        .speech
        .as_ref()
        .ok_or_else(|| fail(400, format!("this model does not support {route}"), None))
}

fn parse_codes(v: &Value, codebooks: usize, param: &'static str) -> Result<Vec<i32>, Response> {
    let arr = v
        .as_array()
        .ok_or_else(|| bad(format!("`{param}` must be an array of code ints"), param))?;
    if arr.is_empty() {
        return Err(bad(format!("`{param}` must not be empty"), param));
    }
    let codes = if arr[0].is_array() {
        if arr.len() != codebooks {
            return Err(bad(
                format!(
                    "`{param}` 2D codes must have {codebooks} codebook rows, got {}",
                    arr.len()
                ),
                param,
            ));
        }
        let mut rows_2d = Vec::with_capacity(codebooks);
        let mut n_frames: Option<usize> = None;
        for row in arr {
            let r = row
                .as_array()
                .ok_or_else(|| bad(format!("`{param}` rows must be arrays of ints"), param))?;
            if r.is_empty() {
                return Err(bad(
                    format!("`{param}` must contain at least 1 frame"),
                    param,
                ));
            }
            if let Some(prev) = n_frames
                && r.len() != prev
            {
                return Err(bad(
                    format!(
                        "`{param}` codebook rows have mismatched frame counts ({prev} vs {})",
                        r.len()
                    ),
                    param,
                ));
            }
            n_frames = Some(r.len());
            let mut vals = Vec::with_capacity(r.len());
            for x in r {
                let i = x
                    .as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or_else(|| bad(format!("`{param}` must contain integers"), param))?;
                vals.push(i);
            }
            rows_2d.push(vals);
        }
        let frames = n_frames.unwrap_or(0);
        let mut flat = Vec::with_capacity(frames * codebooks);
        for f in 0..frames {
            for row in &rows_2d {
                flat.push(row[f]);
            }
        }
        flat
    } else {
        let mut flat = Vec::with_capacity(arr.len());
        for x in arr {
            let i = x
                .as_i64()
                .and_then(|n| i32::try_from(n).ok())
                .ok_or_else(|| bad(format!("`{param}` must contain integers"), param))?;
            flat.push(i);
        }
        flat
    };
    prompt::check_codes(&codes, codebooks, param).map_err(|e| bad(e, param))?;
    Ok(codes)
}

fn encode_ref(
    speech: &dyn Speech,
    audio_b64: &str,
    param: &'static str,
) -> Result<(Vec<i32>, Option<Vec<f32>>), Response> {
    let trimmed = audio_b64.trim();
    if trimmed.is_empty() {
        return Err(bad(format!("`{param}` must not be empty"), param));
    }
    if trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("file://")
    {
        return Err(bad(
            "URL references are not supported; pass base64-encoded WAV bytes in `audio`",
            param,
        ));
    }
    let wav_bytes = decode_base64(trimmed)
        .map_err(|e| bad(format!("invalid base64 in `{param}`: {e}"), param))?;
    let info = speech.info();
    let pcm = wav::decode_wav_rate(&wav_bytes, info.sample_rate).map_err(|e| bad(e, param))?;
    let codes = speech
        .encode_audio(&pcm)
        .map_err(|e| fail(500, e.to_string(), None))?;
    prompt::check_codes(&codes, info.codebooks, "codes")
        .map_err(|e| fail(500, format!("engine returned invalid codes: {e}"), None))?;
    let speaker = speech
        .extract_speaker(&pcm)
        .map_err(|e| fail(500, e.to_string(), None))?;
    Ok((codes, speaker))
}

fn chunk_rows(
    tokens: &dyn Tokens,
    context: usize,
    info: SpeechInfo,
    chunk_text: &str,
    refs: &[ReferenceItem],
    history: &Drama3History,
    max_frames: usize,
) -> Result<(Vec<i32>, usize), Response> {
    let max_prompt = if context > 0 {
        context.saturating_sub(max_frames).min(info.max_prompt_rows)
    } else {
        info.max_prompt_rows
    };
    if max_prompt == 0 {
        return Err(bad(
            format!("`max_new_tokens` ({max_frames}) must be below max_model_len ({context})"),
            "max_new_tokens",
        ));
    }
    let mut last_err = String::new();
    for cand in history.candidates() {
        match prompt::build_rows(
            chunk_text,
            tokens,
            refs,
            &cand,
            info.codebooks,
            info.semantic_start as i32,
            max_prompt,
        ) {
            Ok(built) => return Ok(built),
            Err(e) => last_err = e,
        }
    }
    Err(bad(last_err, "input"))
}

fn parse_f32(
    body: &Map<String, Value>,
    key: &'static str,
    default: f32,
    check: impl Fn(f32) -> bool,
    msg: &'static str,
) -> Result<f32, Response> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .map(|x| x as f32)
            .filter(|&x| x.is_finite() && check(x))
            .ok_or_else(|| bad(msg, key)),
    }
}

enum PreparedMode {
    Drama3 {
        tokens: Arc<dyn Tokens>,
        context: usize,
        chunks: Vec<String>,
        refs: Vec<ReferenceItem>,
        history: Drama3History,
        params: SpeechParams,
        first_rows: (Vec<i32>, usize),
    },
    Text(TextSpeechReq),
}

struct Prepared {
    speech: Arc<dyn Speech>,
    info: SpeechInfo,
    as_wav: bool,
    stream: bool,
    mode: PreparedMode,
}

type ParsedRefs = (Vec<ReferenceItem>, Option<Vec<f32>>, Drama3History);

fn parse_refs(
    body: &Map<String, Value>,
    speech: &dyn Speech,
    voices_dir: &Path,
) -> Result<ParsedRefs, Response> {
    let info = speech.info();
    let codebooks = info.codebooks;
    let q3 = is_qwen3_tts(info);
    let mut refs = Vec::new();
    let mut speaker_embed: Option<Vec<f32>> = None;
    let voice = match body.get("voice") {
        None | Some(Value::Null) => "default",
        Some(Value::String(s)) => s.as_str(),
        _ => return Err(bad("`voice` must be a string", "voice")),
    };
    if voice != "default" {
        voices::validate_name(voice).map_err(|e| bad(e, "voice"))?;
        let rec = voices::load_voice(voices_dir, voice)
            .map_err(|e| fail(500, e, None))?
            .ok_or_else(|| {
                bad(
                    format!(
                        "unknown voice {voice:?}; use \"default\" or upload a voice via POST /v1/audio/voices"
                    ),
                    "voice",
                )
            })?;
        if speaker_embed.is_none() {
            speaker_embed = rec.speaker_embed;
        }
        refs.push(ReferenceItem {
            text: rec.text,
            codes: rec.codes,
        });
    }

    if let Some(v) = body.get("references")
        && !v.is_null()
    {
        let arr = v
            .as_array()
            .ok_or_else(|| bad("`references` must be a list of objects", "references"))?;
        for item in arr {
            let obj = item
                .as_object()
                .ok_or_else(|| bad("each reference must be an object", "references"))?;
            if obj.contains_key("audio_path") || obj.contains_key("url") {
                return Err(bad(
                    "URL and path references are not supported; provide base64 WAV in `audio`",
                    "references",
                ));
            }
            let text = match obj.get("text").and_then(Value::as_str) {
                Some(t) if !t.trim().is_empty() => {
                    prompt::validate_text(t, "reference").map_err(|e| bad(e, "references"))?;
                    t.to_string()
                }
                _ if q3 => String::new(),
                _ => return Err(bad("reference missing `text` string", "references")),
            };
            let audio = obj
                .get("audio")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("reference missing base64 WAV `audio`", "references"))?;
            let (codes, spk) = encode_ref(speech, audio, "references")?;
            if speaker_embed.is_none() {
                speaker_embed = spk;
            }
            refs.push(ReferenceItem { text, codes });
        }
    }

    if let Some(v) = body.get("vq_codes")
        && !v.is_null()
    {
        let arr = v
            .as_array()
            .ok_or_else(|| bad("`vq_codes` must be an array", "vq_codes"))?;
        if !arr.is_empty() && arr[0].is_object() {
            for item in arr {
                let obj = item
                    .as_object()
                    .ok_or_else(|| bad("each `vq_codes` item must be an object", "vq_codes"))?;
                let text = obj
                    .get("text")
                    .and_then(Value::as_str)
                    .ok_or_else(|| bad("`vq_codes` item missing `text`", "vq_codes"))?;
                prompt::validate_text(text, "vq_codes").map_err(|e| bad(e, "vq_codes"))?;
                let cval = obj
                    .get("codes")
                    .ok_or_else(|| bad("`vq_codes` item missing `codes`", "vq_codes"))?;
                let codes = parse_codes(cval, codebooks, "vq_codes")?;
                refs.push(ReferenceItem {
                    text: text.to_string(),
                    codes,
                });
            }
        } else {
            let text = body
                .get("reference_text")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    bad(
                        "raw `vq_codes` requires `reference_text` (or pass [{\"text\", \"codes\"}])",
                        "vq_codes",
                    )
                })?;
            prompt::validate_text(text, "reference_text").map_err(|e| bad(e, "reference_text"))?;
            let codes = parse_codes(v, codebooks, "vq_codes")?;
            refs.push(ReferenceItem {
                text: text.to_string(),
                codes,
            });
        }
    }

    let mut history = Drama3History::new(HISTORY_RECENT);
    if let Some(v) = body.get("previous_takes")
        && !v.is_null()
    {
        let arr = v
            .as_array()
            .ok_or_else(|| bad("`previous_takes` must be a list", "previous_takes"))?;
        for item in arr {
            let obj = item
                .as_object()
                .ok_or_else(|| bad("each previous take must be an object", "previous_takes"))?;
            if obj.contains_key("audio_path") || obj.contains_key("url") {
                return Err(bad(
                    "URL and path audio are not supported in `previous_takes`",
                    "previous_takes",
                ));
            }
            let text = obj
                .get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("previous take missing `text`", "previous_takes"))?;
            prompt::validate_text(text, "previous_takes").map_err(|e| bad(e, "previous_takes"))?;
            let codes = if let Some(cval) = obj.get("codes") {
                parse_codes(cval, codebooks, "previous_takes")?
            } else if let Some(ab64) = obj.get("audio").and_then(Value::as_str) {
                encode_ref(speech, ab64, "previous_takes")?.0
            } else {
                return Err(bad(
                    "previous take needs `codes` or base64 WAV `audio`",
                    "previous_takes",
                ));
            };
            history.push(text.to_string(), codes);
        }
    }
    Ok((refs, speaker_embed, history))
}

fn prepare_speech(model: &Model, bytes: &[u8], voices_dir: &Path) -> Result<Prepared, Response> {
    let body = parse_body(bytes)?;
    check_model(model, &body)?;
    let speech = require_speech(model, "/v1/audio/speech")?.clone();
    let info = speech.info();

    let input = body
        .get("input")
        .and_then(Value::as_str)
        .ok_or_else(|| bad("`input` must be a non-empty string", "input"))?;
    prompt::validate_text(input, "input").map_err(|e| bad(e, "input"))?;

    if let Some(v) = body.get("speed")
        && !v.is_null()
    {
        let spd = v
            .as_f64()
            .filter(|x| x.is_finite())
            .ok_or_else(|| bad("`speed` must be a number", "speed"))?;
        if (spd - 1.0).abs() > 1e-6 {
            return Err(bad("`speed` other than 1 is not supported", "speed"));
        }
    }

    let as_wav = match body.get("response_format") {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) if s == "pcm" => false,
        Some(Value::String(s)) if s == "wav" => true,
        _ => {
            return Err(bad(
                "`response_format` must be \"pcm\" or \"wav\"",
                "response_format",
            ));
        }
    };
    let stream = match body.get("stream") {
        None | Some(Value::Null) => !as_wav,
        Some(Value::Bool(b)) => *b && !as_wav,
        _ => return Err(bad("`stream` must be a boolean", "stream")),
    };

    let q3 = is_qwen3_tts(info);
    let temperature = parse_f32(
        &body,
        "temperature",
        if q3 {
            qwen3_tts::DEFAULT_TEMPERATURE
        } else {
            DEFAULT_TEMPERATURE
        },
        |x| x >= 0.0,
        "`temperature` must be a finite number >= 0",
    )?;
    let top_p = parse_f32(
        &body,
        "top_p",
        if q3 {
            qwen3_tts::DEFAULT_TOP_P
        } else {
            DEFAULT_TOP_P
        },
        |x| x > 0.0 && x <= 1.0,
        "`top_p` must be a finite number in (0, 1]",
    )?;
    let top_k = match body.get("top_k") {
        None | Some(Value::Null) if q3 => qwen3_tts::DEFAULT_TOP_K,
        None | Some(Value::Null) => DEFAULT_TOP_K,
        Some(v) => v
            .as_i64()
            .filter(|&k| k >= 0)
            .and_then(|k| usize::try_from(k).ok())
            .ok_or_else(|| bad("`top_k` must be an integer >= 0", "top_k"))?,
    };
    let repetition_penalty = parse_f32(
        &body,
        "repetition_penalty",
        if q3 {
            qwen3_tts::DEFAULT_REP_PENALTY
        } else {
            DEFAULT_REP_PENALTY
        },
        |x| x > 0.0,
        "`repetition_penalty` must be a finite number > 0",
    )?;
    let max_frames = match body.get("max_new_tokens") {
        None | Some(Value::Null) if q3 => {
            if model.info.context > 1 {
                qwen3_tts::DEFAULT_MAX_FRAMES.min(model.info.context - 1)
            } else {
                qwen3_tts::DEFAULT_MAX_FRAMES
            }
        }
        None | Some(Value::Null) => CHUNK_MAX_FRAMES,
        Some(v) => v
            .as_u64()
            .filter(|&n| n >= 1)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| bad("`max_new_tokens` must be an integer >= 1", "max_new_tokens"))?,
    };
    let seed = match body.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_i64()
                .ok_or_else(|| bad("`seed` must be an integer", "seed"))? as u64,
        ),
    };

    let (refs, speaker_embed, history) = parse_refs(&body, speech.as_ref(), voices_dir)?;
    if q3 {
        let params = SpeechParams {
            max_frames,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            seed,
            emit_pcm: true,
            emit_codes: false,
        };
        let req = qwen3_tts::parse_text_req(
            &body,
            input,
            model.info.context,
            params,
            &refs,
            speaker_embed,
        )
        .map_err(|(p, m)| bad(m, p))?;
        return Ok(Prepared {
            speech,
            info,
            as_wav,
            stream,
            mode: PreparedMode::Text(req),
        });
    }

    let chunks = prompt::split_text(input, CHUNK_BYTES, CHUNK_MAX_SPEAKERS);
    if chunks.is_empty() {
        return Err(bad("`input` must not be empty", "input"));
    }
    let need_codes = chunks.len() > 1;
    let params = SpeechParams {
        max_frames,
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        seed,
        emit_pcm: true,
        emit_codes: need_codes,
    };
    let tokens = speech.tokens().unwrap_or_else(|| model.tokens.clone());
    let first_rows = chunk_rows(
        tokens.as_ref(),
        model.info.context,
        info,
        &chunks[0],
        &refs,
        &history,
        max_frames,
    )?;
    Ok(Prepared {
        speech,
        info,
        as_wav,
        stream,
        mode: PreparedMode::Drama3 {
            tokens,
            context: model.info.context,
            chunks,
            refs,
            history,
            params,
            first_rows,
        },
    })
}

fn finish_audio(all_pcm: Vec<u8>, as_wav: bool, sample_rate: u32) -> Response {
    if as_wav {
        match wav::encode_wav(&all_pcm, sample_rate) {
            Ok(bytes) => Response {
                status: 200,
                body: Body::Full {
                    content_type: "audio/wav",
                    bytes,
                },
            },
            Err(e) => fail(500, e, None),
        }
    } else {
        Response {
            status: 200,
            body: Body::Full {
                content_type: "audio/pcm",
                bytes: all_pcm,
            },
        }
    }
}

fn run_buffered(p: Prepared) -> Response {
    let mut all_pcm = Vec::new();
    match p.mode {
        PreparedMode::Text(req) => {
            let (tx, rx) = mpsc::channel();
            if let Err(e) = p
                .speech
                .synthesize_text(req, Box::new(move |s| tx.send(s).is_ok()))
            {
                return fail(500, e.to_string(), None);
            }
            for step in rx {
                match step {
                    SpeechStep::Chunk(c) => all_pcm.extend_from_slice(&c.pcm),
                    SpeechStep::Done { .. } => break,
                    SpeechStep::Error { status, message } => return fail(status, message, None),
                }
            }
        }
        PreparedMode::Drama3 {
            tokens,
            context,
            chunks,
            refs,
            mut history,
            params,
            first_rows,
        } => {
            let mut next_rows = Some(first_rows);
            let codebooks = p.info.codebooks;
            let need_codes = params.emit_codes;
            for (idx, chunk_text) in chunks.iter().enumerate() {
                let (rows, num_rows) = match next_rows.take() {
                    Some(r) => r,
                    None => match chunk_rows(
                        tokens.as_ref(),
                        context,
                        p.info,
                        chunk_text,
                        &refs,
                        &history,
                        params.max_frames,
                    ) {
                        Ok(r) => r,
                        Err(resp) => return resp,
                    },
                };
                let (tx, rx) = mpsc::channel();
                let res = p.speech.synthesize(
                    rows,
                    num_rows,
                    params,
                    Box::new(move |s| tx.send(s).is_ok()),
                );
                if let Err(e) = res {
                    return fail(500, e.to_string(), None);
                }
                let mut codes = Vec::new();
                for step in rx {
                    match step {
                        SpeechStep::Chunk(c) => {
                            all_pcm.extend_from_slice(&c.pcm);
                            if need_codes {
                                if c.frames > 0 && c.codes.len() != c.frames * codebooks {
                                    return fail(500, "audio chunk codes length mismatch", None);
                                }
                                codes.extend_from_slice(&c.codes);
                            }
                        }
                        SpeechStep::Done { .. } => break,
                        SpeechStep::Error { status, message } => {
                            return fail(status, message, None);
                        }
                    }
                }
                if need_codes && !codes.is_empty() && idx + 1 < chunks.len() {
                    history.push(chunk_text.clone(), codes);
                }
            }
        }
    }
    finish_audio(all_pcm, p.as_wav, p.info.sample_rate)
}

fn run_streamed(p: Prepared) -> Response {
    let (init_tx, init_rx) = mpsc::channel::<Result<(), Response>>();
    let (pcm_tx, pcm_rx) = mpsc::channel::<Vec<u8>>();
    let spawned = std::thread::Builder::new()
        .name("speech-stream".into())
        .spawn(move || {
            let mut init = Some(init_tx);
            match p.mode {
                PreparedMode::Text(req) => {
                    let (tx, rx) = mpsc::channel();
                    if let Err(e) = p
                        .speech
                        .synthesize_text(req, Box::new(move |s| tx.send(s).is_ok()))
                    {
                        if let Some(itx) = init.take() {
                            let _ = itx.send(Err(fail(500, e.to_string(), None)));
                        }
                        return;
                    }
                    for step in rx {
                        match step {
                            SpeechStep::Chunk(c) if !c.pcm.is_empty() => {
                                if pcm_tx.send(c.pcm).is_err() {
                                    return;
                                }
                                if let Some(itx) = init.take() {
                                    let _ = itx.send(Ok(()));
                                }
                            }
                            SpeechStep::Chunk(_) => {}
                            SpeechStep::Done { .. } => break,
                            SpeechStep::Error { status, message } => {
                                if let Some(itx) = init.take() {
                                    let _ = itx.send(Err(fail(status, message, None)));
                                }
                                return;
                            }
                        }
                    }
                }
                PreparedMode::Drama3 {
                    tokens,
                    context,
                    chunks,
                    refs,
                    mut history,
                    params,
                    first_rows,
                } => {
                    let mut next_rows = Some(first_rows);
                    let codebooks = p.info.codebooks;
                    let need_codes = params.emit_codes;
                    for (idx, chunk_text) in chunks.iter().enumerate() {
                        let (rows, num_rows) = match next_rows.take() {
                            Some(r) => r,
                            None => match chunk_rows(
                                tokens.as_ref(),
                                context,
                                p.info,
                                chunk_text,
                                &refs,
                                &history,
                                params.max_frames,
                            ) {
                                Ok(r) => r,
                                Err(resp) => {
                                    if let Some(tx) = init.take() {
                                        let _ = tx.send(Err(resp));
                                    }
                                    return;
                                }
                            },
                        };
                        let (tx, rx) = mpsc::channel();
                        let res = p.speech.synthesize(
                            rows,
                            num_rows,
                            params,
                            Box::new(move |s| tx.send(s).is_ok()),
                        );
                        if let Err(e) = res {
                            if let Some(itx) = init.take() {
                                let _ = itx.send(Err(fail(500, e.to_string(), None)));
                            }
                            return;
                        }
                        let mut codes = Vec::new();
                        for step in rx {
                            match step {
                                SpeechStep::Chunk(c) => {
                                    if need_codes {
                                        if c.frames > 0 && c.codes.len() != c.frames * codebooks {
                                            if let Some(itx) = init.take() {
                                                let _ = itx.send(Err(fail(
                                                    500,
                                                    "audio chunk codes length mismatch",
                                                    None,
                                                )));
                                            }
                                            return;
                                        }
                                        codes.extend_from_slice(&c.codes);
                                    }
                                    if !c.pcm.is_empty() {
                                        if pcm_tx.send(c.pcm).is_err() {
                                            return;
                                        }
                                        if let Some(itx) = init.take() {
                                            let _ = itx.send(Ok(()));
                                        }
                                    }
                                }
                                SpeechStep::Done { .. } => break,
                                SpeechStep::Error { status, message } => {
                                    if let Some(itx) = init.take() {
                                        let _ = itx.send(Err(fail(status, message, None)));
                                    }
                                    return;
                                }
                            }
                        }
                        if need_codes && !codes.is_empty() && idx + 1 < chunks.len() {
                            history.push(chunk_text.clone(), codes);
                        }
                    }
                }
            }
            if let Some(itx) = init.take() {
                let _ = itx.send(Ok(()));
            }
        });
    if let Err(e) = spawned {
        return fail(500, format!("spawn speech stream: {e}"), None);
    }
    match init_rx.recv() {
        Ok(Ok(())) | Err(_) => Response {
            status: 200,
            body: Body::Stream {
                content_type: "audio/pcm",
                chunks: pcm_rx,
            },
        },
        Ok(Err(resp)) => resp,
    }
}

fn handle_speech(model: &Model, bytes: &[u8], voices_dir: &Path) -> Response {
    match prepare_speech(model, bytes, voices_dir) {
        Ok(p) if p.stream => run_streamed(p),
        Ok(p) => run_buffered(p),
        Err(resp) => resp,
    }
}

fn voices_create(model: &Model, bytes: &[u8], voices_dir: &Path) -> Response {
    let built = (|| -> Result<Value, Response> {
        let body = parse_body(bytes)?;
        let speech = require_speech(model, "/v1/audio/voices")?;
        if body.contains_key("audio_path") || body.contains_key("url") {
            return Err(bad(
                "URL and path audio are not supported; pass base64 WAV in `audio`",
                "audio",
            ));
        }
        let name = body
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| bad("`name` must be a non-empty string", "name"))?;
        voices::validate_name(name).map_err(|e| bad(e, "name"))?;
        let info = speech.info();
        let text = match body.get("text").and_then(Value::as_str) {
            Some(t) if !t.trim().is_empty() => {
                prompt::validate_text(t, "text").map_err(|e| bad(e, "text"))?;
                t.to_string()
            }
            _ if is_qwen3_tts(info) => String::new(),
            _ => return Err(bad("`text` must be a non-empty string", "text")),
        };
        let audio = body
            .get("audio")
            .and_then(Value::as_str)
            .ok_or_else(|| bad("`audio` must be base64-encoded WAV data", "audio"))?;
        let (codes, speaker_embed) = encode_ref(speech.as_ref(), audio, "audio")?;
        let frames = codes.len() / info.codebooks.max(1);
        let rec = VoiceRecord {
            name: name.to_string(),
            text,
            codes,
            frames,
            sample_rate: info.sample_rate,
            speaker_embed,
        };
        voices::save_voice(voices_dir, &rec).map_err(|e| fail(500, e, None))?;
        Ok(json!({
            "name": rec.name,
            "text": rec.text,
            "frames": rec.frames,
            "sample_rate": rec.sample_rate,
        }))
    })();
    match built {
        Ok(v) => Response::json(200, &v),
        Err(resp) => resp,
    }
}

fn voices_list(model: &Model, voices_dir: &Path) -> Response {
    let built = (|| -> Result<Value, Response> {
        let _ = require_speech(model, "/v1/audio/voices")?;
        let list = voices::list_voices(voices_dir).map_err(|e| fail(500, e, None))?;
        let mut items = Vec::with_capacity(list.len());
        for v in list {
            items.push(json!({
                "name": v.name,
                "text": v.text,
                "frames": v.frames,
                "sample_rate": v.sample_rate,
            }));
        }
        Ok(json!({"object": "list", "voices": items}))
    })();
    match built {
        Ok(v) => Response::json(200, &v),
        Err(resp) => resp,
    }
}

fn voices_delete(model: &Model, raw_name: &str, voices_dir: &Path) -> Response {
    let built = (|| -> Result<Value, Response> {
        let _ = require_speech(model, "/v1/audio/voices")?;
        let name = decode_pct(raw_name);
        voices::validate_name(&name).map_err(|e| bad(e, "name"))?;
        let existed = voices::delete_voice(voices_dir, &name).map_err(|e| fail(500, e, None))?;
        if !existed {
            return Err(fail(404, format!("voice {name:?} not found"), Some("name")));
        }
        Ok(json!({"name": name, "deleted": true}))
    })();
    match built {
        Ok(v) => Response::json(200, &v),
        Err(resp) => resp,
    }
}

/// Dispatches `/v1/audio/speech` and `/v1/audio/voices` with `voices_dir`.
pub(crate) fn route_with(model: &Model, req: &Request, voices_dir: &Path) -> Response {
    match (req.method.as_str(), req.path.as_str()) {
        ("POST", "/v1/audio/speech") => handle_speech(model, &req.body, voices_dir),
        ("POST", "/v1/audio/voices") => voices_create(model, &req.body, voices_dir),
        ("GET", "/v1/audio/voices") => voices_list(model, voices_dir),
        ("DELETE", p) if p.starts_with("/v1/audio/voices/") => {
            voices_delete(model, &p["/v1/audio/voices/".len()..], voices_dir)
        }
        (_, "/v1/audio/speech" | "/v1/audio/voices") => fail(405, "method not allowed", None),
        (_, p) if p.starts_with("/v1/audio/voices/") => fail(405, "method not allowed", None),
        _ => fail(404, "no such route", None),
    }
}

/// Dispatches `/v1/audio/speech` and `/v1/audio/voices` using default voices dir.
pub fn route(model: &Model, req: &Request) -> Response {
    route_with(model, req, &voices::default_dir())
}
