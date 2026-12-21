//! Qwen3-ASR log-mel features, encoder input packing and prompts.

#[cfg(test)]
mod qwen3_asr_test;

use std::f64::consts::PI;
use std::sync::OnceLock;
use tessera_codec::Error;
use tessera_codec::audio::{
    AudioCodec, Frames, Host, Plan, Profile, Session, Source, Tower, language_name, run_job,
    split_language,
};
use tessera_mem::Tensor;
use tessera_models_encoders::nemotron_transcribe::dsp::{hz_to_mel, mel_to_hz};

const SAMPLE_RATE: u32 = 16_000;
const MAX_CHUNK_SECS: usize = 30;
const MAX_NEW_TOKENS: usize = 1024;
const TEXT_MARK: &str = "<asr_text>";

const N_FFT: usize = 400;
const HOP_LEN: usize = 160;
const N_BINS: usize = N_FFT / 2 + 1;
const N_MELS: usize = 128;

struct MelTables {
    window: [f64; N_FFT],
    filters: Vec<f64>,
    ranges: [(usize, usize); N_MELS],
    dft_cos: Vec<f64>,
    dft_sin: Vec<f64>,
}

fn build_tables() -> MelTables {
    let mut window = [0.0f64; N_FFT];
    for (n, w) in window.iter_mut().enumerate() {
        *w = 0.5 * (1.0 - (2.0 * PI * n as f64 / N_FFT as f64).cos());
    }
    let mel_min = hz_to_mel(0.0);
    let mel_max = hz_to_mel(8000.0);
    let mut mel_hz = [0.0f64; N_MELS + 2];
    for (i, h) in mel_hz.iter_mut().enumerate() {
        let m = mel_min + (mel_max - mel_min) * (i as f64) / ((N_MELS + 1) as f64);
        *h = mel_to_hz(m);
    }
    let mut filters = vec![0.0f64; N_MELS * N_BINS];
    let mut ranges = [(0usize, 0usize); N_MELS];
    for m in 0..N_MELS {
        let f_left = mel_hz[m];
        let f_center = mel_hz[m + 1];
        let f_right = mel_hz[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        for k in 0..N_BINS {
            let f = (k as f64) * (16_000.0 / N_FFT as f64);
            let lower = (f - f_left) / (f_center - f_left);
            let upper = (f_right - f) / (f_right - f_center);
            filters[m * N_BINS + k] = lower.min(upper).max(0.0) * enorm;
        }
        let row = &filters[m * N_BINS..(m + 1) * N_BINS];
        let lo = row.iter().position(|&v| v > 0.0).unwrap_or(0);
        let hi = row.iter().rposition(|&v| v > 0.0).map_or(lo, |p| p + 1);
        ranges[m] = (lo, hi);
    }
    let mut dft_cos = vec![0.0f64; N_BINS * N_FFT];
    let mut dft_sin = vec![0.0f64; N_BINS * N_FFT];
    for k in 0..N_BINS {
        let base = -2.0 * PI * (k as f64) / (N_FFT as f64);
        for n in 0..N_FFT {
            let a = base * (n as f64);
            dft_cos[k * N_FFT + n] = a.cos();
            dft_sin[k * N_FFT + n] = a.sin();
        }
    }
    MelTables {
        window,
        filters,
        ranges,
        dft_cos,
        dft_sin,
    }
}

fn tables() -> &'static MelTables {
    static TABLES: OnceLock<MelTables> = OnceLock::new();
    TABLES.get_or_init(build_tables)
}

fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let mut m = idx.rem_euclid(period);
    if m >= len as isize {
        m = period - m;
    }
    m as usize
}

/// Computes Whisper log-mel features shaped `[N_MELS, n_frames]`.
pub(crate) fn log_mel(samples: &[f32]) -> (Vec<f32>, usize) {
    let t = tables();
    let n_frames = samples.len() / HOP_LEN;
    if n_frames == 0 {
        return (Vec::new(), 0);
    }
    let pad = N_FFT / 2;
    let mut out = vec![0.0f32; N_MELS * n_frames];
    let mut max_val = f64::NEG_INFINITY;
    let mut raw = vec![0.0f64; N_MELS * n_frames];
    let mut frame = [0.0f64; N_FFT];
    let mut power = [0.0f64; N_BINS];

    for f in 0..n_frames {
        let center = (f * HOP_LEN) as isize;
        for (i, slot) in frame.iter_mut().enumerate() {
            let idx = reflect_index(center + i as isize - pad as isize, samples.len());
            *slot = samples[idx] as f64 * t.window[i];
        }
        for (k, p_out) in power.iter_mut().enumerate() {
            let c_row = &t.dft_cos[k * N_FFT..(k + 1) * N_FFT];
            let s_row = &t.dft_sin[k * N_FFT..(k + 1) * N_FFT];
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for n in 0..N_FFT {
                let x = frame[n];
                re += x * c_row[n];
                im += x * s_row[n];
            }
            *p_out = re * re + im * im;
        }
        for (m, &(lo, hi)) in t.ranges.iter().enumerate() {
            let row = &t.filters[m * N_BINS..(m + 1) * N_BINS];
            let mut sum = 0.0f64;
            for k in lo..hi {
                sum += power[k] * row[k];
            }
            let log_v = sum.max(1e-10).log10();
            if log_v > max_val {
                max_val = log_v;
            }
            raw[m * n_frames + f] = log_v;
        }
    }
    let floor = max_val - 8.0;
    for (dst, &v) in out.iter_mut().zip(&raw) {
        *dst = ((v.max(floor) + 4.0) / 4.0) as f32;
    }
    (out, n_frames)
}

fn step_len(len: usize) -> usize {
    (len.saturating_sub(1)) / 2 + 1
}

/// Output length along one axis after three stride-2 convolutions.
pub(crate) fn cnn_len(len: usize) -> usize {
    step_len(step_len(step_len(len)))
}

/// Packed Qwen3-ASR audio tower input arrays.
pub(crate) struct PackedAudio {
    pub real_frames: usize,
    pub frames: usize,
    pub in_pix: usize,
    pub p1: usize,
    pub p2: usize,
    pub f3: usize,
    pub d_model: usize,
    pub mel_buf: Vec<f32>,
    pub c1_ids: Vec<u32>,
    pub c2_ids: Vec<u32>,
    pub c2_mask: Vec<f32>,
    pub c3_ids: Vec<u32>,
    pub c3_mask: Vec<f32>,
    pub pos_embed: Vec<f32>,
    pub bounds: Vec<u32>,
}

impl PackedAudio {
    pub(crate) fn into_tensors(self) -> Vec<Tensor> {
        vec![
            Tensor::f32(vec![self.in_pix, 1], self.mel_buf),
            Tensor::u32(vec![self.p1, 9], self.c1_ids),
            Tensor::u32(vec![self.p2, 9], self.c2_ids),
            Tensor::f32(vec![self.p2, 9, 1], self.c2_mask),
            Tensor::u32(vec![self.frames, self.f3, 9], self.c3_ids),
            Tensor::f32(vec![self.frames, self.f3, 9, 1], self.c3_mask),
            Tensor::f32(vec![self.frames, self.d_model], self.pos_embed),
            Tensor::u32(vec![self.frames, 2], self.bounds),
        ]
    }
}

fn sinusoids(length: usize, channels: usize) -> Vec<f32> {
    let half = channels / 2;
    let log_inc = (10_000.0f64).ln() / (half - 1) as f64;
    let inv: Vec<f64> = (0..half).map(|i| (-log_inc * i as f64).exp()).collect();
    let mut out = vec![0.0f32; length * channels];
    for pos in 0..length {
        for i in 0..half {
            let angle = (pos as f64) * inv[i];
            out[pos * channels + i] = angle.sin() as f32;
            out[pos * channels + half + i] = angle.cos() as f32;
        }
    }
    out
}

/// Encoder inputs for the longest chunk of a clip.
pub(crate) fn longest_chunk(
    n_window: usize,
    n_window_infer: usize,
    d_model: usize,
    max_frames: usize,
) -> Vec<Tensor> {
    let pcm = vec![0.0; SAMPLE_RATE as usize * MAX_CHUNK_SECS];
    let (mel, frames) = log_mel(&pcm);
    pack_audio(&mel, frames, n_window, n_window_infer, d_model, max_frames)
        .expect("valid longest chunk")
        .into_tensors()
}

fn audio_real_frames(mel_frames: usize, chunk_t: usize) -> Result<usize, Error> {
    if chunk_t == 0 {
        return Err("audio window must be positive".into());
    }
    let full = mel_frames / chunk_t;
    let tail = mel_frames % chunk_t;
    let mut frames = full
        .checked_mul(cnn_len(chunk_t))
        .ok_or("audio frame count overflow")?;
    if tail != 0 {
        frames = frames
            .checked_add(cnn_len(tail))
            .ok_or("audio frame count overflow")?;
    }
    Ok(frames)
}

/// Packs `[N_MELS, mel_frames]` into Qwen3-ASR audio encoder inputs.
pub(crate) fn pack_audio(
    mel: &[f32],
    mel_frames: usize,
    n_window: usize,
    n_window_infer: usize,
    d_model: usize,
    max_frames: usize,
) -> Result<PackedAudio, Error> {
    let chunk_t = n_window.checked_mul(2).ok_or("audio window overflow")?;
    let real_frames = audio_real_frames(mel_frames, chunk_t)?;
    if real_frames > max_frames {
        return Err(format!("audio needs {real_frames} frames (max {max_frames})").into());
    }
    let real_chunks = mel_frames.div_ceil(chunk_t);
    let mut chunk_lens = Vec::with_capacity(real_chunks);
    for c in 0..real_chunks {
        let start = c * chunk_t;
        chunk_lens.push((mel_frames - start).min(chunk_t));
    }
    let max_t = chunk_lens.iter().copied().max().unwrap_or(0);
    let (f0, t0) = (N_MELS, max_t);
    let (f1, t1) = (step_len(f0), step_len(t0));
    let (f2, t2) = (step_len(f1), step_len(t1));
    let (f3, t3) = (step_len(f2), step_len(t2));
    // Bucket multi-chunk clips to avoid per-length JIT stalls.
    let n_chunks = if real_chunks > 1 {
        let max_chunks = (max_frames / t3.max(1)).max(real_chunks);
        let b = real_chunks.next_power_of_two().min(max_chunks);
        b.max(real_chunks)
    } else {
        real_chunks
    };

    let in_pix = 1 + n_chunks * f0 * t0;
    let mut mel_buf = vec![0.0f32; in_pix];
    for (c, &clen) in chunk_lens.iter().enumerate() {
        let src_off = c * chunk_t;
        for f in 0..f0 {
            for t in 0..clen {
                mel_buf[1 + (c * f0 + f) * t0 + t] = mel[f * mel_frames + src_off + t];
            }
        }
    }

    let p1 = n_chunks * f1 * t1;
    let mut c1_ids = Vec::with_capacity(p1 * 9);
    for c in 0..n_chunks {
        let base = 1 + c * f0 * t0;
        for of in 0..f1 {
            for ot in 0..t1 {
                for df in -1isize..=1 {
                    for dt in -1isize..=1 {
                        let inf = (of * 2) as isize + df;
                        let int = (ot * 2) as isize + dt;
                        let id = if inf >= 0 && inf < f0 as isize && int >= 0 && int < t0 as isize {
                            (base + (inf as usize) * t0 + (int as usize)) as u32
                        } else {
                            0
                        };
                        c1_ids.push(id);
                    }
                }
            }
        }
    }

    let p2 = n_chunks * f2 * t2;
    let mut c2_ids = Vec::with_capacity(p2 * 9);
    let mut c2_mask = Vec::with_capacity(p2 * 9);
    for c in 0..n_chunks {
        let base = c * f1 * t1;
        for of in 0..f2 {
            for ot in 0..t2 {
                for df in -1isize..=1 {
                    for dt in -1isize..=1 {
                        let inf = (of * 2) as isize + df;
                        let int = (ot * 2) as isize + dt;
                        if inf >= 0 && inf < f1 as isize && int >= 0 && int < t1 as isize {
                            c2_ids.push((base + (inf as usize) * t1 + (int as usize)) as u32);
                            c2_mask.push(1.0f32);
                        } else {
                            c2_ids.push(0);
                            c2_mask.push(0.0f32);
                        }
                    }
                }
            }
        }
    }

    let valid_t: Vec<usize> = chunk_lens.iter().map(|&l| cnn_len(l)).collect();
    let total_frames = if real_chunks > 1 {
        (n_chunks * t3).min(max_frames).max(real_frames)
    } else {
        real_frames
    };
    let mut c3_ids = Vec::with_capacity(total_frames * f3 * 9);
    let mut c3_mask = Vec::with_capacity(total_frames * f3 * 9);
    let sin_tab = sinusoids(t3, d_model);
    let mut pos_embed = Vec::with_capacity(total_frames * d_model);
    for (c, &vt) in valid_t.iter().enumerate() {
        let base = c * f2 * t2;
        for ot in 0..vt {
            pos_embed.extend_from_slice(&sin_tab[ot * d_model..(ot + 1) * d_model]);
            for of in 0..f3 {
                for df in -1isize..=1 {
                    for dt in -1isize..=1 {
                        let inf = (of * 2) as isize + df;
                        let int = (ot * 2) as isize + dt;
                        if inf >= 0 && inf < f2 as isize && int >= 0 && int < t2 as isize {
                            c3_ids.push((base + (inf as usize) * t2 + (int as usize)) as u32);
                            c3_mask.push(1.0f32);
                        } else {
                            c3_ids.push(0);
                            c3_mask.push(0.0f32);
                        }
                    }
                }
            }
        }
    }
    let pad_frames = total_frames - real_frames;
    c3_ids.resize(c3_ids.len() + pad_frames * f3 * 9, 0);
    c3_mask.resize(c3_mask.len() + pad_frames * f3 * 9, 0.0f32);
    pos_embed.resize(pos_embed.len() + pad_frames * d_model, 0.0f32);

    let window = t3 * (n_window_infer / chunk_t).max(1);
    let mut bounds = Vec::with_capacity(total_frames * 2);
    let mut start = 0usize;
    while start < real_frames {
        let end = (start + window).min(real_frames);
        for _ in start..end {
            bounds.push(start as u32);
            bounds.push(end as u32);
        }
        start = end;
    }
    for _ in real_frames..total_frames {
        bounds.push(real_frames as u32);
        bounds.push(total_frames as u32);
    }

    Ok(PackedAudio {
        real_frames,
        frames: total_frames,
        in_pix,
        p1,
        p2,
        f3,
        d_model,
        mel_buf,
        c1_ids,
        c2_ids,
        c2_mask,
        c3_ids,
        c3_mask,
        pos_embed,
        bounds,
    })
}

fn build_asr_prompt(prompt: Option<&str>, language: Option<&str>) -> String {
    let sys = prompt
        .map(|p| p.replace("<|im_start|>", "").replace("<|im_end|>", ""))
        .unwrap_or_default();
    let mut out = format!(
        "<|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
    );
    if let Some(lang) = language {
        out.push_str("language ");
        out.push_str(lang);
        out.push_str(TEXT_MARK);
    }
    out
}

/// Registered Qwen3-ASR audio codec.
struct Qwen3Asr;

/// Window sizes of one loaded Qwen3-ASR encoder.
struct Windows {
    d_model: usize,
    n_window: usize,
    n_window_infer: usize,
    max_frames: usize,
}

impl Session for Windows {
    fn encode(&self, tower: &dyn Tower, pcm_16k: &[f32]) -> Result<Frames, Error> {
        let (mel, mel_frames) = log_mel(pcm_16k);
        if mel_frames == 0 {
            return Err("audio clip is too short".into());
        }
        let packed = pack_audio(
            &mel,
            mel_frames,
            self.n_window,
            self.n_window_infer,
            self.d_model,
            self.max_frames,
        )?;
        let (real_frames, frames) = (packed.real_frames, packed.frames);
        let mut floats = run_job(tower, move |stages| stages.run(0, &packed.into_tensors()))?;
        let hidden = floats.len() / frames.max(1);
        floats.truncate(real_frames * hidden);
        Ok(Frames {
            embeds: floats,
            hidden,
            frames: real_frames,
        })
    }
}

impl AudioCodec for Qwen3Asr {
    fn kind(&self) -> &'static str {
        "qwen3_asr"
    }

    fn profile(&self) -> Profile {
        Profile {
            model: "qwen3_asr",
            diarizer: None,
            chunk_samples: Some(SAMPLE_RATE as usize * MAX_CHUNK_SECS),
            max_tokens: Some(MAX_NEW_TOKENS),
            placeholder: None,
        }
    }

    fn language(&self, raw: &str) -> Option<&'static str> {
        language_name(raw)
    }

    fn prompt(&self, prompt: Option<&str>, language: Option<&str>) -> String {
        build_asr_prompt(prompt, language)
    }

    fn parse(&self, raw: &str, forced: Option<&str>) -> (Option<String>, String) {
        split_language(raw, forced, TEXT_MARK)
    }

    fn open(&self, source: &Source<'_>, host: &mut dyn Host) -> Result<Box<dyn Session>, Error> {
        let (d_model, n_window, n_window_infer, max_frames) = (
            source.d_model,
            source.n_window,
            source.n_window_infer,
            source.max_frames,
        );
        let longest = move || longest_chunk(n_window, n_window_infer, d_model, max_frames);
        host.start(Plan {
            thread: "tessera-audio",
            stages: &["audio encoder"],
            f32_operands: true,
            largest: Some((0, Box::new(longest))),
        })?;
        Ok(Box::new(Windows {
            d_model,
            n_window,
            n_window_infer,
            max_frames,
        }))
    }
}

tessera_codec::audio_codec!("qwen3_asr" => Qwen3Asr, Windows);
