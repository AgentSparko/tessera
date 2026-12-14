//! Streaming audio decoding and resampling into 16 kHz mono PCM.

use std::f64::consts::PI;
use tessera_http::base64_decode;

pub(crate) const TARGET_RATE: u32 = 16_000;

/// Supported wire audio encodings for Realtime input buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AudioFormat {
    Pcm16 { sample_rate: u32 },
    G711Ulaw,
    G711Alaw,
}

impl Default for AudioFormat {
    fn default() -> Self {
        Self::Pcm16 {
            sample_rate: 24_000,
        }
    }
}

impl AudioFormat {
    pub fn sample_rate(self) -> u32 {
        match self {
            Self::Pcm16 { sample_rate } => sample_rate,
            Self::G711Ulaw | Self::G711Alaw => 8_000,
        }
    }

    pub fn beta_name(self) -> &'static str {
        match self {
            Self::Pcm16 { .. } => "pcm16",
            Self::G711Ulaw => "g711_ulaw",
            Self::G711Alaw => "g711_alaw",
        }
    }

    pub fn mime_type(self) -> &'static str {
        match self {
            Self::Pcm16 { .. } => "audio/pcm",
            Self::G711Ulaw => "audio/pcmu",
            Self::G711Alaw => "audio/pcma",
        }
    }

    /// Parses a beta format string such as `pcm16` or `g711_ulaw`.
    pub fn parse_str(raw: &str) -> Result<Self, &'static str> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pcm16" | "audio/pcm" => Ok(Self::Pcm16 {
                sample_rate: 24_000,
            }),
            "pcm16_16k" => Ok(Self::Pcm16 {
                sample_rate: 16_000,
            }),
            "g711_ulaw" | "audio/pcmu" => Ok(Self::G711Ulaw),
            "g711_alaw" | "audio/pcma" => Ok(Self::G711Alaw),
            _ => Err("unsupported input audio format"),
        }
    }

    /// Parses a GA format object `{ type, rate }`.
    pub fn parse_mime(kind: &str, rate: Option<u32>) -> Result<Self, &'static str> {
        match kind.trim().to_ascii_lowercase().as_str() {
            "audio/pcm" | "pcm16" => {
                let sample_rate = rate.unwrap_or(24_000);
                if !(8_000..=48_000).contains(&sample_rate) {
                    return Err("input audio rate must be in 8000..=48000");
                }
                Ok(Self::Pcm16 { sample_rate })
            }
            "audio/pcmu" | "g711_ulaw" => Ok(Self::G711Ulaw),
            "audio/pcma" | "g711_alaw" => Ok(Self::G711Alaw),
            _ => Err("unsupported input audio format"),
        }
    }
}

/// Decodes one ITU-T G.711 mu-law byte into normalized f32.
fn ulaw_sample(byte: u8) -> f32 {
    let u = !byte;
    let sign = u & 0x80;
    let exp = (u >> 4) & 0x07;
    let mant = i32::from(u & 0x0F);
    let mut mag = ((mant << 3) + 0x84) << exp;
    mag -= 0x84;
    let pcm = if sign != 0 { -mag } else { mag };
    pcm as f32 / 32768.0
}

/// Decodes one ITU-T G.711 A-law byte into normalized f32.
fn alaw_sample(byte: u8) -> f32 {
    let a = byte ^ 0x55;
    let sign = a & 0x80;
    let exp = (a >> 4) & 0x07;
    let mant = i32::from(a & 0x0F);
    let mag = if exp == 0 {
        (mant << 4) + 8
    } else {
        ((mant << 4) + 0x108) << (exp - 1)
    };
    let pcm = if sign != 0 { mag } else { -mag };
    pcm as f32 / 32768.0
}

/// Stateful streaming decoder and windowed-sinc resampler to 16 kHz mono.
pub(crate) struct AudioIn {
    format: AudioFormat,
    resampler: Resampler,
}

impl AudioIn {
    pub fn new(format: AudioFormat) -> Self {
        Self {
            format,
            resampler: Resampler::new(format.sample_rate(), TARGET_RATE),
        }
    }

    pub fn set_format(&mut self, format: AudioFormat) {
        if self.format != format {
            self.format = format;
            self.resampler = Resampler::new(format.sample_rate(), TARGET_RATE);
        }
    }

    pub fn reset(&mut self) {
        self.resampler.reset();
    }

    /// Decodes base64 wire audio and resamples into 16 kHz mono.
    pub fn decode_b64(&mut self, encoded: &str) -> Result<Vec<f32>, &'static str> {
        let raw = base64_decode(encoded)?;
        self.decode_bytes(&raw)
    }

    /// Decodes raw wire bytes and resamples into 16 kHz mono.
    pub fn decode_bytes(&mut self, raw: &[u8]) -> Result<Vec<f32>, &'static str> {
        if raw.is_empty() {
            return Ok(Vec::new());
        }
        let samples: Vec<f32> = match self.format {
            AudioFormat::Pcm16 { .. } => {
                if !raw.len().is_multiple_of(2) {
                    return Err("pcm16 audio byte length must be even");
                }
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| i16::from_le_bytes(*c) as f32 / 32768.0)
                    .collect()
            }
            AudioFormat::G711Ulaw => raw.iter().copied().map(ulaw_sample).collect(),
            AudioFormat::G711Alaw => raw.iter().copied().map(alaw_sample).collect(),
        };
        Ok(self.resampler.process(&samples, false))
    }

    /// Flushes remaining resampler lookahead samples at turn end.
    pub fn flush(&mut self) -> Vec<f32> {
        self.resampler.drain()
    }
}

/// Stateful streaming windowed-sinc resampler between two mono rates.
pub(crate) struct Resampler {
    in_rate: u32,
    out_rate: u32,
    buf: Vec<f32>,
    whole: usize,
    rem: u64,
    started: bool,
}

impl Resampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        Self {
            in_rate,
            out_rate,
            buf: Vec::new(),
            whole: 0,
            rem: 0,
            started: false,
        }
    }

    pub fn reset(&mut self) {
        self.buf.clear();
        self.whole = 0;
        self.rem = 0;
        self.started = false;
    }

    pub fn is_identity(&self) -> bool {
        self.in_rate == self.out_rate
    }

    /// Emits the remaining lookahead samples and restarts the stream.
    pub fn drain(&mut self) -> Vec<f32> {
        let out = self.process(&[], true);
        self.reset();
        out
    }

    /// Resamples `input`, holding back samples that need lookahead.
    pub fn process(&mut self, input: &[f32], drain: bool) -> Vec<f32> {
        let (in_rate, out_rate) = (self.in_rate, self.out_rate);
        if in_rate == out_rate {
            return input.to_vec();
        }
        if input.is_empty() && (!drain || !self.started) {
            return Vec::new();
        }
        let ratio = f64::from(out_rate) / f64::from(in_rate);
        let step_num = u64::from(in_rate);
        let den = u64::from(out_rate);
        let cutoff = ratio.min(1.0) * 0.99;
        let half = (8.0 / cutoff).ceil() as usize;
        if !self.started {
            self.buf.resize(half, 0.0);
            self.whole = half;
            self.rem = 0;
            self.started = true;
        }
        self.buf.extend_from_slice(input);
        let avail = self.buf.len();
        let limit = if drain {
            avail
        } else {
            avail.saturating_sub(half)
        };
        let mut out = Vec::new();
        let mut whole = self.whole;
        let mut rem = self.rem;
        let half_f = half as f64;
        let den_f = den as f64;
        while whole < limit {
            let frac = rem as f64 / den_f;
            let lo = whole.saturating_sub(half);
            let hi = (whole + half + 1).min(avail);
            let (mut sum, mut norm) = (0.0f64, 0.0f64);
            for (idx, &sample) in self.buf[lo..hi].iter().enumerate() {
                let delta = (whole as isize - (lo + idx) as isize) as f64 + frac;
                let norm_d = delta / half_f;
                if norm_d.abs() >= 1.0 {
                    continue;
                }
                let scaled = delta * cutoff;
                let sinc = if scaled.abs() < 1e-9 {
                    1.0
                } else {
                    (PI * scaled).sin() / (PI * scaled)
                };
                let weight = sinc * 0.5 * (1.0 + (PI * norm_d).cos());
                sum += f64::from(sample) * weight;
                norm += weight;
            }
            out.push(if norm.abs() > 1e-12 {
                (sum / norm) as f32
            } else {
                0.0
            });
            let next = rem + step_num;
            whole += (next / den) as usize;
            rem = next % den;
        }
        let drop_to = whole.saturating_sub(half);
        if drop_to > 0 {
            self.buf.drain(..drop_to);
            whole -= drop_to;
        }
        self.whole = whole;
        self.rem = rem;
        out
    }
}
