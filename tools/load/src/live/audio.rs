use crate::Failure;

pub const RATE: usize = 16_000;
/// Voiced detection works on 10 ms frames.
const FRAME: usize = RATE / 100;
/// Shorter loud runs are clicks, not speech.
const MIN_FRAMES: usize = 3;

/// Samples of a mono 16 kHz PCM16 WAV file.
pub fn parse_wav(bytes: &[u8]) -> Result<Vec<i16>, Failure> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let le16 = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
    let mut fmt = None;
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let size = u32::from_le_bytes([bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]]);
        let body = at + 8;
        let end = body.saturating_add(size as usize).min(bytes.len());
        match &bytes[at..at + 4] {
            b"fmt " if end - body >= 16 => fmt = Some((le16(body), le16(body + 2), body)),
            b"data" => {
                let Some((tag, channels, f)) = fmt else {
                    return Err("WAV data chunk before fmt chunk".into());
                };
                let rate =
                    u32::from_le_bytes([bytes[f + 4], bytes[f + 5], bytes[f + 6], bytes[f + 7]]);
                let bits = le16(f + 14);
                if (tag, channels, rate, bits) != (1, 1, RATE as u32, 16) {
                    return Err(format!(
                        "WAV must be PCM16 mono {RATE} Hz, got format {tag}, {channels} \
                         channel(s), {rate} Hz, {bits} bits"
                    )
                    .into());
                }
                let pcm = bytes[body..end]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| i16::from_le_bytes(*b))
                    .collect();
                return Ok(pcm);
            }
            _ => {}
        }
        at = body.saturating_add(size as usize + (size as usize & 1));
    }
    Err("WAV has no data chunk".into())
}

/// A user turn as a sample range, `end` exclusive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Voiced {
    pub start: usize,
    pub end: usize,
}

fn loud(frame: &[i16], db: f64) -> bool {
    let energy: f64 = frame.iter().map(|&s| f64::from(s).powi(2)).sum();
    // 20 * log10(32768) converts full-scale RMS to dBFS.
    10.0 * (energy / frame.len() as f64).log10() - 90.309 > db
}

/// Loud 10 ms frames, merged across gaps under `gap_ms`.
pub fn voiced_turns(pcm: &[i16], db: f64, gap_ms: usize) -> Vec<Voiced> {
    let gap = gap_ms / 10;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut open: Option<usize> = None;
    let frames = pcm.chunks(FRAME).map(|f| loud(f, db));
    for (i, on) in frames.chain([false]).enumerate() {
        match (on, open) {
            (true, None) => open = Some(i),
            (false, Some(start)) => {
                open = None;
                if i - start < MIN_FRAMES {
                    continue;
                }
                match runs.last_mut() {
                    Some(last) if start - last.1 < gap => last.1 = i,
                    _ => runs.push((start, i)),
                }
            }
            _ => {}
        }
    }
    runs.into_iter()
        .map(|(s, e)| Voiced {
            start: s * FRAME,
            end: (e * FRAME).min(pcm.len()),
        })
        .collect()
}
