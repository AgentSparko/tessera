//! WAV decoding to 44.1 kHz mono f32 and RIFF/WAVE encoding.

pub(crate) const MAX_VOICE_SECS: f64 = 60.0;

/// Decodes audio bytes into clamped mono f32 at `sample_rate` Hz.
pub(crate) fn decode_wav_rate(
    bytes: &[u8],
    sample_rate: u32,
    knobs: &tessera_engine::Knobs,
) -> Result<Vec<f32>, String> {
    let (pcm, _) = tessera_tasks::audio::decode_pcm_rate(
        bytes,
        Some("wav"),
        sample_rate,
        Some(MAX_VOICE_SECS),
        knobs,
    )
    .map_err(|e| e.to_string())?;
    Ok(pcm)
}

/// Wraps s16le mono PCM bytes in a standard RIFF/WAVE container.
pub(crate) fn encode_wav(pcm_s16le: &[u8], sample_rate: u32) -> Result<Vec<u8>, String> {
    if !pcm_s16le.len().is_multiple_of(2) {
        return Err(format!(
            "PCM s16le byte count must be even, got {}",
            pcm_s16le.len()
        ));
    }
    let data_len =
        u32::try_from(pcm_s16le.len()).map_err(|_| "WAV payload exceeds 4 GiB".to_string())?;
    let riff_len = data_len
        .checked_add(36)
        .ok_or_else(|| "WAV container exceeds 4 GiB".to_string())?;
    let byte_rate = sample_rate
        .checked_mul(2)
        .ok_or_else(|| "WAV sample rate overflow".to_string())?;

    let mut out = Vec::with_capacity(44 + pcm_s16le.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm_s16le);
    Ok(out)
}
