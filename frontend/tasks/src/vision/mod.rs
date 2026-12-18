//! Image data URI and base64 decoding, and the vision tower.

pub mod tower;

use crate::Error;
pub(crate) use tessera_engine::codec::decode_image;
use tessera_http::base64_decode_any;

/// Decodes an image data URI or raw base64 string.
pub fn decode_uri(uri: &str) -> Result<Vec<u8>, Error> {
    let trimmed = uri.trim();
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let (meta, payload) = rest.split_once(',').ok_or("malformed image data URI")?;
        if !meta.contains(";base64") {
            return Err("image data URI must use base64".into());
        }
        return Ok(base64_decode_any(payload)?);
    }
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err("remote image URLs are not fetched; pass a data URI".into());
    }
    Ok(base64_decode_any(trimmed)?)
}
