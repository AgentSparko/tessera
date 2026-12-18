//! Peer-to-peer magnet matching and remote weight dispatch.

use crate::hub::{Files, snapshot_hub_direct};
use crate::loader::{Entry, Target, snapshot_target};
use crate::{Error, pinned, safe_path};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use tessera_engine::progress::Progress;

/// Error for peer-to-peer-only models when peer-to-peer is disabled.
pub(crate) const P2P_DISABLED: &str = "this model is only available via peer-to-peer, but peer-to-peer downloads are disabled (remove --no-p2p or unset TESSERA_NO_P2P to enable)";

/// Error for peer-to-peer-only models without a configured model-loader.
pub(crate) const P2P_NEEDS_LOADER: &str = "this model is only available via peer-to-peer; run model-loader and set MODEL_LOADER_STORE to download it";

/// Percent-decodes `%XX` sequences in a query value.
fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(byte) = u8::from_str_radix(hex, 16)
        {
            out.push(byte);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Decodes a 32-char base32 info-hash to 40 lowercase hex chars.
fn base32_to_hex(text: &str) -> Option<String> {
    if text.len() != 32 {
        return None;
    }
    let mut bits = 0u32;
    let mut bit_count = 0u32;
    let mut hex = String::with_capacity(40);
    for b in text.bytes() {
        let up = b.to_ascii_uppercase();
        let val = match up {
            b'A'..=b'Z' => (up - b'A') as u32,
            b'2'..=b'7' => (up - b'2' + 26) as u32,
            _ => return None,
        };
        bits = (bits << 5) | val;
        bit_count += 5;
        while bit_count >= 8 {
            bit_count -= 8;
            let byte = ((bits >> bit_count) & 0xff) as u8;
            use std::fmt::Write;
            let _ = write!(hex, "{byte:02x}");
        }
    }
    (hex.len() == 40).then_some(hex)
}

/// Extracts lowercase hex `(v2, v1)` info-hashes from a magnet URI.
pub(crate) fn magnet_hashes(uri: &str) -> (Option<String>, Option<String>) {
    let trimmed = uri.trim();
    let Some(query) = trimmed
        .get(..8)
        .filter(|p| p.eq_ignore_ascii_case("magnet:?"))
        .map(|_| &trimmed[8..])
    else {
        return (None, None);
    };
    let (mut v2, mut v1) = (None, None);
    for part in query.split('&') {
        let Some((key, raw_val)) = part.split_once('=') else {
            continue;
        };
        let is_xt = key.eq_ignore_ascii_case("xt")
            || key.get(..3).is_some_and(|p| p.eq_ignore_ascii_case("xt."));
        if !is_xt {
            continue;
        }
        let val = percent_decode(raw_val).trim().to_ascii_lowercase();
        if let Some(rest) = val.strip_prefix("urn:btmh:")
            && !rest.is_empty()
            && rest.bytes().all(|b| b.is_ascii_hexdigit())
        {
            v2 = Some(rest.to_string());
        } else if let Some(rest) = val.strip_prefix("urn:btih:") {
            if rest.len() == 40 && rest.bytes().all(|b| b.is_ascii_hexdigit()) {
                v1 = Some(rest.to_string());
            } else if let Some(hex) = base32_to_hex(rest) {
                v1 = Some(hex);
            }
        }
    }
    (v2, v1)
}

/// Whether two magnet URIs refer to the same peer-to-peer content.
pub(crate) fn magnets_match(a: &str, b: &str) -> bool {
    let (a, b) = (a.trim(), b.trim());
    if a.is_empty() || b.is_empty() {
        return false;
    }
    if a == b {
        return true;
    }
    let (a_v2, a_v1) = magnet_hashes(a);
    let (b_v2, b_v1) = magnet_hashes(b);
    if let (Some(av2), Some(bv2)) = (&a_v2, &b_v2) {
        let v1_ok = match (&a_v1, &b_v1) {
            (Some(av1), Some(bv1)) => av1 == bv1,
            _ => true,
        };
        return av2 == bv2 && v1_ok;
    }
    if let (Some(av1), Some(bv1)) = (&a_v1, &b_v1) {
        return av1 == bv1;
    }
    false
}

/// The catalog name and revision matching `magnet`.
pub(crate) fn find_entry_by_magnet(
    entries: &[Entry],
    magnet: &str,
    revision: Option<&str>,
    fallback_model: Option<&str>,
) -> Result<(String, Option<String>), Error> {
    let mut hits: Vec<&Entry> = entries
        .iter()
        .filter(|e| !e.source.magnet.is_empty() && magnets_match(&e.source.magnet, magnet))
        .collect();
    if hits.is_empty() {
        hits = entries
            .iter()
            .filter(|e| Some(e.name.as_str()) == fallback_model)
            .collect();
    }
    let revision = revision.filter(|r| !r.is_empty());
    let rev_opt = |e: &Entry| (!e.revision.is_empty()).then(|| e.revision.clone());
    if let Some(rev) = revision
        && let Some(hit) = hits.iter().find(|e| e.revision == rev)
    {
        return Ok((hit.name.clone(), rev_opt(hit)));
    }
    let names: BTreeSet<&str> = hits.iter().map(|e| e.name.as_str()).collect();
    let revisions: Vec<&str> = hits.iter().map(|e| e.revision.as_str()).collect();
    let fail = |why: String| {
        Err(Error::Http(
            "model-loader catalog, peer-to-peer".into(),
            why,
        ))
    };
    match (names.len(), revisions.len(), revision) {
        (0, _, _) => fail("no entry: add one to its catalog.yaml".into()),
        (1, 1, None) => Ok((hits[0].name.clone(), rev_opt(hits[0]))),
        (1, 1, Some(rev)) if pinned(rev) || hits[0].revision.is_empty() => {
            Ok((hits[0].name.clone(), rev_opt(hits[0])))
        }
        (_, _, Some(rev)) => fail(format!(
            "no entry at {rev}, it has {}: set weights.revision to match the catalog entry",
            revisions.join(", ")
        )),
        (_, _, None) => fail(format!(
            "multiple entries match peer-to-peer magnet ({}): set weights.revision or MODEL_LOADER_MODEL",
            revisions.join(", ")
        )),
    }
}

/// Fetches remote weights from Hub or peer-to-peer using `settings`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn snapshot_remote(
    label: &str,
    hf: Option<&str>,
    magnet: Option<&str>,
    revision: Option<&str>,
    cache: Option<&Path>,
    token: Option<&str>,
    progress: &Progress,
    width: Option<u32>,
    manifest: Option<&str>,
    file: Option<&str>,
    draft: bool,
    files: Files,
    settings: &tessera_engine::Settings,
) -> Result<PathBuf, Error> {
    if let Some(name) = manifest
        && (name.is_empty() || name.contains('/') || !safe_path(name))
    {
        let who = hf.unwrap_or(label);
        return Err(Error::Source(who.into(), "unsafe manifest name"));
    }
    if let Some(target) = file
        && (target.is_empty() || !safe_path(target))
    {
        let who = hf.unwrap_or(label);
        return Err(Error::Source(who.into(), "unsafe weight file path"));
    }
    match (hf, magnet) {
        (None, Some(uri)) => {
            if !settings.p2p {
                return Err(Error::Http(label.into(), P2P_DISABLED.into()));
            }
            let Some(loader) = &settings.model_loader else {
                return Err(Error::Http(label.into(), P2P_NEEDS_LOADER.into()));
            };
            snapshot_target(
                loader,
                Target::Magnet {
                    magnet: uri,
                    revision,
                },
                width,
                manifest,
                file,
                (files, draft),
                progress,
            )
        }
        (Some(spec), magnet) => {
            if settings.model_loader.is_none() && cache.is_none() {
                return Err(Error::NoCache);
            }
            let refuse = || Error::Source(spec.into(), "hf weights are owner/name@<commit>");
            let (repo, commit) = spec.split_once('@').ok_or_else(refuse)?;
            if !pinned(commit) {
                return Err(refuse());
            }
            if let Some(loader) = &settings.model_loader {
                return snapshot_target(
                    loader,
                    Target::Hub {
                        repo,
                        revision: commit,
                        magnet,
                        magnet_revision: revision,
                        p2p: settings.p2p,
                    },
                    width,
                    manifest,
                    file,
                    (files, draft),
                    progress,
                );
            }
            snapshot_hub_direct(
                spec,
                (repo, commit),
                cache.ok_or(Error::NoCache)?,
                token,
                progress,
                width,
                manifest,
                file,
                draft,
                files,
            )
        }
        (None, None) => Err(Error::Weights),
    }
}
