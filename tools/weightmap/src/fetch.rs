//! Reads configs and safetensors headers, never weights.

use crate::patterns::{Tensor, collapse, expand};
use crate::{Failure, corpus};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::io::Read;
use std::path::Path;
use std::sync::LazyLock;
use std::time::Duration;

const FIRST: u64 = 32 << 10;
const TRIES: u32 = 5;

/// Keeps one idle connection per worker.
static AGENT: LazyLock<ureq::Agent> = LazyLock::new(|| {
    tessera_http::client::builder()
        .max_idle_connections_per_host(crate::opts().fetches)
        .build()
});

struct Got {
    bytes: Vec<u8>,
    total: Option<u64>,
}

/// One GET, with backoff on 429, 5xx and transport errors.
fn get(url: &str, range: Option<(u64, u64)>) -> Result<Got, String> {
    let mut wait = Duration::from_secs(2);
    for attempt in 1..=TRIES {
        let mut req = AGENT
            .get(url)
            .set("User-Agent", "header-corpus/0.1")
            .timeout(Duration::from_secs(60));
        if let Some((start, end)) = range {
            req = req.set("Range", &format!("bytes={start}-{end}"));
        }
        let err = match req.call() {
            Ok(resp) if range.is_some() && resp.status() != 206 => {
                return Err(format!("status {} for a range", resp.status()));
            }
            Ok(resp) => {
                let total = resp
                    .header("Content-Range")
                    .and_then(|r| r.rsplit_once('/'))
                    .and_then(|(_, t)| t.parse().ok());
                let mut bytes = Vec::new();
                match resp.into_reader().read_to_end(&mut bytes) {
                    Ok(_) => return Ok(Got { bytes, total }),
                    Err(e) => e.to_string(),
                }
            }
            Err(ureq::Error::Status(code, _)) if code != 429 && code < 500 => {
                return Err(format!("status {code}"));
            }
            Err(e) => e.to_string(),
        };
        if attempt == TRIES {
            return Err(err);
        }
        std::thread::sleep(wait);
        wait *= 2;
    }
    unreachable!("the last attempt returns")
}

/// A safetensors header and the file size.
fn header(url: &str) -> Result<Got, String> {
    let mut got = get(url, Some((0, FIRST - 1)))?;
    let total = got.total.ok_or("no total size")?;
    let prefix = got.bytes.first_chunk::<8>().ok_or("short file")?;
    let need = 8u64
        .checked_add(u64::from_le_bytes(*prefix))
        .ok_or("safetensors header length overflow")?;
    if need > total {
        return Err("header longer than the file".into());
    }
    let have = got.bytes.len() as u64;
    if need > have {
        let rest = get(url, Some((have, need - 1)))?;
        got.bytes.extend(rest.bytes);
    }
    got.bytes.truncate(
        usize::try_from(need).map_err(|_| "header too large for this platform")?,
    );
    if got.bytes.len() as u64 != need {
        return Err("short header".into());
    }
    Ok(got)
}

/// The tensors a header's JSON lists.
fn listed(header: &[u8]) -> Result<Vec<Tensor>, String> {
    let all: serde_json::Map<String, Value> =
        serde_json::from_slice(header).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for (name, v) in all {
        if name == "__metadata__" {
            continue;
        }
        let dtype = v["dtype"].as_str().ok_or("no dtype")?.to_string();
        let shape = v["shape"].as_array().ok_or("no shape")?;
        let mut dims = Vec::new();
        for d in shape {
            dims.push(d.as_u64().ok_or("a dimension is not a count")?);
        }
        let shape = dims;
        out.push(Tensor { name, dtype, shape });
    }
    Ok(out)
}

fn names(repo: &Value) -> BTreeSet<&str> {
    let files = repo["siblings"].as_array().map_or(&[][..], Vec::as_slice);
    files
        .iter()
        .filter_map(|f| f["rfilename"].as_str())
        .collect()
}

/// Fetches one repo. The error is the skip reason.
fn repo(entry: &Value, kind: &str) -> Result<(), String> {
    let id = entry["id"].as_str().ok_or("no id")?;
    let sha = entry["sha"].as_str().ok_or("no sha")?;
    let dir = corpus().join(id.replace('/', "__"));
    if dir.join("meta.json").exists() {
        return Ok(());
    }
    if entry["gated"] != json!(false) {
        return Err("gated".into());
    }
    let files = names(entry);
    if !files.contains("config.json") {
        let gguf = files.iter().any(|f| f.ends_with(".gguf"));
        return Err(if gguf { "gguf only" } else { "no config.json" }.into());
    }
    let root: Vec<&str> = files
        .iter()
        .copied()
        .filter(|f| f.ends_with(".safetensors") && !f.contains('/'))
        .collect();
    if root.is_empty() {
        let gguf = files.iter().any(|f| f.ends_with(".gguf"));
        return Err(if gguf {
            "gguf only"
        } else {
            "no root safetensors"
        }
        .into());
    }
    let base = format!("https://huggingface.co/{id}/resolve/{sha}");
    let write = |path: &Path, bytes: &[u8]| std::fs::write(path, bytes).map_err(|e| e.to_string());
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    write(
        &dir.join("config.json"),
        &get(&format!("{base}/config.json"), None)?.bytes,
    )?;
    const INDEX: &str = "model.safetensors.index.json";
    let wanted: Vec<String> = if files.contains(INDEX) {
        let bytes = get(&format!("{base}/{INDEX}"), None)?.bytes;
        let index: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let map = index["weight_map"].as_object().ok_or("no weight_map")?;
        let shards: BTreeSet<&str> = map.values().filter_map(Value::as_str).collect();
        shards.into_iter().map(str::to_string).collect()
    } else if root.contains(&"model.safetensors") {
        vec!["model.safetensors".into()]
    } else {
        root.iter().map(|s| s.to_string()).collect()
    };
    let mut sizes = serde_json::Map::new();
    let (mut tensors, mut header_bytes) = (Vec::new(), 0);
    for file in &wanted {
        let got = header(&format!("{base}/{file}")).map_err(|e| format!("{file}: {e}"))?;
        tensors.extend(listed(&got.bytes[8..])?);
        header_bytes += got.bytes.len();
        sizes.insert(file.clone(), json!(got.total));
    }
    tensors.sort();
    let text = collapse(&tensors);
    if expand(&text).map_err(|e| e.to_string())? != tensors {
        return Err("patterns do not expand to the header".into());
    }
    write(&dir.join("patterns.tsv"), text.as_bytes())?;
    let others: Vec<&&str> = root.iter().filter(|f| !sizes.contains_key(**f)).collect();
    let meta = json!({
        "id": id, "sha": sha, "kind": kind, "downloads": entry["downloads"],
        "files": sizes, "other_root_safetensors": others,
        "tensors": tensors.len(), "patterns": text.lines().count(),
        "header_bytes": header_bytes, "pattern_bytes": text.len(),
    });
    write(&dir.join("meta.json"), meta.to_string().as_bytes())
}

pub fn run() -> Result<(), Failure> {
    let mut jobs = Vec::new();
    for kind in ["text", "vl"] {
        let list = std::fs::read(corpus().join(format!("list-{kind}.json")))?;
        let list: Vec<Value> = serde_json::from_slice(&list)?;
        jobs.extend(list.into_iter().map(|e| (kind, e)));
    }
    let workers = crate::opts().fetches;
    let mut skips = Vec::new();
    for skip in crate::pool(&jobs, workers, |(kind, entry)| {
        let why = repo(entry, kind).err()?;
        println!("skip {} {}: {why}", kind, entry["id"]);
        Some(json!({"id": entry["id"], "kind": kind, "why": why}))
    })
    .into_iter()
    .flatten()
    {
        skips.push(skip);
    }
    println!("{} listed, {} skipped", jobs.len(), skips.len());
    std::fs::write(
        corpus().join("skips.json"),
        serde_json::to_vec_pretty(&skips)?,
    )?;
    Ok(())
}
