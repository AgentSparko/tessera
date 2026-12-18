//! Builds each graph and matches names, without weights.

use crate::patterns::{self, Tensor};
use crate::{Failure, corpus};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tessera_bundle::load;
use tessera_bundle_core::arch::{self, Ask};
use tessera_bundle_core::{Overrides, names};

fn bits(dtype: &str) -> Result<u64, Failure> {
    let digits: String = dtype.chars().filter(char::is_ascii_digit).collect();
    Ok(match dtype {
        "BOOL" => 8,
        "F8_E4M3" | "F8_E5M2" => 8,
        _ => digits.parse()?,
    })
}

/// A safetensors file with holes in place of data.
fn sparse(path: &Path, tensors: &[Tensor]) -> Result<(), Failure> {
    let mut header = serde_json::Map::new();
    let mut at = 0;
    for t in tensors {
        let bytes = (t.shape.iter().product::<u64>() * bits(&t.dtype)?).div_ceil(8);
        let entry = json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [at, at + bytes]});
        header.insert(t.name.clone(), entry);
        at += bytes;
    }
    let header = serde_json::to_vec(&header)?;
    let mut file = std::fs::File::create(path)?;
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(&header)?;
    file.set_len(8 + header.len() as u64 + at)?;
    Ok(())
}

fn text(panic: Box<dyn std::any::Any + Send>) -> String {
    let as_str = panic.downcast_ref::<&str>().map(|s| s.to_string());
    as_str
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "a panic without text".into())
}

/// Prints the match of one model folder as JSON.
pub fn one(dir: &Path) -> Result<(), Failure> {
    let _ = load;
    names::PROBING.store(true, std::sync::atomic::Ordering::Relaxed);
    let overrides = Overrides::default();
    let (json, found) = match arch::read(dir, &overrides) {
        Ok(hit) => hit,
        Err(e) => {
            println!("{}", json!({"arch": null, "error": e.to_string()}));
            return Ok(());
        }
    };
    let ask = Ask::plain(dir, [1, 256], &overrides, &json);
    let mut errors = serde_json::Map::new();
    let mut attempt = |label: &str, run: &dyn Fn() -> Result<(), Failure>| match catch_unwind(
        AssertUnwindSafe(run),
    ) {
        Ok(Ok(())) => {}
        Ok(Err(e)) => drop(errors.insert(label.into(), json!(e.to_string()))),
        Err(p) => drop(errors.insert(label.into(), json!(format!("panic: {}", text(p))))),
    };
    if let Some(step) = found.step {
        attempt("step", &|| step(found, &ask).map(drop));
    } else if let Some(hidden) = found.hidden {
        attempt("hidden", &|| hidden(found, &ask).map(drop));
    } else {
        attempt("step", &|| Err("no step or hidden graph".into()));
    }
    let probes = names::PROBES.lock().expect("no probe panics").clone();
    let mut graphs = Vec::new();
    for p in &probes {
        let mut pairs = Vec::new();
        for ((w, shape), c) in p.weights.iter().zip(&p.shapes).zip(&p.claims) {
            match c {
                Some(c) => pairs.push(json!([w, shape, c.name, c.rows, c.parts])),
                None => pairs.push(json!([w, shape, null, null, []])),
            }
        }
        graphs.push(json!({
            "weights": p.weights.len(), "used": p.used, "missing": p.missing,
            "misfit": p.misfit, "ambiguous": p.ambiguous, "pairs": pairs,
        }));
    }
    let mut used: BTreeSet<&str> = BTreeSet::new();
    for p in &probes {
        used.extend(p.used.iter().map(String::as_str));
    }
    let (mut left, mut unreadable) = (Vec::new(), Vec::new());
    match tessera_bundle_core::offer_for(dir, None, &overrides) {
        Ok(offer) => {
            for s in offer.slices() {
                let hit = used.contains(s.name.as_str());
                if hit && s.stored.name() == "other" {
                    unreadable.push(s.name.clone());
                } else if !hit {
                    left.push(Tensor {
                        name: s.name.clone(),
                        dtype: s.stored.name().into(),
                        shape: s.shape.iter().map(|n| *n as u64).collect(),
                    });
                }
            }
        }
        Err(e) => drop(errors.insert("offer".into(), json!(e.to_string()))),
    }
    let out = json!({
        "arch": found.name, "errors": errors, "graphs": graphs, "unused": left.len(),
        "unused_patterns": patterns::collapse(&left).lines().collect::<Vec<_>>(),
        "unreadable": unreadable.len(), "unreadable_first": unreadable.first(),
    });
    println!("{out}");
    Ok(())
}

/// Runs `one` in a child to contain hangs and aborts.
fn child(dir: &Path) -> Result<Value, Failure> {
    let log = dir.join("cover.json");
    let mut run = std::process::Command::new(std::env::current_exe()?)
        .arg("cover-one")
        .arg(dir)
        .stdout(std::fs::File::create(&log)?)
        .stderr(std::fs::File::create(dir.join("cover.err"))?)
        .spawn()?;
    let start = Instant::now();
    loop {
        if let Some(status) = run.try_wait()? {
            let out = std::fs::read(&log)?;
            return match status.success() {
                true => Ok(serde_json::from_slice(&out)?),
                false => Ok(json!({"arch": "?", "error": format!("child ended: {status}")})),
            };
        }
        if start.elapsed() > Duration::from_secs(crate::opts().limit) {
            run.kill()?;
            run.wait()?;
            return Ok(json!({"arch": "?", "error": "timed out"}));
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// `config` without the fields that change arithmetic and not weights.
fn relaxed(config: &Value) -> Result<Value, Failure> {
    let mut out = match config["text_config"].is_object() {
        true => config["text_config"].clone(),
        false => config.clone(),
    };
    let Some(map) = out.as_object_mut() else {
        return Ok(out);
    };
    for key in [
        "rope_scaling",
        "rope_parameters",
        "layer_types",
        "use_sliding_window",
        "sliding_window",
    ] {
        map.remove(key);
    }
    for (key, value) in [
        ("rope_theta", json!(10000.0)),
        ("rms_norm_eps", json!(1e-6)),
        ("hidden_act", json!("silu")),
        ("attention_bias", json!(false)),
        ("norm_topk_prob", json!(true)),
    ] {
        map.insert(key.into(), value);
    }
    if map.get("num_key_value_heads").is_none_or(Value::is_null) {
        let heads = map
            .get("num_attention_heads")
            .cloned()
            .ok_or("no num_attention_heads")?;
        map.insert("num_key_value_heads".into(), heads);
    }
    if map.get("intermediate_size").is_none_or(Value::is_null) {
        let wide = map
            .get("moe_intermediate_size")
            .cloned()
            .ok_or("no intermediate size")?;
        map.insert("intermediate_size".into(), wide);
    }
    Ok(out)
}

/// Decoder families whose graph `dir` fits with a relaxed config.
fn aliases(from: &Path, dir: &Path) -> Result<Vec<Value>, Failure> {
    let config: Value = serde_json::from_slice(&std::fs::read(from.join("config.json"))?)?;
    let mut out = Vec::new();
    for family in ["llama", "qwen2", "qwen3", "qwen3_moe", "granitemoe"] {
        let mut config = relaxed(&config)?;
        config["model_type"] = json!(family);
        config["architectures"] = json!([]);
        std::fs::write(dir.join("config.json"), config.to_string())?;
        let hit = child(dir)?;
        if hit["graphs"].as_array().is_some_and(|g| !g.is_empty()) {
            std::fs::write(
                from.join(format!("truth-{family}.json")),
                serde_json::to_vec(&hit["graphs"])?,
            )?;
        }
        let Some(graphs) = hit["graphs"].as_array().filter(|g| !g.is_empty()) else {
            out.push(json!({"family": family, "error": hit["errors"]["step"]}));
            continue;
        };
        let count = |key: &str| -> usize {
            graphs
                .iter()
                .filter_map(|g| g[key].as_array())
                .map(Vec::len)
                .sum()
        };
        let failed = count("missing") + count("misfit") + count("ambiguous");
        let weights: u64 = graphs.iter().filter_map(|g| g["weights"].as_u64()).sum();
        out.push(json!({
            "family": family, "weights": weights, "failed": failed,
            "unused": hit["unused"],
        }));
    }
    Ok(out)
}

fn repo(from: &Path, work: &Path) -> Result<Value, Failure> {
    let meta: Value = serde_json::from_slice(&std::fs::read(from.join("meta.json"))?)?;
    let dir = work.join(from.file_name().ok_or("no folder name")?);
    std::fs::create_dir_all(&dir)?;
    std::fs::copy(from.join("config.json"), dir.join("config.json"))?;
    let tensors = patterns::read(from)?;
    sparse(&dir.join("model.safetensors"), &tensors)?;
    let mut out = child(&dir)?;
    std::fs::write(from.join("truth.json"), serde_json::to_vec(&out["graphs"])?)?;
    if out["graphs"].as_array().is_none_or(Vec::is_empty) {
        out["as"] = json!(aliases(from, &dir)?);
    }
    std::fs::remove_file(dir.join("model.safetensors"))?;
    if let Some(graphs) = out["graphs"].as_array_mut() {
        for g in graphs {
            g["used"] = json!(g["used"].as_array().map_or(0, Vec::len));
            g.as_object_mut().map(|g| g.remove("pairs"));
        }
    }
    let config: Value = serde_json::from_slice(&std::fs::read(from.join("config.json"))?)?;
    out["class"] = config["architectures"][0].clone();
    out["model_type"] = config["model_type"].clone();
    out["quant"] = match config["quantization_config"]["quant_method"].as_str() {
        Some(q) => json!(q),
        None if config["quantization"].is_object() => json!("mlx"),
        None => Value::Null,
    };
    out["meta"] = meta;
    Ok(out)
}

pub fn run(work: &Path) -> Result<(), Failure> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let only = match &crate::opts().only {
        Some(file) => Some(
            std::fs::read_to_string(file)?
                .lines()
                .map(str::to_string)
                .collect::<BTreeSet<_>>(),
        ),
        None => None,
    };
    for e in std::fs::read_dir(corpus())? {
        let path = e?.path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or("a folder name is not text")?;
        if only.as_ref().is_some_and(|o| !o.contains(name)) {
            continue;
        }
        if path.join("meta.json").exists() {
            dirs.push(path);
        }
    }
    dirs.sort();
    let workers = crate::opts().workers;
    let mut out = Vec::new();
    for (dir, got) in dirs
        .iter()
        .zip(crate::pool(&dirs, workers, |dir| repo(dir, work)))
    {
        match got {
            Ok(v) => out.push(v),
            Err(e) => eprintln!("{}: {e}", dir.display()),
        }
    }
    out.sort_by_key(|v| std::cmp::Reverse(v["meta"]["downloads"].as_u64()));
    println!("{} of {} repos measured", out.len(), dirs.len());
    std::fs::write(work.join("report.json"), serde_json::to_vec_pretty(&out)?)?;
    Ok(())
}
