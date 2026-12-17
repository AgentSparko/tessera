//! Bounded KV serving budgets.

use super::{Flag, Load, generate};
use crate::start::Options;
use std::path::{Path, PathBuf};
use tessera_bundle::Overrides;
use tessera_engine::progress::Progress;
use tessera_engine::{BoundedKvConfig, BoundedKvMode, Engine, note};

#[cfg(test)]
mod bounded_test;

pub(super) const MODE: Flag = Flag {
    check: |v| parse(v).is_ok(),
    ..Flag::text(
        "--bounded-kv",
        "<off|code|merge[:S,M,W,H]|streaming[:S,M,W,H]>",
    )
};

pub(super) const POOL: Flag = Flag {
    check: |v| parse_pool(v).is_ok(),
    ..Flag::text("--bounded-kv-pool", "<sysmem|nvme:dir>")
};

fn parse_pool(spec: &str) -> Result<Option<PathBuf>, String> {
    let spec = spec.trim();
    if matches!(spec, "sysmem" | "ram") {
        return Ok(None);
    }
    if let Some(dir) = spec.strip_prefix("nvme:") {
        let dir = dir.trim();
        if dir.is_empty() {
            return Err("--bounded-kv-pool nvme:<dir> needs a directory".into());
        }
        return Ok(Some(PathBuf::from(dir)));
    }
    if spec == "gpu" {
        return Err("--bounded-kv-pool gpu is unsupported, use sysmem or nvme:<dir>".into());
    }
    Err("--bounded-kv-pool expects sysmem or nvme:<dir>".into())
}

pub(super) fn ready(
    o: &Options,
    progress: &Progress,
    engine: &mut Engine,
    cfg: BoundedKvConfig,
    sizing: bool,
) -> Result<(), String> {
    if engine.bounded_plan().is_none() {
        return Err("--bounded-kv needs global causal KV attention".into());
    }
    let pool_spec = o
        .given
        .get("--bounded-kv-pool")
        .and_then(|v| v.last())
        .map(String::as_str);
    let pool_dir = match pool_spec {
        Some(s) => parse_pool(s)?,
        None => None,
    };
    if let Some(mut dir) = pool_dir.clone() {
        if !o.ranks.alone() {
            dir = dir.join(format!("rank_{}", o.ranks.rank()));
        }
        engine
            .set_bounded_pool_dir(dir)
            .map_err(|e| format!("bounded kv pool: {e}"))?;
    }
    generate::ready_ranks(o, engine, progress)?;
    if sizing || o.ranks.follows() {
        return Ok(());
    }
    let mib = engine.global_kv_bytes() as f64 / (1024.0 * 1024.0);
    let tier = if pool_dir.is_some() { "nvme" } else { "sysmem" };
    note!(
        progress,
        "bounded kv: {:?} c_max={} (S={} P={} M={} W={} H={}, bias={}, pool={tier}, {mib:.1} MiB global)",
        cfg.mode,
        cfg.c_max(),
        cfg.sinks,
        cfg.pinned,
        cfg.merged,
        cfg.window,
        cfg.slack,
        cfg.bias_scale
    );
    Ok(())
}

fn parse(spec: &str) -> Result<Option<BoundedKvConfig>, String> {
    let spec = spec.trim();
    if matches!(spec, "off" | "none" | "full") {
        return Ok(None);
    }
    let (mode, budget) = match spec.split_once(':') {
        Some((mode, dims)) => (mode.trim(), Some(dims)),
        None => (spec, None),
    };
    let mut cfg = BoundedKvConfig::default();
    match mode {
        "merge" => {}
        "code" if budget.is_none() => (cfg.merged, cfg.window) = (4096, 8192),
        "streaming" | "stream" => {
            cfg.mode = BoundedKvMode::Streaming;
            cfg.merged = 0;
        }
        _ => return Err("--bounded-kv expects merge, streaming, code or off".into()),
    }
    if let Some(dims) = budget {
        let mut fields = dims.split(',');
        let bad = || "--bounded-kv budget expects S,M,W,H (multiples of 64)".to_string();
        for n in [
            &mut cfg.sinks,
            &mut cfg.merged,
            &mut cfg.window,
            &mut cfg.slack,
        ] {
            *n = fields
                .next()
                .ok_or_else(bad)?
                .trim()
                .parse()
                .map_err(|_| bad())?;
        }
        if fields.next().is_some() {
            return Err(bad());
        }
    }
    cfg.validate()?;
    Ok(Some(cfg))
}

pub(super) fn config(o: &Options) -> Result<Option<BoundedKvConfig>, String> {
    let get = |name: &str| o.given.get(name).and_then(|v| v.last());
    let prefix = get("--bounded-kv-prefix");
    let bias = get("--bounded-kv-bias-scale");
    let pool = get("--bounded-kv-pool");
    let spec = get("--bounded-kv").map_or("off", String::as_str);
    let Some(mut cfg) = parse(spec)? else {
        if prefix.is_some() || bias.is_some() || pool.is_some() {
            return Err("bounded KV adjustments require --bounded-kv".into());
        }
        return Ok(None);
    };
    if o.task == "live" {
        return Err("--task live cannot combine with --bounded-kv".into());
    }
    if !o.kv_stores.is_empty() || o.kv_cache_tokens.is_some() {
        return Err("choose lossless paging (--kv-store or --kv-cache-tokens) or lossy --bounded-kv, not both".into());
    }
    if !spec.contains(':') {
        let chunk = o
            .max_batch_rows
            .unwrap_or(tessera_engine::settings::FAST_MAX_ROWS);
        cfg.slack = if chunk >= 1024 { 1024 } else { 512 };
    }
    if let Some(n) = prefix {
        cfg.pinned = n.parse().map_err(|_| "invalid --bounded-kv-prefix")?;
    }
    if let Some(n) = bias {
        if cfg.mode != BoundedKvMode::Merge {
            return Err("--bounded-kv-bias-scale needs merge or code".into());
        }
        cfg.bias_scale = n.parse().map_err(|_| "invalid --bounded-kv-bias-scale")?;
    }
    if let Some(p) = pool
        && parse_pool(p)?.is_some()
        && cfg.mode != BoundedKvMode::Merge
    {
        return Err("--bounded-kv-pool nvme needs merge or code".into());
    }
    cfg.validate()?;
    Ok(Some(cfg))
}

/// Raises QSA `indexer_budget` to cover the bounded KV frame.
pub(super) fn dense_frame_override(
    model: &Path,
    cfg: Option<BoundedKvConfig>,
    overrides: &mut Overrides,
    progress: &Progress,
) {
    let Some(cfg) = cfg else {
        return;
    };
    let Ok(raw) = std::fs::read_to_string(model.join("config.json")) else {
        return;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return;
    };
    let tc = val.get("text_config").unwrap_or(&val);
    let Some(budget) = tc.get("indexer_budget").and_then(|v| v.as_u64()) else {
        return;
    };
    let compress = tc
        .get("indexer_compress_ratio")
        .and_then(|v| v.as_u64())
        .unwrap_or(4)
        .max(1);
    let want = (cfg.c_max() as u64).div_ceil(compress) * compress;
    if want <= budget {
        return;
    }
    if val.get("text_config").is_some() {
        overrides.set(
            "config.json",
            "text_config",
            serde_json::json!({ "indexer_budget": want }),
        );
    } else {
        overrides.set("config.json", "indexer_budget", serde_json::json!(want));
    }
    note!(
        progress,
        "bounded kv: QSA dense-frame override (indexer_budget {budget} -> {want})"
    );
}

/// Validates bounded KV options for DFlash drafting.
pub(super) fn draft_config(
    load: &Load,
    tree_budget: usize,
) -> Result<Option<BoundedKvConfig>, String> {
    let o = load.options;
    let Some(cfg) = config(o)? else {
        return Ok(None);
    };
    if load.given("--mtp").is_some() {
        return Err("--bounded-kv does not combine with --mtp".into());
    }
    if o.slots > 1 || !o.ranks.alone() {
        return Err("--bounded-kv with --draft requires --slots 1 on one rank".into());
    }
    if tree_budget > 1 || load.on("--reuse-prefix") || load.on("--tune") {
        return Err(
            "--bounded-kv with --draft cannot combine with tree, --reuse-prefix, or --tune".into(),
        );
    }
    Ok(Some(cfg))
}
