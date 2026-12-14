//! Bounded KV serving budgets.

use super::{Flag, generate};
use crate::start::Options;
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
    generate::ready_ranks(o, engine, progress)?;
    if sizing || o.ranks.follows() {
        return Ok(());
    }
    let mib = engine.global_kv_bytes() as f64 / (1024.0 * 1024.0);
    note!(
        progress,
        "bounded kv: {:?} c_max={} (S={} P={} M={} W={} H={}, bias={}, {mib:.1} MiB global)",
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
            cfg.window += cfg.merged;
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
    let spec = get("--bounded-kv").map_or("off", String::as_str);
    let Some(mut cfg) = parse(spec)? else {
        if prefix.is_some() || bias.is_some() {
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
    cfg.validate()?;
    Ok(Some(cfg))
}
