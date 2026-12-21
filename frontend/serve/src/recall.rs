//! Opens disk-backed episodic recall from the served flags.

use crate::task::{Flag, Load, phase};
use std::path::PathBuf;
use std::sync::Arc;
use tessera_bundle::Overrides;
use tessera_engine::Settings;
use tessera_routes::recall::{DiskRecall, EmbedFn, RecallConfig, RecallTier};
use tessera_tasks::api::{Embed, Recall};
use tessera_tasks::embed::Threaded;

pub(crate) const TIER: Flag = Flag {
    check: |v| RecallTier::parse(v).is_ok(),
    ..Flag::text("--recall-tier", "<nvme|sysmem|gpu>")
};

/// A recall limit flag, which must be above zero.
const fn limit(name: &'static str, value: &'static str) -> Flag {
    let check = |v: &str| v.parse::<usize>().is_ok_and(|n| n > 0);
    Flag {
        check,
        ..Flag::text(name, value)
    }
}

pub(crate) const TOP_K: Flag = limit("--recall-top-k", "<n>");
pub(crate) const MAX_CHARS: Flag = limit("--recall-max-chars", "<n>");

/// Opens episodic recall when `--recall-store` or `--recall-tier` is set.
pub(crate) fn open(load: &Load, settings: &Settings) -> Result<Option<Arc<dyn Recall>>, String> {
    let raw_store = load.given("--recall-store");
    let raw_tier = load.given("--recall-tier");
    if raw_store.is_none() && raw_tier.is_none() {
        let needs = [
            "--recall-embed",
            "--recall-lru-mb",
            "--recall-top-k",
            "--recall-max-chars",
        ];
        return match needs.into_iter().find(|f| load.on(f)) {
            Some(flag) => Err(format!("{flag} requires --recall-store or --recall-tier")),
            None => Ok(None),
        };
    }
    let store_mem = raw_store.is_some_and(|s| matches!(s.trim(), "memory" | "sysmem" | "ram"));
    let tier = match raw_tier {
        Some(t) => RecallTier::parse(t)?,
        None if store_mem => RecallTier::Sysmem,
        None => RecallTier::Nvme,
    };
    let store_dir = match raw_store {
        Some(_) if store_mem => None,
        Some(dir) => Some(PathBuf::from(dir)),
        None => None,
    };
    if tier == RecallTier::Nvme && store_dir.is_none() {
        return Err("--recall-tier nvme requires --recall-store <dir>".into());
    }
    let embed_model = load.given("--recall-embed").map(PathBuf::from);
    if tier == RecallTier::Gpu && embed_model.is_none() {
        return Err("--recall-tier gpu requires --recall-embed <dir>".into());
    }
    if load.options.ranks.follows() {
        return Ok(None);
    }
    let mut cfg = match store_dir {
        Some(dir) => RecallConfig::cold(dir),
        None => RecallConfig::sysmem(),
    };
    cfg.tier = tier;
    cfg.lru_bytes = if tier == RecallTier::Nvme {
        load.count("--recall-lru-mb", 0).saturating_mul(1 << 20)
    } else {
        usize::MAX
    };
    cfg.top_k = load.count("--recall-top-k", cfg.top_k);
    cfg.max_chars = load.count("--recall-max-chars", cfg.max_chars);
    cfg.embed_model = embed_model;
    let gpu_settings = (tier == RecallTier::Gpu).then(|| settings.clone());
    let recall = phase(&load.options.progress, "disk recall", |p| {
        let mut embedder: Option<EmbedFn> = None;
        if let Some(dir) = &cfg.embed_model {
            let opened = Threaded::open(
                dir.clone(),
                settings.clone(),
                Overrides::default(),
                p.clone(),
            );
            let model = opened.map_err(|e| format!("recall embedder {}: {e}", dir.display()))?;
            embedder = Some(Box::new(move |text: &str| {
                model.embed(&[text.to_string()]).ok()?.vectors.pop()
            }));
        }
        DiskRecall::open_with_settings(cfg, embedder, gpu_settings, p)
    })?;
    Ok(Some(Arc::new(recall) as Arc<dyn Recall>))
}
