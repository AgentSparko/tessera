//! Lowering recipes for targets and drafters, and graph state checks.

use tessera_engine_settings::FAST_MAX_ROWS;
use tessera_graph::Graph;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Dtype, Knobs, Pins, Recipe, Settings, kept_row_widths};
use tessera_run::sizer;

/// Staging knobs for a target alongside a drafter.
pub fn draft_knobs(
    ranked: bool,
    budgeted: bool,
    max_batch_rows: Option<usize>,
    verify_rows: usize,
    held_bytes: u64,
    peak: impl FnOnce(Option<usize>) -> u64,
) -> Knobs {
    let mut defaults = Knobs::default();
    let pre = max_batch_rows.is_none().then_some(FAST_MAX_ROWS);
    if let Some(rows) = pre {
        let _ = defaults.set("batch:probe_rows", rows as u64);
    }
    if verify_rows > 0 {
        let _ = defaults.set("batch:verify_rows", verify_rows as u64);
    }
    if ranked && budgeted {
        let reserve = peak(pre.or(max_batch_rows)).div_ceil(1 << 20);
        let held = held_bytes / (1 << 20);
        if reserve > 0 {
            let _ = defaults.set("batch:reserve_mib", reserve);
            if held > 0 {
                let _ = defaults.set("batch:held_mib", held.min(reserve));
            }
        }
    }
    defaults
}

/// Applies any `--kv-dtype` override to `pins`.
fn kv_pin(kv_dtype: Option<&str>, pins: Pins) -> Pins {
    match kv_dtype {
        Some("native") => pins.native_kept(),
        Some(name) => match tessera_lower::form::named(name) {
            Some(form) => pins.kept(form),
            None => pins,
        },
        None => pins,
    }
}

/// Default host RAM cap for index-tier spilling (64 GiB).
pub const DEFAULT_RAM_CAP: u64 = 64u64 << 30;

/// Layers `over` onto `base`, dropping redundant entries.
pub fn layer_knobs(base: &Knobs, over: &Knobs) -> Knobs {
    let mut out = Knobs::default();
    for (spot, val) in Vec::<(String, u64)>::from(base.then(over)) {
        // Inputs are already validated `Knobs`. `set` only normalizes duplicates.
        let _ = out.set(&spot, val);
    }
    out
}

/// Builds a drafter recipe without clobbering `[draft.lower]`.
pub fn draft_recipe(
    mut base: Recipe,
    pins: Pins,
    kv_dtype: Option<&str>,
    dtypes: &[Dtype],
    shape: Knobs,
) -> Recipe {
    let explicit_pins = base.pins != Pins::default();
    let keep = pins.kept.name() == "bf16" && !explicit_pins;
    let src = if !explicit_pins {
        pins
    } else if base.pins.weights.name() == "f32" && base.pins.named.is_empty() {
        pins.override_floats(base.pins)
    } else {
        let mut out = base.pins;
        if out.input_scales.is_empty() {
            out.input_scales = pins.input_scales;
        }
        if out.share_align.is_empty() {
            out.share_align = pins.share_align;
        }
        out
    };
    base.pins = match kv_dtype {
        Some("fp8" | "int4" | "nvfp4") if src.kept.name() == "bf16" => src,
        Some("int4" | "nvfp4") => src.kept(tessera_lower::form::FP8_FORM),
        _ => kv_pin(kv_dtype, src),
    }
    .default_native();
    base.dtype = dtypes.to_vec();
    base.shape = shape;
    base.settle();
    if keep {
        keep_bf16_kept(&mut base);
    }
    base
}

/// Builds the target lowering recipe from options and pins.
#[allow(clippy::too_many_arguments)]
pub fn lower_recipe(
    lower: Option<&Recipe>,
    pins: Option<Pins>,
    lower_kept: Option<&'static dyn tessera_lower::form::Load>,
    kv_dtype: Option<&str>,
    kv_cache_tokens: Option<usize>,
    require_favored: bool,
    dtypes: &[Dtype],
    shape: Knobs,
) -> Recipe {
    let mut recipe = lower.cloned().unwrap_or_default();
    let base = pins.unwrap_or_else(|| Pins::all(BF16_FORM));
    if recipe.pins == Pins::default() {
        recipe.pins = base;
    } else if recipe.pins.weights.name() == "f32" && recipe.pins.named.is_empty() {
        // Keep checkpoint weight forms when recipe overrides float pins.
        recipe.pins = base.override_floats(recipe.pins);
    } else {
        for (pat, form) in base.named {
            if pat.contains("overlay") {
                recipe.pins = recipe.pins.pin(&pat, form);
            }
        }
        if recipe.pins.input_scales.is_empty() {
            recipe.pins.input_scales = base.input_scales;
        }
        if recipe.pins.share_align.is_empty() {
            recipe.pins.share_align = base.share_align;
        }
    }
    if let Some(form) = lower_kept {
        recipe.pins = recipe.pins.kept(form);
    }
    recipe.pins = kv_pin(kv_dtype, recipe.pins.default_native());
    if let Some(tokens) = kv_cache_tokens {
        recipe.share_kept(tokens);
    }
    if require_favored {
        recipe.require_favored = true;
    }
    let filed = lower.iter().flat_map(|r| r.dtype.iter());
    recipe.dtype = filed.chain(dtypes).cloned().collect();
    recipe.shape = shape;
    recipe.settle();
    recipe
}

/// Splits KV and index VRAM using graph row widths.
pub fn host_tier_split(
    settings: &Settings,
    graph: &Graph,
    recipe: &mut Recipe,
    (slots, max_model_len, tokens, max_batch_rows): (usize, usize, usize, Option<usize>),
    explicit_ram: Option<u64>,
) {
    let full = slots.saturating_mul(max_model_len);
    if full <= tokens || graph_stateful(graph) {
        return;
    }
    let (kv_w, idx_w) = kept_row_widths(graph);
    if kv_w == 0 || idx_w == 0 {
        return;
    }
    let total_w = kv_w.saturating_add(idx_w);
    let budget_w = tokens.saturating_mul(total_w);
    let min_kv = match explicit_ram {
        Some(_) => max_batch_rows
            .unwrap_or(4096)
            .saturating_mul(8)
            .max(slots.saturating_mul(512))
            .max(16_384)
            .min(tokens / 2)
            .max(256),
        None => (tokens / 2).max(256),
    };
    let vram_cap = budget_w.saturating_sub(min_kv.saturating_mul(kv_w)) / idx_w;
    let ram_bytes = explicit_ram.unwrap_or(DEFAULT_RAM_CAP);
    let native_bf16 = sizer::platform(settings).lower().native_bf16();
    let row_bytes = recipe.pins.estimated_kept(native_bf16).bytes(kv_w).max(1) as u64;
    let ram_cap = (ram_bytes / row_bytes).min(usize::MAX as u64) as usize;
    let cap = full.min(vram_cap).min(ram_cap).max(max_model_len).min(full);
    if cap <= tokens {
        return;
    }
    let kv_vram = budget_w.saturating_sub(cap.saturating_mul(idx_w)) / kv_w;
    recipe.share_index(kv_vram.max(min_kv).min(tokens), cap);
}

/// Whether `graph` holds recurrent or sliding-ring slot state.
pub fn graph_stateful(graph: &Graph) -> bool {
    graph.nodes.iter().any(|n| n.op.recurrent()) || ring_chunk(graph, &Knobs::default()) > 0
}

/// Restores BF16 KV when rules downgraded it to FP8/INT4/NVFP4.
pub(crate) fn keep_bf16_kept(recipe: &mut Recipe) {
    let bf16 = BF16_FORM;
    if matches!(recipe.pins.kept.name(), "fp8" | "int4" | "nvfp4") {
        recipe.pins = std::mem::take(&mut recipe.pins).kept(bf16);
    }
    for spot in &mut recipe.pins.spots {
        if spot
            .kept
            .is_some_and(|f| matches!(f.name(), "fp8" | "int4" | "nvfp4"))
        {
            spot.kept = Some(bf16);
        }
    }
}

/// Launch row limit when `graph` uses sliding KV rings.
pub fn ring_chunk(graph: &Graph, knobs: &Knobs) -> usize {
    let cap = tessera_lower::ring_chunk_cap(knobs);
    let any = (0..graph.kept.len() as u32)
        .any(|i| tessera_lower::sliding_ring_with(graph, i, cap).is_some());
    if !any {
        return 0;
    }
    graph
        .dims
        .iter()
        .find(|d| d.name == tessera_graph::DimName::Rows)
        .map_or(cap, |d| (d.size.max() as usize).min(cap))
}

/// Context checkpoints to warm for `rows`, up to `max` keys.
pub fn warm_contexts(
    rows: usize,
    prefill: bool,
    context: usize,
    max: usize,
    (wide, period_b): (bool, bool),
) -> Vec<usize> {
    let mut out = vec![context];
    let expand = if prefill {
        (rows >= 1024 || wide) && context <= rows
    } else {
        context <= 2048
    };
    if expand {
        let cur = context.max(tessera_engine_hooks::context_bucket(context, max) as usize);
        let full = if prefill {
            rows >= 4096 || wide
        } else {
            rows == 1 || period_b
        };
        if full {
            let mut deep = 4096usize;
            while deep <= max {
                if deep > cur && !out.contains(&deep) {
                    out.push(deep);
                }
                let Some(next) = deep.checked_mul(2) else {
                    break;
                };
                deep = next;
            }
            if max > cur.max(2048) && !out.contains(&max) {
                out.push(max);
            }
        } else if prefill {
            for deep in [4096, 8192, 16384, 32768, 65536, 131072, 262144] {
                if deep <= max && deep > cur && !out.contains(&deep) {
                    out.push(deep);
                }
            }
            if max <= 262_144 && max > cur.max(2048) && !out.contains(&max) {
                out.push(max);
            }
        } else {
            for deep in [8192, 32768, 65536] {
                if deep <= max && deep > cur && !out.contains(&deep) {
                    out.push(deep);
                }
            }
        }
    }
    out
}
