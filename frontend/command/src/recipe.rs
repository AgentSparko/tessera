//! `recipe`: inspect a recipe's profiles and print its effective configuration.

use crate::machine::{cap_room, v2_machine};
use crate::size::Specs;
use crate::source::{OpenedRecipe, Origin, Stop, open_any};
use serde_json::{Value, json};
use std::fmt::Write as _;
use tessera_engine::Memory;
use tessera_recipe::v2::{self, Ask, Bundle, Output};
use tessera_recipe::{Host, Recipe, Resolved, Selection};
use tessera_tasks::Error;
use tessera_tasks::task::{Run, Sink, Task};

const GIB: f64 = (1u64 << 30) as f64;

/// Print the effective configuration of a recipe and profiles.
#[derive(Task)]
#[task(name = "recipe")]
pub(crate) struct RecipeCmd {
    /// Print effective configuration as JSON.
    pub json: bool,
    /// List all profiles and host filter matches.
    pub list: bool,
    /// Override detected backend name.
    #[arg(value = "<name>")]
    pub backend: Option<String>,
    /// Override detected device architecture.
    #[arg(value = "<arch>")]
    pub arch: Option<String>,
    /// Override detected device name.
    #[arg(value = "<name>")]
    pub device: Option<String>,
    /// Override detected GPU count.
    #[arg(value = "<n>")]
    pub gpus: Option<u32>,
    /// Override detected VRAM in GiB.
    #[arg(value = "<gb>")]
    pub vram_gib: Option<f64>,
    /// Override detected host memory in GiB.
    #[arg(value = "<gb>")]
    pub host_gib: Option<f64>,
    /// Override whether device shares host memory.
    #[arg(value = "<bool>")]
    pub integrated: Option<bool>,
    /// Override requested concurrent slots.
    #[arg(value = "<n>")]
    pub slots: Option<u32>,
    /// Override requested KV cache dtype.
    #[arg(value = "<dtype>")]
    pub kv_dtype: Option<String>,
    /// Override cluster fabric (`mesh` or `ring`).
    #[arg(value = "<fabric>")]
    pub fabric: Option<String>,
}

fn build_host(args: &RecipeCmd) -> Host {
    let settings = tessera_frontend_settings::read();
    let specs = crate::size::specs(&settings);
    let mut host = crate::size::host(&specs, args.gpus);
    if let Some(b) = &args.backend {
        host.backend = b.clone();
    }
    if let Some(a) = &args.arch {
        host.arch = a.clone();
    }
    if let Some(d) = &args.device {
        host.device = d.clone();
    }
    if let Some(g) = args.gpus {
        host.gpus = g;
    }
    if let Some(v) = args.vram_gib {
        host.vram_bytes = (v.max(0.0) * GIB).round() as u64;
    }
    if let Some(h) = args.host_gib {
        host.host_bytes = (h.max(0.0) * GIB).round() as u64;
    }
    if let Some(i) = args.integrated {
        host.integrated = i;
    }
    host
}

fn build_v2_machine(
    args: &RecipeCmd,
    bundle: &Bundle,
) -> Result<v2::Machine, tessera_recipe::Error> {
    let settings = tessera_frontend_settings::read();
    let specs = crate::size::specs(&settings);
    machine_from(&specs, args, bundle, settings.memory)
}

fn infer_backend(arch: Option<&str>) -> Option<&'static str> {
    let arch = arch?;
    if arch.starts_with("sm_") {
        Some("cuda")
    } else if arch.starts_with("gfx") {
        Some("rocm")
    } else if arch.starts_with("applegpu") {
        Some("metal")
    } else {
        None
    }
}

pub(crate) fn machine_from(
    specs: &Specs,
    args: &RecipeCmd,
    bundle: &Bundle,
    memory: Memory,
) -> Result<v2::Machine, tessera_recipe::Error> {
    let want_backend = args.backend.as_deref().or(bundle.spec_backend.as_deref());
    let switched = want_backend.is_some_and(|b| b != specs.backend);
    let synth_mode = args.backend.is_some()
        || args.arch.is_some()
        || args.vram_gib.is_some()
        || args.host_gib.is_some()
        || args.integrated.is_some()
        || switched;
    let mut m = if synth_mode {
        let backend = want_backend
            .or_else(|| infer_backend(args.arch.as_deref()))
            .unwrap_or(&specs.backend)
            .to_string();
        let arch = args.arch.clone().unwrap_or_default();
        let unified = args.integrated.unwrap_or(
            matches!(backend.as_str(), "metal" | "host")
                || matches!(arch.as_str(), "sm_121" | "gfx1151"),
        );
        let memory_gib = args.vram_gib.unwrap_or_else(|| {
            if unified {
                args.host_gib.unwrap_or(64.0)
            } else {
                32.0
            }
        });
        let nodes = args
            .gpus
            .or_else(|| bundle.spec_count.map(|n| n as u32))
            .map(|n| n.max(1));
        let mut s = v2::synthetic_machine(&v2::Synthetic {
            backend,
            device_arch: arch,
            memory_gib,
            shares_host_memory: args.integrated,
            host_memory_gib: args.host_gib,
            nodes,
            fabric: args.fabric.clone(),
            tesserax: crate::source::release().map(String::from),
            reserve_bytes: None,
        })?;
        if let Some(d) = &args.device {
            s.device = d.clone();
        }
        s
    } else {
        let mut m = v2_machine(specs, args.gpus, args.fabric.clone(), Some(bundle), memory)?;
        if let Some(d) = &args.device {
            m.device = d.clone();
        }
        m
    };
    cap_room(&mut m, memory);
    Ok(m)
}

impl Run<Option<Origin>> for RecipeCmd {
    fn run(self, origin: Option<Origin>, sink: &mut dyn Sink) -> Result<(), Error> {
        let origin = origin.ok_or_else(|| Stop::Failed("recipe requires --recipe <src>".into()))?;
        let text = match open_any(&origin)? {
            Some(OpenedRecipe::V1 { recipe, profile }) => {
                let host = build_host(&self);
                render(&recipe, profile.as_deref(), &host, self.list, self.json)?
            }
            Some(OpenedRecipe::V2(state)) => {
                let machine = build_v2_machine(&self, &state.bundle)?;
                let mut ask = state.ask;
                if let Some(s) = self.slots {
                    ask.slots = Some(s);
                }
                if let Some(kv) = self.kv_dtype {
                    ask.kv_dtype = Some(kv);
                }
                let out = v2::resolve(&state.bundle, &state.extra, &machine, &ask)?;
                render_v2(&state.bundle, &out, &ask, self.list, self.json)?
            }
            None => return Err(Stop::Failed("recipe requires --recipe <src>".into()).into()),
        };
        sink.text(&text);
        Ok(())
    }
}

crate::task::cli_entry!("recipe": RecipeCmd, crate::task::OnOrigin<false>, false);

pub(crate) fn render(
    raw: &Recipe,
    explicit: Option<&str>,
    host: &Host,
    list: bool,
    as_json: bool,
) -> Result<String, Stop> {
    if list {
        return Ok(render_list(raw, explicit, host, as_json));
    }
    let resolved = raw.resolve_profile(explicit, Some(host))?;
    if as_json {
        let out = effective_json(raw, &resolved, host)?;
        return Ok(format!(
            "{}\n",
            serde_json::to_string_pretty(&out).map_err(|e| Stop::Failed(e.to_string()))?
        ));
    }
    render_toml(&resolved)
}

fn render_toml(resolved: &Resolved) -> Result<String, Stop> {
    let mut out = String::new();
    let sel = match resolved.selection {
        Selection::Base => "base",
        Selection::Explicit => "explicit",
        Selection::Auto => "auto",
        Selection::Default => "default",
    };
    match &resolved.profile {
        Some(name) => {
            let _ = writeln!(out, "# profile: {name} ({sel})");
        }
        None => {
            let _ = writeln!(out, "# profile: none ({sel})");
        }
    }
    if resolved.filter.is_some() {
        if resolved.mismatches.is_empty() {
            let _ = writeln!(out, "# filter: matched");
        } else {
            let _ = writeln!(
                out,
                "# filter: MISMATCH ({})",
                resolved.mismatches.join("; ")
            );
        }
    }
    out.push_str(&resolved.recipe.effective_toml()?);
    Ok(out)
}

fn recipe_fields(r: &Recipe) -> Result<(Value, Value, Value, Value, Vec<String>), Stop> {
    let flags: Vec<String> = r
        .flags()
        .into_iter()
        .flat_map(|(k, v)| match v {
            Some(val) => vec![k, val],
            None => vec![k],
        })
        .collect();
    let lower = match &r.lower {
        Some(l) => serde_json::to_value(l).map_err(|e| Stop::Failed(e.to_string()))?,
        None => Value::Null,
    };
    let serve = serde_json::to_value(&r.serve).map_err(|e| Stop::Failed(e.to_string()))?;
    let config = serde_json::to_value(&r.config).map_err(|e| Stop::Failed(e.to_string()))?;
    let weights = json!({
        "path": r.weights.path,
        "hf": r.weights.hf,
        "magnet": r.weights.magnet,
        "revision": r.weights.revision,
        "extra": r.weights.extra,
        "extra_magnets": r.weights.extra_magnets,
        "width": r.weights.width,
    });
    Ok((weights, lower, serve, config, flags))
}

fn effective_json(raw: &Recipe, resolved: &Resolved, host: &Host) -> Result<Value, Stop> {
    let r = &resolved.recipe;
    let (weights, lower, serve, config, flags) = recipe_fields(r)?;
    let profiles = profile_entries(raw, resolved.profile.as_deref(), host);
    Ok(json!({
        "name": r.name,
        "about": r.about,
        "profile": resolved.profile,
        "selection": resolved.selection,
        "filter": resolved.filter,
        "filter_matches": resolved.mismatches.is_empty(),
        "filter_mismatches": resolved.mismatches,
        "host": {
            "backend": host.backend,
            "arch": host.arch,
            "device": host.device,
            "gpus": host.gpus,
            "vram_gib": (host.vram_gib() * 10.0).round() / 10.0,
            "host_gib": (host.host_gib() * 10.0).round() / 10.0,
            "integrated": host.integrated,
        },
        "weights": weights,
        "names": r.names,
        "module": r.module,
        "script": r.script,
        "lower": lower,
        "serve": serve,
        "flags": flags,
        "config": config,
        "profiles": profiles,
    }))
}

pub(crate) fn render_v2(
    bundle: &Bundle,
    out: &Output,
    ask: &Ask,
    list: bool,
    as_json: bool,
) -> Result<String, Stop> {
    let id = bundle.model_id().unwrap_or(&bundle.source);
    let summary = bundle.model["model"]["summary"].clone();
    let machine = &out.raw["machine"];
    let options = &out.raw["options"];
    let chosen = &out.raw["chosen"];
    let notes = &out.raw["notes"];
    if list {
        if as_json {
            let doc = json!({
                "schema": bundle.model["schema"],
                "name": id,
                "class": machine["class"],
                "ram_step": machine["ram_step"],
                "options": options,
                "chosen": chosen,
                "notes": notes,
            });
            return Ok(format!(
                "{}\n",
                serde_json::to_string_pretty(&doc).map_err(|e| Stop::Failed(e.to_string()))?
            ));
        }
        return Ok(render_v2_list(id, &out.raw));
    }
    if as_json {
        let envelope = chosen
            .get("envelope")
            .cloned()
            .unwrap_or_else(|| Value::Array(Vec::new()));
        let layers = chosen
            .get("layers")
            .cloned()
            .unwrap_or_else(|| Value::Array(Vec::new()));
        let (weights, lower, serve, config, flags) = match &out.recipe {
            Some(r) => recipe_fields(r)?,
            None => (
                Value::Null,
                Value::Null,
                Value::Null,
                Value::Null,
                Vec::new(),
            ),
        };
        let draft = match out.recipe.as_ref().and_then(|r| r.draft.as_ref()) {
            Some(d) => serde_json::to_value(&d.lower).map_err(|e| Stop::Failed(e.to_string()))?,
            None => Value::Null,
        };
        let doc = json!({
            "schema": bundle.model["schema"],
            "name": id,
            "about": summary,
            "class": machine["class"],
            "ram_step": machine["ram_step"],
            "machine": machine,
            "options": options,
            "chosen": chosen,
            "envelope": envelope,
            "layers": layers,
            "notes": notes,
            "weights": weights,
            "lower": lower,
            "draft": draft,
            "serve": serve,
            "flags": flags,
            "config": config,
        });
        return Ok(format!(
            "{}\n",
            serde_json::to_string_pretty(&doc).map_err(|e| Stop::Failed(e.to_string()))?
        ));
    }
    let recipe = v2::require_recipe(out, id, ask)?;
    let mut text = String::new();
    let cls = machine["class"].as_str().unwrap_or("unknown");
    let _ = writeln!(text, "# class: {cls}");
    if let Some(var) = chosen["variant"].as_str() {
        let role = chosen["role"].as_str().unwrap_or("only");
        let _ = writeln!(text, "# variant: {var} ({role})");
    }
    if let Some(comps) = chosen["components"].as_object()
        && !comps.is_empty()
    {
        let mut parts = Vec::new();
        for (k, v) in comps {
            let rung = v["rung"].as_str().unwrap_or("none");
            parts.push(format!("{k}={rung}"));
        }
        let _ = writeln!(text, "# components: {}", parts.join(", "));
    }
    if let Some(layers) = chosen["layers"].as_array()
        && !layers.is_empty()
    {
        let mut parts = Vec::new();
        for layer in layers {
            let doc = layer["doc"].as_str().unwrap_or("?");
            let path = layer["path"].as_str().unwrap_or("?");
            parts.push(format!("{doc}:{path}"));
        }
        let _ = writeln!(text, "# layers: {}", parts.join(", "));
    }
    text.push_str(&recipe.effective_toml()?);
    Ok(text)
}

fn render_v2_list(id: &str, raw: &Value) -> String {
    let mut out = String::new();
    let cls = raw["machine"]["class"].as_str().unwrap_or("unknown");
    let _ = writeln!(out, "recipe: {id}");
    let _ = writeln!(out, "class: {cls}");
    let chosen_var = raw["chosen"]["variant"].as_str();
    let Some(options) = raw["options"].as_array() else {
        return out;
    };
    if options.is_empty() {
        let _ = writeln!(out, "options: (none)");
        return out;
    }
    for opt in options {
        let var = opt["variant"].as_str().unwrap_or("?");
        let mark = if chosen_var == Some(var) { "*" } else { " " };
        let role = opt["role"].as_str().unwrap_or("only");
        let label = opt["label"].as_str().unwrap_or("");
        let kv = opt["kv_dtype"].as_str().unwrap_or("-");
        let slots = opt["slots"].as_u64().unwrap_or(0);
        let _ = writeln!(
            out,
            "{mark} {var} [{role}] {label} (kv={kv}, slots={slots})"
        );
    }
    out
}

fn profile_entries(raw: &Recipe, selected: Option<&str>, host: &Host) -> Vec<Value> {
    raw.profile
        .iter()
        .map(|(name, prof)| {
            let mismatches = prof
                .filter
                .as_ref()
                .map(|f| f.mismatches(host))
                .unwrap_or_default();
            json!({
                "name": name,
                "about": prof.about,
                "filter": prof.filter,
                "matches": mismatches.is_empty(),
                "mismatches": mismatches,
                "selected": selected == Some(name.as_str()),
            })
        })
        .collect()
}

fn render_list(raw: &Recipe, explicit: Option<&str>, host: &Host, as_json: bool) -> String {
    let selected = raw
        .resolve_profile(explicit, Some(host))
        .ok()
        .and_then(|r| r.profile);
    if as_json {
        let out = json!({
            "name": raw.name,
            "about": raw.about,
            "default_profile": raw.default_profile,
            "selected": selected,
            "profiles": profile_entries(raw, selected.as_deref(), host),
        });
        return format!(
            "{}\n",
            serde_json::to_string_pretty(&out).unwrap_or_default()
        );
    }
    let mut out = String::new();
    let _ = writeln!(out, "recipe: {}", raw.name);
    if let Some(def) = &raw.default_profile {
        let _ = writeln!(out, "default_profile: {def}");
    }
    if raw.profile.is_empty() {
        let _ = writeln!(out, "profiles: (none)");
        return out;
    }
    for (name, prof) in &raw.profile {
        let mark = if selected.as_deref() == Some(name.as_str()) {
            "*"
        } else {
            " "
        };
        let status = match &prof.filter {
            None => "no filter".to_string(),
            Some(f) => {
                let miss = f.mismatches(host);
                if miss.is_empty() {
                    "match".to_string()
                } else {
                    format!("no match: {}", miss.join("; "))
                }
            }
        };
        let about = prof.about.as_deref().unwrap_or("");
        if about.is_empty() {
            let _ = writeln!(out, "{mark} {name} [{status}]");
        } else {
            let _ = writeln!(out, "{mark} {name} [{status}] — {about}");
        }
    }
    out
}
