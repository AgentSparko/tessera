//! Shared live autotune state and plain-English labels.

use serde_json::Value;
use std::time::Duration;

/// One workload regime tracked during autotuning.
#[derive(Clone, Debug)]
pub struct Regime {
    pub title: String,
    pub target: String,
    pub streams: usize,
    /// Throughput unit label (`tok/s` or `step/s` under a drafter).
    pub unit: String,
    pub baseline: f64,
    pub current: f64,
    pub spills: usize,
}

impl Regime {
    /// Display unit, defaulting to `tok/s`.
    pub fn unit_str(&self) -> &str {
        if self.unit.is_empty() {
            "tok/s"
        } else {
            &self.unit
        }
    }
    /// Percentage speedup over baseline throughput.
    pub fn gain_pct(&self) -> f64 {
        if self.baseline > 0.0 && self.baseline.is_finite() && self.current.is_finite() {
            ((self.current - self.baseline) / self.baseline) * 100.0
        } else {
            0.0
        }
    }

    /// Short workload tag such as `C1`, `C4`, or `PREFILL`.
    pub fn tag(&self) -> String {
        if self.target == "prefill" {
            "PREFILL".into()
        } else {
            format!("C{}", self.streams)
        }
    }
}

/// One accepted optimization shown in the wins list.
#[derive(Clone, Debug)]
pub struct Win {
    pub regime: String,
    pub plain: String,
    pub detail: String,
    pub gain_pct: f64,
}

/// One precision candidate held for an offline quality gate.
#[derive(Clone, Debug)]
pub struct PendingGate {
    pub plain: String,
    pub detail: String,
    pub gain_pct: f64,
}

/// One pipeline stage and its execution status.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageState {
    Pending,
    Active,
    Done,
}

/// Named stage in the tuning pipeline.
#[derive(Clone, Debug)]
pub struct Stage {
    pub key: String,
    pub title: String,
    pub state: StageState,
}

/// Counts of candidates blocked by safety checks.
#[derive(Clone, Debug, Default)]
pub struct GuardStats {
    pub parity_enabled: Option<bool>,
    pub spill_blocks: usize,
    pub parity_blocks: usize,
    pub regression_blocks: usize,
}

impl GuardStats {
    /// Total candidates stopped by any safety check.
    pub fn total_blocks(&self) -> usize {
        self.spill_blocks + self.parity_blocks + self.regression_blocks
    }
}

/// Shared executive state updated by `search.js` events.
#[derive(Clone, Debug, Default)]
pub struct TuneState {
    pub tick: usize,
    pub model: String,
    pub device: String,
    pub ranked: bool,
    pub drafted: bool,
    pub output_path: Option<String>,
    pub now_action: String,
    pub now_detail: String,
    pub regimes: Vec<Regime>,
    pub stages: Vec<Stage>,
    pub active_regime: usize,
    pub evaluated: usize,
    pub skipped: usize,
    pub max_trials: Option<usize>,
    pub wins: Vec<Win>,
    pub pending: Vec<PendingGate>,
    pub guards: GuardStats,
    pub baseline_ready: bool,
    pub finished: bool,
    pub final_saved: Option<String>,
    pub saved_text: Option<String>,
}

impl TuneState {
    /// Current action text with a sensible startup fallback.
    pub fn action_text(&self) -> &str {
        if self.now_action.is_empty() {
            "Initializing hardware profile"
        } else {
            &self.now_action
        }
    }
    /// Updates state from one event and returns a milestone line.
    pub fn apply_event(&mut self, kind: &str, ev: &Value) -> Option<String> {
        self.tick = self.tick.wrapping_add(1);
        match kind {
            "init" => self.on_init(ev),
            "phase" => self.on_phase(ev),
            "baseline" => self.on_baseline(ev),
            "parity" => {
                self.guards.parity_enabled = ev.get("enabled").and_then(Value::as_bool);
                None
            }
            "stage_start" => self.on_stage_start(ev),
            "stage_done" => self.on_stage_done(ev),
            "regime" => self.on_regime(ev),
            "trying" => self.on_trying(ev),
            "trial" => self.on_trial(ev),
            "done" => self.on_done(ev),
            "cancelled" => self.on_cancelled(ev),
            _ => None,
        }
    }

    fn on_init(&mut self, ev: &Value) -> Option<String> {
        self.model = str_field(ev, "model");
        self.device = str_field(ev, "device");
        self.ranked = ev.get("ranked").and_then(Value::as_bool).unwrap_or(false);
        self.output_path = ev.get("output").and_then(Value::as_str).map(String::from);
        self.max_trials = ev
            .get("max_trials")
            .and_then(Value::as_u64)
            .map(|n| n as usize);
        self.regimes = parse_regimes(ev.get("regimes"));
        self.stages = build_stages(ev.get("stages"));
        let target = self
            .output_path
            .as_deref()
            .unwrap_or("stdout (no --output)");
        Some(format!(
            "[autotune] {} on {} | {} workload(s) | target: {target}",
            self.model,
            self.device,
            self.regimes.len()
        ))
    }

    fn on_phase(&mut self, ev: &Value) -> Option<String> {
        let name = str_field(ev, "name");
        self.now_action = str_field(ev, "detail");
        self.now_detail.clear();
        if name == "baseline" || name == "final" {
            self.set_stage(&name, StageState::Active);
        }
        None
    }

    fn on_baseline(&mut self, ev: &Value) -> Option<String> {
        self.drafted = ev.get("drafted").and_then(Value::as_bool).unwrap_or(false);
        self.baseline_ready = true;
        self.set_stage_at(Some(0), "baseline", StageState::Done);
        if let Some(arr) = ev.get("regimes").and_then(Value::as_array) {
            for (i, item) in arr.iter().enumerate() {
                if let Some(r) = self.regimes.get_mut(i) {
                    r.baseline = f64_field(item, "score");
                    r.current = r.baseline;
                    r.spills = u64_field(item, "spills") as usize;
                    let unit = str_field(item, "unit");
                    if !unit.is_empty() {
                        r.unit = unit;
                    }
                }
            }
        }
        let parts: Vec<String> = self
            .regimes
            .iter()
            .map(|r| format!("{} {:.1} {}", r.title, r.baseline, r.unit_str()))
            .collect();
        Some(format!("[baseline] {}", parts.join(" | ")))
    }

    fn on_stage_start(&mut self, ev: &Value) -> Option<String> {
        let stage = str_field(ev, "stage");
        let slot = ev
            .get("index")
            .and_then(Value::as_u64)
            .map(|i| i as usize + 1);
        self.active_regime = u64_field(ev, "regime_index") as usize;
        self.set_stage_at(slot, &stage, StageState::Active);
        let title = friendly_stage(&stage);
        self.now_action = format!("Starting {title}");
        self.now_detail.clear();
        Some(format!("[stage] {title}"))
    }

    fn on_stage_done(&mut self, ev: &Value) -> Option<String> {
        let stage = str_field(ev, "stage");
        let slot = ev
            .get("index")
            .and_then(Value::as_u64)
            .map(|i| i as usize + 1);
        self.set_stage_at(slot, &stage, StageState::Done);
        let title = friendly_stage(&stage);
        Some(format!(
            "[stage done] {title}: {} win(s) from {} tested ({} skipped)",
            u64_field(ev, "kept"),
            u64_field(ev, "evaluated"),
            u64_field(ev, "skipped")
        ))
    }

    fn on_regime(&mut self, ev: &Value) -> Option<String> {
        self.active_regime = u64_field(ev, "regime_index") as usize;
        if let Some(r) = self.regimes.get(self.active_regime) {
            self.now_action = format!("Tuning kernel shapes for {}", r.title);
        }
        None
    }

    fn on_trying(&mut self, ev: &Value) -> Option<String> {
        let knob = str_field(ev, "knob");
        let value = fmt_value(ev.get("value"));
        let idx = u64_field(ev, "regime_index") as usize;
        self.active_regime = idx;
        self.evaluated = u64_field(ev, "evaluated") as usize;
        self.skipped = u64_field(ev, "skipped") as usize;
        let (plain, detail) = friendly_change(&knob, &value);
        let reg = self
            .regimes
            .get(idx)
            .map(|r| r.title.as_str())
            .unwrap_or("workload");
        self.now_action = format!("{plain} for {reg}");
        self.now_detail = detail;
        None
    }

    fn on_trial(&mut self, ev: &Value) -> Option<String> {
        let status = str_field(ev, "status");
        let knob = str_field(ev, "knob");
        let value = fmt_value(ev.get("value"));
        let idx = u64_field(ev, "regime_index") as usize;
        let raw_gain = f64_field(ev, "gain_pct");
        let gain = if raw_gain.is_finite() { raw_gain } else { 0.0 };
        if let Some(n) = ev.get("evaluated").and_then(Value::as_u64) {
            self.evaluated = n as usize;
        }
        let has_skipped = ev.get("skipped").and_then(Value::as_u64);
        if let Some(n) = has_skipped {
            self.skipped = n as usize;
        }

        match status.as_str() {
            "noop" | "fallback" | "invalid" => {
                if has_skipped.is_none() {
                    self.skipped += 1;
                }
                return None;
            }
            "spill" => self.guards.spill_blocks += 1,
            "parity" => self.guards.parity_blocks += 1,
            "quality" => {
                self.guards.parity_blocks += 1;
                let (plain, detail) = friendly_change(&knob, &value);
                self.pending.push(PendingGate {
                    plain,
                    detail,
                    gain_pct: gain,
                });
            }
            "regression" => self.guards.regression_blocks += 1,
            _ => {}
        }

        if status == "accepted" {
            if let Some(scores) = ev.get("scores").and_then(Value::as_array) {
                for (i, s) in scores.iter().enumerate() {
                    if let (Some(v), Some(r)) = (s.as_f64(), self.regimes.get_mut(i))
                        && v > 0.0
                        && v.is_finite()
                    {
                        r.current = v;
                    }
                }
            }
            let tag = self
                .regimes
                .get(idx)
                .map(Regime::tag)
                .unwrap_or_else(|| "ALL".into());
            let (plain, detail) = friendly_change(&knob, &value);
            self.wins.push(Win {
                regime: tag.clone(),
                plain: plain.clone(),
                detail: detail.clone(),
                gain_pct: gain,
            });
            return Some(format!("[win +{gain:.2}%] {plain} ({detail}) [{tag}]"));
        }
        None
    }

    fn on_done(&mut self, ev: &Value) -> Option<String> {
        self.finished = true;
        self.baseline_ready = true;
        let last = self.stages.len().checked_sub(1);
        self.set_stage_at(last, "final", StageState::Done);
        self.evaluated = u64_field(ev, "evaluated") as usize;
        self.skipped = u64_field(ev, "skipped") as usize;
        self.final_saved = ev.get("saved").and_then(Value::as_str).map(String::from);
        self.saved_text = ev
            .get("saved_text")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(String::from);
        if let Some(card) = ev.get("scorecard").and_then(Value::as_array) {
            for (i, row) in card.iter().enumerate() {
                if let Some(r) = self.regimes.get_mut(i) {
                    r.baseline = f64_field(row, "before");
                    r.current = f64_field(row, "after");
                    r.spills = u64_field(row, "spills_after") as usize;
                    let unit = str_field(row, "unit");
                    if !unit.is_empty() {
                        r.unit = unit;
                    }
                }
            }
        }
        None
    }

    fn on_cancelled(&mut self, ev: &Value) -> Option<String> {
        self.finished = true;
        self.evaluated = u64_field(ev, "evaluated") as usize;
        self.skipped = u64_field(ev, "skipped") as usize;
        self.now_action = "Cancelled".into();
        self.now_detail.clear();
        Some(format!(
            "[cancelled] {} tested, {} skipped",
            self.evaluated, self.skipped
        ))
    }

    fn set_stage(&mut self, key: &str, state: StageState) {
        self.set_stage_at(None, key, state);
    }

    fn set_stage_at(&mut self, slot: Option<usize>, key: &str, state: StageState) {
        let len = self.stages.len();
        for (i, s) in self.stages.iter_mut().enumerate() {
            let hit = match slot {
                Some(idx) if idx < len => i == idx,
                _ => s.key == key,
            };
            if hit {
                s.state = state.clone();
            } else if state == StageState::Active && s.state == StageState::Active {
                s.state = StageState::Done;
            }
        }
    }

    /// Computes normalized completion fraction and formatted percentage text.
    pub fn progress_fraction(&self) -> (f64, String) {
        if self.finished {
            return (1.0, "100%".into());
        }
        if let Some(max) = self.max_trials
            && max > 0
        {
            let f = (self.evaluated as f64 / max as f64).clamp(0.0, 0.99);
            return (f, format!("{:>3.0}%", f * 100.0));
        }
        if self.stages.is_empty() {
            return (0.0, "  0%".into());
        }
        let done = self
            .stages
            .iter()
            .filter(|s| s.state == StageState::Done)
            .count() as f64;
        let active = self
            .stages
            .iter()
            .filter(|s| s.state == StageState::Active)
            .count() as f64;
        let f = ((done + active * 0.5) / self.stages.len() as f64).clamp(0.0, 0.99);
        (f, format!("{:>3.0}%", f * 100.0))
    }

    /// Formats per-trial pace and estimated remaining time.
    pub fn eta_summary(&self, elapsed: Duration) -> Option<String> {
        if self.evaluated == 0 {
            return None;
        }
        let per = elapsed.as_secs_f64() / self.evaluated as f64;
        if let Some(max) = self.max_trials
            && max > self.evaluated
        {
            let rem = Duration::from_secs_f64(per * (max - self.evaluated) as f64);
            return Some(format!("{per:.1}s/trial · ETA ~{}", fmt_elapsed(rem)));
        }
        Some(format!("{per:.1}s/trial"))
    }

    /// Formats trial counts, pace, and estimated remaining time.
    pub fn pace_summary(&self, elapsed: Duration) -> String {
        let mut bits = vec![
            format!("{} tested", self.evaluated),
            format!("{} skipped", self.skipped),
            format!("{} wins", self.wins.len()),
        ];
        if let Some(eta) = self.eta_summary(elapsed) {
            bits.push(eta);
        }
        bits.join(" · ")
    }
}

/// Formats an elapsed duration as `Ns`, `NmNNs`, or `NhNNm`.
pub fn fmt_elapsed(d: Duration) -> String {
    let total = d.as_secs();
    match (total / 3600, (total % 3600) / 60, total % 60) {
        (0, 0, s) => format!("{s}s"),
        (0, m, s) => format!("{m}m{s:02}s"),
        (h, m, _) => format!("{h}h{m:02}m"),
    }
}

/// Converts a raw stage key into plain executive English.
pub fn friendly_stage(stage: &str) -> &'static str {
    match stage {
        "baseline" => "Baseline",
        "rules" => "Kernel Selection",
        "launch" => "GPU Scheduling",
        "shape" => "Kernel Shapes",
        "engine" => "Runtime Engine",
        "kept" => "KV Cache",
        "draft" => "Drafter",
        "final" => "Final Check",
        _ => "Tuning",
    }
}

/// Converts a workload regime into a plain-English label.
pub fn friendly_regime(target: &str, streams: usize, prompt_tokens: usize) -> String {
    if target == "prefill" {
        if prompt_tokens >= 1024 && prompt_tokens.is_multiple_of(1024) {
            format!("Prompt Speed ({}K)", prompt_tokens / 1024)
        } else {
            format!("Prompt Speed ({prompt_tokens} tok)")
        }
    } else if streams == 1 {
        "Single-User Reply (C1)".into()
    } else {
        format!("Multi-User Throughput (C{streams})")
    }
}

/// Converts an internal knob into plain English and compact tag.
pub fn friendly_change(knob: &str, value: &str) -> (String, String) {
    let base = knob.split(',').next().unwrap_or(knob);
    let compact = format!("{base}={value}");
    let verb = if value == "false" {
        "Disabled"
    } else {
        "Enabled"
    };
    let plain = match base {
        "barred" => format!("Bypassed slower kernel {value}"),
        "favor" => format!("Prioritized faster kernel {value}"),
        "launch.pdl" => format!("{verb} GPU kernel launch overlap"),
        "launch.graphs" => format!("{verb} CUDA graph capture"),
        "compute" => format!("Tested {value} math precision mode"),
        "kv_dtype" => format!("Tested {value} KV cache precision"),
        _ => match base.split_once(':') {
            Some((k, "warps")) => format!("Tuned GPU warp count on {k}"),
            Some((k, "splits" | "fc1_split_k" | "split_k")) => {
                format!("Tuned parallel splits on {k}")
            }
            Some((k, "min_blocks" | "fp8_min_blocks")) => format!("Tuned GPU occupancy on {k}"),
            Some((k, "bm" | "bn" | "bk" | "tile_rows" | "rtile")) => {
                format!("Tuned tile geometry on {k}")
            }
            Some((k, "unroll")) => format!("Tuned inner loop unroll on {k}"),
            Some((k, "evict" | "load_hint")) => format!("Tuned GPU cache hint on {k}"),
            Some((k, param)) if k.starts_with("draft.") => {
                format!("Tuned drafter parameter {param}")
            }
            Some((k @ ("batch" | "kv" | "spec"), param)) => {
                format!("Tuned runtime {k} policy ({param})")
            }
            Some(("ranks" | "arx_sum" | "grid_sum" | "p2p_sum", param)) => {
                format!("Tuned multi-GPU sync ({param})")
            }
            Some((k, param)) => format!("Tuned {param} on {k}"),
            None => format!("Tuned {base}"),
        },
    };
    (plain, compact)
}

fn parse_regimes(val: Option<&Value>) -> Vec<Regime> {
    let Some(arr) = val.and_then(Value::as_array) else {
        return Vec::new();
    };
    arr.iter()
        .map(|item| {
            let target = str_field(item, "target");
            let streams = u64_field(item, "streams") as usize;
            let prompt_tokens = u64_field(item, "prompt_tokens") as usize;
            Regime {
                title: friendly_regime(&target, streams, prompt_tokens),
                target,
                streams,
                unit: "tok/s".into(),
                baseline: 0.0,
                current: 0.0,
                spills: 0,
            }
        })
        .collect()
}

fn build_stages(val: Option<&Value>) -> Vec<Stage> {
    let mut out = vec![Stage {
        key: "baseline".into(),
        title: friendly_stage("baseline").into(),
        state: StageState::Pending,
    }];
    if let Some(arr) = val.and_then(Value::as_array) {
        for s in arr.iter().filter_map(Value::as_str) {
            out.push(Stage {
                key: s.into(),
                title: friendly_stage(s).into(),
                state: StageState::Pending,
            });
        }
    }
    out.push(Stage {
        key: "final".into(),
        title: friendly_stage("final").into(),
        state: StageState::Pending,
    });
    out
}

fn str_field(v: &Value, key: &str) -> String {
    v.get(key)
        .and_then(Value::as_str)
        .unwrap_or_default()
        .into()
}

fn f64_field(v: &Value, key: &str) -> f64 {
    v.get(key).and_then(Value::as_f64).unwrap_or(0.0)
}

fn u64_field(v: &Value, key: &str) -> u64 {
    v.get(key).and_then(Value::as_u64).unwrap_or(0)
}

fn fmt_value(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => b.to_string(),
        Some(Value::Number(n)) => n.to_string(),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}
