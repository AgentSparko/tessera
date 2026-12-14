//! Live executive Tern block for `tesserax tune`.

use crate::board::uptime;
use crate::tune_state::{StageState, TuneState};
use serde_json::Value;
use std::time::Duration;
use tern_sdk::spans;
use tern_sdk::ui::{self, Column, Node, StatItem, TableRow, TextAlign, TextCell, Token, Tone};

/// Live autotune transcript block updated by `search.js` events.
#[derive(Debug)]
pub(crate) struct Tune {
    started: Duration,
    ended: Option<Duration>,
    aborted: bool,
    state: TuneState,
}

impl Tune {
    /// Creates a new live tune block at `now`.
    pub(crate) fn new(now: Duration) -> Self {
        Self {
            started: now,
            ended: None,
            aborted: false,
            state: TuneState::default(),
        }
    }

    /// Whether the block still ticks elapsed time.
    pub(crate) fn is_live(&self) -> bool {
        !self.state.finished && !self.aborted
    }

    /// Settles an unfinished tune block when the command stops early.
    pub(crate) fn halt(&mut self, now: Duration) {
        if !self.state.finished && !self.aborted {
            self.aborted = true;
            self.ended = Some(now);
        }
    }

    /// Current completion percent for Tern pane status.
    pub(crate) fn percent(&self) -> u8 {
        let (frac, _) = self.state.progress_fraction();
        (frac.clamp(0.0, 1.0) * 100.0).round() as u8
    }

    /// Applies one structured event from `search.js`.
    pub(crate) fn apply(&mut self, ev: &Value, now: Duration) {
        let Some(kind) = ev.get("kind").and_then(Value::as_str) else {
            return;
        };
        if kind == "init" {
            self.started = now;
            self.ended = None;
            self.aborted = false;
        }
        let _ = self.state.apply_event(kind, ev);
        if kind == "done" {
            self.ended = Some(now);
        }
    }

    /// Renders this block using native Tern UI primitives.
    pub(crate) fn view<M>(&self, now: Duration) -> Node<M> {
        let elapsed = self.ended.unwrap_or(now).saturating_sub(self.started);
        let mut col = ui::col().gap("lg").child(self.head_view(elapsed));
        if !self.state.regimes.is_empty() {
            col = col.child(self.stats_view());
        }
        col = col.child(self.guards_view());
        if self.is_live() {
            col = col.child(self.live_card(elapsed));
        }
        if !self.state.wins.is_empty() {
            col = col.child(self.wins_table());
        } else if self.state.finished {
            let msg = format!(
                "Default recipe stayed optimal ({} tested, {} skipped).",
                self.state.evaluated, self.state.skipped
            );
            col = col.child(ui::text(spans![ui::span(msg).style(Token::Muted)]));
        }
        if !self.state.pending.is_empty() {
            col = col.child(self.pending_card());
        }
        if self.state.finished {
            if self.state.final_saved.is_none()
                && let Some(text) = &self.state.saved_text
            {
                col = col.child(
                    ui::card()
                        .head("Winning Recipe Overlay")
                        .child(ui::code(text.trim().to_owned())),
                );
            }
            col = col.child(self.footer_view());
        }
        col.into()
    }

    fn head_view<M>(&self, elapsed: Duration) -> ui::Row<M> {
        let s = &self.state;
        let mut parts = Vec::new();
        if !s.model.is_empty() {
            parts.push(s.model.clone());
        }
        if !s.device.is_empty() {
            parts.push(s.device.clone());
        }
        if s.ranked {
            parts.push("Multi-GPU".into());
        }
        if s.drafted {
            parts.push("Speculative Drafter".into());
        }
        parts.push(uptime(elapsed));
        if s.finished {
            parts.push(format!("{} wins / {} tested", s.wins.len(), s.evaluated));
        }
        let mut title = vec![ui::span("Tessera Autotune").style("title")];
        if !parts.is_empty() {
            title.push(ui::span("  "));
            title.push(ui::span(parts.join(" · ")).style(Token::Muted));
        }
        let badge = if s.finished {
            ui::badge("Complete").tone(Tone::Success)
        } else if self.aborted {
            ui::badge("Stopped").tone(Tone::Warning)
        } else {
            ui::badge("Tuning").tone(Tone::Pending)
        };
        ui::row()
            .justify("between")
            .align("center")
            .child(ui::text(title))
            .child(badge)
    }

    fn stats_view<M>(&self) -> ui::Stats<M> {
        let items: Vec<StatItem> = self
            .state
            .regimes
            .iter()
            .map(|r| {
                if r.baseline <= 0.0 {
                    return StatItem::new(&r.title, "Measuring...").sub("Baseline benchmark");
                }
                let gain = r.gain_pct();
                let sign = if gain >= 0.0 { "+" } else { "" };
                let sub = format!(
                    "{:.1} -> {:.1} ({sign}{gain:.1}%) · {} spills",
                    r.baseline, r.current, r.spills
                );
                let mut item =
                    StatItem::new(&r.title, format!("{:.1} {}", r.current, r.unit_str())).sub(sub);
                if gain >= 0.5 {
                    item = item.tone(Tone::Success);
                } else if gain <= -0.5 {
                    item = item.tone(Tone::Error);
                }
                item
            })
            .collect();
        ui::stats(items)
    }

    fn guards_view<M>(&self) -> ui::Row<M> {
        let g = &self.state.guards;
        let parity = match g.parity_enabled {
            Some(true) => ui::badge("✓ Exact Output Parity").tone(Tone::Success),
            Some(false) => ui::badge("Parity Guard Off").tone(Tone::Warning),
            None => ui::badge("Parity Pending").tone(Tone::Pending),
        };
        let spills = if self.state.baseline_ready {
            ui::badge("✓ Zero New Spills").tone(Tone::Success)
        } else {
            ui::badge("Spill Guard Pending").tone(Tone::Pending)
        };
        let blocked = g.total_blocks();
        let mut row = ui::row().align("center").child(parity).child(spills);
        if blocked > 0 {
            let text = format!(
                "{blocked} blocked ({} spill, {} parity, {} guard)",
                g.spill_blocks, g.parity_blocks, g.regression_blocks
            );
            row = row.child(ui::badge(text).tone(Tone::Warning));
        }
        row
    }

    fn live_card<M>(&self, elapsed: Duration) -> ui::Card<M> {
        let s = &self.state;
        let (frac, pct) = s.progress_fraction();
        let mut col = ui::col();
        if !s.stages.is_empty() {
            let mut row = ui::row().align("center");
            for st in &s.stages {
                let badge = match st.state {
                    StageState::Done => ui::badge(format!("✓ {}", st.title)).tone(Tone::Success),
                    StageState::Active => ui::badge(format!("▶ {}", st.title)).tone(Tone::Pending),
                    StageState::Pending => ui::badge(st.title.clone()),
                };
                row = row.child(badge);
            }
            col = col.child(row);
        }
        col = col.child(ui::progress().value(frac));
        let pace = format!("{} · {}", pct.trim(), s.pace_summary(elapsed));
        col = col.child(ui::text(spans![ui::span(pace).style(Token::Muted)]));
        let mut now_spans = vec![ui::span(s.action_text().to_owned())];
        if !s.now_detail.is_empty() {
            now_spans.push(ui::span("  "));
            now_spans.push(ui::span(s.now_detail.clone()).style(Token::Mono));
        }
        col = col.child(ui::text(now_spans));
        ui::card().head("Pipeline & Progress").child(col)
    }

    fn wins_table<M>(&self) -> Node<M> {
        let s = &self.state;
        let mut table = ui::table()
            .col(Column::new("gain", "Gain").align(TextAlign::End).mono(true))
            .col(Column::new("regime", "Workload"))
            .col(Column::new("change", "Change").grow(1.0))
            .col(Column::new("knob", "Knob").mono(true));
        let mut list = s.wins.clone();
        if s.finished {
            list.sort_by(|a, b| b.gain_pct.total_cmp(&a.gain_pct));
            list.truncate(10);
        } else if list.len() > 5 {
            list = list.split_off(list.len() - 5);
        }
        for (i, w) in list.iter().enumerate() {
            let row = TableRow::new(format!("win{i}"))
                .cell("gain", TextCell::new(format!("+{:.1}%", w.gain_pct)))
                .cell("regime", TextCell::new(&w.regime))
                .cell("change", TextCell::new(&w.plain))
                .cell("knob", TextCell::new(&w.detail));
            table = table.row(row);
        }
        table.into()
    }

    fn pending_card<M>(&self) -> ui::Card<M> {
        let mut col = ui::col();
        for item in &self.state.pending {
            let line = spans![
                ui::span(format!("+{:.1}% ", item.gain_pct)).style(Token::Warning),
                ui::span(item.plain.clone()),
                ui::span(format!(" ({}) — run KL/quality gate", item.detail)).style(Token::Muted),
            ];
            col = col.child(ui::text(line));
        }
        ui::card()
            .head(format!("Needs Quality Gate ({})", self.state.pending.len()))
            .tone(Tone::Warning)
            .child(col)
    }

    fn footer_view<M>(&self) -> ui::Kv<M> {
        let s = &self.state;
        let mut kv = ui::kv();
        if let Some(path) = &s.final_saved {
            kv = kv.item("Recipe", ui::span(path.clone()).style(Token::Path));
        } else if let Some(path) = &s.output_path {
            kv = kv.item("Target", ui::span(path.clone()).style(Token::Path));
        } else {
            kv = kv.item("Recipe", "Preview run (pass --output to save)");
        }
        kv.item(
            "Next",
            "Gate weight precision & KV separately. Pass --verbose for raw tables.",
        )
    }
}
