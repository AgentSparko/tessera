//! Executive terminal dashboard fallback for `tesserax tune`.

use serde_json::Value;
use std::fmt::Write as _;
use std::io::{IsTerminal, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tessera_tern::tune_state::{
    PendingGate, Regime, Stage, StageState, TuneState, Win, fmt_elapsed,
};

/// Live executive dashboard state and terminal writer.
pub(crate) struct Dashboard {
    tty: bool,
    color: bool,
    width: usize,
    height: usize,
    started: Instant,
    drawn_lines: usize,
    pub(crate) state: TuneState,
}

impl Dashboard {
    /// Connects to stderr, adapting width and height to the terminal.
    pub(crate) fn stdio() -> Self {
        let tty = std::io::stderr().is_terminal();
        let (cols, rows) = if tty { detect_size() } else { (88, 40) };
        Self::new_sized(tty, tty, cols, rows)
    }

    /// Creates a dashboard with explicit display settings.
    #[cfg(test)]
    pub(crate) fn new(tty: bool, color: bool, width: usize) -> Self {
        Self::new_sized(tty, color, width, 40)
    }

    /// Creates a dashboard with explicit width and height bounds.
    pub(crate) fn new_sized(tty: bool, color: bool, width: usize, height: usize) -> Self {
        Self {
            tty,
            color,
            width: width.clamp(42, 120),
            height: height.clamp(14, 200),
            started: Instant::now(),
            drawn_lines: 0,
            state: TuneState::default(),
        }
    }

    /// Processes one structured event emitted by `search.js`.
    pub(crate) fn handle(&mut self, ev: &Value) {
        let Some(kind) = ev.get("kind").and_then(Value::as_str) else {
            return;
        };
        if kind == "init" {
            self.started = Instant::now();
        }
        let log_line = self.apply_event(kind, ev);
        if self.tty {
            if kind == "done" {
                self.flush_final_tty();
            } else {
                self.flush_live_tty();
            }
        } else if let Some(line) = log_line {
            let mut out = std::io::stderr().lock();
            let _ = writeln!(out, "{line}");
            let _ = out.flush();
        }
    }

    /// Updates state and returns an optional non-TTY summary line.
    pub(crate) fn apply_event(&mut self, kind: &str, ev: &Value) -> Option<String> {
        let line = self.state.apply_event(kind, ev);
        if kind == "done" {
            return Some(self.render_summary(self.width, false));
        }
        line
    }

    fn flush_live_tty(&mut self) {
        let frame = render_live_bounded(
            &self.state,
            self.width,
            self.height,
            self.color,
            self.started.elapsed(),
        );
        let mut out = std::io::stderr().lock();
        if self.drawn_lines > 0 {
            let _ = write!(out, "\x1b[{}A\r\x1b[J", self.drawn_lines);
        }
        let _ = write!(out, "{frame}");
        let _ = out.flush();
        self.drawn_lines = frame.lines().count();
    }

    fn flush_final_tty(&mut self) {
        let summary = self.render_summary(self.width, self.color);
        let mut out = std::io::stderr().lock();
        if self.drawn_lines > 0 {
            let _ = write!(out, "\x1b[{}A\r\x1b[J", self.drawn_lines);
            self.drawn_lines = 0;
        }
        let _ = writeln!(out, "{summary}");
        let _ = out.flush();
    }

    /// Renders one live executive dashboard frame.
    #[cfg(test)]
    pub(crate) fn render_frame(&self, width: usize, color: bool, elapsed: Duration) -> String {
        render_live_bounded(&self.state, width, self.height, color, elapsed)
    }

    /// Renders the final executive summary card with current elapsed time.
    pub(crate) fn render_summary(&self, width: usize, color: bool) -> String {
        render_done(&self.state, width, color, self.started.elapsed())
    }

    /// Renders the final executive summary card with explicit elapsed time.
    #[cfg(test)]
    pub(crate) fn render_summary_at(&self, width: usize, color: bool, elapsed: Duration) -> String {
        render_done(&self.state, width, color, elapsed)
    }
}

fn tty_stdin() -> Stdio {
    std::fs::File::open("/dev/tty")
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::inherit())
}

fn detect_size() -> (usize, usize) {
    if let Some((rows, cols)) = Command::new("stty")
        .arg("size")
        .stdin(tty_stdin())
        .stderr(Stdio::inherit())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| {
            let mut it = s.split_whitespace();
            let r = it.next()?.parse::<usize>().ok()?;
            let c = it.next()?.parse::<usize>().ok()?;
            Some((r, c))
        })
    {
        return (cols.clamp(42, 120), rows.clamp(14, 200));
    }
    let tput = |cap: &str| {
        Command::new("tput")
            .arg(cap)
            .stdin(tty_stdin())
            .stderr(Stdio::inherit())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<usize>().ok())
    };
    let cols = tput("cols").map(|c| c.clamp(42, 120)).unwrap_or(88);
    let rows = tput("lines").map(|r| r.clamp(14, 200)).unwrap_or(40);
    (cols, rows)
}

/// Braille spinner frames for live trial feedback.
const SPINNER: [&str; 8] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧"];

/// ANSI styles that collapse to empty strings without color.
#[derive(Clone, Copy)]
pub(crate) struct Palette {
    pub r: &'static str,
    pub b: &'static str,
    pub d: &'static str,
    pub c: &'static str,
    pub g: &'static str,
    pub y: &'static str,
    pub e: &'static str,
    pub l: &'static str,
}

impl Palette {
    pub(crate) fn of(on: bool) -> Self {
        if on {
            Self {
                r: "\x1b[0m",
                b: "\x1b[1m",
                d: "\x1b[2m",
                c: "\x1b[36m",
                g: "\x1b[32m",
                y: "\x1b[33m",
                e: "\x1b[31m",
                l: "\x1b[34m",
            }
        } else {
            Self {
                r: "",
                b: "",
                d: "",
                c: "",
                g: "",
                y: "",
                e: "",
                l: "",
            }
        }
    }
}

/// Renders one live dashboard frame bounded to `height - 2` rows.
pub(crate) fn render_live_bounded(
    ui: &TuneState,
    width: usize,
    height: usize,
    color: bool,
    elapsed: Duration,
) -> String {
    let w = width.clamp(42, 120);
    let max_rows = height.saturating_sub(2).max(8);
    let compact = w < 86;
    let p = Palette::of(color);
    let status = if ui.finished {
        if compact {
            format!("{}✓ DONE{}", p.g, p.r)
        } else {
            format!("{}✓ COMPLETE{}", p.g, p.r)
        }
    } else {
        format!("{}● TUNING{}", p.c, p.r)
    };
    let right = if compact {
        format!("{}{}{}", p.d, fmt_elapsed(elapsed), p.r)
    } else {
        format!("{}{} elapsed{}", p.d, fmt_elapsed(elapsed), p.r)
    };
    let mut out = String::new();
    push_header(ui, &mut out, w - 2, p.c, &status, &right, p, compact);

    let mut speed = String::new();
    let _ = writeln!(speed, "\n {}SPEEDUP SO FAR{}", p.b, p.r);
    if ui.regimes.is_empty() {
        let _ = writeln!(speed, " {}Measuring baseline workloads...{}", p.d, p.r);
    } else {
        for r in &ui.regimes {
            push_regime(&mut speed, r, w, compact, p);
        }
    }
    let mut guards = String::new();
    push_guards(&mut guards, ui, w, compact, p);
    let mut pipeline = String::new();
    push_pipeline(&mut pipeline, &ui.stages, w, compact, p);
    let mut progress = String::new();
    push_progress(ui, &mut progress, w, compact, elapsed, p);
    let mut now = String::new();
    push_now(ui, &mut now, w, compact, p);

    let tail_rows = progress.lines().count() + now.lines().count();
    let mut used = out.lines().count();
    if used + speed.lines().count() + tail_rows <= max_rows {
        out.push_str(&speed);
        used = out.lines().count();
        for section in [&guards, &pipeline] {
            let add = section.lines().count();
            if add > 0 && used + add + tail_rows <= max_rows {
                out.push_str(section);
                used += add;
            }
        }
        out.push_str(&progress);
        out.push_str(&now);
    } else {
        let mut mini = String::new();
        push_regimes_dense(&mut mini, ui, w, p);
        if used + mini.lines().count() + tail_rows <= max_rows {
            out.push_str(&mini);
            out.push_str(&progress);
            out.push_str(&now);
        } else if used + tail_rows <= max_rows {
            out.push_str(&progress);
            out.push_str(&now);
        } else {
            out.push_str(&progress);
        }
    }

    let room = max_rows.saturating_sub(out.lines().count() + 2);
    if room > 0 {
        let _ = writeln!(out, "\n {}WINS LOCKED IN ({}){}", p.b, ui.wins.len(), p.r);
        if ui.wins.is_empty() {
            let _ = writeln!(
                out,
                " {}{}{}",
                p.d,
                truncate("Searching for verified speedups above +0.5%...", w - 1),
                p.r
            );
        } else {
            let max_wins = room.min(5);
            let start = ui.wins.len().saturating_sub(max_wins);
            push_wins(&mut out, &ui.wins[start..], w, compact, p);
        }
    }
    cap_lines(&mut out, max_rows);
    out
}

fn push_regimes_dense(out: &mut String, ui: &TuneState, width: usize, p: Palette) {
    if ui.regimes.is_empty() {
        return;
    }
    let _ = writeln!(out);
    for r in &ui.regimes {
        let tag = r.tag();
        let line = if r.baseline > 0.0 {
            let gain = r.gain_pct();
            let sign = if gain >= 0.0 { "+" } else { "" };
            format!(
                "{tag:<7} {:.1} -> {:.1} {} ({sign}{gain:.1}%)",
                r.baseline,
                r.current,
                r.unit_str()
            )
        } else {
            format!("{tag:<7} pending...")
        };
        let _ = writeln!(out, " {}{}{}", p.b, truncate(&line, width - 1), p.r);
    }
}

fn cap_lines(out: &mut String, max_rows: usize) {
    if out.lines().count() <= max_rows {
        return;
    }
    let kept: Vec<&str> = out.lines().take(max_rows).collect();
    *out = format!("{}\n", kept.join("\n"));
}

/// Renders the final executive summary card when tuning finishes.
pub(crate) fn render_done(ui: &TuneState, width: usize, color: bool, elapsed: Duration) -> String {
    let w = width.clamp(42, 120);
    let compact = w < 86;
    let p = Palette::of(color);
    let mut out = String::new();
    let status = if compact {
        format!("{}✓ DONE{}", p.g, p.r)
    } else {
        format!("{}✓ COMPLETE{}", p.g, p.r)
    };
    let right = if compact {
        format!(
            "{}{} · {}w/{}{}",
            p.d,
            fmt_elapsed(elapsed),
            ui.wins.len(),
            ui.evaluated,
            p.r
        )
    } else {
        format!(
            "{}{} · {} wins / {} tested{}",
            p.d,
            fmt_elapsed(elapsed),
            ui.wins.len(),
            ui.evaluated,
            p.r
        )
    };
    push_header(ui, &mut out, w - 2, p.g, &status, &right, p, compact);

    let _ = writeln!(out, "\n {}EXECUTIVE SCORECARD{}", p.b, p.r);
    for r in &ui.regimes {
        push_regime(&mut out, r, w, compact, p);
    }
    push_guards(&mut out, ui, w, compact, p);

    if ui.wins.is_empty() {
        let msg = format!(
            "Default recipe stayed optimal ({} tested, {} skipped).",
            ui.evaluated, ui.skipped
        );
        let _ = writeln!(out, "\n {}RESULT{}  {}", p.b, p.r, truncate(&msg, w - 10));
    } else {
        let _ = writeln!(out, "\n {}CHANGES APPLIED ({}){}", p.b, ui.wins.len(), p.r);
        let mut ranked = ui.wins.clone();
        ranked.sort_by(|a, b| b.gain_pct.total_cmp(&a.gain_pct));
        push_wins(&mut out, &ranked[..ranked.len().min(10)], w, compact, p);
        if ranked.len() > 10 {
            let _ = writeln!(
                out,
                " {}... and {} more smaller gains applied{}",
                p.d,
                ranked.len() - 10,
                p.r
            );
        }
    }

    push_pending(&mut out, &ui.pending, w, compact, p);
    push_footer(ui, &mut out, w, compact, p);
    out
}

#[allow(clippy::too_many_arguments)]
fn push_header(
    ui: &TuneState,
    out: &mut String,
    inner: usize,
    accent: &str,
    status: &str,
    right: &str,
    p: Palette,
    compact: bool,
) {
    let gap = if compact { "  " } else { "   " };
    let left = format!("{}{accent}TESSERA AUTOTUNE{}{gap}{status}", p.b, p.r);
    let meta = header_meta(ui, compact);
    let shown = truncate(&meta, inner.saturating_sub(2));
    let top_pad = inner.saturating_sub(visible_len(&left) + visible_len(right) + 2);
    let sub_pad = inner.saturating_sub(visible_len(&shown) + 2);
    let _ = writeln!(out, "{accent}╭{}╮{}", "─".repeat(inner), p.r);
    let _ = writeln!(
        out,
        "{accent}│{} {left}{}{right} {accent}│{}",
        p.r,
        " ".repeat(top_pad),
        p.r
    );
    let _ = writeln!(
        out,
        "{accent}│{} {}{shown}{}{} {accent}│{}",
        p.r,
        p.d,
        p.r,
        " ".repeat(sub_pad),
        p.r
    );
    let _ = writeln!(out, "{accent}╰{}╯{}", "─".repeat(inner), p.r);
}

fn header_meta(ui: &TuneState, compact: bool) -> String {
    let mut parts = Vec::new();
    if !ui.model.is_empty() {
        parts.push(ui.model.clone());
    }
    if !ui.device.is_empty() {
        let dev = if compact {
            ui.device.trim_start_matches("NVIDIA ").to_string()
        } else {
            ui.device.clone()
        };
        parts.push(dev);
    }
    if ui.ranked {
        parts.push("Multi-GPU".into());
    }
    if ui.drafted {
        parts.push(
            if compact {
                "Drafter"
            } else {
                "Speculative Drafter"
            }
            .into(),
        );
    }
    if let Some(path) = &ui.output_path {
        let shown = if compact {
            path.rsplit('/').next().unwrap_or(path)
        } else {
            path.as_str()
        };
        parts.push(format!("-> {shown}"));
    }
    parts.join(" · ")
}

fn push_regime(out: &mut String, r: &Regime, width: usize, compact: bool, p: Palette) {
    if r.baseline <= 0.0 {
        let title = if compact {
            compact_regime_title(r)
        } else {
            r.title.clone()
        };
        let label_w = if compact {
            width.saturating_sub(15).max(12)
        } else {
            26
        };
        let _ = writeln!(
            out,
            " {:<label_w$} {}Measuring...{}",
            truncate(&title, label_w),
            p.d,
            p.r
        );
        return;
    }
    let gain = r.gain_pct();
    let tone = if gain >= 0.5 {
        p.g
    } else if gain <= -0.5 {
        p.e
    } else {
        p.d
    };
    let sign = if gain >= 0.0 { "+" } else { "" };
    let frac = (gain.max(0.0) / 15.0).clamp(0.0, 1.0);
    let spills = if r.spills == 0 {
        format!("{}0 spills{}", p.d, p.r)
    } else {
        format!("{}{} spills{}", p.y, r.spills, p.r)
    };
    if compact {
        let bar = render_bar(frac, 10, tone, p);
        let label_w = width.saturating_sub(19).max(12);
        let title = compact_regime_title(r);
        let _ = writeln!(
            out,
            " {:<label_w$} {bar} {tone}{sign}{:>4.1}%{}",
            truncate(&title, label_w),
            gain,
            p.r
        );
        let _ = writeln!(
            out,
            "   {}{:.1} -> {:.1} {}{} · {spills}",
            p.d,
            r.baseline,
            r.current,
            r.unit_str(),
            p.r
        );
        return;
    }
    let bar = render_bar(frac, 12, tone, p);
    let _ = writeln!(
        out,
        " {:<26} {:>7.1} -> {:>7.1} {:<6} {bar} {tone}{sign}{:>5.1}%{}  {spills}",
        truncate(&r.title, 26),
        r.baseline,
        r.current,
        r.unit_str(),
        gain,
        p.r
    );
}

fn compact_regime_title(r: &Regime) -> String {
    if r.target == "prefill" {
        r.title.clone()
    } else if r.streams == 1 {
        "Single-User (C1)".into()
    } else {
        format!("Multi-User (C{})", r.streams)
    }
}

fn push_guards(out: &mut String, ui: &TuneState, width: usize, compact: bool, p: Palette) {
    let g = &ui.guards;
    let parity = match g.parity_enabled {
        Some(true) if compact => format!("{}✓ Exact Parity{}", p.g, p.r),
        Some(true) => format!("{}✓ Exact Output Parity{}", p.g, p.r),
        Some(false) => format!("{}○ Parity Guard Off{}", p.y, p.r),
        None => format!("{}· Parity Pending{}", p.d, p.r),
    };
    let spills = if !ui.baseline_ready {
        format!("{}· Spill Guard Pending{}", p.d, p.r)
    } else if compact {
        format!("{}✓ 0 New Spills{}", p.g, p.r)
    } else {
        format!("{}✓ Zero New Spills{}", p.g, p.r)
    };
    let blocked = g.total_blocks();
    let stops = if blocked == 0 {
        format!("{}0 blocked{}", p.d, p.r)
    } else {
        format!(
            "{}{} blocked ({} spill, {} parity, {} guard){}",
            p.y, blocked, g.spill_blocks, g.parity_blocks, g.regression_blocks, p.r
        )
    };
    if compact {
        let _ = writeln!(out, "\n {}SAFETY GUARDS{}", p.b, p.r);
        let _ = writeln!(out, " {parity} · {spills}");
        let _ = writeln!(out, " {stops}");
        return;
    }
    let one = format!("{parity}   {spills}   {stops}");
    if 16 + visible_len(&one) <= width {
        let _ = writeln!(out, "\n {}SAFETY GUARDS{}  {one}", p.b, p.r);
    } else {
        let _ = writeln!(out, "\n {}SAFETY GUARDS{}  {parity}   {spills}", p.b, p.r);
        let _ = writeln!(out, "                 {stops}");
    }
}

fn push_pipeline(out: &mut String, stages: &[Stage], width: usize, compact: bool, p: Palette) {
    let sep = if compact { " · " } else { " -> " };
    let tokens: Vec<String> = stages
        .iter()
        .map(|s| {
            let label = if compact {
                short_stage(&s.key, &s.title)
            } else {
                s.title.as_str()
            };
            match s.state {
                StageState::Done => format!("{}[✓] {label}{}", p.g, p.r),
                StageState::Active => format!("{}{}[▶] {label}{}", p.b, p.c, p.r),
                StageState::Pending => format!("{}[ ] {label}{}", p.d, p.r),
            }
        })
        .collect();
    if compact {
        let done = stages
            .iter()
            .filter(|s| s.state == StageState::Done)
            .count();
        let _ = writeln!(
            out,
            "\n {}PIPELINE{} {}({done}/{}){}",
            p.b,
            p.r,
            p.d,
            stages.len(),
            p.r
        );
        push_wrapped(out, " ", " ", &tokens, sep, width);
    } else {
        let _ = writeln!(out);
        push_wrapped(
            out,
            &format!(" {}PIPELINE{}  ", p.b, p.r),
            "           ",
            &tokens,
            sep,
            width,
        );
    }
}

fn push_wrapped(
    out: &mut String,
    first_prefix: &str,
    cont_prefix: &str,
    items: &[String],
    sep: &str,
    width: usize,
) {
    let mut line = String::from(first_prefix);
    let mut len = visible_len(first_prefix);
    let mut has_item = false;
    let sep_len = visible_len(sep);
    for item in items {
        let ilen = visible_len(item);
        let add = if has_item { sep_len + ilen } else { ilen };
        if has_item && len + add > width {
            let _ = writeln!(out, "{line}");
            line = String::from(cont_prefix);
            len = visible_len(cont_prefix);
            has_item = false;
        }
        if has_item {
            line.push_str(sep);
            len += sep_len;
        }
        line.push_str(item);
        len += ilen;
        has_item = true;
    }
    let _ = writeln!(out, "{line}");
}

fn push_progress(
    ui: &TuneState,
    out: &mut String,
    width: usize,
    compact: bool,
    elapsed: Duration,
    p: Palette,
) {
    let (frac, pct) = ui.progress_fraction();
    if compact {
        let slots = width.saturating_sub(17).clamp(12, 24);
        let bar = render_bar(frac, slots, p.c, p);
        let _ = writeln!(out, "\n {}PROGRESS{}  {bar} {pct}", p.b, p.r);
        let _ = writeln!(
            out,
            " {}{} tested · {} skipped · {} wins{}",
            p.d,
            ui.evaluated,
            ui.skipped,
            ui.wins.len(),
            p.r
        );
        if let Some(eta) = ui.eta_summary(elapsed) {
            let _ = writeln!(out, " {}{eta}{}", p.d, p.r);
        }
        return;
    }
    let bar = render_bar(frac, 14, p.c, p);
    let pace = ui.pace_summary(elapsed);
    let _ = writeln!(
        out,
        " {}PROGRESS{}  {bar}  {pct}  {}{}{}",
        p.b,
        p.r,
        p.d,
        truncate(&pace, width.saturating_sub(33)),
        p.r
    );
}

fn push_now(ui: &TuneState, out: &mut String, width: usize, compact: bool, p: Palette) {
    let spin = SPINNER[ui.tick % SPINNER.len()];
    let action = ui.action_text();
    if compact {
        let act = truncate(action, width.saturating_sub(8));
        let _ = writeln!(out, "\n {}NOW{}  {}{spin}{} {act}", p.b, p.r, p.c, p.r);
        if !ui.now_detail.is_empty() {
            let det = truncate(&ui.now_detail, width.saturating_sub(7));
            let _ = writeln!(out, "     {}({det}){}", p.d, p.r);
        }
        return;
    }
    let tail_len = if ui.now_detail.is_empty() {
        0
    } else {
        ui.now_detail.chars().count() + 4
    };
    let budget = width.saturating_sub(13 + tail_len).max(20);
    let act = truncate(action, budget);
    let det_room = width.saturating_sub(13 + act.chars().count() + 4);
    if !ui.now_detail.is_empty() && det_room >= 8 {
        let det = truncate(&ui.now_detail, det_room);
        let _ = writeln!(
            out,
            " {}NOW{}       {}{spin}{} {act}  {}({det}){}",
            p.b, p.r, p.c, p.r, p.d, p.r
        );
    } else {
        let _ = writeln!(out, " {}NOW{}       {}{spin}{} {act}", p.b, p.r, p.c, p.r);
    }
}

fn push_wins(out: &mut String, wins: &[Win], width: usize, compact: bool, p: Palette) {
    for win in wins {
        if compact {
            let tag = format!("[{}]", win.regime);
            let prefix_len = 1 + 6 + 1 + tag.chars().count() + 1;
            let text = truncate(&win.plain, width.saturating_sub(prefix_len));
            let _ = writeln!(
                out,
                " {}+{:>4.1}%{} {}{tag}{} {text}",
                p.g, win.gain_pct, p.r, p.l, p.r
            );
            continue;
        }
        let tag = format!("[{}]", win.regime);
        let fixed = 1 + 7 + 2 + 1 + tag.chars().count();
        let detail = format!(" ({})", win.detail);
        let total = fixed + win.plain.chars().count() + detail.chars().count();
        if total <= width {
            let _ = writeln!(
                out,
                " {}+{:>5.1}%{}  {} {}({}){} {}{tag}{}",
                p.g, win.gain_pct, p.r, win.plain, p.d, win.detail, p.r, p.l, p.r
            );
        } else {
            let text = truncate(&win.plain, width.saturating_sub(fixed));
            let _ = writeln!(
                out,
                " {}+{:>5.1}%{}  {text} {}{tag}{}",
                p.g, win.gain_pct, p.r, p.l, p.r
            );
        }
    }
}

fn push_pending(
    out: &mut String,
    pending: &[PendingGate],
    width: usize,
    compact: bool,
    p: Palette,
) {
    if pending.is_empty() {
        return;
    }
    let _ = writeln!(
        out,
        "\n {}NEEDS QUALITY GATE ({}){}",
        p.y,
        pending.len(),
        p.r
    );
    for item in pending {
        if compact {
            let text = truncate(&format!("{} (KL gate)", item.plain), width - 8);
            let _ = writeln!(out, " {}+{:>4.1}%{} {text}", p.y, item.gain_pct, p.r);
        } else {
            let suffix = format!(" ({}): run KL/quality check", item.detail);
            let body = truncate(&format!("{}{suffix}", item.plain), width - 10);
            let _ = writeln!(out, " {}+{:>5.1}%{}  {body}", p.y, item.gain_pct, p.r);
        }
    }
}

fn push_footer(ui: &TuneState, out: &mut String, width: usize, compact: bool, p: Palette) {
    if compact {
        if let Some(path) = &ui.final_saved {
            let shown = truncate(path, width.saturating_sub(20));
            let _ = writeln!(
                out,
                "\n {}RECIPE{}  {}✓ Saved: {shown}{}",
                p.b, p.r, p.g, p.r
            );
        } else {
            let _ = writeln!(
                out,
                "\n {}RECIPE{}  {}Preview (pass --output){}",
                p.b, p.r, p.d, p.r
            );
        }
        let _ = writeln!(
            out,
            " {}NEXT{}    Gate precision/KV ({}--verbose{})",
            p.d, p.r, p.c, p.r
        );
    } else {
        let _ = write!(out, "\n {}RECIPE{}", p.b, p.r);
        if let Some(path) = &ui.final_saved {
            let shown = truncate(path, width.saturating_sub(34));
            let _ = writeln!(out, "  {}✓ Saved finished recipe to {shown}{}", p.g, p.r);
        } else {
            let _ = writeln!(
                out,
                "  {}Preview run (pass --output recipe.toml to save to disk){}",
                p.d, p.r
            );
        }
        let _ = writeln!(
            out,
            " {}NEXT{}    Gate weight precision & KV separately. Pass {}--verbose{} for raw tables.",
            p.d, p.r, p.c, p.r
        );
    }
}

fn short_stage<'a>(key: &str, fallback: &'a str) -> &'a str {
    match key {
        "baseline" => "Base",
        "rules" => "Kernels",
        "launch" => "Sched",
        "shape" => "Shapes",
        "engine" => "Engine",
        "kept" => "KV",
        "draft" => "Draft",
        "final" => "Final",
        _ => fallback,
    }
}

fn render_bar(frac: f64, slots: usize, fill_color: &str, p: Palette) -> String {
    let filled = ((frac.clamp(0.0, 1.0) * slots as f64).round() as usize).min(slots);
    let empty = slots - filled;
    format!(
        "{fill_color}{}{}{}{}",
        "█".repeat(filled),
        p.d,
        "░".repeat(empty),
        p.r
    )
}

/// Counts printed characters excluding ANSI escape sequences.
pub(crate) fn visible_len(s: &str) -> usize {
    let mut n = 0;
    let mut esc = false;
    for ch in s.chars() {
        if esc {
            esc = ch != 'm';
            continue;
        }
        if ch == '\x1b' {
            esc = true;
            continue;
        }
        n += 1;
    }
    n
}

fn truncate(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    if max_chars < 4 {
        return s.chars().take(max_chars).collect();
    }
    let head: String = s.chars().take(max_chars - 3).collect();
    format!("{head}...")
}
