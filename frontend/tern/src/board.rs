//! The serve page's view.

use crate::Msg;
use crate::page::{Filter, Page, Phase, Tab, phase};
use std::time::Duration;
use tern_sdk::ui::{
    self, Bound, Column, Extent, Node, StatItem, TableRow, Text, TextAlign, TextCell, Tone,
};
use tern_sdk::{View, nodes, spans};
use tessera_engine::metrics::{HISTOGRAMS, Kind, REGISTRIES};
use tessera_tasks::api::watch::{End, Run};

/// One metric by name. Missing names are a bug.
pub(crate) fn metric(name: &str) -> u64 {
    REGISTRIES
        .iter()
        .flat_map(|r| r.metrics.iter())
        .find(|m| m.name == name)
        .unwrap_or_else(|| panic!("missing metric {name}"))
        .get()
}

/// A duration as `1h 2m`, `3m 4s` or `5s`.
pub(crate) fn uptime(d: Duration) -> String {
    let secs = d.as_secs();
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h}h {m}m")
    } else if m > 0 {
        format!("{m}m {s}s")
    } else {
        format!("{s}s")
    }
}

/// The page. `load` holds steps since open.
pub(crate) fn view(page: &Page, load: Vec<Node<Msg>>, now: Duration) -> View<Msg> {
    let main = nodes![
        head(page, now),
        stats(page).key("stats"),
        nav(page),
        body(page, load)
    ];
    let mut dock: Vec<Node<Msg>> = Vec::new();
    if let Some(name) = &page.confirm {
        dock.push(confirm(name).into());
    }
    dock.push(legend().into());
    View::new().main(main).dock(dock)
}

/// The head row with status badge.
fn head(page: &Page, now: Duration) -> ui::Row<Msg> {
    let up = uptime(now.saturating_sub(page.start));
    let mut spans = vec![ui::span("tesserax").style("title"), ui::span("  ")];
    if let Some(model) = &page.model {
        spans.push(ui::span(model.clone()).style("muted"));
        spans.push(ui::span(" · ").style("muted"));
    }
    if let Some(addr) = &page.addr {
        spans.push(ui::span(addr.to_string()).style("muted"));
        spans.push(ui::span(" · ").style("muted"));
    }
    spans.push(ui::span(format!("up {up}")).style("muted"));
    let badge = if page.model.is_some() {
        ui::badge("Ready").tone(Tone::Success)
    } else {
        ui::badge("Loading").tone(Tone::Pending)
    };
    ui::row()
        .key("head")
        .justify("between")
        .align("center")
        .child(ui::text(spans).key("title"))
        .child(badge.key("status"))
}

/// Requests the model routes took.
pub(crate) fn served() -> u64 {
    let mut total = 0;
    if let Some(api) = REGISTRIES.iter().find(|r| r.name == "api") {
        for m in api.metrics.iter() {
            if m.kind == Kind::Counter && m.name.ends_with("_requests_total") {
                total += m.get();
            }
        }
    }
    total
}

/// The stats strip: requests, throughput, errors, KV rows.
fn stats(page: &Page) -> ui::Stats<Msg> {
    let requests = served();
    let running = metric("tessera:requests_running");
    let waiting = metric("tessera:requests_waiting");
    let tokens = metric("tessera:generation_tokens_total");
    let client = metric("tessera:http_client_errors_total");
    let server = metric("tessera:http_server_errors_total");
    let cache = metric("vllm:kv_cache_size_tokens");
    let active = metric("vllm:kv_active_tokens");
    let hits = metric("tessera:kv_hits_total");
    let mut errors = StatItem::new("Errors", format!("{}", client + server))
        .sub(format!("{client} client · {server} server"));
    if server > 0 {
        errors = errors.tone(Tone::Error);
    }
    ui::stats([
        StatItem::new("Requests", format!("{requests}"))
            .sub(format!("{running} running · {waiting} waiting")),
        StatItem::new("Throughput", format!("{:.1} tok/s", page.rate()))
            .sub(format!("{tokens} tokens")),
        errors,
        StatItem::new("KV rows", format!("{cache}")).sub(format!("{active} active · {hits} hits")),
    ])
}

/// The tabs strip.
fn nav(page: &Page) -> ui::Tabs<Msg> {
    ui::tabs()
        .key("nav")
        .variant("underline")
        .active(page.tab.id())
        .tab(
            Tab::Requests.id(),
            spans![
                "Requests ",
                ui::span(page.runs.len().to_string()).style("muted")
            ],
        )
        .tab(Tab::Load.id(), "Load")
        .tab(Tab::Metrics.id(), "Metrics")
        .on_select(|id| Msg::Tab(id.into()))
}

/// The active tab's body, keyed by the tab.
fn body(page: &Page, load: Vec<Node<Msg>>) -> Node<Msg> {
    let node: Node<Msg> = match page.tab {
        Tab::Requests => requests_body(page).into(),
        Tab::Load => load_body(load).into(),
        Tab::Metrics => metrics_body().into(),
    };
    node.key(page.tab.id())
}

/// Requests: a toolbar and the table beside its detail card.
fn requests_body(page: &Page) -> ui::Row<Msg> {
    let toolbar = ui::row()
        .key("bar")
        .justify("between")
        .align("center")
        .child(ui::text(ui::span("Newest first").style("muted")).key("about"))
        .child(
            ui::tabs()
                .key("filter")
                .variant("segmented")
                .active(page.filter.id())
                .tab(Filter::All.id(), "All")
                .tab(Filter::Active.id(), "Active")
                .tab(Filter::Failed.id(), "Failed")
                .on_select(|id| Msg::Filter(id.into())),
        );
    let mut table = ui::table()
        .key("table")
        .selectable(true)
        .empty(match page.filter {
            Filter::All => "No requests yet",
            Filter::Active => "No active requests",
            Filter::Failed => "No failed requests",
        })
        .on_select(|id| Msg::Row(id.into()))
        .col(
            Column::new("request", "Request")
                .grow(1.0)
                .priority(9.0)
                .truncate("middle")
                .mono(true),
        )
        .col(Column::new("state", "State").priority(8.0))
        .col(
            Column::new("tokens", "Tokens")
                .align(TextAlign::End)
                .mono(true)
                .priority(6.0),
        )
        .col(
            Column::new("speed", "Speed")
                .align(TextAlign::End)
                .mono(true)
                .priority(4.0),
        )
        .col(
            Column::new("time", "Time")
                .align(TextAlign::End)
                .mono(true)
                .priority(7.0),
        );
    if let Some(sel) = &page.selected {
        table = table.selected(sel.clone());
    }
    for run in page.listed() {
        table = table.row(row_of(run));
    }
    let list = ui::col()
        .key("list")
        .gap("sm")
        .grow(1.0)
        .basis(0.0)
        .child(toolbar)
        .child(table);
    let detail = if let Some(run) = page.chosen() {
        detail_card(run)
    } else {
        ui::card()
            .key("detail")
            .child(ui::text(ui::span("Select a request").style("muted")).key("select"))
    };
    ui::row()
        .key("body")
        .align("stretch")
        .gap("lg")
        .child(list)
        .child(
            detail
                .min(Bound::w(Extent::Ch(44.0)))
                .max(Bound::w(Extent::Ch(56.0))),
        )
}

/// The table row for one run.
fn row_of(run: &Run) -> TableRow {
    let phase = phase(run);
    let (label, tone) = state_look(phase);
    // Ended(Stop): muted word, success dot.
    let text: Text = if matches!(phase, Phase::Ended(End::Stop)) {
        spans![ui::span(label).style("muted")].into()
    } else {
        spans![ui::span(label)].into()
    };
    TableRow::new(run.name.clone())
        .cell("request", TextCell::new(run.name.clone()))
        .cell("state", TextCell::new(text).dot(tone))
        .cell("tokens", format!("{} → {}", run.prompt, run.tokens()))
        .cell("speed", format!("{:.1} tok/s", speed_of(run)))
        .cell("time", took(time_of(run)))
}

/// A run's time: tenths of a second under a minute.
fn took(d: Duration) -> String {
    match d.as_secs() {
        0..60 => format!("{:.1} s", d.as_secs_f64()),
        _ => uptime(d),
    }
}

/// The word and dot tone for a phase.
fn state_look(phase: Phase) -> (&'static str, Tone) {
    match phase {
        Phase::Waiting => ("waiting", Tone::Pending),
        Phase::Generating => ("generating", Tone::Accent),
        Phase::Ended(End::Stop) => ("done", Tone::Success),
        Phase::Ended(End::Length) => ("length", Tone::Warning),
        Phase::Ended(End::Early) => ("ended early", Tone::Error),
    }
}

/// Tokens per second from first token to end, or now.
fn speed_of(run: &Run) -> f64 {
    let Some(first) = run.first() else {
        return 0.0;
    };
    let since = match run.end() {
        Some((end, _)) => end.duration_since(first),
        None => first.elapsed(),
    };
    let since = since.as_secs_f64();
    if since <= 0.0 {
        return 0.0;
    }
    run.tokens() as f64 / since
}

/// The run's age: since its start, or start-to-end when ended.
fn time_of(run: &Run) -> Duration {
    match run.end() {
        Some((end, _)) => end.duration_since(run.started),
        None => run.started.elapsed(),
    }
}

/// The detail card for the selected run.
fn detail_card(run: &Run) -> ui::Card<Msg> {
    let (label, _) = state_look(phase(run));
    let output = format!("{} · {:.1} tok/s", run.tokens(), speed_of(run));
    let mut kv = ui::kv()
        .item("State", spans![ui::span(label).style("strong")])
        .item("Model", run.model.clone())
        .item(
            "Prompt",
            format!("{} ({} cached)", run.prompt, run.cached()),
        )
        .item("Output", output);
    if let Some(first) = run.first() {
        let ms = first.duration_since(run.started).as_millis();
        kv = kv.item("First token", format!("{ms} ms"));
    }
    let mut card = ui::card()
        .head(run.name.clone())
        .meta(run.route)
        .child(kv.key("kv"));
    if run.end().is_none() {
        card = card.end(
            ui::button("Cancel")
                .key("cancel")
                .variant("danger")
                .size("sm")
                .keys(["x"])
                .on_click(Msg::Cancel),
        );
    }
    card
}

/// The Load tab: the steps and notes since it opened.
fn load_body(load: Vec<Node<Msg>>) -> ui::Col<Msg> {
    ui::col().key("load").gap("md").children(load)
}

/// One row in the metrics table.
fn metric_row(name: &str, kind: &str, value: String, help: &str) -> TableRow {
    let help = ui::span(help).style("muted");
    TableRow::new(name)
        .cell("name", name)
        .cell("kind", kind)
        .cell("value", value)
        .cell("help", TextCell::new(help))
}

/// The Metrics tab: every registered metric and histogram.
pub(crate) fn metrics_body() -> ui::Table<Msg> {
    let mut table = ui::table()
        .key("metrics")
        .col(Column::new("name", "Name").grow(1.0).mono(true))
        .col(Column::new("kind", "Kind").priority(1.0))
        .col(
            Column::new("value", "Value")
                .align(TextAlign::End)
                .mono(true)
                .priority(2.0),
        )
        .col(Column::new("help", "Help").priority(0.0));
    for registry in REGISTRIES.iter() {
        for m in registry.metrics.iter() {
            let kind = match m.kind {
                Kind::Counter => "counter",
                Kind::Gauge => "gauge",
            };
            table = table.row(metric_row(m.name, kind, m.get().to_string(), m.help));
        }
    }
    for h in HISTOGRAMS.iter() {
        table = table.row(metric_row(
            h.name,
            "histogram",
            format!("{} obs", h.count()),
            h.help,
        ));
    }
    table
}

/// The cancel confirm strip, error-toned.
fn confirm(name: &str) -> ui::Card<Msg> {
    let buttons = ui::row()
        .key("confirm-buttons")
        .gap("sm")
        .child(
            ui::button("Keep")
                .key("keep")
                .variant("quiet")
                .keys(["esc"])
                .on_click(Msg::Keep),
        )
        .child(
            ui::button("Cancel request")
                .key("go")
                .variant("danger")
                .keys(["enter"])
                .on_click(Msg::Stop),
        );
    ui::card()
        .key("confirm")
        .tone(Tone::Error)
        .head(format!("Cancel {name}?"))
        .end(buttons)
}

/// The key legend.
fn legend() -> ui::Row<Msg> {
    let key = |k: &str| ui::span(k).style("key");
    let muted = |t: &str| ui::span(t).style("muted");
    ui::row()
        .key("legend")
        .justify("start")
        .align("center")
        .child(
            ui::text(spans![
                key("tab"),
                muted(" views  "),
                key("↑ ↓"),
                muted(" select  "),
                key("f"),
                muted(" filter  "),
                key("x"),
                muted(" cancel  "),
                key("q"),
                muted(" quit"),
            ])
            .key("keys"),
        )
}
