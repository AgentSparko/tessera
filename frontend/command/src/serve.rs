//! `serve`: answer OpenAI-shaped requests.

use crate::source::Source;
use std::sync::{Arc, Mutex};
use tessera_tasks::Error;
use tessera_tasks::api::watch::{self, End, Watch};
use tessera_tasks::task::{Run, Sink, Task};

/// Start or run a text model as an OpenAI-compatible server.
#[derive(Task)]
#[task(kind = "generate", example = "start {model} as a server")]
pub(crate) struct Serve {
    /// Flags for the server and the model load.
    #[arg(extra)]
    pub flags: Vec<String>,
}

impl Run<Source> for Serve {
    fn run(self, mut source: Source, _: &mut dyn Sink) -> Result<(), Error> {
        let probe = source.serve_probe(&self.flags)?;
        // No-op when the Tern views already watch.
        let progress = probe.progress.clone();
        watch::set(Arc::new(Lines {
            runs: Mutex::default(),
            print: Box::new(move |line| progress.note(line)),
        }));
        let flags = self.flags;
        Ok(tessera_serve::start::run_preparing(probe, move |open| {
            if let Some(open) = open {
                source.attach_progress(open);
            }
            source.serve_options(&flags).map_err(|e| e.to_string())
        })?)
    }
}

struct OnServe;

impl crate::task::Target<Serve> for OnServe {
    fn takes(flag: &str) -> Option<bool> {
        crate::task::serve_takes(flag)
    }

    fn extra() -> String {
        "[flags]".into()
    }

    fn help() -> String {
        tessera_serve::start::help()
    }

    fn run(task: Serve, source: Source, sink: &mut dyn Sink) -> Result<(), Error> {
        task.run(source, sink)
    }
}

crate::task::cli_entry!("serve": Serve, OnServe, true);

/// A line for each finished request, through the load's progress.
pub(crate) struct Lines {
    pub(crate) runs: Mutex<Vec<Arc<watch::Run>>>,
    pub(crate) print: Box<dyn Fn(&str) + Send + Sync>,
}

impl Watch for Lines {
    fn bound(&self, _addr: std::net::SocketAddr, _connections: usize) {}
    fn ready(&self, _model: &str, _seconds: f64) {}
    fn began(&self, run: Arc<watch::Run>) {
        self.runs.lock().expect("the request lines lock").push(run);
    }
    fn ended(&self) {
        let mut runs = self.runs.lock().expect("the request lines lock");
        let mut i = 0;
        while i < runs.len() {
            if runs[i].end().is_some() {
                let run = runs.remove(i);
                (self.print)(&line(&run));
            } else {
                i += 1;
            }
        }
    }
}

/// One finished request as words.
pub(crate) fn line(run: &watch::Run) -> String {
    let (end, end_kind) = run.end().expect("a finished run");
    let mut out = format!(
        "{} {} {} {}→{} tokens",
        run.name,
        run.route,
        run.model,
        run.prompt,
        run.tokens()
    );
    if run.cached() > 0 {
        out.push_str(&format!(" ({} cached)", run.cached()));
    }
    if let Some(first) = run.first() {
        let ms = first.duration_since(run.started).as_millis();
        out.push_str(&format!(", first {ms} ms"));
        let secs = end.duration_since(first).as_secs_f64();
        if secs > 0.0 {
            let toks = run.tokens() as f64;
            out.push_str(&format!(", {:.1} tok/s", toks / secs));
        }
    }
    let label = match end_kind {
        End::Stop => "stop",
        End::Length => "length",
        End::Early => "ended early",
    };
    out.push_str(&format!(", {label}"));
    out
}
