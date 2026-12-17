//! `check-kernels`: compile planned or standalone CUDA kernels offline.

use crate::source::{Origin, Source, Stop};
use serde_json::{Value, json};
use std::path::PathBuf;
use tessera_engine::check::{self, CheckConfig, CheckReport, KernelResult};
use tessera_recipe::Files;
use tessera_tasks::Error;
use tessera_tasks::task::{Run, Shown, Sink, Task};

/// Compile planned or standalone CUDA kernels offline.
#[derive(Task)]
#[task(name = "check-kernels")]
pub(crate) struct CheckKernels {
    /// Standalone CUDA source file to compile.
    #[arg(value = "<path>")]
    pub file: Option<PathBuf>,
    /// Kernel entry symbol in a standalone file.
    #[arg(value = "<name>")]
    pub entry: Option<String>,
    /// Target CUDA architecture, such as sm_121a.
    #[arg(value = "<sm_XX>")]
    pub arch: Option<String>,
    /// Fail when any kernel exceeds spill bytes.
    #[arg(value = "<bytes>")]
    pub max_spills: Option<u32>,
    /// Explicit path to ptxas binary.
    #[arg(value = "<path>")]
    pub ptxas: Option<PathBuf>,
    /// Skip ptxas register and spill analysis.
    pub no_ptxas: bool,
    /// Print the report as JSON.
    pub json: bool,
    /// Context length in tokens.
    #[arg(value = "<tokens>")]
    pub ctx: Option<usize>,
    /// Flags for the model plan.
    #[arg(extra)]
    pub flags: Vec<String>,
}

impl CheckKernels {
    fn arch_name(&self) -> &str {
        self.arch.as_deref().unwrap_or("sm_121")
    }

    fn serve_flags(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(ctx) = self.ctx {
            out.extend(["--max-model-len".into(), ctx.to_string()]);
        }
        out.extend(self.flags.iter().cloned());
        out
    }
}

impl Run<Option<Origin>> for CheckKernels {
    fn run(self, origin: Option<Origin>, sink: &mut dyn Sink) -> Result<(), Error> {
        tessera_engine::flatten_overrides();
        let report = match self.file.as_deref() {
            Some(path) => {
                let settings = tessera_frontend_settings::read();
                check::configure(&settings);
                let cfg = config(&self, &settings);
                check::check_file(path, self.entry.as_deref(), &cfg)
                    .map_err(|e| Stop::Failed(e.to_string()))?
            }
            None => run_plan(origin, &self, sink)?,
        };
        emit(&report, self.json, sink);
        Ok(finish_outcome(&report)?)
    }
}

crate::task::cli_entry!("check-kernels": CheckKernels, crate::task::OnOrigin<true>, false);

pub(crate) fn finish_outcome(report: &CheckReport) -> Result<(), Stop> {
    if report.kernels.is_empty() {
        return Err(Stop::Failed("empty plan: 0 CUDA kernels captured".into()));
    }
    if !report.ok() {
        return Err(Stop::Failed(format!(
            "{} of {} kernel(s) failed offline check",
            report.failed(),
            report.kernels.len()
        )));
    }
    Ok(())
}

fn config(parsed: &CheckKernels, settings: &tessera_engine::Settings) -> CheckConfig {
    CheckConfig {
        arch: parsed.arch_name().into(),
        max_spills: parsed.max_spills,
        ptxas: parsed.ptxas.clone(),
        run_ptxas: !parsed.no_ptxas,
        overrides: settings.kernels.clone(),
        temp: settings.temp.clone(),
    }
}

fn run_plan(
    origin: Option<Origin>,
    parsed: &CheckKernels,
    sink: &dyn Sink,
) -> Result<CheckReport, Stop> {
    let session = check::start(parsed.arch_name()).map_err(|e| Stop::Failed(e.to_string()))?;
    let serve = parsed.serve_flags();
    let at = serve.iter().position(|f| f == "--manifest");
    let manifest = at.and_then(|i| serve.get(i + 1)).map(String::as_str);
    let source = Source::open_as(origin, sink.progress(), (Files::Headers, manifest))?;
    let options = source.options(&serve)?;
    let settings = tessera_frontend_settings::read();
    let cfg = config(parsed, &settings);
    crate::task::load(options)?;
    session
        .finish(&cfg)
        .map_err(|e| Stop::Failed(e.to_string()))
}

fn kernel_json(k: &KernelResult) -> Value {
    let stats = k.stats.map(|s| {
        json!({
            "regs": s.regs,
            "smem": s.smem,
            "stack_bytes": s.stack_bytes,
            "spill_stores": s.spill_stores,
            "spill_loads": s.spill_loads,
            "spill_bytes": s.spill_bytes(),
            "barriers": s.barriers,
        })
    });
    json!({
        "entry": k.entry,
        "rule": k.rule,
        "kind": k.kind,
        "dynamic_shared": k.dynamic_shared,
        "threads": k.threads,
        "ptx_bytes": k.ptx_bytes,
        "stats": stats,
        "ok": k.error.is_none(),
        "error": k.error,
    })
}

fn fmt_opt(v: Option<u32>, suffix: &str) -> String {
    match v {
        Some(n) => format!("{n}{suffix}"),
        None => "?".into(),
    }
}

pub(crate) fn report_json(report: &CheckReport) -> Value {
    json!({
        "arch": report.arch,
        "nvrtc": report.nvrtc,
        "ptxas": report.ptxas,
        "ok": report.ok(),
        "total": report.kernels.len(),
        "failed": report.failed(),
        "spilling": report.spilling(),
        "kernels": report.kernels.iter().map(kernel_json).collect::<Vec<_>>(),
    })
}

fn emit(report: &CheckReport, as_json: bool, sink: &mut dyn Sink) {
    let payload = report_json(report);
    if as_json || !sink.passthrough() {
        sink.record(payload);
        return;
    }
    if sink.show(Shown::Kernels(&payload)) {
        return;
    }
    let nvrtc = report.nvrtc.as_deref().unwrap_or("none");
    let ptxas = report.ptxas.as_deref().unwrap_or("off");
    sink.text(&format!(
        "check-kernels: arch={} nvrtc={} ptxas={} total={} failed={} spilling={}\n",
        report.arch,
        nvrtc,
        ptxas,
        report.kernels.len(),
        report.failed(),
        report.spilling()
    ));
    for k in &report.kernels {
        let status = if k.error.is_none() { "OK" } else { "FAIL" };
        let res = match k.stats {
            Some(s) => format!(
                "regs={} smem={}B lmem={} spill={}/{}",
                fmt_opt(s.regs, ""),
                s.smem,
                fmt_opt(s.stack_bytes, "B"),
                fmt_opt(s.spill_stores, ""),
                fmt_opt(s.spill_loads, "B")
            ),
            None => format!("ptx={}B", k.ptx_bytes),
        };
        sink.text(&format!(
            "  [{status}] {} ({}, {}) {res}\n",
            k.entry, k.rule, k.kind
        ));
        if let Some(err) = &k.error {
            sink.note(&format!("  error: {err}"));
        }
    }
}
