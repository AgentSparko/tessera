//! `tesserax [--recipe <src>] [--model <dir | hf:<owner>/<name>[@<revision>]>] <verb>`.

mod check;
#[cfg(test)]
mod check_test;
mod compact;
#[cfg(test)]
mod compact_test;
mod fetch;
#[cfg(all(test, feature = "tern"))]
mod lib_test;
mod machine;
mod mcp;
#[cfg(test)]
mod mcp_test;
mod models;
#[cfg(test)]
mod models_test;
mod progress;
mod recipe;
#[cfg(test)]
mod recipe_test;
mod serve;
#[cfg(test)]
mod serve_test;
mod size;
mod source;
#[cfg(test)]
mod source_test;
mod surface;
#[cfg(test)]
mod surface_test;
mod task;
mod teleport;
#[cfg(test)]
mod teleport_test;
mod transcribe;
mod tune;
mod version;

use source::Stop;
use std::process::ExitCode;
pub use tessera_engine::configure_heap;
use tessera_tasks::task::Shown;

const USAGE: &str = "usage: tesserax [--recipe <dir | git+<url>#<commit> | kindling:<model>[:<backend>][:<N>x][@<ref>]>] [--profile <name>] [--recipe-overlay <path | git+<url>#<commit>>] [--variant <name>] [--component <name>=<rung>] [--model <dir | hf:<owner>/<name>[@<revision>]>] [--no-p2p] [--p2p-seed] <verb>
  [--yes] [--max-tokens <n>] <prompt>...
                 answer one prompt. With no model flag, the default model may
                 pick a command for it instead, and asks first on a terminal.
                 Without a terminal it refuses unless --yes is given
  <command>      run one of the commands below
  task <task>    run one of the tasks below on the model
  mcp            serve the commands and tasks as MCP tools on stdin and stdout
  --no-p2p       Disable peer-to-peer downloads
  --p2p-seed     Opt in to seeding verified peer-to-peer files
  --version      print version, commit, target and GPU features
  --cli-json     print the commands, flags and words as JSON";

const HELP: &str = include_str!("../HELP.md");

/// Whether the command may draw Tern views.
#[cfg(feature = "tern")]
fn views(given: &[String]) -> bool {
    if given == ["--version"] || given == ["--cli-json"] {
        return false;
    }
    if given.first().map(String::as_str) == Some("teleport") {
        return !teleport::runs_remote(&given[1..]);
    }
    let Ok((_, args)) = source::split(given) else {
        return false;
    };
    let Some(verb) = args.first() else {
        return true;
    };
    if args
        .iter()
        .take_while(|a| *a != "--")
        .any(|a| a == "-h" || a == "--help")
    {
        return false;
    }
    if verb == "tune"
        && args.iter().take_while(|a| *a != "--").any(|a| {
            matches!(
                a.as_str(),
                "--json" | "--verbose" | "--events-jsonl" | "--profile-only" | "--script"
            ) || a.starts_with("--script=")
        })
    {
        return false;
    }
    if verb == "task"
        && args.get(1).map(String::as_str) == Some("transcribe")
        && !transcribe::uses_views(&args[2..])
    {
        return false;
    }
    !matches!(verb.as_str(), "mcp" | "recipe" | "-h" | "--help" | "help")
}

fn run(given: &[String]) -> Result<(), Stop> {
    if given.is_empty() {
        if !task::terminal().show(Shown::Markdown(HELP)) {
            print!("{HELP}");
        }
        return Ok(());
    }
    if given == ["--version"] {
        println!("{}", version::line());
        return Ok(());
    }
    if given == ["--cli-json"] {
        println!("{:#}", surface::json());
        return Ok(());
    }
    if given.first().map(String::as_str) == Some("teleport") {
        return teleport::run(&given[1..], &mut *task::terminal());
    }
    let (origin, p2p, args) = source::split_flags(given)?;
    tessera_frontend_settings::apply_p2p(p2p.no_p2p, p2p.p2p_seed);
    let Some((verb, rest)) = args.split_first() else {
        return Err(Stop::Usage);
    };
    let flag_like = rest.first().is_some_and(|w| w.starts_with('-'));
    match (verb.as_str(), task::find("", verb)) {
        // Words a command refuses may still be a prompt.
        (_, Some(command)) if origin.is_some() || flag_like || (command.accepts)(rest) => {
            (command.call)(origin, rest, &mut *task::terminal())
        }
        ("task", _) => task::run(origin, rest),
        ("mcp", _) => mcp::run(origin, rest),
        ("-h" | "--help" | "help", _) => Err(Stop::Usage),
        // Other words are a prompt for the default model.
        _ if origin.is_none() => task::route(&args),
        _ => task::run(origin, &[&["ask".to_string()], args.as_slice()].concat()),
    }
}

/// Prints why a run stopped and gives its exit code.
fn finish(result: Result<(), Stop>) -> u8 {
    match result {
        Ok(()) => 0,
        Err(Stop::Usage) => {
            let default = source::default_model();
            eprintln!(
                "{USAGE}\nwith neither flag, the model is {default} \
                 (tasks use per-task defaults; run `tesserax task <task> --help`)"
            );
            eprintln!("{}", task::list());
            eprintln!("run `tesserax serve --help` for serve flags grouped by /v1/ endpoint.");
            2
        }
        Err(Stop::Tasks(message)) => {
            if let Some(message) = message {
                eprintln!("tesserax: {message}");
            }
            eprintln!("{}", task::list());
            2
        }
        Err(Stop::Failed(e)) => {
            let no_gpu = tessera_frontend_settings::no_gpu();
            if !task::terminal().show(Shown::Failed(&e, no_gpu.as_deref())) {
                eprintln!("tesserax: {e}");
                if let Some(no_gpu) = no_gpu {
                    eprintln!("tesserax: {no_gpu}");
                }
            }
            1
        }
        Err(Stop::Code(code)) => code,
    }
}

/// Releases model-loader requests when the command finishes.
struct ReleaseGuard;

impl Drop for ReleaseGuard {
    fn drop(&mut self) {
        tessera_recipe::release_requests();
    }
}

/// Runs the command line with the process arguments.
pub fn main() -> ExitCode {
    let _release = ReleaseGuard;
    let given: Vec<String> = std::env::args().skip(1).collect();
    #[cfg(feature = "tern")]
    if views(&given)
        && let Some(ui) = tessera_tern::connect()
    {
        let work = given.clone();
        return match ui.run(move || finish(run(&work))) {
            tessera_tern::Ended::Done(code) => ExitCode::from(code),
            tessera_tern::Ended::Stopped => ExitCode::from(130),
        };
    }
    ExitCode::from(finish(run(&given)))
}
