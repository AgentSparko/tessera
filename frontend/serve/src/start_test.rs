use crate::ranks::Ranks;
use crate::start::{Options, panic_message, spawn_worker, worker_name};
use crate::task::{Load, ready_line};
use serde_json::json;
use std::sync::{Arc, OnceLock, mpsc};
use tessera_engine::progress::{Open, Progress, Unit};
use tessera_routes::Fault;
use tessera_routes::mocks::{MockTokens, models_call, served};
use tessera_tasks::api::{Info, SamplingSource};
#[test]
fn health_boot_phases() {
    let (open, slot) = (Arc::new(Open::default()), Arc::new(OnceLock::new()));
    let models = served(slot.clone(), Fault::default());
    let outer = Progress::new(open.clone()).step("load m", Unit::Items, None);
    let warm = outer.progress().step("warm plans", Unit::Items, Some(2));
    warm.advance(1);
    let bucket = warm.progress().step("warm decode 1", Unit::Items, None);
    let (status, body) = models_call(&models, Some(&open), "/health", None);
    assert_eq!(status, 503);
    let steps = body["progress"].as_array().unwrap();
    let names: Vec<_> = steps.iter().map(|s| s["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["load m", "warm plans", "warm decode 1"]);
    assert_eq!(
        (&steps[1]["done"], &steps[1]["total"]),
        (&json!(1), &json!(2))
    );
    bucket.finish();
    warm.finish();
    let options = Options {
        name: Some("m".into()),
        ..Options::default()
    };
    let info = Info {
        name: "m".into(),
        context: 16,
    };
    let mut load = Load::new(&options, info, &slot, outer, None, &models.turns);
    load.sampling.temperature = Some(0.5);
    load.fill(Arc::new(MockTokens), |_| {});
    assert_eq!(slot.get().unwrap().default_sampling.temperature, Some(0.5));
    assert!(open.steps().is_empty());
    let health = models_call(&models, Some(&open), "/health", None);
    assert_eq!(health, (200, json!({"status": "ok"})));
    assert_eq!(ready_line("m", None, 12.34), "ready: m in 12.3 s");
    assert_eq!(ready_line("m", Some(1), 12.34), "rank 1: ready m in 12.3 s");
}
fn run_case(
    name: &str,
    work: impl FnOnce() -> Result<(), String> + Send + 'static,
) -> (Option<String>, Option<String>) {
    let (fault, (tx, rx)) = (Fault::default(), mpsc::channel());
    spawn_worker(name.into(), "demo".into(), fault.clone(), tx, work);
    (rx.recv().ok(), fault.get().cloned())
}
#[test]
fn worker_panic_reports() {
    let solo = Ranks::default();
    assert_eq!(worker_name(0, 1, &solo), "serve-engine");
    assert_eq!(worker_name(1, 2, &solo), "serve-engine-1");
    let mut ranked = Ranks::default();
    ranked.flag("--peers", "127.0.0.1:1,127.0.0.2:1").unwrap();
    assert_eq!(worker_name(0, 1, &ranked), "serve-engine-r0");
    assert_eq!(panic_message(&42u32), "unknown panic");
    // Panics report the named thread and message.
    let (got, saved) = run_case("serve-engine-r0", || {
        assert_eq!(std::thread::current().name(), Some("serve-engine-r0"));
        panic!("drive_step boom");
    });
    let err = got.unwrap();
    assert!(
        err.contains("serve-engine-r0") && err.contains("demo") && err.contains("drive_step boom"),
        "{err}"
    );
    assert_eq!(saved.as_deref(), Some(err.as_str()));
    // Clean `Ok(())` leaves `fault` empty. Returned `Err` propagates directly.
    assert_eq!(run_case("serve-engine", || Ok(())), (None, None));
    let miss = Some("missing weights".to_string());
    assert_eq!(
        run_case("serve-engine", || Err("missing weights".into())),
        (miss.clone(), miss)
    );
}
#[test]
fn loading_flags() {
    let mut o = Options::default();
    assert_eq!(o.sampling_source, SamplingSource::Auto);
    for (flag, mode) in [
        ("model", SamplingSource::Model),
        ("greedy", SamplingSource::Greedy),
    ] {
        assert!(o.flag("--sampling-defaults", flag.into()).is_some());
        assert_eq!(o.sampling_source, mode);
    }
    assert!(o.flag("--sampling-defaults", "openai".into()).is_none());
    assert!(o.switch("--stage-weights") && o.stage_weights);
    for (arg, want) in [
        ("direct", tessera_engine::Reads::Direct),
        ("cached", tessera_engine::Reads::Cached),
        ("mmap", tessera_engine::Reads::Mmap),
    ] {
        assert!(o.flag("--reads", arg.into()).is_some() && o.reads == Some(want));
    }
    assert!(o.flag("--reads", "bogus".into()).is_none());
    assert!(o.flag("--read-threads", "8".into()).is_some() && o.read_threads == Some(8));
    assert!(o.flag("--read-threads", "0".into()).is_none());
    assert!(o.flag("--loop-guard", "min=16".into()).is_some());
    assert!(o.flag("--loop-guard", "min=8".into()).is_none() && o.loop_guards == ["min=16"]);
}
