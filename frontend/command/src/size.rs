//! `size`: memory a model needs, and memory this machine has.

use crate::source::{Origin, Source, Stop};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tessera_engine::Settings;
use tessera_engine::progress::{Event, Report, State};
use tessera_engine::sizer;
use tessera_recipe::Files;
use tessera_routes::Model;
use tessera_tasks::Error;
use tessera_tasks::task::{Run, Shown, Sink, Task};

/// Print the memory a model needs and this machine has.
#[derive(Task)]
pub(crate) struct Size {
    /// Context length in tokens.
    #[arg(value = "<tokens>")]
    pub ctx: Option<usize>,
    /// Load the model and run one step to measure.
    pub boot: bool,
    /// Flags for the server and model load.
    #[arg(extra)]
    pub flags: Vec<String>,
}

impl Run<Option<Origin>> for Size {
    fn run(self, origin: Option<Origin>, sink: &mut dyn Sink) -> Result<(), Error> {
        let mut flags = Vec::new();
        if let Some(ctx) = self.ctx {
            flags.extend(["--max-model-len".into(), ctx.to_string()]);
        }
        flags.extend(self.flags);
        let files = match self.boot {
            true => Files::Whole,
            false => Files::Headers,
        };
        let at = flags.iter().position(|f| f == "--manifest");
        let manifest = at.and_then(|at| flags.get(at + 1)).map(String::as_str);
        let source = Source::open_as(origin, sink.progress(), (files, manifest))?;
        let options = source.options(&flags)?;
        let settings = sizing_settings(&options);
        let specs = specs(&settings);
        let [total, available] = specs.host;
        let mut out = json!({
            "model": options.name.clone().unwrap_or_else(|| options.model.display().to_string()),
            "ctx": options.max_model_len,
            "slots": options.slots,
            "device": {
                "backend": specs.backend,
                "name": specs.name,
                "integrated": specs.integrated,
                "total": specs.memory,
                "free": specs.free,
            },
            "host": {"total": total, "available": available},
        });
        if let Some(limit) = specs.max_buffer {
            out["device"]["max_buffer"] = limit.into();
        }
        if self.boot {
            out["boot"] = self::boot(options, &settings)?;
        } else {
            let attic = sizer::attic(&settings);
            let (sizes, copy, need, avail) = plan(options, &specs, attic)?;
            out["weights"] = sizes.weights.into();
            out["kv"] = sizes.kept.into();
            out["scratch"] = sizes.scratch.into();
            out["load_copy"] = copy.into();
            if sizes.ple > 0 {
                out["ple"] = sizes.ple.into();
            }
            out["need"] = need.into();
            if attic > 0 {
                out["attic"] = attic.into();
            }
            out["fits"] = check_fit(need, avail, sizes.largest, specs.max_buffer)
                .is_ok()
                .into();
            out["headroom"] = (avail as i64 - need as i64).into();
        }
        if !sink.show(Shown::Size(&out)) {
            sink.record(out);
        }
        Ok(())
    }
}

crate::task::cli_entry!("size": Size, crate::task::OnOrigin<true>, false);

/// The device and memory of this machine, in bytes.
#[derive(Default)]
pub struct Specs {
    pub name: String,
    pub backend: String,
    pub arch: String,
    pub driver: String,
    /// Whether the device uses host memory.
    pub integrated: bool,
    pub memory: u64,
    pub free: Option<u64>,
    /// Largest single allocation the device allows, if capped.
    pub max_buffer: Option<u64>,
    /// Host total and available bytes.
    pub host: [u64; 2],
}

/// Reads [`Specs`] for the device `settings` picks.
pub fn specs(settings: &Settings) -> Specs {
    let platform = sizer::platform(settings);
    Specs {
        name: platform.name,
        backend: platform.backend,
        arch: platform.arch,
        driver: platform.driver,
        integrated: platform.integrated,
        memory: platform.memory,
        free: sizer::free(settings),
        max_buffer: platform.limits.max_buffer_bytes,
        host: sizer::host(),
    }
}

/// Builds a [`tessera_recipe::Host`] from probed [`Specs`] and optional rank count.
pub fn host(specs: &Specs, ranks: Option<u32>) -> tessera_recipe::Host {
    let gpus = ranks.unwrap_or_else(|| if specs.backend == "host" { 0 } else { 1 });
    tessera_recipe::Host {
        backend: specs.backend.clone(),
        arch: specs.arch.clone(),
        device: specs.name.clone(),
        gpus,
        vram_bytes: specs.memory,
        host_bytes: specs.host[0],
        integrated: specs.integrated,
    }
}

/// Bytes of memory that weights can fill on this machine.
pub fn available() -> u64 {
    room(&specs(&tessera_frontend_settings::read()))
}

/// Bytes of memory that weights can fill on `specs`.
pub fn room(specs: &Specs) -> u64 {
    let free = specs.free.unwrap_or(specs.memory);
    match specs.integrated && specs.backend != "metal" {
        true => free.min(specs.host[1]),
        false => free,
    }
}

fn sizing_settings(options: &tessera_serve::start::Options) -> Settings {
    let mut settings = tessera_frontend_settings::read();
    if options.attic && settings.attic.is_none() {
        settings.attic = Some(tessera_frontend_settings::attic_default());
    }
    settings
}

pub(crate) fn preflight(options: tessera_serve::start::Options) -> Result<(), Stop> {
    let settings = sizing_settings(&options);
    let specs = specs(&settings);
    let (sizes, _, need, available) = plan(options, &specs, sizer::attic(&settings))?;
    check_fit(need, available, sizes.largest, specs.max_buffer)
}

pub(crate) fn check_fit(
    need: u64,
    available: u64,
    largest: u64,
    max_buffer: Option<u64>,
) -> Result<(), Stop> {
    if let Some(limit) = max_buffer
        && largest > limit
    {
        return Err(Stop::Failed(format!(
            "largest buffer needs {:.2} GB but device max buffer is {:.2} GB",
            crate::source::gb(largest),
            crate::source::gb(limit),
        )));
    }
    check_room(need, available)
}

pub(crate) fn check_room(need: u64, available: u64) -> Result<(), Stop> {
    if need > available {
        return Err(Stop::Failed(format!(
            "recipe needs {:.2} GB but only {:.2} GB is available",
            crate::source::gb(need),
            crate::source::gb(available)
        )));
    }
    Ok(())
}

/// Count bytes without loading the weights.
fn plan(
    options: tessera_serve::start::Options,
    specs: &Specs,
    attic: u64,
) -> Result<(sizer::Sizes, u64, u64, u64), Stop> {
    let guard = sizer::sizing();
    crate::task::load(options)?;
    let sizes = guard.sized();
    let copy = if specs.integrated { sizes.largest } else { 0 };
    let ple = if specs.integrated { sizes.ple } else { 0 };
    let avail = room(specs).saturating_add(sizes.kept.min(attic));
    let need = sizes.weights + sizes.kept + sizes.scratch + copy + ple;
    Ok((sizes, copy, need, avail))
}

/// A step's name, start and seconds once it ends.
type Phase = (Arc<str>, Instant, Option<f64>);

/// Each step by id, so in the order they start.
#[derive(Default)]
struct Phases(Mutex<BTreeMap<u64, Phase>>);

impl Report for Phases {
    fn report(&self, e: &Event) {
        // One file's download is part of a whole repository's.
        if e.name.contains('/') && !e.name.starts_with("download") {
            return;
        }
        let mut held = self.0.lock().expect("phases");
        match e.state {
            State::Start => {
                held.insert(e.id, (e.name.clone(), Instant::now(), None));
            }
            State::Done | State::Stopped => {
                if let Some(step) = held.get_mut(&e.id) {
                    step.2 = Some(step.1.elapsed().as_secs_f64());
                }
            }
            State::Move => {}
        }
    }
}

/// The least host available and device free memory seen.
struct Lows {
    host: AtomicU64,
    device: AtomicU64,
    done: AtomicBool,
}

impl Lows {
    fn sample(&self, settings: &Settings) {
        self.host.fetch_min(sizer::host()[1], Ordering::Relaxed);
        if let Some(free) = sizer::free(settings) {
            self.device.fetch_min(free, Ordering::Relaxed);
        }
    }
}

/// Loads, runs one step, and measures memory and time.
fn boot(mut options: tessera_serve::start::Options, settings: &Settings) -> Result<Value, Stop> {
    let phases = Arc::new(Phases::default());
    options.progress = options.progress.also(phases.clone());
    let before = (sizer::host()[1], sizer::free(settings));
    let lows = Arc::new(Lows {
        host: AtomicU64::new(before.0),
        device: AtomicU64::new(before.1.unwrap_or(u64::MAX)),
        done: AtomicBool::new(false),
    });
    let watch = {
        let (lows, settings) = (lows.clone(), settings.clone());
        std::thread::spawn(move || {
            while !lows.done.load(Ordering::Relaxed) {
                lows.sample(&settings);
                std::thread::sleep(Duration::from_millis(20));
            }
        })
    };
    let start = Instant::now();
    let slot = crate::task::load(options);
    let slot = slot.inspect_err(|_| lows.done.store(true, Ordering::Relaxed))?;
    let loaded = start.elapsed().as_secs_f64();
    let model = slot.get().expect("the model loaded");
    let stepping = Instant::now();
    let stepped = first_step(model);
    let step = stepping.elapsed().as_secs_f64();
    lows.sample(settings);
    lows.done.store(true, Ordering::Relaxed);
    let _ = watch.join();
    let held = phases.0.lock().expect("phases");
    let mut steps = Vec::new();
    for (name, _, seconds) in held.values() {
        steps.push(json!({"name": &**name, "seconds": seconds}));
    }
    let device = before
        .1
        .map(|b| b - lows.device.load(Ordering::Relaxed).min(b));
    Ok(json!({
        "phases": steps,
        "load_seconds": loaded,
        "first_step_seconds": step,
        "first_step": stepped,
        "peak_rss": peak_rss(),
        "peak_host_used": before.0 - lows.host.load(Ordering::Relaxed).min(before.0),
        "peak_device_used": device,
    }))
}

/// The kind of model step that ran, or its error.
fn first_step(model: &Model) -> Value {
    let ran = if model.generator.is_some() {
        model
            .answer("Hello", Some(1), None, &mut |_| {})
            .map(|_| "generate")
    } else if let Some(image) = &model.image {
        let size = image.sizes().default;
        image
            .generate("a red circle", 1, 0, [size, size])
            .map(|_| "image")
    } else if let Some(embed) = &model.embed {
        embed.embed(&["Hello".into()]).map(|_| "embed")
    } else if let Some(detect) = &model.detect {
        let img = tessera_tasks::api::Image {
            width: 64,
            height: 64,
            rgba: vec![114u8; 64 * 64 * 4],
        };
        let req = img.png().map(tessera_tasks::api::DetectRequest::new);
        req.and_then(|req| detect.detect(&req)).map(|_| "detect")
    } else if let Some(decide) = &model.decide {
        let field = tessera_tasks::api::Field {
            id: "ok".into(),
            kind: tessera_tasks::api::FieldKind::Noul,
            instructions: Some(json!("Is this ok?")),
            criteria: None,
        };
        let rec = tessera_tasks::api::Record {
            state: json!("Hello"),
            fields: vec![field],
        };
        decide.decide(&rec).map(|_| "decide")
    } else {
        Ok("none")
    };
    match ran {
        Ok(kind) => kind.into(),
        Err(e) => json!({"error": e.to_string()}),
    }
}

/// The most resident memory this process held, in bytes.
#[cfg(target_os = "linux")]
fn peak_rss() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:"));
    let kib = line.and_then(|l| l.trim().trim_end_matches("kB").trim().parse::<u64>().ok());
    kib.unwrap_or(0) * 1024
}

/// The most resident memory this process held, in bytes.
#[cfg(target_os = "macos")]
fn peak_rss() -> u64 {
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
    }
    let mut usage = [0i64; 18];
    // SAFETY: `rusage` fits in 144 bytes.
    let failed = unsafe { getrusage(0, &mut usage) };
    // After the two times, `ru_maxrss` counts bytes on macOS.
    if failed != 0 { 0 } else { usage[4] as u64 }
}

/// The most resident memory this process held, in bytes.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn peak_rss() -> u64 {
    0
}
