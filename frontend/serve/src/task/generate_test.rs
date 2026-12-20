use super::draft::{
    auto_batch_adaptive as ab, auto_dflash_adaptive as ad, auto_sparse_adaptive as asp,
};
use super::generate::{Opened, check_lowering, draft_recipe, kv_ready, lowering, warm_bucket};
use super::tune::reopen;
use super::{Pick, pick};
use crate::ranks::Ranks;
use crate::ranks_test::pair;
use crate::start::{Options, flags};
use std::path::Path;
use std::sync::{Arc, Mutex};
use tessera_engine::form::{BF16_FORM, F32_FORM};
use tessera_engine::progress::{Event, Open, Progress, Report, State};
use tessera_engine::testing::{float_weights, host_settings, set_budget};
use tessera_engine::{Backend, Compute, DType, Dtype, Engine, Pick as DevicePick, Pins, Recipe};
use tessera_engine::{Error, Memory, Norm, Settings, Site, mla};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;

/// Owned flags parse, and the most given flags pick.
#[test]
fn flags_pick_entries() {
    let mut o = Options::default();
    assert!(o.switch("--guided") && !o.explain_lowering && o.switch("--explain-lowering"));
    assert!(o.explain_lowering && o.switch("--require-fast-path") && o.require_fast_path);
    let fl = flags();
    assert!(fl.contains("--explain-lowering") && fl.contains("--kv-dtype"));
    assert!(fl.contains("--head-dtype") && o.flag("--image-size", "big".into()).is_none());
    assert!(o.flag("--max-batch-rows", "0".into()).is_none());
    o.flag("--max-batch-rows", "64".into()).unwrap();
    assert_eq!(o.max_batch_rows, Some(64));
    for bad in ["int4_g32", "nvfp4_g16", "bogus"] {
        assert!(o.flag("--kv-dtype", bad.into()).is_none());
    }
    let bf = Pins::default().kept(BF16_FORM);
    let kept = |o: &Options, p| draft_recipe(o, p, Recipe::default()).pins.kept.name();
    assert!(o.flag("--kv-dtype", "f32".into()).is_some() && kept(&o, bf.clone()) == "f32");
    o.dtypes = vec![Dtype::parse("@kept=fp8").unwrap()];
    assert_eq!(kept(&o, bf.clone()), "bf16");
    assert!(o.flag("--kv-dtype", "bf16".into()).is_some() && kept(&o, Pins::default()) == "fp8");
    o.dtypes.clear();
    for k in ["int4", "nvfp4", "fp8"] {
        o.flag("--kv-dtype", k.into()).unwrap();
        assert!(kept(&o, bf.clone()) == "bf16" && kept(&o, Pins::default()) == "fp8");
    }
    for f in ["--head-dtype", "--draft-head-dtype"] {
        let _ = ["bogus", "int4"].map(|d| assert!(fl.contains(f) && o.flag(f, d.into()).is_none()));
        let _ = ["native", "ec_mxfp8", "int4_g32"].map(|d| o.flag(f, d.into()).unwrap());
    }
    let cfg = super::generate::config_with_vision(&o, &Settings::default());
    assert!(o.head_dtype.as_deref() == Some("int4_g32") && cfg.draft_head() == Some("int4_g32"));
    let _ = ["--head-dtype", "--draft-head-dtype"].map(|f| o.flag(f, "native".into()).unwrap());
    assert!(o.head_dtype.as_deref() == Some("native") && o.config.draft_head() == Some("native"));
    let base = Pins::all(BF16_FORM).pin("*.down", BF16_FORM);
    let pinned = |pins| {
        Some(Recipe {
            pins,
            ..Recipe::default()
        })
    };
    o.lower = pinned(Pins::all(F32_FORM).kept(BF16_FORM));
    let m = lowering(&o, Some(base.clone()));
    assert_eq!((m.pins.weights.name(), m.pins.named.len()), ("bf16", 1));
    assert_eq!(m.pins.kept.name(), "fp8");
    o.kv_dtype = None;
    let r = lowering(&o, Some(base.clone()));
    assert!(r.pins.kept.name() == "bf16" && r.pins.named.len() == 1 && r.pins.is_native());
    (o.lower, o.lower_kept) = (Some(Recipe::default()), Some(F32_FORM));
    let p = lowering(&o, Some(Pins::all(BF16_FORM).kept(BF16_FORM)));
    assert_eq!(p.pins.kept.name(), "f32");
    (o.lower_kept, o.lower) = (None, pinned(Pins::all(F32_FORM).activations(F32_FORM)));
    let f = lowering(&o, Some(base));
    assert!(!f.pins.is_native() && f.pins.activations.name() == "f32");
    assert!(o.flag("--task", "paint".into()).is_none());
    assert!(matches!(pick(&o).map(|e| &e.pick), Ok(Pick::Plain)));
    o.flag("--draft", "d".into()).unwrap();
    assert!(matches!(pick(&o).map(|e| &e.pick), Ok(Pick::Given(_))));
    assert!(o.flag("--mtp", "0".into()).is_none());
    o.flag("--mtp", "2".into()).unwrap();
    assert!(matches!(pick(&o).map(|e| e.pick), Ok(Pick::Given(f)) if f.len() == 2));
    o.flag("--task", "image".into()).unwrap();
    assert!(pick(&o).is_err());
    for (s, m, c, want) in [
        (1, false, Some((128, 8)), false),
        (4, false, None, false),
        (4, false, Some((8, 8)), false),
        (4, true, Some((128, 8)), false),
        (4, false, Some((128, 8)), true),
    ] {
        assert!(ab(s, m, c) == want && ad(s, m, c, false) == want);
    }
    assert!(asp(false, Some((128, 8))) && !asp(true, Some((128, 8))) && !asp(false, Some((8, 8))));
    assert!(ad(1, false, None, true) && !ad(1, true, None, true));
    let (model, d) = (Path::new("/models/qwen"), Path::new("/d"));
    assert_eq!(super::draft::draft_path(Some("auto"), model), model);
    assert_eq!(super::draft::draft_path(Some("/d"), model), d);
    let mut page = Options::default();
    assert!(page.flag("--kv-cache-tokens", "0".into()).is_none());
    assert!(page.flag("--kv-cache-tokens", "1024".into()).is_some());
    let pr = lowering(&page, None);
    assert_eq!((pr.kept.name(), pr.kept_rows), ("paged", Some(1024)));
}
#[test]
fn dtypes_fold() {
    let mut lower = Recipe::default();
    lower.dtype.push(Dtype::parse("@kept=bf16").unwrap());
    let mut opts = Options::default();
    opts.lower.replace(lower);
    for flag in [
        "@kept=fp8",
        "@norm=f32",
        ":operand=bf16",
        "*.down@sum=fp8",
        "layer.*@norm=bf16",
        "layer.0,2.attention@kept=bf16",
        "layer.1-26@matmul:operand=bf16",
        "layer.0@sum=bf16",
    ] {
        assert!(opts.flag("--dtype", flag.into()).is_some(), "{flag}");
    }
    let recipe = lowering(&opts, None);
    let norm = recipe.pins.site_form(Site::Norm).map(|f| f.name());
    assert_eq!((recipe.pins.kept.name(), norm), ("fp8", Some("f32")));
    assert_eq!(recipe.sums.named, [("*.down".into(), DType::Fp8)]);
    assert_eq!(recipe.sums.spots, [("layer.0".into(), DType::Bf16)]);
    assert_eq!(recipe.compute, Compute::Bf16);
    let l0 = recipe.pins.at("layer.0.attention");
    assert_eq!(l0.site_form(Site::Norm).map(|f| f.name()), Some("bf16"));
    assert!(l0.kept.name() == "bf16" && recipe.pins.at("layer.1.attention").kept.name() == "fp8");
    assert!(recipe.scoped.len() == 1 && recipe.scoped[0].at == "layer.1-26");
    assert_eq!(recipe.scoped[0].compute, Some(Compute::Bf16));
    for bad in [
        "@sum=u8",
        "@nowhere=bf16",
        "a.*@norm=bf16",
        "layer.0@output=bf16",
        "layer.0@activation=native",
        "layer.0@kept=native",
        "@kept",
    ] {
        assert!(opts.flag("--dtype", bad.into()).is_none(), "{bad}");
    }
    assert!(recipe.pins.is_native() && !recipe.pins.is_native_kept());
    let mut kv = Options::default();
    assert!(lowering(&kv, None).pins.is_native_kept());
    let set = |o: &mut Options, k, v: &str| o.flag(k, v.into()).is_some();
    assert!(
        set(&mut opts, "--dtype", "@activation=f32") && !lowering(&opts, None).pins.is_native()
    );
    assert!(set(&mut opts, "--dtype", "@activation=native"));
    assert!(set(&mut opts, "--dtype", "@kept=native"));
    let nat = lowering(&opts, None);
    assert!(nat.pins.is_native() && nat.pins.is_native_kept());
    let json = serde_json::to_string(&nat.pins).unwrap();
    assert_eq!(serde_json::from_str::<Pins>(&json).unwrap(), nat.pins);
    assert!(set(&mut kv, "--kv-dtype", "native") && lowering(&kv, None).pins.is_native_kept());
    assert!(set(&mut kv, "--kv-dtype", "f32") && !lowering(&kv, None).pins.is_native_kept());
    assert!(set(&mut opts, "--shape", "p2p_sum:threads=256"));
    assert!(!set(&mut opts, "--shape", "p2p_sum:threads=7"));
    assert!(!set(&mut opts, "--shape", "p2p_sum:lanes=64"));
    let sh = lowering(&opts, None).shape;
    assert_eq!(sh.get("p2p_sum", "threads"), Some(256));
    assert!(!set(&mut opts, "--draft-shape", "spec:suffix_max=8"));
    assert!(set(&mut opts, "--draft-shape", "p2p_sum:threads=128"));
    assert_eq!(opts.draft_knobs().get("p2p_sum", "threads"), Some(128));
    let mut dl = Recipe::default();
    dl.shape.set("p2p_sum:threads", 64).unwrap();
    opts.draft_lower = Some(dl.clone());
    assert_eq!(opts.draft_knobs().get("p2p_sum", "threads"), Some(128));
    assert!(opts.draft_dtypes().is_empty());
    opts.draft_shapes = Default::default();
    let dr = draft_recipe(&opts, Pins::default(), dl.clone());
    assert_eq!(dr.shape.get("p2p_sum", "threads"), Some(64));
    assert!(dr.dtype.is_empty());
    // Explicit `[draft.lower].pins` still honors CLI `--kv-dtype`.
    let mut dl_pins = dl;
    dl_pins.pins.weights = tessera_engine::form::named("fp8").unwrap();
    opts.flag("--kv-dtype", "int4".into()).unwrap();
    assert_eq!(
        draft_recipe(&opts, Pins::default(), dl_pins)
            .pins
            .kept
            .name(),
        "fp8"
    );
    let dl_f32 = Recipe {
        pins: Pins::all(F32_FORM).kept(BF16_FORM),
        ..Recipe::default()
    };
    opts.flag("--kv-dtype", "f32".into()).unwrap();
    assert_eq!(
        draft_recipe(&opts, Pins::all(BF16_FORM), dl_f32)
            .pins
            .kept
            .name(),
        "f32"
    );
}
fn with_backend(backend: DevicePick) -> Settings {
    Settings {
        backend,
        ..Settings::default()
    }
}
#[test]
fn deep_warm_fails_offline() {
    let mut cfg = mla::Config::glm53_small();
    (cfg.stack.max_seqs, cfg.stack.max_context) = (1, 1024);
    cfg.index.as_mut().unwrap().keep = 512;
    let g = mla::stepper::<mla::RotatedMoe>(&cfg);
    let recipe: Recipe = serde_json::from_str(
        r#"{"scoped":[{"at":"*","barred":["listed","listed_fused","cpu_listed"]}]}"#,
    )
    .unwrap();
    // Ordinary serving skips deep warm and emits phase progress.
    let (open, starts) = (Arc::new(Open::default()), Arc::new(Mutex::new(Vec::new())));
    let warm = Arc::new(Mutex::new((0u64, 0u64)));
    struct Spy(Arc<Mutex<Vec<String>>>, Arc<Mutex<(u64, u64)>>);
    impl Report for Spy {
        fn report(&self, e: &Event) {
            if e.state == State::Start {
                self.0.lock().unwrap().push(e.name.to_string());
            } else if e.state == State::Done && &*e.name == "warm plans" {
                *self.1.lock().unwrap() = (e.done, e.total.unwrap_or(0));
            }
        }
    }
    let spy = Arc::new(Spy(starts.clone(), warm.clone()));
    let opts = Options {
        slots: 1,
        max_batch_rows: Some(4),
        progress: Progress::new(open.clone()).also(spy),
        ..Options::default()
    };
    let host = host_settings();
    let mut serving = Engine::open(g.clone(), 1024, &recipe, &host).unwrap();
    check_lowering(&opts, &mut serving, None).unwrap();
    assert!(open.steps().is_empty());
    let got: Vec<String> = starts.lock().unwrap().clone();
    assert_eq!(
        got,
        [
            "check lowering",
            "warm plans",
            "warm prefill 4",
            "warm decode 1"
        ]
    );
    assert_eq!(*warm.lock().unwrap(), (2, 2));
    // Shallow warm passes while deep warm fails offline checks.
    let _session = tessera_engine::check::start("sm_121").unwrap();
    let cuda = with_backend(DevicePick::Gpu(Backend::Cuda));
    let mut offline = Engine::open(g, 1024, &recipe, &cuda).unwrap();
    offline.warm(4, true).unwrap();
    offline.warm(1, false).unwrap();
    let err = check_lowering(&opts, &mut offline, None).unwrap_err();
    assert!(
        err.contains("phase=prefill") && err.contains("rows=4") && err.contains("context=1024"),
        "{err}"
    );
}
/// Reopens as `Source::reload` does, over a faux model.
fn reloaded(o: &Options, now: &Recipe) -> (Opened, Recipe, Option<String>) {
    reopen(now, Recipe::default(), |r: &Recipe| opened(o, r)).unwrap()
}
/// Opens a faux model under `r`, as `Source::engine_as` does.
fn opened(o: &Options, r: &Recipe) -> Result<Opened, String> {
    let settings = host_settings();
    let g = stepper::<Norm, Swiglu>(&Config::toy(2, 128));
    let stored = float_weights(&g, 3);
    let links = o.ranks.rejoin(&settings, r)?;
    let mut engine = o.ranks.open(links, g, 128, (r, &settings))?;
    engine.load(&stored).map_err(|e| e.to_string())?;
    let kv_on = kv_ready(o, &settings, &mut engine, &Progress::default())?;
    Ok((engine, kv_on))
}
#[test]
fn kv_rolls_back() {
    let [lead, other] = pair();
    let paged = Recipe {
        kept: Engine::paged_layout(),
        ..Recipe::default()
    };
    let current = paged.clone();
    let ssd = |rank: u32| {
        let dir = format!("{}-kvrb{rank}", std::process::id());
        vec![format!(
            "ssd:{},size=1M",
            tessera_testkit::scratch(&dir).display()
        )]
    };
    let (mine, theirs) = (ranked(lead, ssd(0)), ranked(other, ssd(1)));
    let follower = std::thread::spawn(move || {
        let ((mut eng, kv_on), now, failed) = reloaded(&theirs, &current);
        eng.follow().unwrap();
        (kv_on, now.kept.page().is_some(), failed.unwrap_or_default())
    });
    // KV stores need paged rows, so every rank rolls back.
    let ((mut eng, kv_on), now, failed) = reloaded(&mine, &paged);
    let failed = failed.unwrap_or_default();
    assert!(kv_on && now.kept.page().is_some() && failed.contains("kv store"));
    eng.dismiss().unwrap();
    let (kv_on, paged, failed) = follower.join().unwrap();
    assert!(kv_on && paged && failed.contains("kv store"), "{failed}");
}
#[test]
fn kv_kinds_differ() {
    let [lead, other] = pair();
    let paged = Recipe {
        kept: Engine::paged_layout(),
        kept_rows: Some(32),
        ..Recipe::default()
    };
    let current = paged.clone();
    // Rank 1 alone would join a host pool round.
    let theirs = ranked(other, vec!["ram:,size=1M".into()]);
    let follower = std::thread::spawn(move || opened(&theirs, &current).map(drop));
    let mine = opened(&ranked(lead, Vec::new()), &paged).map(drop);
    let theirs = follower.join().unwrap();
    for failed in [mine, theirs] {
        let failed = failed.unwrap_err();
        assert!(failed.contains("ranks differ, kinds [0, 2]"), "{failed}");
    }
}
/// Options for `ranks`, with `kv_stores`.
fn ranked(ranks: Ranks, kv_stores: Vec<String>) -> Options {
    Options {
        ranks,
        kv_stores,
        ..Options::default()
    }
}
#[test]
fn warm_oom_policy() {
    let mut mc = mla::Config::glm53_small();
    (mc.stack.max_seqs, mc.stack.max_context) = (1, 4096);
    let (g, r) = (mla::stepper::<mla::RotatedMoe>(&mc), Recipe::default());
    let open = |m| {
        let mut s = host_settings();
        s.memory = m;
        Engine::open(g.clone(), 4096, &r, &s).unwrap()
    };
    assert!(warm_bucket((false, false, true), ("decode", 1, 1), Err(Error::Stateful)).is_ok());
    let off = warm_bucket((true, false, false), ("decode", 8, 1), Err(Error::Stateful));
    assert!(off.unwrap_err().contains("offline"));
    let (mut p, mut dp) = (open(Memory::Off), open(Memory::Off));
    p.warm_minimal(1, false).unwrap();
    let min_d1 = p.bytes();
    p.warm_minimal(2, true).unwrap();
    let min_p2 = p.bytes();
    p.warm_minimal(16, true).unwrap();
    dp.warm_at(1, false, 1).unwrap();
    assert!(min_d1 < min_p2 && min_p2 < p.bytes() && min_d1 < dp.bytes());
    let mut o = ranked(Ranks::default(), Vec::new());
    o.max_batch_rows = Some(1);
    set_budget(&mut p, 1);
    let e = check_lowering(&o, &mut p, None).unwrap_err();
    assert!(e.contains("startup") && e.contains("phase=decode, rows=1"));
    check_lowering(&o, &mut open(Memory::Bytes(min_d1)), None).unwrap();
    o.max_batch_rows = Some(128);
    let e = check_lowering(&o, &mut open(Memory::Bytes(min_d1)), None).unwrap_err();
    assert!(e.contains("startup") && e.contains("phase=prefill, rows=2"));
    check_lowering(&o, &mut open(Memory::Bytes(min_p2)), None).unwrap();
    let ([lead, other], g1) = (pair(), g.clone());
    let run = move |ranks, g| {
        let (s, mut o) = (host_settings(), ranked(ranks, Vec::new()));
        let mut rf = Recipe::default();
        (rf.favor, o.max_batch_rows, o.require_fast_path) = (Some("nope".into()), Some(1), true);
        let l = o.ranks.rejoin(&s, &rf).unwrap();
        check_lowering(&o, &mut o.ranks.open(l, g, 4096, (&rf, &s)).unwrap(), None)
    };
    let t = std::thread::spawn(move || run(other, g1));
    let (r0, r1) = (run(lead, g).unwrap_err(), t.join().unwrap().unwrap_err());
    assert!(r0.contains("rank 0:") && r1.contains("rank 0:"));
}
