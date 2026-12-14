use super::{
    Args, BUILTIN, Backend, Guard, Save, SharedSink, Tune, drive, enable_tune, script_config,
};
use crate::source::Stop;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::rc::Rc;
use tessera_script::Guest;
use tessera_tasks::task::{Collect, Sink, Task};

fn parse(rest: &[String]) -> Result<Args, Stop> {
    let tune = Tune::parse(rest, &|flag| {
        Some(flag != "--also" && !tessera_serve::start::Options::default().switch(flag))
    })
    .map_err(|e| Stop::Failed(e.0))?;
    tune.into_args()
}

#[derive(Default)]
struct Mock {
    shape: RefCell<Vec<Value>>,
    favor: RefCell<Option<String>>,
    applies: RefCell<usize>,
    flaky: bool,
    fp: bool,
    parity_calls: RefCell<usize>,
}

impl Mock {
    fn val(&self, ask: &Value, prefix: &str, default: u64) -> u64 {
        let pick = |slice: &[Value]| {
            slice.iter().rev().find_map(|p| {
                p[0].as_str()
                    .is_some_and(|s| s.starts_with(prefix))
                    .then(|| p[1].as_u64())
                    .flatten()
            })
        };
        ask["recipe"]["shape"]
            .as_array()
            .and_then(|a| pick(a))
            .or_else(|| pick(&self.shape.borrow()))
            .unwrap_or(default)
    }
}

impl Backend for Mock {
    fn schema(&self) -> Result<Value, String> {
        let knobs = if self.fp {
            json!([
                { "kernel": "cuda_picked_bf16", "name": "max_rows", "least": 0, "most": 16, "default": 8 },
                { "kernel": "cuda_picked_bf16", "name": "min_blocks", "least": 1, "most": 4, "default": 2 },
            ])
        } else {
            json!([
                { "kernel": "k", "name": "w", "least": 1, "most": 6, "default": 2 },
                { "kernel": "k2", "name": "b", "least": 1, "most": 2, "default": 1 },
                { "kernel": "metal", "name": "x", "least": 1, "most": 2, "default": 1 },
            ])
        };
        Ok(
            json!({ "model": "toy", "device": "mock-gpu", "slots": 4, "prefill_rows": 256, "knobs": knobs }),
        )
    }

    fn recipe(&self) -> Result<Value, String> {
        Ok(json!({
            "recipe": { "shape": *self.shape.borrow(), "favor": *self.favor.borrow() },
            "applying": false, "loads": *self.applies.borrow(), "seconds": 0.01, "error": null,
        }))
    }

    fn explain(&self, ask: &Value) -> Result<Value, String> {
        if self.fp {
            let max_rows = self.val(ask, "cuda_picked_bf16:max_rows", 8);
            let min_blocks = self.val(ask, "cuda_picked_bf16:min_blocks", 2);
            let fp = format!(
                "{}-mb{min_blocks}",
                if max_rows >= 1 { "picked" } else { "fallback" }
            );
            return Ok(json!({
                "decode": [{
                    "fallbacks": false, "findings": [],
                    "kernels": [{ "rule": "cuda_picked_bf16", "kernel": "cuda_picked_bf16", "count": 1 }],
                    "values": [
                        { "kind": "plain", "kernel": "cuda_picked_bf16", "name": "max_rows", "rule": "cuda_picked_bf16", "value": max_rows, "from": "default", "chosen": true },
                        { "kind": "plain", "kernel": "cuda_picked_bf16", "name": "min_blocks", "rule": "cuda_picked_bf16", "value": min_blocks, "from": "default", "chosen": true },
                    ],
                    "fingerprint": fp, "target": { "rows": 1, "chip": "sm_120" },
                }],
                "prefill": { "fallbacks": false, "findings": [], "kernels": [], "values": [], "fingerprint": "prefill-fixed", "target": { "rows": 128, "chip": "sm_120" } },
            }));
        }
        let (v, b) = (self.val(ask, "k:w", 2), self.val(ask, "k2:b", 1));
        let mut vals = vec![
            json!({ "kernel": "k", "name": "w", "rule": "r", "value": v, "from": "default", "chosen": true }),
            json!({ "kernel": "metal", "name": "x", "rule": "m", "value": 1, "from": "default", "chosen": false }),
        ];
        if v == 3 {
            vals.push(json!({ "kernel": "k2", "name": "b", "rule": "r2", "value": b, "from": "default", "chosen": true }));
        }
        let fav = self.favor.borrow();
        let fast = ask["recipe"]["favor"].as_str().or(fav.as_deref()) == Some("fast_r");
        let lanes = json!([{ "rule": "lanes", "kernel": "lanes_m", "count": 4, "ms": 1.0, "site": "s", "rejections": [{ "rule": "fast_r", "reason": "estimated slower" }] }]);
        Ok(json!({
            "decode": [{ "fallbacks": !fast, "findings": if fast { json!([]) } else { lanes }, "kernels": [{"rule": if fast { "fast_r" } else { "r" }, "kernel": "k", "count": 1}], "values": vals }],
            "prefill": { "fallbacks": false, "findings": [], "kernels": [], "values": [] },
        }))
    }

    fn apply(&self, ask: &Value) -> Result<Value, String> {
        *self.applies.borrow_mut() += 1;
        if let Some(shape) = ask["recipe"]["shape"].as_array() {
            *self.shape.borrow_mut() = shape.clone();
        }
        if let Some(fav) = ask["recipe"].get("favor") {
            *self.favor.borrow_mut() = fav.as_str().map(String::from);
        }
        Ok(json!({ "applying": true, "lowered": self.explain(ask)? }))
    }

    fn measure(&self, ask: &Value) -> Result<Value, String> {
        let tokens = ask["tokens"].as_u64().unwrap_or(32);
        let pt = ask["prompt_tokens"].as_u64().unwrap_or(128);
        if self.fp {
            let max_rows = self.val(&Value::Null, "cuda_picked_bf16:max_rows", 8);
            let min_blocks = self.val(&Value::Null, "cuda_picked_bf16:min_blocks", 2);
            let tps = match (max_rows, min_blocks) {
                (0, _) => 80.0,
                (_, 4) => 140.0,
                _ => 100.0,
            };
            let dec = (tokens.saturating_sub(1)) as f64 / tps;
            return Ok(json!({
                "launches": 4, "prompt_tokens": pt, "tokens": tokens, "seconds": 0.05 + dec,
                "spent": { "cuda_picked_bf16 1x64 [l0]": { "seconds": dec, "count": 4, "attrs": { "regs": 64, "local": 0, "shared": 0, "ctas": 4 } } },
                "ranks": [], "streams": [{ "prompt_tokens": pt, "tokens": tokens, "cached": 0, "first": 0.05, "last": 0.05 + dec, "seconds": 0.05 + dec, "token_ids": [1, 2] }],
            }));
        }
        let (mut tps, local, mut ids, first) = match self.val(&Value::Null, "k:w", 2) {
            1 => (90.0, 0, [1, 2], 0.05),
            3 => (125.0, 0, [1, 2], 0.05),
            4 => (140.0, 64, [1, 2], 0.05),
            5 => (150.0, 0, [9, 9], 0.05),
            6 => (160.0, 0, [1, 2], if pt >= 256 { 0.20 } else { 0.05 }),
            _ => (100.0, 0, [1, 2], 0.05),
        };
        let parity = ask["text"]
            .as_str()
            .unwrap_or("")
            .starts_with("parity check:");
        if self.flaky && parity {
            let mut n = self.parity_calls.borrow_mut();
            ids = [1, 2 + *n as u64];
            *n += 1;
        }
        if self.val(&Value::Null, "k2:b", 1) == 2 {
            tps += 10.0;
        }
        if self.favor.borrow().as_deref() == Some("fast_r") {
            tps += 35.0;
        }
        let dec = (tokens.saturating_sub(1)) as f64 / tps;
        Ok(json!({
            "launches": 10, "prompt_tokens": pt, "tokens": tokens, "seconds": first + dec,
            "spent": {
                "engine: launch": { "seconds": 1.0, "count": 10, "attrs": null },
                "plan: dec": { "seconds": 0.5, "count": 10, "attrs": null },
                "k 1x64 [l0]": { "seconds": dec * 0.5, "count": 5, "attrs": { "regs": 64, "local": local, "shared": 0, "ctas": 4 } },
                "k 1x64 [l1]": { "seconds": dec * 0.5, "count": 5, "attrs": { "regs": 64, "local": local, "shared": 0, "ctas": 4 } },
                "other 1x64 [r]": { "seconds": 0.001, "count": 1, "attrs": { "regs": 32, "local": 8, "shared": 0, "ctas": 4 } },
            },
            "ranks": [], "streams": [{ "prompt_tokens": pt, "tokens": tokens, "cached": 0, "first": first, "last": first + dec, "seconds": first + dec, "token_ids": ids }],
        }))
    }
}

fn guard(raw: &str) -> Guard {
    super::parse_guard(raw).ok().unwrap()
}

fn words(raw: &str) -> Vec<String> {
    raw.split_whitespace().map(String::from).collect()
}

fn guarded() -> Args {
    Args {
        guards: vec![guard("256x4x1:prefill")],
        stages: vec!["shape".into()],
        ..Args::default()
    }
}

fn run_tune(mock: Rc<Mock>, args: Args) -> (Value, Collect) {
    let buf = Rc::new(RefCell::new(Collect::default()));
    let sink: Rc<RefCell<Box<dyn Sink>>> = Rc::new(RefCell::new(Box::new(SharedSink(buf.clone()))));
    let out = drive(
        Guest::shared().unwrap(),
        "tune.js",
        BUILTIN,
        &script_config(&args),
        mock,
        &Save::default(),
        sink,
        None,
    )
    .unwrap();
    (out, buf.take())
}

#[test]
fn parse_and_toml() {
    let raw = "--profile-only --target prefill --scope-rows --guard 128x32x8,256x4x1:prefill --probe-rules --knobs k:w,m --no-abba --arg n=4";
    let p = parse(&words(raw)).unwrap();
    assert!(p.profile_only && p.scope_rows && p.probe_rules && p.target == "prefill");
    assert!(p.guards.len() == 2 && p.guards[0].streams == 8 && p.guards[1].target == "prefill");
    assert!(parse(&["--target".into(), "bogus".into()]).is_err());
    assert!(parse(&["--guard".into(), "bad".into()]).is_err());
    let p = parse(&words("--regime auto,1x8x2 --stages rules,shape,draft")).unwrap();
    assert!(p.regimes_auto && p.regimes[0].streams == 2 && p.stages == ["rules", "shape", "draft"]);
    assert!(parse(&["--stages".into(), "bogus".into()]).is_err());
    let mut opts = tessera_serve::start::Options::default();
    enable_tune(&mut opts, 4).unwrap();
    assert_eq!(opts.slots, 4);
}

#[test]
fn driver_tunes_knobs() {
    let mock = Rc::new(Mock::default());
    let mut args = guarded();
    (args.profile_only, args.probe_rules, args.json) = (true, true, true);
    let (prof, _) = run_tune(mock.clone(), args);
    assert_eq!(prof["mode"], "profile");
    assert!(prof["top_kernels"][0]["name"] == "k" && prof["top_kernels"][0]["sites"] == 2);
    assert!(prof["knobs"].as_array().unwrap().len() == 1);
    let probe = &prof["rule_probes"][0];
    assert!(probe["rule"] == "fast_r" && probe["gain_pct"].as_f64().unwrap() > 30.0);
    assert!(mock.favor.borrow().is_none());
    let mut args = guarded();
    (args.scope_rows, args.json) = (true, true);
    let (tuned, _) = run_tune(mock, args);
    assert_eq!(
        tuned["shape"],
        json!([["k:w,rows=1..1", 3], ["k2:b,rows=1..1", 2]])
    );
    let trials = tuned["trials"].as_array().unwrap();
    for s in ["spill", "parity", "regression"] {
        assert!(trials.iter().any(|t| t["status"] == s), "missing {s}");
    }
}

#[test]
fn parity_reject_logs() {
    let (tuned, out) = run_tune(Rc::new(Mock::default()), guarded());
    let trials = tuned["trials"].as_array().unwrap();
    let p = trials.iter().find(|t| t["status"] == "parity").unwrap();
    assert!(p["knob"] == "k:w" && p["value"] == 5);
    let keys = ["score", "decode_tps", "prefill_tps", "ref_tps", "gain_pct"];
    for (k, v) in keys.into_iter().zip([150.0, 150.0, 2560.0, 125.0, 20.0]) {
        assert!((p[k].as_f64().unwrap() - v).abs() < 1e-6, "{k}");
    }
    assert!(out.records.contains(p));
    let want = "rejected k:w=5: greedy token_ids mismatch (125.0 -> 150.0 tok/s decode, +20.00%)";
    assert!(out.notes.iter().any(|n| n == want));
    assert!(!out.notes.iter().any(|n| n.contains("non-deterministic")));
}

#[test]
fn flaky_parity_skips() {
    let mock = Rc::new(Mock {
        flaky: true,
        ..Mock::default()
    });
    let (tuned, out) = run_tune(mock.clone(), guarded());
    assert_eq!(*mock.parity_calls.borrow(), 2);
    let msg = "baseline greedy token_ids are non-deterministic; skipping parity guard";
    assert!(out.notes.iter().any(|n| n == msg));
    assert_eq!(tuned["shape"], json!([["k:w", 5]]));
    let trials = tuned["trials"].as_array().unwrap();
    assert!(!trials.iter().any(|t| t["status"] == "parity"));
    let ok = |t: &Value| t["knob"] == "k:w" && t["value"] == 5 && t["status"] == "accepted";
    assert!(trials.iter().any(ok));
}

#[test]
fn help_flags_succeed() {
    let tune = crate::task::find("", "tune").expect("tune");
    for flag in ["--help", "-h"] {
        let mut out = Collect::default();
        (tune.call)(None, &[flag.into()], &mut out).unwrap();
        assert!(out.text.contains("usage: tune") && out.text.contains("--scope-rows"));
        assert_eq!(crate::finish(crate::run(&["tune".into(), flag.into()])), 0);
    }
    let serve = crate::task::find("", "serve").expect("serve");
    let mut out = Collect::default();
    (serve.call)(None, &["--help".into()], &mut out).unwrap();
    assert!(out.text.contains("usage: serve"));
}

#[test]
fn fingerprint_skips_noops() {
    let mock = Rc::new(Mock {
        fp: true,
        ..Mock::default()
    });
    let args = Args {
        scope_rows: true,
        abba: false,
        json: true,
        stages: vec!["shape".into()],
        extra: [("passes".to_string(), json!(1))].into_iter().collect(),
        ..Args::default()
    };
    let (tuned, _) = run_tune(mock.clone(), args);
    let trials = tuned["trials"].as_array().unwrap();
    let key = "cuda_picked_bf16:max_rows,rows=1..1";
    let pick = |noop: bool| -> Vec<u64> {
        let keep = |t: &&Value| t["knob"] == key && (t["status"] == "noop") == noop;
        trials
            .iter()
            .filter(keep)
            .filter_map(|t| t["value"].as_u64())
            .collect()
    };
    let noops = pick(true);
    assert!(noops.contains(&1) && noops.contains(&16), "{trials:?}");
    assert_eq!(pick(false), vec![0], "{trials:?}");
    let want = json!([["cuda_picked_bf16:min_blocks,rows=1..1", 4]]);
    assert_eq!(tuned["shape"], want);
    let apps = *mock.applies.borrow();
    assert!(apps <= 8, "applies={apps}");
}

#[test]
fn stages_write_recipe() {
    let mock = Rc::new(Mock::default());
    let args = Args {
        regimes: vec![guard("128x4x1"), guard("256x4x1:prefill")],
        stages: vec!["rules".into(), "shape".into()],
        json: true,
        ..Args::default()
    };
    let (tuned, _) = run_tune(mock, args);
    assert_eq!(tuned["recipe"]["favor"], "fast_r");
    let shape = tuned["recipe"]["shape"].as_array().unwrap();
    assert!(!shape.is_empty(), "{tuned}");
    let spot = |e: &Value| e[0].as_str().unwrap().ends_with(",rows=1..1");
    assert!(shape.iter().all(spot));
    let card = tuned["scorecard"].as_array().unwrap();
    assert_eq!(card[1]["rows"], json!([2, 256]));
}
