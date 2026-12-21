use super::{
    Args, BUILTIN, Backend, JournalPaths, RemoteBackend, Save, SharedSink, Tune, drive,
    enable_tune, format_event_jsonl, required_streams,
};
use crate::mcp::Servers;
use crate::mcp_test::ask;
use crate::source::Stop;
use serde_json::{Value, json};
use std::cell::RefCell;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use tessera_script::Guest;
use tessera_tasks::task::{Collect, Sink, Task};
fn parse(rest: &[String]) -> Result<Args, Stop> {
    let f = |fl: &str| Some(fl != "--also" && !tessera_serve::start::Options::default().switch(fl));
    Tune::parse(rest, &f).map_err(|e| Stop::Failed(e.0))?.into_args()
}
#[derive(Default)]
struct Mock {
    shape: RefCell<Vec<Value>>,
    favor: RefCell<Option<String>>,
    applies: RefCell<usize>,
    spots: RefCell<Vec<Option<bool>>>,
    calls: RefCell<usize>,
    phases: RefCell<Vec<Value>>,
    mode: u8,
}
fn sp(s: f64) -> Value {
    json!({"seconds":s,"count":4,"attrs":{"regs":64,"local":0,"shared":0,"ctas":4}})
}
fn rep(rows: u64, fp: String, vals: Vec<Value>) -> Value {
    json!({"fallbacks":false,"findings":[],"kernels":[],"values":vals,"fingerprint":fp,"target":{"rows":rows}})
}
fn met(ask: &Value, tps: f64, first: f64, ids: [u64; 2], spent: Value) -> Value {
    let tok = ask["tokens"].as_u64().unwrap_or(32);
    let pt = ask["prompt_tokens"].as_u64().unwrap_or(128);
    let dec = (tok.saturating_sub(1)) as f64 / tps;
    json!({"launches":4,"prompt_tokens":pt,"tokens":tok,"seconds":first+dec,"spent":spent,"ranks":[],"streams":[{"prompt_tokens":pt,"tokens":tok,"cached":0,"first":first,"last":first+dec,"seconds":first+dec,"token_ids":ids}]})
}
const KNOBS: [&str; 4] = [
    r#"[{"kernel":"k","name":"w","least":1,"most":6,"default":2},{"kernel":"k2","name":"b","least":1,"most":2,"default":1},{"kernel":"metal","name":"x","least":1,"most":2,"default":1}]"#,
    r#"[{"kernel":"cuda_picked_bf16","name":"max_rows","least":0,"most":16,"default":8},{"kernel":"cuda_picked_bf16","name":"min_blocks","least":1,"most":4,"default":2}]"#,
    r#"[{"kernel":"k1","name":"w","least":1,"most":1024,"default":1},{"kernel":"k_cold","name":"w","least":1,"most":1024,"default":1},{"kernel":"k4","name":"w","least":1,"most":4,"default":1},{"kernel":"kp","name":"w","least":1,"most":4,"default":1},{"kernel":"arx_sum","name":"single_lane_bytes","least":0,"most":134217728,"default":null},{"kernel":"batch","name":"prefill_rows","least":1,"most":65536,"default":null},{"kernel":"cuda_l2_persist","name":"mib","least":0,"most":64,"default":null},{"kernel":"l2_strip","name":"budget_mib","least":0,"most":256,"default":null},{"kernel":"lanes","name":"router","least":0,"most":1,"default":null},{"kernel":"lanes","name":"max_rows","least":1,"most":32,"default":8},{"kernel":"coalesce","name":"min_prefix","least":256,"most":4096,"default":1024},{"kernel":"metal_replay","name":"first_chunk","least":8,"most":256,"default":64},{"kernel":"arx_sum","name":"max_grid","least":1,"most":256,"default":null}]"#,
    r#"[{"kernel":"k_attn","name":"w","least":1,"most":5,"default":1},{"kernel":"k_moe","name":"w","least":1,"most":5,"default":1},{"kernel":"k_proj","name":"w","least":1,"most":5,"default":1},{"kernel":"k_q","name":"fp8_q","least":0,"most":1,"default":0},{"kernel":"k_proj","name":"a4","least":0,"most":1,"default":0},{"kernel":"k_attn","name":"fast_exp2","least":0,"most":1,"default":0},{"kernel":"k_moe","name":"gqa_mx8","least":0,"most":1,"default":0},{"kernel":"k_c","name":"m","least":0,"most":1,"default":0,"lossy":true}]"#,
];
impl Mock {
    fn of(mode: u8) -> Rc<Self> {
        Rc::new(Self { mode, ..Self::default() })
    }
    fn val(&self, ask: &Value, pfx: &str, def: u64) -> u64 {
        let (b, p2) = (self.shape.borrow(), format!("{pfx},"));
        let sl = ask["recipe"]["shape"].as_array().unwrap_or(&b);
        let hit = |x: &Value| x[0].as_str().is_some_and(|s| s == pfx || s.starts_with(&p2));
        sl.iter().rev().find(|x| hit(x)).and_then(|x| x[1].as_u64()).unwrap_or(def)
    }
    fn lv(&self, p: &str, d: u64) -> u64 {
        self.val(&Value::Null, p, d)
    }
    fn knobs(&self) -> Value {
        let i = [0, 0, 1, 2, 3, 3, 2][usize::from(self.mode).min(7) % 7];
        serde_json::from_str(KNOBS[i]).unwrap()
    }
}

const ENG: [(&str, u64); 6] = [
    ("arx_sum:single_lane_bytes", 65536),
    ("batch:prefill_rows", 2048),
    ("cuda_l2_persist:mib", 32),
    ("l2_strip:budget_mib", 48),
    ("lanes:router", 1),
    ("arx_sum:max_grid", 64),
];
impl Backend for Mock {
    fn schema(&self) -> Result<Value, String> {
        let (m, k) = (self.mode, self.knobs());
        let s = if m == 8 {
            json!({"model":"toy","device":"mock-gpu","slots":4,"prefill_rows":256,"ranked":false,"knobs":k})
        } else {
            json!({"model":"toy","device":"mock-gpu","backend":"cuda","chip":"sm_120a","vram_bytes":34359738368u64,"tesserax_version":"0.4.9","slots":4,"prefill_rows":256,"ranked":matches!(m,3|6),"knobs":k,"explain_spots":matches!(m,2|7),"can_reload":m!=7,"explain_phase":m>=10,"apply_force":m>=10})
        };
        Ok(s)
    }
    fn recipe(&self) -> Result<Value, String> {
        Ok(json!({"recipe":{"shape":*self.shape.borrow(),"favor":*self.favor.borrow()},"applying":false,"closed":false,"loads":*self.applies.borrow(),"seconds":0.01,"error":null}))
    }
    fn explain(&self, ask: &Value) -> Result<Value, String> {
        self.spots.borrow_mut().push(ask.get("spots").and_then(Value::as_bool));
        self.phases.borrow_mut().push(ask["phase"].clone());
        let ch = |k: &str, n: &str, v: u64| json!({"kernel":k,"name":n,"rule":k,"value":v,"from":"default","chosen":true});
        if matches!(self.mode, 3 | 6) {
            let (v1, vc) = (self.val(ask, "k1:w", 1), self.val(ask, "k_cold:w", 1));
            let (v4, vp) = (self.val(ask, "k4:w", 1), self.val(ask, "kp:w", 1));
            let vs = vec![ch("k1", "w", v1), ch("k_cold", "w", vc)];
            let d1 = rep(1, format!("1-{v1}-{vc}"), vs);
            let d4 = rep(4, format!("4-{v4}"), vec![ch("k4", "w", v4)]);
            let pf = rep(256, format!("p-{vp}"), vec![ch("kp", "w", vp)]);
            return Ok(json!({"decode":[d1,d4],"prefill":pf}));
        }
        if (2..10).contains(&self.mode) {
            let (ks, mut vs, mut fp) = (self.knobs(), vec![], String::new());
            for r in ks.as_array().unwrap() {
                let (k, n) = (r["kernel"].as_str().unwrap(), r["name"].as_str().unwrap());
                let v = self.val(ask, &format!("{k}:{n}"), r["default"].as_u64().unwrap_or(0));
                vs.push(ch(k, n, v));
                fp.push_str(&format!("-{v}"));
            }
            if self.mode == 2 {
                let p = ['f', 'p'][usize::from(self.val(ask, "cuda_picked_bf16:max_rows", 8) > 0)];
                fp = format!("{p}-mb{}", self.val(ask, "cuda_picked_bf16:min_blocks", 2));
            }
            return Ok(json!({"decode":[rep(1,fp,vs)],"prefill":rep(128,"pf".into(),vec![])}));
        }
        let (w, b) = (self.val(ask, "k:w", 2), self.val(ask, "k2:b", 1));
        let mut vs = vec![
            ch("k", "w", w),
            json!({"kernel":"metal","name":"x","rule":"m","value":1,"from":"default","chosen":false}),
        ];
        if w == 3 {
            vs.push(ch("k2", "b", b));
        }
        let fav = self.favor.borrow();
        let fast = ask["recipe"]["favor"].as_str().or(fav.as_deref()) == Some("fast_r");
        let l = json!([{"rule":"lanes","kernel":"lanes_m","count":4,"ms":1.0,"site":"s","rejections":[{"rule":"fast_r","reason":"estimated slower"}]}]);
        let dec = json!([{"fallbacks":!fast,"findings":if fast{json!([])}else{l},"kernels":[{"rule":if fast{"fast_r"}else{"r"},"kernel":"k","count":1}],"values":vs}]);
        Ok(
            json!({"decode":dec,"prefill":{"fallbacks":false,"findings":[],"kernels":[],"values":[]}}),
        )
    }
    fn apply(&self, ask: &Value) -> Result<Value, String> {
        *self.applies.borrow_mut() += 1;
        if matches!(self.mode, 8 | 9) {
            let msg = [
                "a speculative server cannot reload; restart with the edited recipe",
                "a speculative server cannot reload this knob",
            ][(self.mode - 8) as usize];
            return Err(format!("HTTP 400: {msg}"));
        }
        if let Some(s) = ask["recipe"]["shape"].as_array() {
            *self.shape.borrow_mut() = s.clone();
        }
        if let Some(f) = ask["recipe"].get("favor") {
            *self.favor.borrow_mut() = f.as_str().map(String::from);
        }
        Ok(json!({"applying":true,"load_id":*self.applies.borrow(),"lowered":self.explain(ask)?}))
    }
    fn measure(&self, ask: &Value) -> Result<Value, String> {
        let tok = ask["tokens"].as_u64().unwrap_or(32);
        let pt = ask["prompt_tokens"].as_u64().unwrap_or(128);
        let par = ask["text"].as_str().unwrap_or("").starts_with("parity");
        let (l, f) = (|k, d| self.lv(k, d), (tok.saturating_sub(1)) as f64);
        let (mut t, mut first, mut ids) = (100.0, 0.05, [1, 2]);
        let (dr, nz) =
            [(0., 0.), (0.005, 0.), (0., 0.05)][usize::from(self.mode).saturating_sub(9)];
        let spent = match self.mode {
            2 => {
                let r = l("cuda_picked_bf16:max_rows", 8);
                let b = l("cuda_picked_bf16:min_blocks", 2);
                t = [100.0, 140.0, 80.0][if r == 0 { 2 } else { usize::from(b == 4) }];
                json!({"cuda_picked_bf16 1x64 [l0]":sp(f/t)})
            }
            3 | 6 => {
                t += ENG.into_iter().filter(|&(k, v)| l(k, 0) == v).count() as f64 * 10.0;
                if self.mode == 6 && !par && tok > 16 {
                    let (w, tb) = (l("k1:w", 1) as usize, [100.0, 100.0, 101.5, 105.0, 108.0]);
                    t = if w == 1 {
                        let mut c = self.calls.borrow_mut();
                        *c += 1;
                        [98.0, 100.0, 102.0, 120.0, 100.0][(*c - 1).min(4)]
                    } else {
                        *tb.get(w).unwrap_or(&100.0)
                    };
                }
                t += f64::from(u8::from(ask["streams"] == 4 && l("k4:w", 1) == 2)) * 30.0;
                first = [0.05, 0.02][usize::from(pt >= 256 && l("kp:w", 1) == 2)];
                json!({"k1 1x64":sp(0.98),"k_cold 1x64":sp(0.02)})
            }
            4 | 5 => {
                let ta = if l("k_attn:w", 1) == 3 { 0.025 } else { 0.040 };
                let tm = if l("k_moe:w", 1) == 4 { 0.020 } else { 0.035 };
                let tp = if l("k_proj:w", 1) == 2 { 0.015 } else { 0.025 };
                let bad = l("k_q:fp8_q", 0) == 1 || l("k_c:m", 0) == 1;
                t = f / (ta + tm + tp) + if bad { 60.0 } else { 0.0 };
                if bad || (self.mode == 5 && l("k_moe:w", 1) == 4) {
                    ids = [9, 9];
                }
                json!({"k_attn 1x64":sp(ta),"k_moe 1x64":sp(tm),"k_proj 1x64":sp(tp)})
            }
            _ => {
                let (w, tb) = (
                    l("k:w", 2) as usize,
                    [100.0, 90.0, 100.0, 125.0, 140.0, 150.0, 160.0],
                );
                t = *tb.get(w).unwrap_or(&100.0) + if l("k2:b", 1) == 2 { 10.0 } else { 0.0 };
                if self.mode >= 10 {
                    t += [0., -10., 0., 800. * dr][usize::from(w < 4) * w] + 100. - tb[w.min(6)];
                }
                t += if self.favor.borrow().as_deref() == Some("fast_r") {
                    35.0
                } else {
                    0.0
                };
                let local = if w == 4 { 64 } else { 0 };
                if w == 5 {
                    ids = [9, 9];
                }
                if w == 6 && pt >= 256 {
                    first = 0.20;
                }
                if self.mode == 1 && par {
                    let mut n = self.calls.borrow_mut();
                    ids = [1, 2 + *n as u64];
                    *n += 1;
                }
                let dec = f / t;
                let o =
                    ["other 1x64 [r]", "other,rows=1..1 1x64 [r]"][usize::from(dr > 0. && w == 3)];
                json!({"engine: launch":{"seconds":1.0,"count":10,"attrs":null},"plan: dec":{"seconds":0.5,"count":10,"attrs":null},"k 1x64 [l0]":{"seconds":dec*0.5,"count":5,"attrs":{"regs":64,"local":local,"shared":0,"ctas":4}},"k 1x64 [l1]":{"seconds":dec*0.5,"count":5,"attrs":{"regs":64,"local":local,"shared":0,"ctas":4}},(o):{"seconds":0.001,"count":1,"attrs":{"regs":32,"local":8,"shared":0,"ctas":4}}})
            }
        };
        let a = *self.applies.borrow() as f64;
        t *= (1. - dr * a) * (1. + nz * ((a * 7. + tok as f64 * 3.) % 11. / 5. - 1.));
        Ok(met(ask, t, first, ids, spent))
    }
}
fn guarded() -> Args {
    let mut a = Args {
        stages: vec!["shape".into()],
        ..Args::default()
    };
    a.guards
        .push(super::parse_guard("256x4x1:prefill").ok().unwrap());
    a
}
fn words(raw: &str) -> Vec<String> {
    raw.split_whitespace().map(String::from).collect()
}
fn arr<'a>(v: &'a Value, k: &str) -> &'a [Value] {
    v[k].as_array().unwrap()
}
fn has(v: &Value, k: &str, f: &str, w: &str) -> bool {
    arr(v, k).iter().any(|t| t[f] == w)
}
fn has_sh(v: &Value, k: &str, n: u64) -> bool {
    arr(v, "shape").contains(&json!([k, n]))
}
fn run_src(mock: Rc<Mock>, args: Args, src: &str) -> Result<(Value, Collect), Stop> {
    let buf = Rc::new(RefCell::new(Collect::default()));
    let sink: Rc<RefCell<Box<dyn Sink>>> = Rc::new(RefCell::new(Box::new(SharedSink(buf.clone()))));
    let (g, c) = (Guest::shared().unwrap(), super::script_config(&args));
    let bc = buf.clone();
    let cb = args.events_jsonl.then(|| {
        let f = move |e: &Value| bc.borrow_mut().text.push_str(&format_event_jsonl(e, 1));
        Rc::new(RefCell::new(f)) as Rc<RefCell<dyn FnMut(&Value)>>
    });
    let fl = (args.events_jsonl && args.url.is_some()).then(|| Arc::new(AtomicBool::new(true)));
    let j = JournalPaths::of(&args.extra, args.output.as_deref())?;
    let s = Save {
        output: args.output.clone(),
        base: None,
    };
    let out = drive(g, "t.js", src, &c, mock, &s, &j, sink, cb, fl)?;
    Ok((out, buf.take()))
}
fn run_res(mock: Rc<Mock>, args: Args) -> Result<(Value, Collect), Stop> {
    run_src(mock, args, BUILTIN)
}
fn run_tune(mock: Rc<Mock>, args: Args) -> (Value, Collect) {
    run_res(mock, args).unwrap()
}
fn run_m(m: u8, st: &[&str], reg: &[&str], ex: &[(&str, Value)]) -> (Value, usize) {
    let (mk, mut a) = (Mock::of(m), Args::default());
    (a.json, a.abba, a.scope_rows) = (true, m == 0 || m == 6, m == 2);
    a.regimes = reg.iter().map(|r| super::parse_guard(r).unwrap()).collect();
    a.stages = st.iter().map(|s| (*s).into()).collect();
    a.extra = ex.iter().map(|(k, v)| ((*k).into(), v.clone())).collect();
    a.max_trials = (reg.len() == 3).then_some(14);
    (run_tune(mk.clone(), a).0, *mk.applies.borrow())
}

#[test]
fn parse_and_toml() {
    let raw = "--profile-only --target prefill --scope-rows --guard 128x32x8,256x4x1:prefill --probe-rules --knobs k:w,m --no-abba --arg n=4";
    let p = parse(&words(raw)).unwrap();
    assert!(p.profile_only && p.scope_rows && p.probe_rules && p.target == "prefill");
    assert!(p.guards.len() == 2 && p.guards[0].streams == 8 && p.guards[1].target == "prefill");
    assert!(parse(&words("--target bogus")).is_err() && parse(&words("--guard bad")).is_err());
    let raw2 = "--events-jsonl --api-key k1 --regime auto,1x8x6 --stages rules,shape,draft";
    let p = parse(&words(raw2)).unwrap();
    assert!(p.events_jsonl && p.api_key.as_deref() == Some("k1") && p.regimes_auto);
    assert!(required_streams(&p) == 6 && p.stages == ["rules", "shape", "draft"]);
    assert!(parse(&words("--stages bogus")).is_err());
    let mut opts = tessera_serve::start::Options::default();
    enable_tune(&mut opts, required_streams(&p)).unwrap();
    assert_eq!(opts.slots, 6);
    let tune = crate::task::find("", "tune").expect("tune");
    for flag in ["--help", "-h"] {
        let mut out = Collect::default();
        (tune.call)(None, &[flag.into()], &mut out).unwrap();
        assert!(out.text.contains("usage: tune") && out.text.contains("--scope-rows"));
        assert_eq!(crate::finish(crate::run(&["tune".into(), flag.into()])), 0);
    }
}
#[test]
fn driver_tunes_knobs() {
    let mock = Mock::of(0);
    *mock.favor.borrow_mut() = Some("orig".into());
    let (mut a, fx, leg, soft) = (guarded(), Mock::of(7), Mock::of(8), Mock::of(9));
    (a.profile_only, a.probe_rules, a.json) = (true, true, true);
    let (prof, pout) = run_tune(mock.clone(), a);
    assert!(pout.notes.is_empty() && mock.spots.borrow().iter().all(Option::is_none));
    assert!(prof["mode"] == "profile" && prof["top_kernels"][0]["name"] == "k");
    assert!(prof["top_kernels"][0]["sites"] == 2 && arr(&prof, "knobs").len() == 1);
    let orig = mock.favor.borrow().as_deref() == Some("orig");
    assert!(prof["rule_probes"][0]["rule"] == "fast_r" && orig);
    *mock.favor.borrow_mut() = None;
    let (mut pr, mut po, mut sa) = (guarded(), guarded(), guarded());
    (pr.profile_only, pr.probe_rules, po.profile_only) = (true, true, true);
    assert!(run_res(fx.clone(), guarded()).is_err() && run_res(fx.clone(), pr).is_err());
    assert!(fx.spots.borrow().is_empty() && run_res(fx.clone(), po).is_ok());
    assert!(*fx.applies.borrow() == 0 && run_res(leg.clone(), guarded()).is_err());
    sa.max_trials = Some(1);
    let (sr, so) = run_tune(soft, sa);
    assert!(*leg.applies.borrow() == 1 && has(&sr, "trials", "status", "refused"));
    assert!(so.notes.iter().any(|n| n.contains("refused")));
    let mut a = guarded();
    (a.scope_rows, a.json) = (true, true);
    let tuned = run_tune(mock, a).0;
    assert!(has_sh(&tuned, "k:w,rows=1..1", 3) && has_sh(&tuned, "k2:b,rows=1..1", 2));
    assert!(arr(&tuned, "shape").len() == 2);
    let st = ["spill", "parity", "regression"];
    assert!(st.iter().all(|s| has(&tuned, "trials", "status", s)));
}
#[test]
fn parity_reject_logs() {
    let (tuned, out) = run_tune(Mock::of(0), guarded());
    let tr = arr(&tuned, "trials");
    let p = tr.iter().find(|t| t["status"] == "parity").unwrap();
    assert!(p["knob"] == "k:w" && p["value"] == 5 && out.records.contains(p));
    let ks = ["score", "decode_tps", "prefill_tps", "ref_tps", "gain_pct"];
    let vs = [150.0, 150.0, 2560.0, 125.0, 20.0];
    let ok = |(k, v): (&str, f64)| (p[k].as_f64().unwrap() - v).abs() < 1e-6;
    assert!(ks.into_iter().zip(vs).all(ok));
    let msg = "rejected k:w=5: greedy token_ids mismatch (125.0 -> 150.0 tok/s decode, +20.00%)";
    assert!(out.notes.iter().any(|n| n == msg));
    let mock = Mock::of(1);
    let (t, out) = run_tune(mock.clone(), guarded());
    assert!(*mock.calls.borrow() == 2 && t["shape"] == json!([["k:w", 5]]));
    assert!(out.notes.iter().any(|n| n.contains("non-deterministic")));
    assert!(!has(&t, "trials", "status", "parity"));
    assert!(t["backend"] == "cuda" && t["chip"] == "sm_120a");
    assert!(t["overlay"]["lower"]["shape"].is_array());
    let mut ca = guarded();
    (ca.events_jsonl, ca.url) = (true, Some("http://127.0.0.1:9".into()));
    let (cr, cout) = run_tune(Mock::of(0), ca);
    assert!(cr["cancelled"] == true && cout.text.contains("\"cancelled\""));
}
#[test]
fn fingerprint_skips_noops() {
    let (mk, mut a) = (Mock::of(2), guarded());
    a.extra.insert("passes".into(), json!(1));
    a.scope_rows = true;
    let (t, o) = run_tune(mk.clone(), a);
    assert!(mk.spots.borrow().iter().all(|s| *s == Some(false)));
    assert!(o.notes.iter().any(|n| n.starts_with("stage shape")));
    let (k, tr) = ("cuda_picked_bf16:max_rows,rows=1..1", arr(&t, "trials"));
    let hv = |np: bool, v| {
        tr.iter()
            .any(|x| x["knob"] == k && x["value"] == v && (x["status"] == "noop") == np)
    };
    let ran = |x: &&Value| x["knob"] == k && x["status"] != "noop";
    assert!(hv(true, 1) && hv(true, 16) && hv(false, 0) && tr.iter().filter(ran).count() == 1);
    let sh = json!([["cuda_picked_bf16:min_blocks,rows=1..1", 4]]);
    assert!(t["shape"] == sh && *mk.applies.borrow() <= 16);
}
#[test]
fn stages_write_recipe() {
    let t = run_m(0, &["rules", "shape"], &["128x4x1", "256x4x1:prefill"], &[]).0;
    let sh = arr(&t["recipe"], "shape");
    assert!(t["recipe"]["favor"] == "fast_r" && !sh.is_empty());
    let end = |e: &Value| e[0].as_str().unwrap().ends_with(",rows=1..1");
    assert!(sh.iter().all(end) && t["scorecard"][1]["rows"] == json!([2, 256]));
}
#[test]
fn smart_search_gates() {
    let n1 = &[("noise_samples", json!(1))];
    let t = run_m(3, &["engine"], &[], n1).0;
    assert!(ENG.iter().all(|&(k, v)| has_sh(&t, k, v)));
    let no = |k| !has(&t, "trials", "knob", k);
    assert!(no("metal_replay:first_chunk") && no("lanes:max_rows") && no("coalesce:min_prefix"));
    let reg = &["128x32x1", "128x32x4", "256x1x1:prefill"];
    let bt = run_m(3, &["shape", "engine"], reg, n1).0;
    let btr = arr(&bt, "trials");
    let kn = |s: &str, x: &Value| x["knob"].as_str().is_some_and(|k| k.contains(s));
    let has_k = |s: &str| btr.iter().any(|x| kn(s, x));
    let want = ["k1:w,rows=1..1", "k4:w,rows=2..4", "kp:w,rows=5..256"];
    assert!(want.into_iter().all(has_k));
    assert!(has(&bt, "trials", "stage", "engine") && btr.iter().any(|x| x["skipped_guards"] == 2));
    let ex = &[("passes", json!(1)), ("parallel_sweep", json!(false))];
    let tn = run_m(6, &["shape"], &[], ex).0;
    let nf = &tn["noise_floor"][0];
    assert!(nf["samples"] == 3 && tn["shape"] == json!([["k1:w", 4]]));
    assert!(nf["half_spread_pct"].as_f64().unwrap() >= 1.9);
    let tr = arr(&tn, "trials");
    let cnt = |k: &str| tr.iter().filter(|x| x["knob"] == k).count();
    let rej = |x: &Value| x["value"] == 2 && x["status"] == "rejected";
    assert!(tr.iter().any(rej) && cnt("k1:w") <= 11 && cnt("k_cold:w") == 5);
}
#[test]
fn bundle_and_quarantine() {
    let (n1, p1) = (&[("noise_samples", json!(1))], &[("passes", json!(1))]);
    let (tb, apps) = run_m(4, &["shape"], &[], p1);
    assert!(has_sh(&tb, "k_attn:w", 3) && has_sh(&tb, "k_moe:w", 4) && has_sh(&tb, "k_proj:w", 2));
    assert!(has(&tb, "trials", "status", "bundle") && apps <= 7);
    let q = arr(&tb, "quarantined");
    assert!(q.contains(&json!("k_c:m")));
    for k in ["k_q:fp8_q", "k_proj:a4", "k_attn:fast_exp2", "k_moe:gqa_mx8"] {
        assert!(q.contains(&json!(k)) && !has(&tb, "trials", "knob", k));
    }
    let al = &[("passes", json!(1)), ("allow_lossy", json!(true))];
    let opt = run_m(4, &["shape"], &[], al).0;
    assert!(has(&opt, "pending", "knob", "k_q:fp8_q") && has(&opt, "pending", "status", "quality"));
    let bi = run_m(5, &["shape"], &[], p1).0;
    assert!(has_sh(&bi, "k_attn:w", 3) && has_sh(&bi, "k_proj:w", 2) && !has_sh(&bi, "k_moe:w", 4));
    assert!(has(&bi, "trials", "status", "parity"));
    let (fl, fa) = run_m(3, &["shape"], &[], &[("passes", json!(1)), n1[0].clone()]);
    assert!(has(&fl, "trials", "status", "bundle") && fa <= 28);
    let ev = run_m(6, &["kept"], &[], &[("noise_samples", json!(2))]).0;
    let d = |v: &Value| (v.as_f64().unwrap() - 99.0).abs() < 1e-6;
    assert!(d(&ev["scorecard"][0]["before"]) && d(&ev["baseline"]["decode_tps"]));
}
fn run_x(mk: Rc<Mock>, ex: &[(&str, Value)], o: Option<PathBuf>) -> Result<Value, Stop> {
    let mut a = Args::default();
    (a.stages, a.output) = (vec!["shape".into()], o);
    a.extra = ex.iter().map(|(k, v)| ((*k).into(), v.clone())).collect();
    Ok(run_res(mk, a)?.0)
}
#[test]
fn anchors_pairs_resume() {
    let tmp = |n: &str| tessera_testkit::scratch(&format!("tune-{}-{n}", std::process::id()));
    let (j, out) = (tmp("j.jsonl"), tmp("out.toml"));
    let mk = Mock::of(10);
    let t = run_x(mk.clone(), &[("journal", json!(j))], None).unwrap();
    let (nf, tr) = (&t["noise_floor"][0], arr(&t, "trials"));
    assert!(has_sh(&t, "k:w", 3) && mk.phases.borrow().contains(&json!("decode")));
    let neg = |k: &str| nf[k].as_f64().unwrap() < 0.0;
    let clear = |x: &Value| x["value"] == 1 && x["reason"] == "clear regression" && x["pairs"] == 0;
    assert!(neg("drift_pct") && neg("reload_penalty_pct") && tr.iter().any(clear));
    let tuned = Mock::of(10);
    *tuned.shape.borrow_mut() = arr(&t, "shape").to_vec();
    let r = run_x(tuned, &[("resume", json!(j))], None).unwrap();
    let scored = arr(&r, "trials").iter().any(|x| x["score"].is_number());
    assert!(r["recipe"] == t["recipe"] && !scored);
    let j2 = tmp("j2.jsonl");
    let (rj, mg) = (("resume", json!(j)), ("min_gain", json!(0.02)));
    assert!(run_x(Mock::of(10), &[rj, ("journal", json!(j2)), mg], None).is_err());
    std::fs::write(&j, std::fs::read_to_string(&j).unwrap() + "{\"kind\":\"tri").unwrap();
    let (again, text) = (Mock::of(10), || std::fs::read_to_string(&j).unwrap());
    *again.shape.borrow_mut() = arr(&t, "shape").to_vec();
    assert!(run_x(again, &[("resume", json!(j))], None).is_ok());
    let ok = |l: &str| serde_json::from_str::<Value>(l).is_ok();
    assert!(text().lines().all(ok) && !j2.exists());
    let jp = JournalPaths {
        journal: Some(j.clone()),
        resume: Some(j.clone()),
    };
    let rd = super::store::journal_read(&jp).unwrap();
    let n = rd["records"].as_array().unwrap().len();
    assert!(
        super::store::journal_commit(
            &jp,
            &json!({"records": n, "bytes": rd["bytes"], "digest": "0".repeat(64)})
        )
        .is_err()
    );
    let dup = tmp("dup");
    std::fs::write(&dup, "occupied\n").unwrap();
    let jp_dup = JournalPaths {
        journal: Some(dup.clone()),
        resume: Some(j.clone()),
    };
    assert!(
        super::store::journal_commit(
            &jp_dup,
            &json!({"records": n, "bytes": rd["bytes"], "digest": rd["digest"]})
        )
        .is_err()
    );
    assert!(super::store::journal_append(&jp_dup, &json!({"kind": "header"})).is_err());
    let _ = std::fs::remove_file(&dup);
    let bad = |b| run_x(Mock::of(10), &[b], Some(out.clone())).is_err();
    assert!(bad(("resume", json!(tmp("none")))) && bad(("journal", json!(out))));
    let torn = tmp("torn");
    std::fs::write(&out, "keep").unwrap();
    std::fs::write(&torn, "keep").unwrap();
    assert!(bad(("resume", json!(out))) && bad(("resume", json!(torn))));
    assert!(std::fs::read_to_string(&torn).unwrap() == "keep");
    let n = run_x(Mock::of(11), &[], Some(out.clone())).unwrap();
    assert!(arr(&n, "accepted").is_empty() && std::fs::read_to_string(&out).unwrap() == "keep");
    let pairs = |x: &Value| x["pairs"].as_u64().unwrap_or(0) <= 4;
    let rej = |x: &Value| x["pairs"] == 4 && x["status"] == "rejected";
    assert!(arr(&n, "trials").iter().all(pairs) && arr(&n, "trials").iter().any(rej));
    let drift = n["verdict"].as_str().unwrap().contains("is drift");
    assert!(n["final_verdict"] == "unchanged" && drift);
    let _ = [j, out, torn, j2].map(std::fs::remove_file);
}
#[test]
fn gate_and_skip() {
    let (mut a, out) = (Args::default(), tessera_testkit::scratch("tune-gate.toml"));
    a.regimes = ["128x32x4", "64x1x1:prefill"]
        .map(|r| super::parse_guard(r).unwrap())
        .into();
    a.output = Some(out.clone());
    a.extra.insert("strict_final".into(), json!(true));
    let src = BUILTIN.replace("export function run(", "function tuneRun(");
    let body = r#"const s = host("schema", null), all = regimesOf(c, s).all; const ctx = newContext(c, s, host("recipe", null), host("explain", Object.assign({ recipe: {} }, lowerRows(c, all))));
const g = (at, stage, cand) => { ctx.at = at; return guardCheck(ctx, ctx.bestExplain, cand, { stage }).results.map((r) => Boolean(r.skipped)); }; const l = withFields(ctx.best, { launch: { graphs: false } });
const out = [g(1, "shape", ctx.best), g(1, "launch", ctx.best), g(1, "shape", l), g(0, "shape", ctx.best)]; ctx.accepted = [{}]; sendChecked(ctx, (ctx.best = withFields(ctx.start, { shape: [["k1:w", 4]] })), "t");
const ok = { gain_pct: 0, ci_lo_pct: -1, ci_hi_pct: 1, n: 3 }, fin = (p, q, pp = {}) => { ctx.best = withFields(ctx.start, { shape: [["k1:w", 4]] }); finalGate(ctx, [p, q], pp, []); return ctx.finalVerdict; };
const v = [fin({ gain_pct: -1, ci_lo_pct: -2, ci_hi_pct: -0.5, n: 3 }, ok), fin({ gain_pct: 1, ci_lo_pct: 1, ci_hi_pct: 1, n: 1 }, ok), fin({ gain_pct: 2, ci_lo_pct: 1, ci_hi_pct: 3, n: 3 }, { gain_pct: -50, ci_lo_pct: -60, ci_hi_pct: -40, n: 3 }), fin({ gain_pct: 2, n: 0 }, { gain_pct: -50, paired: false }, null)];
const s1 = { step_rate: 9, decode_tps: 9 }, t1 = { decode_tps: 9 }, lock = pairedRow(ctx, { target: "decode" }, [s1, t1], [s1, t1], 0, 0, false).failed;
const spA = [{ decode_tps: 9, spills_by_family: { k: 64 } }, { decode_tps: 9, spills_by_family: {} }], spB = [{ decode_tps: 10, spills_by_family: {} }, { decode_tps: 10, spills_by_family: { k: 64 } }];
const pSpill = pairedRow(ctx, { target: "decode" }, spA, spB, 0, 0, true).failed, uDeliv = plainRow(ctx, { target: "decode" }, { step_rate: 100, decode_tps: 200 }, { step_rate: 103, decode_tps: 100 }).failed;
ctx.schema.rules = []; const badAcc = !acceptOk(ctx.start, { stage: "shape", knob: "k1:w", value: 4, gain_pct: 2, best: withFields(ctx.start, { shape: [["k1:w", 4]], compute: "bf16" }) }, ["shape"], ctx) && !acceptOk(ctx.start, { stage: "shape", knob: "k1:w", value: 1.5, gain_pct: 1, best: withFields(ctx.start, { shape: [["k1:w", 1.5]] }) }, ["shape"], ctx) && !acceptOk(ctx.start, { stage: "shape", knob: "x:fp8_q", value: 1, gain_pct: 1, best: withFields(ctx.start, { shape: [["x:fp8_q", 1]] }) }, ["shape"], ctx) && !acceptOk(ctx.start, { stage: "rules", knob: "favor", value: "x", gain_pct: 1, best: withFields(ctx.start, { favor: "x" }) }, ["rules"], ctx);
const okSpan = acceptOk(ctx.start, { stage: "shape", knob: "k1:w,rows=1..4", value: 4, gain_pct: 2, best: withFields(ctx.start, { shape: [["k1:w,rows=1..4", 4]] }) }, ["shape"], ctx) && acceptOk(ctx.start, { stage: "shape", knob: "k1:w,rows=1..4=4+k1:w,rows=5..8=8", value: 2, gain_pct: 2, best: withFields(ctx.start, { shape: [["k1:w,rows=1..4", 4], ["k1:w,rows=5..8", 8]] }) }, ["shape"], ctx);
const df = pairStats([0, 0.01, 0.02], 0.2, 12).df === 8 && pairStats([0, 0.01], 0.2, 8).df === 1, dr = same(draftAsk({ draft_custom: true, draft_shape: [] }, { draft_custom: false, draft_shape: [] }), { draft_reset: true });
const h0 = host; host = (k, x) => Object.assign(h0(k, x), k === "recipe" ? { applying: true } : {}); syncLive(ctx); host = h0; const full = ctx.live === null && Object.keys(changed(null, ctx.start)).length === 6;
ctx.live = withFields(ctx.start, { draft_shape: [], draft_custom: false }); const h1 = host; host = (k, x) => k === "apply" ? { applying: true, error: "oom", recovered: true } : k === "recipe" ? { recipe: ctx.start, draft: { shape: [] }, draft_custom: false, applying: false, closed: false, error: "oom", recovered: true } : h1(k, x);
const e1 = applyOnce(ctx, withFields(ctx.live, { shape: [["k1:w", 2]] }), { shape: [["k1:w", 2]] }, { draft_reset: true }), e2 = applyOnce(ctx, withFields(ctx.live, { shape: [["k1:w", 3]] }), { shape: [["k1:w", 3]] }, { draft_reset: true });
let mm = false, budTo = false, lostPost = false, lateM = false, prFail = false, spBud = false, clk = 0, pc = 0; host = (k, x) => k === "apply" ? { applying: true, settled_recipe: ctx.start, settled_draft: { shape: [["k:w", 2]] }, draft_custom: false } : h1(k, x); try { applyOnce(ctx, withFields(ctx.start, { draft_shape: [["k:w", 1]], draft_custom: true }), {}, { draft: { shape: [["k:w", 1]] } }); } catch (e) { mm = isFatalReloadError(e); } host = h1; ctx.phase = "setup"; ctx.config.args = { max_measures: 1 }; const setupCap = !fits(ctx, 0, 2); ctx.config.args = { max_reloads: 2 }; ctx.reloads = 1; ctx.live = ctx.start; const destCap = !fits(ctx, 1, 0, withFields(ctx.start, { shape: [["k1:w", 4]] })) && fits(ctx, 1, 0, ctx.start); ctx.startedS = 0; ctx.config.args = { max_seconds: 10 }; ctx.reloads = 0; host = (k, x) => k === "clock" ? clk : k === "apply" ? ((clk = 12), (() => { throw new Error("reload #7 did not settle within 2s"); })()) : k === "recipe" ? { recipe: ctx.start, load_id: 7, applying: false, closed: false } : h1(k, x); try { applyOnce(ctx, withFields(ctx.start, { shape: [["k1:w", 4]] }), { shape: [["k1:w", 4]] }, null); } catch (e) { budTo = e instanceof BudgetError && sameState(ctx.live, ctx.start); } clk = 0; host = (k, x) => k === "clock" ? clk : k === "apply" ? ((clk = 12), (() => { throw new Error("reload did not settle: transport"); })()) : k === "recipe" ? { recipe: ctx.start, load_id: 0, applying: false, closed: false } : h1(k, x); try { applyOnce(ctx, withFields(ctx.start, { shape: [["k1:w", 4]] }), { shape: [["k1:w", 4]] }, null); } catch (e) { lostPost = !(e instanceof BudgetError) && isFatalReloadError(e); } clk = 0; host = (k, x) => k === "clock" ? clk : k === "measure" ? ((clk = 12), h1(k, x)) : h1(k, x); try { measureRegimeTokens(ctx.regimes[0], ctx); } catch (e) { lateM = e instanceof BudgetError; } ctx.config.args = {}; ctx.live = ctx.start; host = (k, x) => k === "apply" ? (++pc === 1 ? { applying: true, settled_recipe: withFields(ctx.start, { favor: "r1" }) } : (() => { throw new Error("reload worker stopped"); })()) : h1(k, x); try { probeRejectedRules(ctx, { decode: [{ findings: [{ rule: "fb", kernel: "k", count: 1, rejections: [{ rule: "r1", reason: "c" }] }] }] }, { decode_tps: 10 }, "decode"); } catch (e) { prFail = isFatalReloadError(e); } host = h1; ctx.phase = "search"; ctx.hasDraft = true; ctx.schema.reload_mode = "retune"; ctx.config.args = { max_reloads: 1 }; ctx.reloads = 0; ctx.live = withFields(ctx.start, { draft_shape: [], draft_custom: true }); try { send(ctx, withFields(ctx.live, { shape: [["k1:w", 2]], draft_shape: [["k:w", 1]] })); } catch (e) { spBud = e instanceof BudgetError; } ctx.config.args = {}; ctx.phase = "setup"; const fatal = isFatalReloadError(new Error("HTTP 500: reload did not settle")) && !isFatalReloadError("a speculative server cannot reload this knob"); return { out, v, full, fatal, more: lock && pSpill && uDeliv && badAcc && okSpan && df && dr && e1.error === "oom" && e2.error === "oom" && mm && setupCap && destCap && budTo && lostPost && lateM && prFail && spBud && ctx.rejected.verdict === "regressed", shape: host("recipe", null).recipe.shape, saved: ctx.saved };"#;
    let src = format!("{src}export function run(c) {{ {body} }}");
    let v = run_src(Mock::of(3), a, &src).unwrap().0;
    assert!(
        v["out"] == json!([[true], [false], [false], [false]]) && v["full"] == true && v["fatal"] == true && v["more"] == true
    );
    assert!(v["v"] == json!(["regressed", "inconclusive", "regressed", "regressed"]));
    assert!(v["shape"] == json!([]) && v["saved"].is_null() && !out.exists());
}

/// A `/tune/*` server. `fast` lowers kernel time and shifts logprobs.
fn mock() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let recipe = Arc::new(Mutex::new(json!({"pins": "bf16"})));
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut reader = BufReader::new(stream.unwrap());
            let (mut head, mut len, mut auth) = (String::new(), 0, None);
            reader.read_line(&mut head).unwrap();
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let lo = line.to_lowercase();
                if let Some(n) = lo.strip_prefix("content-length:") {
                    len = n.trim().parse().unwrap();
                } else if lo.starts_with("authorization:") {
                    auth = line.split_once(':').map(|(_, v)| v.trim().to_string());
                }
                if line.trim().is_empty() {
                    break;
                }
            }
            let mut body = vec![0; len];
            reader.read_exact(&mut body).unwrap();
            let ask: Value = serde_json::from_slice(&body).unwrap_or_default();
            let mut now = recipe.lock().unwrap();
            let fast = now["shape"] == json!([["k", 1]]);
            let path = head.split(' ').nth(1).unwrap_or_default();
            let reply = match path {
                "/tune/schema" => json!({"auth": auth}),
                "/tune/recipe" => json!({"recipe": *now, "applying": false}),
                "/tune/apply" => {
                    for (k, v) in ask["recipe"].as_object().unwrap() {
                        match k.as_str() {
                            "dtype" if v != &json!([]) => now["pins"] = json!("fp8"),
                            "dtype" => {}
                            _ => now[k] = v.clone(),
                        }
                    }
                    json!({"applying": false})
                }
                "/tune/measure" => {
                    let t = if fast { 1.0 } else { 2.0 };
                    json!({"seconds": t, "tokens": 9, "prompt_tokens": 8,
                        "streams": [{"tokens": 9, "first": 0.5, "last": t, "cached": 0}],
                        "spent": {"mm": {"seconds": t / 2.0}, "attn": {"seconds": 0.1}}})
                }
                _ => {
                    let lp = if fast { -0.2 } else { -0.1 };
                    json!({"choices": [{"logprobs": {"tokens": ["a"],
                        "top_logprobs": [{"a": lp, "b": -3.0}]}}]})
                }
            };
            drop(now);
            let text = reply.to_string();
            let mut out = reader.into_inner();
            write!(out, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{text}", text.len()).unwrap();
        }
    });
    url
}

/// Paired ABBA, kernel deltas, revert and the KL gate.
#[test]
fn mcp_tune_routes() {
    let (mut servers, url) = (Servers::default(), mock());
    let mut call = |name: &str, mut args: Value| {
        args["url"] = json!(url);
        let params = json!({"name": name, "arguments": args});
        let reply = ask(
            &mut servers,
            json!({"id": 1, "method": "tools/call", "params": params}),
        );
        reply["result"]["structuredContent"]["records"][0].clone()
    };
    let patch = json!({"recipe": {"shape": [["k", 1]]}});
    let job = json!({"prompt_tokens": 8, "tokens": 9});
    let m = |compare: Value, target: &str| json!({"measure": job, "target": target, "compare": compare});
    let ab = call("tune_measure", m(patch.clone(), "decode"));
    let gain = ab["gain_pct"].as_f64().map(f64::round);
    assert_eq!((&ab["split"], gain), (&json!(true), Some(200.0)));
    assert_eq!(
        ab["kernels"][1],
        json!({"kernel": "mm", "a_us": 1e6, "b_us": 5e5, "delta_us": -5e5})
    );
    assert_eq!(call("tune_recipe", json!({}))["recipe"]["shape"], json!([]));
    let gate = |max: f64| json!({"ask": patch, "prompts": ["p"], "tokens": 1, "max_mean_kl": max});
    assert_eq!(call("tune_quality_gate", gate(0.1))["pass"], true);
    assert_eq!(call("tune_quality_gate", gate(1e-6))["pass"], false);
    let dtype = json!({"recipe": {"dtype": [1]}});
    call("tune_measure", m(dtype, "decode"));
    assert_eq!(call("tune_recipe", json!({}))["recipe"]["pins"], "bf16");
    let bad = [
        ("prompts", json!(null)),
        ("prompts", json!([])),
        ("tokens", json!(0)),
        ("max_kl", json!("1")),
    ];
    for (key, value) in bad {
        let mut args = gate(1.0);
        args[key] = value;
        assert!(call("tune_quality_gate", args).is_null(), "{key}");
    }
    for (n, a) in [("tune_measure", m(json!({"recipe": {}, "draft_reset": true}), "decode")), ("tune_measure", m(json!(null), "x")), ("tune_explain", json!({"ask": "x"}))] {
        assert!(call(n, a).is_null(), "{n}");
    }
    assert_eq!(ask(&mut servers, json!({"id": 2, "method": "tools/call", "params": {"name": "tune_schema", "arguments": {"handle": "x"}}}) )["result"]["isError"], true);
    assert_eq!(ask(&mut servers, json!({"id": 3, "method": "tools/call", "params": {"name": "tune_bogus"}}))["error"]["code"], -32602);
    assert_eq!(RemoteBackend::new(&url).with_api_key(Some("k1".into())).schema().unwrap()["auth"], "Bearer k1");
}
#[test]
fn blind_spots() {
    let body = r#"const s={ranked:true,slots:8,prefill_rows:512,draft:{block:7},knobs:[{kernel:"picked_trellis_moe_prefill",name:"min_rows_per_expert",least:1,most:16,default:2},{kernel:"metal",name:"x",least:0,most:4,default:1},{kernel:"lanes",name:"router",least:0,most:1,default:null},{kernel:"arx_sum",name:"two_shot_bytes",least:0,most:67108864,default:null},{kernel:"grid_sum",name:"min_bytes",least:0,most:67108864,default:8192},{kernel:"spec",name:"conf_stop",least:0,most:100,default:50,live:true},{kernel:"spec",name:"tree_budget",least:0,most:64,default:0,live:false},{kernel:"batch",name:"reserve_mib",least:0,most:4096,default:0},{kernel:"tree_attn",name:"mla_mx8",least:0,most:1,default:1}]};const regs=regimesOf({prompt_tokens:128,tokens:32,streams:1,target:"decode",regimes:[1,4,8].map((n)=>({prompt_tokens:128,tokens:32,streams:n,target:"decode"})).concat([{prompt_tokens:512,tokens:1,streams:1,target:"prefill"}])},s);const capRegs=regimesOf({regimes_auto:true,prompt_tokens:32,tokens:32,streams:1,target:"decode"},{slots:8,prefill_rows:32,draft:{block:7,draft_k:7}});const sc={prefill_rows:512,draft:{block:7,draft_k:2}};const lr=lowerRows({prompt_tokens:128,tokens:32,streams:1,guards:[]},regs.all,s);const cl=lowerRows({prompt_tokens:128,tokens:32,streams:1,guards:[]},[{prompt_tokens:128,tokens:32,streams:1,target:"decode"}],sc);const ex={decode:[{target:{rows:64},values:[{kernel:"picked_trellis_moe_prefill",name:"min_rows_per_expert",rule:"picked_trellis_moe_prefill",value:2,chosen:false},{kernel:"metal",name:"x",rule:"metal",value:1,chosen:false}]}]};const ctx={schema:s,best:{shape:[]},drafted:true,sums:null,config:{args:{}},metrics:{spent:{tessera_arx_reduce:{seconds:0.01,count:1},lane_sum:{seconds:0.002,count:1},cuda_dh_screen:{seconds:0.005,count:1}}}};const ed=engineKnobs(ctx,[]).map((k)=>k.key),es=engineKnobs(ctx,["spec:tree_budget"]).map((k)=>k.key);return{ok:same(lr.rows,[1,4,8,32,64])&&same(regs.all.map((r)=>r.rows),[[1,8],[9,32],[33,64],[65,512]])&&same(capRegs.all.map((r)=>r.rows),[[1,8],[9,32],[33,64],[9,32]])&&verifyRowsOf(1,sc)===3&&spotKey("k:n",{scope_rows:true,target:"decode",streams:1},sc)==="k:n,rows=3..3"&&same(cl.rows,[1,3])&&same(activeKnobs(s,ex,[],"decode",8).map((k)=>k.key),["picked_trellis_moe_prefill:min_rows_per_expert"])&&ed.includes("lanes:router")&&ed.includes("arx_sum:two_shot_bytes")&&ed.includes("spec:conf_stop")&&!ed.includes("spec:tree_budget")&&!ed.includes("batch:reserve_mib")&&same(es,["spec:tree_budget"])&&commActive(ctx,"arx_sum")&&!commActive(ctx,"grid_sum")&&familyMatches("cuda_dh_screen","dualhead")&&familyMatches("cuda_dh_screen","cuda_screened_head")&&engineKnobSpec(s.knobs[3],null).most===16777216&&regimeAsk({prompt_tokens:128,tokens:32,streams:8,target:"decode"},ctx,null).prompts.length===8&&isLossyKnob({name:"mla_mx8"})};"#;
    let src = format!("{}\nexport function run(c) {{ {body} }}", BUILTIN.replace("export function run(", "function tuneRun("));
    assert_eq!(run_src(Mock::of(0), Args::default(), &src).unwrap().0["ok"], json!(true));
}
