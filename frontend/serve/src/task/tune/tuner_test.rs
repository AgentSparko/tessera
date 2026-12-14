use super::tuner::{Asked, Measure, Reload, ReloadMode, Tuner, prepare, prompts, reopen, run};
use super::{FIXED_REFUSAL, Fixed};
use crate::task::intake::Waker;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;
use tessera_engine::testing::host_settings;
use tessera_engine::turns::Turns;
use tessera_engine::{Drafter, Engine, Graph, Norm, Probe, Recipe};
use tessera_models::decoder::{Config, stepper};
use tessera_models::dflash;
use tessera_models::shared::Swiglu;
use tessera_routes::Slot;
use tessera_routes::mocks::{MockGenerator, MockTokens, RULES, done, json, loaded_as, token};
use tessera_tasks::api::{Generator, Params, Sink, Tune};
use tessera_tasks::tune::{Lowers, Phase, Rows, merge_recipe};
/// The mocks, with a tuner over a host toy model.
fn slot() -> Slot {
    tuned(ReloadMode::Full).0
}
/// Host toy engine, graph, and a recipe barring `k`.
fn toy() -> (Engine, Graph, Recipe) {
    let g = stepper::<Norm, Swiglu>(&Config::toy(1, 16));
    let mut recipe = Recipe::default();
    recipe.barred.push("k".into());
    recipe.pins.mixed.insert("experts".into(), vec![2, 3]);
    let engine = Engine::open(g.clone(), 16, &recipe, &host_settings()).unwrap();
    (engine, g, recipe)
}
/// The tuner under `mode`, too. Its recipe bars `k`.
fn tuned(mode: ReloadMode) -> (Slot, Arc<Tuner>) {
    let (engine, g, recipe) = toy();
    let asker = Turns::new(RULES).seat("m", 0, 0).asker();
    let tuner = Tuner::new("m", &engine, &g, 4, &recipe, (Waker::Seat(asker), None));
    let tuner = Arc::new(tuner.slots(4).reload_mode(mode));
    let mock = Arc::new(MockGenerator::default());
    (loaded_as(&mock, |m| m.tune = Some(tuner.clone())), tuner)
}
fn err_text(body: &Value) -> &str {
    body["error"]["message"].as_str().unwrap_or("")
}
/// The status and error text of a recipe with `shape`.
fn refused(slot: &Slot, path: &str, shape: Value) -> (u16, String) {
    let (status, body) = json(slot, path, Some(json!({"recipe": {"shape": shape}})));
    (status, err_text(&body).into())
}
#[test]
fn apply_keeps_fields() {
    let (slot, tuner) = tuned(ReloadMode::Full);
    let ask = json!({"recipe": {"shape": [["attn_res:warps", 4]]}});
    let (status, body) = json(&slot, "/tune/apply", Some(ask.clone()));
    assert_eq!((status, &body["applying"]), (200, &json!(true)));
    assert_eq!(json(&slot, "/tune/apply", Some(ask.clone())).0, 400);
    let asked = tuner.take().unwrap();
    assert_eq!(asked.recipe.barred, ["k"]);
    assert_eq!(asked.recipe.pins.mixed.get("experts"), Some(&vec![2, 3]));
    assert_eq!(asked.recipe.shape.get("attn_res", "warps"), Some(4));
    // Other ranks get the same ask to lower.
    let sent: Value = serde_json::from_slice(&asked.ask).unwrap();
    assert_eq!(sent, ask);
}
#[test]
fn reload_stages() {
    let asked = || Asked {
        recipe: Recipe::default(),
        draft: None,
        ask: Vec::new(),
        live: false,
        draft_reset: false,
        force: false,
    };
    let mut reload = Reload::default();
    assert!(!reload.applying() && reload.take().is_none());
    reload.ask(asked()).unwrap();
    assert!(reload.applying() && reload.ask(asked()).is_err());
    assert!(reload.take().is_some());
    // Loading: nothing to take, and a new apply waits.
    assert!(reload.take().is_none() && reload.applying());
    assert!(reload.ask(asked()).is_err());
    reload.done(0.5, Some("failed".into()));
    assert!(!reload.applying() && reload.fenced(0, None).unwrap_err().contains("changed"));
    assert_eq!(reload.fenced(1, Some(asked())), Ok(2));
    let busy = reload.fenced(1, None).unwrap_err();
    assert!(busy.contains("already running"));
    reload.close("x".into());
    let g = reload.generation;
    reload.close("y".into());
    assert!(reload.generation == g && reload.fenced(g, None).is_err());
}
#[test]
fn load_ids_and_abort() {
    let (slot, tuner) = tuned(ReloadMode::Full);
    let w = json!({"recipe": {"shape": [["attn_res:warps", 4]]}});
    let apply_id = || json(&slot, "/tune/apply", Some(w.clone())).1["load_id"].clone();
    let rec = || json(&slot, "/tune/recipe", None).1;
    assert_eq!(apply_id(), 1);
    let asked = tuner.take().unwrap();
    tuner.remember((asked.recipe.clone(), lw(1), json!(1)));
    tuner.loaded(&toy().0, &asked.recipe, 0.0, None);
    assert!(tuner.cached(&asked.recipe, &lw(1)).is_none());
    assert!(rec()["error"].is_null() && rec()["load_id"] == 1 && rec()["closed"] == false);
    let w = json!({"recipe": {"shape": [["attn_res:warps", 2]]}});
    assert_eq!(json(&slot, "/tune/apply", Some(w.clone())).1["load_id"], 2);
    tuner.take().unwrap();
    // A worker leaving fails the reload and refuses later applies.
    drop(tuner.guard());
    let r = rec();
    assert!(r["applying"] == false && r["error"] == "reload aborted" && r["load_id"] == 2);
    assert_eq!(r["closed"], true);
    let (status, body) = json(&slot, "/tune/apply", Some(w));
    assert!(status != 200 && err_text(&body).contains("worker stopped"));
}
#[test]
fn prepare_lowers_ask() {
    let (engine, _, now) = toy();
    let ask = |warps: u64| {
        let ask = json!({"recipe": {"shape": [["attn_res:warps", warps]]}});
        serde_json::to_vec(&ask).unwrap()
    };
    let recipe = prepare(&engine, &now, &ask(4), 4).unwrap();
    assert_eq!(recipe.barred, ["k"]);
    assert_eq!(recipe.pins.mixed.get("experts"), Some(&vec![2, 3]));
    assert_eq!(recipe.shape.get("attn_res", "warps"), Some(4));
    let refused = prepare(&engine, &now, &ask(99), 4).unwrap_err();
    assert!(refused.contains("takes 1 to 32"), "{refused}");
}
#[test]
fn measure_streams() {
    let built = |ask: Value| {
        let ask: Measure = serde_json::from_value(ask).unwrap();
        let each = prompts(&MockTokens, &ask).unwrap();
        let text = |p: &Vec<u32>| p.iter().filter_map(|&c| char::from_u32(c)).collect();
        each.iter().map(text).collect::<Vec<String>>()
    };
    assert_eq!(built(json!({"prompt_tokens": 5, "tokens": 1})), ["The q"]);
    let ask = json!({"prompt_tokens": 6, "tokens": 2, "streams": 2, "text": "abcd"});
    assert_eq!(built(ask.clone()), ["abcdab", "cdabcd"]);
    let p = json!({"prompts": ["hi", "yo"], "tokens": 1});
    assert_eq!(built(p), ["hi", "yo"]);
    let each = prompts(&MockTokens, &serde_json::from_value(ask).unwrap()).unwrap();
    let mut spec = tessera_engine::SpecStats::default();
    spec.record(3, 2);
    let mock = MockGenerator {
        spec: Some(spec.clone()),
        ..Default::default()
    };
    let ran = run(each, 2, &mock).unwrap();
    assert_eq!(ran.len(), 2);
    for r in &ran {
        let ok =
            r.spec.as_ref() == Some(&spec) && (r.prompt_tokens, r.tokens, r.cached) == (6, 2, 3);
        assert!(ok && r.first <= r.last && r.last <= Some(r.seconds));
    }
    let (slot, s, ctx) = (slot(), "`streams` takes 1 to 4", "exceeds context (16)");
    for (raw, want) in [
        (r#"{"prompt_tokens":2,"streams":0}"#, s),
        (r#"{"prompt_tokens":2,"streams":5}"#, s),
        (r#"{"prompt_tokens":0}"#, "at least 1"),
        (r#"{"prompt_tokens":17}"#, ctx),
        (r#"{"prompt_tokens":2,"text":""}"#, "`text` has no tokens"),
        ("{}", "give `prompt_tokens` or `prompts`"),
        (r#"{"prompts":[]}"#, "`prompts` takes 1 to 4"),
        (r#"{"prompts":[""]}"#, "`prompts` entry has no tokens"),
        (r#"{"prompts":["0123456789abcdef0"]}"#, ctx),
        (r#"{"prompts":["a"],"text":"b"}"#, "`prompts` conflicts"),
        (r#"{"prompts":["a"],"prompt_tokens":99}"#, "conflicts"),
        (r#"{"prompts":["a"],"streams":9}"#, "`prompts` conflicts"),
        (r#"{"prompt_tokens":2,"tokens":0}"#, "at least 1"),
        (r#"{"prompt_tokens":2,"tokens":17}"#, ctx),
        (r#"{"prompt_tokens":2,"tokens":18446744073709551615}"#, ctx),
    ] {
        let mut ask: Value = serde_json::from_str(raw).unwrap();
        if ask.get("tokens").is_none() {
            ask["tokens"] = json!(1);
        }
        let (st, b) = json(&slot, "/tune/measure", Some(ask));
        assert!(st == 400 && err_text(&b).contains(want), "{st}: {b}");
    }
    for streams in [8, 65] {
        let ask = json!({"prompt_tokens": 12, "tokens": 1, "streams": streams});
        let each = prompts(&MockTokens, &serde_json::from_value(ask).unwrap()).unwrap();
        let firsts: BTreeSet<u32> = each.iter().map(|p| p[0]).collect();
        assert!(firsts.len() == streams && each.iter().all(|p| p.len() == 12));
    }
}
/// Shows `0` tokens, waits, then ends at `1`.
struct Delayed(usize, usize);
impl Generator for Delayed {
    fn generate(&self, _: Vec<u32>, _: Params, mut sink: Sink) -> Result<(), tessera_tasks::Error> {
        for id in 0..self.0 as u32 {
            sink(token(id, ""));
        }
        std::thread::sleep(Duration::from_millis(20));
        sink(done("", self.1));
        Ok(())
    }
}
#[test]
fn measure_times_tokens() {
    let ran = |s, t| run(vec![vec![1]], 4, &Delayed(s, t)).unwrap().remove(0);
    // A stop id step adds time after the last token.
    let late = ran(2, 2);
    let (first, last) = (late.first.unwrap(), late.last.unwrap());
    assert!(
        first <= last && last + 0.015 < late.seconds && late.token_ids == [0, 1],
        "{late:?}"
    );
    let none = ran(0, 0);
    assert!(none.first.is_none() && none.last.is_none() && none.token_ids.is_empty());
    // A cut stop ends on a token only `Done` counts.
    let cut = ran(1, 2);
    assert!(cut.last == Some(cut.seconds) && cut.token_ids == [0]);
}
#[test]
fn reopen_shapes() {
    let shaped = |warps| {
        let mut recipe = Recipe::default();
        recipe.shape.set("attn_res:warps", warps).unwrap();
        recipe
    };
    let (current, candidate) = (shaped(2), shaped(4));
    let seen = std::cell::RefCell::new(Vec::new());
    // Each open sees its own recipe's shape. Warps 4 fail.
    let open = |r: &Recipe| {
        let warps = r.shape.get("attn_res", "warps");
        seen.borrow_mut().push(warps);
        warps.filter(|&w| w == 2).ok_or(format!("{warps:?}"))
    };
    let (got, now, failed) = reopen(&current, candidate.clone(), open).unwrap();
    assert_eq!((got, failed.as_deref()), (2, Some("Some(4)")));
    assert_eq!(now.shape, current.shape);
    assert_eq!(seen.take(), [Some(4), Some(2)]);
    let (_, now, failed) = reopen(&candidate, current.clone(), open).unwrap();
    assert_eq!((now.shape, failed), (current.shape, None));
    assert_eq!(seen.take(), [Some(2)]);
}
#[test]
fn live_spec_apply() {
    let (slot, tuner) = tuned(ReloadMode::Retune);
    let body = json!({"recipe": {"shape": [["spec:suffix_max", 64]]}});
    let (st, res) = json(&slot, "/tune/apply", Some(body));
    assert!(st == 200 && res["applying"] == true && res["live"] == true);
    let asked = tuner.take().unwrap();
    assert!(asked.live && asked.recipe.shape.get("spec", "suffix_max") == Some(64));
    tuner.loaded_live(&asked.recipe, 0.001);
    assert_eq!(json(&slot, "/tune/recipe", None).1["loads"], json!(1));
    for bad in [
        json!([["spec:tree_budget", 8]]),
        json!([["spec:dflash_overlap", 0]]),
        json!([["spec:ttt_lr", 100]]),
        json!([["spec:dual_dwell", 12]]),
        json!([["spec:tree_budget", 8], ["attn_res:warps", 4]]),
    ] {
        let (st, msg) = refused(&slot, "/tune/apply", bad);
        assert!(st == 400 && msg.contains("boot-only spec"), "{st}: {msg}");
    }
    let body = json!({"recipe": {"shape": [["spec:lp_scale", 1200], ["attn_res:warps", 4]]}});
    let (st, res) = json(&slot, "/tune/apply", Some(body));
    assert!(st == 200 && res["live"] == false && res["lowered"].is_object());
    assert!(!tuner.take().unwrap().live);
    let (st, err) = json(&slot, "/tune/apply", Some(json!({"draft": {"shape": []}})));
    assert!(st == 400 && err_text(&err).contains("no drafter"));
}
fn check_fast(slot: &Slot, tuner: &Arc<Tuner>, r_slot: &Slot, recipe: &Recipe, w: &Value) {
    let sc_r = json(r_slot, "/tune/schema", None).1;
    assert!(sc_r["can_reload"] == true && sc_r["draft_reload"] == false);
    assert!(sc_r["explain_spots"] == true && sc_r["explain_phase"] == true);
    assert!(sc_r["apply_force"] == true && sc_r["reload_mode"] == "retune");
    let fx = loaded_as(&Arc::new(MockGenerator::default()), |m| {
        m.tune = Some(Arc::new(Fixed(tuner.clone())));
    });
    let fsc = json(&fx, "/tune/schema", None).1;
    assert!(fsc["can_reload"] == false && fsc["draft_reload"] == false);
    assert_eq!(fsc["reload_refusal"], FIXED_REFUSAL);
    assert!(fsc["explain_phase"] == true && fsc["apply_force"] == false);
    assert_eq!(fsc["reload_mode"], "fixed");
    let (fst, ferr) = json(&fx, "/tune/apply", Some(json!({})));
    assert!(fst == 400 && err_text(&ferr) == FIXED_REFUSAL);
    let c_ask = json!({"recipe": w, "draft": w, "rows": 1, "spots": false});
    let cex = json(slot, "/tune/explain", Some(c_ask)).1;
    assert!(cex["decode"]["spots"].is_null() && cex["draft"]["decode"]["spots"].is_null());
    let f1 = json(slot, "/tune/apply", Some(json!({"recipe": w, "rows": 1}))).1;
    assert!(f1["lowered"]["decode"]["spots"].is_object());
    let _ = (tuner.take(), tuner.loaded_live(recipe, 0.001));
    let _ = json(slot, "/tune/explain", Some(json!({"recipe": w, "rows": 1})));
    let fap = json(slot, "/tune/apply", Some(json!({"recipe": w, "rows": [1]}))).1;
    assert!(fap["lowered"]["decode"][0]["spots"].is_object());
}
#[test]
fn draft_tune_routes() {
    let (engine, g, recipe) = toy();
    let (dr0, s) = (Recipe::default(), host_settings());
    let spec = dflash::TargetSpec {
        vocab: 16,
        hidden: 16,
        layers: 2,
        tied: false,
    };
    let dg = dflash::stepper::<Norm>(&dflash::Config::toy(&spec, 4, 0, 1, 16));
    let drafter = Drafter::open(dg, 16, 4, 0, &dr0, &s).unwrap();
    let probe = || Probe::for_draft(drafter.probe_parts());
    let mk = |ranked| {
        let ask = Turns::new(RULES).seat("m", 0, 0).asker();
        let t = Tuner::new("m", &engine, &g, 4, &recipe, (Waker::Seat(ask), None));
        let t = t.with_draft(probe(), &dr0).ranked(ranked);
        let t = Arc::new(t.reload_mode(ReloadMode::Retune));
        let mock = Arc::new(MockGenerator::default());
        (loaded_as(&mock, |m| m.tune = Some(t.clone())), t)
    };
    let (slot, tuner) = mk(false);
    let (st, schema) = json(&slot, "/tune/schema", None);
    assert!(st == 200 && schema["draft"]["block"] == 4 && schema["draft"]["weights"].is_array());
    assert!(json(&slot, "/tune/recipe", None).1["draft"].is_object());
    let bad = json!({"draft": {"shape": [["spec:suffix_max", 8]]}});
    assert_eq!(json(&slot, "/tune/explain", Some(bad.clone())).0, 400);
    assert_eq!(json(&slot, "/tune/apply", Some(bad)).0, 400);
    let w = json!({"shape": [["attn_res:warps", 4]]});
    let (st, err) = json(&slot, "/tune/apply", Some(json!({"recipe": w, "draft": w})));
    assert!(st == 400 && err_text(&err).contains("separately"));
    let d_ask = json!({"draft": w});
    let ex = json(&slot, "/tune/explain", Some(d_ask.clone())).1;
    let (st, res) = json(&slot, "/tune/apply", Some(d_ask.clone()));
    assert!(st == 200 && res["live"] == false && res["lowered"].is_null());
    assert!(ex["draft"]["decode"]["label"] == "rows=4");
    assert!(res["draft_lowered"]["decode"]["label"] == "rows=4");
    let asked = tuner.take().unwrap();
    let dr = asked.draft.unwrap();
    assert!(!asked.live && dr.shape.get("attn_res", "warps") == Some(4));
    tuner.loaded_pair(None, Some((probe(), &dr)), 0.02, None);
    let rec = json(&slot, "/tune/recipe", None).1;
    assert!(rec["loads"] == 1 && rec["draft"]["shape"][0][1] == 4);
    let r_slot = mk(true).0;
    let (st, err) = json(&r_slot, "/tune/apply", Some(d_ask));
    assert!(st == 400 && err_text(&err).contains("single rank"));
    check_fast(&slot, &tuner, &r_slot, &recipe, &w);
}
/// Explain phases, their refusals and the apply bypass.
fn check_phase(slot: &Slot, tuner: &Tuner, w: &Value) {
    let ex = |ask: Value| json(slot, "/tune/explain", Some(ask));
    let ap = |ask: Value| json(slot, "/tune/apply", Some(ask));
    for (phase, n) in [("decode", 1), ("prefill", 1), ("both", 2)] {
        let (st, b) = ex(json!({"recipe": w, "phase": phase, "spots": false}));
        let one = n == 2 || b.get(phase).is_some();
        assert!(st == 200 && b.as_object().unwrap().len() == n && one, "{b}");
    }
    for (ask, want) in [
        (json!({"phase": "decode", "rows": []}), "not be empty"),
        (json!({"phase": "decode", "rows": 0}), "at least 1"),
        (json!({"phase": "decode", "rows": [2, 0]}), "at least 1"),
        (json!({"phase": "prefill", "prefill_rows": 0}), "at least 1"),
        (json!({"phase": "decode", "prefill_rows": 2}), "conflicts"),
        (json!({"phase": "prefill", "rows": 2}), "conflicts"),
    ] {
        let (st, b) = ex(ask);
        assert!(st == 400 && err_text(&b).contains(want), "{b}");
    }
    let (st, b) = ap(json!({"recipe": w, "phase": "decode"}));
    assert!(st == 400 && err_text(&b).contains("explain-only"));
    // Unchanged apply skips the reload. Force reloads anyway.
    let same = json!({"applying": false, "live": false, "unchanged": true});
    assert_eq!(ap(json!({"recipe": {"shape": []}})), (200, same));
    assert!(!tuner.asked() && json(slot, "/tune/recipe", None).1["loads"] == 0);
    let (st, b) = ap(json!({"force": true}));
    assert!(st == 200 && b["applying"] == true && b["lowered"].is_object());
    assert!(err_text(&ap(json!({})).1).contains("already running"));
    tuner.loaded_live(&tuner.take().unwrap().recipe, 0.0);
}
/// Default apply lowers with `n` decode rows.
fn lw(n: usize) -> Lowers {
    Lowers {
        rows: Rows::One(n),
        prefill: 4,
        spots: true,
        phase: Phase::Both,
    }
}
#[test]
fn phase_cache_apply() {
    let ((slot, tuner), now) = (tuned(ReloadMode::Full), toy().2);
    let sc = json(&slot, "/tune/schema", None).1;
    assert!(sc["reload_mode"] == "full" && sc["apply_force"] == true);
    assert!(sc["world_size"] == 1 && sc["build"].as_str().unwrap().contains('+'));
    assert!(json(&slot, "/tune/recipe", None).1["recovered"] == true);
    // Pinning inherited drafter to equal shape triggers reload.
    let (e2, g2, r2) = toy();
    let wk = Waker::Seat(Turns::new(RULES).seat("t", 0, 0).asker());
    let d_tuner = Tuner::new("t", &e2, &g2, 4, &r2, (wk, None)).with_draft(e2.probe(), &r2);
    d_tuner.mark_draft(false);
    let pin = d_tuner.apply(br#"{"draft":{"shape":[]}}"#).unwrap();
    assert!(pin["applying"] == true && d_tuner.take().unwrap().draft.is_some());
    d_tuner.close("dead".into());
    assert!(d_tuner.recipe()["recovered"] == false);
    for (r, e) in [
        (json!({"draft_reset": true}), "only"),
        (json!({"draft_reset": true, "draft": {}}), "conflicts"),
    ] {
        assert!(err_text(&json(&slot, "/tune/apply", Some(r)).1).contains(e));
    }
    let w = json!({"shape": [["attn_res:warps", 4]]});
    check_phase(&slot, &tuner, &w);
    let rec = |warps: u64| {
        let patch = json!({"shape": [["attn_res:warps", warps]]});
        merge_recipe(&now, serde_json::from_value(patch).unwrap()).unwrap()
    };
    // Seeded entries prove hits skip lowering and keep others.
    tuner.remember((rec(4), lw(1), json!({"seeded": 4})));
    tuner.remember((rec(2), lw(1), json!({"seeded": 2})));
    let ex = json(&slot, "/tune/explain", Some(json!({"recipe": w}))).1;
    let ap = json(&slot, "/tune/apply", Some(json!({"recipe": w}))).1;
    assert!(ex == json!({"seeded": 4}) && ap["lowered"] == ex);
    assert!(tuner.cached(&rec(2), &lw(1)).is_some() && tuner.cached(&rec(4), &lw(1)).is_some());
    tuner.loaded_live(&tuner.take().unwrap().recipe, 0.0);
    assert!(tuner.cached(&rec(2), &lw(1)).is_none());
    for n in 1..=16 {
        tuner.remember((rec(2), lw(n), json!(n)));
    }
    let _ = (
        tuner.cached(&rec(2), &lw(1)),
        tuner.remember((rec(2), lw(17), json!(17))),
    );
    assert!(tuner.cached(&rec(2), &lw(1)).is_some() && tuner.cached(&rec(2), &lw(2)).is_none());
}
