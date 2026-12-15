use super::*;
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;
use tessera_engine::decoder::{Config, stepper};
use tessera_engine::testing as te;
use tessera_engine::{Engine, KnobEntry, KnobTable, Knobs, Norm, Recipe, Target};

#[test]
fn tune_helpers() {
    let rules = BTreeSet::from(["attn_res_cuda"]);
    let mut knobs = Knobs::default();
    knobs.set("attn_res:warps,rows=24..32", 4).unwrap();
    let pick = |rows, chip, name| {
        let all = values(&rules, "cuda", &Target { rows, chip }, &knobs);
        let vs = all.as_array().unwrap();
        let h = vs.iter().find(|v| v["name"] == name).unwrap();
        (h["value"].clone(), h["from"].clone())
    };
    assert!(pick(1, "sm_121", "warps") == (json!(9), json!("base")));
    assert!(pick(24, "sm_121", "warps") == (json!(4), json!("recipe")));
    assert!(pick(1, "sm_100", "min_groups_n3") == (json!(3), json!("entry")));
    assert!(pick(1, "sm_89", "min_groups_n3") == (json!(0), json!("unset")));
    assert!(values(&rules, "rocm", &Target::NONE, &knobs) == json!([]));
    const E: KnobEntry = KnobEntry {
        name: "tile",
        value: 8,
        rows: Some((1, 4)),
        chip: Some("sm_100"),
        fault: "",
    };
    let t = KnobTable {
        kernel: "demo",
        file: "demo.rs",
        entries: &[E],
    };
    assert!(plain_entries(&[t], "demo", "tile")[0]["value"] == 8);
    let rows = [("mm".into(), (0.25, 0.125)), ("mm".into(), (0.5, f64::NAN))];
    let want = json!([["mm", 250000.0, 125000.0], ["mm", 500000.0, null]]);
    assert_eq!(step_us(rows.into_iter()), want);
    assert!(check_draft_spec(&knobs).is_ok());
    knobs.set("spec:suffix_max", 8).unwrap();
    assert!(check_draft_spec(&knobs).is_err());
    let clean = without_spec(&knobs);
    assert!(check_draft_spec(&clean).is_ok() && Vec::<(String, u64)>::from(clean).len() == 1);
    assert_eq!(reload_plan(true, false, false), ReloadPlan::TargetOnly);
    assert_eq!(reload_plan(false, true, true), ReloadPlan::DraftOnly);
    assert_eq!(reload_plan(true, true, true), ReloadPlan::DraftThenLive);
    assert_eq!(reload_plan(true, false, true), ReloadPlan::Both);
    let g = stepper::<Norm, tessera_engine::shared::Swiglu>(&Config::toy(1, 16));
    let (mut s, now) = (te::host_settings(), Recipe::default());
    s.profile = Some(1);
    let mut eng = Engine::open(g.clone(), 16, &now, &s).unwrap();
    let probe = eng.probe();
    let ph = |phase, rows, prefill| {
        let spots = false;
        lower(
            &probe,
            &now,
            &Lowers {
                rows,
                prefill,
                spots,
                phase,
            },
        )
        .unwrap()
    };
    let both = ph(Phase::Both, Rows::Each(vec![1, 2]), 4);
    // A zero row count proves the other phase never lowers.
    let dec = ph(Phase::Decode, Rows::Each(vec![1, 2]), 0);
    assert_eq!(dec, json!({"decode": both["decode"]}));
    let pre = ph(Phase::Prefill, Rows::One(0), 4);
    assert_eq!(pre, json!({"prefill": both["prefill"]}));
    let p = |shape: Value| Map::from_iter([("shape".into(), shape)]);
    let dup = json!([["attn_res:warps", 4], ["attn_res:warps", 4]]);
    for (s, want) in [
        (json!([["attn_res:warps", 99]]), "takes 1 to 32"),
        (json!([["attn_res:warps,rows=24..32", 99]]), "takes 1 to 32"),
        (dup, "changes nothing"),
        (
            json!([["attn_res:warps,chip=nochip", 4]]),
            "outside the platform",
        ),
        (json!([["attn_res:nope", 4]]), "no kernel knob called"),
    ] {
        assert!(merge_recipe(&now, p(s)).unwrap_err().contains(want));
    }
    let lo = |r: &Recipe, rows| {
        lower(
            &probe,
            r,
            &Lowers {
                rows,
                prefill: 4,
                spots: true,
                phase: Phase::Both,
            },
        )
        .unwrap()
    };
    let rec = merge_recipe(&now, p(json!([["lanes:max_rows,rows=2..8", 4]]))).unwrap();
    let full = lo(&rec, Rows::Each(vec![1, 4]));
    let dec = full["decode"].clone();
    assert!(dec[0]["target"]["rows"] == 1 && dec[1]["target"]["rows"] == 4);
    let ok = |s: &Value| s[0].is_string() && s[1].is_f64() && s[2].as_f64() <= s[1].as_f64();
    assert!(dec[0]["step_us"].as_array().unwrap().iter().all(ok));
    let compact = lower(
        &probe,
        &rec,
        &Lowers {
            rows: Rows::Each(vec![1, 4]),
            prefill: 4,
            spots: false,
            phase: Phase::Both,
        },
    )
    .unwrap();
    assert!(compact["decode"][0]["spots"].is_null() && compact["prefill"]["step_us"].is_null());
    let mut stripped = full;
    let drop_heavy = |v: &mut Value| {
        v.as_object_mut().unwrap().remove("spots");
        v.as_object_mut().unwrap().remove("step_us");
    };
    drop_heavy(&mut stripped["decode"][0]);
    drop_heavy(&mut stripped["decode"][1]);
    drop_heavy(&mut stripped["prefill"]);
    assert_eq!(compact, stripped);
    let lf = |i: usize| {
        let a = dec[i]["values"].as_array().unwrap();
        a.iter()
            .find(|v| v["kernel"] == "lanes" && v["name"] == "max_rows")
            .unwrap()
    };
    assert!(lf(0)["from"] == "default" && lf(0)["value"] == 32);
    assert!(lf(1)["from"] == "recipe" && lf(1)["value"] == 4);
    let fp =
        |s| lo(&merge_recipe(&now, p(s)).unwrap(), Rows::One(4))["decode"]["fingerprint"].clone();
    let base = fp(json!([]));
    assert!(base.as_str().is_some_and(|s| s.len() == 16));
    assert_eq!(fp(json!([["add_rms_norm:block_min,rows=4..4", 256]])), base);
    assert_ne!(fp(json!([["listed_fused:warps,rows=4..4", 4]])), base);
    assert_ne!(fp(json!([["argmax:argmax_threads,rows=4..4", 128]])), base);
    let sc = schema_body("m", &probe, &now.pins, &layer_shapes(&g), (4, 1, false, 1));
    assert!(sc["backend"].is_string() && sc["chip"].is_string());
    assert!(sc["vram_bytes"].is_u64() && sc["tesserax_version"].is_string());
    assert!(sc["base_hash"].is_null() && sc["schema_hash"].as_str().is_some_and(|s| !s.is_empty()));
    let ks = sc["knobs"].as_array().unwrap();
    let fk = |k, n| {
        ks.iter()
            .find(|x| x["kernel"] == k && x["name"] == n)
            .unwrap()
    };
    let w = fk("attn_res", "warps");
    assert!(w["kind"] == "base" && w["base"] == 9 && w["live"] == false);
    assert!(fk("attn_res", "min_groups_n3")["unset"] == true);
    assert!(fk("fast_gemv_bf16", "warps")["default"].is_null());
    assert!(fk("listed_split", "row_cap")["default"] == 16);
    assert!(fk("kv", "grow_percent")["default"] == 200);
    assert!(fk("spec", "suffix_max")["live"] == true);
    assert!(fk("spec", "tree_budget")["live"] == false);
    let bus = Arc::new(ProfileBus::default());
    assert!(bus.check().unwrap_err().contains("stopped"));
    let mut sink = bus.attach_sink();
    let mk = |launches| Ranks {
        launches,
        profiles: vec![],
    };
    let _ = (sink(mk(9)), bus.check().unwrap(), sink(mk(1)));
    let w = (bus.arm().unwrap(), sink(mk(2))).0;
    assert_eq!(w.recv().unwrap().launches, 2);
    let _ = (drop(bus.arm().unwrap()), sink(mk(7)));
    let w = bus.arm().unwrap();
    let err = std::thread::scope(|s| (s.spawn(move || w.recv()), drop(sink)).0.join().unwrap());
    assert!(err.unwrap_err().contains("stopped"));
    let (_s, w) = (bus.attach_sink(), bus.arm().unwrap());
    let err = std::thread::scope(|s| {
        let h = s.spawn(move || w.recv());
        bus.abort("boom");
        h.join().unwrap().unwrap_err()
    });
    assert_eq!(err, "boom");
    // Periodic profile=1 and 1->0->1 rollover isolate dynamic windows.
    eng.load(&te::float_weights(&g, 7)).unwrap();
    let (asks, (tx, rx)) = (tessera_engine::Asks::default(), std::sync::mpsc::channel());
    eng.profile_into(asks.clone(), Box::new(move |r| _ = tx.send(r)));
    let (t1, _) = (asks.hold(), eng.settle().unwrap());
    let _ = [(2, 0), (3, 1)].map(|(t, p)| eng.step(&[te::row(0, t, p)]).unwrap());
    let ((), t2) = (assert!(rx.try_recv().is_err()), (drop(t1), asks.hold()).1);
    eng.settle().unwrap();
    assert_eq!(rx.try_recv().unwrap().launches, 2);
    assert!(eng.step(&[te::row(0, 4, 2)]).is_ok() && rx.try_recv().is_err());
    let _ = (drop(t2), eng.settle().unwrap());
    assert!(rx.try_recv().unwrap().launches == 1 && rx.try_recv().is_err());
}
