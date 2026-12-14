use crate::decide::{Kind, answer, answers, questions, system, template};
use crate::mocks::{MockGenerator, MockTokens, json, loaded, loaded_as, refused};
use serde_json::{Value, json};
use std::sync::Arc;
use tessera_tasks::api::{Decided, Field, FieldKind, Record, Scored};
fn asked(value: Value) -> Result<Vec<crate::decide::Question>, String> {
    questions(Some(&value)).map_err(|r| r.message)
}
#[test]
fn questions_check() {
    let got = asked(json!({
        "b": {"type": "noul", "criteria": {"true": "now", "false": null}},
        "a": {"type": "choice", "criteria": {"x": "first", "y": null}},
        "s": {"type": "score", "instructions": {"k": 1}, "criteria": ["lo", "mid", "hi"]},
    }))
    .unwrap();
    let ids: Vec<&str> = got.iter().map(|q| q.id.as_str()).collect();
    assert_eq!(ids, ["b", "a", "s"]);
    assert_eq!(got[0].choices[0], ("yes".into(), Some("now".into())));
    assert_eq!(
        (got[1].kind, got[1].labels.clone()),
        (Kind::Choice, vec!["A".into(), "B".into()])
    );
    assert_eq!(
        (got[2].labels[2].as_str(), got[2].instructions.as_str()),
        ("3", "{\"k\":1}")
    );
    let refused = [
        (json!({}), "questions: needs"),
        (json!({"a:b": {"type": "noul"}}), "must be non-empty"),
        (json!({"q": {"type": "maybe"}}), "unknown type \"maybe\""),
        (
            json!({"q": {"type": "choice", "criteria": ["x"]}}),
            "choice criteria",
        ),
        (
            json!({"q": {"type": "score", "criteria": ["one"]}}),
            "at least two",
        ),
    ];
    for (value, want) in refused {
        let message = asked(value).unwrap_err();
        assert!(message.contains(want), "{message}");
    }
}
#[test]
fn layout_and_slots() {
    let qs = asked(json!({
        "go": {"type": "noul", "instructions": "Go?"},
        "pick": {"type": "choice", "criteria": {"red": "warm", "blue": null}},
    }))
    .unwrap();
    let text = system(&qs, Some("Be brief."));
    assert!(text.contains("\nQuestion go: Go?\n  yes\n  no\n"));
    assert!(text.contains("  A: red (warm)\n  B: blue\n"));
    assert!(text.ends_with("\"id: label\".\n\nBe brief."));
    assert_eq!(answers(&qs, &[1, 1]), "go: no\npick: B");
    // One id per character: `no` is not one token.
    let message = template(&MockTokens, &qs).unwrap_err().message;
    assert_eq!(
        message,
        "question \"go\": label \"no\" is not a single token"
    );
    let (ids, places) = template(&MockTokens, &qs[1..]).unwrap();
    assert_eq!(places[0].at, ids.len() - 1);
    assert_eq!(places[0].ids, [u32::from('A'), u32::from('B')]);
}
#[test]
fn shapes_answers() {
    let qs = asked(json!({
        "n": {"type": "noul"},
        "s": {"type": "score", "criteria": ["lo", "hi"]},
    }))
    .unwrap();
    let twice = 2f32.ln();
    let near = |v: &Value, want: f64| (v.as_f64().unwrap() - want).abs() < 1e-6;
    assert!(near(&answer(&qs[0], &[twice, 0.0])["noul"], 2.0 / 3.0));
    let score = answer(&qs[1], &[0.0, twice]);
    assert_eq!(score["legend"], json!({"0": "lo", "1": "hi"}));
    assert!(near(&score["score"], 2.0 / 3.0) && near(&score["confidence"], 2.0 / 3.0));
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    let body = json!({"model": "jev", "state": {"k": 1},
        "questions": {"c": {"type": "choice", "criteria": {"x": null, "y": null}}}});
    // The prompt passes the mocks' 16-token context.
    refused(&slot, "/v1/systemone", body, "state");
    let (status, _) = json(&slot, "/v1/systemone", Some(json!({"questions": {}})));
    assert_eq!(status, 422);
}
/// Fixed logits, by field kind.
struct Fixed;
impl tessera_tasks::api::Decide for Fixed {
    fn decide(&self, record: &Record) -> Result<Decided, tessera_tasks::Error> {
        let given = |f: &Field| match f.kind {
            FieldKind::Noul => (vec!["true".into(), "false".into()], vec![2f32.ln(), 0.0]),
            // Sorted, so request order shows in the answer.
            FieldKind::Choice => (vec!["a".into(), "b".into()], vec![0.0, 0.0]),
            FieldKind::Score => (vec!["0".into(), "1".into()], vec![0.0, 3f32.ln()]),
        };
        let fields = record.fields.iter().map(given);
        let fields = fields
            .map(|(names, logits)| Scored { names, logits })
            .collect();
        Ok(Decided { fields, tokens: 7 })
    }
}
#[test]
fn joint_answers() {
    let slot = loaded_as(&Arc::new(MockGenerator::default()), |m| {
        m.decide = Some(Arc::new(Fixed));
        m.strict = false;
    });
    let body = json!({"model": "m", "state": {"k": 1}, "questions": {
        "n": {"type": "noul"},
        "c": {"type": "choice", "criteria": {"b": "second", "a": "first"}},
        "s": {"type": "score", "criteria": ["lo", {"x": 1}]},
    }});
    let (status, got) = json(&slot, "/v1/systemone", Some(body.clone()));
    assert_eq!(status, 200, "{got}");
    assert_eq!(got["usage"], json!({"input_tokens": 7, "output_tokens": 0}));
    assert_eq!(got["answers"]["n"], json!({"type": "noul", "noul": 0.6667}));
    // Ties go to the first option asked.
    let choice = &got["answers"]["c"];
    assert_eq!(choice["choice"], "b");
    let probabilities = choice["probabilities"].as_object().unwrap();
    let keys: Vec<&str> = probabilities.keys().map(String::as_str).collect();
    assert_eq!((keys, &choice["confidence"]), (vec!["b", "a"], &json!(0.5)));
    let score = &got["answers"]["s"];
    assert_eq!(score["score"], 0.75);
    assert_eq!(score["legend"], json!({"0": "lo", "1": {"x": 1}}));
    assert_eq!(score["probabilities"], json!({"0": 0.25, "1": 0.75}));
    for (key, extra) in [("images", json!([])), ("instructions", json!("be brief"))] {
        let mut bad = body.clone();
        bad[key] = extra;
        let (status, _) = json(&slot, "/v1/systemone", Some(bad));
        assert_eq!(status, 422, "{key}");
    }
    for bad_id in ["", "   ", "a\nb"] {
        let bad = json!({"model": "m", "state": "s", "questions": {bad_id: {"type": "noul"}}});
        let (status, _) = json(&slot, "/v1/systemone", Some(bad));
        assert_eq!(status, 422, "{bad_id:?}");
    }
}
