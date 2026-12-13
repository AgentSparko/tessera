//! The prompt and spans match the reference `encode_record`.

use super::record::encode;
use crate::Error;
use crate::api::{Field, FieldKind, Record};
use serde_json::{Value, json};

/// One token per UTF-8 byte.
fn bytes(text: &str) -> Result<Vec<u32>, Error> {
    Ok(text.bytes().map(u32::from).collect())
}

fn field(id: &str, kind: FieldKind, instructions: Option<Value>, criteria: Option<Value>) -> Field {
    Field {
        id: id.into(),
        kind,
        instructions,
        criteria,
    }
}

/// The reference prompt, from `c2_joint.encode_record` on this record.
const PROMPT: &str = include_str!("../../tests/clef_prompt.txt");

/// Reference: `encode_record` of `c2_joint.py` on the same record and tokenizer.
#[test]
fn matches_the_reference_prompt() {
    let record = Record {
        state: json!({"zeta": [1, 2.5, null, true], "alpha": "héllo \"q\"", "n": {"b": 1, "a": 2}}),
        fields: vec![
            field(
                "risk",
                FieldKind::Choice,
                Some(json!("How risky?")),
                Some(json!({"low": "Safe", "high": "Danger", "mid": null})),
            ),
            field(
                "ok",
                FieldKind::Noul,
                Some(json!("")),
                Some(json!({"true": "Fine"})),
            ),
            field(
                "grade",
                FieldKind::Score,
                Some(json!({"b": 1, "a": "x"})),
                Some(json!(["bad", "so-so", "great"])),
            ),
        ],
    };
    let got = encode(&bytes, &record, 16384).unwrap();
    assert_eq!(got.ids.len(), 1010);
    let text: Vec<u8> = got.ids.iter().map(|&i| i as u8).collect();
    assert_eq!(String::from_utf8(text).unwrap(), PROMPT);
    let spans: Vec<_> = got
        .fields
        .iter()
        .map(|f| (f.kind, f.question, &f.options))
        .collect();
    let want = [
        (1, (310, 320), vec![(348, 391), (402, 442), (453, 472)]),
        (0, (523, 525), vec![(553, 594), (605, 688)]),
        (2, (743, 758), vec![(786, 823), (834, 873), (884, 923)]),
    ];
    assert_eq!(
        spans,
        want.iter().map(|(k, q, o)| (*k, *q, o)).collect::<Vec<_>>()
    );
    let names: Vec<_> = got.fields.iter().map(|f| f.names.join(",")).collect();
    assert_eq!(names, ["high,low,mid", "true,false", "0,1,2"]);
}

/// A long state yields to the schema.
#[test]
fn cuts_long_state() {
    let record = Record {
        state: json!("x".repeat(400)),
        fields: vec![field("q", FieldKind::Noul, Some(json!("Is it?")), None)],
    };
    let got = encode(&bytes, &record, 700).unwrap();
    assert_eq!(got.ids.len(), 700);
    assert_eq!(
        (got.fields[0].question, &got.fields[0].options),
        ((403, 409), &vec![(437, 519), (530, 613)])
    );
    assert!(encode(&bytes, &record, 300).is_err());
}
