//! A record as Clef-2's prompt, with each option's span.

use crate::Error;
use crate::api::{Field, FieldKind, Record, Refused};
use serde_json::{Map, Value};

/// A request the record cannot become a prompt for.
pub(super) fn refused(why: String) -> Error {
    Box::new(Refused(why, "questions"))
}

const SYSTEM: &str = "Read the complete state and schema. Decide every field jointly. \
Each answer must be exactly one of that field's allowed options.";
const YES: &str = "The proposition is true or the answer is yes.";
const NO: &str = "The proposition is false or the answer is no.";

/// A field's spans in the prompt, and its options.
#[derive(Debug, PartialEq)]
pub(crate) struct Marked {
    pub kind: u32,
    pub question: (usize, usize),
    pub options: Vec<(usize, usize)>,
    pub names: Vec<String>,
}

/// The prompt ids with each field's marks.
#[derive(Debug, PartialEq)]
pub(crate) struct Encoded {
    pub ids: Vec<u32>,
    pub fields: Vec<Marked>,
}

/// Compact JSON with sorted keys, or a string as is.
fn render(value: &Value) -> String {
    fn compact(value: &Value, out: &mut String) {
        match value {
            Value::Object(map) => {
                let sorted: std::collections::BTreeMap<_, _> = map.iter().collect();
                out.push('{');
                for (i, (key, item)) in sorted.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&Value::String(key.clone()).to_string());
                    out.push(':');
                    compact(item, out);
                }
                out.push('}');
            }
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    compact(item, out);
                }
                out.push(']');
            }
            other => out.push_str(&other.to_string()),
        }
    }
    match value {
        Value::String(s) => s.clone(),
        other => {
            let mut out = String::new();
            compact(other, &mut out);
            out
        }
    }
}

type Option_ = (String, Option<Value>);

/// Each allowed option's name and description, in prompt order.
fn options(field: &Field) -> Result<Vec<Option_>, Error> {
    let described = |v: &Value| (!v.is_null()).then(|| v.clone());
    match (field.kind, field.criteria.as_ref()) {
        (FieldKind::Noul, given @ (None | Some(Value::Null | Value::Object(_)))) => {
            let mut both = Map::new();
            both.insert("true".into(), Value::from(YES));
            both.insert("false".into(), Value::from(NO));
            if let Some(Value::Object(given)) = given {
                both.extend(given.clone());
            }
            let pick = |key: &str| (key.to_string(), described(&both[key]));
            Ok(vec![pick("true"), pick("false")])
        }
        (FieldKind::Choice, Some(Value::Object(map))) => {
            let mut all: Vec<Option_> =
                map.iter().map(|(k, v)| (k.clone(), described(v))).collect();
            all.sort_by(|a, b| a.0.cmp(&b.0));
            Ok(all)
        }
        (FieldKind::Score, Some(Value::Array(levels))) => {
            let at = |(i, v): (usize, &Value)| (i.to_string(), described(v));
            Ok(levels.iter().enumerate().map(at).collect())
        }
        _ => Err(refused(format!(
            "question {}: its criteria do not fit its type",
            field.id
        ))),
    }
}

fn kind(kind: FieldKind) -> (&'static str, u32) {
    match kind {
        FieldKind::Noul => ("noul", 0),
        FieldKind::Choice => ("choice", 1),
        FieldKind::Score => ("score", 2),
    }
}

/// The prompt for `record`, the state cut to fit `max`.
pub(crate) fn encode(
    tokens: &dyn Fn(&str) -> Result<Vec<u32>, Error>,
    record: &Record,
    max: usize,
) -> Result<Encoded, Error> {
    let mut schema = tokens("\n\nSCHEMA FIELDS:\n")?;
    let mut fields = Vec::with_capacity(record.fields.len());
    for (at, field) in record.fields.iter().enumerate() {
        let (name, number) = kind(field.kind);
        let head = format!(
            "\nFIELD {}\nID: {}\nTYPE: {name}\nINSTRUCTION: ",
            at + 1,
            field.id
        );
        schema.extend(tokens(&head)?);
        let start = schema.len();
        let said = match &field.instructions {
            None | Some(Value::Null) => field.id.clone(),
            Some(Value::String(s)) if s.is_empty() => field.id.clone(),
            Some(other) => render(other),
        };
        schema.extend(tokens(&said)?);
        let question = (start, schema.len());
        if question.0 == question.1 {
            return Err(refused(format!(
                "question {}: its instructions are empty",
                field.id
            )));
        }
        schema.extend(tokens("\nALLOWED OPTIONS:\n")?);
        let (mut spans, mut names) = (Vec::new(), Vec::new());
        for (i, (id, description)) in options(field)?.into_iter().enumerate() {
            schema.extend(tokens(&format!("OPTION {}: ", i + 1))?);
            let begin = schema.len();
            let mut meaning = Map::new();
            meaning.insert("option_id".into(), Value::from(id.clone()));
            if let Some(d) = description {
                meaning.insert("description".into(), d);
            }
            schema.extend(tokens(&render(&Value::Object(meaning)))?);
            spans.push((begin, schema.len()));
            names.push(id);
            schema.extend(tokens("\n")?);
        }
        schema.extend(tokens("END FIELD\n")?);
        fields.push(Marked {
            kind: number,
            question,
            options: spans,
            names,
        });
    }
    let intro = format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nSTATE:\n");
    let prefix = tokens(&intro)?;
    let outro =
        "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:";
    let suffix = tokens(outro)?;
    let fixed = prefix.len() + schema.len() + suffix.len();
    if fixed > max {
        return Err(refused(format!(
            "the schema takes {fixed} tokens before the state, past {max}"
        )));
    }
    let mut state = tokens(&render(&record.state))?;
    state.truncate(max - fixed);
    let shift = prefix.len() + state.len();
    for f in &mut fields {
        f.question = (f.question.0 + shift, f.question.1 + shift);
        for o in &mut f.options {
            *o = (o.0 + shift, o.1 + shift);
        }
    }
    let ids = [prefix, state, schema, suffix].concat();
    Ok(Encoded { ids, fields })
}
