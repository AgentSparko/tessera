//! Writes tuned `[lower]` and `[serve]` fields onto a base recipe.

use crate::{Error, Recipe};
use serde_json::Value;
use std::path::Path;
use toml_edit::{Array, DocumentMut, InlineTable, Item, Table};

/// Merges tuned fields onto `base`, keeping its order and comments.
pub fn tuned_toml(base: Option<&str>, patch: &Value) -> Result<String, Error> {
    let path = Path::new("recipe.toml");
    let mut doc: DocumentMut = base
        .unwrap_or("")
        .parse()
        .map_err(|e| Error::Tuned(format!("base recipe: {e}")))?;
    let Value::Object(parts) = patch else {
        return Err(Error::Tuned("the patch must be a table".into()));
    };
    for (key, part) in parts {
        let fields = match part {
            Value::Null => continue,
            Value::Object(map) if map.is_empty() => continue,
            Value::Object(map) => map,
            _ => return Err(Error::Tuned(format!("`{key}` must be a table"))),
        };
        let entry = doc.entry(key).or_insert(Item::Table(Table::new()));
        let table = entry
            .as_table_like_mut()
            .ok_or_else(|| Error::Tuned(format!("`{key}` in the base is not a table")))?;
        for (name, val) in fields {
            set_field(table, name, val);
        }
    }
    let text = doc.to_string();
    if base.is_some() {
        Recipe::parse(&text, path)?;
    }
    Ok(text)
}

fn set_field(table: &mut dyn toml_edit::TableLike, name: &str, val: &Value) {
    match val {
        Value::Null => {
            table.remove(name);
        }
        Value::Object(map) => {
            if table.get(name).is_none_or(|i| !i.is_table_like()) {
                let mut sub = Table::new();
                sub.set_implicit(false);
                table.insert(name, Item::Table(sub));
            }
            if let Some(sub) = table.get_mut(name).and_then(Item::as_table_like_mut) {
                for (k, v) in map {
                    set_field(sub, k, v);
                }
            }
        }
        Value::Array(items) if items.iter().all(Value::is_array) => {
            let mut rows = Array::new();
            for row in items {
                let mut one = to_edit(row);
                one.decor_mut().set_prefix("\n  ");
                rows.push_formatted(one);
            }
            rows.set_trailing("\n");
            rows.set_trailing_comma(true);
            table.insert(name, Item::Value(rows.into()));
        }
        _ => {
            table.insert(name, Item::Value(to_edit(val)));
        }
    }
}

fn to_edit(v: &Value) -> toml_edit::Value {
    match v {
        Value::Bool(b) => (*b).into(),
        Value::Number(n) => match n.as_i64() {
            Some(i) => i.into(),
            None => n.as_f64().unwrap_or(0.0).into(),
        },
        Value::String(s) => s.as_str().into(),
        Value::Array(items) => items
            .iter()
            .filter(|x| !x.is_null())
            .map(to_edit)
            .collect::<Array>()
            .into(),
        Value::Object(map) => {
            let mut t = InlineTable::new();
            for (k, x) in map.iter().filter(|(_, x)| !x.is_null()) {
                t.insert(k, to_edit(x));
            }
            t.into()
        }
        Value::Null => "".into(),
    }
}
