//! Tensor lists as one line per pattern.

use crate::Failure;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Tensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
}

type Tuples = BTreeSet<Vec<u64>>;

/// The name with `{}` for each numeric segment, and the numbers.
pub fn split(name: &str) -> (String, Vec<u64>) {
    let mut at = Vec::new();
    let mut parts = Vec::new();
    for part in name.split('.') {
        match part.parse::<u64>() {
            Ok(n) if n.to_string() == part => {
                at.push(n);
                parts.push("{}");
            }
            _ => parts.push(part),
        }
    }
    (parts.join("."), at)
}

/// Sorted numbers as `0-3,7`.
fn ranges(numbers: &[u64]) -> String {
    let mut runs: Vec<(u64, u64)> = Vec::new();
    for &n in numbers {
        match runs.last_mut() {
            Some((_, hi)) if *hi + 1 == n => *hi = n,
            _ => runs.push((n, n)),
        }
    }
    let mut out = Vec::new();
    for (lo, hi) in runs {
        out.push(if lo == hi {
            lo.to_string()
        } else {
            format!("{lo}-{hi}")
        });
    }
    out.join(",")
}

/// Index tuples as products of range lists.
fn products(tuples: &Tuples) -> Vec<Vec<String>> {
    if tuples.first().is_none_or(Vec::is_empty) {
        return vec![Vec::new()];
    }
    let mut rests: BTreeMap<u64, Tuples> = BTreeMap::new();
    for t in tuples {
        rests.entry(t[0]).or_default().insert(t[1..].to_vec());
    }
    let mut groups: BTreeMap<Tuples, Vec<u64>> = BTreeMap::new();
    for (first, rest) in rests {
        groups.entry(rest).or_default().push(first);
    }
    let mut out = Vec::new();
    for (rest, firsts) in groups {
        for tail in products(&rest) {
            let mut row = vec![ranges(&firsts)];
            row.extend(tail);
            out.push(row);
        }
    }
    out
}

pub fn collapse(tensors: &[Tensor]) -> String {
    let mut groups: BTreeMap<(String, &str, &[u64]), Tuples> = BTreeMap::new();
    for t in tensors {
        let (pattern, at) = split(&t.name);
        groups
            .entry((pattern, &t.dtype, &t.shape))
            .or_default()
            .insert(at);
    }
    let mut out = String::new();
    for ((pattern, dtype, shape), tuples) in &groups {
        for row in products(tuples) {
            let mut name = pattern.clone();
            for slot in row {
                name = name.replacen("{}", &format!("{{{slot}}}"), 1);
            }
            let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
            out.push_str(&format!("{name}\t{dtype}\t{}\n", shape.join("x")));
        }
    }
    out
}

fn numbers(slot: &str) -> Result<Vec<u64>, Failure> {
    let mut out = Vec::new();
    for run in slot.split(',') {
        let (lo, hi) = run.split_once('-').unwrap_or((run, run));
        out.extend(lo.parse::<u64>()?..=hi.parse()?);
    }
    Ok(out)
}

pub fn expand(text: &str) -> Result<Vec<Tensor>, Failure> {
    let mut out = Vec::new();
    for line in text.lines() {
        let cols: Vec<&str> = line.split('\t').collect();
        let [name, dtype, shape] = cols.as_slice() else {
            return Err(format!("bad pattern line {line:?}").into());
        };
        let mut dims = Vec::new();
        for d in shape.split('x').filter(|d| !d.is_empty()) {
            dims.push(d.parse()?);
        }
        let mut made = vec![String::new()];
        for (i, part) in name.split('.').enumerate() {
            let slot = part.strip_prefix('{').and_then(|p| p.strip_suffix('}'));
            let choices = match slot {
                Some(s) => numbers(s)?.iter().map(u64::to_string).collect(),
                None => vec![part.to_string()],
            };
            let dot = if i == 0 { "" } else { "." };
            let mut next = Vec::with_capacity(made.len() * choices.len());
            for stem in &made {
                for c in &choices {
                    next.push(format!("{stem}{dot}{c}"));
                }
            }
            made = next;
        }
        for name in made {
            out.push(Tensor {
                name,
                dtype: dtype.to_string(),
                shape: dims.clone(),
            });
        }
    }
    out.sort();
    Ok(out)
}

/// The tensors of one corpus folder.
pub fn read(dir: &Path) -> Result<Vec<Tensor>, Failure> {
    expand(&std::fs::read_to_string(dir.join("patterns.tsv"))?)
}
