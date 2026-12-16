//! Template quirks of model families, as registered data.

use minijinja::{Error, ErrorKind};

/// The template quirks of one model family.
pub struct Dialect {
    /// The name in errors and registry checks.
    pub name: &'static str,
    /// Tag suffix that the template source writes as `{}`.
    pub tag_suffix: Option<&'static str>,
    /// Text that starts each prompt.
    pub prompt_prefix: Option<&'static str>,
    /// Text before the effort level in a prompt.
    pub effort_header: Option<&'static str>,
    /// Tokenizer classes whose chat encoders keep message data apart.
    pub data_tokenizers: &'static [&'static str],
    /// Model types whose chat encoders keep message data apart.
    pub data_types: &'static [&'static str],
    /// Model classes whose chat encoders keep message data apart.
    pub data_classes: &'static [&'static str],
}

impl Dialect {
    /// A dialect with no quirk.
    pub const PLAIN: Self = Self {
        name: "",
        tag_suffix: None,
        prompt_prefix: None,
        effort_header: None,
        data_tokenizers: &[],
        data_types: &[],
        data_classes: &[],
    };
}

tessera_frontend_registry::adopt! {
    /// Every registered dialect.
    pub static DIALECTS: Detect<Dialect>, key |d| d.name;
}

/// Registers a dialect: name, then the fields it sets.
#[macro_export]
macro_rules! dialect {
    ($name:literal, $($field:ident: $value:expr),+ $(,)?) => {
        const _: () = {
            $crate::scatter! {
                #[scatter($crate::DIALECTS)]
                static DIALECT: $crate::Dialect = $crate::Dialect {
                    name: $name,
                    $($field: $value,)+
                    ..$crate::Dialect::PLAIN
                };
            }
        };
    };
}

/// The tag suffixes that `source` writes.
fn suffixes(source: &str) -> impl Iterator<Item = &'static str> + '_ {
    let all = DIALECTS.iter().filter_map(|d| d.tag_suffix);
    all.filter(move |s| source.contains(s))
}

/// Whether `source` builds `tag` from a registered suffix.
pub(crate) fn has_suffixed(source: &str, tag: &str) -> bool {
    suffixes(source).any(|s| tag.contains(s) && source.contains(&tag.replace(s, "{}")))
}

/// Whether `source` writes a think tag with a suffix slot.
pub(crate) fn has_think_slot(source: &str) -> bool {
    source.contains("<think{}>") && suffixes(source).next().is_some()
}

/// The dialect whose effort header `source` writes.
pub(crate) fn effort_header(source: &str) -> Result<Option<&'static Dialect>, Error> {
    let mut found: Option<&'static Dialect> = None;
    for dialect in DIALECTS.iter() {
        if !dialect.effort_header.is_some_and(|h| source.contains(h)) {
            continue;
        }
        if let Some(first) = found {
            let (a, b) = (first.name, dialect.name);
            let msg = format!("chat template matches dialects {a} and {b}");
            return Err(Error::new(ErrorKind::InvalidOperation, msg));
        }
        found = Some(dialect);
    }
    Ok(found)
}

/// Closes a trailing open think block. Removes `header`'s effort line.
pub(crate) fn close_open_think(text: &mut String, header: Option<&Dialect>) {
    let suffixed = |s: &&str| text.ends_with(&format!("<think{s}>"));
    if text.ends_with("<think>") {
        text.push_str("</think>");
    } else if text.ends_with("<think>\n") {
        text.push_str("</think>\n");
    } else if let Some(s) = DIALECTS.iter().filter_map(|d| d.tag_suffix).find(suffixed) {
        text.push_str(&format!("</think{s}>"));
    } else {
        return;
    }
    let Some(dialect) = header else { return };
    let Some(effort) = dialect.effort_header else {
        return;
    };
    let mut i = match dialect.prompt_prefix {
        Some(p) if text.starts_with(p) => p.len(),
        _ => 0,
    };
    if text[i..].starts_with('\n') {
        i += 1;
    }
    if text[i..].starts_with(effort) {
        let start = i + effort.len();
        let end = text[start..]
            .find(|c: char| !c.is_ascii_alphabetic())
            .map_or(text.len(), |n| start + n);
        text.replace_range(i..end, "");
    }
}

/// Whether tokenizer class `class` keeps message data apart.
pub(crate) fn keeps_data(class: &str) -> bool {
    DIALECTS.iter().any(|d| d.data_tokenizers.contains(&class))
}

/// Whether the model type or a class keeps data apart.
pub(crate) fn model_keeps(kind: Option<&str>, classes: [Option<&str>; 2]) -> bool {
    for d in DIALECTS.iter() {
        if kind.is_some_and(|t| d.data_types.contains(&t)) {
            return true;
        }
        if classes.iter().flatten().any(|n| d.data_classes.contains(n)) {
            return true;
        }
    }
    false
}
