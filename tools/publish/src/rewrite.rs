//! Path edits that move a crate into a merged crate.

use std::collections::BTreeMap;
use std::ops::Range;

use crate::tokens::{Cursor, Tok, Token, apply, tokens};

/// One external `mod` declaration found in a source file.
pub(crate) struct Submod {
    /// Inline `mod` path segments wrapping this declaration.
    pub inline: Vec<String>,
    /// Candidate path attribute values.
    pub paths: Vec<String>,
    /// True when an unconditional path attribute exists.
    pub uncond_path: bool,
    /// Module identifier without `r#`.
    pub name: String,
}

/// Rewritten source along with its macro exports and submodules.
pub(crate) struct Rewritten {
    pub text: String,
    pub exports: Vec<String>,
    pub submods: Vec<Submod>,
    /// Whether any `crate::` path was rewritten for this module.
    pub uses_crate: bool,
}

/// How the paths in one crate's files change.
pub(crate) struct Moves<'a> {
    /// The module `crate::` now names, or empty.
    pub module: &'a str,
    /// Replacement paths, by crate name.
    pub names: &'a BTreeMap<String, String>,
    /// The crate's directory in its package, or empty.
    pub dir: &'a str,
    /// New paths for `include!` files, by their old path.
    pub include: &'a dyn Fn(&str) -> Option<String>,
    /// Feature replacing positive `#[cfg(test)]` gates in lint shards.
    pub test_feature: Option<&'a str>,
}

type Edit = (Range<usize>, String);

pub(crate) fn rewrite(src: &str, moves: &Moves) -> Result<String, String> {
    let toks = tokens(src)?;
    Ok(rewrite_toks(src, &toks, moves)?.0)
}

pub(crate) fn rewrite_all(src: &str, moves: &Moves) -> Result<Rewritten, String> {
    let toks = tokens(src)?;
    let (text, uses_crate) = rewrite_toks(src, &toks, moves)?;
    let exports = exports_in(&toks);
    let submods = submods_in(src, &toks);
    Ok(Rewritten {
        text,
        exports,
        submods,
        uses_crate,
    })
}

fn rewrite_toks(src: &str, toks: &[Token], moves: &Moves) -> Result<(String, bool), String> {
    let t = Cursor(toks);
    let mut edits = Vec::new();
    let mut uses_crate = false;
    let mut i = 0;
    while i < toks.len() {
        if let Some(end) = alias(&t, i, moves) {
            edits.push((t.span(i, end), String::new()));
            i = end + 1;
            continue;
        }
        if let Some((next, edit)) = cfg_test(src, &t, i, moves) {
            edits.extend(edit);
            i = next;
            continue;
        }
        if let Some(edit) = automod_test(src, &t, i, moves) {
            edits.push(edit);
            i += 1;
            continue;
        }
        let edit = if let Some(e) = in_crate(&t, i, moves) {
            uses_crate = true;
            Some(e)
        } else {
            renamed(&t, i, moves)
                .or_else(|| in_dir(src, &t, i, moves))
                .or_else(|| included(src, &t, i, moves))
        };
        edits.extend(edit);
        i += 1;
    }
    Ok((apply(src, edits)?, uses_crate))
}

/// Passes `moves.test_feature` to `tessera_automod::dir!(...)` in lint shards.
fn automod_test(src: &str, t: &Cursor, i: usize, m: &Moves) -> Option<Edit> {
    let feat = m.test_feature?;
    if !t.is(i, "tessera_automod")
        || !t.punct(i + 1, ':')
        || !t.punct(i + 2, ':')
        || !t.is(i + 3, "dir")
        || !t.punct(i + 4, '!')
        || t.tok(i + 5) != Some(&Tok::Open)
        || &src[t.0[i + 5].at.clone()] != "("
    {
        return None;
    }
    let close = skip_group(t.0, i + 5) - 1;
    let at = t.0[close].at.start;
    let sep = if close > i + 6 && t.punct(close - 1, ',') {
        " "
    } else {
        ", "
    };
    Some((at..at, format!("{sep}test_feature = \"{feat}\"")))
}

/// Rewrites `#[cfg(test)]` and `#[cfg(all(test, ...))]` to `moves.test_feature`.
fn cfg_test(src: &str, t: &Cursor, i: usize, m: &Moves) -> Option<(usize, Option<Edit>)> {
    let feat = m.test_feature?;
    if !t.punct(i, '#')
        || t.tok(i + 1) != Some(&Tok::Open)
        || &src[t.0[i + 1].at.clone()] != "["
        || !t.is(i + 2, "cfg")
        || t.tok(i + 3) != Some(&Tok::Open)
        || &src[t.0[i + 3].at.clone()] != "("
    {
        return None;
    }
    let attr_end = skip_group(t.0, i + 1);
    let cfg_end = skip_group(t.0, i + 3);
    if cfg_end + 1 != attr_end {
        return None;
    }
    let repl = format!("feature = \"{feat}\"");
    if i + 6 == cfg_end && t.is(i + 4, "test") {
        return Some((attr_end, Some((t.0[i + 4].at.clone(), repl))));
    }
    if t.is(i + 4, "all") && t.tok(i + 5) == Some(&Tok::Open) && &src[t.0[i + 5].at.clone()] == "("
    {
        let all_end = skip_group(t.0, i + 5);
        if all_end + 1 == cfg_end {
            let mut depth = 0usize;
            let mut j = i + 6;
            while j + 1 < all_end {
                match t.tok(j) {
                    Some(Tok::Open) => depth += 1,
                    Some(Tok::Close) => depth = depth.saturating_sub(1),
                    _ if depth == 0 && t.is(j, "test") => {
                        let prev_ok = j == i + 6 || t.punct(j - 1, ',');
                        let next_ok = j + 2 == all_end || t.punct(j + 1, ',');
                        if prev_ok && next_ok {
                            return Some((attr_end, Some((t.0[j].at.clone(), repl))));
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
        }
    }
    None
}

/// The last token of an alias of a merged crate.
fn alias(t: &Cursor, i: usize, m: &Moves) -> Option<usize> {
    let named = |j: usize| t.ident(j).is_some_and(|n| m.names.contains_key(n));
    if t.is(i, "extern") && t.is(i + 1, "crate") && t.is(i + 2, "self") {
        return (t.is(i + 3, "as") && named(i + 4) && t.punct(i + 5, ';')).then_some(i + 5);
    }
    if t.is(i, "use") && t.is(i + 1, "crate") && t.is(i + 2, "as") {
        return (named(i + 3) && t.punct(i + 4, ';')).then_some(i + 4);
    }
    // `use name as _` links a crate. Modules need none.
    if t.is(i, "use") && named(i + 1) && t.is(i + 2, "as") && t.is(i + 3, "_") {
        return t.punct(i + 4, ';').then_some(i + 4);
    }
    if t.is(i, "self") && t.is(i + 1, "as") && named(i + 2) {
        return Some(if t.punct(i + 3, ',') { i + 3 } else { i + 2 });
    }
    None
}

/// Keywords that may come before a leading `::`.
const KEYWORDS: [&str; 16] = [
    "use", "as", "in", "for", "impl", "dyn", "where", "let", "mut", "ref", "return", "pub", "type",
    "match", "if", "move",
];

/// `crate::`, `$crate::` and `crate = crate` gain the module.
fn in_crate(t: &Cursor, i: usize, m: &Moves) -> Option<Edit> {
    if m.module.is_empty() || !t.is(i, "crate") {
        return None;
    }
    let value = i >= 2 && t.punct(i - 1, '=') && t.is(i - 2, "crate");
    let at = match (t.colons(i + 1), value) {
        (true, _) => t.0[i + 2].at.end,
        (false, true) => t.0[i].at.end,
        _ => return None,
    };
    let text = if value {
        format!("::{}", m.module)
    } else {
        format!("{}::", m.module)
    };
    Some((at..at, text))
}

/// A merged crate's name as the first path segment.
fn renamed(t: &Cursor, i: usize, m: &Moves) -> Option<Edit> {
    let to = m.names.get(t.ident(i)?)?;
    let alias = i > 0 && t.is(i - 1, "as") && !t.colons(i + 1);
    let field = i > 1 && t.punct(i - 1, '.') && !t.punct(i - 2, '.');
    if alias || field {
        return None;
    }
    if i < 2 || !t.colons(i - 2) {
        return Some((t.0[i].at.clone(), to.clone()));
    }
    // Later segments are not crate names, except after `#var`.
    let quoted = i >= 4 && t.punct(i - 4, '#');
    let segment = match t.tok(i.wrapping_sub(3)) {
        Some(Tok::Ident(w)) => !KEYWORDS.contains(&w.as_str()),
        Some(Tok::Punct('>', _)) => true,
        _ => false,
    };
    if i >= 3 && !quoted && segment {
        return None;
    }
    let text = if to.starts_with("crate") {
        to.clone()
    } else {
        format!("::{to}")
    };
    Some((t.span(i - 2, i), text))
}

/// Paths under `CARGO_MANIFEST_DIR` gain the crate's directory.
fn in_dir(src: &str, t: &Cursor, i: usize, m: &Moves) -> Option<Edit> {
    if m.dir.is_empty() {
        return None;
    }
    let lit = |j: usize| (t.tok(j) == Some(&Tok::Lit)).then(|| &src[t.0[j].at.clone()]);
    if let Some(text) = lit(i).filter(|s| s.contains("$CARGO_MANIFEST_DIR/")) {
        let to = format!("$CARGO_MANIFEST_DIR/{}/", m.dir);
        return Some((t.0[i].at.clone(), text.replace("$CARGO_MANIFEST_DIR/", &to)));
    }
    let env = t.is(i, "env") && t.punct(i + 1, '!') && t.tok(i + 2) == Some(&Tok::Open);
    if env && lit(i + 3) == Some("\"CARGO_MANIFEST_DIR\"") && t.tok(i + 4) == Some(&Tok::Close) {
        let text = format!("concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/{}\")", m.dir);
        return Some((t.span(i, i + 4), text));
    }
    None
}

/// Moved `include!`, `include_str!` and `include_bytes!` files get new paths.
fn included(src: &str, t: &Cursor, i: usize, m: &Moves) -> Option<Edit> {
    let named = ["include", "include_str", "include_bytes"]
        .iter()
        .any(|n| t.is(i, n));
    let call = named && t.punct(i + 1, '!') && t.tok(i + 2) == Some(&Tok::Open);
    if !call || t.tok(i + 3) != Some(&Tok::Lit) {
        return None;
    }
    let at = t.0[i + 3].at.clone();
    let old = src[at.clone()].trim_matches('"');
    (m.include)(old).map(|new| (at, format!("{new:?}")))
}

/// Names of the `#[macro_export]` macros in `toks`.
fn exports_in(toks: &[Token]) -> Vec<String> {
    let t = Cursor(toks);
    let mut out = Vec::new();
    for i in 0..toks.len() {
        let marked =
            t.punct(i, '#') && t.tok(i + 1) == Some(&Tok::Open) && t.is(i + 2, "macro_export");
        if marked && t.is(i + 4, "macro_rules") && t.punct(i + 5, '!') {
            out.extend(t.ident(i + 6).map(String::from));
        }
    }
    out
}

/// External `mod` declarations from a flat token list.
fn submods_in(src: &str, toks: &[Token]) -> Vec<Submod> {
    let t = Cursor(toks);
    let mut out = Vec::new();
    let mut inline: Vec<String> = Vec::new();
    let mut scopes: Vec<bool> = Vec::new();
    let mut paths: Vec<String> = Vec::new();
    let mut uncond_path = false;
    let mut i = 0;
    while i < toks.len() {
        if t.punct(i, '#')
            && t.tok(i + 1) == Some(&Tok::Open)
            && &src[toks[i + 1].at.clone()] == "["
        {
            let next = skip_group(toks, i + 1);
            if next >= i + 3 {
                collect_attr_paths(
                    src,
                    toks,
                    i + 2,
                    next - 1,
                    true,
                    &mut paths,
                    &mut uncond_path,
                );
            }
            i = next;
            continue;
        }
        if t.is(i, "pub") {
            i = if t.tok(i + 1) == Some(&Tok::Open) {
                skip_group(toks, i + 1)
            } else {
                i + 1
            };
            continue;
        }
        if t.is(i, "unsafe") {
            i += 1;
            continue;
        }
        if t.is(i, "mod")
            && let Some(raw) = t.ident(i + 1)
        {
            let name = raw.strip_prefix("r#").unwrap_or(raw).to_string();
            if t.punct(i + 2, ';') {
                out.push(Submod {
                    inline: inline.clone(),
                    paths: std::mem::take(&mut paths),
                    uncond_path,
                    name,
                });
                uncond_path = false;
                i += 3;
                continue;
            }
            if t.tok(i + 2) == Some(&Tok::Open) && &src[toks[i + 2].at.clone()] == "{" {
                let seg = paths.first().cloned().unwrap_or(name);
                paths.clear();
                uncond_path = false;
                inline.push(seg);
                scopes.push(true);
                i += 3;
                continue;
            }
        }
        paths.clear();
        uncond_path = false;
        match toks[i].tok {
            Tok::Open => scopes.push(false),
            Tok::Close if scopes.pop() == Some(true) => {
                inline.pop();
            }
            _ => {}
        }
        i += 1;
    }
    out
}

/// Extracts path values from path and cfg_attr attributes.
fn collect_attr_paths(
    src: &str,
    toks: &[Token],
    start: usize,
    end: usize,
    top_level: bool,
    paths: &mut Vec<String>,
    uncond_path: &mut bool,
) {
    let t = Cursor(toks);
    if start + 3 == end
        && t.is(start, "path")
        && t.punct(start + 1, '=')
        && t.tok(start + 2) == Some(&Tok::Lit)
    {
        if let Some(val) = unquote(&src[toks[start + 2].at.clone()]) {
            paths.push(val);
            if top_level {
                *uncond_path = true;
            }
        }
        return;
    }
    if start + 2 < end
        && t.is(start, "cfg_attr")
        && t.tok(start + 1) == Some(&Tok::Open)
        && &src[toks[start + 1].at.clone()] == "("
    {
        let group_end = skip_group(toks, start + 1).min(end);
        if group_end < start + 3 {
            return;
        }
        // Splits items inside cfg_attr.
        let mut depth = 0usize;
        let mut item_start = start + 2;
        let mut first = true;
        let mut j = start + 2;
        while j < group_end - 1 {
            match toks[j].tok {
                Tok::Open => depth += 1,
                Tok::Close => depth = depth.saturating_sub(1),
                Tok::Punct(',', _) if depth == 0 => {
                    if !first && item_start < j {
                        collect_attr_paths(src, toks, item_start, j, false, paths, uncond_path);
                    }
                    first = false;
                    item_start = j + 1;
                }
                _ => {}
            }
            j += 1;
        }
        if !first && item_start < group_end - 1 {
            collect_attr_paths(
                src,
                toks,
                item_start,
                group_end - 1,
                false,
                paths,
                uncond_path,
            );
        }
    }
}

/// Index after the matching `Close` token.
fn skip_group(toks: &[Token], start: usize) -> usize {
    let mut depth = 0usize;
    let mut i = start;
    while i < toks.len() {
        match toks[i].tok {
            Tok::Open => depth += 1,
            Tok::Close => {
                depth -= 1;
                if depth == 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    toks.len()
}

/// Unquotes a normal or raw string literal.
fn unquote(lit: &str) -> Option<String> {
    if let Some(s) = lit.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        return Some(s.to_string());
    }
    let rest = lit.strip_prefix('r')?;
    let hashes = rest.bytes().take_while(|&b| b == b'#').count();
    let inner = rest.get(hashes..)?.strip_prefix('"')?;
    let tail = format!("\"{}", "#".repeat(hashes));
    inner.strip_suffix(&tail).map(str::to_string)
}
