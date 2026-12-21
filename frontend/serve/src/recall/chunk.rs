//! Prose and code chunking for recall.

use std::borrow::Cow;

const KEYS: &[&str] = &[
    "fn",
    "struct",
    "enum",
    "trait",
    "type",
    "mod",
    "union",
    "def",
    "class",
    "function",
    "interface",
    "func",
    "const",
    "static",
];
const MODS: &[&str] = &[
    "async",
    "unsafe",
    "export",
    "default",
    "extern",
    "mut",
    "public",
    "private",
    "protected",
];

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Item,
    Import,
    Meta,
    Other,
}

fn is_id(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// The name an item line declares.
fn item_name(line: &str) -> Option<&str> {
    let mut words = line.split_whitespace().peekable();
    while let Some(w) = words.next() {
        if w == "pub" || w.starts_with("pub(") || w.starts_with('"') || MODS.contains(&w) {
            continue;
        }
        if !KEYS.contains(&w) {
            let top = !line.starts_with(char::is_whitespace);
            let set = top && words.next() == Some("=") && w.bytes().all(is_id);
            return set.then_some(w);
        }
        let lead = matches!(w, "const" | "static");
        if lead
            && words
                .peek()
                .is_some_and(|n| matches!(*n, "fn" | "async" | "unsafe" | "mut"))
        {
            continue;
        }
        let name = words.next()?;
        let end = name.bytes().position(|b| !is_id(b)).unwrap_or(name.len());
        let typed = name[end..].starts_with(':')
            || words
                .peek()
                .is_some_and(|n| *n == "=" || n.starts_with(':'));
        return (end > 0 && (typed || !lead)).then(|| &name[..end]);
    }
    None
}

fn is_impl(line: &str) -> bool {
    let first = line
        .split_whitespace()
        .find(|w| !MODS.contains(w) && !w.starts_with("pub"));
    first.is_some_and(|w| w == "impl" || w.starts_with("impl<") || w == "macro_rules!")
}

fn is_import(line: &str) -> bool {
    let t = line.trim_start_matches("pub ");
    t.starts_with("use ")
        || t.starts_with("import ")
        || t.starts_with("#include")
        || t.starts_with("extern crate ")
        || (t.starts_with("from ") && t.contains(" import "))
}

fn is_meta(line: &str) -> bool {
    ["#[", "//", "/*", "@", "# "]
        .iter()
        .any(|p| line.starts_with(p))
}

fn kind(line: &str) -> Kind {
    if line.starts_with(char::is_whitespace) {
        Kind::Other
    } else if is_import(line) {
        Kind::Import
    } else if is_meta(line) {
        Kind::Meta
    } else if item_name(line).is_some() || is_impl(line) {
        Kind::Item
    } else {
        Kind::Other
    }
}

/// Line runs of one item or one import group.
fn segments<'a, 'b>(lines: &'b [&'a str]) -> Vec<&'b [&'a str]> {
    let (mut out, mut from, mut prev) = (Vec::new(), 0, Kind::Other);
    for (i, line) in lines.iter().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let k = kind(line);
        let joins = prev == Kind::Meta || (k == Kind::Import && prev == Kind::Import);
        if k != Kind::Other && !joins && i > from {
            out.push(&lines[from..i]);
            from = i;
        }
        prev = k;
    }
    out.push(&lines[from..]);
    out
}

fn is_code(chunk: &str) -> bool {
    chunk.starts_with("```") || file_header(chunk).is_some()
}

/// Names a code chunk declares.
pub(super) fn defs(chunk: &str) -> Vec<&str> {
    if !is_code(chunk) {
        return Vec::new();
    }
    chunk.lines().filter_map(item_name).collect()
}

/// Names a code chunk calls, imports or uses as types.
pub(super) fn refs(chunk: &str) -> Vec<&str> {
    let mut out = Vec::new();
    if !is_code(chunk) {
        return out;
    }
    for line in chunk.lines() {
        if is_meta(line.trim_start()) || file_header(line).is_some() {
            continue;
        }
        let (bytes, import) = (line.as_bytes(), is_import(line));
        let mut at = 0;
        while at < bytes.len() {
            if !is_id(bytes[at]) {
                at += 1;
                continue;
            }
            let from = at;
            while at < bytes.len() && is_id(bytes[at]) {
                at += 1;
            }
            let call = bytes.get(at) == Some(&b'(');
            let qualified = from > 0 && matches!(bytes[from - 1], b'.' | b':');
            let named = bytes[from].is_ascii_uppercase() || import || (call && !qualified);
            if named && at - from >= 3 && !bytes[from].is_ascii_digit() {
                out.push(&line[from..at]);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn word_count(s: &str) -> usize {
    s.split_whitespace().count()
}

/// The file header line of a block.
fn file_header(block: &str) -> Option<&str> {
    let mut lines = block.lines().map(str::trim).filter(|l| !l.is_empty());
    let first = lines.next()?;
    let cand = if first.starts_with("```") {
        lines.next()?
    } else {
        first
    };
    if cand.len() > 160 {
        return None;
    }
    let low = cand.to_ascii_lowercase();
    let is_hdr = low.starts_with("--- source file:")
        || low.starts_with("--- file:")
        || low.starts_with("=== file:")
        || low.starts_with("// file:")
        || low.starts_with("# file:")
        || low.starts_with("/* file:")
        || low.starts_with("file:")
        || low.starts_with("diff --git ")
        || low.starts_with("+++ b/")
        || (low.starts_with("## [") && cand.contains('.'));
    is_hdr.then_some(cand)
}

fn push_chunk(out: &mut Vec<String>, hdr: Option<&str>, chunk: &str) {
    let t = chunk.trim();
    if t.is_empty() {
        return;
    }
    match hdr {
        Some(h) if !t.starts_with(h) => out.push(format!("{h}\n{t}")),
        _ => out.push(t.to_string()),
    }
}

/// Packs lines into chunks of at most `cap` words.
fn split_words(text: &str, cap: usize, hdr: Option<&str>, out: &mut Vec<String>) {
    let mut cur = String::new();
    let mut cur_w = 0usize;
    for line in text.lines() {
        let lw = word_count(line);
        if cur_w > 0 && cur_w + lw > cap {
            push_chunk(out, hdr, &cur);
            cur.clear();
            cur_w = 0;
        }
        if lw > cap {
            for word in line.split_whitespace() {
                if cur_w >= cap {
                    push_chunk(out, hdr, &cur);
                    cur.clear();
                    cur_w = 0;
                }
                if !cur.is_empty() {
                    cur.push(' ');
                }
                cur.push_str(word);
                cur_w += 1;
            }
            continue;
        }
        if !cur.is_empty() {
            cur.push('\n');
        }
        cur.push_str(line);
        cur_w += lw;
    }
    push_chunk(out, hdr, &cur);
}

fn indent(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

/// One chunk, or one per method if long.
fn split_item(item: &[&str], cap: usize, hdr: Option<&str>, out: &mut Vec<String>) {
    let text = item.join("\n");
    if word_count(&text) <= cap {
        return push_chunk(out, hdr, &text);
    }
    let inner = |l: &str| indent(l) > 0 && item_name(l).is_some();
    let depth = item
        .iter()
        .skip(1)
        .filter(|l| inner(l))
        .map(|l| indent(l))
        .min();
    let Some(depth) = depth else {
        return split_words(&text, cap, hdr, out);
    };
    let mut cuts = vec![0];
    for i in 1..item.len() {
        if indent(item[i]) != depth || !inner(item[i]) {
            continue;
        }
        let floor = cuts[cuts.len() - 1];
        let mut at = i;
        while at > floor + 1 && indent(item[at - 1]) == depth && is_meta(item[at - 1].trim_start())
        {
            at -= 1;
        }
        cuts.push(at);
    }
    cuts.push(item.len());
    for pair in cuts.windows(2) {
        if pair == [0, 1] {
            continue;
        }
        let body = item[pair[0]..pair[1]].join("\n");
        let piece = if pair[0] == 0 {
            body
        } else {
            format!("{}\n{body}", item[0])
        };
        split_words(&piece, cap, hdr, out);
    }
}

/// Runs of lines split at blank lines and fences.
fn blocks(text: &str) -> Vec<(bool, String)> {
    let mut out = Vec::new();
    let (mut cur, mut fenced) = (String::new(), false);
    let mut flush = |cur: &mut String, code: bool| {
        if !cur.trim().is_empty() {
            out.push((code, std::mem::take(cur)));
        }
        cur.clear();
    };
    for line in text.lines() {
        let fence = line.trim_start().starts_with("```");
        if fence && !fenced {
            flush(&mut cur, false);
        } else if !fenced && line.trim().is_empty() {
            flush(&mut cur, false);
            continue;
        }
        if !cur.is_empty() {
            cur.push('\n');
        }
        cur.push_str(line);
        if fence {
            fenced = !fenced;
            if !fenced {
                flush(&mut cur, true);
            }
        }
    }
    flush(&mut cur, fenced);
    out
}

fn looks_code(block: &str) -> bool {
    block.lines().any(|l| {
        item_name(l).is_some()
            || l.starts_with("    ")
            || l.starts_with('\t')
            || l.ends_with([';', '{', '}'])
    })
}

/// Scans matching closing brace for a JSON object.
fn json_obj_end(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start) != Some(&b'{') {
        return None;
    }
    let (mut depth, mut in_str, mut esc, mut i) = (0usize, false, false, start);
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == b'{' {
            depth += 1;
        } else if b == b'}' {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

const TOOL_TAGS: &[(&str, &str)] = &[
    ("<tools>", "</tools>"),
    ("<tool_definitions>", "</tool_definitions>"),
    ("<functions>", "</functions>"),
    ("<available_tools>", "</available_tools>"),
    ("<tool_declarations>", "</tool_declarations>"),
];

/// True when `text` contains a supported XML tool-schema block.
pub(super) fn has_tool_block(text: &str) -> bool {
    TOOL_TAGS.iter().any(|&(open, _)| text.contains(open))
}

fn next_tool_tag(text: &str, from: usize) -> Option<(usize, &'static str, &'static str)> {
    TOOL_TAGS
        .iter()
        .filter_map(|&(open, close)| text[from..].find(open).map(|rel| (from + rel, open, close)))
        .min_by_key(|&(pos, _, _)| pos)
}

fn is_tool_json(raw: &str) -> bool {
    raw.contains("\"name\"")
        || raw.contains("\"inputSchema\"")
        || raw.contains("\"parametersJsonSchema\"")
        || raw.contains("\"function_declarations\"")
}

/// Extracts atomic tool JSON objects from XML tool-definition blocks.
fn extract_tools(text: &str) -> (Vec<String>, String) {
    let (mut tools, mut rest, mut pos) = (Vec::new(), String::with_capacity(text.len()), 0);
    while let Some((open, open_tag, close_tag)) = next_tool_tag(text, pos) {
        let body = open + open_tag.len();
        rest.push_str(&text[pos..open]);
        rest.push('\n');
        let end = text[body..].find(close_tag).map(|r| body + r);
        let slice = &text[body..end.unwrap_or(text.len())];
        let bytes = slice.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'{'
                && let Some(obj_end) = json_obj_end(bytes, i)
            {
                let raw = slice[i..=obj_end].trim();
                if is_tool_json(raw) {
                    tools.push(raw.to_string());
                }
                i = obj_end + 1;
                continue;
            }
            i += 1;
        }
        pos = end.map_or(text.len(), |e| e + close_tag.len());
    }
    if pos < text.len() {
        rest.push_str(&text[pos..]);
    }
    (tools, rest)
}

/// Prose chunks by words, code chunks by item and path.
pub(super) fn chunk_text(text: &str, max_words: usize) -> Vec<String> {
    let cap = max_words.max(24);
    let (mut out, body_owned);
    let body = if has_tool_block(text) {
        let (tools, rest) = extract_tools(text);
        out = tools;
        body_owned = rest;
        body_owned.as_str()
    } else {
        out = Vec::new();
        text
    };
    let mut path = None::<String>;
    for (fenced, block) in blocks(body) {
        let own = file_header(&block).map(str::to_string);
        if own.is_some() {
            if block.lines().count() == 1 {
                path = own;
                continue;
            }
            path.clone_from(&own);
        }
        let mut lines: Vec<&str> = block.lines().collect();
        let open = lines.first().filter(|l| l.trim_start().starts_with("```"));
        let fence = open.map(|l| l.trim().to_string());
        let code = fenced || (path.is_some() && looks_code(&block));
        if !code {
            split_words(&block, cap, None, &mut out);
            continue;
        }
        lines.retain(|l| !l.trim_start().starts_with("```") && Some(l.trim()) != own.as_deref());
        let hdr = path.clone().or(fence);
        for item in segments(&lines) {
            split_item(item, cap, hdr.as_deref(), &mut out);
        }
    }
    out
}

/// Strips invisible PDF/HTML Unicode artifacts on recalled text.
pub(super) fn sanitize_recalled_unicode(text: &str) -> Cow<'_, str> {
    if !text.contains([
        '\u{00A0}', '\u{00AD}', '\u{2007}', '\u{200B}', '\u{202F}', '\u{FEFF}',
    ]) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    let mut prev_alpha = false;
    while let Some(c) = chars.next() {
        match c {
            '\u{00A0}' | '\u{202F}' | '\u{2007}' => {
                out.push(' ');
                prev_alpha = false;
            }
            '\u{200B}' | '\u{FEFF}' => {}
            '\u{00AD}' => {
                if prev_alpha {
                    let mut probe = chars.clone();
                    match probe.next() {
                        Some(' ') | Some('\n') => {
                            if probe.peek().is_some_and(|n| n.is_alphabetic()) {
                                chars.next();
                            }
                        }
                        Some('\r') if probe.peek() == Some(&'\n') => {
                            probe.next();
                            if probe.peek().is_some_and(|n| n.is_alphabetic()) {
                                chars.next();
                                chars.next();
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {
                out.push(c);
                prev_alpha = c.is_alphabetic();
            }
        }
    }
    Cow::Owned(out)
}
