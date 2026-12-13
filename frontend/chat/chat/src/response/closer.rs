//! Block and tag closers: literal, lookahead and regex.

use super::pattern::{branches, parse_literal_closers, stream_rule};
use fancy_regex::Regex;
use std::error::Error;

/// One literal closer: consuming or zero-width positive lookahead.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Closer {
    pub needle: String,
    pub consume: bool,
}

impl Closer {
    pub(super) fn consume(needle: String) -> Self {
        Self {
            needle,
            consume: true,
        }
    }

    pub(super) fn peek(needle: String) -> Self {
        Self {
            needle,
            consume: false,
        }
    }

    pub(super) fn consumed_len(&self) -> usize {
        if self.consume { self.needle.len() } else { 0 }
    }
}

/// Streaming settlement rule for regex closers.
#[derive(Clone)]
pub(super) enum StreamRule {
    AfterEnd,
    NotPrefixes(Vec<String>),
    TrailingChars(usize),
    DeferEof,
}

impl StreamRule {
    fn settled(&self, text: &str, end: usize) -> bool {
        let after = &text[end..];
        match self {
            Self::AfterEnd => !after.is_empty(),
            Self::NotPrefixes(guards) => {
                !after.is_empty() && !guards.iter().any(|g| g.starts_with(after))
            }
            Self::TrailingChars(need) => {
                !after.is_empty() && after.chars().nth(need.saturating_sub(1)).is_some()
            }
            Self::DeferEof => false,
        }
    }
}

/// Compiled close condition for a block or content field.
#[derive(Clone)]
pub(super) enum Closers {
    Literals(Vec<Closer>),
    Pattern {
        regex: Regex,
        needles: Vec<String>,
        consuming: Vec<String>,
        unanchored: bool,
        rule: StreamRule,
    },
}

impl Closers {
    pub(super) fn empty() -> Self {
        Self::Literals(Vec::new())
    }

    pub(super) fn compile(
        close: Vec<String>,
        pattern: Option<String>,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        if !close.is_empty() {
            return Ok(Self::Literals(
                close.into_iter().map(Closer::consume).collect(),
            ));
        }
        let Some(pat) = pattern else {
            return Ok(Self::empty());
        };
        if let Some(list) = parse_literal_closers(&pat) {
            return Ok(Self::Literals(list));
        }
        let regex = Regex::new(&pat)?;
        let rule = stream_rule(&pat);
        let (needles, consuming, unanchored) = branches(&pat);
        Ok(Self::Pattern {
            regex,
            needles,
            consuming,
            unanchored,
            rule,
        })
    }

    pub(super) fn is_empty(&self) -> bool {
        matches!(self, Self::Literals(list) if list.is_empty())
    }

    pub(super) fn needs_buffer(&self) -> bool {
        self.is_empty()
            || matches!(
                self,
                Self::Pattern {
                    rule: StreamRule::DeferEof,
                    ..
                } | Self::Pattern {
                    unanchored: true,
                    ..
                }
            )
    }

    pub(super) fn find_for(&self, text: &str, eof: bool) -> Option<(usize, usize)> {
        self.find_from_for(text, 0, eof)
    }

    pub(super) fn find_from_for(
        &self,
        text: &str,
        from: usize,
        eof: bool,
    ) -> Option<(usize, usize)> {
        if from > text.len() {
            return None;
        }
        match self {
            Self::Literals(list) => {
                find_closers_for(&text[from..], list, eof).map(|(at, len)| (from + at, len))
            }
            Self::Pattern { regex, rule, .. } => {
                if !eof && matches!(rule, StreamRule::DeferEof) {
                    return None;
                }
                let m = regex.find_from_pos(text, from).ok().flatten()?;
                if !eof && !rule.settled(text, m.end()) {
                    return None;
                }
                Some((m.start(), m.end() - m.start()))
            }
        }
    }

    /// Trailing bytes held to match closers across chunk boundaries.
    pub(super) fn tail_hold(&self, buf: &str) -> usize {
        match self {
            Self::Literals(list) => {
                let needles: Vec<&str> = list.iter().map(|c| c.needle.as_str()).collect();
                tail_hold(buf, &needles)
            }
            Self::Pattern {
                needles,
                unanchored,
                ..
            } => {
                if *unanchored {
                    return buf.len();
                }
                let refs: Vec<&str> = needles.iter().map(String::as_str).collect();
                let mut hold = tail_hold(buf, &refs);
                for needle in needles {
                    if let Some(at) = buf.find(needle.as_str()) {
                        hold = hold.max(buf.len() - at);
                    }
                }
                hold
            }
        }
    }

    pub(super) fn consuming(&self) -> Vec<&str> {
        match self {
            Self::Literals(list) => list
                .iter()
                .filter(|c| c.consume)
                .map(|c| c.needle.as_str())
                .collect(),
            Self::Pattern { consuming, .. } => consuming.iter().map(String::as_str).collect(),
        }
    }

    /// The underlying literal closer slice, if not a regex pattern.
    pub(super) fn slice(&self) -> Option<&[Closer]> {
        match self {
            Self::Literals(list) => Some(list),
            Self::Pattern { .. } => None,
        }
    }

    /// Whether `tail` is a strict prefix of a closer needle.
    pub(super) fn is_literal_prefix(&self, tail: &str) -> bool {
        if tail.is_empty() {
            return false;
        }
        match self {
            Self::Literals(list) => list
                .iter()
                .any(|c| c.needle.len() > tail.len() && c.needle.starts_with(tail)),
            Self::Pattern { needles, .. } => needles
                .iter()
                .any(|n| n.len() > tail.len() && n.starts_with(tail)),
        }
    }

    /// Trailing bytes matching a strict prefix of a closer needle.
    pub(super) fn literal_tail_hold(&self, buf: &str) -> usize {
        match self {
            Self::Literals(list) => {
                let needles: Vec<&str> = list.iter().map(|c| c.needle.as_str()).collect();
                tail_hold(buf, &needles)
            }
            Self::Pattern { needles, .. } => {
                let refs: Vec<&str> = needles.iter().map(String::as_str).collect();
                tail_hold(buf, &refs)
            }
        }
    }

    /// The needles, when every closer is a consumed literal.
    pub(super) fn literals(&self) -> Option<Vec<&str>> {
        let Self::Literals(list) = self else {
            return None;
        };
        list.iter()
            .map(|c| c.consume.then_some(c.needle.as_str()))
            .collect()
    }
}

/// Selected tag boundary action against a block closer.
pub(super) struct TagHit {
    pub at: usize,
    pub drain: usize,
    pub done: bool,
    pub trim: bool,
}

/// Resolves value and block closer hits without consuming overlap.
pub(super) fn pick_tag_hit(
    val_hit: Option<(usize, usize)>,
    blk_hit: Option<(usize, usize)>,
    safe_end: usize,
    val_safe: usize,
    eof: bool,
) -> Option<TagHit> {
    if let Some((at, len)) = val_hit {
        let end = at + len;
        if blk_hit.is_none_or(|(b, _)| end <= b) && (eof || blk_hit.is_some() || end <= safe_end) {
            return Some(TagHit {
                at,
                drain: end,
                done: false,
                trim: true,
            });
        }
    }
    let (b_at, b_len) = blk_hit?;
    if !eof && val_hit.is_none() && val_safe <= b_at {
        return None;
    }
    let (at, trim) = match val_hit {
        Some((v_at, _)) if v_at <= b_at => (v_at, true),
        _ => (b_at, false),
    };
    Some(TagHit {
        at,
        drain: b_at + b_len,
        done: true,
        trim,
    })
}

/// Caps safe emission before any held closer match.
pub(super) fn cap_tag_emit(
    buf: &str,
    emit: usize,
    val_hit: Option<(usize, usize)>,
    blk_hit: Option<(usize, usize)>,
    trim_nl: bool,
) -> usize {
    let mut out = emit;
    for (mut cap, _) in [val_hit, blk_hit].into_iter().flatten() {
        if trim_nl && cap > 0 && buf.as_bytes()[cap - 1] == b'\n' {
            cap -= 1;
        }
        out = out.min(cap);
    }
    out
}

/// Finds the earliest match among literal and lookahead closers.
pub(super) fn find_closers(text: &str, closers: &[Closer]) -> Option<(usize, usize)> {
    find_closers_for(text, closers, true)
}

/// Finds a settled literal or lookahead match for streaming/EOF.
pub(super) fn find_closers_for(
    text: &str,
    closers: &[Closer],
    eof: bool,
) -> Option<(usize, usize)> {
    find_settled(
        text,
        closers,
        eof,
        |c| c.needle.as_str(),
        Closer::consumed_len,
    )
}

/// Finds a settled literal match for streaming or EOF.
pub(super) fn find_literals_for(
    text: &str,
    literals: &[String],
    eof: bool,
) -> Option<(usize, usize)> {
    find_settled(text, literals, eof, String::as_str, String::len)
}

fn find_settled<T>(
    text: &str,
    items: &[T],
    eof: bool,
    needle: impl Fn(&T) -> &str,
    len: impl Fn(&T) -> usize,
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize, usize)> = None;
    for (idx, item) in items.iter().enumerate() {
        if let Some(at) = text.find(needle(item))
            && best.is_none_or(|(b_at, _, _)| at < b_at)
        {
            best = Some((at, len(item), idx));
        }
    }
    let (best_at, best_len, best_idx) = best?;
    if !eof {
        for (idx, item) in items.iter().enumerate() {
            let hi = if idx < best_idx {
                best_at
            } else if best_at > 0 {
                best_at - 1
            } else {
                continue;
            };
            if pending_at(text, needle(item), hi) {
                return None;
            }
        }
    }
    Some((best_at, best_len))
}

/// Incremental multi-closer scanner avoiding rescans of absent needles.
pub(super) struct CloserCursor<'a> {
    closers: &'a [Closer],
    text: &'a str,
    eof: bool,
    next: Vec<Option<usize>>,
}

impl<'a> CloserCursor<'a> {
    pub(super) fn new(closers: &'a [Closer], text: &'a str, eof: bool) -> Self {
        let next = closers
            .iter()
            .map(|c| text.find(c.needle.as_str()))
            .collect();
        Self {
            closers,
            text,
            eof,
            next,
        }
    }

    pub(super) fn next_from(&mut self, pos: usize) -> Option<(usize, usize)> {
        for (i, c) in self.closers.iter().enumerate() {
            if self.next[i].is_some_and(|a| a < pos) {
                self.next[i] = self.text[pos..].find(c.needle.as_str()).map(|r| pos + r);
            }
        }
        let mut best: Option<(usize, usize, usize)> = None;
        for (idx, c) in self.closers.iter().enumerate() {
            if let Some(at) = self.next[idx]
                && best.is_none_or(|(b_at, _, _)| at < b_at)
            {
                best = Some((at, c.consumed_len(), idx));
            }
        }
        let (best_at, best_len, best_idx) = best?;
        if !self.eof {
            for (idx, c) in self.closers.iter().enumerate() {
                let hi = if idx < best_idx {
                    best_at
                } else if best_at > 0 {
                    best_at - 1
                } else {
                    continue;
                };
                if pending_at(self.text, c.needle.as_str(), hi) {
                    return None;
                }
            }
        }
        Some((best_at, best_len))
    }
}

fn pending_at(text: &str, needle: &str, hi: usize) -> bool {
    let max_len = needle.len().saturating_sub(1);
    if max_len == 0 {
        return false;
    }
    let lo = text.len().saturating_sub(max_len);
    if lo > hi {
        return false;
    }
    for p in lo..=hi {
        if text.is_char_boundary(p) && needle.starts_with(&text[p..]) {
            return true;
        }
    }
    false
}

/// Longest suffix of `buf` that prefixes any trigger.
pub(super) fn tail_hold(buf: &str, needles: &[&str]) -> usize {
    let mut hold = 0;
    for needle in needles {
        let limit = buf.len().min(needle.len().saturating_sub(1));
        for len in (1..=limit).rev() {
            let start = buf.len() - len;
            if buf.is_char_boundary(start) && needle.starts_with(&buf[start..]) {
                hold = hold.max(len);
                break;
            }
        }
    }
    hold
}

pub(super) fn safe_value_emit(
    buf: &str,
    val_closes: &[&str],
    block_close: &Closers,
    trim_nl: bool,
) -> usize {
    let keep = tail_hold(buf, val_closes).max(block_close.tail_hold(buf));
    let mut emit = buf.len() - keep;
    if trim_nl && emit > 0 && buf.as_bytes()[emit - 1] == b'\n' {
        emit -= 1;
    }
    emit
}
