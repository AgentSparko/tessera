//! Drama-3 prompt construction, validation, text chunking, and turn history.

use std::collections::VecDeque;
use tessera_tasks::api::Tokens;

pub(crate) const CODEBOOK_SIZE: i32 = 4096;
pub(crate) const MAX_SPEAKER_ID: u32 = 15;
pub(crate) const CHUNK_BYTES: usize = 300;
pub(crate) const CHUNK_MAX_SPEAKERS: usize = 3;
pub(crate) const CHUNK_MAX_FRAMES: usize = 600;
pub(crate) const HISTORY_RECENT: usize = 1;

pub(crate) const TTS_INSTRUCTION: &str = "convert the provided text to speech";
pub(crate) const REF_INSTRUCTION: &str =
    "convert the provided text to speech reference to the following:";
pub(crate) const MESSAGE_END: &str = "<|im_end|>\n";
pub(crate) const GENERATION_START: &str = "<|im_start|>assistant\n<|voice|>";

/// Structural markers reserved for the prompt builder.
pub(crate) const STRUCTURAL_TOKENS: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<|voice|>",
    "<|text|>",
    "<|interleave|>",
    "<|semantic:",
];

/// Unicode White_Space property, excluding ASCII U+001C..=U+001F.
#[inline]
pub(crate) fn is_uws(c: char) -> bool {
    matches!(
        c as u32,
        0x09..=0x0D
            | 0x20
            | 0x85
            | 0xA0
            | 0x1680
            | 0x2000..=0x200A
            | 0x2028
            | 0x2029
            | 0x202F
            | 0x205F
            | 0x3000
    )
}

#[inline]
pub(crate) fn strip_uws(s: &str) -> &str {
    s.trim_matches(is_uws)
}

#[inline]
pub(crate) fn lstrip_uws(s: &str) -> &str {
    s.trim_start_matches(is_uws)
}

/// Matches `<|speaker:N|>` at the start of `s`.
pub(crate) fn speaker_tag(s: &str) -> Option<(&str, usize)> {
    let rest = s.strip_prefix("<|speaker:")?;
    let digits = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digits == 0 || !rest[digits..].starts_with("|>") {
        return None;
    }
    Some((&rest[..digits], "<|speaker:".len() + digits + "|>".len()))
}

/// Checks text is non-empty with valid speaker tags only.
pub(crate) fn validate_text(text: &str, location: &str) -> Result<(), String> {
    if strip_uws(text).is_empty() {
        return Err(format!("{location}: text must not be empty"));
    }
    for &tok in STRUCTURAL_TOKENS {
        if text.contains(tok) {
            return Err(format!("{location}: omit reserved token {tok}"));
        }
    }
    let mut search = 0usize;
    while let Some(rel) = text[search..].find("<|speaker") {
        let pos = search + rel;
        let ok = match speaker_tag(&text[pos..]) {
            Some((digits, _)) => {
                let canonical = digits == "0" || !digits.starts_with('0');
                canonical && digits.parse::<u32>().is_ok_and(|n| n <= MAX_SPEAKER_ID)
            }
            None => false,
        };
        if !ok {
            return Err(format!(
                "{location}: speaker tags must be <|speaker:0|> to <|speaker:{MAX_SPEAKER_ID}|>; got {text:?}"
            ));
        }
        search = pos + "<|speaker".len();
    }
    Ok(())
}

/// Prefixes `<|speaker:0|> ` unless a speaker tag leads `text`.
pub(crate) fn with_speaker(text: &str) -> String {
    if speaker_tag(lstrip_uws(text)).is_none() {
        format!("<|speaker:0|> {text}")
    } else {
        text.to_string()
    }
}

#[inline]
fn sentence_end(c: char) -> bool {
    matches!(
        c,
        '.' | '!' | '?' | ';' | '。' | '！' | '？' | '；' | '…' | '\n'
    )
}

#[inline]
fn clause_mark(c: char) -> bool {
    matches!(c, ',' | ':' | '，' | '：' | '、')
}

#[inline]
fn space_mark(c: char) -> bool {
    c == ' '
}

#[inline]
fn word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Matches a protected markup or bracket span at index 0.
fn protected_span(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    if let Some(rest) = s.strip_prefix("<|") {
        for (i, c) in rest.char_indices() {
            if c == '|' {
                return rest[i..].starts_with("|>").then_some(2 + i + 2);
            }
            if c == '>' {
                return None;
            }
        }
        return None;
    }
    if bytes[0] == b'<' && bytes.len() >= 2 && bytes[1].is_ascii_alphabetic() {
        let mut ends = vec![2usize];
        for (rel, c) in s[2..].char_indices() {
            if word_char(c) || c == '-' {
                ends.push(2 + rel + c.len_utf8());
            } else {
                break;
            }
        }
        for &end in ends.iter().rev() {
            let tag = &s[1..end];
            let prev_w = tag.chars().next_back().is_some_and(word_char);
            let next_w = s[end..].chars().next().is_some_and(word_char);
            if prev_w == next_w {
                continue;
            }
            let Some(gt) = s[end..].find('>') else {
                continue;
            };
            let body = end + gt + 1;
            let close = format!("</{tag}>");
            if let Some(rel) = s[body..].find(&close) {
                return Some(body + rel + close.len());
            }
        }
        return None;
    }
    if bytes[0] == b'[' {
        for (i, c) in s[1..].char_indices() {
            if c == '[' {
                return None;
            }
            if c == ']' {
                return Some(i + 2);
            }
        }
        return None;
    }
    None
}

fn protected_pieces(text: &str) -> Vec<(String, bool)> {
    let mut pieces = Vec::new();
    let mut last = 0usize;
    let mut pos = 0usize;
    while pos < text.len() {
        if let Some(len) = protected_span(&text[pos..]) {
            if pos > last {
                pieces.push((text[last..pos].to_string(), false));
            }
            pieces.push((text[pos..pos + len].to_string(), true));
            pos += len;
            last = pos;
        } else {
            pos += text[pos..].chars().next().map_or(1, char::len_utf8);
        }
    }
    if last < text.len() {
        pieces.push((text[last..].to_string(), false));
    }
    pieces
}

fn breaks_at(chars: &[char], idx: usize, pred: fn(char) -> bool) -> bool {
    let c = chars[idx];
    if !pred(c) {
        return false;
    }
    !(c == '.'
        && idx > 0
        && idx + 1 < chars.len()
        && chars[idx - 1].is_numeric()
        && chars[idx + 1].is_numeric())
}

fn break_marks(
    pieces: Vec<(String, bool)>,
    limit: usize,
    pred: fn(char) -> bool,
) -> Vec<(String, bool)> {
    let mut out = Vec::with_capacity(pieces.len());
    for (text, protected) in pieces {
        if protected || text.len() <= limit {
            out.push((text, protected));
            continue;
        }
        let chars: Vec<char> = text.chars().collect();
        let mut offsets: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        offsets.push(text.len());
        let mut start = 0usize;
        for i in 0..chars.len() {
            if breaks_at(&chars, i, pred) {
                out.push((text[offsets[start]..offsets[i + 1]].to_string(), false));
                start = i + 1;
            }
        }
        if start < chars.len() {
            out.push((text[offsets[start]..].to_string(), false));
        }
    }
    out
}

fn break_length(pieces: Vec<(String, bool)>, limit: usize) -> Vec<(String, bool)> {
    let mut out = Vec::with_capacity(pieces.len());
    for (text, protected) in pieces {
        if protected || text.len() <= limit {
            out.push((text, protected));
            continue;
        }
        let mut cur = String::new();
        for ch in text.chars() {
            if !cur.is_empty() && cur.len() + ch.len_utf8() > limit {
                out.push((std::mem::take(&mut cur), false));
            }
            cur.push(ch);
        }
        out.push((cur, false));
    }
    out
}

/// Splits text into byte-bounded chunks preserving protected spans.
pub(crate) fn split_length(text: &str, limit: usize) -> Vec<String> {
    if strip_uws(text).is_empty() {
        return Vec::new();
    }
    if text.len() <= limit {
        return vec![text.to_string()];
    }
    let pieces = break_marks(protected_pieces(text), 0, sentence_end);
    let pieces = break_marks(pieces, limit, clause_mark);
    let pieces = break_marks(pieces, limit, space_mark);
    let pieces = break_length(pieces, limit);

    let mut raw = Vec::new();
    let mut cur = String::new();
    for (piece, _) in pieces {
        if !cur.is_empty() && cur.len() + piece.len() > limit {
            raw.push(std::mem::take(&mut cur));
        }
        cur.push_str(&piece);
    }
    raw.push(cur);

    let mut out = Vec::with_capacity(raw.len());
    for chunk in raw {
        let trimmed = strip_uws(&chunk);
        if !trimmed.is_empty() {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn speaker_tags(text: &str) -> Vec<(usize, usize, &str)> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find("<|speaker:") {
        let start = pos + rel;
        if let Some((digits, len)) = speaker_tag(&text[start..]) {
            out.push((start, start + len, digits));
            pos = start + len;
        } else {
            pos = start + "<|speaker:".len();
        }
    }
    out
}

/// Splits text into `(speaker_id, body)` segments.
pub(crate) fn speaker_segments(text: &str) -> Vec<(String, String)> {
    let tags = speaker_tags(text);
    let mut out = Vec::new();
    let first_end = tags.first().map_or(text.len(), |t| t.0);
    if !strip_uws(&text[..first_end]).is_empty() {
        out.push(("0".to_string(), text[..first_end].to_string()));
    }
    for (idx, &(_, end, digits)) in tags.iter().enumerate() {
        let body_end = tags.get(idx + 1).map_or(text.len(), |t| t.0);
        let body = &text[end..body_end];
        if !strip_uws(body).is_empty() {
            out.push((digits.to_string(), body.to_string()));
        }
    }
    out
}

/// Splits input text into ordered Drama-3 generation chunks.
pub(crate) fn split_text(text: &str, max_bytes: usize, max_speakers: usize) -> Vec<String> {
    if speaker_tags(text).is_empty() {
        return split_length(text, max_bytes);
    }
    let mut segments = Vec::new();
    for (speaker, body) in speaker_segments(text) {
        for piece in split_length(&body, max_bytes) {
            segments.push((speaker.clone(), format!("<|speaker:{speaker}|> {piece}")));
        }
    }

    let mut chunks = Vec::new();
    let mut batch: Vec<String> = Vec::new();
    let mut speakers: Vec<String> = Vec::new();
    let mut size = 0usize;
    for (speaker, seg) in segments {
        let mut is_new = !speakers.contains(&speaker);
        let too_many = is_new && speakers.len() >= max_speakers;
        let too_long = !batch.is_empty() && size + seg.len() > max_bytes;
        if too_many || too_long {
            chunks.push(batch.join("\n"));
            batch.clear();
            speakers.clear();
            size = 0;
            is_new = true;
        }
        size += seg.len();
        batch.push(seg);
        if is_new {
            speakers.push(speaker);
        }
    }
    if !batch.is_empty() {
        chunks.push(batch.join("\n"));
    }
    chunks
}

/// One previous chunk turn with frame-major codes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct HistoryTurn {
    pub text: String,
    pub codes: Vec<i32>,
}

/// Pinned first turn plus recent generated turns for continuity.
#[derive(Clone, Debug)]
pub(crate) struct Drama3History {
    pinned: Option<HistoryTurn>,
    recent: VecDeque<HistoryTurn>,
    max_recent: usize,
}

impl Drama3History {
    pub fn new(recent_turns: usize) -> Self {
        Self {
            pinned: None,
            recent: VecDeque::with_capacity(recent_turns),
            max_recent: recent_turns,
        }
    }

    pub fn push(&mut self, text: String, codes: Vec<i32>) {
        let turn = HistoryTurn { text, codes };
        if self.pinned.is_none() {
            self.pinned = Some(turn);
        } else if self.max_recent > 0 {
            if self.recent.len() == self.max_recent {
                self.recent.pop_front();
            }
            self.recent.push_back(turn);
        }
    }

    /// History candidates longest first, ending with empty.
    pub fn candidates(&self) -> Vec<Vec<HistoryTurn>> {
        let pinned: Vec<HistoryTurn> = self.pinned.iter().cloned().collect();
        let recent: Vec<HistoryTurn> = self.recent.iter().cloned().collect();
        let mut out = Vec::with_capacity(recent.len() + 2);
        for start in 0..=recent.len() {
            let mut cand = pinned.clone();
            cand.extend_from_slice(&recent[start..]);
            out.push(cand);
        }
        if !pinned.is_empty() {
            out.push(Vec::new());
        }
        out
    }
}

/// Reference voice transcript and frame-major codebook ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ReferenceItem {
    pub text: String,
    pub codes: Vec<i32>,
}

/// Ordered text or audio segment inside a Drama-3 prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PromptSegment {
    Text(String),
    Audio(Vec<i32>),
}

/// Checks frame-major codes have valid length and value range.
pub(crate) fn check_codes(
    codes: &[i32],
    codebooks: usize,
    location: &str,
) -> Result<usize, String> {
    if codebooks == 0 || codes.is_empty() || !codes.len().is_multiple_of(codebooks) {
        return Err(format!(
            "{location}: codes must be non-empty multiples of {codebooks}; got {}",
            codes.len()
        ));
    }
    for &c in codes {
        if !(0..CODEBOOK_SIZE).contains(&c) {
            return Err(format!(
                "{location}: codes must be in [0, {CODEBOOK_SIZE}); got {c}"
            ));
        }
    }
    Ok(codes.len() / codebooks)
}

/// Builds ordered text and audio prompt segments before tokenization.
pub(crate) fn build_segments(
    text: &str,
    refs: &[ReferenceItem],
    history: &[HistoryTurn],
    codebooks: usize,
) -> Result<Vec<PromptSegment>, String> {
    validate_text(text, "text")?;
    let mut segs = Vec::with_capacity(6 + refs.len() * 2 + history.len() * 6);
    segs.push(PromptSegment::Text("<|im_start|>system\n".into()));
    let instr = if refs.is_empty() {
        TTS_INSTRUCTION
    } else {
        REF_INSTRUCTION
    };
    segs.push(PromptSegment::Text(instr.into()));

    for (i, r) in refs.iter().enumerate() {
        let index = i + 1;
        let loc = format!("reference {index}");
        validate_text(&r.text, &loc)?;
        check_codes(&r.codes, codebooks, &loc)?;
        let tagged = with_speaker(&r.text);
        let body = lstrip_uws(&tagged);
        let lead = &tagged[..tagged.len() - body.len()];
        let (_, tag_end) =
            speaker_tag(body).ok_or_else(|| format!("{loc}: missing speaker tag"))?;
        let fixed = format!("{}{}{}", &body[..tag_end], lead, &body[tag_end..]);
        segs.push(PromptSegment::Text(format!(
            "\n\n[Reference {index}]\nText: {fixed}\nSpeech: "
        )));
        segs.push(PromptSegment::Audio(r.codes.clone()));
    }
    segs.push(PromptSegment::Text(MESSAGE_END.into()));

    for (i, h) in history.iter().enumerate() {
        let index = i + 1;
        let loc = format!("history {index}");
        validate_text(&h.text, &loc)?;
        check_codes(&h.codes, codebooks, &loc)?;
        turn_segments(&h.text, &mut segs);
        segs.push(PromptSegment::Audio(h.codes.clone()));
        segs.push(PromptSegment::Text(MESSAGE_END.into()));
    }

    turn_segments(text, &mut segs);
    Ok(segs)
}

/// Pushes a user turn up to the audio start.
fn turn_segments(text: &str, segs: &mut Vec<PromptSegment>) {
    segs.push(PromptSegment::Text("<|im_start|>user\n".into()));
    segs.push(PromptSegment::Text(with_speaker(text)));
    segs.push(PromptSegment::Text(MESSAGE_END.into()));
    segs.push(PromptSegment::Text(GENERATION_START.into()));
}

/// Builds segments that follow audio of an earlier turn.
pub(crate) fn build_suffix_segments(text: &str) -> Result<Vec<PromptSegment>, String> {
    validate_text(text, "text")?;
    let mut segs = vec![PromptSegment::Text(MESSAGE_END.into())];
    turn_segments(text, &mut segs);
    Ok(segs)
}

/// Flattens prompt segments into `[T, 1 + codebooks]` rows.
pub(crate) fn build_rows_with<F>(
    text: &str,
    refs: &[ReferenceItem],
    history: &[HistoryTurn],
    codebooks: usize,
    semantic_start: i32,
    max_rows: usize,
    encode: F,
) -> Result<(Vec<i32>, usize), String>
where
    F: FnMut(&str) -> Result<Vec<u32>, String>,
{
    let segs = build_segments(text, refs, history, codebooks)?;
    rows_from_segments(segs, codebooks, semantic_start, max_rows, encode)
}

/// Rows that extend a slot after earlier audio.
pub(crate) fn build_suffix_rows(
    text: &str,
    tokens: &dyn Tokens,
    codebooks: usize,
    semantic_start: i32,
    max_rows: usize,
) -> Result<(Vec<i32>, usize), String> {
    rows_from_segments(
        build_suffix_segments(text)?,
        codebooks,
        semantic_start,
        max_rows,
        |seg| tokens.encode(seg).map_err(|e| format!("tokenize: {e}")),
    )
}

fn rows_from_segments<F>(
    segs: Vec<PromptSegment>,
    codebooks: usize,
    semantic_start: i32,
    max_rows: usize,
    mut encode: F,
) -> Result<(Vec<i32>, usize), String>
where
    F: FnMut(&str) -> Result<Vec<u32>, String>,
{
    let width = 1 + codebooks;
    let mut rows = Vec::new();
    let mut count = 0usize;
    for seg in segs {
        match seg {
            PromptSegment::Text(s) => {
                let ids = encode(&s)?;
                rows.reserve(ids.len() * width);
                for id in ids {
                    rows.push(id as i32);
                    rows.resize(rows.len() + codebooks, 0);
                    count += 1;
                }
            }
            PromptSegment::Audio(codes) => {
                let frames = codes.len() / codebooks;
                rows.reserve(frames * width);
                for frame in codes.chunks_exact(codebooks) {
                    rows.push(frame[0] + semantic_start);
                    rows.extend_from_slice(frame);
                    count += 1;
                }
            }
        }
    }
    if count > max_rows {
        return Err(format!("prompt has {count} rows; at most {max_rows}"));
    }
    Ok((rows, count))
}

/// Builds prompt rows through a model's `Tokens` implementation.
pub(crate) fn build_rows(
    text: &str,
    tokens: &dyn Tokens,
    refs: &[ReferenceItem],
    history: &[HistoryTurn],
    codebooks: usize,
    semantic_start: i32,
    max_rows: usize,
) -> Result<(Vec<i32>, usize), String> {
    build_rows_with(
        text,
        refs,
        history,
        codebooks,
        semantic_start,
        max_rows,
        |seg| tokens.encode(seg).map_err(|e| format!("tokenize: {e}")),
    )
}
