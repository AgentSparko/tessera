//! Logit programs over answer, thinking and tool-call scopes.

use crate::api::{Params, Refused, ToolChoice};
use tessera_chat::{Markers, ResponseParser};
use tessera_engine::{
    Allowed, Guide, Move, Penalties, Program, Scoped, Term, ThinkLimit, ThinkPhase, TokenSeq,
};
use tessera_tokenize::hf::Hf;

const ANSWER: u8 = 0;
const THINKING: u8 = 1;
/// Neutral: tool calls repeat names, quotes and braces by design.
const TOOL: u8 = 2;
/// Longer markers are plain text, spelled differently after a space.
const LONGEST: usize = 4;

/// Tokens, a share of `max_tokens`, or the smaller.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Limit {
    Tokens(u32),
    Share(f32),
    Least(u32, f32),
}

impl Limit {
    /// `16384`, `0.5x` or `16384|0.5x`.
    pub fn parse(s: &str) -> Result<Self, String> {
        let want =
            || format!("{s:?}: want a token count, a share like 0.5x, or both like 16384|0.5x");
        let tokens = |t: &str| t.trim().parse::<u32>().map_err(|_| want());
        let share = |t: &str| match t.trim().strip_suffix('x').map(str::parse::<f32>) {
            Some(Ok(f)) if (0.0..=1.0).contains(&f) => Ok(f),
            Some(Ok(_)) => Err(format!("{s:?}: want a share from 0x to 1x")),
            _ => Err(want()),
        };
        match s.split_once('|') {
            // A count of 0 would always win over the share.
            Some((n, _)) if tokens(n)? == 0 => Err(format!("{s:?}: a pair needs a count above 0")),
            Some((n, f)) => Ok(Limit::Least(tokens(n)?, share(f)?)),
            None if s.trim().ends_with('x') => Ok(Limit::Share(share(s)?)),
            None => Ok(Limit::Tokens(tokens(s)?)),
        }
    }

    /// The limit in tokens, given `max_tokens`.
    pub fn tokens(self, max_tokens: usize) -> u32 {
        let part = |f: f32| (f * max_tokens as f32).round() as u32;
        match self {
            Limit::Tokens(n) => n,
            Limit::Share(f) => part(f),
            Limit::Least(n, f) => n.min(part(f)),
        }
    }
}

/// Raises the think-end logit as thinking runs past `start`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Boost {
    pub start: Limit,
    /// Logits per thousand tokens past `start`.
    pub per1k: f32,
    /// The highest raise.
    pub max: f32,
}

impl Boost {
    /// `start=S,per1k=P,max=M`. None when `per1k` or `max` is 0.
    pub fn parse(s: &str) -> Result<Option<Self>, String> {
        let (mut start, mut per1k, mut max) = (None, None, None);
        for part in s.split(',') {
            let (key, value) = part
                .split_once('=')
                .ok_or_else(|| format!("{part:?}: want key=value"))?;
            let (key, value) = (key.trim(), value.trim());
            let num = |hi: f32| match value.parse::<f32>() {
                Ok(v) if v.is_finite() && (0.0..=hi).contains(&v) => Ok(v),
                _ => Err(format!("{key}={value:?}: want a number from 0 to {hi}")),
            };
            let slot = match key {
                "start" => {
                    let limit = Limit::parse(value).map_err(|e| format!("start={e}"))?;
                    start.replace(limit).is_some()
                }
                "per1k" => per1k.replace(num(f32::MAX)?).is_some(),
                "max" => max.replace(num(100.0)?).is_some(),
                _ => return Err(format!("{key:?}: want start, per1k or max")),
            };
            if slot {
                return Err(format!("{key} is given twice"));
            }
        }
        let (per1k, max) = (per1k.unwrap_or(0.0), max.unwrap_or(0.0));
        Ok((per1k > 0.0 && max > 0.0).then_some(Boost {
            start: start.unwrap_or(Limit::Tokens(0)),
            per1k,
            max,
        }))
    }
}

/// Changes inside a think block, beyond the answer's penalties.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Thinking {
    /// Added to the presence penalty.
    pub presence: f32,
    /// Added to the frequency penalty.
    pub frequency: f32,
    pub boost: Option<Boost>,
}

impl Thinking {
    /// The request key of the first value that changes anything.
    pub fn key(&self) -> Option<&'static str> {
        let keys = [
            (self.presence != 0.0, "thinking_presence_penalty"),
            (self.frequency != 0.0, "thinking_frequency_penalty"),
            (self.boost.is_some(), "think_end_boost"),
        ];
        keys.into_iter().find(|k| k.0).map(|k| k.1)
    }
}

/// Penalty by run length: `mult:base:min:cap`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Curve {
    pub mult: f32,
    pub base: f32,
    pub min: u32,
    pub cap: f32,
}

/// Sequence penalties in the answer and thinking scopes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sequence {
    pub answer: Option<Curve>,
    pub thinking: Option<Curve>,
}

impl Sequence {
    /// `thinking=M:B:N:C,answer=M:B:N:C`. A scope with 0 `mult` or `cap` is off.
    pub fn parse(s: &str) -> Result<Self, String> {
        let mut out = Sequence::default();
        let mut given = [false; 2];
        for part in s.split(',') {
            let (key, value) = part
                .split_once('=')
                .ok_or_else(|| format!("{part:?}: want scope=mult:base:min:cap"))?;
            let (slot, done) = match key.trim() {
                "answer" => (&mut out.answer, &mut given[0]),
                "thinking" => (&mut out.thinking, &mut given[1]),
                "guard" => return Err("this build has no tool-repeat guard".into()),
                key => return Err(format!("{key:?}: want answer or thinking")),
            };
            if std::mem::replace(done, true) {
                return Err(format!("{} is given twice", key.trim()));
            }
            *slot = Curve::parse(value.trim()).map_err(|e| format!("{}={e}", key.trim()))?;
        }
        Ok(out)
    }

    /// The request key, if any scope is on.
    pub fn key(&self) -> Option<&'static str> {
        let on = self.answer.is_some() || self.thinking.is_some();
        on.then_some("sequence_penalty")
    }
}

impl Curve {
    /// `mult:base:min:cap`. None when `mult` or `cap` is 0.
    fn parse(s: &str) -> Result<Option<Self>, String> {
        let want = || {
            format!("{s:?}: want mult:base:min:cap, mult 0-100, base 1-10, min 1-4096, cap 0-100")
        };
        let mut parts = s.split(':').map(str::trim);
        let (Some(mult), Some(base), Some(min), Some(cap), None) = (
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
            parts.next(),
        ) else {
            return Err(want());
        };
        let num = |v: &str, lo: f32, hi: f32| match v.parse::<f32>() {
            Ok(v) if (lo..=hi).contains(&v) => Ok(v),
            _ => Err(want()),
        };
        let min = match min.parse::<u32>() {
            Ok(n) if (1..=4096).contains(&n) => n,
            _ => return Err(want()),
        };
        let curve = Curve {
            mult: num(mult, 0.0, 100.0)?,
            base: num(base, 1.0, 10.0)?,
            min,
            cap: num(cap, 0.0, 100.0)?,
        };
        Ok((curve.mult > 0.0 && curve.cap > 0.0).then_some(curve))
    }
}

/// The ids of markers short enough to match.
type Marks = Markers<Option<Vec<u32>>>;

/// Each marker's shortest candidate of 1 to `LONGEST` ids.
fn marks(parser: &ResponseParser, tokenizer: &Hf) -> Marks {
    let short = |candidates: Vec<&str>| {
        let mut best: Option<Vec<u32>> = None;
        for text in candidates {
            let Ok(ids) = tokenizer.encode(text.trim()) else {
                continue;
            };
            let fits = (1..=LONGEST).contains(&ids.len());
            if fits && best.as_ref().is_none_or(|b| ids.len() < b.len()) {
                best = Some(ids);
            }
        }
        best
    };
    let m = parser.markers();
    Markers {
        think_open: short(m.think_open),
        think_close: short(m.think_close),
        call_open: short(m.call_open),
        call_close: short(m.call_close),
    }
}

/// Think markers up to four tokens each, if both exist.
pub(crate) fn think_markers(
    parser: Option<&ResponseParser>,
    tokenizer: &Hf,
) -> Option<(TokenSeq, TokenSeq)> {
    let seq = |ids: Option<Vec<u32>>| TokenSeq::from_slice(ids.as_deref()?);
    let m = marks(parser?, tokenizer);
    Some((seq(m.think_open)?, seq(m.think_close)?))
}

/// Refuses `field`: the think markers are too long.
pub(crate) fn no_markers(field: &'static str) -> Refused {
    let why = format!("{field} needs think markers of {LONGEST} tokens or fewer");
    Refused(why, field)
}

/// The engine's limit for `params.thinking_budget`, if set.
pub(crate) fn think_limit(
    parser: Option<&ResponseParser>,
    tokenizer: &Hf,
    params: &Params,
) -> Result<Option<ThinkLimit>, Refused> {
    let Some(budget) = params.thinking_budget else {
        return Ok(None);
    };
    let markers = think_markers(parser, tokenizer);
    let (open, close) = markers.ok_or_else(|| no_markers("thinking_budget"))?;
    let inside = params.starts_thinking;
    Ok(Some(ThinkLimit {
        open,
        close,
        budget,
        inside,
    }))
}

/// The engine's phase tracker for `params.sampling.think_temperature`, if set.
pub(crate) fn think_phase(
    parser: Option<&ResponseParser>,
    tokenizer: &Hf,
    params: &Params,
) -> Result<Option<ThinkPhase>, Refused> {
    if params.sampling.think_temperature.is_none() {
        return Ok(None);
    }
    let markers = think_markers(parser, tokenizer);
    let (open, close) = markers.ok_or_else(|| no_markers("think_temperature"))?;
    let inside = params.starts_thinking;
    Ok(Some(ThinkPhase {
        open,
        close,
        inside,
    }))
}

/// The scoped guide for an answer to `prompt`.
pub fn guide(
    parser: Option<&ResponseParser>,
    tokenizer: &Hf,
    params: &Params,
    prompt: &[u32],
) -> Result<Box<dyn Guide>, Refused> {
    let marks = parser.map_or_else(Marks::default, |p| marks(p, tokenizer));
    let thinking = params.thinking.key();
    let thinking = thinking.or(params.sequence.thinking.and(params.sequence.key()));
    if let Some(key) = thinking
        && marks.think_close.is_none()
    {
        let why =
            format!("{key} needs a model whose think-end marker is {LONGEST} tokens or fewer");
        return Err(Refused(why, key));
    }
    let start = match params.starts_thinking && marks.think_close.is_some() {
        true => THINKING,
        false => ANSWER,
    };
    let mut program = program(params.penalties, params.thinking, marks, params.max_tokens);
    if params.sequence.key().is_some() {
        program.terms.push(sequence(params.sequence));
    }
    Ok(Box::new(Scoped::new(program, prompt, start)))
}

/// The sequence term. The tool-call scope is always off.
fn sequence(s: Sequence) -> Term {
    let off = Curve {
        mult: 0.0,
        base: 1.0,
        min: 1,
        cap: 0.0,
    };
    let rows = [s.answer, s.thinking].map(|c| c.unwrap_or(off));
    let rows = [rows[0], rows[1], off];
    Term::Sequence {
        mult: rows.iter().map(|c| c.mult).collect(),
        base: rows.iter().map(|c| c.base).collect(),
        min: rows.iter().map(|c| c.min).collect(),
        cap: rows.iter().map(|c| c.cap).collect(),
    }
}

/// The program for one answer of up to `max_tokens`.
fn program(penalties: Penalties, thinking: Thinking, marks: Marks, max_tokens: usize) -> Program {
    let boost_id = marks
        .think_close
        .as_deref()
        .and_then(|v| v.first().copied());
    let mut moves = Vec::with_capacity(4);
    let mut step = |from, ids: Option<Vec<u32>>, to| {
        if let Some(ids) = ids {
            moves.push(Move { from, ids, to });
        }
    };
    step(THINKING, marks.think_close, ANSWER);
    step(ANSWER, marks.think_open, THINKING);
    step(ANSWER, marks.call_open, TOOL);
    step(TOOL, marks.call_close, ANSWER);
    let p = penalties;
    let mut terms = Vec::with_capacity(4);
    terms.push(Term::Count {
        presence: vec![p.presence, p.presence + thinking.presence, 0.0],
        frequency: vec![p.frequency, p.frequency + thinking.frequency, 0.0],
    });
    terms.push(Term::Repeat {
        repetition: vec![p.repetition, p.repetition, 1.0],
    });
    // A longer think end raises only its first id.
    if let (Some(b), Some(id)) = (thinking.boost, boost_id) {
        terms.push(Term::Ramp {
            id,
            scope: THINKING,
            start: b.start.tokens(max_tokens),
            slope: b.per1k / 1000.0,
            max: b.max,
        });
    }
    Program { moves, terms }
}

#[derive(Clone)]
struct Close {
    last: u32,
    prefix: Vec<u32>,
}

#[derive(Clone)]
struct ToolGuide {
    closes: Vec<Close>,
    recent: Vec<u32>,
    head: usize,
    prefix: Vec<u32>,
    pos: usize,
    forcing: bool,
}

impl ToolGuide {
    /// Whether `token` finishes any close sequence in the ring.
    fn closes_at(&self, token: u32) -> bool {
        self.closes.iter().any(|c| {
            if c.last != token || c.prefix.len() > self.head {
                return false;
            }
            let mask = self.recent.len().saturating_sub(1);
            c.prefix
                .iter()
                .rev()
                .enumerate()
                .all(|(i, &want)| self.recent[(self.head - 1 - i) & mask] == want)
        })
    }
}

impl Guide for ToolGuide {
    fn allowed(&mut self) -> Result<Allowed, Box<dyn std::error::Error + Send + Sync>> {
        if self.forcing && self.pos < self.prefix.len() {
            Ok(Allowed::One(self.prefix[self.pos]))
        } else {
            Ok(Allowed::Any)
        }
    }

    fn accept(&mut self, token: u32) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        if !self.forcing {
            if self.closes_at(token) {
                self.forcing = true;
            } else if let Some(mask) = self.recent.len().checked_sub(1) {
                self.recent[self.head & mask] = token;
                self.head += 1;
            }
        } else if self.pos < self.prefix.len() {
            self.pos += 1;
        }
        Ok(())
    }

    fn fork(&self) -> Option<Box<dyn Guide>> {
        Some(Box::new(self.clone()))
    }
}

/// Builds a guide that forces a tool-call prefix for `params.tool_choice`.
pub(crate) fn tool_guide(
    parser: Option<&ResponseParser>,
    tokenizer: &Hf,
    params: &Params,
) -> Result<Option<Box<dyn Guide>>, Refused> {
    let name = match &params.tool_choice {
        ToolChoice::Auto => return Ok(None),
        ToolChoice::Required => None,
        ToolChoice::Function(name) => Some(name.as_str()),
    };
    let parser = parser.ok_or_else(|| {
        Refused(
            "this model does not support tool calling".into(),
            "tool_choice",
        )
    })?;
    let text = parser
        .call_prefix_for(name, params.starts_thinking, params.starts_content)
        .ok_or_else(|| Refused("this model cannot force a tool call".into(), "tool_choice"))?;
    let prefix = tokenizer
        .encode_marked(&text)
        .map_err(|e| Refused(e.to_string(), "tool_choice"))?;
    if prefix.is_empty() {
        return Err(Refused(
            "tool call prefix encoded to no tokens".into(),
            "tool_choice",
        ));
    }
    let closes: Vec<Close> = if params.starts_thinking {
        parser
            .markers()
            .think_close
            .into_iter()
            .filter_map(|m| {
                let mut ids = tokenizer.encode(m).ok()?;
                let last = ids.pop()?;
                Some(Close { last, prefix: ids })
            })
            .collect()
    } else {
        Vec::new()
    };
    let max_prefix = closes.iter().map(|c| c.prefix.len()).max().unwrap_or(0);
    let ring = match max_prefix {
        0 => 0,
        n => n.next_power_of_two(),
    };
    let forcing = closes.is_empty();
    Ok(Some(Box::new(ToolGuide {
        closes,
        recent: vec![0; ring],
        head: 0,
        prefix,
        pos: 0,
        forcing,
    })))
}
