//! Loop guard: breaks verbatim loops inside the think block.

#[cfg(test)]
mod loopguard_test;

use crate::api::Refused;
use serde::Deserialize;
use std::collections::{HashMap, HashSet};

/// The default steering phrase.
pub(crate) const DEFAULT_TEXT: &str = "\n\nI'm going in circles. I already have enough to act. \
I'll decide now and stop re-checking.\n\n";

/// The tokens a trigger inserts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Logs each trigger and changes nothing.
    Log,
    /// The phrase, still inside the think block.
    Phrase,
    /// The phrase. A retrigger within `window` also closes.
    PhraseClose,
    /// The phrase and the close at once.
    Close,
}

impl Mode {
    fn parse(s: &str) -> Result<Self, String> {
        let all = [Mode::Log, Mode::Phrase, Mode::PhraseClose, Mode::Close];
        let found = all.into_iter().find(|m| m.name() == s);
        found.ok_or_else(|| format!("mode={s:?}: want log, phrase, phrase-close or close"))
    }

    pub fn name(self) -> &'static str {
        match self {
            Mode::Log => "log",
            Mode::Phrase => "phrase",
            Mode::PhraseClose => "phrase-close",
            Mode::Close => "close",
        }
    }
}

/// One guard's settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    pub mode: Mode,
    /// The window length in tokens.
    pub min: u32,
    /// Occurrences of one window that fire the guard.
    pub copies: u32,
    /// A verbatim repeat this long also fires. 0 is off.
    pub long: u32,
    /// Triggers per answer.
    pub max: u32,
    /// Close gap after the phrase. In `log`, least trigger gap.
    pub window: u32,
    pub text: String,
}

impl Default for Spec {
    fn default() -> Self {
        Spec {
            mode: Mode::PhraseClose,
            min: 64,
            copies: 3,
            long: 0,
            max: 2,
            window: 4096,
            text: DEFAULT_TEXT.into(),
        }
    }
}

impl Spec {
    /// The guard from `--loop-guard` values. None is off.
    pub fn parse_all(raw: &[String]) -> Result<Option<Spec>, String> {
        let mut b = Builder::default();
        for item in raw {
            b.item(item, true)
                .map_err(|e| format!("--loop-guard: {e}"))?;
        }
        b.finish().map_err(|e| format!("--loop-guard: {e}"))
    }

    /// Adds a `--loop-guard` value if the values still parse.
    pub fn add(raw: &mut Vec<String>, value: String) -> Option<()> {
        raw.push(value);
        if Spec::parse_all(raw).is_err() {
            raw.pop();
            return None;
        }
        Some(())
    }

    /// A request's `loop_guard` value, without `@FILE`. None is off.
    pub fn parse(s: &str) -> Result<Option<Spec>, String> {
        let mut b = Builder::default();
        b.item(s, false)?;
        b.finish()
    }
}

/// Parts given so far, across values.
#[derive(Default)]
struct Builder {
    spec: Spec,
    seen: Vec<String>,
    on: bool,
    off: bool,
}

impl Builder {
    fn item(&mut self, item: &str, files: bool) -> Result<(), String> {
        let item = item.trim();
        if let Some(file) = item.strip_prefix('@') {
            if !files {
                return Err("@FILE is for --loop-guard only".into());
            }
            let text = std::fs::read_to_string(file).map_err(|e| format!("@{file}: {e}"))?;
            return self.yaml(&text).map_err(|e| format!("@{file}: {e}"));
        }
        let at = item
            .match_indices("text=")
            .map(|(i, _)| i)
            .find(|&i| i == 0 || item[..i].ends_with([',', ';']));
        let (head, text) = match at {
            Some(i) => (&item[..i], Some(&item[i + 5..])),
            None => (item, None),
        };
        for entry in head.split(';').map(str::trim) {
            self.entry(entry)?;
        }
        match text {
            Some(t) => self.set("text", &unescape(t)?),
            None => Ok(()),
        }
    }

    /// `[MODE][,KEY=VALUE]...`, `on`, `off` or `none`.
    fn entry(&mut self, entry: &str) -> Result<(), String> {
        let parts = entry.split(',').map(str::trim).filter(|p| !p.is_empty());
        for (i, part) in parts.enumerate() {
            match part.split_once('=') {
                Some((key, value)) => self.set(key.trim(), value.trim())?,
                None if i > 0 => return Err(format!("{part:?}: want key=value")),
                None if matches!(part, "off" | "none") => self.off = true,
                None if part == "on" => self.on = true,
                None => self.set("mode", part)?,
            }
        }
        Ok(())
    }

    /// Flat `key: value` lines, an optional `loop_guard:` head, `#` comments.
    fn yaml(&mut self, text: &str) -> Result<(), String> {
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') || line == "loop_guard:" {
                continue;
            }
            let (key, value) = line
                .split_once(':')
                .ok_or_else(|| format!("{line:?}: want key: value"))?;
            let value = value.trim();
            let value = match value.strip_prefix('"') {
                Some(rest) => {
                    let end = closing_quote(rest).ok_or_else(|| format!("{key}: no closing \""))?;
                    let tail = rest[end + 1..].trim();
                    if !tail.is_empty() && !tail.starts_with('#') {
                        return Err(format!("{key}: {tail:?} after the closing \""));
                    }
                    unescape(&rest[..end].replace("\\\"", "\""))?
                }
                None => value.split(" #").next().unwrap_or("").trim().into(),
            };
            match (key.trim(), value.as_str()) {
                ("mode", "off" | "none") => self.off = true,
                ("mode", "on") => self.on = true,
                (key, value) => self.set(key, value)?,
            }
        }
        Ok(())
    }

    fn set(&mut self, key: &str, value: &str) -> Result<(), String> {
        if self.seen.iter().any(|k| k == key) {
            return Err(format!("{key} is given twice"));
        }
        let count = |lo: u32, hi: u32| match value.parse::<u32>() {
            Ok(v) if (lo..=hi).contains(&v) => Ok(v),
            _ => Err(format!(
                "{key}={value:?}: want a whole number from {lo} to {hi}"
            )),
        };
        let s = &mut self.spec;
        match key {
            "mode" => s.mode = Mode::parse(value)?,
            "min" => s.min = count(4, 4096)?,
            "copies" => s.copies = count(2, 1000)?,
            "long" => s.long = count(0, 1 << 20)?,
            "max" => s.max = count(1, 64)?,
            "window" => s.window = count(0, 1 << 20)?,
            "text" if (1..=2000).contains(&value.chars().count()) => s.text = value.into(),
            "text" => return Err("text: want 1 to 2000 characters".into()),
            _ => {
                return Err(format!(
                    "{key:?}: want mode, min, copies, long, max, window or text"
                ));
            }
        }
        self.seen.push(key.into());
        self.on = true;
        Ok(())
    }

    fn finish(self) -> Result<Option<Spec>, String> {
        if self.off && self.on {
            return Err("off or none cannot combine with other parts".into());
        }
        let s = self.spec;
        if s.long != 0 && s.long < s.min {
            let why = format!("long={}: want 0 (off) or at least min ({})", s.long, s.min);
            return Err(why);
        }
        Ok(self.on.then_some(s))
    }
}

/// The index of the first `"` not escaped by `\`.
fn closing_quote(s: &str) -> Option<usize> {
    let mut escaped = false;
    for (i, c) in s.char_indices() {
        match c {
            '"' if !escaped => return Some(i),
            '\\' => escaped = !escaped,
            _ => escaped = false,
        }
    }
    None
}

/// Unescapes `\n`, `\t` and `\\`. Others are errors.
fn unescape(s: &str) -> Result<String, String> {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('\\') => out.push('\\'),
            Some(x) => {
                return Err(format!(
                    "text: unknown escape \\{x} (want \\n, \\t or \\\\)"
                ));
            }
            None => return Err("text: a lone \\ at the end".into()),
        }
    }
    Ok(out)
}

/// A request's choice: `true`, `false` or a spec string.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(try_from = "Wire")]
pub enum Ask {
    /// The server's guard, which steps aside where it cannot apply.
    #[default]
    Server,
    Off,
    /// `true`: the server's guard, else the defaults.
    On,
    Spec(Spec),
}

impl Ask {
    /// One answer's guard. `aside` names a conflicting request field.
    pub fn resolve(
        &self,
        server: Option<&Spec>,
        aside: Option<&'static str>,
    ) -> Result<Option<Spec>, Refused> {
        let (spec, asked) = match self {
            Ask::Server => (server.cloned(), false),
            Ask::Off => (None, false),
            Ask::On => (Some(server.cloned().unwrap_or_default()), true),
            Ask::Spec(s) => (Some(s.clone()), true),
        };
        match aside {
            Some(field) if asked => {
                let why = format!("loop_guard cannot be combined with {field}");
                Err(Refused(why, "loop_guard"))
            }
            Some(_) => Ok(None),
            None => Ok(spec),
        }
    }
}

/// A request's `loop_guard` as sent.
#[derive(Deserialize)]
#[serde(untagged)]
enum Wire {
    Flag(bool),
    Spec(String),
}

impl TryFrom<Wire> for Ask {
    type Error = String;

    fn try_from(wire: Wire) -> Result<Self, String> {
        match wire {
            Wire::Flag(true) => Ok(Ask::On),
            Wire::Flag(false) => Ok(Ask::Off),
            Wire::Spec(s) => match Spec::parse(&s) {
                Ok(spec) => Ok(spec.map_or(Ask::Off, Ask::Spec)),
                Err(e) => Err(format!("loop_guard: {e}")),
            },
        }
    }
}

const B: u64 = 0x9e37_79b9_7f4a_7c15;

/// A rolling hash over the last `min` tokens.
struct Roll {
    hash: u64,
    /// `B^min`, to drop the token leaving the window.
    pow: u64,
}

impl Roll {
    fn new(min: usize) -> Self {
        let pow = (0..min).fold(1u64, |p, _| p.wrapping_mul(B));
        Roll { hash: 0, pow }
    }

    /// Adds `t`, drops `gone`, and returns the hash.
    fn step(&mut self, t: u32, gone: Option<u32>) -> u64 {
        self.hash = self.hash.wrapping_mul(B).wrapping_add(u64::from(t) + 1);
        if let Some(g) = gone {
            let g = u64::from(g) + 1;
            self.hash = self.hash.wrapping_sub(g.wrapping_mul(self.pow));
        }
        self.hash
    }
}

/// One window: last end, last counted end, count.
struct Entry {
    seen: u32,
    counted: u32,
    count: u32,
}

/// A trigger: position, repeat period and run, copy count.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    pub at: usize,
    pub run: usize,
    pub period: usize,
    pub copies: u32,
}

pub struct Detector {
    min: usize,
    copies: u32,
    long: usize,
    toks: Vec<u32>,
    roll: Roll,
    windows: HashMap<u64, Entry>,
    /// The current repeat: offset back and windows in a row.
    period: usize,
    streak: usize,
    /// The prompt's window hashes, built when a window first fires.
    prompt: Option<HashSet<u64>>,
}

impl Detector {
    pub fn new(spec: &Spec) -> Self {
        let min = spec.min as usize;
        Detector {
            min,
            copies: spec.copies,
            long: spec.long as usize,
            toks: Vec::new(),
            roll: Roll::new(min),
            windows: HashMap::new(),
            period: 0,
            streak: 0,
            prompt: None,
        }
    }

    /// Thinking tokens seen so far.
    pub fn len(&self) -> usize {
        self.toks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.toks.is_empty()
    }

    /// Whether the prompt's windows were hashed.
    pub fn read_prompt(&self) -> bool {
        self.prompt.is_some()
    }

    /// Whether a window of `prompt` hashes to `h`.
    fn prompt_has(&mut self, prompt: &[u32], h: u64) -> bool {
        let min = self.min;
        let set = self.prompt.get_or_insert_with(|| {
            let mut roll = Roll::new(min);
            let mut set = HashSet::with_capacity(prompt.len());
            for (i, &t) in prompt.iter().enumerate() {
                let w = roll.step(t, i.checked_sub(min).map(|j| prompt[j]));
                if i + 1 >= min {
                    set.insert(w);
                }
            }
            set
        });
        set.contains(&h)
    }

    /// One more thinking token of the reply to `prompt`.
    pub fn push(&mut self, t: u32, prompt: &[u32]) -> Option<Hit> {
        self.toks.push(t);
        let (n, min) = (self.toks.len(), self.min);
        let i = n - 1;
        let h = self.roll.step(t, i.checked_sub(min).map(|j| self.toks[j]));
        // A repeat continues while tokens match `period` back.
        if self.streak > 0 && self.toks[i] == self.toks[i - self.period] {
            self.streak += 1;
        } else {
            self.streak = 0;
        }
        if n < min {
            return None;
        }
        let mut copies = 0;
        match self.windows.get_mut(&h) {
            None => {
                let at = i as u32;
                let entry = Entry {
                    seen: at,
                    counted: at,
                    count: 1,
                };
                self.windows.insert(h, entry);
            }
            Some(e) => {
                let prev = e.seen as usize;
                if self.toks[i + 1 - min..=i] != self.toks[prev + 1 - min..=prev] {
                    return None; // Another window with the same hash.
                }
                if self.streak == 0 {
                    self.period = i - prev;
                    self.streak = 1;
                }
                e.seen = i as u32;
                if i - e.counted as usize >= min {
                    e.count += 1;
                    e.counted = i as u32;
                    copies = e.count;
                }
            }
        }
        let run = if self.streak > 0 {
            min - 1 + self.streak
        } else {
            0
        };
        let fire = copies >= self.copies || (self.long > 0 && run >= self.long);
        if !fire || self.prompt_has(prompt, h) {
            return None;
        }
        let copies = self.windows.get(&h).map_or(0, |e| e.count);
        Some(Hit {
            at: i,
            run,
            period: self.period,
            copies,
        })
    }
}

/// A trigger's insertion into the reply.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Action {
    pub tokens: Vec<u32>,
    /// The tokens end with the think block's close.
    pub closes: bool,
}

/// One answer's guard: detector, triggers, inserted tokens.
pub struct LoopGuard {
    pub spec: Spec,
    det: Option<Detector>,
    phrase: Vec<u32>,
    close: Vec<u32>,
    pub triggers: u32,
    /// The thinking token after the last phrase put in.
    phrase_end: Option<usize>,
    /// The last logged trigger, in `log` mode.
    last_log: Option<usize>,
}

impl LoopGuard {
    pub fn new(spec: Spec, phrase: Vec<u32>, close: Vec<u32>) -> Self {
        let det = Some(Detector::new(&spec));
        LoopGuard {
            spec,
            det,
            phrase,
            close,
            triggers: 0,
            phrase_end: None,
            last_log: None,
        }
    }

    /// Whether no trigger is left.
    pub fn spent(&self) -> bool {
        self.det.is_none()
    }

    /// One thinking token. `log` mode returns hits with `None`.
    pub fn push(&mut self, t: u32, prompt: &[u32]) -> Option<(Hit, Option<Action>)> {
        let hit = self.det.as_mut()?.push(t, prompt)?;
        if self.spec.mode == Mode::Log {
            let gap = self.spec.window as usize;
            if self.last_log.is_some_and(|l| hit.at - l < gap) {
                return None;
            }
            self.last_log = Some(hit.at);
        }
        self.triggers += 1;
        if self.triggers >= self.spec.max {
            self.det = None; // Nothing more to do: free the windows.
        }
        let close = match self.spec.mode {
            Mode::Log => return Some((hit, None)),
            Mode::Phrase => false,
            Mode::Close => true,
            Mode::PhraseClose => {
                let window = self.spec.window as usize;
                self.phrase_end.is_some_and(|e| hit.at + 1 - e <= window)
            }
        };
        let mut tokens = self.phrase.clone();
        if close {
            tokens.extend_from_slice(&self.close);
        }
        Some((
            hit,
            Some(Action {
                tokens,
                closes: close,
            }),
        ))
    }

    /// Guard tokens went in. The detector reads them, never fires.
    pub fn inserted(&mut self, tokens: &[u32], prompt: &[u32]) {
        if let Some(det) = self.det.as_mut() {
            for &t in tokens {
                det.push(t, prompt);
            }
        }
        self.phrase_end = self.det.as_ref().map(Detector::len);
    }
}
