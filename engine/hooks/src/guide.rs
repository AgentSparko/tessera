//! Guides: per-answer rules on which tokens come next.

use crate::Reason;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

pub type Fault = Box<dyn std::error::Error + Send + Sync>;

/// The most ids a sparse pick reads.
pub const FEW: usize = tessera_trace::FEW as usize;

/// The tokens one pick may choose from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Allowed {
    Any,
    /// The host makes this pick.
    One(u32),
    /// Up to `FEW` ids, each read from its head row.
    Few(Vec<u32>),
    /// Every id but these.
    Except(Vec<u32>),
    /// One bit per vocabulary row, set where allowed.
    Bits(Vec<u32>),
}

impl Allowed {
    /// A mask, stored in the smallest tier that fits.
    pub fn from_bits(bits: Vec<u32>) -> Self {
        let mut ids = Vec::new();
        for (w, &word) in bits.iter().enumerate() {
            let mut rest = word;
            while rest != 0 && ids.len() <= FEW {
                ids.push(w as u32 * 32 + rest.trailing_zeros());
                rest &= rest - 1;
            }
        }
        match ids.len() {
            1 => Allowed::One(ids[0]),
            n if n <= FEW => Allowed::Few(ids),
            _ => Allowed::Bits(bits),
        }
    }

    /// Whether the set holds `id`.
    pub fn allows(&self, id: u32) -> bool {
        let bit = |bits: &[u32]| {
            bits.get(id as usize / 32)
                .is_none_or(|w| w >> (id % 32) & 1 == 1)
        };
        match self {
            Allowed::Any => true,
            Allowed::One(one) => *one == id,
            Allowed::Few(ids) => ids.contains(&id),
            Allowed::Except(ids) => !ids.contains(&id),
            Allowed::Bits(bits) => bit(bits),
        }
    }

    /// The ids both sets hold. Empty is an empty `Few`.
    pub fn meet(self, other: Allowed) -> Allowed {
        match (self, other) {
            (Allowed::Any, a) | (a, Allowed::Any) => a,
            (Allowed::One(id), a) | (a, Allowed::One(id)) => match a.allows(id) {
                true => Allowed::One(id),
                false => Allowed::Few(Vec::new()),
            },
            (Allowed::Few(mut ids), a) | (a, Allowed::Few(mut ids)) => {
                ids.retain(|&id| a.allows(id));
                match ids[..] {
                    [id] => Allowed::One(id),
                    _ => Allowed::Few(ids),
                }
            }
            (Allowed::Except(mut a), Allowed::Except(b)) => {
                a.extend(b);
                a.sort_unstable();
                a.dedup();
                Allowed::Except(a)
            }
            (Allowed::Bits(mut bits), Allowed::Except(ids))
            | (Allowed::Except(ids), Allowed::Bits(mut bits)) => {
                for id in ids {
                    if let Some(word) = bits.get_mut(id as usize / 32) {
                        *word &= !(1 << (id % 32));
                    }
                }
                Allowed::from_bits(bits)
            }
            (Allowed::Bits(a), Allowed::Bits(b)) => {
                let (mut long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
                for (word, other) in long.iter_mut().zip(short) {
                    *word &= other;
                }
                Allowed::from_bits(long)
            }
        }
    }

    /// Whether no id is allowed.
    pub fn empty(&self) -> bool {
        matches!(self, Allowed::Few(ids) if ids.is_empty())
    }

    /// One bit per row, over `words` words.
    pub fn bits(&self, words: usize) -> Vec<u32> {
        let set = |out: &mut [u32], id: u32, on: bool| {
            let (w, b) = (id as usize / 32, id % 32);
            if let Some(word) = out.get_mut(w) {
                *word = if on {
                    *word | 1 << b
                } else {
                    *word & !(1 << b)
                };
            }
        };
        let mut out = vec![u32::MAX; words];
        match self {
            Allowed::Any => {}
            Allowed::One(id) => {
                out.fill(0);
                set(&mut out, *id, true);
            }
            Allowed::Few(ids) => {
                out.fill(0);
                ids.iter().for_each(|&id| set(&mut out, id, true));
            }
            Allowed::Except(ids) => ids.iter().for_each(|&id| set(&mut out, id, false)),
            Allowed::Bits(bits) => {
                let n = bits.len().min(words);
                out[..n].copy_from_slice(&bits[..n]);
            }
        }
        out
    }

    /// Returns `self` with every id in `ids` banned.
    pub fn ban(&self, ids: &[u32], words: Option<usize>) -> Self {
        if ids.is_empty() || matches!(self, Allowed::One(_)) {
            return self.clone();
        }
        let base = match self {
            Allowed::Bits(cur) if words.is_some_and(|n| cur.len() < n) => {
                let mut out = cur.clone();
                out.resize(words.unwrap(), u32::MAX);
                Allowed::Bits(out)
            }
            _ => self.clone(),
        };
        let next = base.meet(Allowed::Except(ids.to_vec()));
        match next.empty() {
            true => self.clone(),
            false => next,
        }
    }
}

/// Divides positive logits by `rep`, multiplies others, adds `add`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Edit {
    pub id: u32,
    pub add: f32,
    pub rep: f32,
}

/// Applies `edits` to a row, skipping ids past its end.
pub fn edit(row: &mut [f32], edits: &[Edit]) {
    for e in edits {
        if let Some(x) = row.get_mut(e.id as usize) {
            let scaled = if *x > 0.0 { *x / e.rep } else { *x * e.rep };
            *x = scaled + e.add;
        }
    }
}

/// One answer's rules on its next tokens.
pub trait Guide: Send {
    /// The tokens the next pick may choose from.
    fn allowed(&mut self) -> Result<Allowed, Fault>;

    /// Answer tokens to add with no pick, already accepted.
    fn forced(&mut self) -> Vec<u32> {
        Vec::new()
    }

    /// Moves past a picked token.
    fn accept(&mut self, id: u32) -> Result<(), Fault>;

    /// Whether the answer ends here.
    fn done(&self) -> bool {
        false
    }

    /// Changes to the next pick's logits.
    fn edits(&mut self) -> Vec<Edit> {
        Vec::new()
    }

    /// A copy of this guide, if it can be copied.
    fn fork(&self) -> Option<Box<dyn Guide>> {
        None
    }
}

/// One pick's allowed set and logit edits.
pub type Rules = (Allowed, Vec<Edit>);

/// Takes forced and single-choice tokens, then reads the next rules.
pub fn settle(
    guide: &mut dyn Guide,
    mut take: impl FnMut(u32) -> Option<Reason>,
) -> Result<Rules, Reason> {
    loop {
        let forced = guide.forced();
        let done = guide.done();
        let next = match done {
            true => Allowed::Any,
            false => guide.allowed().map_err(|_| Reason::Guide)?,
        };
        let one = match next {
            Allowed::One(id) if guide.accept(id).is_err() => return Err(Reason::Guide),
            Allowed::One(id) => Some(id),
            _ => None,
        };
        let edits = match one.is_none() && !done {
            // Host and device both see one edit per id.
            true => merged(guide.edits()),
            false => Vec::new(),
        };
        for id in forced.into_iter().chain(one) {
            if let Some(reason) = take(id) {
                return Err(reason);
            }
        }
        if done {
            return Err(Reason::Stop);
        }
        if one.is_none() {
            return Ok((next, edits));
        }
    }
}

/// Several guides as one. Picks must suit every member.
pub struct Stacked {
    members: Vec<Box<dyn Guide>>,
    /// A conflict over forced tokens, reported by the next `allowed`.
    fault: Option<Fault>,
}

impl Stacked {
    /// None, the only member, or a stack of `members`.
    pub fn of(mut members: Vec<Box<dyn Guide>>) -> Option<Box<dyn Guide>> {
        match members.len() {
            0 => None,
            1 => members.pop(),
            _ => Some(Box::new(Stacked {
                members,
                fault: None,
            })),
        }
    }
}

impl Guide for Stacked {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        if let Some(fault) = self.fault.take() {
            return Err(fault);
        }
        let mut out = Allowed::Any;
        for m in &mut self.members {
            out = out.meet(m.allowed()?);
        }
        match out.empty() {
            true => Err("the guides allow disjoint token sets".into()),
            false => Ok(out),
        }
    }

    /// Two members that force different tokens are a fault.
    fn forced(&mut self) -> Vec<u32> {
        let lists: Vec<Vec<u32>> = self.members.iter_mut().map(|m| m.forced()).collect();
        let Some(first) = lists.iter().find(|l| !l.is_empty()).cloned() else {
            return Vec::new();
        };
        for (m, list) in self.members.iter_mut().zip(&lists) {
            if list.is_empty() {
                for &id in &first {
                    if let Err(e) = m.accept(id) {
                        self.fault.get_or_insert(e);
                    }
                }
            } else if *list != first {
                self.fault
                    .get_or_insert("the guides force different tokens".into());
            }
        }
        first
    }

    fn accept(&mut self, id: u32) -> Result<(), Fault> {
        let mut out = Ok(());
        for m in &mut self.members {
            let each = m.accept(id);
            if out.is_ok() {
                out = each;
            }
        }
        out
    }

    /// A pending fault waits for `allowed` to report it.
    fn done(&self) -> bool {
        self.fault.is_none() && self.members.iter().any(|m| m.done())
    }

    fn edits(&mut self) -> Vec<Edit> {
        merged(self.members.iter_mut().flat_map(|m| m.edits()).collect())
    }

    /// Forks when every member forks and no fault waits.
    fn fork(&self) -> Option<Box<dyn Guide>> {
        if self.fault.is_some() {
            return None;
        }
        let mut members = Vec::with_capacity(self.members.len());
        for m in &self.members {
            members.push(m.fork()?);
        }
        Some(Box::new(Stacked {
            members,
            fault: None,
        }))
    }
}

/// One edit per id, sorted: adds sum, reps multiply.
pub fn merged(mut all: Vec<Edit>) -> Vec<Edit> {
    all.sort_by_key(|e| e.id);
    let mut out: Vec<Edit> = Vec::with_capacity(all.len());
    for e in all {
        match out.last_mut() {
            Some(last) if last.id == e.id => {
                last.add += e.add;
                last.rep *= e.rep;
            }
            _ => out.push(e),
        }
    }
    out
}

/// Packs `k` edits: ids, adds, reps. Pads are neutral.
pub fn pack(edits: &[Edit], k: usize, out: &mut Vec<u32>) {
    let sorted = merged(edits.to_vec());
    let pad = Edit {
        id: u32::MAX,
        add: 0.0,
        rep: 1.0,
    };
    let all = sorted.iter().chain(std::iter::repeat(&pad)).take(k);
    let at = out.len();
    out.extend(all.clone().map(|e| e.id));
    out.extend(all.clone().map(|e| e.add.to_bits()));
    out.extend(all.map(|e| e.rep.to_bits()));
    debug_assert_eq!(out.len(), at + 3 * k);
}

/// Fixed tokens first, then any.
#[derive(Clone)]
pub struct Prefix(pub Vec<u32>);

impl Guide for Prefix {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        Ok(Allowed::Any)
    }

    fn forced(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.0)
    }

    fn accept(&mut self, _: u32) -> Result<(), Fault> {
        Ok(())
    }

    fn fork(&self) -> Option<Box<dyn Guide>> {
        Some(Box::new(self.clone()))
    }
}

/// Penalties for one answer. The default changes nothing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Penalties {
    /// Subtracted once from each generated id.
    pub presence: f32,
    /// Subtracted from each generated id per use.
    pub frequency: f32,
    /// Divides positive, multiplies negative logits of prompt and answer ids.
    pub repetition: f32,
}

impl Default for Penalties {
    fn default() -> Self {
        Self {
            presence: 0.0,
            frequency: 0.0,
            repetition: 1.0,
        }
    }
}

impl Penalties {
    /// Whether these penalties change nothing.
    pub fn neutral(&self) -> bool {
        *self == Self::default()
    }

    /// A program with these values in every scope.
    pub fn program(self) -> Program {
        Program {
            moves: Vec::new(),
            terms: vec![
                Term::Count {
                    presence: vec![self.presence],
                    frequency: vec![self.frequency],
                },
                Term::Repeat {
                    repetition: vec![self.repetition],
                },
            ],
        }
    }

    /// A guide for an answer to `prompt`. None when neutral.
    pub fn guide(self, prompt: &[u32]) -> Option<Box<dyn Guide>> {
        match self.neutral() {
            true => None,
            false => Some(Box::new(Scoped::new(self.program(), prompt, 0))),
        }
    }
}

/// Ending in `ids`, an answer moves from `from` to `to`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Move {
    pub from: u8,
    /// Oldest first. Every id is generated in scope `from`.
    pub ids: Vec<u32>,
    pub to: u8,
}

/// A program part. Rows hold one value per scope.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Term {
    /// Each generated id: `add = -(presence + frequency * count)`.
    Count {
        presence: Vec<f32>,
        frequency: Vec<f32>,
    },
    /// The scope's n-th pick raises `id` by `slope * (n - start)`.
    Ramp {
        id: u32,
        scope: u8,
        start: u32,
        slope: f32,
        /// The highest raise.
        max: f32,
    },
    /// Each id in the prompt or answer: `rep = repetition`.
    Repeat { repetition: Vec<f32> },
    /// Ids extending `n`-id runs: `add = -min(cap, mult * base^(n - min))`.
    Sequence {
        mult: Vec<f32>,
        base: Vec<f32>,
        /// The shortest run penalized.
        min: Vec<u32>,
        cap: Vec<f32>,
    },
}

/// Scope moves and terms, as plain data scripts can build.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Program {
    pub moves: Vec<Move>,
    pub terms: Vec<Term>,
}

/// Row value for `scope`. Missing values are `none`.
fn at<T: Copy>(row: &[T], scope: u8, none: T) -> T {
    row.get(scope as usize).copied().unwrap_or(none)
}

impl Program {
    /// Whether any term reads the prompt ids.
    fn repeats(&self) -> bool {
        let reads = |t: &Term| matches!(t, Term::Repeat { repetition } if repetition.iter().any(|&r| r != 1.0));
        self.terms.iter().any(reads)
    }

    /// Whether a count or repeat term changes `scope`.
    fn counts(&self, scope: u8) -> bool {
        let on = |t: &Term| match t {
            Term::Count {
                presence,
                frequency,
            } => at(presence, scope, 0.0) != 0.0 || at(frequency, scope, 0.0) != 0.0,
            Term::Repeat { repetition } => at(repetition, scope, 1.0) != 1.0,
            _ => false,
        };
        self.terms.iter().any(on)
    }

    /// Whether any scope has a sequence term on.
    fn copies(&self) -> bool {
        let on = |m: &[f32], c: &[f32]| m.iter().zip(c).any(|(&m, &c)| m != 0.0 && c != 0.0);
        let reads = |t: &Term| matches!(t, Term::Sequence { mult, cap, .. } if on(mult, cap));
        self.terms.iter().any(reads)
    }

    /// The most recent ids a move reads.
    fn reach(&self) -> usize {
        self.moves.iter().map(|m| m.ids.len()).max().unwrap_or(0)
    }

    /// Non-neutral edits for the next pick.
    pub fn edits(&self, tally: &Tally) -> Vec<Edit> {
        let scope = tally.scope;
        let seen: &[u32] = if self.counts(scope) { &tally.seen } else { &[] };
        let mut out = Vec::with_capacity(seen.len());
        for &id in seen {
            let uses = tally.counts[&id];
            let mut e = Edit {
                id,
                add: 0.0,
                rep: 1.0,
            };
            for term in &self.terms {
                match term {
                    Term::Count {
                        presence,
                        frequency,
                    } if uses > 0 => {
                        let once = at(presence, scope, 0.0);
                        e.add -= once + at(frequency, scope, 0.0) * uses as f32;
                    }
                    Term::Repeat { repetition } => e.rep *= at(repetition, scope, 1.0),
                    _ => {}
                }
            }
            if e.add != 0.0 || e.rep != 1.0 {
                out.push(e);
            }
        }
        for term in &self.terms {
            let Term::Ramp {
                id,
                scope: on,
                start,
                slope,
                max,
            } = *term
            else {
                continue;
            };
            // The pick makes the scope's n-th token.
            let n = tally.since + 1;
            if on != scope || n <= start {
                continue;
            }
            bump(&mut out, id, max.min(slope * (n - start) as f32));
        }
        if let Some(runs) = &tally.runs {
            self.sequences(runs, scope, &mut out);
        }
        out
    }

    /// Edits for ids that extend a run.
    fn sequences(&self, runs: &Runs, scope: u8, out: &mut Vec<Edit>) {
        for term in &self.terms {
            let Term::Sequence {
                mult,
                base,
                min,
                cap,
            } = term
            else {
                continue;
            };
            let (mult, cap) = (at(mult, scope, 0.0), at(cap, scope, 0.0));
            if mult == 0.0 || cap == 0.0 {
                continue;
            }
            let (base, min) = (at(base, scope, 1.0), at(min, scope, 1));
            for (id, n) in runs.next(min) {
                let grow = base.powi((n - min).min(i32::MAX as u32) as i32);
                bump(out, id, -cap.min(mult * grow));
            }
        }
    }
}

/// Adds `add` to the edit for `id`.
fn bump(out: &mut Vec<Edit>, id: u32, add: f32) {
    match out.iter_mut().find(|e| e.id == id) {
        Some(e) => e.add += add,
        None => out.push(Edit { id, add, rep: 1.0 }),
    }
}

/// One answer's scope and token counts, read by a program.
#[derive(Clone, Debug, Default)]
pub struct Tally {
    pub scope: u8,
    /// Tokens since the answer entered `scope`.
    pub since: u32,
    /// Answer uses of each seen id. Prompt ids hold zero.
    counts: HashMap<u32, u32>,
    /// Seen ids, in first-seen order.
    seen: Vec<u32>,
    /// The last answer ids, as many as the longest move.
    recent: Vec<u32>,
    reach: usize,
    /// Prompt and answer runs, when a sequence term is on.
    runs: Option<Runs>,
}

impl Tally {
    /// Starts in `scope`. Prompt ids count only for `Repeat`.
    pub fn new(program: &Program, prompt: &[u32], scope: u8) -> Self {
        let mut tally = Tally {
            scope,
            reach: program.reach(),
            runs: program.copies().then(|| Runs::new(prompt)),
            ..Tally::default()
        };
        if program.repeats() {
            for &id in prompt {
                tally.see(id);
            }
        }
        tally
    }

    /// The answer uses of `id`, added as seen if new.
    fn see(&mut self, id: u32) -> &mut u32 {
        let seen = &mut self.seen;
        self.counts.entry(id).or_insert_with(|| {
            seen.push(id);
            0
        })
    }

    /// Counts an answer token, then follows any scope move.
    pub fn step(&mut self, program: &Program, id: u32) {
        *self.see(id) += 1;
        self.since += 1;
        if let Some(runs) = &mut self.runs {
            runs.push(id);
        }
        self.recent.push(id);
        if self.recent.len() > self.reach {
            self.recent.remove(0);
        }
        let mut best: Option<&Move> = None;
        for m in &program.moves {
            let fits = m.from == self.scope && !m.ids.is_empty() && self.recent.ends_with(&m.ids);
            // The longest match wins, then the first listed.
            if fits && best.is_none_or(|b| m.ids.len() > b.ids.len()) {
                best = Some(m);
            }
        }
        if let Some(m) = best {
            self.scope = m.to;
            self.since = 0;
        }
    }
}

/// A program and its tally, as a guide.
#[derive(Clone)]
pub struct Scoped {
    program: Program,
    tally: Tally,
}

impl Scoped {
    /// Starts in `scope`, as the prompt may leave one open.
    pub fn new(program: Program, prompt: &[u32], scope: u8) -> Self {
        let tally = Tally::new(&program, prompt, scope);
        Self { program, tally }
    }
}

impl Guide for Scoped {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        Ok(Allowed::Any)
    }

    fn accept(&mut self, id: u32) -> Result<(), Fault> {
        self.tally.step(&self.program, id);
        Ok(())
    }

    fn edits(&mut self) -> Vec<Edit> {
        self.program.edits(&self.tally)
    }

    fn fork(&self) -> Option<Box<dyn Guide>> {
        Some(Box::new(self.clone()))
    }
}

/// Context ids, with links to each id's earlier position.
#[derive(Clone, Debug, Default)]
struct Log {
    ids: Vec<u32>,
    /// The previous position of the same id, or `u32::MAX`.
    prev: Vec<u32>,
    /// Each id's newest position.
    last: HashMap<u32, u32>,
}

/// The newest positions of an id that `Runs` tracks.
pub(crate) const DEPTH: usize = 128;
/// Tail length that moves into the shared part.
const TAIL: usize = 512;
/// Prompt ids at the end that `Runs::new` tracks.
const TRACK: usize = 1024;

/// Earlier runs equal to the current suffix, sharing old ids.
#[derive(Clone, Debug, Default)]
pub struct Runs {
    base: Arc<Log>,
    /// Newer positions. Its `last` holds only ids seen here.
    tail: Log,
    /// Newest first: `(end, length)` of each earlier run.
    ends: Vec<(u32, u32)>,
}

impl Runs {
    /// Runs over `prompt`. Matches start `TRACK` ids from its end.
    pub fn new(prompt: &[u32]) -> Self {
        let mut runs = Runs::default();
        let split = prompt.len().saturating_sub(TRACK);
        for &id in &prompt[..split] {
            runs.log(id);
        }
        for &id in &prompt[split..] {
            runs.push(id);
        }
        runs
    }

    /// The context length.
    pub(crate) fn len(&self) -> usize {
        self.base.ids.len() + self.tail.ids.len()
    }

    /// The id at position `at`.
    pub fn at(&self, at: u32) -> u32 {
        self.read(at, |log| &log.ids)
    }

    fn read(&self, at: u32, field: impl Fn(&Log) -> &Vec<u32>) -> u32 {
        let split = self.base.ids.len();
        match (at as usize).checked_sub(split) {
            None => field(&self.base)[at as usize],
            Some(i) => field(&self.tail)[i],
        }
    }

    fn newest(&self, id: u32) -> Option<u32> {
        let last = self.tail.last.get(&id).or_else(|| self.base.last.get(&id));
        last.copied()
    }

    /// Adds `id` to the log only.
    fn log(&mut self, id: u32) {
        let at = self.len() as u32;
        let prev = self.newest(id).unwrap_or(u32::MAX);
        self.tail.ids.push(id);
        self.tail.prev.push(prev);
        self.tail.last.insert(id, at);
        // Waits while a fork holds the base, unless long.
        let unshared = Arc::get_mut(&mut self.base).is_some();
        let n = self.tail.ids.len();
        if n >= TAIL && (unshared || n >= 8 * TAIL) {
            let base = Arc::make_mut(&mut self.base);
            base.ids.append(&mut self.tail.ids);
            base.prev.append(&mut self.tail.prev);
            base.last.extend(self.tail.last.drain());
        }
    }

    /// Adds an id. Extended runs stay, new ones fill `DEPTH`.
    pub fn push(&mut self, id: u32) {
        let mut grown = Vec::with_capacity(self.ends.len());
        for &(end, n) in &self.ends {
            if self.at(end + 1) == id {
                grown.push((end + 1, n + 1));
            }
        }
        let mut ends = Vec::with_capacity(DEPTH);
        let (mut g, mut free) = (0, DEPTH - grown.len());
        let mut at = self.newest(id);
        for _ in 0..DEPTH {
            let Some(p) = at.filter(|_| free > 0 || g < grown.len()) else {
                break;
            };
            while g < grown.len() && grown[g].0 > p {
                ends.push(grown[g]);
                g += 1;
            }
            if g < grown.len() && grown[g].0 == p {
                ends.push(grown[g]);
                g += 1;
            } else if free > 0 {
                ends.push((p, 1));
                free -= 1;
            }
            let prev = self.read(p, |log| &log.prev);
            at = (prev != u32::MAX).then_some(prev);
        }
        ends.extend_from_slice(&grown[g..]);
        self.ends = ends;
        self.log(id);
    }

    /// Newest first `(end, length)`. The next id copies `at(end + 1)`.
    pub fn ends(&self) -> &[(u32, u32)] {
        &self.ends
    }

    /// Next ids extending runs of `min` or more, longest each.
    pub fn next(&self, min: u32) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = Vec::new();
        for &(end, n) in self.ends.iter().filter(|e| e.1 >= min) {
            let id = self.at(end + 1);
            match out.iter_mut().find(|c| c.0 == id) {
                Some(c) => c.1 = c.1.max(n),
                None => out.push((id, n)),
            }
        }
        out
    }
}
