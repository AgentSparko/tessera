//! Covers each tree node with the cheapest rule, per zone.

use super::trace::{Trace, Why};
use crate::cost::Device;
use crate::form::{F32_FORM, in_scope};
use crate::kernels::{AllGather, AllReduce, GatherRows, Narrow, ReduceScatter, Scatter, Widen};
use crate::rule::{Draft, Read, Rule, ways};
use crate::select::Home;
use crate::tree::{T, Term, Tree};
use crate::{Arg, Slot, Step};
use crate::{Shape, Source};
use std::collections::{BTreeSet, HashMap};
use std::sync::{Mutex, OnceLock};
use tessera_graph::{Op, PathSeg, Stage};
use tessera_platform::limits::{GRID_ACROSS, GRID_DOWN};
use tessera_sim::ZoneKind;

/// The cheapest cover found at one node, in one zone.
pub(crate) struct Choice {
    pub(crate) rule: &'static str,
    pub(crate) builtin: bool,
    pub(crate) drafts: Vec<Draft>,
    /// Seconds for the drafts and for all they read.
    pub(crate) cost: f64,
    /// Every rule that proposed here.
    pub(crate) offered: Vec<&'static str>,
    /// Each runnable way here: its rule and kernel names.
    pub(crate) ways: Vec<Way>,
}

impl Choice {
    fn new(rule: &'static str, drafts: Vec<Draft>, cost: f64) -> Self {
        let (offered, ways) = (Vec::new(), Vec::new());
        Choice {
            rule,
            builtin: true,
            drafts,
            cost,
            offered,
            ways,
        }
    }
}

/// Kernel names for one way, inline for one draft.
pub(crate) enum WayKernels {
    One(&'static str),
    Many(Vec<&'static str>),
}

/// One way a rule offers: its rule, then its kernels.
pub(crate) type Way = (&'static str, WayKernels);

/// Appends unique tree reads into `seen` in first-seen order.
pub(crate) fn reads_into(drafts: &[Draft], seen: &mut Vec<T>) {
    seen.clear();
    for d in drafts {
        for r in &d.reads {
            if let Read::Node(t) = *r
                && !seen.contains(&t)
            {
                seen.push(t);
            }
        }
    }
}

/// A cover's unique reads of tree nodes, in first-seen order.
pub(crate) fn reads(drafts: &[Draft]) -> Vec<T> {
    let cap = drafts.iter().map(|d| d.reads.len()).sum();
    let mut seen = Vec::with_capacity(cap);
    reads_into(drafts, &mut seen);
    seen
}

/// Writes extra outputs of a cover into `out`.
pub(crate) fn writes_into(drafts: &[Draft], out: &mut Vec<T>) {
    out.clear();
    for d in drafts {
        if let Some(w) = d.writes {
            out.push(w);
        }
        for &(t, _) in &d.also {
            out.push(t);
        }
    }
}

/// The outputs a cover writes, besides its own root.
pub(crate) fn writes(drafts: &[Draft]) -> Vec<T> {
    if drafts
        .iter()
        .all(|d| d.writes.is_none() && d.also.is_empty())
    {
        return Vec::new();
    }
    let mut out = Vec::new();
    writes_into(drafts, &mut out);
    out
}

/// Leaves and outputs lie where the runner feeds and reads.
pub(crate) const EDGE: u32 = 0;

pub(crate) struct Cover<'a> {
    pub(crate) tree: &'a Tree<'a>,
    pub(crate) device: &'a Device,
    pub(crate) rules: Vec<&'static Rule>,
    /// Rules that target the device's GPU backend.
    pub(crate) gpu_rules: Vec<&'static Rule>,
    /// The rule the device favors, if it names one.
    pub(crate) favorite: Option<&'static Rule>,
    /// Number of zones stored per tree node in `best`.
    pub(crate) zone_count: usize,
    /// Per node and zone (`t * zone_count + zone`) choice.
    pub(crate) best: Vec<Option<Option<Choice>>>,
    /// Per root: the zones its readers run in.
    pub(crate) wanted: Vec<Vec<u32>>,
    /// Nodes without a proposing rule, deepest first.
    pub(crate) bare: Vec<T>,
    /// Whether weights are too many for the cache.
    pub(crate) streams: bool,
    /// Each graph node's region label, when the recipe scopes choices.
    pub(crate) labels: Option<Vec<String>>,
    /// Each way's rule, kernels and seconds by node, when explaining.
    pub(crate) priced: Option<HashMap<T, Vec<Priced>>>,
    pub(crate) trace: Option<Trace>,
    /// Rules with a fitting way at any solved node.
    pub(crate) offered: BTreeSet<&'static str>,
}

/// A way's rule, kernels and estimated cost.
pub(crate) type Priced = (&'static str, Vec<&'static str>, f64, usize);

/// The costed ways at one chosen node, cheapest first.
#[derive(Clone, Debug, PartialEq)]
pub struct Variants {
    pub node: tessera_graph::NodeId,
    pub site: String,
    /// The kernels the plan chose here.
    pub chosen: Vec<&'static str>,
    /// Each way's rule, kernels, estimated milliseconds and graph ops covered.
    pub ways: Vec<Priced>,
}

impl<'a> Cover<'a> {
    fn best_idx(&self, t: T, zone: u32) -> usize {
        t.0 as usize * self.zone_count + zone as usize
    }

    pub(crate) fn get_best(&self, t: T, zone: u32) -> Option<&Choice> {
        self.best[self.best_idx(t, zone)].as_ref()?.as_ref()
    }

    /// The rule and kernel favored at `t`, and names barred.
    fn scope(&self, t: T) -> (Option<&'a str>, Option<&'a str>, Vec<&'a str>) {
        let (mut favor, mut pick, mut barred) = (None, None, Vec::new());
        if self.device.scoped.is_empty() {
            return (favor, pick, barred);
        }
        let Some(labels) = &self.labels else {
            return (favor, pick, barred);
        };
        let label = &labels[self.tree.node(t).from.0 as usize];
        for s in &self.device.scoped {
            if in_scope(&s.at, label) {
                favor = s.favor.as_deref().or(favor);
                pick = s.pick.as_deref().or(pick);
                barred.extend(s.barred.iter().map(String::as_str));
            }
        }
        (favor, pick, barred)
    }

    /// The costed ways at `t`, when there are several.
    pub(crate) fn variants(&self, t: T, choice: &Choice) -> Option<Variants> {
        let mut ways = self.priced.as_ref()?.get(&t)?.clone();
        if ways.len() < 2 {
            return None;
        }
        ways.sort_by(|a, b| a.2.total_cmp(&b.2));
        let chosen = choice.drafts.iter().map(|d| d.kernel.name()).collect();
        let node = self.tree.node(t).from;
        Some(Variants {
            node,
            site: site_label(self.tree, t),
            chosen,
            ways,
        })
    }

    pub(crate) fn zones(&self) -> std::ops::Range<u32> {
        // Ranked plans stay on zone 0.
        if !self.device.ranks.is_empty() {
            return 0..1;
        }
        0..self.device.zones()
    }

    /// Seconds to have `t` in `zone`, within one tree.
    fn need(&mut self, t: T, zone: u32) -> Option<f64> {
        if self.tree.leaf(t) {
            if zone == EDGE {
                return Some(0.0);
            }
            return self.device.transfer(EDGE, zone, self.tree.bytes(t));
        }
        // Another tree's root pays its own moves once placed.
        match self.tree.root(t) {
            true => Some(0.0),
            false => self.place(t, zone).map(|(_, cost)| cost),
        }
    }

    /// Where to make `t` cheapest for a reader in `zone`.
    fn place(&mut self, t: T, zone: u32) -> Option<(u32, f64)> {
        let zones = self.zones();
        if zones.len() == 1 {
            let z = zones.start;
            let made = self.solve(t, z)?;
            let moved = if z == zone {
                0.0
            } else {
                self.device.transfer(z, zone, self.tree.bytes(t))?
            };
            return Some((z, made + moved));
        }
        let len = self.tree.bytes(t);
        let mut best: Option<(u32, f64)> = None;
        for z in zones {
            let (Some(made), Some(moved)) = (self.solve(t, z), self.device.transfer(z, zone, len))
            else {
                continue;
            };
            if best.is_none_or(|(_, b)| made + moved < b) {
                best = Some((z, made + moved));
            }
        }
        best
    }

    /// A root's cheapest zone, counting its readers' moves.
    pub(crate) fn settle(&mut self, t: T) -> Option<u32> {
        let (len, wanted) = (self.tree.bytes(t), self.wanted[t.0 as usize].clone());
        let mut best: Option<(u32, f64)> = None;
        let mut placed = Vec::new();
        for z in self.zones() {
            let moves = wanted.iter().map(|w| self.device.transfer(z, *w, len));
            let (made, moved) = (self.solve(t, z), moves.sum::<Option<f64>>());
            placed.push((z, made, moved));
            let (Some(made), Some(moved)) = (made, moved) else {
                continue;
            };
            if best.is_none_or(|(_, b)| made + moved < b) {
                best = Some((z, made + moved));
            }
        }
        let zone = best.map(|(z, _)| z);
        if let Some(trace) = &mut self.trace {
            trace.settled(t, placed, zone);
        }
        zone
    }

    /// Records a way's cost at `t`, or why it failed.
    fn note(&mut self, t: T, zone: u32, rule: &'static str, drafts: &[Draft], why: Why) {
        if let Some(trace) = &mut self.trace {
            trace.tried(t, zone, rule, drafts, why);
        }
    }

    /// Solves non-leaf nodes bottom-up to bound stack depth.
    pub(crate) fn solve_bottom_up(&mut self) {
        let zones = self.zones();
        for i in 0..self.tree.len() {
            let t = T(i as u32);
            if self.tree.leaf(t) {
                continue;
            }
            for z in zones.clone() {
                self.solve(t, z);
            }
        }
    }

    /// Remembers the cheapest cover of `t`'s subtree in `zone`.
    fn solve(&mut self, t: T, zone: u32) -> Option<f64> {
        let idx = self.best_idx(t, zone);
        if self.best[idx].is_none() {
            let choice = self.choose(t, zone);
            if let Some(trace) = &mut self.trace {
                let pick = choice.as_ref().map(|c| (c.rule, &c.drafts[..], c.cost));
                trace.picked(t, zone, pick);
            }
            self.best[idx] = Some(choice);
        }
        let solved = self.best[idx].as_ref()?;
        solved.as_ref().map(|c| c.cost)
    }

    /// Asks every rule, and keeps the cheapest proposal.
    fn choose(&mut self, t: T, zone: u32) -> Option<Choice> {
        let n = self.tree.node(t);
        // A zero-copy view passes its argument on.
        if self.tree.alias(t) {
            let cost = self.need(n.args[0], zone)?;
            return Some(Choice::new("append", Vec::new(), cost));
        }
        let append = match n.term {
            Term::Op(Op::Append(index)) => Some(index),
            _ => None,
        };
        if append.is_some() && zone != EDGE {
            return None;
        }
        if let Term::Stage(
            stage
            @ (Stage::AllReduce | Stage::AllGather | Stage::ReduceScatter | Stage::GatherRows),
        ) = &n.term
        {
            let len = self.tree.elements(t);
            let src = n.args[0];
            let bf16 = self.tree.node(src).form.name() == "bf16" && n.form.name() == "bf16";
            let row_start = |rows| {
                let w: usize = n.shape[1..].iter().product();
                self.tree.parts.rows(rows, self.tree.rank as usize).0 * w
            };
            let (rule, draft) = match stage {
                Stage::AllReduce => {
                    let sum = AllReduce {
                        len,
                        wire: self.tree.wire(t)?,
                        bf16,
                    };
                    (AllReduce::NAME, Draft::new(sum, [src], len))
                }
                Stage::AllGather => {
                    let cols = n.shape.last().copied().unwrap_or(1).max(1);
                    let rows = len / cols;
                    let widths = self.tree.gather_widths(src, t, cols);
                    let gather = AllGather {
                        len,
                        rows,
                        bf16,
                        widths,
                    };
                    (AllGather::NAME, Draft::new(gather, [src], len))
                }
                Stage::ReduceScatter => {
                    let (wire, total) = (self.tree.wire(t)?, self.tree.elements(src));
                    let start = row_start(self.tree.node(src).shape[0]);
                    let rs = ReduceScatter {
                        start,
                        total,
                        wire,
                        bf16,
                    };
                    (ReduceScatter::NAME, Draft::new(rs, [src], len))
                }
                Stage::GatherRows => {
                    let wire = if n.form.name() == "u32" {
                        tessera_graph::DType::F32
                    } else {
                        self.tree.wire(t)?
                    };
                    let start = row_start(n.shape[0]);
                    let gr = GatherRows {
                        len,
                        start,
                        wire,
                        bf16,
                    };
                    (GatherRows::NAME, Draft::new(gr, [src], len))
                }
                _ => unreachable!(),
            };
            let crossing = draft.kernel.crossing().expect("a collective crosses ranks");
            let stored = |len| n.form.bytes(len);
            let moved = self.device.crossing(&*draft.kernel, crossing, stored)?.0;
            let drafts = vec![draft];
            let cast = self.widening(zone, &drafts) + self.narrowing(zone, t, &drafts);
            let cost = moved + cast + self.need(src, zone)?;
            let offered = vec![rule];
            return Some(Choice {
                offered,
                ..Choice::new(rule, drafts, cost)
            });
        }
        let kind = self.device.cluster.kind(zone as usize);
        let (favor, pick, barred) = self.scope(t);
        let device = self.device;
        let picked =
            |drafts: &[Draft]| pick.is_some_and(|p| drafts.iter().any(|d| d.kernel.name() == p));
        let favors = |name: &str| device.favors(name) || favor == Some(name);
        // The winning cover gets a grid check. Tall ones retry.
        let mut skip = Vec::new();
        let mut read_buf = Vec::new();
        let mut write_buf = Vec::new();
        let (best, offered, runnable, proposed) = loop {
            let (mut best, mut fallback): (Option<Choice>, Option<Choice>) = (None, None);
            let (mut offered, mut runnable) = (Vec::new(), Vec::new());
            let mut proposed = false;
            let (mut won, mut fall_won): (Option<usize>, Option<usize>) = (None, None);
            let mut seen = 0;
            // Default scatter cover for kept appends, competing with fused rules.
            if let Some(index) = append {
                proposed = true;
                if let Some(below) = self.need(n.args[0], zone)
                    && let Some(scatter) = Scatter::at(self.tree, t, index)
                {
                    let len = scatter.rows * scatter.width;
                    let cost = below + self.device.seconds_in(zone, &scatter, len, false);
                    offered.push("append");
                    best = Some(Choice::new("append", Vec::new(), cost));
                }
            }
            let (rules_len, has_region) = (
                self.rules_in(kind).len(),
                !self.tree.regions_at(t).is_empty(),
            );
            for ri in 0..rules_len {
                let rule = self.rules_in(kind)[ri];
                if rule.propose.regions() && !has_region {
                    continue;
                }
                let drafts = if self.priced.is_some() {
                    self.tree.knobs.set_rule(rule.name);
                    let out = rule.propose.at(self.tree, t);
                    self.tree.knobs.set_rule("");
                    out
                } else {
                    rule.propose.at(self.tree, t)
                };
                let Some(drafts) = drafts else {
                    continue;
                };
                proposed = true;
                if drafts.len() == 1 && !fits(&drafts[0], kind) {
                    self.note(t, zone, rule.name, &drafts, Why::Kind);
                    continue;
                }
                let mut fitting = ways(drafts);
                if self.trace.is_some() {
                    for way in &fitting {
                        if !way.iter().all(|d| fits(d, kind)) {
                            self.note(t, zone, rule.name, way, Why::Kind);
                        }
                    }
                }
                fitting.retain(|w| w.iter().all(|d| fits(d, kind)));
                if fitting.is_empty() {
                    continue;
                }
                offered.push(rule.name);
                self.offered.insert(rule.name);
                for drafts in fitting {
                    seen += 1;
                    if skip.contains(&seen) {
                        continue;
                    }
                    if let Err(why) = self.admit(t, zone, rule, &drafts, append, &barred) {
                        self.note(t, zone, rule.name, &drafts, why);
                        continue;
                    }
                    let swallowed = self.swallows(rule, t, &drafts, kind);
                    if !swallowed {
                        let kernels = match drafts.as_slice() {
                            [only] => WayKernels::One(only.kernel.name()),
                            many => {
                                WayKernels::Many(many.iter().map(|d| d.kernel.name()).collect())
                            }
                        };
                        runnable.push((rule.name, kernels));
                    }
                    let bufs = (&mut read_buf, &mut write_buf);
                    let cost = match self.price(t, zone, rule, &drafts, bufs) {
                        Ok(cost) => cost,
                        Err(why) => {
                            self.note(t, zone, rule.name, &drafts, why);
                            continue;
                        }
                    };
                    self.note(t, zone, rule.name, &drafts, Why::Cost(cost));
                    let ops = self
                        .priced
                        .is_some()
                        .then(|| self.tree.covered_with(t, &read_buf, &write_buf).len());
                    if let (Some(priced), Some(ops)) = (&mut self.priced, ops) {
                        let kernels: Vec<_> = drafts.iter().map(|d| d.kernel.name()).collect();
                        let ways = priced.entry(t).or_default();
                        match ways.iter_mut().find(|w| w.0 == rule.name && w.1 == kernels) {
                            Some(w) => w.2 = w.2.min(cost * 1e3),
                            None => ways.push((rule.name, kernels, cost * 1e3, ops)),
                        }
                    }
                    // A picked kernel wins, then a favored rule, then cost.
                    let (mine, favored) = (picked(&drafts), favors(rule.name));
                    let beaten = |b: &Choice| match (picked(&b.drafts), mine) {
                        (true, false) => false,
                        (false, true) => true,
                        _ => match (b.rule == rule.name, favors(b.rule)) {
                            (true, _) => cost < b.cost,
                            (false, true) => false,
                            (false, false) => favored || cost < b.cost,
                        },
                    };
                    let (slot, tag) = if swallowed {
                        (&mut fallback, &mut fall_won)
                    } else {
                        (&mut best, &mut won)
                    };
                    if slot.as_ref().is_none_or(beaten) {
                        *tag = Some(seen);
                        let mut c = Choice::new(rule.name, drafts, cost);
                        c.builtin = self.device.is_builtin_rule(rule);
                        *slot = Some(c);
                    }
                }
            }
            let (picked, picked_won) = match best {
                Some(b) => (Some(b), won),
                None => (fallback, fall_won),
            };
            let tall = |c: &Choice| c.drafts.iter().find_map(|d| grid_mismatch(d, kind));
            let grid = picked.as_ref().and_then(tall);
            match (picked_won, grid) {
                (Some(at), Some(grid)) => {
                    if let Some(c) = &picked {
                        self.note(t, zone, c.rule, &c.drafts, Why::Grid(grid));
                    }
                    skip.push(at);
                }
                _ => break (picked, offered, runnable, proposed),
            }
        };
        if !proposed && !self.bare.contains(&t) {
            self.bare.push(t);
        }
        let ways = runnable;
        best.map(|b| Choice { offered, ways, ..b })
    }

    /// Whether `drafts` may cover `t` in `zone` before costing.
    fn admit(
        &self,
        t: T,
        zone: u32,
        rule: &Rule,
        drafts: &[Draft],
        append: Option<u32>,
        barred: &[&str],
    ) -> Result<(), Why> {
        // Kept state lives in EDGE so mutations stay in place.
        let is_app = |w: T| matches!(self.tree.node(w).term, Term::Op(Op::Append(_)));
        let touches_kept = drafts.iter().any(|d| {
            d.reads.iter().any(|r| matches!(r, Read::Kept(_)))
                || d.also.iter().any(|&(w, _)| is_app(w))
        });
        if touches_kept && zone != EDGE {
            return Err(Why::KeptOutsideEdge);
        }
        // Fused appends write kept rows directly in their form.
        let bad_app = |d: &Draft, slot: usize, w: T| {
            let f = self.tree.node(w).form;
            d.kernel.overwrites() || (f.narrow() && !d.kernel.emits_at(slot, f))
        };
        if (append.is_some() && drafts.last().is_none_or(|d| bad_app(d, 0, t)))
            || drafts.iter().any(|d| {
                d.also
                    .iter()
                    .enumerate()
                    .any(|(k, &(w, _))| is_app(w) && bad_app(d, k + 1, w))
            })
        {
            return Err(Why::Append);
        }
        if !barred.is_empty() {
            let names = std::iter::once(rule.name).chain(drafts.iter().map(|d| d.kernel.name()));
            if names.into_iter().any(|name| barred.contains(&name)) {
                return Err(Why::Barred);
            }
        }
        // A kernel the device cannot run is not a way.
        let platform = &self.device.platform;
        if drafts.iter().any(|d| !d.kernel.needs().fits(platform)) {
            return Err(Why::Platform);
        }
        Ok(())
    }

    /// Prices `drafts` and fills `bufs` with their reads and writes.
    fn price(
        &mut self,
        t: T,
        zone: u32,
        rule: &Rule,
        drafts: &[Draft],
        (read_buf, write_buf): (&mut Vec<T>, &mut Vec<T>),
    ) -> Result<f64, Why> {
        let seconds = drafts
            .iter()
            .map(|d| self.seconds(zone, d))
            .sum::<Option<f64>>();
        let mut cost = seconds.ok_or(Why::Seconds)?;
        cost += self.widening(zone, drafts) + self.narrowing(zone, t, drafts);
        reads_into(drafts, read_buf);
        let mut below = 0.0;
        for &r in read_buf.iter() {
            below += self.need(r, zone).ok_or(Why::Need(r.0))?;
        }
        cost += below;
        // Roots a cover absorbs no longer cost their own.
        writes_into(drafts, write_buf);
        let absorbed = self
            .tree
            .absorbs_shares(t, read_buf, write_buf)
            .ok_or(Why::Absorbs)?;
        if !rule.propose.regions() && absorbed.iter().any(|&(r, u, n)| u == n && self.tree.end(r)) {
            return Err(Why::EndAbsorbed);
        }
        // The zone must also cover each root the drafts absorb.
        let mut own = 0.0;
        for (r, u, n) in absorbed {
            own += self.solve(r, zone).ok_or(Why::Unsolved(r.0))? * (u as f64 / n as f64);
        }
        // Restore credit a read took for a recomputed non-root.
        cost += self.recomputed(t, zone, read_buf, write_buf);
        Ok(cost - own)
    }

    /// Credit a read took for an `also` recomputed inside `t`.
    fn recomputed(&mut self, t: T, zone: u32, read_buf: &[T], write_buf: &[T]) -> f64 {
        let tree = self.tree;
        if tree
            .node(t)
            .args
            .iter()
            .all(|a| tree.leaf(*a) || read_buf.contains(a))
        {
            return 0.0;
        }
        let inside = tree.inside_with(t, read_buf, write_buf);
        let absorbed = |n: &T| *n != t && !write_buf.contains(n) && !tree.root(*n);
        let Some(min_in) = inside.iter().copied().filter(absorbed).map(|n| n.0).min() else {
            return 0.0;
        };
        let (mut extra, mut seen, mut done, mut stack) = (0.0, Vec::new(), Vec::new(), Vec::new());
        for &r in read_buf {
            if !tree.leaf(r) && r.0 > min_in {
                let z = if tree.root(r) {
                    zone
                } else {
                    self.place(r, zone).map_or(zone, |(z, _)| z)
                };
                stack.push((r, z));
            }
        }
        while let Some((cur, cz)) = stack.pop() {
            if seen.contains(&(cur, cz)) {
                continue;
            }
            seen.push((cur, cz));
            let (ws, rs) = match self.get_best(cur, cz) {
                Some(c) if c.drafts.is_empty() => (Vec::new(), vec![tree.node(cur).args[0]]),
                Some(c) => (writes(&c.drafts), reads(&c.drafts)),
                None => continue,
            };
            for w in ws {
                if absorbed(&w) && inside.contains(&w) && !done.contains(&w) {
                    done.push(w);
                    extra += self.solve(w, cz).unwrap_or(0.0);
                }
            }
            for sub in rs {
                if !tree.leaf(sub) && !tree.root(sub) && sub.0 > min_in {
                    stack.push((sub, self.place(sub, cz).map_or(cz, |(z, _)| z)));
                }
            }
        }
        extra
    }

    /// Whether any zone found a cover for `t`.
    fn covered(&self, t: T) -> bool {
        let base = t.0 as usize * self.zone_count;
        self.best[base..base + self.zone_count]
            .iter()
            .any(|b| matches!(b, Some(Some(_))))
    }

    /// The first node below `root` whose ways read nothing uncovered.
    pub(crate) fn uncovered(&self, root: T) -> T {
        // Following each way's reads skips nodes a cover absorbs.
        let mut seen = vec![false; self.tree.len()];
        let mut stack = vec![root];
        while let Some(t) = stack.pop() {
            if std::mem::replace(&mut seen[t.0 as usize], true) {
                continue;
            }
            let mut deeper = false;
            for rule in &self.rules {
                if rule.propose.regions() && self.tree.regions_at(t).is_empty() {
                    continue;
                }
                let Some(drafts) = rule.propose.at(self.tree, t) else {
                    continue;
                };
                for way in ways(drafts) {
                    for r in reads(&way) {
                        if !self.tree.leaf(r) && !self.tree.root(r) && !self.covered(r) {
                            stack.push(r);
                            deeper = true;
                        }
                    }
                }
            }
            if !deeper {
                return t;
            }
        }
        root
    }

    /// The rules a zone of `kind` tries.
    pub(crate) fn rules_in(&self, kind: ZoneKind) -> &[&'static Rule] {
        match kind {
            ZoneKind::Gpu => &self.gpu_rules,
            _ => &self.rules,
        }
    }

    /// Seconds for one draft. A module's sum costs the engine's.
    pub(crate) fn seconds(&self, zone: u32, d: &Draft) -> Option<f64> {
        let form = d.writes.map_or(F32_FORM, |w| self.tree.node(w).form);
        let span = |r: &Read| match r {
            Read::Node(t) if self.tree.weighed(*t) => {
                Some(self.tree.weight_span(*t, &self.device.pins))
            }
            _ => None,
        };
        let ws: Vec<usize> = if self.streams {
            d.reads.iter().filter_map(span).collect()
        } else {
            Vec::new()
        };
        let secs = self
            .device
            .launch_secs(zone, &d.kernel, d.len, |n| form.bytes(n), &ws)?;
        Some(secs.0)
    }

    /// Seconds to widen reads the drafts cannot take as stored.
    pub(crate) fn widening(&self, zone: u32, drafts: &[Draft]) -> f64 {
        let mut seconds = 0.0;
        for d in drafts {
            for (i, r) in d.reads.iter().enumerate() {
                let (t, cold) = match r {
                    Read::Node(t) => (*t, true),
                    Read::Kept(index) => match self.tree.kept_rows(*index) {
                        Some((t, _))
                            if !matches!(
                                self.tree.node(t).term,
                                Term::Op(
                                    tessera_graph::Op::GroupIndex(_)
                                        | tessera_graph::Op::Qsa(_)
                                        | tessera_graph::Op::Compact(_)
                                        | tessera_graph::Op::CacheComp(_)
                                )
                            ) =>
                        {
                            (t, false)
                        }
                        _ => continue,
                    },
                    Read::Draft(_) => continue,
                };
                let form = self.tree.node(t).form;
                if form.narrow() && !d.kernel.accepts(i, form) {
                    let len = self.tree.elements(t);
                    let cold = cold && self.streams && self.tree.weighed(t);
                    let widen = Widen { len, form };
                    seconds += self.device.seconds_in(zone, &widen, len, cold);
                }
            }
        }
        seconds
    }

    /// Seconds to narrow outputs the drafts write as floats.
    pub(crate) fn narrowing(&self, zone: u32, t: T, drafts: &[Draft]) -> f64 {
        let mut seconds = 0.0;
        let last = drafts.len().saturating_sub(1);
        for (i, d) in drafts.iter().enumerate() {
            let form = match d.writes {
                Some(w) => self.tree.node(w).form,
                None if i == last => self.tree.node(t).form,
                None => F32_FORM,
            };
            if form.narrow() && !d.kernel.emits_at(0, form) {
                let narrow = Narrow { len: d.len, form };
                seconds += self.device.seconds_in(zone, &narrow, d.len, false);
            }
            for (k, &(w, len)) in d.also.iter().enumerate() {
                let form = self.tree.node(w).form;
                if form.narrow() && !d.kernel.emits_at(k + 1, form) {
                    let narrow = Narrow { len, form };
                    seconds += self.device.seconds_in(zone, &narrow, len, false);
                }
            }
        }
        seconds
    }

    /// Whether a cover hides a node the favorite takes here.
    pub(crate) fn swallows(&self, rule: &Rule, t: T, drafts: &[Draft], kind: ZoneKind) -> bool {
        let Some(favorite) = self.favorite.filter(|f| f.name != rule.name) else {
            return false;
        };
        let inside = self.tree.inside(t, &reads(drafts));
        let regions = favorite.propose.regions();
        for n in inside {
            if n == t || (regions && self.tree.regions_at(n).is_empty()) {
                continue;
            }
            let Some(drafts) = favorite.propose.at(self.tree, n) else {
                continue;
            };
            let platform = &self.device.platform;
            let runs = |d: &Draft| {
                fits(d, kind) && d.kernel.needs().fits(platform) && grid_mismatch(d, kind).is_none()
            };
            if ways(drafts).into_iter().any(|w| w.iter().all(runs)) {
                return true;
            }
        }
        false
    }

    /// Roots the chosen cover of `t` in `zone` computes.
    pub(crate) fn absorbed(&self, t: T, zone: u32) -> Vec<T> {
        match self.get_best(t, zone) {
            Some(c) if !c.drafts.is_empty() => {
                let (reads, writes) = (reads(&c.drafts), writes(&c.drafts));
                self.tree.absorbs(t, &reads, &writes).unwrap_or_default()
            }
            _ => Vec::new(),
        }
    }

    /// The reads of `t`'s cover in `zone`, each placed.
    pub(crate) fn below(&mut self, t: T, zone: u32) -> Vec<(T, u32)> {
        let n = self.tree.node(t);
        let reads = match self.get_best(t, zone) {
            Some(c) if c.drafts.is_empty() => vec![n.args[0]],
            Some(c) => reads(&c.drafts),
            _ => Vec::new(),
        };
        let mut placed = Vec::with_capacity(reads.len());
        for r in reads {
            let z = match self.tree.leaf(r) || self.tree.root(r) {
                true => zone,
                false => self.place(r, zone).expect("solved above").0,
            };
            placed.push((r, z));
        }
        placed
    }
}

/// A tree runs on a CPU too, in lockstep.
pub(crate) fn fits(d: &Draft, kind: ZoneKind) -> bool {
    d.kernel.runs_on() == kind || (kind == ZoneKind::Cpu && made(d))
}

/// Why a single launch shape exceeds GPU grid limits.
fn shape_mismatch(shape: Shape) -> Option<String> {
    let Shape::Grid { across, down, .. } = shape else {
        return None;
    };
    if down > GRID_DOWN {
        return Some(format!("grid height {down} exceeds {GRID_DOWN}"));
    }
    if across > GRID_ACROSS {
        return Some(format!("grid width {across} exceeds {GRID_ACROSS}"));
    }
    None
}

/// Why a draft's grid is too large for a GPU.
pub(crate) fn grid_mismatch(d: &Draft, kind: ZoneKind) -> Option<String> {
    if kind != ZoneKind::Gpu {
        return None;
    }
    if let Some(shape) = d.kernel.shape() {
        return shape_mismatch(shape);
    }
    for launch in stand_in(d).launches() {
        if let Some(reason) = shape_mismatch(launch.shape) {
            return Some(reason);
        }
        if let Some(n) = launch.args.iter().find_map(Arg::too_wide) {
            return Some(format!("count {n} does not fit the u32 argument"));
        }
    }
    None
}

/// A step whose shapes read sizes, not buffers.
fn stand_in(d: &Draft) -> Step {
    let slot = Slot {
        buffer: 0,
        offset: 0,
        len: d.len,
        form: F32_FORM,
        dims: 0,
        shape: [0; 4],
    };
    Step {
        kernel: d.kernel.clone(),
        rule: "",
        site: None,
        reads: vec![slot; d.reads.len()],
        write: slot,
        also: vec![
            slot;
            d.also.len() + usize::from(d.scratch > 0) + usize::from(d.counters > 0) + 1
        ],
        covers: Vec::new(),
        zone: 0,
        lane: 0,
        table: Some(slot),
        index_table: None,
    }
}

/// Whether a kernel is a tree, asked once per name.
fn made(d: &Draft) -> bool {
    // Building a body costs more than the cover.
    static MADE: OnceLock<Mutex<HashMap<&'static str, bool>>> = OnceLock::new();
    let name = d.kernel.name();
    let mut known = MADE.get_or_init(Mutex::default).lock().expect("made");
    *known
        .entry(name)
        .or_insert_with(|| matches!(d.kernel.source(), Source::Made(_)))
}

/// Concise human description of tree node `t`.
pub(crate) fn site_label(tree: &Tree<'_>, t: T) -> String {
    let n = tree.node(t);
    match &n.term {
        Term::Op(Op::Matmul) => {
            let (x, w) = (tree.node(n.args[0]), tree.node(n.args[1]));
            format!("matmul {:?} x {:?} ({})", x.shape, w.shape, w.form.name())
        }
        Term::Op(Op::Attend(a)) => {
            let q = tree.node(n.args[0]);
            let k = tree.node(n.args[1]);
            let kind = match (a.ragged, a.picked) {
                (true, true) => "attend ragged+listed",
                (true, false) => "attend ragged",
                (false, true) => "attend listed",
                (false, false) => "attend",
            };
            format!("{kind} {:?} k={:?} ({})", q.shape, k.shape, k.form.name())
        }
        Term::Op(op) => format!("{op:?} {:?} ({})", n.shape, n.form.name()),
        Term::Stage(s) => format!("{s:?} {:?} ({})", n.shape, n.form.name()),
        Term::Leaf(_) => format!("leaf {:?} ({})", n.shape, n.form.name()),
    }
}

/// Stable graph location for `t`: region, weight, and node id.
pub(crate) fn graph_site(tree: &Tree<'_>, labels: Option<&[String]>, t: T) -> String {
    let n = tree.node(t);
    let id = n.from.0;
    let region = labels
        .filter(|_| !tree.g.regions.is_empty())
        .and_then(|l| l.get(id as usize))
        .map(String::as_str);
    let weight = n.args.iter().find_map(|&a| match tree.node(a).term {
        Term::Leaf(Home::Weight(w) | Home::Part(w, _)) => {
            let p = &tree.g.weights[w as usize].path;
            (!p.is_empty()).then(|| PathSeg::dotted(p))
        }
        _ => None,
    });
    match (region, weight) {
        (Some(r), Some(w)) => format!("{r}:{w}@n{id}"),
        (Some(r), None) => format!("{r}@n{id}"),
        (None, Some(w)) => format!("{w}@n{id}"),
        (None, None) => format!("n{id}"),
    }
}
