//! Named composites: what a rule reads from one.

pub mod dflash_bridge;
pub mod gate_norm;
pub mod resid_gate;

use tessera_graph::{Graph, NodeId, Number, Region, body_hash, tap, value};
use tessera_lower::form::Load;
use tessera_lower::rule::{Declines, adopt};
use tessera_lower::{Compute, T, Tree};

#[doc(hidden)]
pub use tessera_lower::rule::scatter;

/// The composite, ports and values a rule reads.
#[derive(Clone, Copy, Debug)]
pub struct Want {
    /// The rule that reads the composite.
    pub rule: &'static str,
    pub name: &'static str,
    pub inputs: &'static [&'static str],
    pub outputs: &'static [&'static str],
    pub values: &'static [&'static str],
    /// Integer values, read from an op's count.
    pub counts: &'static [&'static str],
    /// Inside nodes, read as a `Tap`.
    pub taps: &'static [&'static str],
    /// Each `body_hash` the rule is verified against.
    pub bodies: &'static [u64],
    /// The registered trace of a composite outside the releases.
    pub source: Option<&'static str>,
}

impl Want {
    /// Why `body` is outside `bodies`, if it is.
    fn unverified(&self, body: u64) -> Option<String> {
        let (rule, name) = (self.rule, self.name);
        let why = format!("rule `{rule}` is not verified for body {body:#018x} of `{name}`");
        (!self.bodies.contains(&body)).then_some(why)
    }

    /// Value `name` of `r`, read as `kind` through `get`.
    fn read<X>(
        &self,
        (g, r): (&Graph, &Region),
        name: &str,
        (kind, get): (&str, fn(Number) -> Option<X>),
    ) -> Result<X, String> {
        let found = value(g, r, name)?;
        let (rule, composite) = (self.rule, self.name);
        get(found).ok_or_else(|| {
            format!(
                "rule `{rule}` wants value `{name}` of `{composite}` as a {kind}, found {found:?}"
            )
        })
    }
}

adopt! {
    /// Linked wants and one placeholder. Only `want!` names this.
    #[doc(hidden)]
    pub static RAW_WANTS: All<Want>, key |w| format!("{} reads {}", w.rule, w.name);
}

/// Every want a rule linked into this binary.
pub fn wants() -> impl Iterator<Item = &'static Want> {
    RAW_WANTS.iter().filter(|w| !w.rule.is_empty())
}

/// Declares a `Want` constant and registers it.
#[macro_export]
macro_rules! want {
    (
        $(#[$meta:meta])*
        $vis:vis const $id:ident = $rule:literal reads $name:literal {
            inputs: [$($input:literal),* $(,)?],
            outputs: [$($output:literal),* $(,)?],
            values: [$($value:literal),* $(,)?],
            $(counts: [$($count:literal),* $(,)?],)?
            $(taps: [$($tap:literal),* $(,)?],)?
            $(source: $source:literal,)?
            bodies: [$($body:expr),* $(,)?] $(,)?
        }
    ) => {
        $(#[$meta])*
        $vis const $id: $crate::Want = $crate::Want {
            rule: $rule,
            name: $name,
            inputs: &[$($input),*],
            outputs: &[$($output),*],
            values: &[$($value),*],
            counts: &[$($($count),*)?],
            taps: &[$($($tap),*)?],
            bodies: &[$($body),*],
            source: [$(Some($source),)? None][0],
        };
        const _: () = {
            $crate::scatter! {
                #[scatter($crate::RAW_WANTS)]
                static WANT: $crate::Want = $id;
            }
        };
    };
}

want! {
    /// A link section must hold one entry.
    const PLACEHOLDER = "" reads "" {
        inputs: [],
        outputs: [],
        values: [],
        bodies: [],
    }
}

const FLOAT: (&str, fn(Number) -> Option<f32>) = ("float", Number::float);
const COUNT: (&str, fn(Number) -> Option<u64>) = ("count", Number::count);

/// A rule's view of one tapped inside node.
#[derive(Clone, Debug)]
pub struct Tap {
    /// How its elements are stored.
    pub form: &'static dyn Load,
    /// Each axis at the plan's largest size.
    pub shape: Vec<usize>,
}

/// A named composite met at its last output.
#[derive(Clone, Debug)]
pub struct Named<const I: usize, const O: usize, const V: usize, const C: usize, const P: usize> {
    /// One node per wanted input, in the want's order.
    pub inputs: [T; I],
    /// One node per wanted output, in the want's order.
    pub outputs: [T; O],
    /// One value per wanted value, in the want's order.
    pub values: [f32; V],
    /// One count per wanted count, in the want's order.
    pub counts: [u64; C],
    /// One view per wanted tap, in the want's order.
    pub taps: [Tap; P],
    /// The precision all its nodes share, if one.
    pub compute: Option<Compute>,
    /// The listed body hash it has.
    pub body: u64,
}

fn place(want: &Want, kind: &str, declared: &[String], name: &str) -> usize {
    let lost = || panic!("composite `{}` does not declare {kind} `{name}`", want.name);
    declared.iter().position(|d| d == name).unwrap_or_else(lost)
}

fn must<X>(read: Result<X, String>) -> X {
    read.unwrap_or_else(|why| panic!("{why}"))
}

fn sized<X, const N: usize>(want: &Want, kind: &str, found: Vec<X>) -> [X; N] {
    let name = want.name;
    let lost = |_| panic!("the rule reads {N} {kind} of `{name}`");
    found.try_into().unwrap_or_else(lost)
}

impl<const I: usize, const O: usize, const V: usize, const C: usize, const P: usize>
    Named<I, O, V, C, P>
{
    /// The composite `want` names, met at `at`.
    pub fn find(tree: &Tree, at: T, want: &Want) -> Option<Self> {
        let regions = tree.regions_at(at).iter().map(|&i| &tree.g.regions[i]);
        let (region, named) = regions
            .filter_map(|r| Some((r, r.named.as_ref()?)))
            .find(|(_, n)| n.name == want.name)?;
        // Inside nodes lower an unlisted or changed body.
        if !want.bodies.contains(&named.body) || body_hash(tree.g, region) != named.body {
            return None;
        }
        let node = |ids: &[NodeId], kind: &str, declared: &[String], name: &str| {
            tree.of(ids[place(want, kind, declared, name)])
        };
        let inputs = want.inputs.iter();
        let inputs = inputs.map(|n| node(&region.inputs, "input", &named.inputs, n));
        let outputs = want.outputs.iter();
        let outputs = outputs.map(|n| node(&region.outputs, "output", &named.outputs, n));
        let (inputs, outputs): (Option<Vec<T>>, Option<Vec<T>>) =
            (inputs.collect(), outputs.collect());
        let at = (tree.g, region);
        let values = want.values.iter().map(|n| must(want.read(at, n, FLOAT)));
        let counts = want.counts.iter().map(|n| must(want.read(at, n, COUNT)));
        let (values, counts): (Vec<f32>, Vec<u64>) = (values.collect(), counts.collect());
        let mut taps = Vec::new();
        for name in want.taps {
            let t = tree.of(must(tap(tree.g, region, name)))?;
            let node = tree.node(t);
            taps.push(Tap {
                form: node.form,
                shape: node.shape.clone(),
            });
        }
        Some(Self {
            inputs: sized(want, "inputs", inputs?),
            outputs: sized(want, "outputs", outputs?),
            values: sized(want, "values", values),
            counts: sized(want, "counts", counts),
            taps: sized(want, "taps", taps),
            compute: compute_in(tree, region),
            body: named.body,
        })
    }
}

/// The anchor of the one `want` inside `outer` at `at`.
pub fn nested(tree: &Tree, at: T, outer: &Want, want: &Want) -> Option<T> {
    let named = |r: &&Region, name: &str| r.named.as_ref().is_some_and(|n| n.name == name);
    let mut regions = tree.regions_at(at).iter().map(|&i| &tree.g.regions[i]);
    let outer = regions.find(|r| named(r, outer.name))?;
    let inside = tree.g.regions.iter();
    let mut inside =
        inside.filter(|r| outer.start <= r.start && r.end <= outer.end && named(r, want.name));
    let (one, None) = (inside.next()?, inside.next()) else {
        return None;
    };
    tree.anchor(one)
}

/// Why no release or named source declares `want`.
pub fn undeclared(want: &Want, release: &[&Graph], sources: &[(&str, &Graph)]) -> Option<String> {
    let lost = unmet(want, release);
    let Some(source) = want.source else {
        return lost;
    };
    let (rule, name) = (want.rule, want.name);
    if lost.is_none() {
        return Some(format!(
            "rule `{rule}`: a release declares `{name}`; remove source `{source}`"
        ));
    }
    let Some((_, graph)) = sources.iter().find(|(known, _)| *known == source) else {
        return Some(format!(
            "rule `{rule}` names source `{source}`, which no model registers"
        ));
    };
    unmet(want, &[graph])
}

/// Why no region of `graphs` meets `want`, if none does.
pub fn unmet(want: &Want, graphs: &[&Graph]) -> Option<String> {
    let regions = graphs
        .iter()
        .flat_map(|g| g.regions.iter().map(move |r| (*g, r)));
    let mut named = regions
        .filter_map(|at| Some((at, at.1.named.as_ref()?)))
        .filter(|(_, n)| n.name == want.name)
        .peekable();
    if named.peek().is_none() {
        return Some(format!(
            "the models do not declare composite `{}`",
            want.name
        ));
    }
    for (at, n) in named {
        if let Some(why) = want.unverified(n.body) {
            return Some(why);
        }
        let values: Vec<String> = n.values.iter().map(|v| v.name.clone()).collect();
        let taps: Vec<String> = n.taps.iter().map(|p| p.name.clone()).collect();
        let sides = [
            ("tap", want.taps, &taps),
            ("input", want.inputs, &n.inputs),
            ("output", want.outputs, &n.outputs),
            ("value", want.values, &values),
            ("value", want.counts, &values),
        ];
        for (kind, wanted, declared) in sides {
            if let Some(lost) = wanted.iter().find(|w| !declared.iter().any(|d| d == *w)) {
                let name = want.name;
                return Some(format!(
                    "composite `{name}` does not declare {kind} `{lost}`"
                ));
            }
        }
        let floats = want.values.iter().map(|v| want.read(at, v, FLOAT).err());
        let counts = want.counts.iter().map(|v| want.read(at, v, COUNT).err());
        if let Some(why) = floats.chain(counts).flatten().next() {
            return Some(why);
        }
    }
    None
}

/// One line per named region a rule declines here.
fn declined(tree: &Tree, runs: &dyn Fn(&str) -> bool) -> Vec<String> {
    let mut lines = Vec::new();
    for region in &tree.g.regions {
        let (Some(named), Some(_)) = (&region.named, tree.anchor(region)) else {
            continue;
        };
        let wants: Vec<_> = wants()
            .filter(|w| w.name == named.name && runs(w.rule))
            .collect();
        if wants.is_empty() {
            continue;
        }
        let node = region.outputs.iter().max().expect("an anchored region").0;
        let (name, stored, found) = (&named.name, named.body, body_hash(tree.g, region));
        if found != stored {
            lines.push(format!(
                "`{name}` at node {node}: body changed after trace: stored {stored:#018x}, found {found:#018x}"
            ));
        }
        for want in wants.iter().filter(|w| !w.bodies.contains(&stored)) {
            let rule = want.rule;
            lines.push(format!(
                "rule `{rule}` declined `{name}` at node {node}: body {stored:#018x} is unverified"
            ));
        }
    }
    lines
}

/// The precision all of `region`'s nodes share, if one.
fn compute_in(tree: &Tree, region: &Region) -> Option<Compute> {
    let ids = (region.start.0..region.end.0).filter_map(|i| tree.of(NodeId(i)));
    let mut computes = ids.map(|t| tree.compute_at(t));
    let first = computes.next()?;
    computes.all(|c| c == first).then_some(first)
}

scatter! {
    #[scatter(tessera_lower::rule::DECLINES)]
    static SCAN: Declines = declined;
}
