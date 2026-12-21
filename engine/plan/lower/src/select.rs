//! Picks kernels for an entry: covers, then ops over values.

mod cover;
mod emit;
mod report;
mod trace;

use cover::{Cover, EDGE, reads};
use emit::Emit;
pub(crate) use emit::qsa_kept_order;
pub use emit::{QSA_SCREEN_TAG, qsa_screen_kept};
pub use report::{Rejection, Report};
use report::{finish_report, refusals, scan_cover};
pub use trace::report_to;

use crate::KernelRef;
use crate::cost::Device;
use crate::error::Uncovered;
use crate::form::{self, Load};
use crate::rule::{Read, Rule, linked};
use crate::tree::{T, Term, Tree, Wants};
use crate::{Error, Unsupported};
use crate::{KeptInfo, Share, pack_shape};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use tessera_graph::{DimName, Graph, NodeId};

/// A value some op writes, or the plan is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Val(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Home {
    Weight(u32),
    /// Part of a weight: codes, `suh` or `svh`.
    Part(u32, u8),
    Input(u32),
    /// Kept rows. `room` elements hold the longest context.
    Kept {
        index: u32,
        room: usize,
        info: KeptInfo,
    },
    /// Written by an op. Its buffer may be reused.
    Temp,
    /// Sub-slice of another value, `skip` elements in.
    Slice(Val, usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Value {
    /// Its element count.
    pub len: usize,
    pub home: Home,
    /// The zone it lies in.
    pub zone: u32,
    pub form: &'static dyn Load,
    /// A split weight's part on this rank.
    pub share: Option<Share>,
    pub dims: u8,
    pub shape: [u32; 4],
    /// Exact byte span when tighter than `form.bytes(len)`.
    pub bytes: Option<usize>,
}

impl Value {
    /// This value at `offset` in `buffer`.
    pub(crate) fn slot(&self, buffer: u32, offset: usize) -> crate::Slot {
        let (len, form, dims, shape) = (self.len, self.form, self.dims, self.shape);
        crate::Slot {
            buffer,
            offset,
            len,
            form,
            dims,
            shape,
        }
    }
}

/// One launch, before it has buffers.
#[derive(Clone, Debug, PartialEq)]
pub struct Op {
    pub kernel: KernelRef,
    /// The proposing rule.
    pub rule: &'static str,
    pub site: Option<String>,
    pub reads: Vec<Val>,
    pub write: Val,
    /// Extra values this launch also writes.
    pub also: Vec<Val>,
    /// Zeroed `u32` counter elements this launch uses.
    pub counters: usize,
    pub covers: Vec<NodeId>,
    pub zone: u32,
}

/// The kernels chosen for one entry, in traced order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Selected {
    pub values: Vec<Value>,
    pub ops: Vec<Op>,
    pub inputs: Vec<Val>,
    pub outputs: Vec<(Val, Vec<usize>)>,
    /// Outputs eligible for eager scheduling before trailing layers.
    pub early_outputs: Vec<Val>,
    /// Page table entries, when kept rows are paged.
    pub table: usize,
    /// Physical pages in the kept pool, when paged.
    pub pool_pages: usize,
    /// Secondary page table entries for dense index keys.
    pub index_table: usize,
    /// Physical pages in the dense index pool.
    pub index_pool_pages: usize,
    /// Peak zeroed `u32` counter elements across ops.
    pub counters: usize,
    /// Dynamic paged KV allocates one buffer per tensor.
    pub dynamic_kept: bool,
    /// Multi-step-entry graphs allocate one buffer per kept tensor.
    pub split_kept: bool,
    /// Rules that competed with another at some site.
    pub contested: BTreeSet<&'static str>,
    /// Rules with a fitting way at any node.
    pub offered: BTreeSet<&'static str>,
    /// Each rule's runnable ways, as the kernels they launch.
    pub ways: BTreeMap<&'static str, BTreeSet<Vec<&'static str>>>,
    /// Ranks that run together, and which this is.
    pub ranks: u32,
    pub rank: u32,
    /// Extra strip ordering edges `(before_op, after_op)`.
    pub strip_edges: Vec<(usize, usize)>,
    /// Ops strictly inside a strip region.
    pub strip_interior: Vec<bool>,
}

impl Selected {
    /// Underlying value of `v`, unwrapping any `Home::Slice`.
    pub(crate) fn base_val(&self, v: Val) -> Val {
        match self.values[v.0 as usize].home {
            Home::Slice(of, _) => of,
            _ => v,
        }
    }
}

/// Names node `t`, its root, and its refused rules.
fn uncovered(tree: &Tree, t: T, root: T, refused: Vec<Rejection>) -> Unsupported {
    let node = tree.node(t);
    Unsupported::Uncovered(Box::new(Uncovered {
        term: node.term.clone(),
        shape: node.shape.clone(),
        reads: node
            .args
            .iter()
            .map(|a| tree.node(*a).shape.clone())
            .collect(),
        under: (t != root).then(|| tree.node(root).term.clone()),
        refused,
    }))
}

/// Chooses kernels for `entry`, sized by `sizes`, costed by `device`.
pub fn select(
    g: &Graph,
    entry: usize,
    sizes: &[(DimName, u64)],
    device: &Device,
) -> Result<Selected, Error> {
    Ok(select_with(g, entry, Wants::ALL, sizes, &[], device, false)?.0)
}

/// With `upto` read at launch, and a report if `explain`.
pub(crate) fn select_with(
    g: &Graph,
    entry: usize,
    wants: Wants,
    sizes: &[(DimName, u64)],
    upto: &[DimName],
    device: &Device,
    explain: bool,
) -> Result<(Selected, Option<Report>), Error> {
    let rules = device.rules();
    linked(&rules)?;
    let (parts, rank) = (device.division(), device.rank);
    let mut tree = Tree::upto(
        g,
        entry,
        wants,
        sizes,
        upto,
        &device.stored_pins(g, sizes),
        device.kept,
        &parts,
        rank,
    )?
    .with_compute(device.compute);
    tree.config = device.config.clone();
    tree.chip = device.platform.arch.clone();
    tree.is_cuda = device.platform.backend == "cuda";
    tree.group_bytes = device.platform.limits.group_bytes;
    tree.favored = device.favored().map(str::to_owned);
    tree.barred = device.barred().to_vec();
    tree.scoped = device.scoped.clone();
    tree.knobs = match explain {
        true => device
            .knobs
            .for_plan_traced(tree.size(DimName::Rows), &tree.chip),
        false => device.knobs.for_plan(tree.size(DimName::Rows), &tree.chip),
    };
    tree.index_rings(crate::ring_chunk_cap(&device.knobs));
    tree.lanes = device.platform.limits.lanes;
    let backend = tessera_engine_settings::Backend::named(&device.platform.backend);
    // Devices without matrix tiles fall back to split lanes.
    let is_host = device.platform.backend == tessera_platform::platform::LowerPlatform::HOST;
    tree.tile_lanes = match (device.platform.tile().is_some(), is_host, backend) {
        (false, _, _) => 0,
        (true, true, _) => tree.lanes,
        (true, false, Some(b)) => tessera_codegen::tile_lanes(b, tree.lanes),
        (true, false, None) => tessera_codegen::TILE_LANES,
    };
    tree.kept_rows = device.kept_rows;
    tree.kept_alloc_rows = device.kept_alloc_rows;
    tree.index_rows = device.index_rows;
    let labels = (device.scoped() || !g.regions.is_empty()).then(|| crate::recipe::labels(g));
    if let Some(labels) = &labels {
        if device.scoped() {
            tree.computes = labels.iter().map(|l| device.compute_at(l)).collect();
        }
        if !device.scoped.is_empty() {
            tree.labels = labels.clone();
        }
    }
    let whole: Vec<&Rule> = rules
        .iter()
        .copied()
        .filter(|r| r.propose.regions())
        .collect();
    tree.end_regions(&whole);
    let nodes = (0..tree.len() as u32).map(T);
    let zone_count = if device.ranks.is_empty() {
        device.zones()
    } else {
        1
    };
    let has = |r: &&'static Rule| backend.is_none_or(|b| !r.propose.lacks().contains(&b));
    let gpu_rules: Vec<&'static Rule> = rules.iter().copied().filter(has).collect();
    let mut cover = Cover {
        tree: &tree,
        device,
        favorite: rules.iter().copied().find(|r| device.favors(r.name)),
        rules,
        gpu_rules,
        zone_count: zone_count as usize,
        best: (0..tree.len() * zone_count as usize)
            .map(|_| None)
            .collect(),
        wanted: vec![Vec::new(); tree.len()],
        bare: Vec::new(),
        streams: device.streams(tree.weight_bytes(&device.pins)),
        labels,
        priced: explain.then(HashMap::new),
        trace: trace::sink().map(|_| trace::Trace::default()),
        offered: BTreeSet::new(),
    };
    for (t, _) in &tree.outputs {
        cover.wanted[t.0 as usize].push(EDGE);
    }
    cover.solve_bottom_up();
    let knob_reads = if explain {
        tree.knobs.take_reads()
    } else {
        Vec::new()
    };
    // Roots get buffers. So does whatever a chosen cover reads.
    let mut own: Vec<Option<u32>> = vec![None; tree.len()];
    // A chosen cover computes the roots inside it.
    let mut absorbed = vec![false; tree.len()];
    for t in nodes.clone().rev().filter(|t| !tree.leaf(*t)) {
        if absorbed[t.0 as usize] {
            continue;
        }
        let live = tree.appends(t) || !cover.wanted[t.0 as usize].is_empty();
        let zone = match (tree.root(t), own[t.0 as usize]) {
            (true, _) if live => cover.settle(t),
            (true, _) => continue,
            (false, placed) => placed,
        };
        let Some(zone) = zone else {
            if tree.root(t) {
                let found = cover.uncovered(t);
                trace::write(&cover, entry, sizes, Some((found, t)));
                return Err(uncovered(&tree, found, t, refusals(&cover, found)).into());
            }
            continue;
        };
        own[t.0 as usize] = Some(zone);
        for r in cover.absorbed(t, zone) {
            absorbed[r.0 as usize] = true;
            own[r.0 as usize] = None;
        }
        for (r, z) in cover.below(t, zone) {
            match tree.root(r) {
                true => cover.wanted[r.0 as usize].push(zone),
                false => own[r.0 as usize] = Some(z),
            }
        }
    }
    let winners: Vec<Option<(&'static str, u32)>> = own
        .iter()
        .enumerate()
        .map(|(i, z)| {
            let z = (*z)?;
            let c = cover.get_best(T(i as u32), z)?;
            c.builtin.then_some((c.rule, z))
        })
        .collect();
    for (i, &z) in own.iter().enumerate() {
        let Some(zone) = z else { continue };
        let idx = i * cover.zone_count + zone as usize;
        if let Some(Some(choice)) = &mut cover.best[idx] {
            for d in &mut choice.drafts {
                if let Some((at, rule, fast)) = d.if_chosen.take()
                    && winners[at.0 as usize] == Some((rule, zone))
                {
                    d.kernel = fast;
                }
            }
        }
    }
    trace::write(&cover, entry, sizes, None);
    let scan = explain.then(|| scan_cover(&cover, &own));
    let mut e = Emit::with_labels(cover.labels.as_deref());
    e.out.dynamic_kept = tree.kept_alloc_rows.is_some();
    let steps = tree
        .g
        .entries
        .iter()
        .filter(|en| en.kind == tessera_graph::EntryKind::Step);
    e.out.split_kept = steps.count() > 1 || crate::tree::yoco_tail(tree.g, entry) > 0;
    e.out.offered = std::mem::take(&mut cover.offered);
    for (port, (len, shape, dtype)) in tree.ports.iter().enumerate() {
        let val = e.value(
            *len,
            Home::Input(port as u32),
            EDGE,
            tessera_codegen::form::of(*dtype),
            pack_shape(shape, *len),
        );
        e.out.inputs.push(val);
    }
    // In traced order, so equal graphs give equal plans.
    let mut vals: Vec<Option<Val>> = vec![None; tree.len()];
    for t in nodes {
        let n = tree.node(t);
        let val = |a: T| vals[a.0 as usize].expect("arguments come first");
        let made = match (&n.term, own[t.0 as usize]) {
            (Term::Leaf(Home::Input(port)), _) => e.out.inputs[*port as usize],
            (Term::Leaf(home), _) => {
                let len = tree.elements(t);
                let val = e.value(len, *home, EDGE, n.form, pack_shape(&n.shape, len));
                let share = tree.share(t);
                e.out.values[val.0 as usize].share = share;
                if let Home::Weight(w) = *home {
                    let weight = &tree.g.weights[w as usize].path;
                    // A widened slot keeps the size of its own form.
                    let stored = device.pins.form(weight).name() == n.form.name();
                    let path = tessera_graph::PathSeg::dotted(weight);
                    let mixed = device.pins.mixed_bytes(&path, share, &n.shape);
                    e.out.values[val.0 as usize].bytes = mixed.filter(|_| stored);
                }
                val
            }
            (_, None) => continue,
            _ if tree.alias(t) => val(n.args[0]),
            (Term::Op(tessera_graph::Op::Append(index)), Some(zone)) => {
                let idx = t.0 as usize * cover.zone_count + zone as usize;
                let choice = cover.best[idx].take().flatten();
                let choice = choice.expect("solved above");
                if choice.drafts.is_empty() {
                    if choice.offered.len() > 1 {
                        e.out.contested.extend(&choice.offered);
                    }
                    let args = [n.args[0], n.args[1], n.args[2]].map(val);
                    e.append(&tree, t, *index, args)?
                } else {
                    emit_choice(&mut e, &tree, t, choice, zone, Some(*index), &mut vals)?
                }
            }
            (_, Some(zone)) => {
                let idx = t.0 as usize * cover.zone_count + zone as usize;
                let choice = cover.best[idx].take().flatten();
                let choice = choice.expect("solved above");
                emit_choice(&mut e, &tree, t, choice, zone, None, &mut vals)?
            }
        };
        vals[t.0 as usize] = Some(made);
    }
    let mut cast = HashMap::new();
    for (idx, ((t, shape), &want)) in tree.outputs.iter().zip(&tree.output_forms).enumerate() {
        let val = vals[t.0 as usize].expect("outputs have values");
        let val = e.bring(val, EDGE);
        let val = *cast
            .entry((val, want.name()))
            .or_insert_with(|| e.as_form(val, want));
        if tree.early_outputs.get(idx).copied().unwrap_or(false) {
            e.out.early_outputs.push(val);
        }
        e.out.outputs.push((val, shape.clone()));
    }
    if let Some(favor) = device.required_favor()
        && !e.out.ops.iter().any(|op| op.rule == favor)
    {
        return Err(Error::FavoredUnused(favor.to_string()));
    }
    e.out.ranks = tree.parts.ranks() as u32;
    e.out.rank = tree.rank;
    let report = scan.map(|s| finish_report(s, &cover, &e.out, knob_reads));
    Ok((e.out, report))
}

/// Emits one chosen cover's drafts, optionally targeting kept rows.
fn emit_choice(
    e: &mut Emit<'_>,
    tree: &Tree,
    t: T,
    choice: cover::Choice,
    zone: u32,
    append: Option<u32>,
    vals: &mut [Option<Val>],
) -> Result<Val, Error> {
    if choice.offered.len() > 1 {
        e.out.contested.extend(&choice.offered);
    }
    for (rule, way) in choice.ways {
        let ways = e.out.ways.entry(rule).or_default();
        match way {
            cover::WayKernels::One(k) => {
                if !ways.contains(&[k][..]) {
                    ways.insert(vec![k]);
                }
            }
            cover::WayKernels::Many(ks) => {
                ways.insert(ks);
            }
        }
    }
    let n = tree.node(t);
    let covers = tree.covered_with(t, &reads(&choice.drafts), &cover::writes(&choice.drafts));
    let mut made: Vec<Val> = Vec::with_capacity(choice.drafts.len());
    let mut written = Vec::new();
    let last = choice.drafts.len() - 1;
    for (i, d) in choice.drafts.into_iter().enumerate() {
        let site = cover::graph_site(tree, e.labels, d.writes.unwrap_or(t));
        let mut args = Vec::with_capacity(d.reads.len());
        for r in &d.reads {
            args.push(match r {
                Read::Node(a) => vals[a.0 as usize].expect("arguments come first"),
                Read::Draft(at) => made[*at],
                Read::Kept(index) => e.kept(tree, *index)?,
            });
        }
        // The last launch writes the node's own type.
        let (form, shape) = match d.writes {
            Some(w) => {
                let node = tree.node(w);
                (node.form, pack_shape(&node.shape, d.len))
            }
            None if i == last => (n.form, pack_shape(&n.shape, d.len)),
            None => (form::F32_FORM, pack_shape(&[d.len], d.len)),
        };
        let target = match append {
            Some(index) if i == last => Some(e.kept(tree, index)?),
            _ => None,
        };
        let writes = d.writes;
        let also_nodes: Vec<T> = d.also.iter().map(|(w, _)| *w).collect();
        let also_specs: Vec<_> = d
            .also
            .iter()
            .map(|&(w, len)| {
                let node = tree.node(w);
                let kept = match node.term {
                    Term::Op(tessera_graph::Op::Append(index)) => Some(e.kept(tree, index)?),
                    _ => None,
                };
                Ok((len, node.form, pack_shape(&node.shape, len), kept))
            })
            .collect::<Result<_, Error>>()?;
        let (primary, extras) = e.op(
            d,
            choice.rule,
            Some(site.as_str()),
            args,
            &covers,
            zone,
            form,
            shape,
            &also_specs,
            target,
        );
        made.push(primary);
        if let Some(w) = writes {
            written.push((w, made[i]));
        }
        for (w, v) in also_nodes.into_iter().zip(extras) {
            written.push((w, v));
        }
    }
    let mut own = *made.last().expect("a rule proposes at least one launch");
    for (w, v) in written {
        match w == t {
            true => own = v,
            false => vals[w.0 as usize] = Some(v),
        }
    }
    Ok(own)
}
