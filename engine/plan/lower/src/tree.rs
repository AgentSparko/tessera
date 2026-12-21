//! An entry as trees: values with one reader join it.

mod own;
mod pin;

use crate::Extent;
use crate::Share;
use crate::form::{F32_FORM, Load, Pins};
use crate::kernels::MapStage;
use crate::recipe::{Compute, Knobs};
use crate::rule::Rule;
use crate::select::Home;
use crate::sites::Pattern;
use crate::{Error, Size, Unsupported};
pub(crate) use own::{kept_flags, sliding_ring_window};
pub use own::{sliding_ring, sliding_ring_slack};
pub use pin::yoco_tail;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use tessera_codegen::kept::Layout;
use tessera_graph::{
    Composite, DType, DimName, Graph, NodeId, Op, Parts, Placement, Region, Role, Select, Shape,
    Stage, View,
};

/// Max rows per launch a sliding ring reserves.
pub const RING_CHUNK: usize = 2048;

/// Entry outputs a launch reads, and whether logits screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Wants(pub u32, pub bool);

/// A node of the view. Arguments come before their readers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct T(pub u32);

/// A view node's computation.
#[derive(Clone, Debug, PartialEq)]
pub enum Term {
    /// A weight or an input, there before any launch.
    Leaf(Home),
    /// One stage of a row.
    Stage(Stage),
    /// Any other op, unchanged from the graph.
    Op(Op),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub term: Term,
    pub args: Vec<T>,
    /// Each axis at the plan's largest size.
    pub shape: Vec<usize>,
    /// Each axis, with runtime dimensions kept symbolic.
    pub extents: Vec<Extent>,
    /// How its elements are stored.
    pub form: &'static dyn Load,
    /// The graph node it came from.
    pub from: NodeId,
}

impl Node {
    pub(crate) fn new(
        term: Term,
        args: Vec<T>,
        (shape, extents): (Vec<usize>, Vec<Extent>),
        form: &'static dyn Load,
        from: NodeId,
    ) -> Self {
        Self {
            term,
            args,
            shape,
            extents,
            form,
            from,
        }
    }
}

/// A dimension's size among `sizes`.
pub(crate) fn lookup(sizes: &[(DimName, u64)], name: DimName) -> Option<u64> {
    sizes.iter().find(|(n, _)| *n == name).map(|(_, v)| *v)
}

/// The nodes an entry needs, with their sizes and readers.
pub struct Tree<'a> {
    pub g: &'a Graph,
    nodes: Vec<Node>,
    input_scales: Arc<BTreeMap<String, f32>>,
    /// Per node: product of `node.shape`.
    elements: Vec<usize>,
    /// Per node: how many arguments and outputs name it.
    readers: Vec<u32>,
    /// CSR consumer index (`use_off`, `use_dst`).
    use_off: Vec<u32>,
    use_dst: Vec<T>,
    /// Per node: whether the node is an entry output.
    is_output: Vec<bool>,
    /// Per node: whether the value must have its own buffer.
    roots: Vec<bool>,
    /// The entry's outputs, with each one's graph shape.
    pub outputs: Vec<(T, Vec<usize>)>,
    /// Pinned storage form for each entry output slot.
    pub(crate) output_forms: Vec<&'static dyn Load>,
    /// Whether each output finishes early before trailing layers.
    pub(crate) early_outputs: Vec<bool>,
    /// Gather stages whose wire stays f32 for masked top-k.
    f32_wires: Vec<T>,
    /// Elements, shape and type of each input port.
    pub ports: Vec<(usize, Vec<usize>, DType)>,
    /// The sizes this tree was viewed at.
    pub(crate) sizes: Vec<(DimName, u64)>,
    /// Where kept rows lie.
    pub kept: &'static dyn Layout,
    /// Pinned storage form for kept KV caches.
    pub kept_form: &'static dyn Load,
    /// Per-kept resolved storage forms across all entries.
    pub(crate) kept_forms: Vec<&'static dyn Load>,
    /// Shared paged KV row capacity across all slots.
    pub kept_rows: Option<usize>,
    /// Current physical paged KV rows when growing dynamically.
    pub kept_alloc_rows: Option<usize>,
    /// Split `(kv_vram_rows, index_vram_rows)` for sparse MLA models.
    pub index_rows: Option<(usize, usize)>,
    /// Operand precision for matrix-unit kernels.
    pub compute: Compute,
    /// Quantized matmul activation preferences (`dense` and `moe`).
    pub act_dtypes: tessera_kernel_registry::form::ActDtypes,
    /// Spot precision per graph node, when any spot sets one.
    pub(crate) computes: Vec<Option<Compute>>,
    /// Kernel shape values the recipe set.
    pub knobs: Knobs,
    /// Shared memory limit per thread group on the platform.
    pub group_bytes: usize,
    pub(crate) is_cuda: bool,
    pub(crate) favored: Option<String>,
    pub(crate) barred: Vec<String>,
    pub(crate) scoped: Vec<crate::recipe::Scoped>,
    pub(crate) labels: Vec<String>,
    /// The platform's architecture name, such as `sm_100`.
    pub chip: String,
    /// Threads per SIMD group on the platform.
    pub lanes: usize,
    /// Lanes a tile kernel can run with on the platform.
    pub tile_lanes: usize,
    /// Model config JSON for runtime rules.
    pub config: Option<String>,
    /// How split axes divide, and which part this plan is.
    pub(crate) parts: Parts,
    pub(crate) rank: u32,
    /// Per node: the part of a split weight loaded here.
    shares: Vec<Option<Share>>,
    /// Per graph node: the tree node holding its value.
    at: Vec<Option<T>>,
    /// Per node: a region output a region rule claims.
    ends: Vec<bool>,
    /// Graph region indices anchored at each tree node.
    regions_at: HashMap<T, Vec<usize>>,
    /// First append node for each kept tensor.
    kept_appends: Vec<Option<T>>,
    /// Whether each kept tensor feeds only picked attention.
    sparse_kept: Vec<bool>,
    /// Sliding-window ring capacity for each kept tensor, if smaller.
    kept_rings: Vec<Option<usize>>,
    /// Each screened weight's BF16 rows leaf and INT4 records leaf.
    screens: Vec<(T, T)>,
    /// Sole logits matmul node lowered to screened bounds.
    screen_node: Option<T>,
}

/// Rows that lower to `Map`. Other stages lower unfused.
macro_rules! map_stages {
    ($(
        $(#[$m:meta])*
        $name:ident
        $(($tb:ident: $tty:ty = $ts:expr))?
        $({$($(#[$fm:meta])* $f:ident: $fty:ty = $fs:expr),* $(,)?})?
        $(as $method:ident)?
        => $lower:tt {$($col:tt)*}
    )*) => {
        pub(crate) fn map_stage(s: &Stage) -> Option<MapStage> {
            $(map_arm!($lower, s, $name [$(($tb))? $({$($f),*})?]);)*
            None
        }
    };
}

macro_rules! map_arm {
    (Map, $s:ident, $name:ident [$($bind:tt)*]) => {
        if let Stage::$name $($bind)* = *$s {
            return Some(MapStage::$name $($bind)*);
        }
    };
    ($lower:tt, $($skip:tt)*) => {};
}

tessera_graph::stages!(map_stages);

/// Which graph nodes lie inside a MoE region.
fn moe_nodes(g: &Graph) -> Vec<bool> {
    let mut mask = vec![false; g.nodes.len()];
    for region in &g.regions {
        if region.kind == Composite::Moe {
            for slot in &mut mask[region.start.0 as usize..region.end.0 as usize] {
                *slot = true;
            }
        }
    }
    mask
}

/// Which nodes the outputs depend on.
fn needed(g: &Graph, outputs: &[usize]) -> Vec<bool> {
    let mut needed = vec![false; g.nodes.len()];
    for &o in outputs {
        needed[o] = true;
    }
    for i in (0..g.nodes.len()).rev() {
        if needed[i] {
            for a in &g.nodes[i].args {
                needed[a.0 as usize] = true;
            }
        }
    }
    needed
}

/// Whether `ids` is a causal `top_k` covering every key.
fn all_causal(tree: &Tree, args: &[T]) -> bool {
    let [_, k, _, _, positions, ids] = *args else {
        return false;
    };
    let Some(&most) = tree.node(k).shape.get(1) else {
        return false;
    };
    let top = tree.node(ids);
    if !matches!(
        top.term,
        Term::Op(Op::Select(tessera_graph::Select::TopK { .. }))
    ) {
        return false;
    }
    if !top.shape.last().is_some_and(|&picks| most <= picks) {
        return false;
    }
    let seen = tree.node(top.args[0]);
    matches!(seen.term, Term::Stage(Stage::Causal))
        && seen.shape.last() == Some(&most)
        && seen.args.get(1) == Some(&positions)
}

/// Each axis of `s`, fixed or affine in `upto`.
fn sized(
    g: &Graph,
    sizes: &[(DimName, u64)],
    upto: &[DimName],
    s: &Shape,
) -> Result<Vec<Extent>, Error> {
    // `e` with `vary` at `value`, other sizes as given.
    let at = |e: &tessera_graph::DimExpr, vary: DimName, value: u64| {
        let size = |name| match name == vary {
            true => Some(value),
            false => lookup(sizes, name),
        };
        e.value(&g.dims, &size).map(|v| v as i64)
    };
    let most = |e: &tessera_graph::DimExpr| {
        let size = |name| lookup(sizes, name);
        e.value(&g.dims, &size).map(|n| n as usize)
    };
    let dim = |e: &tessera_graph::DimExpr| -> Option<Extent> {
        let most = most(e)?;
        let mut runtime = None;
        for name in upto {
            let (v0, v1, v2) = (at(e, *name, 0)?, at(e, *name, 1)?, at(e, *name, 2)?);
            if v0 == v1 && v1 == v2 {
                continue;
            }
            // At most one runtime dimension, entering linearly.
            let (mul, add) = (v1 - v0, v0);
            if v2 - v1 != mul || mul < 0 || runtime.is_some() {
                return None;
            }
            runtime = Some(Extent::Dim {
                name: *name,
                mul: mul as usize,
                add,
                most,
            });
        }
        Some(runtime.unwrap_or(Extent::Fixed(most)))
    };
    let all: Option<Vec<Extent>> = s.0.iter().map(dim).collect();
    all.ok_or_else(|| Size::Shape(s.clone()).into())
}

impl<'a> Tree<'a> {
    /// How this launch treats recurrent state.
    pub fn keeping(&self) -> crate::Keeping {
        match self.size(crate::PEEK) {
            Some(_) => crate::Keeping::Peeks,
            None => crate::Keeping::Stores,
        }
    }

    /// Views `entry` at these sizes, one node per row stage.
    pub fn new(
        g: &'a Graph,
        entry: usize,
        sizes: &[(DimName, u64)],
        pins: &Pins,
        kept: &'static dyn Layout,
    ) -> Result<Self, Error> {
        let parts = &Parts::even(1);
        Self::upto(g, entry, Wants::ALL, sizes, &[], pins, kept, parts, 0)
    }

    /// The same, `upto` read at launch, as `rank` of `parts`.
    #[allow(clippy::too_many_arguments, reason = "one view, every way it varies")]
    pub fn upto(
        g: &'a Graph,
        entry: usize,
        wants: Wants,
        sizes: &[(DimName, u64)],
        upto: &[DimName],
        pins: &Pins,
        kept: &'static dyn Layout,
        parts: &Parts,
        rank: u32,
    ) -> Result<Self, Error> {
        let Some(e) = g.entries.get(entry) else {
            return Err(Unsupported::Entry(entry).into());
        };
        if e.outputs.len() > 31 && !matches!(wants, Wants::ALL | Wants::NONE | Wants::EARLY) {
            return Err(Unsupported::Wants(entry).into());
        }
        let wanted = e.outputs.iter().enumerate().filter(|(i, _)| wants.has(*i));
        let outputs: Vec<usize> = wanted.clone().map(|(_, o)| o.node.0 as usize).collect();
        let all: Vec<usize> = e.outputs.iter().map(|o| o.node.0 as usize).collect();
        let full = match all.is_empty() {
            true => pin::entry_owned(g, entry),
            false => needed(g, &all),
        };
        let mut roots = outputs.clone();
        if wants == Wants::EARLY {
            roots.extend(pin::early_keeps(g, &full));
        } else if wants.0 != u32::MAX {
            // Keep every append a full launch would make.
            roots.extend((0..g.nodes.len()).filter(|&i| {
                full[i]
                    && (g.nodes[i].op.keeps()
                        || matches!(g.nodes[i].op, Op::Qsa(q) if q.block_cache.is_some()))
            }));
        }
        let needed = match wants.0 == u32::MAX {
            true => full.clone(),
            false => needed(g, &roots),
        };
        let base_pins = pins;
        let labels = (!pins.spots.is_empty()).then(|| crate::recipe::labels(g));
        let mut spotted: HashMap<&str, Pins> = HashMap::new();
        let (roles, role_clash, post_f32) =
            pin::output_roles(g, entry, base_pins, labels.as_deref(), &mut spotted);
        let in_moe = moe_nodes(g);
        let exact = pin::exact_f32(g);
        let masked_topk = pin::masked_topk_f32(g, &full, parts.ranks());
        let is_quant = |f: &'static dyn Load| matches!(f.name(), "int4" | "nvfp4");
        let wants_int4 =
            is_quant(pins.kept) || pins.spots.iter().any(|s| s.kept.is_some_and(is_quant));
        let mla_int4 = if wants_int4 {
            own::mla_int4_plan(g, sizes, entry, &needed)
        } else {
            own::MlaInt4Plan::default()
        };
        let kept_forms = pin::kept_forms(g, base_pins, labels.as_deref(), &mut spotted, &mla_int4);
        let mut tree = Tree {
            g,
            input_scales: pins.input_scales.clone(),
            nodes: Vec::with_capacity(g.nodes.len()),
            elements: Vec::with_capacity(g.nodes.len()),
            readers: Vec::new(),
            use_off: Vec::new(),
            use_dst: Vec::new(),
            is_output: Vec::new(),
            roots: Vec::new(),
            outputs: Vec::new(),
            output_forms: Vec::new(),
            early_outputs: Vec::new(),
            f32_wires: Vec::new(),
            ports: Vec::new(),
            sizes: sizes.to_vec(),
            kept,
            kept_form: pins.kept,
            act_dtypes: pins.act_dtypes,
            kept_forms,
            kept_rows: None,
            kept_alloc_rows: None,
            index_rows: None,
            compute: Compute::default(),
            computes: Vec::new(),
            knobs: Knobs::default(),
            group_bytes: usize::MAX,
            is_cuda: false,
            favored: None,
            barred: Vec::new(),
            scoped: Vec::new(),
            labels: Vec::new(),
            chip: String::new(),
            lanes: crate::module::LANES,
            tile_lanes: tessera_codegen::TILE_LANES,
            config: None,
            parts: parts.clone(),
            rank,
            shares: Vec::with_capacity(g.nodes.len()),
            at: Vec::new(),
            ends: Vec::new(),
            regions_at: HashMap::new(),
            kept_appends: Vec::new(),
            sparse_kept: Vec::new(),
            kept_rings: Vec::new(),
            screens: Vec::new(),
            screen_node: None,
        };
        for port in &e.inputs {
            let extents = sized(g, sizes, upto, &port.ty.shape)?;
            let shape: Vec<usize> = extents.iter().map(Extent::most).collect();
            let len = shape.iter().product();
            tree.ports.push((len, shape, port.ty.dtype));
        }
        // Each graph node's value, as a view node.
        let mut at: Vec<Option<T>> = vec![None; g.nodes.len()];
        // A rotated weight's leaves: codes, `suh`, `svh`.
        let mut turned: Vec<Option<[T; 3]>> = vec![None; g.nodes.len()];
        // Sliced views of replicated nodes for owned readers.
        let mut sliced: HashMap<(T, usize, usize), T> = HashMap::new();
        for i in (0..g.nodes.len()).filter(|i| needed[*i]) {
            let pins = pin::pins_for(i, base_pins, labels.as_deref(), &mut spotted);
            let n = &g.nodes[i];
            let mut extents = sized(g, sizes, upto, &n.ty.shape)?;
            let share = own::split_extents(n, &mut extents, parts, rank)?;
            let full_row = extents.first().copied();
            own::own_extents(n, &mut extents, parts, rank)?;
            let shape: Vec<usize> = extents.iter().map(Extent::most).collect();
            let from = NodeId(i as u32);
            let missing = || Error::from(Unsupported::Unread { node: i });
            let args: Result<Vec<T>, Error> =
                (n.args.iter().map(|a| at[a.0 as usize].ok_or_else(missing))).collect();
            let mut args = args?;
            if !matches!(&n.op, Op::Row(_))
                || n.args.first().is_some_and(
                    |a| matches!(g.node(*a).ty.placement, Placement::Owned { axis } if axis > 0),
                )
            {
                own::slice_owned_args(&mut tree, g, n, &mut args, &mut sliced);
            }
            own::slice_matmul_k(&mut tree, g, n, &mut args);
            own::slice_bias_heads(&mut tree, g, n, &mut args);
            let form = match &n.op {
                Op::Weight(w) => base_pins.form(&g.weights[*w as usize].path),
                Op::Input { .. } => tessera_codegen::form::of(n.ty.dtype),
                Op::View(View::Reshape(_)) => tree.node(args[0]).form,
                _ if !n.ty.dtype.is_float() => tessera_codegen::form::of(n.ty.dtype),
                Op::Append(k) if matches!(pins.kept.name(), "int4" | "nvfp4") => {
                    pin::kept_quant(&mla_int4, *k, pins.kept)
                }
                Op::Append(_) => pins.kept,
                _ if exact[i] || role_clash[i] => F32_FORM,
                Op::Mask(_) | Op::View(_) | Op::Select(Select::Gather | Select::Take)
                    if masked_topk[i].is_some() =>
                {
                    F32_FORM
                }
                Op::View(View::Concat) if n.ty.placement == Placement::Partial => {
                    let f = tree.node(args[0]).form;
                    let same = |&a| tree.node(a).form.name() == f.name();
                    if args.iter().all(same) { f } else { F32_FORM }
                }
                Op::View(View::Slice { .. }) if roles[i].is_none() => match tree.node(args[0]) {
                    s if s.term == Term::Stage(Stage::AllReduce) => s.form,
                    _ => pin::pinned_form(pins, &n.op, None, None, in_moe[i]),
                },
                op => pin::pinned_form(pins, op, None, roles[i], in_moe[i]),
            };
            // Kernels read whole blocks, so a row holds whole ones.
            let split = matches!(n.ty.placement, Placement::Split { .. })
                && !matches!(
                    &n.op,
                    Op::View(View::Reshape(_)) | Op::Weight(_) | Op::Input { .. }
                );
            let form = match &n.op {
                Op::Row(_) => form,
                _ => pin::fit_align(form, &shape, split, n.ty.dtype.is_float(), i)?,
            };
            let rotated = |a: &NodeId| turned[a.0 as usize].is_some();
            let read = |(j, a): (usize, &NodeId)| rotated(a) && (n.op != Op::Matmul || j != 1);
            if n.args.iter().enumerate().any(read) {
                return Err(Unsupported::Turned { node: i }.into());
            }
            if let (Op::Weight(w), Some(screen)) = (&n.op, form.screen()) {
                at[i] = Some(tree.screened(*w, (&shape, &extents), share, screen, from)?);
                continue;
            }
            if let (Op::Weight(w), Some(codes)) = (&n.op, form.codes()) {
                let parts = tree.turned(*w, (&shape, &extents), share, form, codes, from)?;
                at[i] = Some(parts[0]);
                turned[i] = Some(parts);
                continue;
            }
            let weight = n.args.get(1).filter(|_| n.op == Op::Matmul);
            if let Some(parts) = weight.and_then(|w| turned[w.0 as usize]) {
                at[i] = Some(tree.turn(args[0], parts, (&shape, &extents), form, from));
                continue;
            }
            let int4_active =
                (mla_int4.has_mla_kept || mla_int4.has_gqa_rot) && pins.kept.name() == "int4";
            if int4_active {
                if mla_int4.rot_arg0[i] {
                    args[0] = tree.add_hadamard(args[0], from);
                } else if mla_int4.rot_prefix_arg0[i] {
                    args[0] = tree.rotate_mla(args[0], from);
                }
            }
            let bypass = matches!(
                &n.op,
                Op::Attend(a) if a.ragged && a.picked && !a.tree && a.mask == tessera_graph::Mask::Causal
            ) && all_causal(&tree, &args);
            let mut push = |term: Term, args: Vec<T>, node_form: &'static dyn Load| {
                let (shape, extents) = (shape.clone(), extents.clone());
                let node = Node::new(term, args, (shape, extents), node_form, from);
                tree.add(node, share.filter(|_| matches!(n.op, Op::Weight(_))))
            };
            let mut built = match &n.op {
                Op::Input { entry: e, port } if *e as usize == entry => {
                    push(Term::Leaf(Home::Input(*port)), args, form)
                }
                Op::Weight(w) => push(Term::Leaf(Home::Weight(*w)), args, form),
                Op::Input { .. } => return Err(Unsupported::EntryInput.into()),
                Op::Row(r) => pin::lower_row(
                    &mut tree,
                    g,
                    i,
                    r,
                    &args,
                    (&shape, &extents),
                    full_row,
                    (
                        pins,
                        roles[i],
                        role_clash[i],
                        masked_topk[i],
                        exact[i] || post_f32[i],
                        in_moe[i],
                    ),
                    &mut sliced,
                )?,
                Op::Attend(a) if bypass => {
                    let mut plain = a.clone();
                    plain.picked = false;
                    let mut kept = args[..5].to_vec();
                    let extra = [a.sinks_arg(), a.rel_bias_arg(), a.slot_bias_arg()];
                    for i in extra.into_iter().flatten() {
                        kept.push(args[i]);
                    }
                    push(Term::Op(Op::Attend(plain)), kept, form)
                }
                op => push(Term::Op(op.clone()), args, form),
            };
            if int4_active {
                if mla_int4.rot_out[i] {
                    built = tree.add_hadamard(built, from);
                } else if mla_int4.rot_prefix_out[i] {
                    built = tree.rotate_mla(built, from);
                }
            }
            at[i] = Some(built);
        }
        tree.at = at;
        for (i, r) in g.regions.iter().enumerate() {
            if let Some(t) = tree.anchor(r) {
                tree.regions_at.entry(t).or_default().push(i);
            }
        }
        let len = tree.nodes.len();
        (tree.ends, tree.readers, tree.is_output) =
            (vec![false; len], vec![0; len], vec![false; len]);
        for n in &tree.nodes {
            for a in &n.args {
                tree.readers[a.0 as usize] += 1;
            }
        }
        (tree.use_off, tree.use_dst) = pin::build_users(&tree.nodes, &tree.readers);
        tree.index_kept();
        for (_, out) in wanted {
            let o = out.node.0 as usize;
            let t = tree.at[o].expect("outputs are needed");
            (tree.readers[t.0 as usize], tree.is_output[t.0 as usize]) =
                (tree.readers[t.0 as usize] + 1, true);
            let shape = sized(g, sizes, upto, &g.nodes[o].ty.shape)?;
            let ps = (base_pins, labels.as_deref(), &spotted);
            let f = pin::output_form(&tree, out, &role_clash, &masked_topk, &exact, ps)?;
            tree.outputs
                .push((t, shape.iter().map(Extent::most).collect()));
            tree.output_forms.push(f);
            tree.early_outputs.push(out.role == Role::Taps);
        }
        if tree.outputs.len() <= 1 {
            tree.early_outputs.clear();
        }
        tree.roots = (0..len)
            .map(|i| {
                let t = T(i as u32);
                tree.leaf(t) || tree.appends(t) || tree.readers[i] > 1 || tree.is_output[i]
            })
            .collect();
        if wants.is_screened() {
            let logits: Vec<T> = e
                .outputs
                .iter()
                .enumerate()
                .filter(|(i, o)| wants.has(*i) && o.role == Role::Logits)
                .filter_map(|(_, o)| tree.at[o.node.0 as usize])
                .collect();
            if let [t] = logits[..]
                && tree.readers[t.0 as usize] == 1
                && tree.node(t).term == Term::Op(Op::Matmul)
            {
                tree.screen_node = Some(t);
            }
        }
        Ok(tree)
    }

    /// Matrix-unit precision at `t`, with spot overrides.
    pub fn compute_at(&self, t: T) -> Compute {
        let from = self.node(t).from.0 as usize;
        self.computes
            .get(from)
            .copied()
            .flatten()
            .unwrap_or(self.compute)
    }

    /// The same tree, with matrix-unit precision `compute`.
    pub(crate) fn with_compute(mut self, compute: Compute) -> Self {
        self.compute = compute;
        self
    }

    pub(crate) fn add(&mut self, node: Node, share: Option<Share>) -> T {
        self.elements.push(node.shape.iter().product());
        self.nodes.push(node);
        self.shares.push(share);
        T(self.nodes.len() as u32 - 1)
    }

    /// Whether `t` reuses its input buffer without copying.
    pub(crate) fn alias(&self, t: T) -> bool {
        let n = self.node(t);
        match &n.term {
            Term::Op(Op::View(View::Reshape(_))) => true,
            Term::Op(Op::View(View::Permute(order))) => {
                let src = self.node(n.args[0]);
                if src.form.name() != n.form.name() {
                    return false;
                }
                let mut prev = None;
                for &ax in order {
                    if src.shape[ax as usize] > 1 {
                        if prev.is_some_and(|p| ax <= p) {
                            return false;
                        }
                        prev = Some(ax);
                    }
                }
                true
            }
            _ => false,
        }
    }

    /// Number of TP ranks in this lowering (`>= 1`).
    pub fn ranks(&self) -> usize {
        self.parts.ranks()
    }

    /// Whether every rank owns an equal share.
    pub fn even_parts(&self) -> bool {
        self.parts.0.windows(2).all(|w| w[0] == w[1])
    }

    /// This rank's part of a split weight.
    pub fn share(&self, t: T) -> Option<Share> {
        self.shares[t.0 as usize]
    }

    /// `(ranks, rank, count)` for an overlapping expert window.
    pub fn overlap_info(&self, whole: usize, extra: u32, tp: u32) -> Option<(usize, usize, usize)> {
        let rank = self.rank as usize;
        if tp > 1 {
            let (ep, _, ep_rank) = self.parts.group(tp, rank)?;
            let (_, count) = Parts::even(ep).overlap_part(whole, extra, ep_rank)?;
            return Some((ep, ep_rank, count));
        }
        let (_, count) = self.parts.overlap_part(whole, extra, rank)?;
        Some((self.parts.ranks(), rank, count))
    }

    /// Global `(first, whole)` along `t`'s last axis.
    pub fn row_share(&self, t: T) -> (usize, usize) {
        let node = self.node(t);
        let width = *node.shape.last().unwrap_or(&0);
        let g = self.g.node(node.from);
        let last = g.ty.rank().saturating_sub(1) as u32;
        let Placement::Split { axis, groups } = g.ty.placement else {
            return (0, width);
        };
        if axis != last || self.parts.ranks() <= 1 {
            return (0, width);
        }
        let Some(whole) = self.eval(&g.ty.shape.0[last as usize]).map(|v| v as usize) else {
            return (0, width);
        };
        let first = self.split_part(whole, groups).map_or(0, |(f, _)| f);
        (first, whole)
    }

    /// Per-rank column widths for an uneven `AllGather`, empty when uniform.
    pub(crate) fn gather_widths(&self, src: T, t: T, cols: usize) -> Vec<usize> {
        let widths = || -> Option<Vec<usize>> {
            let (n, src_node) = (self.node(t), self.node(src));
            let g_id = match src_node.from != n.from {
                true => src_node.from,
                false => *self.g.node(n.from).args.first()?,
            };
            let g_src = self.g.node(g_id);
            let last = g_src.ty.rank().saturating_sub(1) as u32;
            let counts = match g_src.ty.placement {
                Placement::Split { axis, groups } if axis == last => {
                    self.parts.split_counts(cols, groups)?
                }
                _ => return None,
            };
            let my_w = src_node.shape.last().copied().unwrap_or(0);
            let valid = counts.len() == self.parts.ranks()
                && counts.iter().sum::<usize>() == cols
                && counts.get(self.rank as usize) == Some(&my_w);
            (valid && counts.iter().any(|&w| w != my_w)).then_some(counts)
        };
        let multi = self.parts.ranks() > 1 && cols > 0;
        multi.then(widths).flatten().unwrap_or_default()
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn node(&self, t: T) -> &Node {
        &self.nodes[t.0 as usize]
    }

    /// Nodes that read `t`, in order.
    pub fn readers_of(&self, t: T) -> Vec<T> {
        let i = t.0 as usize;
        let mut left = self.readers[i] - u32::from(self.is_output[i]);
        let mut found = Vec::new();
        for u in (t.0 + 1)..self.len() as u32 {
            if left == 0 {
                break;
            }
            let reads = self.node(T(u)).args.iter().filter(|&&a| a == t).count();
            if reads > 0 {
                found.push(T(u));
                left -= reads as u32;
            }
        }
        found
    }

    pub fn elements(&self, t: T) -> usize {
        self.elements[t.0 as usize]
    }
    pub fn bytes(&self, t: T) -> usize {
        self.node(t).form.bytes(self.elements(t))
    }
    /// Wire dtype for collectives, f32 for masked top-k gathers.
    pub fn wire(&self, t: T) -> Option<DType> {
        let wire = self.g.node(self.node(t).from).numerics?.wire?;
        Some(if self.f32_wires.contains(&t) {
            DType::F32
        } else {
            wire
        })
    }
    /// The INT4 records beside screened BF16 rows `t`.
    pub fn screen(&self, t: T) -> Option<T> {
        self.screens.iter().find(|s| s.0 == t).map(|s| s.1)
    }

    /// Sole logits matmul node lowered to screened bounds.
    pub fn screen_node(&self) -> Option<T> {
        self.screen_node
    }

    pub fn leaf(&self, t: T) -> bool {
        matches!(self.node(t).term, Term::Leaf(_))
    }
    /// Whether `t` is a weight, or a view of one.
    pub fn weighed(&self, mut t: T) -> bool {
        loop {
            let node = self.node(t);
            match &node.term {
                Term::Leaf(Home::Weight(_) | Home::Part(..)) => return true,
                Term::Op(Op::View(_)) => t = node.args[0],
                _ => return false,
            }
        }
    }
    /// Checkpoint calibration of a direct matrix input.
    pub fn input_scale(&self, t: T) -> Option<f32> {
        let Term::Leaf(Home::Weight(w)) = self.node(t).term else {
            return None;
        };
        let p = tessera_graph::PathSeg::dotted(&self.g.weights[w as usize].path);
        self.input_scales.get(&p).copied()
    }
    /// Bytes of every weight the tree reads.
    pub fn weight_bytes(&self, pins: &Pins) -> usize {
        (0..self.len() as u32)
            .map(T)
            .filter(|t| self.leaf(*t) && self.weighed(*t))
            .map(|t| self.weight_span(t, pins))
            .sum()
    }
    /// A weight's bytes, at its exact span when mixed.
    pub fn weight_span(&self, t: T, pins: &Pins) -> usize {
        let n = self.node(t);
        if let Term::Leaf(Home::Weight(w)) = n.term {
            let p = tessera_graph::PathSeg::dotted(&self.g.weights[w as usize].path);
            if let Some(b) = pins.mixed_bytes(&p, self.share(t), &n.shape) {
                return b;
            }
        }
        self.bytes(t)
    }
    /// Whether `t` mutates kept rows or fixed state.
    pub fn appends(&self, t: T) -> bool {
        matches!(
            &self.node(t).term,
            Term::Op(op) if op.keeps() || matches!(op, Op::Qsa(q) if q.block_cache.is_some())
        )
    }
    pub(crate) fn output(&self, t: T) -> bool {
        self.is_output[t.0 as usize]
    }
    /// Direct consumer nodes of `t`, in ascending order.
    pub fn users(&self, t: T) -> &[T] {
        let i = t.0 as usize;
        &self.use_dst[self.use_off[i] as usize..self.use_off[i + 1] as usize]
    }
    /// Whether the value must have a buffer of its own.
    pub fn root(&self, t: T) -> bool {
        self.roots[t.0 as usize]
    }
    /// `t`'s arguments if it is an unshared `term`.
    pub fn inner(&self, t: T, term: &Term) -> Option<&[T]> {
        let node = self.node(t);
        (node.term == *term && !self.root(t)).then_some(&node.args[..])
    }
    /// Strips unshared reshape views above `t`.
    pub fn strip_reshapes(&self, mut t: T) -> T {
        while !self.root(t) && matches!(self.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
            t = self.node(t).args[0];
        }
        t
    }
    /// Whether a region rule claims `t` as an output.
    pub(crate) fn end(&self, t: T) -> bool {
        self.ends[t.0 as usize]
    }
    /// The pattern `P` at `t`, if the node shows it.
    pub fn site<P: Pattern>(&self, t: T) -> Option<P> {
        P::find(self, t)
    }
    /// Whether `t` is an elementwise stage only its reader needs.
    pub(crate) fn joins(&self, t: T) -> bool {
        let map = matches!(&self.node(t).term, Term::Stage(s) if map_stage(s).is_some());
        map && !self.root(t) && !self.closes_turn(t)
    }
    /// Map stage read twice by one square.
    pub fn joins_square(&self, t: T) -> bool {
        let map = matches!(&self.node(t).term, Term::Stage(s) if map_stage(s).is_some());
        map && !self.leaf(t)
            && !self.appends(t)
            && !self.is_output[t.0 as usize]
            && self.readers[t.0 as usize] == 2
            && !self.closes_turn(t)
    }
    /// Region outputs a rule in `rules` covers become roots.
    pub(crate) fn end_regions(&mut self, rules: &[&Rule]) {
        let mut ends = Vec::new();
        for region in &self.g.regions {
            let Some(t) = self.anchor(region) else {
                continue;
            };
            if rules.iter().any(|r| r.propose.at(self, t).is_some()) {
                ends.extend(region.outputs.iter().filter_map(|o| self.of(*o)));
            }
        }
        for t in ends {
            self.ends[t.0 as usize] = true;
            self.roots[t.0 as usize] = true;
        }
    }
    /// Where a cover of `region` sits: its last output.
    pub fn anchor(&self, region: &Region) -> Option<T> {
        self.of(*region.outputs.iter().max()?)
    }
    /// Graph region indices anchored at `t`.
    pub fn regions_at(&self, t: T) -> &[usize] {
        self.regions_at.get(&t).map_or(&[], Vec::as_slice)
    }
    /// The tree node holding graph node `id`'s value.
    pub fn of(&self, id: NodeId) -> Option<T> {
        self.at.get(id.0 as usize).copied().flatten()
    }
    /// A dimension's size in this view.
    pub fn size(&self, name: DimName) -> Option<u64> {
        lookup(&self.sizes, name)
    }

    /// This rank's `(first, count)` of `whole` along a split axis.
    pub(crate) fn split_part(&self, whole: usize, groups: u32) -> Option<(usize, usize)> {
        self.parts.split_part(whole, groups, self.rank as usize)
    }

    /// Roots inside a cover at `t`. `None` if one leaks.
    pub(crate) fn absorbs(&self, t: T, reads: &[T], writes: &[T]) -> Option<Vec<T>> {
        pin::absorbs(self, t, reads, writes)
    }

    /// Roots inside a cover with `(used, total)` shares.
    pub(crate) fn absorbs_shares(
        &self,
        t: T,
        reads: &[T],
        writes: &[T],
    ) -> Option<Vec<(T, usize, usize)>> {
        pin::absorbs_shares(self, t, reads, writes)
    }

    /// Tree nodes a cover computes, with extra writes.
    pub(crate) fn inside_with(&self, t: T, reads: &[T], writes: &[T]) -> Vec<T> {
        let mut nodes = Vec::new();
        let mut stack = Vec::with_capacity(1 + writes.len());
        stack.push(t);
        stack.extend(writes.iter().copied().filter(|&w| w != t));
        while let Some(n) = stack.pop() {
            if !nodes.contains(&n) {
                nodes.push(n);
                let inside = |a: &&T| !reads.contains(a) && !self.leaf(**a);
                stack.extend(self.node(n).args.iter().filter(inside));
            }
        }
        nodes.sort_unstable();
        nodes
    }

    /// Tree nodes a cover at `t` computes, given its reads.
    pub fn inside(&self, t: T, reads: &[T]) -> Vec<T> {
        self.inside_with(t, reads, &[])
    }

    /// The graph nodes those came from.
    pub fn covered(&self, t: T, reads: &[T]) -> Vec<NodeId> {
        self.covered_with(t, reads, &[])
    }

    /// The graph nodes a cover computes, including extra writes.
    pub(crate) fn covered_with(&self, t: T, reads: &[T], writes: &[T]) -> Vec<NodeId> {
        let nodes = self.inside_with(t, reads, writes);
        let mut from: Vec<NodeId> = nodes.iter().map(|n| self.node(*n).from).collect();
        from.dedup();
        from
    }

    /// Evaluates a dimension expression at this tree's concrete sizes.
    pub fn eval(&self, expr: &tessera_graph::DimExpr) -> Option<u64> {
        expr.value(&self.g.dims, &|name| self.size(name))
    }
}
