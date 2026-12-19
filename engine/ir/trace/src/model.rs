//! The builder a description runs against.

use crate::tensor::Tensor;
use crate::weights::{Embed, Linears};
use std::cell::RefCell;
use std::rc::Rc;
use tessera_graph::{
    Attend, Composite, Delta, Dim, DimName, Entry, EntryKind, Graph, GroupIndex, Hca, Mask, Node,
    NodeId, Numerics, Op, Output, PathSeg, Port, Qsa, Region, Role, Select, Size, Ssm, TensorType,
    Weight, infer, name_region, verify,
};

/// Shared by every tensor the description creates.
pub(crate) type Shared = Rc<RefCell<Graph>>;

pub struct Model {
    g: Shared,
}

/// Rows a model keeps between launches.
pub struct Kept(pub(crate) u32);

/// Named inside tensors of one composite.
type Marks<'v> = Vec<(&'v str, Tensor)>;

impl Model {
    pub fn new(dims: Vec<Dim>) -> Self {
        Self {
            g: Rc::new(RefCell::new(Graph::new(dims))),
        }
    }

    /// A fixed dimension's size. Panics on bounded ones.
    pub fn size(&self, name: DimName) -> u64 {
        let g = self.g.borrow();
        match g.dims.iter().find(|d| d.name == name) {
            Some(Dim {
                size: Size::Fixed(n),
                ..
            }) => *n,
            other => panic!("{name:?} has no fixed size: {other:?}"),
        }
    }

    pub fn weight(&self, path: &[PathSeg], ty: TensorType) -> Tensor {
        let index = {
            let mut g = self.g.borrow_mut();
            g.weights.push(Weight {
                path: path.to_vec(),
                ty,
            });
            g.weights.len() as u32 - 1
        };
        push(&self.g, Op::Weight(index), &[])
    }

    /// Declares rows kept between launches, shaped `[Seqs, Kept, ..]`.
    pub fn kept(&self, ty: TensorType) -> Kept {
        let mut g = self.g.borrow_mut();
        g.kept.push(ty);
        Kept(g.kept.len() as u32 - 1)
    }

    /// Adds an entry and returns its input ports as tensors.
    pub fn entry<const N: usize>(&self, kind: EntryKind, ports: [Port; N]) -> [Tensor; N] {
        let outs = self.entry_many(kind, &ports);
        outs.try_into().ok().expect("port count")
    }

    /// Adds an entry with a slice of input ports.
    pub fn entry_many(&self, kind: EntryKind, ports: &[Port]) -> Vec<Tensor> {
        let entry = {
            let mut g = self.g.borrow_mut();
            g.entries.push(Entry {
                kind,
                inputs: ports.to_vec(),
                outputs: Vec::new(),
            });
            g.entries.len() as u32 - 1
        };
        (0..ports.len())
            .map(|i| {
                let port = i as u32;
                push(&self.g, Op::Input { entry, port }, &[])
            })
            .collect()
    }

    pub fn embed(&self, ids: &Tensor, table: &Embed) -> Tensor {
        push(&self.g, Op::Select(Select::Gather), &[&table.0, ids])
    }

    /// One `[.., Out, In]` matrix per index.
    pub fn pick(&self, set: &Linears, ids: &Tensor) -> Tensor {
        push(&self.g, Op::Select(Select::Gather), &[&set.0, ids])
    }

    /// With `keys`, each query reads only its listed keys.
    pub fn attend(
        &self,
        mask: Mask,
        scale: f32,
        qkv: [&Tensor; 3],
        keys: Option<&Tensor>,
    ) -> Tensor {
        self.attend_with(mask, scale, qkv, keys, None)
    }

    /// Whole-sequence attention with per-head sink logits `[Heads]`.
    pub fn attend_sinks(
        &self,
        mask: Mask,
        scale: f32,
        qkv: [&Tensor; 3],
        keys: Option<&Tensor>,
        sinks: &Tensor,
    ) -> Tensor {
        self.attend_with(mask, scale, qkv, keys, Some(sinks))
    }

    /// Whole-sequence attention with optional sinks and relative bias.
    pub fn attend_biased(
        &self,
        mask: Mask,
        scale: f32,
        qkv: [&Tensor; 3],
        keys: Option<&Tensor>,
        [sinks, rel_bias]: [Option<&Tensor>; 2],
    ) -> Tensor {
        self.attend_all(mask, scale, qkv, None, [keys, sinks, rel_bias, None, None])
    }

    fn attend_with(
        &self,
        mask: Mask,
        scale: f32,
        qkv: [&Tensor; 3],
        keys: Option<&Tensor>,
        sinks: Option<&Tensor>,
    ) -> Tensor {
        self.attend_all(mask, scale, qkv, None, [keys, sinks, None, None, None])
    }

    fn attend_all(
        &self,
        mask: Mask,
        scale: f32,
        qkv: [&Tensor; 3],
        by: Option<[&Tensor; 2]>,
        [keys, sinks, rel_bias, tree_meta, slot_bias]: [Option<&Tensor>; 5],
    ) -> Tensor {
        let op = Op::Attend(Attend {
            mask,
            scale,
            picked: keys.is_some(),
            ragged: by.is_some(),
            sinks: sinks.is_some(),
            rel_bias: rel_bias.is_some(),
            tree: tree_meta.is_some(),
            slot_bias: slot_bias.is_some(),
        });
        let args: Vec<&Tensor> = qkv
            .into_iter()
            .chain(by.into_iter().flatten())
            .chain(keys)
            .chain(sinks)
            .chain(rel_bias)
            .chain(tree_meta)
            .chain(slot_bias)
            .collect();
        push(&self.g, op, &args)
    }

    /// Query rows by slot and position, or their listed keys.
    pub fn attend_rows(
        &self,
        mask: Mask,
        scale: f32,
        qkv: [&Tensor; 3],
        by: [&Tensor; 2],
        keys: Option<&Tensor>,
    ) -> Tensor {
        self.attend_rows_with(mask, scale, qkv, by, keys, None)
    }

    /// Ragged attention with per-head sink logits `[Heads]`.
    pub fn attend_rows_sinks(
        &self,
        mask: Mask,
        scale: f32,
        qkv: [&Tensor; 3],
        by: [&Tensor; 2],
        keys: Option<&Tensor>,
        sinks: &Tensor,
    ) -> Tensor {
        self.attend_rows_with(mask, scale, qkv, by, keys, Some(sinks))
    }

    /// Ragged attention with optional sinks and relative bias.
    pub fn attend_rows_biased(
        &self,
        mask: Mask,
        scale: f32,
        qkv: [&Tensor; 3],
        by: [&Tensor; 2],
        keys: Option<&Tensor>,
        [sinks, rel_bias]: [Option<&Tensor>; 2],
    ) -> Tensor {
        self.attend_all(
            mask,
            scale,
            qkv,
            Some(by),
            [keys, sinks, rel_bias, None, None],
        )
    }

    fn attend_rows_with(
        &self,
        mask: Mask,
        scale: f32,
        qkv: [&Tensor; 3],
        by: [&Tensor; 2],
        keys: Option<&Tensor>,
        sinks: Option<&Tensor>,
    ) -> Tensor {
        self.attend_all(mask, scale, qkv, Some(by), [keys, sinks, None, None, None])
    }

    /// Attention with `[Seqs, Keys, KvHeads]` per-slot KV logit bias.
    pub fn attend_slot_bias(
        &self,
        mask: Mask,
        scale: f32,
        qkv: [&Tensor; 3],
        by: Option<[&Tensor; 2]>,
        slot_bias: &Tensor,
    ) -> Tensor {
        let extra = [None, None, None, None, Some(slot_bias)];
        self.attend_all(mask, scale, qkv, by, extra)
    }

    /// Ragged attention with exact `[Rows, 3]` tree ancestor masks.
    pub fn attend_tree_rows(
        &self,
        mask: Mask,
        scale: f32,
        qkv: [&Tensor; 3],
        by: [&Tensor; 2],
        [keys, sinks]: [Option<&Tensor>; 2],
        tree_meta: &Tensor,
    ) -> Tensor {
        let extra = [keys, sinks, None, Some(tree_meta), None];
        self.attend_all(mask, scale, qkv, Some(by), extra)
    }

    /// Compacts accepted rows in kept cache from `src` to `dst`.
    pub fn compact_kept(
        &self,
        kept: &Kept,
        slots: &Tensor,
        src_pos: &Tensor,
        dst_pos: &Tensor,
    ) -> Tensor {
        push(&self.g, Op::Compact(kept.0), &[slots, src_pos, dst_pos])
    }

    /// Packed variable-length attention over `[Rows, Heads, HeadDim]` and `bounds[Rows, 2]`.
    pub fn attend_packed(
        &self,
        causal: bool,
        scale: f32,
        [q, k, v]: [&Tensor; 3],
        bounds: &Tensor,
    ) -> Tensor {
        let op = Op::Attend(Attend {
            mask: Mask::Packed { causal },
            scale,
            picked: false,
            ragged: false,
            sinks: false,
            rel_bias: false,
            tree: false,
            slot_bias: false,
        });
        push(&self.g, op, &[q, k, v, bounds])
    }

    fn delta_op(
        &self,
        scale: f32,
        householder: u32,
        state: Option<&Kept>,
        tree: bool,
        args: &[&Tensor],
    ) -> Tensor {
        let op = Op::Delta(Delta {
            scale,
            state: state.map(|s| s.0),
            tree,
            householder,
        });
        push(&self.g, op, args)
    }

    /// The gated delta rule, with log decays and write rates.
    pub fn delta(
        &self,
        scale: f32,
        [q, k, v]: [&Tensor; 3],
        [decay, rate]: [&Tensor; 2],
    ) -> Tensor {
        self.delta_householder(scale, 1, [q, k, v], [decay, rate])
    }

    /// Multi-Householder gated delta rule over full sequences.
    pub fn delta_householder(
        &self,
        scale: f32,
        householder: u32,
        [q, k, v]: [&Tensor; 3],
        [decay, rate]: [&Tensor; 2],
    ) -> Tensor {
        self.delta_op(scale, householder, None, false, &[q, k, v, decay, rate])
    }

    /// Ragged gated delta rule updating kept state per slot.
    pub fn delta_rows(
        &self,
        scale: f32,
        state: &Kept,
        qkv: [&Tensor; 3],
        gates: [&Tensor; 2],
        ids: [&Tensor; 2],
    ) -> Tensor {
        self.delta_householder_rows(scale, 1, state, qkv, gates, ids)
    }

    /// Ragged multi-Householder gated delta rule updating kept state.
    pub fn delta_householder_rows(
        &self,
        scale: f32,
        householder: u32,
        state: &Kept,
        [q, k, v]: [&Tensor; 3],
        [decay, rate]: [&Tensor; 2],
        [slots, positions]: [&Tensor; 2],
    ) -> Tensor {
        self.delta_op(
            scale,
            householder,
            Some(state),
            false,
            &[q, k, v, decay, rate, slots, positions],
        )
    }

    /// Tree-topology gated delta rule reading parent row states.
    pub fn delta_tree_rows(
        &self,
        scale: f32,
        state: &Kept,
        qkv: [&Tensor; 3],
        gates: [&Tensor; 2],
        ids: [&Tensor; 3],
    ) -> Tensor {
        self.delta_tree_hh(scale, 1, state, qkv, gates, ids)
    }

    /// Tree-topology multi-Householder delta rule reading parent row states.
    pub fn delta_tree_hh(
        &self,
        scale: f32,
        householder: u32,
        state: &Kept,
        qkv: [&Tensor; 3],
        gates: [&Tensor; 2],
        ids: [&Tensor; 3],
    ) -> Tensor {
        let args = [
            qkv[0], qkv[1], qkv[2], gates[0], gates[1], ids[0], ids[1], ids[2],
        ];
        self.delta_op(scale, householder, Some(state), true, &args)
    }

    /// Selective state-space recurrence with log decays and step sizes.
    pub fn ssm(&self, [x, b, c]: [&Tensor; 3], [decay, dt]: [&Tensor; 2]) -> Tensor {
        let op = Op::Ssm(Ssm { state: None });
        push(&self.g, op, &[x, b, c, decay, dt])
    }

    /// Ragged selective state-space recurrence updating kept state per slot.
    pub fn ssm_rows(
        &self,
        state: &Kept,
        [x, b, c]: [&Tensor; 3],
        [decay, dt]: [&Tensor; 2],
        [slots, positions]: [&Tensor; 2],
    ) -> Tensor {
        let op = Op::Ssm(Ssm {
            state: Some(state.0),
        });
        push(&self.g, op, &[x, b, c, decay, dt, slots, positions])
    }

    /// Compressed group DSA indexer over whole sequences.
    pub fn group_index(&self, cfg: GroupIndex, args: [&Tensor; 7]) -> Tensor {
        let op = Op::GroupIndex(GroupIndex {
            raw_state: None,
            group_cache: None,
            tree: false,
            ..cfg
        });
        push(&self.g, op, &args)
    }

    /// Ragged compressed group DSA indexer updating kept caches.
    pub fn group_index_rows(
        &self,
        cfg: GroupIndex,
        inputs: [&Tensor; 6],
        [slots, positions]: [&Tensor; 2],
        [raw_state, group_cache]: [&Kept; 2],
    ) -> Tensor {
        let op = Op::GroupIndex(GroupIndex {
            raw_state: Some(raw_state.0),
            group_cache: Some(group_cache.0),
            tree: false,
            ..cfg
        });
        push(
            &self.g,
            op,
            &[
                inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], slots, positions,
            ],
        )
    }

    /// Tree-verify compressed group DSA indexer returning KV-indexed candidates.
    pub fn group_index_tree(
        &self,
        cfg: GroupIndex,
        inputs: [&Tensor; 6],
        [slots, rope_positions, kv_positions, parents]: [&Tensor; 4],
        [raw_state, group_cache]: [&Kept; 2],
    ) -> Tensor {
        let op = Op::GroupIndex(GroupIndex {
            raw_state: Some(raw_state.0),
            group_cache: Some(group_cache.0),
            tree: true,
            ..cfg
        });
        push(
            &self.g,
            op,
            &[
                inputs[0],
                inputs[1],
                inputs[2],
                inputs[3],
                inputs[4],
                inputs[5],
                slots,
                rope_positions,
                kv_positions,
                parents,
            ],
        )
    }

    /// Block-compressed sparse attention indexer for whole sequences.
    pub fn qsa(&self, qsa: Qsa, qkn: [&Tensor; 3]) -> Tensor {
        self.qsa_mrope(qsa, qkn, None)
    }

    /// Whole-sequence QSA indexer with optional key M-RoPE coordinates.
    pub fn qsa_mrope(
        &self,
        mut qsa: Qsa,
        [q, k, k_norm]: [&Tensor; 3],
        mrope: Option<&Tensor>,
    ) -> Tensor {
        qsa.ragged = false;
        qsa.block_cache = None;
        let args: Vec<&Tensor> = [q, k, k_norm].into_iter().chain(mrope).collect();
        push(&self.g, Op::Qsa(qsa), &args)
    }

    /// Block-compressed sparse attention indexer for ragged rows.
    pub fn qsa_rows(&self, qsa: Qsa, qkn: [&Tensor; 3], by: [&Tensor; 2]) -> Tensor {
        self.qsa_rows_mrope(qsa, qkn, by, None)
    }

    /// Ragged QSA indexer with optional key M-RoPE coordinates.
    pub fn qsa_rows_mrope(
        &self,
        mut qsa: Qsa,
        [q, k, k_norm]: [&Tensor; 3],
        [slots, positions]: [&Tensor; 2],
        mrope: Option<&Tensor>,
    ) -> Tensor {
        qsa.ragged = true;
        qsa.block_cache = None;
        let args: Vec<&Tensor> = [q, k, k_norm, slots, positions]
            .into_iter()
            .chain(mrope)
            .collect();
        push(&self.g, Op::Qsa(qsa), &args)
    }

    /// Ragged QSA indexer updating a persistent block-key cache.
    pub fn qsa_rows_cached(
        &self,
        qsa: Qsa,
        qkn: [&Tensor; 3],
        by: [&Tensor; 2],
        block_cache: &Kept,
    ) -> Tensor {
        self.qsa_rows_mrope_cached(qsa, qkn, by, None, block_cache)
    }

    /// Ragged QSA indexer with optional M-RoPE and persistent block-key cache.
    pub fn qsa_rows_mrope_cached(
        &self,
        mut qsa: Qsa,
        [q, k, k_norm]: [&Tensor; 3],
        [slots, positions]: [&Tensor; 2],
        mrope: Option<&Tensor>,
        block_cache: &Kept,
    ) -> Tensor {
        qsa.ragged = true;
        qsa.block_cache = Some(block_cache.0);
        let args: Vec<&Tensor> = [q, k, k_norm, slots, positions]
            .into_iter()
            .chain(mrope)
            .collect();
        push(&self.g, Op::Qsa(qsa), &args)
    }

    /// Hierarchical compressed attention over whole sequences.
    pub fn hca(&self, mut cfg: Hca, args: [&Tensor; 9]) -> Tensor {
        cfg.state = None;
        push(&self.g, Op::Hca(cfg), &args)
    }

    /// Ragged hierarchical compressed attention updating per-slot kept state.
    pub fn hca_rows(
        &self,
        mut cfg: Hca,
        args: [&Tensor; 9],
        [slots, positions]: [&Tensor; 2],
        state: &Kept,
    ) -> Tensor {
        cfg.state = Some(state.0);
        push(
            &self.g,
            Op::Hca(cfg),
            &[
                args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7], args[8],
                slots, positions,
            ],
        )
    }

    /// Softmax-gated pooling of consecutive rows over whole sequences.
    pub fn pool_kv(&self, mut cfg: tessera_graph::PoolKv, args: [&Tensor; 3]) -> Tensor {
        cfg.state = None;
        push(&self.g, Op::PoolKv(cfg), &args)
    }

    /// Ragged softmax-gated pooling updating per-slot partial-group state.
    pub fn pool_kv_rows(
        &self,
        mut cfg: tessera_graph::PoolKv,
        [kv, gate, norm]: [&Tensor; 3],
        [slots, positions]: [&Tensor; 2],
        state: &Kept,
    ) -> Tensor {
        cfg.state = Some(state.0);
        push(
            &self.g,
            Op::PoolKv(cfg),
            &[kv, gate, norm, slots, positions],
        )
    }

    /// Conditionally appends completed compressed rows to a paged kept cache.
    pub fn cache_comp(
        &self,
        kept: &Kept,
        ratio: u32,
        rows: &Tensor,
        [slots, positions]: [&Tensor; 2],
    ) -> Tensor {
        let cfg = tessera_graph::CacheComp {
            kept: kept.0,
            ratio,
        };
        push(&self.g, Op::CacheComp(cfg), &[rows, slots, positions])
    }

    /// Sparse ReLU MQA indexer with optional candidate block filter.
    pub fn sparse_index(
        &self,
        mut cfg: tessera_graph::SparseIndex,
        [q, w, k]: [&Tensor; 3],
        cand: Option<&Tensor>,
        step: Option<[&Tensor; 2]>,
    ) -> Tensor {
        cfg.has_cand = cand.is_some();
        cfg.ragged = step.is_some();
        let mut args = vec![q, w, k];
        if let Some(c) = cand {
            args.push(c);
        }
        if let Some([slots, positions]) = step {
            args.extend([slots, positions]);
        }
        push(&self.g, Op::SparseIndex(cfg), &args)
    }

    /// Shared-softmax MQA attention over SWA keys, picked keys, sinks.
    pub fn dual_attend(
        &self,
        mut cfg: tessera_graph::DualAttend,
        [q, swa, comp, ids, sinks]: [&Tensor; 5],
        step: Option<[&Tensor; 2]>,
    ) -> Tensor {
        cfg.ragged = step.is_some();
        let mut args = vec![q, swa, comp, ids, sinks];
        if let Some([slots, positions]) = step {
            args.extend([slots, positions]);
        }
        push(&self.g, Op::DualAttend(cfg), &args)
    }

    /// Marks `body`'s nodes as composite `name`, with named ports.
    pub fn named<'v, const N: usize>(
        &self,
        name: &str,
        inputs: &[(&str, &Tensor)],
        outputs: [&str; N],
        body: impl FnOnce() -> ([Tensor; N], Vec<(&'v str, Tensor)>),
    ) -> [Tensor; N] {
        self.tapped(name, inputs, outputs, || {
            let (outs, values) = body();
            (outs, values, Vec::new())
        })
    }

    /// `named`, with inside nodes a rule may read as taps.
    pub fn tapped<'v, const N: usize>(
        &self,
        name: &str,
        inputs: &[(&str, &Tensor)],
        outputs: [&str; N],
        body: impl FnOnce() -> ([Tensor; N], Marks<'v>, Marks<'v>),
    ) -> [Tensor; N] {
        let mut marks = [Vec::new(), Vec::new()];
        let outs = self.composite(Composite::Named, || {
            let (outs, values, taps) = body();
            marks = [values, taps];
            outs
        });
        let mut g = self.g.borrow_mut();
        let mut region = g.regions.pop().expect("the region just marked");
        let ports: Vec<_> = inputs.iter().map(|(port, t)| (*port, t.id)).collect();
        let ids = |marks: Marks<'v>| marks.into_iter().map(|(mark, t)| (mark, t.id));
        let [values, taps] = marks.map(|marks| ids(marks).collect::<Vec<_>>());
        if let Err(why) = name_region(&g, &mut region, name, &ports, &outputs, &values, &taps) {
            panic!("{why}");
        }
        g.regions.push(region);
        drop(g);
        outs
    }

    /// Marks the nodes `body` traces as one composite region.
    pub fn composite<const N: usize>(
        &self,
        kind: Composite,
        body: impl FnOnce() -> [Tensor; N],
    ) -> [Tensor; N] {
        let start = NodeId(self.g.borrow().nodes.len() as u32);
        let outs = body();
        let mut g = self.g.borrow_mut();
        let end = NodeId(g.nodes.len() as u32);
        assert!(start < end, "{kind:?} traced zero nodes");
        let outputs = outs.iter().map(|t| t.id).collect::<Vec<_>>();
        let within = outputs.iter().all(|&o| start <= o && o < end);
        assert!(within, "{kind:?} must return values it computed");
        let inputs = g.reads(start, end);
        g.regions.push(Region {
            kind,
            start,
            end,
            inputs,
            outputs,
            named: None,
        });
        drop(g);
        outs
    }

    /// Sets the last entry's outputs and returns the verified graph.
    pub fn finish<const N: usize>(&self, outputs: [(Role, &Tensor); N]) -> Graph {
        self.finish_many(&outputs)
    }

    /// Sets a slice of entry outputs and verifies the graph.
    pub fn finish_many(&self, outputs: &[(Role, &Tensor)]) -> Graph {
        let mut shared = self.g.borrow_mut();
        let entry = shared.entries.last_mut().expect("finish needs an entry");
        for &(role, t) in outputs {
            entry.outputs.push(Output { role, node: t.id });
        }
        let g = shared.clone();
        if let Err(e) = verify(&g) {
            panic!("traced graph fails verification: {e}");
        }
        g
    }
}

/// Appends a node with the strongest numerics. Typing errors panic.
pub(crate) fn push(g: &Shared, op: Op, args: &[&Tensor]) -> Tensor {
    let tys: Vec<&TensorType> = args.iter().map(|t| &t.ty).collect();
    let ty = match infer(&g.borrow(), &op, &tys) {
        Ok(ty) => ty,
        Err(e) => panic!("{op:?}: {e}"),
    };
    let id = {
        let mut graph = g.borrow_mut();
        graph.nodes.push(Node {
            numerics: op.reduces().then(Numerics::default),
            op,
            args: args.iter().map(|t| t.id).collect(),
            ty: ty.clone(),
        });
        NodeId(graph.nodes.len() as u32 - 1)
    };
    Tensor {
        id,
        ty,
        g: g.clone(),
    }
}
