//! Shortlist Gumbel graph wiring, wants, and logit reads for DFlash.

use tessera_engine_hooks::Error;
use tessera_engine_hooks::gumbel::GumbelKey;
use tessera_graph::{
    DType, DimExpr, DimName, Graph, Node, NodeId, Numerics, Op, PathSeg, Port, Role,
    Row as GraphRow, Select, Shape, Stage, TensorType, View, verify,
};
use tessera_interp::Tensor;
use tessera_lower::{Slot, Wants};
use tessera_run::Error as RunError;

/// Raw logits `(vocab, logits, conf, backbone)` for solo slot 0.
pub type DraftLogits = (usize, Vec<f32>, Option<Vec<f32>>, Option<Vec<u32>>);

/// Checks whether `root` uses a shortlist `markov_w2` gather.
fn has_shortlist_w2_gather(graph: &Graph, root: NodeId, w2_u32: u32) -> bool {
    let mut seen = vec![false; graph.nodes.len()];
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        let idx = id.0 as usize;
        if seen[idx] {
            continue;
        }
        seen[idx] = true;
        let n = &graph.nodes[idx];
        if n.op == Op::Select(Select::Gather)
            && n.args.len() >= 2
            && graph.node(n.args[0]).op == Op::Weight(w2_u32)
        {
            let mut cur = n.args[1];
            while matches!(graph.node(cur).op, Op::View(View::Reshape(_))) {
                cur = graph.node(cur).args[0];
            }
            if let Op::Select(Select::TopK { k }) = &graph.node(cur).op
                && let DimExpr::Const(kv) = *k
                && (1..=512).contains(&kv)
            {
                return true;
            }
        }
        stack.extend_from_slice(&n.args);
    }
    false
}

/// Attaches `[Picks, 8]` `U32` Gumbel ports to shortlist Markov entries.
pub(crate) fn attach_shortlist_gumbel(graph: &mut Graph, draft_k: usize) -> bool {
    if draft_k == 0 || !graph.dims.iter().any(|d| d.name == DimName::Picks) {
        return false;
    }
    let Some(w2_idx) = graph.weights.iter().position(|wt| {
        matches!(
            wt.path.as_slice(),
            [PathSeg::Field(a), PathSeg::Field(b)] if a == "markov_head" && b == "markov_w2"
        )
    }) else {
        return false;
    };
    let w2_u32 = w2_idx as u32;
    let tok_entries: Vec<usize> = graph
        .entries
        .iter()
        .enumerate()
        .filter_map(|(ei, e)| {
            e.outputs
                .iter()
                .any(|o| o.role == Role::Tokens)
                .then_some(ei)
        })
        .collect();
    if tok_entries.is_empty() {
        return false;
    }
    let backup = graph.clone();
    for &ei in &tok_entries {
        let Some(tok_node) = graph.entries[ei]
            .outputs
            .iter()
            .find(|o| o.role == Role::Tokens)
            .map(|o| o.node)
        else {
            *graph = backup;
            return false;
        };
        let node = graph.node(tok_node);
        if node.op != Op::Cast(DType::U32)
            || node.args.len() != 1
            || !has_shortlist_w2_gather(graph, tok_node, w2_u32)
        {
            *graph = backup;
            return false;
        }
        let ids_f = node.args[0];
        let ids_f_ty = graph.node(ids_f).ty.clone();
        if ids_f_ty.dtype != DType::F32 {
            *graph = backup;
            return false;
        }
        let g_ty = TensorType::new(vec![DimName::Picks.into(), 8u64.into()], DType::U32);
        let port = graph.entries[ei].inputs.len() as u32;
        graph.entries[ei].inputs.push(Port {
            role: Role::Keys,
            ty: g_ty.clone(),
        });
        let pos = tok_node.0 as usize;
        let base = tok_node.0;
        let shift = 7u32;
        let bump = |id: &mut NodeId| {
            if id.0 >= base {
                id.0 += shift;
            }
        };
        for n in &mut graph.nodes[pos..] {
            n.args.iter_mut().for_each(bump);
        }
        let n0 = NodeId(base);
        let n1 = NodeId(base + 1);
        let n2 = NodeId(base + 2);
        let n3 = NodeId(base + 3);
        let n4 = NodeId(base + 4);
        let n5 = NodeId(base + 5);
        let n6 = NodeId(base + 6);
        let f8 = TensorType::new(vec![DimName::Picks.into(), 8u64.into()], DType::F32);
        let f1 = TensorType::new(vec![DimName::Picks.into(), 1u64.into()], DType::F32);
        let fn_ty = TensorType::new(
            vec![DimName::Picks.into(), DimExpr::from(draft_k as u64)],
            DType::F32,
        );
        let new_nodes = [
            Node {
                op: Op::Input {
                    entry: ei as u32,
                    port,
                },
                args: Vec::new(),
                ty: g_ty,
                numerics: None,
            },
            Node {
                op: Op::Cast(DType::F32),
                args: vec![n0],
                ty: f8,
                numerics: None,
            },
            Node {
                op: Op::View(View::Slice {
                    axis: 1,
                    start: 0u64.into(),
                    len: 1u64.into(),
                }),
                args: vec![n1],
                ty: f1.clone(),
                numerics: None,
            },
            Node {
                op: Op::Row(GraphRow(vec![Stage::Scale(0.0)])),
                args: vec![n2],
                ty: f1,
                numerics: Some(Numerics::default()),
            },
            Node {
                op: Op::View(View::Expand {
                    axis: 1,
                    to: DimExpr::from(draft_k as u64),
                }),
                args: vec![n3],
                ty: fn_ty,
                numerics: None,
            },
            Node {
                op: Op::View(View::Reshape(Shape(ids_f_ty.shape.0.clone()))),
                args: vec![n4],
                ty: ids_f_ty.clone(),
                numerics: None,
            },
            Node {
                op: Op::Row(GraphRow(vec![Stage::Add])),
                args: vec![ids_f, n5],
                ty: ids_f_ty,
                numerics: Some(Numerics::default()),
            },
        ];
        graph.nodes.splice(pos..pos, new_nodes);
        graph.nodes[pos + shift as usize].args[0] = n6;
        graph
            .entries
            .iter_mut()
            .flat_map(|e| &mut e.outputs)
            .for_each(|o| bump(&mut o.node));
        for r in &mut graph.regions {
            bump(&mut r.start);
            bump(&mut r.end);
            r.inputs.iter_mut().chain(&mut r.outputs).for_each(bump);
        }
    }
    if verify(graph).is_err() {
        *graph = backup;
        return false;
    }
    true
}

/// Packs per-pick device Gumbel parameters `[picks, 8]` `u32` (zeros = greedy).
pub(crate) fn pack_gumbel_params(keys: &[Option<GumbelKey>], use_device: bool) -> Tensor {
    let mut data = vec![0u32; keys.len() * 8];
    if use_device {
        for (i, key) in keys.iter().enumerate() {
            let Some(k) = key else {
                continue;
            };
            let temp = k.active_draft_temp();
            if !temp.is_finite() || temp <= 0.0 {
                continue;
            }
            let cfg = k.sampling;
            let min_p_ln = if cfg.min_p > 0.0 {
                cfg.min_p.ln()
            } else {
                f32::NEG_INFINITY
            };
            let dst = &mut data[i * 8..(i + 1) * 8];
            dst[0] = k.seed as u32;
            dst[1] = (k.seed >> 32) as u32;
            dst[2] = k.pos as u32;
            dst[3] = (k.pos >> 32) as u32;
            dst[4] = temp.to_bits();
            dst[5] = cfg.top_k.min(u32::MAX as usize) as u32;
            dst[6] = cfg.top_p.to_bits();
            dst[7] = min_p_ln.to_bits();
        }
    }
    Tensor::u32(vec![keys.len(), 8], data)
}

impl crate::Drafter {
    pub fn draft_wants(&self) -> Wants {
        self.draft_wants_for(false, false)
    }

    pub fn draft_wants_for(&self, any_gumbel: bool, any_greedy: bool) -> Wants {
        let g = &self.core.graph;
        let base = if self.selector_k.is_some() {
            Wants::roles(g, 0, &[Role::Candidates, Role::Taps])
        } else if any_gumbel && self.has_logits {
            let mut roles = Vec::with_capacity(3);
            if any_greedy || self.has_markov {
                roles.push(Role::Tokens);
            }
            if self.has_conf {
                roles.push(Role::Taps);
            }
            roles.push(Role::Logits);
            Wants::roles(g, 0, &roles)
        } else if let Some(bits) = self.ttt.wants_bits() {
            Wants(bits, false)
        } else if self.has_conf {
            Wants::roles(g, 0, &[Role::Tokens, Role::Taps])
        } else {
            Wants::role(g, 0, Role::Tokens)
        };
        match self.beam.out {
            Some(bo) => Wants(base.0 & !bo.extra_bits(), base.1),
            None => base,
        }
    }

    pub fn draft_wants_beam(&self, want_beam: bool) -> Wants {
        let base = self.draft_wants_for(!want_beam, want_beam);
        match (want_beam, self.beam.out) {
            (true, Some(bo)) => Wants(base.0 | bo.extra_bits(), base.1),
            _ => base,
        }
    }

    /// Whether this drafter runs device shortlist Gumbel for `keys`.
    pub fn device_gumbel_ok(&self, keys: &[Option<GumbelKey>]) -> bool {
        self.has_shortlist_gumbel
            && !self.ttt.active()
            && self.d2t.table().is_none()
            && keys.iter().all(|k| {
                k.is_none_or(|g| {
                    let t = g.active_draft_temp();
                    t.is_finite()
                        && (g.think_phase.is_none()
                            || g.draft_temp_for(true).to_bits()
                                == g.draft_temp_for(false).to_bits())
                })
            })
    }

    /// Output roles for `keys`, omitting logits under device shortlist Gumbel.
    pub fn draft_wants_for_keys(&self, keys: &[Option<GumbelKey>]) -> Wants {
        if self.device_gumbel_ok(keys) {
            self.draft_wants_for(false, true)
        } else {
            self.draft_wants_for(
                keys.iter().any(Option::is_some),
                keys.iter().any(Option::is_none),
            )
        }
    }

    /// Output roles for solo drafting with beam and device Gumbel.
    pub fn draft_wants_beam_for(&self, gkey: Option<GumbelKey>) -> Wants {
        let want_beam = gkey.is_none();
        let base = self.draft_wants_for_keys(&[gkey]);
        match (want_beam, self.beam.out) {
            (true, Some(bo)) => Wants(base.0 | bo.extra_bits(), base.1),
            _ => base,
        }
    }

    /// Appends optional PLE, anchor, and device Gumbel feeds for `entry`.
    pub(crate) fn push_tail_feeds(
        &self,
        feeds: &mut Vec<Option<Tensor>>,
        ple: Option<Tensor>,
        anchors: Option<Tensor>,
        (entry, wants): (usize, Wants),
        keys: &[Option<GumbelKey>],
    ) {
        if let Some(p) = ple {
            feeds.push(Some(p));
        }
        if let Some(a) = anchors {
            feeds.push(Some(a));
        }
        if self.gumbel_port {
            let use_device =
                !self.entry_wants_role(entry, wants, Role::Logits) && self.device_gumbel_ok(keys);
            feeds.push(Some(pack_gumbel_params(keys, use_device)));
        }
    }

    pub(crate) fn entry_wants_role(&self, entry: usize, wants: Wants, role: Role) -> bool {
        self.core.graph.entries.get(entry).is_some_and(|e| {
            e.outputs
                .iter()
                .enumerate()
                .any(|(i, o)| o.role == role && wants.has(i))
        })
    }

    /// Whether this drafter exposes raw per-position logits.
    pub fn has_logits(&self) -> bool {
        self.has_logits
    }

    /// Whether this drafter uses a Markov greedy backbone head.
    pub fn has_markov(&self) -> bool {
        self.has_markov
    }

    /// Optional draft-to-target token map for focused vocabularies.
    pub fn d2t_table(&self) -> Option<&[u32]> {
        self.d2t.table()
    }

    /// Output roles required for solo speculative tree construction.
    pub fn draft_wants_tree(&self) -> tessera_lower::Wants {
        self.draft_wants_for(true, false)
    }

    /// Reads raw logits, confidence, and backbone for solo slot 0.
    pub fn read_draft_logits(&mut self, outputs: &[Slot]) -> Result<Option<DraftLogits>, Error> {
        let Some(l_slot) = self.slot_by_role(outputs, Role::Logits) else {
            return Ok(None);
        };
        let n = self.draft_k;
        let logits = self
            .core
            .runner
            .read(l_slot)?
            .floats()
            .map_err(RunError::from)?
            .to_vec();
        if n == 0 || logits.is_empty() || !logits.len().is_multiple_of(n) {
            return Err(Error::Rows);
        }
        let vocab = logits.len() / n;
        let conf = if self.has_conf
            && let Some(s) = self.slot_by_role(outputs, Role::Taps)
        {
            let r = self.core.runner.read(s)?;
            let v = r.floats().map_err(RunError::from)?;
            (v.len() >= n).then(|| v[..n].to_vec())
        } else {
            None
        };
        let backbone = if self.has_markov
            && let Some(t_slot) = self.slot_by_role(outputs, Role::Tokens)
        {
            let mut ids = self.core.runner.ids(t_slot)?;
            self.d2t.remap(&mut ids)?;
            (ids.len() >= n).then(|| ids[..n].to_vec())
        } else {
            None
        };
        Ok(Some((vocab, logits, conf, backbone)))
    }
}

