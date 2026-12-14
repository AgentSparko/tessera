//! Model-agnostic bounded-KV graph rewrite and RoPE metadata.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use tessera_graph::{
    DType, Dim, DimExpr, DimName, EntryKind, ErrorKind, Graph, Mask, Node, NodeId, Op, Pairs,
    Placement, Port, Role, Shape, Stage, TensorType, TypeError, VerifyError, View, infer, verify,
};

/// Bounded-frame context dimension name for global KV caches.
pub(crate) const FRAME_CONTEXT: DimName = DimName::named("FrameContext");

/// Compaction policy for bounded global KV frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoundedKvMode {
    /// Evict oldest post-sink tokens with constant RoPE shift.
    Streaming,
    /// Merge oldest non-sink tokens with log-weight attention bias.
    #[default]
    Merge,
}

fn default_bias_scale() -> f32 {
    1.0
}

/// Configuration for bounded global KV caches with periodic compaction.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BoundedKvConfig {
    pub mode: BoundedKvMode,
    /// Leading attention sink slots, never merged or shifted.
    pub sinks: usize,
    /// Compressed merged KV pool slots for `Merge` mode.
    pub merged: usize,
    /// Exact recent window slots kept after compaction.
    pub window: usize,
    /// Buffer slack width triggering periodic one-shot compaction.
    pub slack: usize,
    /// Local neighbor search radius for cosine merging.
    pub r_nbr: usize,
    /// Weight-penalty coefficient subtracted from pair cosine scores.
    pub weight_penalty: f32,
    /// Multiplicative scale for log-weight attention bias (`1.0` default).
    #[serde(default = "default_bias_scale")]
    pub bias_scale: f32,
    /// Optional cosine threshold for key norm preservation.
    pub cos_norm_gate: Option<f32>,
}

impl Default for BoundedKvConfig {
    fn default() -> Self {
        Self {
            mode: BoundedKvMode::Merge,
            sinks: 64,
            merged: 1024,
            window: 512,
            slack: 512,
            r_nbr: 4,
            weight_penalty: 0.0,
            bias_scale: 1.0,
            cos_norm_gate: None,
        }
    }
}

impl BoundedKvConfig {
    /// Total physical frame capacity `sinks + merged + window + slack`.
    pub fn c_max(&self) -> usize {
        self.sinks + self.merged + self.window + self.slack
    }

    /// Post-compaction active frame length `sinks + merged + window`.
    pub fn c_keep(&self) -> usize {
        self.sinks + self.merged + self.window
    }

    /// Checks 64-row page alignment and parameter bounds.
    pub fn validate(&self) -> Result<(), String> {
        let regions = [
            ("sinks", self.sinks),
            ("merged", self.merged),
            ("window", self.window),
            ("slack", self.slack),
        ];
        for (name, val) in regions {
            if !val.is_multiple_of(64) {
                return Err(format!("{name}={val} must be a multiple of 64"));
            }
        }
        if self.sinks == 0 || self.window == 0 || self.slack == 0 {
            return Err("sinks, window, and slack must be non-zero".into());
        }
        if self.mode == BoundedKvMode::Merge && self.merged == 0 {
            return Err("merged must be non-zero in Merge mode".into());
        }
        if self.r_nbr == 0 {
            return Err("r_nbr must be at least 1".into());
        }
        if !self.weight_penalty.is_finite() || self.weight_penalty < 0.0 {
            return Err("weight_penalty must be finite and non-negative".into());
        }
        if !self.bias_scale.is_finite() || self.bias_scale < 0.0 {
            return Err("bias_scale must be finite and non-negative".into());
        }
        if let Some(g) = self.cos_norm_gate
            && (!g.is_finite() || !(-1.0..=1.0).contains(&g))
        {
            return Err("cos_norm_gate must lie in [-1, 1]".into());
        }
        Ok(())
    }
}

/// Rotary geometry extracted from a global key path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeSpec {
    /// Leading channel offset of the rotated slice.
    pub offset: usize,
    /// Width of the rotated slice, frequency denominator.
    pub width: usize,
    /// Number of active rotary channel pairs.
    pub turned: usize,
    pub theta: f32,
    pub pairs: Pairs,
    /// Optional M-RoPE `(sections, interleaved)` specification.
    pub mrope: Option<([u32; 3], bool)>,
}

impl RopeSpec {
    /// Rotary angle in radians for pair `j` and `delta`.
    pub fn angle(&self, delta: i64, j: usize) -> f32 {
        let (local, denom) = match self.mrope {
            Some((sec, false)) => {
                let (s0, s1, s2) = (sec[0] as usize, sec[1] as usize, sec[2] as usize);
                if j < s0 {
                    (j, 2 * s0)
                } else if j < s0 + s1 {
                    (j - s0, 2 * s1)
                } else {
                    (j - s0 - s1, 2 * s2)
                }
            }
            _ => (j, self.width),
        };
        let inv = 1.0f32 / self.theta.powf((2 * local) as f32 / denom as f32);
        let turns = (delta as f64 * f64::from(inv)).rem_euclid(std::f64::consts::TAU);
        turns as f32
    }

    /// Channel indices `(a, b)` for rotary pair `j`.
    #[inline(always)]
    pub fn pair_idx(&self, j: usize) -> (usize, usize) {
        match self.pairs {
            Pairs::Adjacent => (self.offset + 2 * j, self.offset + 2 * j + 1),
            Pairs::Halves => (self.offset + j, self.offset + j + self.width / 2),
        }
    }

    /// Rotates `head` in place by signed `delta` positions.
    pub fn rotate(&self, head: &mut [f32], delta: i64) {
        if delta == 0 {
            return;
        }
        for j in 0..self.turned {
            let (a, b) = self.pair_idx(j);
            let (sin, cos) = self.angle(delta, j).sin_cos();
            let (xa, xb) = (head[a], head[b]);
            head[a] = xa * cos - xb * sin;
            head[b] = xa * sin + xb * cos;
        }
    }
}

/// One deduplicated global KV pair owned by the graph.
#[derive(Clone, Debug, PartialEq)]
pub struct GlobalKvLayer {
    pub k_kept: u32,
    pub v_kept: u32,
    pub kv_heads: usize,
    pub k_head_dim: usize,
    pub v_head_dim: usize,
    /// Starting head offset inside packed `Role::SlotBias`.
    pub bias_offset: usize,
    pub rope: Option<RopeSpec>,
    /// Count of global causal `Op::Attend` readers sharing this pair.
    pub readers: usize,
}

/// Summary produced by [`apply_bounded_kv`] for runtime compaction.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundedKvPlan {
    pub config: BoundedKvConfig,
    pub layers: Vec<GlobalKvLayer>,
    pub total_bias_heads: usize,
    pub qsa_bypassed: usize,
    pub uses_mrope: bool,
}

impl BoundedKvPlan {
    fn empty(config: BoundedKvConfig) -> Self {
        Self {
            config,
            layers: Vec::new(),
            total_bias_heads: 0,
            qsa_bypassed: 0,
            uses_mrope: false,
        }
    }

    /// Whether any global causal attention layers were rewritten.
    pub fn active(&self) -> bool {
        !self.layers.is_empty()
    }
}

fn cfg_err(message: String) -> VerifyError {
    VerifyError {
        node: None,
        error: TypeError {
            kind: ErrorKind::Value,
            message,
        },
    }
}

fn fixed_dim(g: &Graph, e: &DimExpr) -> Result<usize, VerifyError> {
    e.value(&g.dims, &|_| None)
        .map(|v| v as usize)
        .ok_or_else(|| cfg_err(format!("expected fixed dimension, got {e}")))
}

/// Entry index owning each node via its input sources.
fn node_owners(g: &Graph) -> Vec<Option<u32>> {
    let mut out = Vec::with_capacity(g.nodes.len());
    for n in &g.nodes {
        let own = match n.op {
            Op::Input { entry, .. } => Some(entry),
            _ => n
                .args
                .iter()
                .find_map(|a| out.get(a.0 as usize).copied().flatten()),
        };
        out.push(own);
    }
    out
}

#[derive(Clone, Copy)]
struct FoundRope {
    node: NodeId,
    spec: RopeSpec,
    is_mrope: bool,
}

/// Walks back from `start` to locate rotary stage and offset.
fn find_rope(g: &Graph, start: NodeId) -> Option<FoundRope> {
    let mut visited = HashSet::new();
    walk_rope(g, start, 0, &mut visited)
}

fn walk_rope(
    g: &Graph,
    id: NodeId,
    offset: usize,
    visited: &mut HashSet<(NodeId, usize)>,
) -> Option<FoundRope> {
    if !visited.insert((id, offset)) {
        return None;
    }
    let node = g.node(id);
    match &node.op {
        Op::Row(row) => {
            for stage in &row.0 {
                match *stage {
                    Stage::Rope {
                        theta,
                        pairs,
                        turned,
                    } => {
                        let width = fixed_dim(g, node.ty.shape.0.last()?).ok()?;
                        let half = width / 2;
                        let spec = RopeSpec {
                            offset,
                            width,
                            turned: turned.map_or(half, |t| (t as usize).min(half)),
                            theta,
                            pairs,
                            mrope: None,
                        };
                        return Some(FoundRope {
                            node: id,
                            spec,
                            is_mrope: false,
                        });
                    }
                    Stage::Mrope {
                        theta,
                        sections,
                        interleaved,
                        pairs,
                    } => {
                        let width = fixed_dim(g, node.ty.shape.0.last()?).ok()?;
                        let spec = RopeSpec {
                            offset,
                            width,
                            turned: width / 2,
                            theta,
                            pairs,
                            mrope: Some((sections, interleaved)),
                        };
                        return Some(FoundRope {
                            node: id,
                            spec,
                            is_mrope: true,
                        });
                    }
                    _ => {}
                }
            }
            node.args
                .first()
                .and_then(|&a| walk_rope(g, a, offset, visited))
        }
        Op::View(View::Concat) => {
            let left = node.args[0];
            if let Some(hit) = walk_rope(g, left, offset, visited) {
                return Some(hit);
            }
            let left_w = fixed_dim(g, g.node(left).ty.shape.0.last()?).ok()?;
            walk_rope(g, node.args[1], offset + left_w, visited)
        }
        Op::View(
            View::Reshape(_) | View::Permute(_) | View::Slice { .. } | View::Expand { .. },
        )
        | Op::Cast(_) => node
            .args
            .first()
            .and_then(|&a| walk_rope(g, a, offset, visited)),
        _ => None,
    }
}

/// Global causal attention node flagged for optional QSA bypass.
struct GlobalReader {
    attend: NodeId,
    drop_picked: bool,
}

fn remap_kept_op(op: &mut Op, map: &[Option<u32>]) {
    let mv = |k: &mut u32| *k = map[*k as usize].expect("live kept");
    match op {
        Op::Append(k) | Op::Compact(k) => mv(k),
        Op::Delta(d) => {
            if let Some(k) = &mut d.state {
                mv(k);
            }
        }
        Op::Ssm(s) => {
            if let Some(k) = &mut s.state {
                mv(k);
            }
        }
        Op::Conv(c) => {
            if let Some(k) = &mut c.state {
                mv(k);
            }
        }
        Op::Qsa(q) => {
            if let Some(k) = &mut q.block_cache {
                mv(k);
            }
        }
        Op::GroupIndex(gi) => {
            if let Some(k) = &mut gi.raw_state {
                mv(k);
            }
            if let Some(k) = &mut gi.group_cache {
                mv(k);
            }
        }
        Op::Hca(h) => {
            if let Some(k) = &mut h.state {
                mv(k);
            }
        }
        _ => {}
    }
}

fn mark_kept_used(op: &Op, used: &mut [bool]) {
    match op {
        Op::Append(k) | Op::Compact(k) => used[*k as usize] = true,
        Op::Delta(d) => {
            if let Some(k) = d.state {
                used[k as usize] = true;
            }
        }
        Op::Ssm(s) => {
            if let Some(k) = s.state {
                used[k as usize] = true;
            }
        }
        Op::Conv(c) => {
            if let Some(k) = c.state {
                used[k as usize] = true;
            }
        }
        Op::Qsa(q) => {
            if let Some(k) = q.block_cache {
                used[k as usize] = true;
            }
        }
        Op::GroupIndex(gi) => {
            if let Some(k) = gi.raw_state {
                used[k as usize] = true;
            }
            if let Some(k) = gi.group_cache {
                used[k as usize] = true;
            }
        }
        Op::Hca(h) => {
            if let Some(k) = h.state {
                used[k as usize] = true;
            }
        }
        _ => {}
    }
}

/// Drops dead `Op::Qsa` nodes and their unreferenced kept caches.
fn prune_qsa(g: &mut Graph, dropped_qsa: &HashSet<NodeId>) {
    if dropped_qsa.is_empty() {
        return;
    }
    let mut dead_kept: HashSet<u32> = HashSet::new();
    for &qid in dropped_qsa {
        let qn = g.node(qid);
        if let Op::Qsa(q) = qn.op
            && let Some(bk) = q.block_cache
        {
            dead_kept.insert(bk);
        }
        if let Some(&k_arg) = qn.args.get(1)
            && let Op::Append(ik) = g.node(k_arg).op
        {
            dead_kept.insert(ik);
        }
    }
    // Keep any kept slot still read by non-dropped nodes.
    for (i, n) in g.nodes.iter().enumerate() {
        let id = NodeId(i as u32);
        if dropped_qsa.contains(&id) {
            continue;
        }
        if let Op::Append(k) = n.op
            && dead_kept.contains(&k)
        {
            continue;
        }
        for &a in &n.args {
            if let Op::Append(k) = g.node(a).op {
                dead_kept.remove(&k);
            }
        }
    }
    let mut live = vec![false; g.nodes.len()];
    let mut stack = Vec::new();
    for e in &g.entries {
        for o in &e.outputs {
            stack.push(o.node.0 as usize);
        }
    }
    for (i, n) in g.nodes.iter().enumerate() {
        let id = NodeId(i as u32);
        if dropped_qsa.contains(&id) {
            continue;
        }
        let dropped_append =
            matches!(n.op, Op::Append(k) | Op::Compact(k) if dead_kept.contains(&k));
        if n.op.keeps() && !dropped_append {
            stack.push(i);
        }
    }
    while let Some(i) = stack.pop() {
        if live[i] {
            continue;
        }
        live[i] = true;
        for &a in &g.nodes[i].args {
            stack.push(a.0 as usize);
        }
    }
    let mut old_to_new: Vec<Option<NodeId>> = vec![None; g.nodes.len()];
    let mut new_nodes = Vec::with_capacity(g.nodes.len());
    for (i, n) in g.nodes.iter().enumerate() {
        if !live[i] {
            continue;
        }
        let mut node = n.clone();
        for a in &mut node.args {
            *a = old_to_new[a.0 as usize].expect("live arg");
        }
        old_to_new[i] = Some(NodeId(new_nodes.len() as u32));
        new_nodes.push(node);
    }
    let mut used_kept = vec![false; g.kept.len()];
    for n in &new_nodes {
        mark_kept_used(&n.op, &mut used_kept);
    }
    let mut kept_map: Vec<Option<u32>> = vec![None; g.kept.len()];
    let mut new_kept = Vec::with_capacity(g.kept.len());
    for (i, k) in g.kept.iter().enumerate() {
        if used_kept[i] {
            kept_map[i] = Some(new_kept.len() as u32);
            new_kept.push(k.clone());
        }
    }
    for n in &mut new_nodes {
        remap_kept_op(&mut n.op, &kept_map);
    }
    for e in &mut g.entries {
        for o in &mut e.outputs {
            o.node = old_to_new[o.node.0 as usize].expect("live output");
        }
    }
    let old_regions = std::mem::take(&mut g.regions);
    g.nodes = new_nodes;
    g.kept = new_kept;
    for mut r in old_regions {
        let mut lo = u32::MAX;
        let mut hi = 0u32;
        for u in r.start.0..r.end.0 {
            if let Some(mapped) = old_to_new[u as usize] {
                lo = lo.min(mapped.0);
                hi = hi.max(mapped.0 + 1);
            }
        }
        if lo < hi {
            r.start = NodeId(lo);
            r.end = NodeId(hi);
            for o in &mut r.outputs {
                *o = old_to_new[o.0 as usize].expect("live region output");
            }
            r.inputs = g.reads(r.start, r.end);
            g.regions.push(r);
        }
    }
}

/// Rewrites `graph` in place for bounded global KV caching.
pub fn apply_bounded_kv(
    graph: &mut Graph,
    cfg: &BoundedKvConfig,
) -> Result<BoundedKvPlan, VerifyError> {
    cfg.validate().map_err(cfg_err)?;
    let c_max = cfg.c_max() as u64;
    let owners = node_owners(graph);
    let mut readers = Vec::new();
    for (i, n) in graph.nodes.iter().enumerate() {
        let Op::Attend(a) = &n.op else {
            continue;
        };
        if !a.ragged || a.mask != Mask::Causal || a.tree {
            continue;
        }
        let Some(entry) = owners[i] else {
            continue;
        };
        if graph.entries[entry as usize].kind != EntryKind::Step {
            continue;
        }
        let (k_append, v_append) = (n.args[1], n.args[2]);
        let (Op::Append(k_kept), Op::Append(v_kept)) = (
            graph.node(k_append).op.clone(),
            graph.node(v_append).op.clone(),
        ) else {
            continue;
        };
        if graph.kept[k_kept as usize].rank() != 4 || graph.kept[v_kept as usize].rank() != 4 {
            continue;
        }
        readers.push(GlobalReader {
            attend: NodeId(i as u32),
            drop_picked: a.picked,
        });
    }
    if readers.is_empty() {
        return Ok(BoundedKvPlan::empty(*cfg));
    }

    // Always bypass QSA under bounded-KV compaction.
    let mut dropped_qsa = HashSet::new();
    for r in &readers {
        if !r.drop_picked {
            continue;
        }
        let node = &mut graph.nodes[r.attend.0 as usize];
        if let Op::Attend(a) = &mut node.op
            && let Some(idx) = a.ids_arg()
        {
            let picked_id = node.args.remove(idx);
            a.picked = false;
            if matches!(graph.node(picked_id).op, Op::Qsa(_)) {
                dropped_qsa.insert(picked_id);
            }
        }
    }
    let qsa_bypassed = dropped_qsa.len();
    prune_qsa(graph, &dropped_qsa);

    // Re-scan surviving global readers and deduplicate KV pairs.
    let owners = node_owners(graph);
    let mut post_readers = Vec::new();
    let mut pair_to_layer: HashMap<(u32, u32), usize> = HashMap::new();
    let mut layers: Vec<GlobalKvLayer> = Vec::new();
    let mut global_appends: HashSet<NodeId> = HashSet::new();
    let mut total_bias_heads = 0usize;
    let mut entries_with_global: Vec<u32> = Vec::new();
    let mut rope_nodes: HashSet<NodeId> = HashSet::new();
    let mut uses_mrope = false;

    for (i, n) in graph.nodes.iter().enumerate() {
        let Op::Attend(a) = &n.op else {
            continue;
        };
        if !a.ragged || a.mask != Mask::Causal || a.tree || a.slot_bias {
            continue;
        }
        let Some(entry) = owners[i] else {
            continue;
        };
        if graph.entries[entry as usize].kind != EntryKind::Step {
            continue;
        }
        let (k_append, v_append) = (n.args[1], n.args[2]);
        let (Op::Append(k_kept), Op::Append(v_kept)) = (
            graph.node(k_append).op.clone(),
            graph.node(v_append).op.clone(),
        ) else {
            continue;
        };
        if graph.kept[k_kept as usize].rank() != 4 || graph.kept[v_kept as usize].rank() != 4 {
            continue;
        }
        if !entries_with_global.contains(&entry) {
            entries_with_global.push(entry);
        }
        global_appends.insert(k_append);
        global_appends.insert(v_append);
        if let Some(hit) = find_rope(graph, n.args[0]) {
            if hit.is_mrope {
                uses_mrope = true;
            } else {
                rope_nodes.insert(hit.node);
            }
        }
        let k_rope = find_rope(graph, graph.node(k_append).args[0]);
        if let Some(hit) = k_rope {
            if hit.is_mrope {
                uses_mrope = true;
            } else {
                rope_nodes.insert(hit.node);
            }
        }
        let owner_idx = match pair_to_layer.get(&(k_kept, v_kept)).copied() {
            Some(idx) => {
                layers[idx].readers += 1;
                idx
            }
            None => {
                let k_ty = &graph.kept[k_kept as usize];
                let v_ty = &graph.kept[v_kept as usize];
                let kv_heads = fixed_dim(graph, &k_ty.shape.0[2])?;
                let k_head_dim = fixed_dim(graph, &k_ty.shape.0[3])?;
                let v_head_dim = fixed_dim(graph, &v_ty.shape.0[3])?;
                let idx = layers.len();
                layers.push(GlobalKvLayer {
                    k_kept,
                    v_kept,
                    kv_heads,
                    k_head_dim,
                    v_head_dim,
                    bias_offset: total_bias_heads,
                    rope: k_rope.map(|h| h.spec),
                    readers: 1,
                });
                pair_to_layer.insert((k_kept, v_kept), idx);
                total_bias_heads += kv_heads;
                idx
            }
        };
        post_readers.push((NodeId(i as u32), entry, owner_idx));
    }

    // Step 3: Declare FrameContext and rebind owned global kept tensors.
    if let Some(d) = graph.dims.iter_mut().find(|d| d.name == FRAME_CONTEXT) {
        d.size = tessera_graph::Size::Bounded(c_max);
    } else {
        graph.dims.push(Dim::bounded(FRAME_CONTEXT, c_max));
    }
    for layer in &layers {
        graph.kept[layer.k_kept as usize].shape.0[1] = DimExpr::Dim(FRAME_CONTEXT);
        graph.kept[layer.v_kept as usize].shape.0[1] = DimExpr::Dim(FRAME_CONTEXT);
    }

    // Step 4: Prepend FramePositions, SlotBias, and bias slice nodes.
    let mut prefix: Vec<Node> = Vec::new();
    let mut frame_pos_by_entry: HashMap<u32, NodeId> = HashMap::new();
    let mut bias_slices_by_entry: HashMap<u32, Vec<NodeId>> = HashMap::new();

    for &entry in &entries_with_global {
        let e = &mut graph.entries[entry as usize];
        let fp_port = e.inputs.len() as u32;
        let fp_ty = TensorType::new([DimName::Rows], DType::U32);
        e.inputs.push(Port {
            role: Role::FramePositions,
            ty: fp_ty.clone(),
        });
        let fp_id = NodeId(prefix.len() as u32);
        prefix.push(Node {
            op: Op::Input {
                entry,
                port: fp_port,
            },
            args: Vec::new(),
            ty: fp_ty,
            numerics: None,
        });
        frame_pos_by_entry.insert(entry, fp_id);

        let sb_port = e.inputs.len() as u32;
        let sb_ty = TensorType {
            shape: Shape(vec![
                DimName::Seqs.into(),
                FRAME_CONTEXT.into(),
                DimExpr::Const(total_bias_heads as u64),
            ]),
            dtype: DType::F32,
            placement: Placement::Replicated,
        };
        e.inputs.push(Port {
            role: Role::SlotBias,
            ty: sb_ty.clone(),
        });
        let sb_id = NodeId(prefix.len() as u32);
        prefix.push(Node {
            op: Op::Input {
                entry,
                port: sb_port,
            },
            args: Vec::new(),
            ty: sb_ty,
            numerics: None,
        });

        let mut slices = Vec::with_capacity(layers.len());
        if layers.len() == 1 {
            slices.push(sb_id);
        } else {
            for layer in &layers {
                let slice_id = NodeId(prefix.len() as u32);
                let slice_ty = TensorType {
                    shape: Shape(vec![
                        DimName::Seqs.into(),
                        FRAME_CONTEXT.into(),
                        DimExpr::Const(layer.kv_heads as u64),
                    ]),
                    dtype: DType::F32,
                    placement: Placement::Replicated,
                };
                prefix.push(Node {
                    op: Op::View(View::Slice {
                        axis: 2,
                        start: DimExpr::Const(layer.bias_offset as u64),
                        len: DimExpr::Const(layer.kv_heads as u64),
                    }),
                    args: vec![sb_id],
                    ty: slice_ty,
                    numerics: None,
                });
                slices.push(slice_id);
            }
        }
        bias_slices_by_entry.insert(entry, slices);
    }

    let shift = prefix.len() as u32;
    let map_old = |id: NodeId| NodeId(id.0 + shift);

    let mut new_nodes = Vec::with_capacity(prefix.len() + graph.nodes.len());
    new_nodes.extend(prefix);
    for n in &graph.nodes {
        let mut node = n.clone();
        for a in &mut node.args {
            *a = map_old(*a);
        }
        new_nodes.push(node);
    }
    graph.nodes = new_nodes;

    for e in &mut graph.entries {
        for o in &mut e.outputs {
            o.node = map_old(o.node);
        }
    }
    for r in &mut graph.regions {
        r.start = map_old(r.start);
        r.end = map_old(r.end);
        for o in &mut r.outputs {
            *o = map_old(*o);
        }
    }

    // Step 5: Wire FramePositions and SlotBias into global layers only.
    for &(att_old, entry, owner_idx) in &post_readers {
        let att_id = map_old(att_old);
        let fp_id = frame_pos_by_entry[&entry];
        let sb_slice = bias_slices_by_entry[&entry][owner_idx];
        let node = &mut graph.nodes[att_id.0 as usize];
        node.args[4] = fp_id;
        if let Op::Attend(a) = &mut node.op {
            a.slot_bias = true;
        }
        node.args.push(sb_slice);
    }

    for &app_old in &global_appends {
        let entry = owners[app_old.0 as usize].expect("append owner");
        let fp_id = frame_pos_by_entry[&entry];
        graph.nodes[map_old(app_old).0 as usize].args[2] = fp_id;
    }

    for &rope_old in &rope_nodes {
        let entry = owners[rope_old.0 as usize].expect("rope owner");
        let fp_id = frame_pos_by_entry[&entry];
        let node = &mut graph.nodes[map_old(rope_old).0 as usize];
        if let Op::Row(row) = &node.op {
            let mut arg_idx = 1usize;
            for stage in &row.0 {
                if matches!(stage, Stage::Rope { .. }) {
                    node.args[arg_idx] = fp_id;
                }
                arg_idx += stage.operands();
            }
        }
    }

    // Refresh region external reads and re-infer all node types.
    for k in 0..graph.regions.len() {
        let (start, end) = (graph.regions[k].start, graph.regions[k].end);
        graph.regions[k].inputs = graph.reads(start, end);
    }
    for i in 0..graph.nodes.len() {
        let args: Vec<TensorType> = graph.nodes[i]
            .args
            .iter()
            .map(|a| graph.nodes[a.0 as usize].ty.clone())
            .collect();
        let refs: Vec<&TensorType> = args.iter().collect();
        let ty = infer(graph, &graph.nodes[i].op, &refs).map_err(|error| VerifyError {
            node: Some(i as u32),
            error,
        })?;
        graph.nodes[i].ty = ty;
    }
    verify(graph)?;

    Ok(BoundedKvPlan {
        config: *cfg,
        layers,
        total_bias_heads,
        qsa_bypassed,
        uses_mrope,
    })
}

/// Kept buffer indices owned by ragged global causal attention.
pub(crate) fn global_kept_indices(graph: &Graph) -> Vec<usize> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for node in &graph.nodes {
        let Op::Attend(a) = &node.op else {
            continue;
        };
        if !a.ragged || !matches!(a.mask, Mask::Causal) || node.args.len() < 3 {
            continue;
        }
        let Op::Append(ki) = graph.node(node.args[1]).op else {
            continue;
        };
        let Op::Append(vi) = graph.node(node.args[2]).op else {
            continue;
        };
        if seen.insert(ki as usize) {
            out.push(ki as usize);
        }
        if seen.insert(vi as usize) {
            out.push(vi as usize);
        }
    }
    out
}
