//! Two-pass causal DSpark cached-KV beam-tree config, state, and planning.

use tessera_graph::{
    DType, DimExpr, DimName, Graph, Node, NodeId, Op, Output, Parts, Placement, Role,
    Row as GraphRow, Select, Shape, Stage, TensorType, View,
};

/// Default draft passes (`1` = disabled, zero overhead).
pub const DEFAULT_PASSES: usize = 1;
/// Default parallel depth-1 forks batched in Pass 2.
pub const DEFAULT_WIDTH: usize = 2;
/// Default minimum percent confidence for chaining past one block.
pub const DEFAULT_CHAIN_CONF: usize = 75;
/// Default max logit gap (0.01 units) for depth-1 forks.
pub const DEFAULT_FORK_GAP: usize = 200;
const TOP_CANDS: usize = 8;

/// Runtime configuration for opt-in two-pass causal beam-tree drafting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BeamCfg {
    pub passes: usize,
    pub width: usize,
    pub chain_conf_pct: usize,
    pub fork_gap_cent: usize,
}

impl BeamCfg {
    /// Reads `spec:beam_*` knobs from `knob`.
    pub fn from_knob(knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        Self {
            passes: knob("spec", "beam_passes")
                .unwrap_or(DEFAULT_PASSES)
                .clamp(1, 2),
            width: knob("spec", "beam_width")
                .unwrap_or(DEFAULT_WIDTH)
                .clamp(1, 4),
            chain_conf_pct: knob("spec", "beam_chain_conf")
                .unwrap_or(DEFAULT_CHAIN_CONF)
                .clamp(0, 100),
            fork_gap_cent: knob("spec", "beam_fork_gap")
                .unwrap_or(DEFAULT_FORK_GAP)
                .clamp(0, 1000),
        }
    }

    /// Whether two-pass cached-KV beam expansion is enabled.
    pub fn on(self) -> bool {
        self.passes >= 2
    }

    /// Compact 8-byte tag for cross-rank mode agreement.
    pub fn mode_tag(self) -> [u8; 8] {
        if !self.on() {
            return [0u8; 8];
        }
        let mut tag = [0u8; 8];
        tag[0] = self.passes as u8;
        tag[1] = self.width as u8;
        tag[2] = self.chain_conf_pct as u8;
        let gap = (self.fork_gap_cent as u16).to_le_bytes();
        tag[3] = gap[0];
        tag[4] = gap[1];
        tag
    }
}

/// Attached Entry-0 output indices for Pass-1 step-0 top-K candidates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BeamOutputs {
    pub ids_out: usize,
    pub vals_out: usize,
    pub k: usize,
    pub vocab: u32,
}

impl BeamOutputs {
    /// Bitmask bits enabling step-0 candidate extraction on Entry 0.
    pub fn extra_bits(self) -> u32 {
        (1u32 << self.ids_out.min(30)) | (1u32 << self.vals_out.min(30))
    }

    /// Filters padded (`>= vocab`) and non-finite step-0 outputs.
    pub fn parse_top1(self, ids: &[u32], vals: &[f32]) -> Vec<(u32, f32)> {
        let len = ids.len().min(vals.len()).min(self.k);
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let (id, v) = (ids[i], vals[i]);
            if id < self.vocab && v.is_finite() && !out.iter().any(|&(t, _)| t == id) {
                out.push((id, v));
            }
        }
        out
    }
}

/// Runtime state and counters for two-pass cached-KV beam drafting.
#[derive(Clone, Copy, Debug)]
pub struct BeamState {
    pub cfg: BeamCfg,
    pub out: Option<BeamOutputs>,
    pub has_cached: bool,
    pub launches: u64,
    pub batched: u64,
    pub chains: u64,
}

impl BeamState {
    pub fn new(cfg: BeamCfg, out: Option<BeamOutputs>, has_cached: bool) -> Self {
        Self {
            cfg,
            out,
            has_cached,
            launches: 0,
            batched: 0,
            chains: 0,
        }
    }

    pub fn enabled(&self) -> bool {
        self.cfg.on() && self.has_cached
    }

    pub fn chain_enabled(&self) -> bool {
        self.enabled() && self.cfg.chain_conf_pct > 0
    }

    pub fn is_beam_out(&self, idx: usize) -> bool {
        self.out
            .is_some_and(|o| idx == o.ids_out || idx == o.vals_out)
    }

    pub fn mode_tag(&self, batch_cap: u8) -> [u8; 8] {
        if !self.enabled() {
            return [0u8; 8];
        }
        let mut tag = self.cfg.mode_tag();
        tag[5] = batch_cap;
        tag
    }

    pub fn stats(&self) -> (u64, u64, u64) {
        (self.launches, self.batched, self.chains)
    }

    pub fn note_launch(&mut self, picks: usize) {
        self.launches += 1;
        if picks > 1 {
            self.batched += 1;
        }
    }

    pub fn note_chain(&mut self) {
        self.chains += 1;
    }
}

fn bf16_ceil(vocab: u64) -> f32 {
    let bits = (vocab as f32).to_bits();
    f32::from_bits(if bits & 0xffff == 0 {
        bits
    } else {
        (bits & !0xffff) + 0x1_0000
    })
}

fn peel_view(graph: &Graph, mut id: NodeId) -> NodeId {
    while matches!(graph.node(id).op, Op::View(View::Reshape(_))) {
        id = graph.node(id).args[0];
    }
    id
}

/// Walks `ids` tree to find step-0 `(scores, cands_f)`.
fn find_step0_scores(graph: &Graph, root: NodeId) -> Option<(NodeId, Option<NodeId>)> {
    let mut cur = root;
    if graph.node(cur).op == Op::Cast(DType::U32) {
        cur = graph.node(cur).args[0];
    }
    loop {
        cur = peel_view(graph, cur);
        match &graph.node(cur).op {
            Op::View(View::Concat) => cur = graph.node(cur).args[0],
            Op::Cast(DType::F32) => cur = graph.node(cur).args[0],
            Op::Select(Select::Take) => {
                let [cands_s, pick_s] = graph.node(cur).args[..] else {
                    return None;
                };
                if let Op::Select(Select::TopK { .. }) = graph.node(pick_s).op {
                    return Some((graph.node(pick_s).args[0], Some(cands_s)));
                }
                return None;
            }
            Op::Select(Select::TopK { .. }) => return Some((graph.node(cur).args[0], None)),
            _ => return None,
        }
    }
}

/// Attaches step-0 top-K candidate outputs on Entry 0 before sharding.
pub fn attach_beam_outputs(
    graph: &mut Graph,
    cfg: BeamCfg,
    has_cached: bool,
    parts: Option<&Parts>,
) -> Option<BeamOutputs> {
    if !cfg.on() || !has_cached {
        return None;
    }
    let entry = graph.entries.first()?;
    let tokens_node = entry.outputs.iter().find(|o| o.role == Role::Tokens)?.node;
    let logits_node = entry.outputs.iter().find(|o| o.role == Role::Logits)?.node;
    let vocab = graph
        .node(logits_node)
        .ty
        .shape
        .0
        .last()?
        .value(&graph.dims, &|_| None)?;
    if vocab == 0 || vocab > (1u64 << 24) {
        return None;
    }
    let (cur0, cands0) = find_step0_scores(graph, tokens_node)?;
    let cur0_ty = graph.node(cur0).ty.clone();
    if cur0_ty.rank() != 2 || !cur0_ty.dtype.is_float() {
        return None;
    }
    let width = cur0_ty.shape.0[1].value(&graph.dims, &|_| None)? as usize;
    let min_shard = match (cands0.is_some(), parts) {
        (true, _) => width,
        (false, Some(p)) if p.ranks() > 1 => p
            .counts(width)
            .and_then(|c| c.into_iter().min())
            .unwrap_or(width),
        (false, _) => width,
    };
    let k = TOP_CANDS.min(min_shard);
    if k < 2 {
        return None;
    }
    let rows_expr = cur0_ty.shape.0[0].clone();
    let k_expr = DimExpr::Const(k as u64);
    let mut push = |op: Op, args: Vec<NodeId>, shape: Shape, dtype: DType| -> NodeId {
        let id = NodeId(graph.nodes.len() as u32);
        graph.nodes.push(Node {
            op,
            args,
            ty: TensorType {
                shape,
                dtype,
                placement: Placement::Replicated,
            },
            numerics: None,
        });
        id
    };
    let out_shape = Shape(vec![rows_expr.clone(), k_expr.clone()]);
    let (ids_id, vals_id) = if let Some(cands_s) = cands0 {
        // Map TopK padding slots to sentinel via exact-f32 concat.
        let pick = push(
            Op::Select(Select::TopK { k: k_expr }),
            vec![cur0],
            out_shape.clone(),
            DType::U32,
        );
        let one_shape = Shape(vec![rows_expr.clone(), DimExpr::Const(1)]);
        let first_c = push(
            Op::View(View::Slice {
                axis: 1,
                start: 0u64.into(),
                len: 1u64.into(),
            }),
            vec![cands_s],
            one_shape.clone(),
            DType::F32,
        );
        let pad_col = push(
            Op::Row(GraphRow(vec![
                Stage::Scale(0.0),
                Stage::Shift(bf16_ceil(vocab)),
            ])),
            vec![first_c],
            one_shape,
            DType::F32,
        );
        let ext_shape = Shape(vec![rows_expr, DimExpr::Const((width + 1) as u64)]);
        let cands_ext = push(
            Op::View(View::Concat),
            vec![cands_s, pad_col],
            ext_shape,
            DType::F32,
        );
        let id_f = push(
            Op::Select(Select::Take),
            vec![cands_ext, pick],
            out_shape.clone(),
            DType::F32,
        );
        let top_ids = push(
            Op::Cast(DType::U32),
            vec![id_f],
            out_shape.clone(),
            DType::U32,
        );
        let top_vals = push(
            Op::Select(Select::Take),
            vec![cur0, pick],
            out_shape,
            cur0_ty.dtype,
        );
        (top_ids, top_vals)
    } else {
        let top_ids = push(
            Op::Select(Select::TopK { k: k_expr }),
            vec![cur0],
            out_shape.clone(),
            DType::U32,
        );
        let top_vals = push(
            Op::Select(Select::Take),
            vec![cur0, top_ids],
            out_shape,
            cur0_ty.dtype,
        );
        (top_ids, top_vals)
    };
    let outputs = &mut graph.entries[0].outputs;
    let ids_out = outputs.len();
    outputs.push(Output {
        role: Role::Tokens,
        node: ids_id,
    });
    let vals_out = outputs.len();
    outputs.push(Output {
        role: Role::Taps,
        node: vals_id,
    });
    Some(BeamOutputs {
        ids_out,
        vals_out,
        k,
        vocab: vocab as u32,
    })
}

/// Whether `graph` supports Entry-1 cached-KV Pass 2 (`Role::Tokens`).
pub fn has_cached_entry(graph: &Graph) -> bool {
    graph.entries.len() >= 2
        && graph.entries[1].inputs.len() >= 6
        && graph.entries[1]
            .outputs
            .iter()
            .any(|o| o.role == Role::Tokens)
        && !graph.entries[0]
            .outputs
            .iter()
            .any(|o| o.role == Role::Candidates)
}

/// Input sizes for an Entry-1 cached-KV launch (`Rows` omitted).
pub fn cached_sizes(slots: usize, ctx_bucket: u64, picks: usize) -> [(DimName, u64); 4] {
    [
        (DimName::Seqs, slots as u64),
        (DimName::Context, ctx_bucket),
        (DimName::Segments, picks as u64),
        (DimName::Picks, picks as u64),
    ]
}

/// One fork scheduled for the batched cached-KV Pass-2 launch.
#[derive(Clone, Debug, PartialEq)]
pub struct BeamFork {
    /// Leading concrete token(s) placed at `start + pos_offset`.
    pub seed: Vec<u32>,
    /// Offset from Pass-1 `start` (`1` fork, `draft_k` chain).
    pub pos_offset: usize,
    /// Depth-1 log-probability of `seed[0]` under Pass 1.
    pub root_lp: f32,
    /// True when extending past Pass 1's full block.
    pub is_chain: bool,
}

/// Pass-2 execution plan derived from Pass 1 outputs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BeamPlan {
    pub forks: Vec<BeamFork>,
}

/// One node in the two-pass causal speculative beam tree.
#[derive(Clone, Debug, PartialEq)]
pub struct BeamNode {
    pub token: u32,
    pub parent: Option<usize>,
    pub depth: u16,
    pub log_prob: f32,
    pub cum_log_prob: f32,
}

/// Causal beam tree and best linear draft path.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BeamTree {
    pub nodes: Vec<BeamNode>,
    pub best_linear: Vec<u32>,
    pub best_lps: Option<Vec<f32>>,
}

impl BeamTree {
    /// Top `max_nodes` nodes in parent-before-child order by `cum_log_prob`.
    pub fn truncate(&self, max_nodes: usize) -> Vec<BeamNode> {
        if self.nodes.is_empty() || max_nodes == 0 {
            return Vec::new();
        }
        let cap = max_nodes.min(self.nodes.len());
        let mut keep = vec![false; self.nodes.len()];
        keep[0] = true;
        let mut count = 1usize;
        let mut order: Vec<usize> = (1..self.nodes.len()).collect();
        order.sort_by(|&a, &b| {
            self.nodes[b]
                .cum_log_prob
                .total_cmp(&self.nodes[a].cum_log_prob)
                .then_with(|| a.cmp(&b))
        });
        for idx in order {
            if count >= cap {
                break;
            }
            let mut chain = Vec::new();
            let mut cur = Some(idx);
            while let Some(c) = cur {
                if keep[c] {
                    break;
                }
                chain.push(c);
                cur = self.nodes[c].parent;
            }
            if count + chain.len() <= cap {
                for c in chain {
                    keep[c] = true;
                    count += 1;
                }
            }
        }
        let mut remap = vec![usize::MAX; self.nodes.len()];
        let mut out = Vec::with_capacity(count);
        for (old, node) in self.nodes.iter().enumerate() {
            if !keep[old] {
                continue;
            }
            let new_idx = out.len();
            remap[old] = new_idx;
            out.push(BeamNode {
                token: node.token,
                parent: node.parent.map(|p| remap[p]),
                depth: node.depth,
                log_prob: node.log_prob,
                cum_log_prob: node.cum_log_prob,
            });
        }
        out
    }
}

/// Page-copy and page-table updates for prefix-shared batched Pass 2.
pub struct BatchPages {
    pub copies: Vec<(u32, u32, usize)>,
    pub slot_pages: Vec<(u32, Vec<u32>)>,
    pub restore: Vec<(u32, Vec<u32>)>,
}

/// Page-pool geometry for prefix-shared batched Pass-2 planning.
pub struct BatchGeom {
    pub base_slot: u32,
    pub slots: usize,
    pub lane_width: usize,
    pub table_len: usize,
    pub page: usize,
    pub blocked: bool,
    pub pool_pages: usize,
    pub base_start: usize,
    pub block: usize,
}

impl BatchGeom {
    pub fn from_pool(
        (base_slot, slots, base_start, block): (u32, usize, usize, usize),
        (table_len, page, blocked, pool_pages): (usize, usize, bool, usize),
    ) -> Self {
        Self {
            base_slot,
            slots,
            lane_width: table_len.checked_div(slots).unwrap_or(0),
            table_len,
            page,
            blocked,
            pool_pages,
            base_start,
            block,
        }
    }
}

/// Plans zero-copy prefix sharing across `forks` on paged KV slots.
pub fn plan_batch_pages(g: BatchGeom, forks: &[BeamFork]) -> Option<BatchPages> {
    let n = forks.len();
    if n <= 1 || g.base_slot != 0 || g.slots < n || g.blocked || g.lane_width == 0 {
        return None;
    }
    let off = forks[0].pos_offset;
    if forks.iter().any(|f| f.pos_offset != off) {
        return None;
    }
    let width = g.lane_width;
    if g.table_len != g.slots.checked_mul(width)? || g.pool_pages < g.table_len {
        return None;
    }
    let fork_start = g.base_start + off;
    let tail_page = fork_start / g.page;
    let end_page = (fork_start + g.block - 1) / g.page;
    if end_page >= width {
        return None;
    }
    let lead = fork_start % g.page;
    let mut copies = Vec::new();
    let mut slot_pages = Vec::with_capacity(n - 1);
    let mut restore = Vec::with_capacity(n - 1);
    for b in 1..n {
        if lead > 0 {
            copies.push((tail_page as u32, (b * width + tail_page) as u32, lead));
        }
        let mut pages = Vec::with_capacity(end_page + 1);
        pages.extend((0..tail_page).map(|p| p as u32));
        pages.extend((tail_page..=end_page).map(|p| (b * width + p) as u32));
        slot_pages.push((b as u32, pages));
        restore.push((
            b as u32,
            (0..=end_page).map(|p| (b * width + p) as u32).collect(),
        ));
    }
    Some(BatchPages {
        copies,
        slot_pages,
        restore,
    })
}

/// Packed token, position, and slot vectors for an Entry-1 launch.
pub struct CachedInputs {
    pub toks: Vec<u32>,
    pub pos: Vec<u32>,
    pub slots: Vec<u32>,
    pub max_end: usize,
}

/// Packs batched Pass-2 fork inputs for Entry 1.
pub fn pack_cached_inputs(
    slots: &[u32],
    base_start: usize,
    forks: &[BeamFork],
    (block, mask_token, max_slots, max_ctx): (usize, u32, usize, usize),
) -> Option<CachedInputs> {
    let total = forks.len() * block;
    let (mut toks, mut pos, mut blk_slots) = (
        Vec::with_capacity(total),
        Vec::with_capacity(total),
        Vec::with_capacity(total),
    );
    let mut max_end = 0usize;
    for (&slot, fork) in slots.iter().zip(forks) {
        let start = base_start + fork.pos_offset;
        if slot as usize >= max_slots || start + block > max_ctx {
            return None;
        }
        max_end = max_end.max(start + block);
        let keep = fork.seed.len().min(block);
        toks.extend_from_slice(&fork.seed[..keep]);
        toks.extend(std::iter::repeat_n(mask_token, block - keep));
        for p in start..start + block {
            pos.push(p as u32);
            blk_slots.push(slot);
        }
    }
    Some(CachedInputs {
        toks,
        pos,
        slots: blk_slots,
        max_end,
    })
}

fn log_softmax_top1(top1: &[(u32, f32)]) -> Vec<(u32, f32, f32)> {
    if top1.is_empty() {
        return Vec::new();
    }
    let max_s = top1
        .iter()
        .map(|&(_, s)| s)
        .filter(|s| s.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_s.is_finite() {
        return Vec::new();
    }
    let lse: f64 = top1
        .iter()
        .map(|&(_, s)| {
            if s.is_finite() {
                ((s as f64) - (max_s as f64)).exp()
            } else {
                0.0
            }
        })
        .sum::<f64>()
        .ln();
    top1.iter()
        .filter(|&&(_, s)| s.is_finite())
        .map(|&(id, s)| (id, s, (((s as f64) - (max_s as f64)) - lse) as f32))
        .collect()
}

/// Plans Pass-2 forks (refinement, depth-1 alternatives, or high-conf chain).
pub fn plan_pass2(
    cfg: BeamCfg,
    p1_ids: &[u32],
    p1_lps: Option<&[f32]>,
    p1_top1: &[(u32, f32)],
    draft_k: usize,
    avail: usize,
) -> BeamPlan {
    if !cfg.on() || p1_ids.is_empty() || avail <= 1 {
        return BeamPlan::default();
    }
    let mut forks = Vec::with_capacity(cfg.width);
    let thresh = (cfg.chain_conf_pct as f32 / 100.0).clamp(0.0, 1.0);
    let can_chain = cfg.chain_conf_pct > 0
        && avail > draft_k
        && p1_ids.len() >= draft_k
        && p1_lps.is_some_and(|lps| {
            lps.len() >= draft_k && lps[..draft_k].iter().all(|&lp| lp.exp() >= thresh)
        });
    if can_chain {
        // Replay concrete Pass-1 tokens at `start + 1`.
        forks.push(BeamFork {
            seed: p1_ids[..draft_k].to_vec(),
            pos_offset: 1,
            root_lp: 0.0,
            is_chain: true,
        });
        return BeamPlan { forks };
    }
    let normed = log_softmax_top1(p1_top1);
    let u0 = p1_ids[0];
    let (best_raw, u0_lp) = normed
        .iter()
        .find(|&&(id, _, _)| id == u0)
        .map(|&(_, s, lp)| (s, lp))
        .unwrap_or_else(|| normed.first().map_or((0.0, 0.0), |&(_, s, lp)| (s, lp)));
    forks.push(BeamFork {
        seed: vec![u0],
        pos_offset: 1,
        root_lp: u0_lp,
        is_chain: false,
    });
    let max_gap = cfg.fork_gap_cent as f32 / 100.0;
    for &(id, raw, lp) in &normed {
        if forks.len() >= cfg.width {
            break;
        }
        if id == u0 {
            continue;
        }
        if best_raw - raw <= max_gap {
            forks.push(BeamFork {
                seed: vec![id],
                pos_offset: 1,
                root_lp: lp,
                is_chain: false,
            });
        }
    }
    BeamPlan { forks }
}

/// Encodes `forks` for authoritative rank-0 TP broadcast.
pub fn encode_forks(forks: &[BeamFork]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + forks.len() * 14);
    out.push(forks.len().min(u8::MAX as usize) as u8);
    for f in forks.iter().take(u8::MAX as usize) {
        out.push(u8::from(f.is_chain));
        out.extend_from_slice(&(f.pos_offset as u16).to_le_bytes());
        out.extend_from_slice(&f.root_lp.to_le_bytes());
        out.push(f.seed.len().min(u8::MAX as usize) as u8);
        for &tok in f.seed.iter().take(u8::MAX as usize) {
            out.extend_from_slice(&tok.to_le_bytes());
        }
    }
    out
}

/// Decodes rank-0's broadcast fork list.
pub fn decode_forks(bytes: &[u8]) -> Option<Vec<BeamFork>> {
    let mut at = 0usize;
    let take = |n: usize, at: &mut usize| -> Option<&[u8]> {
        let s = bytes.get(*at..(*at).checked_add(n)?)?;
        *at += n;
        Some(s)
    };
    let count = take(1, &mut at)?[0] as usize;
    let mut forks = Vec::with_capacity(count);
    for _ in 0..count {
        let is_chain = take(1, &mut at)?[0] != 0;
        let pos_offset = u16::from_le_bytes(take(2, &mut at)?.try_into().ok()?) as usize;
        let root_lp = f32::from_le_bytes(take(4, &mut at)?.try_into().ok()?);
        let n_seed = take(1, &mut at)?[0] as usize;
        if n_seed == 0 {
            return None;
        }
        let mut seed = Vec::with_capacity(n_seed);
        for _ in 0..n_seed {
            seed.push(u32::from_le_bytes(take(4, &mut at)?.try_into().ok()?));
        }
        forks.push(BeamFork {
            seed,
            pos_offset,
            root_lp,
            is_chain,
        });
    }
    (at == bytes.len()).then_some(forks)
}

/// Encodes rank-0's winning `(tokens, lps)` for TP agreement.
pub fn encode_draft(tokens: &[u32], lps: Option<&[f32]>) -> Vec<u8> {
    let has_lp = lps.is_some();
    let n = tokens.len().min(u8::MAX as usize);
    let mut out = Vec::with_capacity(2 + n * (4 + 4 * usize::from(has_lp)));
    out.push(n as u8);
    out.push(u8::from(has_lp));
    for &tok in &tokens[..n] {
        out.extend_from_slice(&tok.to_le_bytes());
    }
    if let Some(ls) = lps {
        for &lp in ls.iter().take(n) {
            out.extend_from_slice(&lp.to_le_bytes());
        }
    }
    out
}

/// Decodes rank-0's winning `(tokens, lps)`.
pub fn decode_draft(bytes: &[u8]) -> Option<(Vec<u32>, Option<Vec<f32>>)> {
    let n = *bytes.first()? as usize;
    let has_lp = *bytes.get(1)? != 0;
    let tok_end = 2 + n * 4;
    let expected = tok_end + if has_lp { n * 4 } else { 0 };
    if bytes.len() != expected {
        return None;
    }
    let tokens = (0..n)
        .map(|i| u32::from_le_bytes(bytes[2 + i * 4..6 + i * 4].try_into().unwrap()))
        .collect();
    let lps = has_lp.then(|| {
        (0..n)
            .map(|i| {
                f32::from_le_bytes(
                    bytes[tok_end + i * 4..tok_end + 4 + i * 4]
                        .try_into()
                        .unwrap(),
                )
            })
            .collect()
    });
    Some((tokens, lps))
}

fn expected_accept(lps: &[f32]) -> f32 {
    let (mut prod, mut sum) = (1.0f32, 0.0f32);
    for &lp in lps {
        let p = if lp.is_finite() {
            lp.exp().clamp(0.0, 1.0)
        } else {
            0.0
        };
        prod *= p;
        sum += prod;
    }
    sum
}

/// Builds the causal `BeamTree` and picks the best linear draft.
pub fn build_tree(
    anchor: u32,
    p1_ids: &[u32],
    p1_lps: Option<&[f32]>,
    plan: &BeamPlan,
    p2_out: &[(Vec<u32>, Option<Vec<f32>>)],
    avail: usize,
) -> BeamTree {
    let mut nodes = vec![BeamNode {
        token: anchor,
        parent: None,
        depth: 0,
        log_prob: 0.0,
        cum_log_prob: 0.0,
    }];
    let p1_len = p1_ids.len().min(avail);
    let mut best_linear = p1_ids[..p1_len].to_vec();
    let mut best_lps = p1_lps.map(|l| l[..p1_len.min(l.len())].to_vec());
    let u0_sm = plan
        .forks
        .iter()
        .find(|f| !f.is_chain && f.seed.first() == p1_ids.first())
        .map_or(0.0, |f| f.root_lp);
    let mut p1_parent = 0usize;
    let mut p1_cum = 0.0f32;
    let mut p1_d1 = None;
    for (i, &tok) in p1_ids.iter().take(p1_len).enumerate() {
        let lp = p1_lps
            .and_then(|l| l.get(i).copied())
            .unwrap_or(if i == 0 { u0_sm } else { 0.0 });
        p1_cum += lp;
        let idx = nodes.len();
        nodes.push(BeamNode {
            token: tok,
            parent: Some(p1_parent),
            depth: (i + 1) as u16,
            log_prob: lp,
            cum_log_prob: p1_cum,
        });
        if i == 0 {
            p1_d1 = Some((idx, lp));
        }
        p1_parent = idx;
    }
    let mut best_gain = match &best_lps {
        Some(l) => expected_accept(l),
        None => {
            let mut l = vec![0.0f32; p1_len];
            if let Some(first) = l.first_mut() {
                *first = u0_sm;
            }
            expected_accept(&l)
        }
    };

    for (fork, (f_ids, f_lps)) in plan.forks.iter().zip(p2_out) {
        if fork.seed.is_empty() {
            continue;
        }
        if fork.is_chain {
            let need = fork.seed.len();
            if p1_len < need || avail <= need || f_ids.len() < need {
                continue;
            }
            // Require Markov walk prefix agreement with replayed KV.
            let prefix_ok = need <= 1 || f_ids[..need - 1] == p1_ids[1..need];
            if !prefix_ok {
                continue;
            }
            let next_tok = f_ids[need - 1];
            let next_lp = f_lps
                .as_deref()
                .and_then(|l| l.get(need - 1).copied())
                .unwrap_or(0.0);
            nodes.push(BeamNode {
                token: next_tok,
                parent: Some(p1_parent),
                depth: (p1_len + 1) as u16,
                log_prob: next_lp,
                cum_log_prob: p1_cum + next_lp,
            });
            let mut chain = p1_ids[..need].to_vec();
            chain.push(next_tok);
            let chain_lps = p1_lps.map(|l| {
                let mut v = l[..need.min(l.len())].to_vec();
                v.push(next_lp);
                v
            });
            return BeamTree {
                nodes,
                best_linear: chain,
                best_lps: chain_lps,
            };
        }
        let u = fork.seed[0];
        let is_u0 = p1_ids.first() == Some(&u);
        let u_lp = match (is_u0, p1_lps.and_then(|l| l.first().copied())) {
            (true, Some(l0)) if l0.is_finite() => l0,
            (false, Some(l0)) if l0.is_finite() => (l0 + (fork.root_lp - u0_sm)).min(0.0),
            _ => fork.root_lp,
        };
        let (mut parent, mut cum) = match (is_u0, p1_d1) {
            (true, Some((idx, lp))) => (idx, lp),
            _ => {
                let idx = nodes.len();
                nodes.push(BeamNode {
                    token: u,
                    parent: Some(0),
                    depth: 1,
                    log_prob: u_lp,
                    cum_log_prob: u_lp,
                });
                (idx, u_lp)
            }
        };
        let tail_cap = p1_len.saturating_sub(1);
        let mut cand_toks = Vec::with_capacity(1 + tail_cap);
        let mut cand_lps = f_lps.is_some().then(|| Vec::with_capacity(1 + tail_cap));
        let mut score_lps = Vec::with_capacity(1 + tail_cap);
        cand_toks.push(u);
        score_lps.push(u_lp);
        if let Some(cl) = &mut cand_lps {
            cl.push(u_lp);
        }
        for (j, &tok) in f_ids.iter().take(tail_cap).enumerate() {
            let lp = f_lps
                .as_deref()
                .and_then(|l| l.get(j).copied())
                .unwrap_or(0.0);
            cum += lp;
            let idx = nodes.len();
            nodes.push(BeamNode {
                token: tok,
                parent: Some(parent),
                depth: (j + 2) as u16,
                log_prob: lp,
                cum_log_prob: cum,
            });
            parent = idx;
            cand_toks.push(tok);
            score_lps.push(lp);
            if let Some(cl) = &mut cand_lps {
                cl.push(lp);
            }
        }
        let gain = expected_accept(&score_lps);
        let beats = if is_u0 {
            cand_lps.is_none() || gain >= best_gain
        } else {
            gain > best_gain
        };
        if beats {
            best_gain = gain;
            best_linear = cand_toks;
            best_lps = cand_lps;
        }
    }
    BeamTree {
        nodes,
        best_linear,
        best_lps,
    }
}
