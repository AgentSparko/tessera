use super::Pattern;
use crate::form::{Load, kv_read, plain, writable};
use crate::kept::Layout;
use crate::kernels::Map;
use crate::rule::{Attn, Draft, Read};
use crate::tree::{T, Term, Tree};
use crate::{Extent, Kernel, Load as WorkLoad, Shape};
use tessera_graph::{Act, DimName, Op, Select, Stage, View};

/// Attention with `scale` on the scores.
#[derive(Clone, Copy, Debug)]
pub struct Attend {
    pub scale: f32,
    pub q: T,
    pub k: T,
    pub v: T,
    pub q_form: &'static dyn Load,
    pub sizes: Attn,
    /// Ragged rows: each query's slot and position.
    pub rows: Option<[T; 2]>,
    /// Packed variable-length rows: `[Rows, 2]` segment bounds.
    pub packed: Option<T>,
}

impl Pattern for Attend {
    fn find(tree: &Tree, at: T) -> Option<Self> {
        let node = tree.node(at);
        let Term::Op(Op::Attend(a)) = &node.term else {
            return None;
        };
        if a.tree || a.slot_bias {
            return None;
        }
        let wide = |t: T| &tree.node(t).shape;
        let (q, k, v) = (node.args[0], node.args[1], node.args[2]);
        // Kernels read one head width for all three.
        if wide(v).last() != wide(q).last() {
            return None;
        }
        // INT4 MLA KV uses native MLA and listed rules.
        if tree.node(k).form.name() == "int4" || tree.node(v).form.name() == "int4" {
            return None;
        }
        if a.packed() {
            let (&[queries, heads, width], &[_, kv_heads, _]) = (&wide(q)[..], &wide(k)[..]) else {
                return None;
            };
            let keys = tree.node(k).extents[0];
            let sizes = Attn {
                seqs: 1,
                queries,
                keys,
                heads,
                kv_heads,
                width,
                context: keys.most(),
                kept: tree.kept,
                segments: 1,
                mask: a.mask,
                k_form: kv_read(tree.node(k).form),
                v_form: kv_read(tree.node(v).form),
                out_form: writable(node.form),
            };
            let site = Self::new(tree, a.scale, [q, k, v], sizes);
            return Some(Self {
                packed: Some(node.args[3]),
                ..site
            });
        }
        // Ragged kernels read every key, not a list.
        if a.sinks || a.rel_bias || a.slot_bias || a.ragged && a.picked {
            return None;
        }
        if a.ragged {
            let (&[queries, heads, width], &[seqs, _, kv_heads, _]) = (&wide(q)[..], &wide(k)[..])
            else {
                return None;
            };
            // The kept rows keep their layout and slot bound.
            let Term::Op(Op::Append(index)) = tree.node(k).term else {
                return None;
            };
            let (_, kept, context) = tree.kept_layout(index)?;
            if let Term::Op(Op::Append(vi)) = tree.node(v).term {
                let (_, vk, vc) = tree.kept_layout(vi)?;
                if vk != kept || vc != context {
                    return None;
                }
            }
            // Slots the rows span, if the launch says. Else any.
            let segments = tree.size(DimName::Segments);
            let segments = segments.map_or(queries, |n| n as usize).min(queries);
            let sizes = Attn {
                seqs,
                queries,
                keys: tree.node(k).extents[1],
                heads,
                kv_heads,
                width,
                context,
                kept,
                segments,
                mask: a.mask,
                k_form: kv_read(tree.node(k).form),
                v_form: kv_read(tree.node(v).form),
                out_form: writable(node.form),
            };
            let site = Self::new(tree, a.scale, [q, k, v], sizes);
            return Some(Self {
                rows: Some([node.args[3], node.args[4]]),
                ..site
            });
        }
        if a.picked {
            return None;
        }
        Self::whole(tree, at)
    }
}

impl Attend {
    /// Attention over listed keys, and the node listing those keys.
    pub fn listed(tree: &Tree, at: T) -> Option<(Self, T)> {
        let node = tree.node(at);
        let Term::Op(Op::Attend(a)) = &node.term else {
            return None;
        };
        let site = Self::whole(tree, at).filter(|_| a.picked && !a.ragged)?;
        Some((site, node.args[3]))
    }

    /// Whole sequences, keys and queries ending together.
    fn whole(tree: &Tree, at: T) -> Option<Self> {
        let node = tree.node(at);
        let Term::Op(Op::Attend(a)) = &node.term else {
            return None;
        };
        if a.tree || a.slot_bias || a.sinks || a.rel_bias {
            return None;
        }
        let wide = |t: T| &tree.node(t).shape;
        let (q, k, v) = (node.args[0], node.args[1], node.args[2]);
        if wide(v).last() != wide(q).last() {
            return None;
        }
        let (&[seqs, queries, heads, width], &[_, _, kv_heads, _]) = (&wide(q)[..], &wide(k)[..])
        else {
            return None;
        };
        let keys = tree.node(k).extents[1];
        // Whole sequences read the kept rows as they lie, unbroken.
        if tree.kept.run(keys.most()) < keys.most() {
            return None;
        }
        let sizes = Attn {
            seqs,
            queries,
            keys,
            heads,
            kv_heads,
            width,
            context: keys.most(),
            kept: tree.kept,
            segments: 1,
            mask: a.mask,
            k_form: plain(tree.node(k).form),
            v_form: plain(tree.node(v).form),
            out_form: writable(node.form),
        };
        Some(Self::new(tree, a.scale, [q, k, v], sizes))
    }

    /// A site over `[q, k, v]`, neither ragged nor packed.
    fn new(tree: &Tree, scale: f32, [q, k, v]: [T; 3], sizes: Attn) -> Self {
        Self {
            scale,
            q,
            k,
            v,
            q_form: plain(tree.node(q).form),
            sizes,
            rows: None,
            packed: None,
        }
    }

    /// The output's element count.
    pub fn out(&self) -> usize {
        self.sizes.queries * self.sizes.heads * self.sizes.width
    }

    /// Scales `q`, then runs `kernel` over packed bounds.
    pub fn packed_draft(&self, kernel: impl Kernel + 'static) -> Option<Vec<Draft>> {
        Some(self.scaled(kernel, &[self.packed?]))
    }

    /// For ragged rows: scale `q`, run `kernel` over kept keys.
    pub fn ragged(&self, kernel: impl Kernel + 'static) -> Option<Vec<Draft>> {
        Some(self.scaled(kernel, &self.rows?))
    }

    /// Scales `q`, then runs `kernel` on `q`, `k`, `v`, `extra`.
    fn scaled(&self, kernel: impl Kernel + 'static, extra: &[T]) -> Vec<Draft> {
        let out = self.out();
        let scale = Map::scaled(self.scale, self.q_form);
        let kv = [Read::Draft(0), Read::Node(self.k), Read::Node(self.v)];
        let reads = kv.into_iter().chain(extra.iter().copied().map(Read::Node));
        vec![
            Draft::new(scale, [self.q], out),
            Draft::new(kernel, reads, out),
        ]
    }
}

/// The gated delta rule, whole or ragged with kept state.
#[derive(Clone, Copy, Debug)]
pub struct Delta {
    pub scale: f32,
    /// Queries, keys, values, log decays and write rates.
    pub reads: [T; 5],
    /// Kept state index and `[slots, positions]` when ragged.
    pub state: Option<(u32, [T; 2])>,
    pub seqs: usize,
    /// Sequence or batch rows, runtime in dynamic plans.
    pub rows: Extent,
    /// Value heads. Each key head serves a contiguous group.
    pub heads: usize,
    pub kv_heads: usize,
    pub key_width: usize,
    pub width: usize,
    /// True when log-decay has per-key-channel shape `[..., Heads, Dk]` (KDA).
    pub vector_decay: bool,
    /// Sequential Householder updates per token.
    pub householder: usize,
}

impl Pattern for Delta {
    fn find(tree: &Tree, at: T) -> Option<Self> {
        let node = tree.node(at);
        let Term::Op(Op::Delta(d)) = &node.term else {
            return None;
        };
        let householder = d.householder as usize;
        if let Some(idx) = d.state {
            let [q_t, k_t, v_t, dec_t, rate_t, slots, positions] = node.args[..] else {
                return None;
            };
            let (q, v) = (tree.node(q_t), tree.node(v_t));
            let &[_, kv_heads, key_width] = &q.shape[..] else {
                return None;
            };
            let (heads, width) = if householder == 1 {
                let &[_, heads, width] = &v.shape[..] else {
                    return None;
                };
                (heads, width)
            } else {
                let &[_, heads, _, width] = &v.shape[..] else {
                    return None;
                };
                (heads, width)
            };
            let seqs = *tree.fixed_kept(idx)?.first()?;
            let vector_decay = tree.node(dec_t).shape.len() == 3;
            return Some(Self {
                scale: d.scale,
                reads: [q_t, k_t, v_t, dec_t, rate_t],
                state: Some((idx, [slots, positions])),
                seqs,
                rows: q.extents[0],
                heads,
                kv_heads,
                key_width,
                width,
                vector_decay,
                householder,
            });
        }
        let reads: [T; 5] = node.args[..].try_into().ok()?;
        let (q, v) = (tree.node(reads[0]), tree.node(reads[2]));
        // An extent holds one runtime dimension: the rows.
        if q.extents[0].runtime() {
            return None;
        }
        let rows = q.extents[1];
        let &[seqs, _, kv_heads, key_width] = &q.shape[..] else {
            return None;
        };
        let (heads, width) = if householder == 1 {
            let &[_, _, heads, width] = &v.shape[..] else {
                return None;
            };
            (heads, width)
        } else {
            let &[_, _, heads, _, width] = &v.shape[..] else {
                return None;
            };
            (heads, width)
        };
        let vector_decay = tree.node(reads[3]).shape.len() == 4;
        Some(Self {
            scale: d.scale,
            reads,
            state: None,
            seqs,
            rows,
            heads,
            kv_heads,
            key_width,
            width,
            vector_decay,
            householder,
        })
    }
}

impl Delta {
    /// Output elements at the most rows.
    pub fn out(&self) -> usize {
        let count = match self.state {
            Some(_) => self.rows.most(),
            None => self.seqs * self.rows.most(),
        };
        count * self.heads * self.width
    }
}

/// A selective state-space site, whole-sequence or ragged.
#[derive(Clone, Copy, Debug)]
pub struct Ssm {
    /// Inputs, `B`, `C`, log decays and step sizes.
    pub reads: [T; 5],
    /// Kept state index and row `[slots, positions]` when ragged.
    pub state: Option<(u32, [T; 2])>,
    pub seqs: usize,
    pub rows: Extent,
    pub heads: usize,
    pub groups: usize,
    pub state_dim: usize,
    pub head_dim: usize,
}

impl Pattern for Ssm {
    fn find(tree: &Tree, at: T) -> Option<Self> {
        let node = tree.node(at);
        let Term::Op(Op::Ssm(s)) = &node.term else {
            return None;
        };
        if let Some(idx) = s.state {
            let [x_t, b_t, c_t, dec_t, dt_t, slots, positions] = node.args[..] else {
                return None;
            };
            let (x, b) = (tree.node(x_t), tree.node(b_t));
            let (&[_, heads, head_dim], &[_, groups, state_dim]) = (&x.shape[..], &b.shape[..])
            else {
                return None;
            };
            let seqs = *tree.fixed_kept(idx)?.first()?;
            return Some(Self {
                reads: [x_t, b_t, c_t, dec_t, dt_t],
                state: Some((idx, [slots, positions])),
                seqs,
                rows: x.extents[0],
                heads,
                groups,
                state_dim,
                head_dim,
            });
        }
        let reads: [T; 5] = node.args[..].try_into().ok()?;
        let (x, b) = (tree.node(reads[0]), tree.node(reads[1]));
        if x.extents[0].runtime() {
            return None;
        }
        let (&[seqs, _, heads, head_dim], &[_, _, groups, state_dim]) =
            (&x.shape[..], &b.shape[..])
        else {
            return None;
        };
        Some(Self {
            reads,
            state: None,
            seqs,
            rows: x.extents[1],
            heads,
            groups,
            state_dim,
            head_dim,
        })
    }
}

/// A compressed group DSA indexer site, whole-sequence or ragged.
#[derive(Clone, Copy, Debug)]
pub struct GroupIndex {
    pub cfg: tessera_graph::GroupIndex,
    /// `[q, hw, kv, kg, ape, k_norm]`.
    pub reads: [T; 6],
    /// Whole-sequence positions `[Seqs, Context]` or ragged logical positions `[Rows]`.
    pub positions: T,
    /// Ragged kept caches `[raw_state, group_cache]` and `slots`.
    pub state: Option<([u32; 2], T)>,
    /// Tree-verify `[kv_positions, parents]` when `cfg.tree` is set.
    pub tree: Option<[T; 2]>,
    pub seqs: usize,
    pub rows: Extent,
    pub context: usize,
    pub heads: usize,
    pub dim: usize,
}

impl GroupIndex {
    /// Total output `u32` elements emitted by this site.
    pub fn out(&self) -> usize {
        let lead = match self.state {
            Some(_) => self.rows.most(),
            None => self.seqs * self.rows.most(),
        };
        lead * self.cfg.candidate_topk as usize
    }
}

impl Pattern for GroupIndex {
    fn find(tree: &Tree, at: T) -> Option<Self> {
        let node = tree.node(at);
        let Term::Op(Op::GroupIndex(cfg)) = &node.term else {
            return None;
        };
        if let (Some(rk), Some(gk)) = (cfg.raw_state, cfg.group_cache) {
            // Tree verify adds `[kv_positions, parents]`.
            let (args, tree_ids) = match (cfg.tree, &node.args[..]) {
                (true, [args @ .., kv_pos, parents]) => (args, Some([*kv_pos, *parents])),
                (false, args) => (args, None),
                _ => return None,
            };
            let &[q_t, hw_t, kv_t, kg_t, ape_t, kn_t, slots, positions] = args else {
                return None;
            };
            let reads = [q_t, hw_t, kv_t, kg_t, ape_t, kn_t];
            let q = tree.node(reads[0]);
            let &[_, heads, dim] = &q.shape[..] else {
                return None;
            };
            let fixed = tree.fixed_kept(gk)?;
            let (seqs, context) = (fixed[0], fixed[1]);
            return Some(Self {
                cfg: *cfg,
                reads,
                positions,
                state: Some(([rk, gk], slots)),
                tree: tree_ids,
                seqs,
                rows: q.extents[0],
                context,
                heads,
                dim,
            });
        }
        let [q_t, hw_t, kv_t, kg_t, ape_t, kn_t, positions] = node.args[..] else {
            return None;
        };
        let q = tree.node(q_t);
        if q.extents[0].runtime() {
            return None;
        }
        let &[seqs, ctx, heads, dim] = &q.shape[..] else {
            return None;
        };
        Some(Self {
            cfg: *cfg,
            reads: [q_t, hw_t, kv_t, kg_t, ape_t, kn_t],
            positions,
            state: None,
            tree: None,
            seqs,
            rows: q.extents[1],
            context: ctx,
            heads,
            dim,
        })
    }
}

/// Indexer scores `permute(relu(q @ gather(keys)))` times head weights.
#[derive(Clone, Copy, Debug)]
pub struct Hits {
    pub rows: usize,
    pub out_keys: usize,
    pub heads: usize,
    pub dim: usize,
    pub q: T,
    pub by_head: T,
    /// The appended key rows and their kept index.
    pub keys: T,
    pub kept: u32,
    pub slots: T,
}

impl Pattern for Hits {
    fn find(tree: &Tree, mut at: T) -> Option<Self> {
        if matches!(tree.node(at).term, Term::Op(Op::View(View::Reshape(_)))) {
            at = tree.node(at).args[0];
        }
        let mm_node = tree.node(at);
        if mm_node.term != Term::Op(Op::Matmul) {
            return None;
        }
        let (hits_perm, by_head) = (mm_node.args[0], mm_node.args[1]);
        let perm_node = tree.node(hits_perm);
        let Term::Op(Op::View(View::Permute(order))) = &perm_node.term else {
            return None;
        };
        if perm_node.shape.len() != 3 || order.as_slice() != [0, 2, 1] {
            return None;
        }
        let (rows, out_keys, heads) = (perm_node.shape[0], perm_node.shape[1], perm_node.shape[2]);
        if tree.node(by_head).shape != [rows, 1, heads] || rows == 0 {
            return None;
        }
        let relu = perm_node.args[0];
        if tree.node(relu).term != Term::Stage(Stage::Act(Act::Relu)) {
            return None;
        }
        let hits_node = tree.node(tree.node(relu).args[0]);
        if hits_node.term != Term::Op(Op::Matmul) {
            return None;
        }
        let (q, k_src) = (hits_node.args[0], hits_node.args[1]);
        let &[q_rows, q_heads, dim] = &tree.node(q).shape[..] else {
            return None;
        };
        if q_rows != rows || q_heads != heads {
            return None;
        }
        let gather = tree.node(k_src);
        if gather.term != Term::Op(Op::Select(Select::Gather)) {
            return None;
        }
        let (keys, slots) = (gather.args[0], gather.args[1]);
        let k_node = tree.node(keys);
        let Term::Op(Op::Append(kept)) = k_node.term else {
            return None;
        };
        let &[_, k_keys, k_dim] = &k_node.shape[..] else {
            return None;
        };
        if k_keys != out_keys || k_dim != dim {
            return None;
        }
        Some(Self {
            rows,
            out_keys,
            heads,
            dim,
            q,
            by_head,
            keys,
            kept,
            slots,
        })
    }
}

/// Shared geometry and forms for tiled GPU indexer kernels.
#[derive(Clone, Copy, Debug)]
pub struct TiledIndexer {
    pub rows: usize,
    pub out_keys: usize,
    pub keys: Extent,
    pub context: usize,
    pub kept: &'static dyn Layout,
    pub heads: usize,
    pub dim: usize,
    pub tile_keys: usize,
    pub q_bf16: bool,
    pub w_bf16: bool,
    pub y_bf16: bool,
    pub k_form: &'static dyn Load,
}

impl TiledIndexer {
    pub fn io_match(bf16: bool, form: &dyn Load) -> bool {
        form.name() == if bf16 { "bf16" } else { "f32" }
    }

    pub fn work(&self) -> usize {
        self.rows * self.out_keys * self.heads * self.dim
    }

    pub fn accepts(&self, input: usize, form: &dyn Load, rest: fn(&dyn Load) -> bool) -> bool {
        match input {
            0 => Self::io_match(self.q_bf16, form),
            1 => form.name() == self.k_form.name(),
            2 => Self::io_match(self.w_bf16, form),
            _ => rest(form),
        }
    }

    pub fn emits(&self, form: &dyn Load) -> bool {
        Self::io_match(self.y_bf16, form)
    }

    pub fn grid(&self, qt: bool, group: usize) -> Shape {
        Shape::Grid {
            across: self.out_keys.div_ceil(self.tile_keys),
            down: if qt { self.rows.div_ceil(8) } else { self.rows },
            threads: group,
        }
    }

    pub fn load(&self, qt: bool, group: usize, trips: f64, flight: f64) -> Option<WorkLoad> {
        let across = self.out_keys.div_ceil(self.tile_keys);
        let down = if qt { self.rows.div_ceil(8) } else { self.rows };
        let q_elem = if self.q_bf16 { 2 } else { 4 };
        let y_elem = if self.y_bf16 { 2 } else { 4 };
        let q_bytes = (q_elem * self.rows * self.heads * self.dim) as f64;
        let k_bytes = self.k_form.bytes(down * self.out_keys * self.dim) as f64;
        let out_bytes = (y_elem * self.rows * self.out_keys) as f64;
        Some(WorkLoad {
            threads: across * down * group,
            group,
            trips,
            reads: vec![k_bytes, q_bytes],
            written: out_bytes,
            flight,
            ..WorkLoad::default()
        })
    }
}
