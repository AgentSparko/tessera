//! Attention graphs for rule cases.

/// Attention over picked key ids: ragged steps or forwards.
mod listed {
    use serde::Deserialize;
    use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
    use tessera_graph::{DType, Dim, DimName, Graph, Mask, PathSeg, TensorType};
    use tessera_trace::{EntryKind, Model, Port, Role};

    /// Where query rows come from.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum Queries {
        /// Ragged step rows, appended to kept keys and values.
        Step(u64),
        /// One query per key in each sequence.
        Whole,
        /// Query rows per sequence, ends aligned with the keys.
        Rows(u64),
    }

    /// One attention graph over picked key ids.
    #[derive(Clone, Debug, PartialEq, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct Listed {
        pub queries: Queries,
        pub seqs: u64,
        pub context: u64,
        pub heads: u64,
        pub kv_heads: u64,
        pub head_dim: u64,
        /// Key ids per query row.
        pub picks: u64,
        /// A per-head sink weight. Steps only.
        pub sinks: bool,
        pub scale: f32,
        pub mask: Mask,
    }

    fn port<const N: usize>(role: Role, shape: [DimName; N], dtype: DType) -> Port {
        Port {
            role,
            ty: TensorType::new(shape, dtype),
        }
    }

    /// The graph `spec` names.
    pub fn listed(spec: &Listed) -> Graph {
        let mut dims = vec![
            Dim::fixed(HeadDim, spec.head_dim),
            Dim::fixed(Heads, spec.heads),
            Dim::fixed(KvHeads, spec.kv_heads),
            Dim::bounded(Seqs, spec.seqs),
            Dim::bounded(Context, spec.context),
        ];
        if spec.picks > 0 {
            dims.push(Dim::fixed(Picks, spec.picks));
        }
        if let Queries::Step(rows) | Queries::Rows(rows) = spec.queries {
            dims.push(Dim::bounded(Rows, rows));
        }
        let m = Model::new(dims);
        let out = match spec.queries {
            Queries::Step(_) => step(spec, &m),
            Queries::Whole | Queries::Rows(_) => {
                assert!(!spec.sinks, "sinks need a step");
                assert!(spec.picks > 0, "forward listed needs picks");
                let q_dim = match spec.queries {
                    Queries::Rows(_) => Rows,
                    _ => Context,
                };
                let kv = || port(Role::Tokens, [Seqs, Context, KvHeads, HeadDim], DType::F32);
                let [q, k, v, ids] = m.entry(
                    EntryKind::Forward,
                    [
                        port(Role::Tokens, [Seqs, q_dim, Heads, HeadDim], DType::F32),
                        kv(),
                        kv(),
                        port(Role::Keys, [Seqs, q_dim, Picks], DType::U32),
                    ],
                );
                m.attend(spec.mask, spec.scale, [&q, &k, &v], Some(&ids))
            }
        };
        m.finish([(Role::Tokens, &out)])
    }

    /// Ragged causal step graph with optional `[Seqs, Context, KvHeads]` `slot_bias`.
    pub fn slot_bias_step(dims: [u64; 3], max_ctx: u64, scale: f32, biased: bool) -> Graph {
        let [heads, kv_heads, width] = dims;
        let m = Model::new(vec![
            Dim::bounded(Seqs, 2),
            Dim::bounded(Rows, max_ctx),
            Dim::bounded(Context, max_ctx),
            Dim::fixed(Heads, heads),
            Dim::fixed(KvHeads, kv_heads),
            Dim::fixed(HeadDim, width),
        ]);
        let kept_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
        let (ks, vs) = (m.kept(kept_ty.clone()), m.kept(kept_ty));
        let mut ps = vec![
            port(Role::Tokens, [Rows, Heads, HeadDim], DType::F32),
            port(Role::Tokens, [Rows, KvHeads, HeadDim], DType::F32),
            port(Role::Tokens, [Rows, KvHeads, HeadDim], DType::F32),
            port(Role::Slots, [Rows], DType::U32),
            port(Role::Positions, [Rows], DType::U32),
        ];
        if biased {
            ps.push(port(Role::SlotBias, [Seqs, Context, KvHeads], DType::F32));
        }
        let ins = m.entry_many(EntryKind::Step, &ps);
        let by = [&ins[3], &ins[4]];
        let (k, v) = (ins[1].append(&ks, by), ins[2].append(&vs, by));
        let out = if biased {
            m.attend_slot_bias(Mask::Causal, scale, [&ins[0], &k, &v], Some(by), &ins[5])
        } else {
            m.attend_rows(Mask::Causal, scale, [&ins[0], &k, &v], by, None)
        };
        m.finish([(Role::Logits, &out)])
    }

    fn step(spec: &Listed, m: &Model) -> tessera_trace::Tensor {
        let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
        let (kk, vk) = (m.kept(kv_ty.clone()), m.kept(kv_ty));
        let kv = || port(Role::Tokens, [Rows, KvHeads, HeadDim], DType::F32);
        let mut ports = vec![
            port(Role::Tokens, [Rows, Heads, HeadDim], DType::F32),
            kv(),
            kv(),
        ];
        if spec.picks > 0 {
            ports.push(port(Role::Keys, [Rows, Picks], DType::U32));
        }
        ports.push(port(Role::Slots, [Rows], DType::U32));
        ports.push(port(Role::Positions, [Rows], DType::U32));
        let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
        let (q, k, v) = (
            ins.next().expect("q"),
            ins.next().expect("k"),
            ins.next().expect("v"),
        );
        let ids = (spec.picks > 0).then(|| ins.next().expect("ids"));
        let (slots, pos) = (ins.next().expect("slots"), ins.next().expect("positions"));
        let by = [&slots, &pos];
        let qkv = [&q, &k.append(&kk, by), &v.append(&vk, by)];
        if !spec.sinks {
            return m.attend_rows(spec.mask, spec.scale, qkv, by, ids.as_ref());
        }
        let sinks = m.weight(
            &[PathSeg::Field("sinks".into())],
            TensorType::new([Heads], DType::F32),
        );
        m.attend_rows_sinks(spec.mask, spec.scale, qkv, by, ids.as_ref(), &sinks)
    }
}

/// QSA indexer graphs: whole sequences or ragged step rows.
mod qsa {
    use serde::Deserialize;
    use tessera_graph::DimName::{Context, Rows, Seqs};
    use tessera_graph::{DType, Dim, DimExpr, DimName, Graph, PathSeg, Qsa, QsaMrope, TensorType};
    use tessera_trace::{EntryKind, Model, Port, Role};

    const HEADS: DimName = DimName::named("IndexHeads");
    const DIM: DimName = DimName::named("IndexDim");

    /// One QSA indexer graph.
    #[derive(Clone, Debug, PartialEq, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct QsaIndex {
        pub seqs: u64,
        pub context: u64,
        /// Ragged step rows. A null builds a whole forward.
        #[serde(deserialize_with = "Option::deserialize")]
        pub max_rows: Option<u64>,
        /// Ragged input rows per `Rows`.
        pub row_scale: u64,
        pub heads: u64,
        pub dim: u64,
        pub compress: u32,
        pub budget: u32,
        pub rotary: u32,
        pub theta: f32,
        pub eps: f32,
        #[serde(deserialize_with = "Option::deserialize")]
        pub mrope: Option<QsaMrope>,
        /// A kept cache of block keys. Ragged only.
        pub block_cache: bool,
    }

    fn port(role: Role, shape: Vec<DimExpr>, dtype: DType) -> Port {
        Port {
            role,
            ty: TensorType::new(shape, dtype),
        }
    }

    /// The graph `spec` names.
    pub fn qsa_index(spec: &QsaIndex) -> Graph {
        let mut dims = vec![
            Dim::fixed(HEADS, spec.heads),
            Dim::fixed(DIM, spec.dim),
            Dim::bounded(Seqs, spec.seqs),
            Dim::bounded(Context, spec.context),
        ];
        if let Some(rows) = spec.max_rows {
            dims.push(Dim::bounded(Rows, rows));
        }
        let m = Model::new(dims);
        let k_norm = m.weight(
            &[PathSeg::Field("k_norm".into())],
            TensorType::new([DIM], DType::F32),
        );
        let cfg = Qsa {
            compress: spec.compress,
            budget: spec.budget,
            rotary: spec.rotary,
            theta: spec.theta,
            eps: spec.eps,
            ragged: spec.max_rows.is_some(),
            mrope: spec.mrope,
            block_cache: None,
        };
        let picked = match spec.max_rows {
            None => whole(spec, &m, cfg, &k_norm),
            Some(_) => ragged(spec, &m, cfg, &k_norm),
        };
        m.finish([(Role::Keys, &picked)])
    }

    fn whole(
        spec: &QsaIndex,
        m: &Model,
        cfg: Qsa,
        k_norm: &tessera_trace::Tensor,
    ) -> tessera_trace::Tensor {
        assert!(!spec.block_cache, "a block cache needs ragged rows");
        assert_eq!(spec.row_scale, 1, "a row scale needs ragged rows");
        let seq = |rest: &[DimExpr]| [vec![Seqs.into(), Context.into()], rest.to_vec()].concat();
        let mut ports = vec![
            port(Role::Tokens, seq(&[HEADS.into(), DIM.into()]), DType::F32),
            port(Role::Tokens, seq(&[DIM.into()]), DType::F32),
        ];
        if spec.mrope.is_some() {
            ports.push(port(Role::Mrope, seq(&[3u64.into()]), DType::U32));
        }
        let mut ins = m.entry_many(EntryKind::Forward, &ports).into_iter();
        let (q, k) = (ins.next().expect("q"), ins.next().expect("k"));
        m.qsa_mrope(cfg, [&q, &k, k_norm], ins.next().as_ref())
    }

    fn ragged(
        spec: &QsaIndex,
        m: &Model,
        cfg: Qsa,
        k_norm: &tessera_trace::Tensor,
    ) -> tessera_trace::Tensor {
        let rows = match spec.row_scale {
            1 => DimExpr::from(Rows),
            n => DimExpr::Mul(Box::new(Rows.into()), Box::new(n.into())),
        };
        let mut ports = vec![
            port(
                Role::Tokens,
                vec![rows.clone(), HEADS.into(), DIM.into()],
                DType::F32,
            ),
            port(Role::Tokens, vec![rows.clone(), DIM.into()], DType::F32),
            port(Role::Slots, vec![rows.clone()], DType::U32),
            port(Role::Positions, vec![rows.clone()], DType::U32),
        ];
        if spec.mrope.is_some() {
            ports.push(port(Role::Mrope, vec![rows, 3u64.into()], DType::U32));
        }
        let mut ins = m.entry_many(EntryKind::Step, &ports).into_iter();
        let mut next = |what| ins.next().expect(what);
        let (q, k, slots, pos) = (next("q"), next("k"), next("slots"), next("positions"));
        let mr = ins.next();
        let by = [&slots, &pos];
        let k_all = k.append(
            &m.kept(TensorType::new([Seqs, Context, DIM], DType::F32)),
            by,
        );
        let mr_all = mr.map(|mr| {
            let shape: Vec<DimExpr> = vec![Seqs.into(), Context.into(), 3u64.into()];
            mr.append(&m.kept(TensorType::new(shape, DType::U32)), by)
        });
        let qkn = [&q, &k_all, k_norm];
        if !spec.block_cache {
            return m.qsa_rows_mrope(cfg, qkn, by, mr_all.as_ref());
        }
        let blocks = DimExpr::Const(spec.dim / u64::from(spec.compress));
        let cache = m.kept(TensorType::new(
            vec![Seqs.into(), Context.into(), blocks],
            DType::F32,
        ));
        m.qsa_rows_mrope_cached(cfg, qkn, by, mr_all.as_ref(), &cache)
    }
}

/// MLA steps whose query arrives as head-major nope and rope.
mod split_mla {
    use crate::graphs::push_node;
    use serde::Deserialize;
    use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
    use tessera_graph::{
        Attend, DType, Dim, DimExpr, DimName, Entry, EntryKind, Graph, Mask, Op, Output, Port,
        Role, Shape, TensorType, View,
    };

    /// One split-query MLA step graph.
    #[derive(Clone, Debug, PartialEq, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct SplitMla {
        pub seqs: u64,
        pub context: u64,
        pub max_rows: u64,
        pub heads: u64,
        /// Query lanes without rotation. The output keeps these.
        pub nope: u64,
        /// Rotated query lanes after `nope`.
        pub rope: u64,
        pub mask: Mask,
        pub scale: f32,
    }

    /// The graph `spec` names.
    pub fn split_mla(spec: &SplitMla) -> Graph {
        let width = spec.nope + spec.rope;
        let mut g = Graph::new(vec![
            Dim::bounded(Seqs, spec.seqs),
            Dim::bounded(Rows, spec.max_rows),
            Dim::bounded(Context, spec.context),
            Dim::fixed(Heads, spec.heads),
            Dim::fixed(KvHeads, 1),
            Dim::fixed(HeadDim, width),
        ]);
        let sh = |a: DimName, b: DimName, c: u64| {
            TensorType::new(
                Shape(vec![a.into(), b.into(), DimExpr::Const(c)]),
                DType::F32,
            )
        };
        let kv_ty = TensorType::new([Rows, KvHeads, HeadDim], DType::F32);
        let kept_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
        let id_ty = TensorType::new([Rows], DType::U32);
        let ports = [
            (Role::Tokens, sh(Heads, Rows, spec.nope)),
            (Role::Tokens, kv_ty),
            (Role::Slots, id_ty.clone()),
            (Role::Positions, id_ty),
            (Role::Tokens, sh(Heads, Rows, spec.rope)),
        ];
        let mut ins = Vec::new();
        for (port, (_, ty)) in ports.iter().enumerate() {
            let op = Op::Input {
                entry: 0,
                port: port as u32,
            };
            ins.push(push_node(&mut g, op, vec![], ty.clone()));
        }
        let [nope, k_in, slots, pos, rope] = ins[..] else {
            unreachable!("five ports above");
        };
        g.kept.push(kept_ty.clone());
        let k = push_node(&mut g, Op::Append(0), vec![k_in, slots, pos], kept_ty);
        let swap = || Op::View(View::Permute(vec![1, 0, 2]));
        let nope = push_node(&mut g, swap(), vec![nope], sh(Rows, Heads, spec.nope));
        let rope = push_node(&mut g, swap(), vec![rope], sh(Rows, Heads, spec.rope));
        let q_ty = sh(Rows, Heads, width);
        let q = push_node(
            &mut g,
            Op::View(View::Concat),
            vec![nope, rope],
            q_ty.clone(),
        );
        let attend = Op::Attend(Attend {
            mask: spec.mask,
            scale: spec.scale,
            picked: false,
            ragged: true,
            sinks: false,
            rel_bias: false,
            tree: false,
            slot_bias: false,
        });
        let att = push_node(&mut g, attend, vec![q, k, k, slots, pos], q_ty);
        let slice = Op::View(View::Slice {
            axis: 2,
            start: 0u64.into(),
            len: spec.nope.into(),
        });
        let out = push_node(&mut g, slice, vec![att], sh(Rows, Heads, spec.nope));
        g.entries.push(Entry {
            kind: EntryKind::Step,
            inputs: ports.map(|(role, ty)| Port { role, ty }).into(),
            outputs: vec![Output {
                role: Role::Logits,
                node: out,
            }],
        });
        g
    }
}

/// Whole attention, Lightning scores, MLA prep and QSA attention.
mod scores {
    use serde::Deserialize;
    use tessera_graph::DimName::{self, Context, HeadDim, Heads, Hidden, KvHeads, Rows, Seqs};
    use tessera_graph::{
        DType, Dim, DimExpr, Graph, Mask, Pairs, PathSeg, Qsa, QsaMrope, Shape, TensorType,
    };
    use tessera_trace::{Act, EntryKind, Model, Norm, Port, Role, Tensor, Weights, declare};

    const LATENT: DimName = DimName::named("Latent");
    const ROPE: DimName = DimName::named("Rope");
    const INDEX_HEADS: DimName = DimName::named("IndexHeads");
    const INDEX_DIM: DimName = DimName::named("IndexDim");
    const INDEX_ROPE: DimName = DimName::named("IndexRope");
    const INDEX_NOPE: DimName = DimName::named("IndexNope");
    const INDEX_BLOCK_DIM: DimName = DimName::named("IndexBlockDim");

    fn port(role: Role, shape: impl Into<Shape>, dtype: DType) -> Port {
        Port {
            role,
            ty: TensorType::new(shape, dtype),
        }
    }

    fn floats(shape: impl Into<Shape>) -> Port {
        port(Role::Tokens, shape, DType::F32)
    }

    fn ids(role: Role, shape: impl Into<Shape>) -> Port {
        port(role, shape, DType::U32)
    }

    /// Whole-sequence attention without a rotation, one key head per head.
    #[derive(Clone, Debug, PartialEq, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct Attend {
        pub seqs: u64,
        pub max_rows: u64,
        pub context: u64,
        pub heads: u64,
        pub head_dim: u64,
        pub mask: Mask,
        pub scale: f32,
    }

    /// The graph `spec` names.
    pub fn attend(spec: &Attend) -> Graph {
        let m = Model::new(vec![
            Dim::bounded(Seqs, spec.seqs),
            Dim::bounded(Rows, spec.max_rows),
            Dim::bounded(Context, spec.context),
            Dim::fixed(Heads, spec.heads),
            Dim::fixed(HeadDim, spec.head_dim),
        ]);
        let rows = |at| floats([Seqs, at, Heads, HeadDim]);
        let [q, k, v] = m.entry(
            EntryKind::Forward,
            [rows(Rows), rows(Context), rows(Context)],
        );
        let out = m.attend(spec.mask, spec.scale, [&q, &k, &v], None);
        m.finish([(Role::Logits, &out)])
    }

    /// Weighted ReLU scores over keys, whole or over ragged rows.
    #[derive(Clone, Debug, PartialEq, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct Lightning {
        pub seqs: u64,
        pub context: u64,
        /// Ragged rows over kept keys. Null builds a forward.
        #[serde(deserialize_with = "Option::deserialize")]
        pub max_rows: Option<u64>,
        pub heads: u64,
        pub dim: u64,
        /// Ragged rows take `Causal` or none.
        #[serde(deserialize_with = "Option::deserialize")]
        pub mask: Option<Mask>,
    }

    /// The graph `spec` names.
    pub fn lightning(spec: &Lightning) -> Graph {
        let mut dims = vec![
            Dim::bounded(Seqs, spec.seqs),
            Dim::bounded(Context, spec.context),
            Dim::fixed(Heads, spec.heads),
            Dim::fixed(HeadDim, spec.dim),
            Dim::fixed(Hidden, 1),
        ];
        let Some(rows) = spec.max_rows else {
            let m = Model::new(dims);
            let ports = [
                floats([Seqs, Context, Heads, HeadDim]),
                floats([Seqs, Context, HeadDim]),
                floats([Seqs, Context, Hidden, Heads]),
            ];
            let [q, k, w] = m.entry(EntryKind::Forward, ports);
            let hits = q.matmul_rows(&k).act(Act::Relu);
            let scores = hits.permute(&[0, 1, 3, 2]).matmul_rows(&w);
            let out = match spec.mask {
                Some(kind) => scores.reshape([Seqs, Context, Context]).mask(kind),
                None => scores,
            };
            return m.finish([(Role::Logits, &out)]);
        };
        dims.insert(1, Dim::bounded(Rows, rows));
        let m = Model::new(dims);
        let ports = [
            floats([Rows, Heads, HeadDim]),
            floats([Rows, HeadDim]),
            floats([Rows, Hidden, Heads]),
            ids(Role::Slots, [Rows]),
            ids(Role::Positions, [Rows]),
        ];
        let [q, k, w, slots, positions] = m.entry(EntryKind::Step, ports);
        let kept = m.kept(TensorType::new([Seqs, Context, HeadDim], DType::F32));
        let k = k.append(&kept, [&slots, &positions]).gather(&slots);
        let hits = q.matmul_rows(&k).act(Act::Relu);
        let scores = hits.permute(&[0, 2, 1]).matmul_rows(&w);
        let out = match spec.mask {
            Some(Mask::Causal) => scores.reshape([Rows, Context]).causal(&positions),
            Some(other) => panic!("ragged scores take a causal mask, not {other:?}"),
            None => scores,
        };
        m.finish([(Role::Logits, &out)])
    }

    #[derive(Weights)]
    struct KvNorm {
        #[shape(LATENT)]
        norm: Norm,
    }

    /// MLA KV prep into a kept row, then ragged attention.
    #[derive(Clone, Debug, PartialEq, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct MlaKv {
        pub seqs: u64,
        pub max_rows: u64,
        pub context: u64,
        pub heads: u64,
        pub latent: u64,
        pub rope: u64,
        pub pairs: Pairs,
    }

    /// The graph `spec` names.
    pub fn mla_kv(spec: &MlaKv) -> Graph {
        mla_kv_with(spec, true)
    }

    /// NoPE MLA KV prep, then ragged attention.
    pub fn mla_kv_nope(spec: &MlaKv) -> Graph {
        mla_kv_with(spec, false)
    }

    fn mla_kv_with(spec: &MlaKv, rope: bool) -> Graph {
        let m = Model::new(vec![
            Dim::bounded(Seqs, spec.seqs),
            Dim::bounded(Rows, spec.max_rows),
            Dim::bounded(Context, spec.context),
            Dim::fixed(Heads, spec.heads),
            Dim::fixed(LATENT, spec.latent),
            Dim::fixed(ROPE, spec.rope),
        ]);
        let w: KvNorm = declare(&m);
        let ports = [
            floats(vec![Rows.into(), Heads.into(), LATENT + ROPE]),
            floats(vec![Rows.into(), LATENT + ROPE]),
            ids(Role::Slots, [Rows]),
            ids(Role::Positions, [Rows]),
        ];
        let [q, kv, slots, positions] = m.entry(EntryKind::Step, ports);
        let one = |lead: DimExpr| vec![lead, DimExpr::Const(1), LATENT + ROPE];
        let kept = m.kept(TensorType::new(
            [vec![Seqs.into()], one(Context.into())].concat(),
            DType::F32,
        ));
        let lat = kv.slice(1, 0u64, spec.latent).rms_norm(&w.norm, 1e-5);
        let shared = kv.slice(1, spec.latent, spec.rope);
        let shared = if rope {
            shared.rope(&positions, 1e4, spec.pairs)
        } else {
            shared
        };
        let row = lat.concat(&shared).reshape(one(Rows.into()));
        let k = row.append(&kept, [&slots, &positions]);
        let by = [&slots, &positions];
        let out = m.attend_rows(Mask::Causal, 0.25, [&q, &k, &k], by, None);
        m.finish([(Role::Logits, &out)])
    }

    /// Absorbed MLA Q prep: head-major latent, then rotated lanes.
    #[derive(Clone, Debug, PartialEq, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct AbsorbedQ {
        pub max_rows: u64,
        pub heads: u64,
        pub latent: u64,
        pub nope: u64,
        pub rope: u64,
        pub pairs: Pairs,
    }

    /// The graph `spec` names.
    pub fn absorbed_q(spec: &AbsorbedQ) -> Graph {
        let m = Model::new(vec![
            Dim::bounded(Rows, spec.max_rows),
            Dim::fixed(Heads, spec.heads),
            Dim::fixed(LATENT, spec.latent),
            Dim::fixed(Hidden, spec.nope),
            Dim::fixed(ROPE, spec.rope),
        ]);
        let ports = [
            floats([Heads, Rows, LATENT]),
            floats(vec![Rows.into(), Heads.into(), Hidden + ROPE]),
            ids(Role::Positions, [Rows]),
        ];
        let [q_lat, q_raw, pos] = m.entry(EntryKind::Forward, ports);
        let q_p = q_lat.permute(&[1, 0, 2]);
        let q_r = q_raw
            .slice(2, spec.nope, spec.rope)
            .rope(&pos, 1e4, spec.pairs);
        m.finish([(Role::Logits, &q_p.concat(&q_r))])
    }

    /// Whole-sequence partial RoPE over a leading or trailing slice.
    #[derive(Clone, Debug, PartialEq, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct PartialQ {
        pub seqs: u64,
        pub context: u64,
        pub heads: u64,
        pub nope: u64,
        pub rope: u64,
        /// Rotated lanes lead at theta 1e6, else trail at 1e4.
        pub rope_first: bool,
        pub pairs: Pairs,
    }

    /// The graph `spec` names.
    pub fn partial_q(spec: &PartialQ) -> Graph {
        let m = Model::new(vec![
            Dim::bounded(Seqs, spec.seqs),
            Dim::bounded(Context, spec.context),
            Dim::fixed(Heads, spec.heads),
            Dim::fixed(Hidden, spec.nope),
            Dim::fixed(ROPE, spec.rope),
        ]);
        let ports = [
            floats(vec![
                Seqs.into(),
                Context.into(),
                Heads.into(),
                Hidden + ROPE,
            ]),
            ids(Role::Positions, [Seqs, Context]),
        ];
        let [x, pos] = m.entry(EntryKind::Forward, ports);
        let (nope, rope) = (spec.nope, spec.rope);
        let out = if spec.rope_first {
            let front = x.slice(3, 0u64, rope).rope(&pos, 1e6, spec.pairs);
            front.concat(&x.slice(3, rope, nope))
        } else {
            let back = x.slice(3, nope, rope).rope(&pos, 1e4, spec.pairs);
            x.slice(3, 0u64, nope).concat(&back)
        };
        m.finish([(Role::Logits, &out)])
    }

    /// The QSA indexer picks keys for causal attention.
    #[derive(Clone, Debug, PartialEq, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct QsaAttend {
        pub seqs: u64,
        pub context: u64,
        /// Ragged rows over kept caches. Null builds a forward.
        #[serde(deserialize_with = "Option::deserialize")]
        pub max_rows: Option<u64>,
        pub compress: u32,
        pub budget: u32,
        #[serde(deserialize_with = "Option::deserialize")]
        pub mrope: Option<QsaMrope>,
        /// A kept cache of block keys. Ragged only.
        pub block_cache: bool,
    }

    const QSA_ROTARY: u32 = 8;

    /// `qi`'s leading rotary lanes turned by M-RoPE coordinates `mr`.
    fn rotate_q(qi: Tensor, cfg: Qsa, mr: Option<&Tensor>) -> Tensor {
        let Some((mr, mc)) = mr.zip(cfg.mrope) else {
            return qi;
        };
        let last = qi.ty().rank() as u32 - 1;
        let front = qi.slice(last, 0u64, INDEX_ROPE).mrope_pairs(
            mr,
            cfg.theta,
            mc.sections,
            mc.interleaved,
            Pairs::Halves,
        );
        front.concat(&qi.slice(last, INDEX_ROPE, INDEX_NOPE))
    }

    /// The graph `spec` names.
    pub fn qsa_attend(spec: &QsaAttend) -> Graph {
        let cfg = Qsa {
            compress: spec.compress,
            budget: spec.budget,
            rotary: QSA_ROTARY,
            theta: 1e4,
            eps: 1e-6,
            ragged: false,
            mrope: spec.mrope,
            block_cache: None,
        };
        let mut dims = vec![
            Dim::bounded(Seqs, spec.seqs),
            Dim::bounded(Context, spec.context),
            Dim::fixed(Heads, 4),
            Dim::fixed(KvHeads, 2),
            Dim::fixed(HeadDim, 8),
            Dim::fixed(INDEX_HEADS, 2),
            Dim::fixed(INDEX_DIM, 16),
            Dim::fixed(INDEX_ROPE, u64::from(QSA_ROTARY)),
            Dim::fixed(INDEX_NOPE, 16 - u64::from(QSA_ROTARY)),
        ];
        if let Some(rows) = spec.max_rows {
            dims.push(Dim::bounded(Rows, rows));
        }
        dims.push(Dim::fixed(INDEX_BLOCK_DIM, 8));
        let m = Model::new(dims);
        let kn = m.weight(
            &[PathSeg::Field("k_norm".into())],
            TensorType::new([INDEX_DIM], DType::F32),
        );
        let lead: &[DimName] = match spec.max_rows {
            Some(_) => &[Rows],
            None => &[Seqs, Context],
        };
        let tok = |tail: &[DimName]| {
            let shape: Vec<DimExpr> = lead.iter().chain(tail).copied().map(Into::into).collect();
            floats(shape)
        };
        let mut ports = vec![
            tok(&[INDEX_HEADS, INDEX_DIM]),
            tok(&[INDEX_DIM]),
            tok(&[Heads, HeadDim]),
            tok(&[KvHeads, HeadDim]),
            tok(&[KvHeads, HeadDim]),
        ];
        if spec.max_rows.is_some() {
            ports.push(ids(Role::Slots, [Rows]));
            ports.push(ids(Role::Positions, [Rows]));
        }
        if spec.mrope.is_some() {
            let mut shape: Vec<DimExpr> = lead.iter().copied().map(Into::into).collect();
            shape.push(3u64.into());
            ports.push(ids(Role::Mrope, shape));
        }
        let kind = match spec.max_rows {
            Some(_) => EntryKind::Step,
            None => EntryKind::Forward,
        };
        let mut ins = m.entry_many(kind, &ports).into_iter();
        let mut next = |what| ins.next().expect(what);
        let [qi, kr, q, k, v] = ["qi", "kr", "q", "k", "v"].map(&mut next);
        let (picked, out) = match spec.max_rows {
            None => {
                assert!(!spec.block_cache, "a block cache needs ragged rows");
                let mr = ins.next();
                let qi = rotate_q(qi, cfg, mr.as_ref());
                let picked = m.qsa_mrope(cfg, [&qi, &kr, &kn], mr.as_ref());
                let out = m.attend(Mask::Causal, 0.25, [&q, &k, &v], Some(&picked));
                (picked, out)
            }
            Some(_) => {
                let (slots, pos) = (next("slots"), next("positions"));
                let mr = ins.next();
                qsa_rows(spec, &m, cfg, [qi, kr, q, k, v, slots, pos], mr, &kn)
            }
        };
        m.finish([(Role::Logits, &out), (Role::Keys, &picked)])
    }

    fn qsa_rows(
        spec: &QsaAttend,
        m: &Model,
        cfg: Qsa,
        [qi, kr, q, k, v, slots, pos]: [Tensor; 7],
        mr: Option<Tensor>,
        kn: &Tensor,
    ) -> (Tensor, Tensor) {
        let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
        let by = [&slots, &pos];
        let kr_all = kr.append(
            &m.kept(TensorType::new([Seqs, Context, INDEX_DIM], DType::F32)),
            by,
        );
        let k_all = k.append(&m.kept(kv_ty.clone()), by);
        let v_all = v.append(&m.kept(kv_ty), by);
        let mr_all = mr.as_ref().map(|mr_in| {
            let shape: Vec<DimExpr> = vec![Seqs.into(), Context.into(), 3u64.into()];
            mr_in.append(&m.kept(TensorType::new(shape, DType::U32)), by)
        });
        let qi = rotate_q(qi, cfg, mr.as_ref());
        let qkn = [&qi, &kr_all, kn];
        let picked = if spec.block_cache {
            let blocks = TensorType::new([Seqs, Context, INDEX_BLOCK_DIM], DType::F32);
            m.qsa_rows_mrope_cached(cfg, qkn, by, mr_all.as_ref(), &m.kept(blocks))
        } else {
            m.qsa_rows_mrope(cfg, qkn, by, mr_all.as_ref())
        };
        let out = m.attend_rows(Mask::Causal, 0.25, [&q, &k_all, &v_all], by, Some(&picked));
        (picked, out)
    }
}

/// One ragged `GroupIndex` step over kept caches.
mod group_step {
    use crate::graphs::push_node;
    use tessera_graph::DimName::{Context, HeadDim, Heads, Rows, Seqs};
    use tessera_graph::{
        DType, Dim, DimExpr, Entry, EntryKind, Graph, GroupIndex, Op, Output, Port, Role,
        TensorType,
    };

    /// Sizes and top-k widths of one group index step.
    #[derive(Clone, Copy, Debug)]
    pub struct GroupStep {
        pub heads: u64,
        pub dim: u64,
        pub seqs: u64,
        pub max_rows: u64,
        pub context: u64,
        pub ratio: u64,
        pub rope: u64,
        pub group_topk: u64,
        pub cand_topk: u64,
    }

    /// The graph `spec` names.
    pub fn group_step(spec: &GroupStep) -> Graph {
        let &GroupStep {
            heads, dim, ratio, ..
        } = spec;
        let mut g = Graph::new(vec![
            Dim::bounded(Seqs, spec.seqs),
            Dim::bounded(Rows, spec.max_rows),
            Dim::bounded(Context, spec.context),
            Dim::fixed(Heads, heads),
            Dim::fixed(HeadDim, dim),
        ]);
        let row_d = TensorType::new(vec![Rows.into(), DimExpr::Const(dim)], DType::F32);
        let ids = TensorType::new([Rows], DType::U32);
        let tys = [
            TensorType::new([Rows, Heads, HeadDim], DType::F32),
            TensorType::new(vec![Rows.into(), DimExpr::Const(heads)], DType::F32),
            row_d.clone(),
            row_d,
            TensorType::new(vec![DimExpr::Const(ratio), DimExpr::Const(dim)], DType::F32),
            TensorType::new([HeadDim], DType::F32),
            ids.clone(),
            ids,
        ];
        let mut inputs = Vec::with_capacity(tys.len());
        let mut args = Vec::with_capacity(tys.len());
        for (port, ty) in tys.into_iter().enumerate() {
            let op = Op::Input {
                entry: 0,
                port: port as u32,
            };
            args.push(push_node(&mut g, op, Vec::new(), ty.clone()));
            inputs.push(Port {
                role: Role::Tokens,
                ty,
            });
        }
        g.kept = vec![
            TensorType::new(
                vec![Seqs.into(), DimExpr::Const(ratio), DimExpr::Const(2 * dim)],
                DType::F32,
            ),
            TensorType::new(
                vec![Seqs.into(), Context.into(), DimExpr::Const(dim / ratio)],
                DType::F32,
            ),
        ];
        let index = GroupIndex {
            ratio: ratio as u32,
            rope: spec.rope as u32,
            theta: 1e4,
            eps: 1e-5,
            group_topk: spec.group_topk as u32,
            candidate_topk: spec.cand_topk as u32,
            raw_state: Some(0),
            group_cache: Some(1),
            tree: false,
        };
        let ty = TensorType::new(
            vec![Rows.into(), DimExpr::Const(spec.cand_topk)],
            DType::U32,
        );
        let out = push_node(&mut g, Op::GroupIndex(index), args, ty);
        g.entries.push(Entry {
            kind: EntryKind::Step,
            inputs,
            outputs: vec![Output {
                role: Role::Candidates,
                node: out,
            }],
        });
        g
    }
}

pub use group_step::{GroupStep, group_step};
pub use listed::{Listed, Queries, listed, slot_bias_step};
pub use qsa::{QsaIndex, qsa_index};
pub use scores::{
    AbsorbedQ, Attend, Lightning, MlaKv, PartialQ, QsaAttend, absorbed_q, attend, lightning,
    mla_kv, mla_kv_nope, partial_q, qsa_attend,
};
pub use split_mla::{SplitMla, split_mla};
