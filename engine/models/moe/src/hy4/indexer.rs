//! DSA indexer blocks for Hy4-flash and Hy4.

use super::{Config, IDX_DIM, IDX_HEADS, IDX_NOPE, IDX_RATIO, Q_LATENT};
use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::{Indexer, ROPE, cat, layer_norm, part};
use tessera_trace::DimName::Hidden;
use tessera_trace::{
    DType, DimExpr, GroupIndex, Kept, Linear, Model, Norm, Pairs, PathSeg, Tensor, TensorType,
    Vector,
};

/// Compressed group DSA indexer dimensions.
#[derive(Clone, Copy, Debug)]
pub struct CompressedIndex {
    pub heads: u64,
    pub dim: u64,
    pub ratio: u64,
    pub group_topk: u64,
    pub candidate_topk: u64,
}

/// Standard DSA indexer with per-layer full/shared mask.
#[derive(Clone, Debug)]
pub struct StandardIndex {
    pub heads: u64,
    pub dim: u64,
    pub keep: u64,
    /// True for full indexer layers, false for shared.
    pub full_layers: Vec<bool>,
}

/// Sparse indexer configuration for Hy4-flash or Hy4.
#[derive(Clone, Debug)]
pub enum IndexKind {
    Compressed(CompressedIndex),
    Standard(StandardIndex),
}

pub(super) fn read_standard(k: &mut Keys, at: &At, layers: u64) -> Option<IndexKind> {
    let heads: u64 = k.read_or(at, "index_n_heads", 0);
    if heads == 0 {
        return None;
    }
    let dim: u64 = k.read_or(at, "index_head_dim", 128);
    let keep: u64 = k.read_or(at, "index_topk", 2048);
    let raw: Option<Vec<String>> = k.read_or(at, "indexer_types", None);
    let full_layers = match raw {
        Some(list) => {
            if list.len() != layers as usize {
                k.misfit(
                    &at.paths("indexer_types")[0],
                    format!("indexer_types len {} != layers {layers}", list.len()),
                );
            }
            let mut mask = Vec::with_capacity(list.len());
            for (i, s) in list.iter().enumerate() {
                match s.as_str() {
                    "full" => mask.push(true),
                    "shared" => mask.push(false),
                    other => {
                        k.misfit(
                            &at.paths("indexer_types")[0],
                            format!("layer {i}: unknown indexer_type {other}"),
                        );
                        mask.push(false);
                    }
                }
            }
            if mask.first() == Some(&false) {
                k.misfit(
                    &at.paths("indexer_types")[0],
                    "layer 0 cannot have shared indexer",
                );
            }
            mask
        }
        None => vec![true; layers as usize],
    };
    Some(IndexKind::Standard(StandardIndex {
        heads,
        dim,
        keep,
        full_layers,
    }))
}

fn turn_tail(
    t: Tensor,
    c: &Config,
    positions: &Tensor,
    mrope: Option<&Tensor>,
    dim: u64,
) -> Tensor {
    let turn = |x: Tensor| match mrope {
        Some(mr) => x.mrope_pairs(mr, c.rope_theta_dsa, c.mrope_section, true, Pairs::Adjacent),
        None => x.rope(positions, c.rope_theta_dsa, Pairs::Adjacent),
    };
    if c.rope == 0 || c.rope >= dim {
        return turn(t);
    }
    let last = t.ty().rank() as u32 - 1;
    t.slice(last, 0u64, IDX_NOPE)
        .concat(&turn(t.slice(last, IDX_NOPE, ROPE)))
}

/// Standard DSA top-k pick with tail RoPE for Hy4.
pub(super) fn pick_standard(
    w: &Indexer,
    c: &Config,
    [qr, h, positions]: [&Tensor; 3],
    k_proj: Tensor,
    mrope: Option<&Tensor>,
    lead: &[DimExpr],
    step: Option<(&Tensor, &Kept)>,
) -> Tensor {
    let Some(IndexKind::Standard(ix)) = &c.index else {
        panic!("standard indexer configured");
    };
    let q = turn_tail(
        qr.matmul(&w.wq)
            .reshape(cat(lead, [IDX_HEADS.into(), IDX_DIM.into()])),
        c,
        positions,
        mrope,
        ix.dim,
    );
    let mut k = turn_tail(
        layer_norm(&k_proj, &w.k_norm, &w.k_bias, c.eps),
        c,
        positions,
        mrope,
        ix.dim,
    );
    if let Some((slots, kept)) = step {
        k = k.append(kept, [slots, positions]).gather(slots);
    }
    let scale = 1.0 / ((ix.heads * ix.dim) as f32).sqrt();
    let by_head = h
        .matmul(&w.weights)
        .scale(scale)
        .reshape(cat(lead, [1u64.into(), IDX_HEADS.into()]));
    crate::kimi_k31::score_index_keys(&q, &k, &by_head, lead, positions, step.is_some())
}

pub(super) struct CompressedIndexer {
    q_proj: Linear,
    head_w: Linear,
    tk_proj: Linear,
    tk_norm: Norm,
    kv_proj: Linear,
    kg_proj: Linear,
    ape: Tensor,
    k_norm: Vector,
}

impl CompressedIndexer {
    pub(super) fn declare(m: &Model, path: &mut Vec<PathSeg>) -> Self {
        let hid: DimExpr = Hidden.into();
        let ql: DimExpr = Q_LATENT.into();
        let d: DimExpr = IDX_DIM.into();
        path.push(PathSeg::Field("ape".into()));
        let ape = m.weight(path, TensorType::new([IDX_RATIO, IDX_DIM], DType::F32));
        path.pop();
        Self {
            q_proj: part(m, path, "q_proj", &[ql, IDX_HEADS * IDX_DIM]),
            head_w: part(m, path, "head_w", &[hid.clone(), IDX_HEADS.into()]),
            tk_proj: part(m, path, "tk_proj", &[hid, d.clone()]),
            tk_norm: part(m, path, "tk_norm", std::slice::from_ref(&d)),
            kv_proj: part(m, path, "kv_proj", &[d.clone(), d.clone()]),
            kg_proj: part(m, path, "kg_proj", &[d.clone(), d.clone()]),
            ape,
            k_norm: part(m, path, "k_norm", std::slice::from_ref(&d)),
        }
    }

    pub(super) fn pick(
        &self,
        m: &Model,
        c: &Config,
        [h, qr, positions]: [&Tensor; 3],
        mrope: Option<&Tensor>,
        lead: &[DimExpr],
        step: Option<(&Tensor, (&Kept, &Kept))>,
    ) -> Tensor {
        let Some(IndexKind::Compressed(ix)) = &c.index else {
            panic!("compressed indexer configured");
        };
        let q_raw = qr
            .matmul(&self.q_proj)
            .reshape(cat(lead, [IDX_HEADS.into(), IDX_DIM.into()]));
        let q = turn_tail(q_raw, c, positions, mrope, ix.dim);
        let hw_scale = 1.0 / ((ix.heads * ix.dim) as f32).sqrt();
        let hw = h.matmul(&self.head_w).scale(hw_scale);
        let tk = h.matmul(&self.tk_proj).rms_norm(&self.tk_norm, c.eps);
        let kv = tk.matmul(&self.kv_proj);
        let kg = tk.matmul(&self.kg_proj);
        let cfg = GroupIndex {
            ratio: ix.ratio as u32,
            rope: c.rope as u32,
            theta: c.rope_theta_dsa,
            eps: c.eps,
            group_topk: ix.group_topk as u32,
            candidate_topk: ix.candidate_topk as u32,
            raw_state: None,
            group_cache: None,
            tree: false,
        };
        let kn = self.k_norm.stored();
        match step {
            Some((sl, (raw, grp))) => m.group_index_rows(
                cfg,
                [&q, &hw, &kv, &kg, &self.ape, kn],
                [sl, positions],
                [raw, grp],
            ),
            None => m.group_index(cfg, [&q, &hw, &kv, &kg, &self.ape, kn, positions]),
        }
    }
}
