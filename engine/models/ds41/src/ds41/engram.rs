//! DeepSeek-V4.1 host Engram injection and hash-table layout.

use super::{Config, ENGRAM_DIM, HC};
use tessera_models_core::shared::{cat, part};
use tessera_models_moe::hy4::pcg64_odd_multipliers;
use tessera_trace::DimName::Hidden;
use tessera_trace::{Act, DType, DimExpr, Linear, Model, PathSeg, Shape, Tensor, TensorType};

/// Per-layer Engram projection and stream gate weights.
pub struct DsEngram {
    pub wkv: Linear,
    pub q_weight: Tensor,
    pub k_weight: Tensor,
}

impl DsEngram {
    pub(super) fn declare(m: &Model, p: &mut Vec<PathSeg>, c: &Config) -> Self {
        let hid: DimExpr = Hidden.into();
        let in_dim: DimExpr = ENGRAM_DIM.into();
        let kv_out = DimExpr::Const(c.hc_mult + 1) * hid.clone();
        let wt = |m: &Model, p: &mut Vec<PathSeg>, name: &str| {
            p.push(PathSeg::Field(name.into()));
            let t = m.weight(
                p,
                TensorType::new(Shape(vec![HC.into(), Hidden.into()]), DType::F32),
            );
            p.pop();
            t
        };
        Self {
            wkv: part(m, p, "wkv", &[in_dim, kv_out]),
            q_weight: wt(m, p, "q_weight"),
            k_weight: wt(m, p, "k_weight"),
        }
    }

    /// Applies vectorized gated Engram injection to 4-stream hyper state `h`.
    pub(super) fn apply(
        &self,
        c: &Config,
        h: &Tensor,
        raw: &Tensor,
        lead: &[DimExpr],
        vis_mask: Option<&Tensor>,
    ) -> Tensor {
        let axis = lead.len() as u32;
        let hc_hid = cat(lead, [HC.into(), Hidden.into()]);
        let kv = raw.matmul(&self.wkv);
        let keys = kv.slice(axis, 0u64, HC * Hidden).reshape(hc_hid);
        let value = kv
            .slice(axis, c.hc_mult * c.stack.hidden, Hidden)
            .reshape(cat(lead, [1u64.into(), Hidden.into()]))
            .expand(axis, HC);
        let q_n = h.rms(c.eps).mul(&self.q_weight);
        let k_n = keys.rms(c.eps).mul(&self.k_weight);
        let scale = (c.stack.hidden as f32).sqrt();
        let mut gate_hc = q_n
            .mul(&k_n)
            .mean(axis + 1)
            .scale(scale)
            .act(Act::SignedSqrt)
            .act(Act::Sigmoid);
        if let Some(mask) = vis_mask {
            gate_hc = gate_hc.mul(&mask.expand(axis, HC));
        }
        let gate = gate_hc
            .reshape(cat(lead, [HC.into(), 1u64.into()]))
            .expand(axis + 1, Hidden);
        h.add(&value.mul(&gate))
    }
}

/// Per-layer Engram hash parameters matching `inference/engram.py`.
#[derive(Clone, Debug)]
pub struct EngramTableSpec {
    pub layer_id: u64,
    pub total_rows: u64,
    pub multipliers: Vec<i64>,
    pub vocab_sizes: Vec<i64>,
    pub offsets: Vec<i64>,
}

fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n.is_multiple_of(2) {
        return n == 2;
    }
    let mut d = 3u64;
    while d * d <= n {
        if n.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// Computes exact prime buckets, offsets, and PCG64 multipliers per layer.
pub fn engram_specs(e: &super::EngramCfg) -> Result<Vec<EngramTableSpec>, String> {
    if e.layers.len() != e.num_embeddings.len() {
        return Err("engram layers and num_embeddings lengths differ".into());
    }
    let n_ngrams = e.max_ngram.saturating_sub(1) as usize;
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(e.layers.len());
    for (&layer_id, &want_rows) in e.layers.iter().zip(&e.num_embeddings) {
        let mut vocab_sizes = Vec::with_capacity(n_ngrams * e.heads as usize);
        let mut offsets = Vec::with_capacity(n_ngrams * e.heads as usize);
        let mut off = 0i64;
        for _ in 0..n_ngrams {
            let mut cur = e.vocab_size.saturating_sub(1);
            for _ in 0..e.heads {
                cur += 1;
                while !is_prime(cur) || !seen.insert(cur) {
                    cur += 1;
                }
                offsets.push(off);
                vocab_sizes.push(cur as i64);
                off += cur as i64;
            }
        }
        if off as u64 != want_rows {
            return Err(format!(
                "engram layer {layer_id}: prime sum {off} != config {want_rows}"
            ));
        }
        let multipliers = pcg64_odd_multipliers(
            10_007 * layer_id,
            e.max_ngram as usize,
            e.compressed_vocab as i64,
        );
        out.push(EngramTableSpec {
            layer_id,
            total_rows: want_rows,
            multipliers,
            vocab_sizes,
            offsets,
        });
    }
    Ok(out)
}
