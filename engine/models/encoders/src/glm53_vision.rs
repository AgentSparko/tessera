//! GLM-5.3 vision tower (24-block ViT and 6144-dim merger).

use tessera_models_core::shared::{Dense, layer_norm};
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, EntryKind, Graph, Linear, Model, Norm, Port,
    Role, Shape, Tensor, TensorType, Vector, Weights, declare,
};

/// Merged 2x2 visual tokens per vision launch.
pub const MERGED: DimName = DimName::named("Merged");

const PATCH_DIM: DimName = DimName::named("PatchDim");
const MERGE_AREA: DimName = DimName::named("MergeArea");
const MERGE_DIM: DimName = DimName::named("MergeDim");
const QKV_DIM: DimName = DimName::named("QkvDim");
const MERGER_HIDDEN: DimName = DimName::named("MergerHidden");
const MERGER_FFN: DimName = DimName::named("MergerFfn");
const OUT_HIDDEN: DimName = DimName::named("OutHidden");

/// GLM-5.3 ViT and Flash-style merger configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub depth: u64,
    pub hidden: u64,
    pub intermediate: u64,
    pub heads: u64,
    pub patch_size: u64,
    pub temporal_patch_size: u64,
    pub in_channels: u64,
    pub merge_size: u64,
    pub merger_hidden: u64,
    pub merger_intermediate: u64,
    pub out_hidden: u64,
    pub swiglu_limit: f32,
    pub eps: f32,
    pub rope_theta: f32,
    pub max_merged: u64,
}

impl Config {
    /// Released GLM-5.3 6144-dim vision tower sizes.
    pub fn glm53(max_merged: u64) -> Self {
        Self {
            depth: 24,
            hidden: 1024,
            intermediate: 4096,
            heads: 16,
            patch_size: 14,
            temporal_patch_size: 2,
            in_channels: 3,
            merge_size: 2,
            merger_hidden: 4096,
            merger_intermediate: 10_240,
            out_hidden: 6144,
            swiglu_limit: 10.0,
            eps: 1e-5,
            rope_theta: 10_000.0,
            max_merged,
        }
    }

    /// Released GLM-5.3-Flash 4096-dim vision tower sizes.
    pub fn glm53f(max_merged: u64) -> Self {
        Self {
            out_hidden: 4096,
            ..Self::glm53(max_merged)
        }
    }

    /// Small test configuration for interpreter and lowering checks.
    pub fn small() -> Self {
        Self {
            depth: 2,
            hidden: 64,
            intermediate: 128,
            heads: 4,
            patch_size: 2,
            temporal_patch_size: 2,
            in_channels: 3,
            merge_size: 2,
            merger_hidden: 128,
            merger_intermediate: 192,
            out_hidden: 96,
            swiglu_limit: 10.0,
            eps: 1e-5,
            rope_theta: 10_000.0,
            max_merged: 16,
        }
    }

    pub fn patch_dim(&self) -> u64 {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    pub fn head_dim(&self) -> u64 {
        self.hidden / self.heads
    }

    pub fn merge_area(&self) -> u64 {
        self.merge_size * self.merge_size
    }

    fn dims(&self) -> Vec<Dim> {
        let area = self.merge_area();
        assert!(self.hidden.is_multiple_of(self.heads));
        assert!(self.head_dim().is_multiple_of(4));
        vec![
            Dim::bounded(MERGED, self.max_merged),
            Dim::fixed(PATCH_DIM, self.patch_dim()),
            Dim::fixed(MERGE_AREA, area),
            Dim::fixed(Hidden, self.hidden),
            Dim::fixed(Ffn, self.intermediate),
            Dim::fixed(Heads, self.heads),
            Dim::fixed(HeadDim, self.head_dim()),
            Dim::fixed(Layers, self.depth),
            Dim::fixed(MERGE_DIM, area * self.hidden),
            Dim::fixed(QKV_DIM, 3 * self.hidden),
            Dim::fixed(MERGER_HIDDEN, self.merger_hidden),
            Dim::fixed(MERGER_FFN, self.merger_intermediate),
            Dim::fixed(OUT_HIDDEN, self.out_hidden),
        ]
    }
}

#[derive(Weights)]
struct VitBlock<D: Dense> {
    #[shape(Hidden)]
    norm1: Norm,
    #[shape(Hidden, QKV_DIM)]
    qkv: D,
    #[shape(QKV_DIM)]
    qkv_bias: Vector,
    #[shape(HeadDim)]
    q_norm: Norm,
    #[shape(HeadDim)]
    k_norm: Norm,
    #[shape(Hidden, Hidden)]
    proj: D,
    #[shape(Hidden)]
    proj_bias: Vector,
    #[shape(Hidden)]
    norm2: Norm,
    #[shape(Hidden, Ffn)]
    gate: D,
    #[shape(Ffn)]
    gate_bias: Vector,
    #[shape(Hidden, Ffn)]
    up: D,
    #[shape(Ffn)]
    up_bias: Vector,
    #[shape(Ffn, Hidden)]
    down: D,
    #[shape(Hidden)]
    down_bias: Vector,
}

#[derive(Weights)]
struct Merger<D: Dense> {
    #[shape(MERGER_HIDDEN, MERGER_HIDDEN)]
    proj: D,
    #[shape(MERGER_HIDDEN)]
    ln_w: Norm,
    #[shape(MERGER_HIDDEN)]
    ln_b: Vector,
    #[shape(MERGER_HIDDEN, MERGER_FFN)]
    gate: D,
    #[shape(MERGER_HIDDEN, MERGER_FFN)]
    up: D,
    #[shape(MERGER_FFN, OUT_HIDDEN)]
    down: D,
}

#[derive(Weights)]
struct VitWeights<D: Dense> {
    #[shape(PATCH_DIM, Hidden)]
    patch_proj: Linear,
    #[shape(Hidden)]
    patch_bias: Vector,
    #[shape(Layers)]
    blocks: Vec<VitBlock<D>>,
    #[shape(Hidden)]
    post_norm: Norm,
    #[shape(MERGE_DIM, MERGER_HIDDEN)]
    downsample: D,
    #[shape(MERGER_HIDDEN)]
    downsample_bias: Vector,
    merger: Merger<D>,
}

fn clamped_swiglu(gate: Tensor, up: Tensor, limit: f32) -> Tensor {
    let g = gate.min(limit).act(Act::Silu);
    let u = up.min(limit).max(-limit);
    g.mul(&u)
}

/// Builds the GLM-5.3 vision tower graph outputting `[Merged, OutHidden]`.
pub fn vision_program<D: Dense>(c: &Config) -> Graph {
    let m = Model::new(c.dims());
    let w: VitWeights<D> = declare(&m);
    let grid_port = |role, tail: DimExpr, dt| Port {
        role,
        ty: TensorType::new(Shape(vec![MERGED.into(), MERGE_AREA.into(), tail]), dt),
    };
    let [patches, rot_coords, bounds] = m.entry(
        EntryKind::Forward,
        [
            grid_port(Role::Tokens, PATCH_DIM.into(), DType::F32),
            grid_port(Role::Positions, 3u64.into(), DType::U32),
            grid_port(Role::Positions, 2u64.into(), DType::U32),
        ],
    );
    let p: DimExpr = DimExpr::Dim(MERGED) * DimExpr::Dim(MERGE_AREA);
    let mut x = patches
        .reshape(vec![p.clone(), PATCH_DIM.into()])
        .matmul(&w.patch_proj)
        .add_vector(&w.patch_bias);

    let rot = rot_coords.reshape(vec![p.clone(), 3u64.into()]);
    let bnds = bounds.reshape(vec![p.clone(), 2u64.into()]);
    let rf = (c.head_dim() / 4) as u32;
    let sections = [rf, rf, 0];
    let scale = (c.head_dim() as f32).powf(-0.5);
    let head_shape = vec![p.clone(), Heads.into(), HeadDim.into()];
    let flat_shape = vec![p.clone(), Hidden.into()];
    let hidden_dim: DimExpr = Hidden.into();
    let two_hidden: DimExpr = DimExpr::Const(2) * hidden_dim.clone();

    for blk in &w.blocks {
        let [attn] = m.composite(Composite::Attention, || {
            let h = x.rms_norm(&blk.norm1, c.eps);
            let qkv = blk.qkv.apply(&h).add_vector(&blk.qkv_bias);
            let q = qkv
                .slice(1, 0u64, hidden_dim.clone())
                .reshape(head_shape.clone())
                .rms_norm(&blk.q_norm, c.eps)
                .mrope(&rot, c.rope_theta, sections, false);
            let k = qkv
                .slice(1, hidden_dim.clone(), hidden_dim.clone())
                .reshape(head_shape.clone())
                .rms_norm(&blk.k_norm, c.eps)
                .mrope(&rot, c.rope_theta, sections, false);
            let v = qkv
                .slice(1, two_hidden.clone(), hidden_dim.clone())
                .reshape(head_shape.clone());
            let o = m
                .attend_packed(false, scale, [&q, &k, &v], &bnds)
                .reshape(flat_shape.clone());
            [blk.proj.apply(&o).add_vector(&blk.proj_bias)]
        });
        x = x.add(&attn);
        let [mlp] = m.composite(Composite::Mlp, || {
            let h = x.rms_norm(&blk.norm2, c.eps);
            let g = blk.gate.apply(&h).add_vector(&blk.gate_bias);
            let u = blk.up.apply(&h).add_vector(&blk.up_bias);
            let inner = clamped_swiglu(g, u, c.swiglu_limit);
            [blk.down.apply(&inner).add_vector(&blk.down_bias)]
        });
        x = x.add(&mlp);
    }

    // Channel-first 2x2 spatial merge matches raw downsample weight layout.
    let merged = x
        .rms_norm(&w.post_norm, c.eps)
        .reshape(vec![MERGED.into(), MERGE_AREA.into(), Hidden.into()])
        .permute(&[0, 2, 1])
        .reshape(vec![MERGED.into(), MERGE_DIM.into()]);
    let ds = w.downsample.apply(&merged).add_vector(&w.downsample_bias);
    let h = layer_norm(
        &w.merger.proj.apply(&ds),
        &w.merger.ln_w,
        &w.merger.ln_b,
        c.eps,
    )
    .act(Act::Gelu);
    let inner = clamped_swiglu(
        w.merger.gate.apply(&h),
        w.merger.up.apply(&h),
        c.swiglu_limit,
    );
    let out = w.merger.down.apply(&inner);
    m.finish([(Role::Logits, &out)])
}
