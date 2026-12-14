//! DeepSeek-V4.1-Flash ViT with 2D RoPE and 3x3 unfold aligner.

use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::Dense;
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, EntryKind, Graph, Linear, Model, Norm, Port,
    Role, Shape, TensorType, Vector, Weights, declare,
};

/// Aligner output tokens (`n_llm_h * n_llm_w`) per vision launch.
pub const MERGED: DimName = DimName::named("Merged");

/// Packed ViT patch tokens (`sum n_vit_h * n_vit_w`) per launch.
pub const TOKENS: DimName = DimName::named("Tokens");

const PATCH_DIM: DimName = DimName::named("PatchDim");
const MERGE_AREA: DimName = DimName::named("MergeArea");
const MERGE_DIM: DimName = DimName::named("MergeDim");
const QKV_DIM: DimName = DimName::named("QkvDim");
const MLP_W1_DIM: DimName = DimName::named("MlpW1Dim");
const OUT_HIDDEN: DimName = DimName::named("OutHidden");

/// DeepSeek-V4.1 ViT and 3x3 unfold aligner configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub depth: u64,
    pub hidden: u64,
    pub intermediate: u64,
    pub heads: u64,
    pub out_hidden: u64,
    pub patch_size: u64,
    pub in_channels: u64,
    pub downsample_ratio: u64,
    pub rope_theta: f32,
    pub eps: f32,
    pub max_image_tokens: u64,
    pub min_pixels: u64,
    pub image_token: u32,
    pub max_merged: u64,
}

impl VisionConfig {
    /// Parses `vision_config` from a `deepseek_v41` `config.json`.
    pub fn read(k: &mut Keys, max_merged: u64) -> Option<Self> {
        let top = At::top();
        let depth: u64 = k.read_or(&top, "vision_config.num_hidden_layers", 0);
        if depth == 0 {
            return None;
        }
        let hidden: u64 = k.read_or(&top, "vision_config.hidden_size", 1024);
        let intermediate: u64 = k.read_or(&top, "vision_config.intermediate_size", 2816);
        let heads: u64 = k.read_or(&top, "vision_config.num_attention_heads", 16);
        let flat_out: u64 = k.read_or(&top, "hidden_size", 5120);
        let out_hidden: u64 = k.read_or(&top, "text_config.hidden_size", flat_out);
        let patch_size: u64 = k.read_or(&top, "vision_config.patch_size", 14);
        let downsample_ratio: u64 = k.read_or(&top, "vision_config.downsample_ratio", 3);
        let rope_theta: f32 = k.read_or(&top, "vision_config.rope_theta", 10_000.0);
        let max_image_tokens: u64 = k.read_or(&top, "vision_config.max_image_tokens", 1024);
        let min_pixels: u64 = k.read_or(&top, "vision_config.min_pixels", 295_936);
        let image_token: u32 = k.read_or(&top, "image_token_id", 129_264);
        Some(Self {
            depth,
            hidden,
            intermediate,
            heads,
            out_hidden,
            patch_size,
            in_channels: 3,
            downsample_ratio,
            rope_theta,
            eps: 1e-6,
            max_image_tokens,
            min_pixels,
            image_token,
            max_merged: if max_merged == 0 {
                max_image_tokens
            } else {
                max_merged
            },
        })
    }

    /// Released DeepSeek-V4.1-Flash vision tower sizes.
    pub fn ds41_flash(max_merged: u64) -> Self {
        Self {
            depth: 32,
            hidden: 1024,
            intermediate: 2816,
            heads: 16,
            out_hidden: 5120,
            patch_size: 14,
            in_channels: 3,
            downsample_ratio: 3,
            rope_theta: 10_000.0,
            eps: 1e-6,
            max_image_tokens: 1024,
            min_pixels: 295_936,
            image_token: 129_264,
            max_merged,
        }
    }

    /// Small test configuration for interpreter and lowering checks.
    pub fn small() -> Self {
        Self {
            depth: 2,
            hidden: 64,
            intermediate: 96,
            heads: 4,
            out_hidden: 80,
            patch_size: 4,
            in_channels: 3,
            downsample_ratio: 3,
            rope_theta: 10_000.0,
            eps: 1e-6,
            max_image_tokens: 64,
            min_pixels: 64,
            image_token: 129_264,
            max_merged: 16,
        }
    }

    pub fn patch_dim(&self) -> u64 {
        self.in_channels * self.patch_size * self.patch_size
    }

    pub fn head_dim(&self) -> u64 {
        self.hidden / self.heads
    }

    pub fn merge_area(&self) -> u64 {
        self.downsample_ratio * self.downsample_ratio
    }

    pub fn max_tokens(&self) -> u64 {
        self.max_merged * self.merge_area()
    }

    fn dims(&self) -> Vec<Dim> {
        let area = self.merge_area();
        assert!(self.hidden.is_multiple_of(self.heads));
        assert!(self.head_dim().is_multiple_of(4));
        vec![
            Dim::bounded(MERGED, self.max_merged),
            Dim::bounded(TOKENS, self.max_tokens()),
            Dim::fixed(PATCH_DIM, self.patch_dim()),
            Dim::fixed(MERGE_AREA, area),
            Dim::fixed(Hidden, self.hidden),
            Dim::fixed(Ffn, self.intermediate),
            Dim::fixed(MLP_W1_DIM, 2 * self.intermediate),
            Dim::fixed(Heads, self.heads),
            Dim::fixed(HeadDim, self.head_dim()),
            Dim::fixed(Layers, self.depth),
            Dim::fixed(MERGE_DIM, area * self.hidden),
            Dim::fixed(QKV_DIM, 3 * self.hidden),
            Dim::fixed(OUT_HIDDEN, self.out_hidden),
        ]
    }
}

#[derive(Weights)]
struct VitBlock<D: Dense> {
    #[shape(Hidden)]
    norm1: Norm,
    #[shape(Hidden, QKV_DIM)]
    wqkv: D,
    #[shape(QKV_DIM)]
    wqkv_bias: Vector,
    #[shape(Hidden, Hidden)]
    wo: D,
    #[shape(Hidden)]
    wo_bias: Vector,
    #[shape(Hidden)]
    norm2: Norm,
    #[shape(Hidden, MLP_W1_DIM)]
    mlp_w1: D,
    #[shape(Ffn, Hidden)]
    mlp_w2: D,
}

#[derive(Weights)]
struct Aligner<D: Dense> {
    #[shape(MERGE_DIM, OUT_HIDDEN)]
    w1: D,
    #[shape(OUT_HIDDEN)]
    w1_bias: Vector,
    #[shape(OUT_HIDDEN, OUT_HIDDEN)]
    w2: D,
    #[shape(OUT_HIDDEN)]
    w2_bias: Vector,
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
    norm: Norm,
    aligner: Aligner<D>,
}

/// Builds the DeepSeek-V4.1 vision tower graph outputting `[Merged, OutHidden]`.
pub fn vision_program<D: Dense>(c: &VisionConfig) -> Graph {
    let m = Model::new(c.dims());
    let w: VitWeights<D> = declare(&m);
    let tok_port = |role, tail: DimExpr, dt| Port {
        role,
        ty: TensorType::new(Shape(vec![TOKENS.into(), tail]), dt),
    };
    let [patches, rot_coords, bounds, unfold_idx, unfold_mask] = m.entry(
        EntryKind::Forward,
        [
            tok_port(Role::Tokens, PATCH_DIM.into(), DType::F32),
            tok_port(Role::Positions, 3u64.into(), DType::U32),
            tok_port(Role::Positions, 2u64.into(), DType::U32),
            Port {
                role: Role::Positions,
                ty: TensorType::new([MERGED, MERGE_AREA], DType::U32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new(
                    Shape(vec![MERGED.into(), MERGE_AREA.into(), 1u64.into()]),
                    DType::F32,
                ),
            },
        ],
    );

    let mut x = patches.matmul(&w.patch_proj).add_vector(&w.patch_bias);
    let rf = (c.head_dim() / 4) as u32;
    let sections = [rf, rf, 0];
    let scale = (c.head_dim() as f32).powf(-0.5);
    let head_shape = vec![TOKENS.into(), Heads.into(), HeadDim.into()];
    let flat_shape = vec![TOKENS.into(), Hidden.into()];
    let hidden_dim: DimExpr = Hidden.into();
    let two_hidden: DimExpr = DimExpr::Const(2) * hidden_dim.clone();
    let ffn_dim: DimExpr = Ffn.into();

    for blk in &w.blocks {
        let [attn] = m.composite(Composite::Attention, || {
            let h = x.rms_norm(&blk.norm1, c.eps);
            let qkv = blk.wqkv.apply(&h).add_vector(&blk.wqkv_bias);
            let q = qkv
                .slice(1, 0u64, hidden_dim.clone())
                .reshape(head_shape.clone())
                .mrope(&rot_coords, c.rope_theta, sections, false);
            let k = qkv
                .slice(1, hidden_dim.clone(), hidden_dim.clone())
                .reshape(head_shape.clone())
                .mrope(&rot_coords, c.rope_theta, sections, false);
            let v = qkv
                .slice(1, two_hidden.clone(), hidden_dim.clone())
                .reshape(head_shape.clone());
            let o = m
                .attend_packed(false, scale, [&q, &k, &v], &bounds)
                .reshape(flat_shape.clone());
            [blk.wo.apply(&o).add_vector(&blk.wo_bias)]
        });
        x = x.add(&attn);
        let [mlp] = m.composite(Composite::Mlp, || {
            let h = x.rms_norm(&blk.norm2, c.eps);
            let gu = blk.mlp_w1.apply(&h);
            let gate = gu.slice(1, 0u64, ffn_dim.clone());
            let up = gu.slice(1, ffn_dim.clone(), ffn_dim.clone());
            [blk.mlp_w2.apply(&gate.act(Act::Silu).mul(&up))]
        });
        x = x.add(&mlp);
    }

    // Channel-first 3x3 unfold with zero-masked edge padding.
    let normed = x.rms_norm(&w.norm, c.eps);
    let flat_n: DimExpr = DimExpr::Dim(MERGED) * DimExpr::Dim(MERGE_AREA);
    let unfolded = normed
        .gather(&unfold_idx.reshape(vec![flat_n]))
        .reshape(vec![MERGED.into(), MERGE_AREA.into(), Hidden.into()])
        .mul(&unfold_mask.expand(2, Hidden))
        .permute(&[0, 2, 1])
        .reshape(vec![MERGED.into(), MERGE_DIM.into()]);
    let hidden = w
        .aligner
        .w1
        .apply(&unfolded)
        .add_vector(&w.aligner.w1_bias)
        .act(Act::Gelu);
    let out = w.aligner.w2.apply(&hidden).add_vector(&w.aligner.w2_bias);
    m.finish([(Role::Logits, &out)])
}
