//! DeepSeek-V4.1-Flash ViT with 2D RoPE and 3x3 unfold aligner.

use tessera_models_core::keys::{At, Keys};
use tessera_models_core::shared::Dense;
use tessera_trace::DimName::*;
use tessera_trace::{
    Act, Composite, DType, Dim, DimExpr, DimName, EntryKind, Graph, Linear, Model, Norm, Port,
    Role, Shape, Tensor, TensorType, Vector, Weights, declare,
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
        let mut cfg = Self::ds41_flash(max_merged);
        cfg.depth = depth;
        for (name, slot) in [
            ("hidden_size", &mut cfg.hidden),
            ("intermediate_size", &mut cfg.intermediate),
            ("num_attention_heads", &mut cfg.heads),
            ("patch_size", &mut cfg.patch_size),
            ("downsample_ratio", &mut cfg.downsample_ratio),
            ("max_image_tokens", &mut cfg.max_image_tokens),
            ("min_pixels", &mut cfg.min_pixels),
        ] {
            *slot = k.read_or(&top, format!("vision_config.{name}").as_str(), *slot);
        }
        let flat_out = k.read_or(&top, "hidden_size", cfg.out_hidden);
        cfg.out_hidden = k.read_or(&top, "text_config.hidden_size", flat_out);
        cfg.rope_theta = k.read_or(&top, "vision_config.rope_theta", cfg.rope_theta);
        cfg.image_token = k.read_or(&top, "image_token_id", cfg.image_token);
        if cfg.max_merged == 0 {
            cfg.max_merged = cfg.max_image_tokens;
        }
        Some(cfg)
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
        let head_dim = self.head_dim();
        assert!(self.hidden.is_multiple_of(self.heads));
        assert!(head_dim.is_multiple_of(4));
        let fixed = [
            (PATCH_DIM, self.patch_dim()),
            (MERGE_AREA, area),
            (Hidden, self.hidden),
            (Ffn, self.intermediate),
            (MLP_W1_DIM, 2 * self.intermediate),
            (Heads, self.heads),
            (HeadDim, head_dim),
            (Layers, self.depth),
            (MERGE_DIM, area * self.hidden),
            (QKV_DIM, 3 * self.hidden),
            (OUT_HIDDEN, self.out_hidden),
        ];
        let mut out = Vec::with_capacity(fixed.len() + 2);
        out.push(Dim::bounded(MERGED, self.max_merged));
        out.push(Dim::bounded(TOKENS, self.max_tokens()));
        for (name, size) in fixed {
            out.push(Dim::fixed(name, size));
        }
        out
    }
}

struct VitCtx<'a> {
    m: &'a Model,
    rot_coords: &'a Tensor,
    bounds: &'a Tensor,
    eps: f32,
    rope_theta: f32,
    sections: [u32; 3],
    scale: f32,
}

impl<'a> VitCtx<'a> {
    fn project_heads(&self, qkv: &Tensor, index: u64, rotate: bool) -> Tensor {
        let hidden: DimExpr = Hidden.into();
        let offset: DimExpr = match index {
            0 => 0u64.into(),
            1 => hidden.clone(),
            _ => DimExpr::Const(index) * hidden.clone(),
        };
        let part =
            qkv.slice(1, offset, hidden)
                .reshape(vec![TOKENS.into(), Heads.into(), HeadDim.into()]);
        if rotate {
            part.mrope(self.rot_coords, self.rope_theta, self.sections, false)
        } else {
            part
        }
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

impl<D: Dense> VitBlock<D> {
    fn apply_attn(&self, ctx: &VitCtx<'_>, x: &Tensor) -> Tensor {
        let [attn] = ctx.m.composite(Composite::Attention, || {
            let h = x.rms_norm(&self.norm1, ctx.eps);
            let qkv = self.wqkv.apply(&h).add_vector(&self.wqkv_bias);
            let q = ctx.project_heads(&qkv, 0, true);
            let k = ctx.project_heads(&qkv, 1, true);
            let v = ctx.project_heads(&qkv, 2, false);
            let o = ctx
                .m
                .attend_packed(false, ctx.scale, [&q, &k, &v], ctx.bounds)
                .reshape(vec![TOKENS.into(), Hidden.into()]);
            [self.wo.apply(&o).add_vector(&self.wo_bias)]
        });
        attn
    }

    fn apply_mlp(&self, m: &Model, eps: f32, x: &Tensor) -> Tensor {
        let [mlp] = m.composite(Composite::Mlp, || {
            let h = x.rms_norm(&self.norm2, eps);
            let gu = self.mlp_w1.apply(&h);
            let ffn: DimExpr = Ffn.into();
            let gate = gu.slice(1, 0u64, ffn.clone());
            let up = gu.slice(1, ffn.clone(), ffn);
            [self.mlp_w2.apply(&gate.act(Act::Silu).mul(&up))]
        });
        mlp
    }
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

impl<D: Dense> Aligner<D> {
    fn apply(&self, unfolded: &Tensor) -> Tensor {
        let hidden = self
            .w1
            .apply(unfolded)
            .add_vector(&self.w1_bias)
            .act(Act::Gelu);
        self.w2.apply(&hidden).add_vector(&self.w2_bias)
    }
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
    let ctx = VitCtx {
        m: &m,
        rot_coords: &rot_coords,
        bounds: &bounds,
        eps: c.eps,
        rope_theta: c.rope_theta,
        sections: [rf, rf, 0],
        scale: (c.head_dim() as f32).powf(-0.5),
    };

    for blk in &w.blocks {
        let attn = blk.apply_attn(&ctx, &x);
        x = x.add(&attn);
        let mlp = blk.apply_mlp(&m, c.eps, &x);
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
    let out = w.aligner.apply(&unfolded);
    m.finish([(Role::Logits, &out)])
}
