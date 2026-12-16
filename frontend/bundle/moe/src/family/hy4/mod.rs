//! Tencent Hy4-flash (`hy_v4_flash`) directory loading and weight rules.

#[cfg(test)]
mod hy4_test;

use std::error::Error;
use tessera_bundle_core::arch::{
    Arch, Ask, Built, Spot, open_streamed, parse_keys, push_routed_mlp, push_rules, streamed,
};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::parts::{Cut, Part, from_streamed};
use tessera_bundle_core::{DecoderVision, LoadedVision, Weights};
use tessera_engine::Linear;
use tessera_engine::hy4::{
    Config, IndexKind, KflyMeldConfig, KflyMeldMode, PlainLatent, RotatedLatent, VisionConfig,
    parse_engram_plan, pcg64_odd_multipliers, program, stepper, vision_program,
};
use tessera_engine::{PleConfig, PleRowFormat, PleShard, PleTable};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

tessera_bundle_core::arch!(
    "hy4",
    [
        Spot::Type("hy_v4"),
        Spot::Type("hy_v4_vl"),
        Spot::Type("hy_v4_flash"),
        Spot::Class("HYV4ForCausalLM"),
        Spot::Class("HYV4ForConditionalGeneration"),
        Spot::Class("HYV4VLForConditionalGeneration"),
        Spot::Class("HYV4FlashForCausalLM"),
        Spot::Class("HYV4FlashForConditionalGeneration"),
    ],
    step: step,
    forward: forward,
    part: part,
    ple: ple,
    vision: vision,
);

const VISION_SIDECARS: [&str; 3] = [
    "dense/exlr8-extra-vit.safetensors",
    "dense/vision-bf16.safetensors",
    "vision-bf16.safetensors",
];
const VISION_PATCH: &str = "vit.embeddings.patch_embedding.weight";

fn vis(
    d: &std::path::Path,
    m: Option<&str>,
    o: &tessera_bundle_core::Overrides,
) -> Result<Option<tessera_bundle_core::family::VisionOffer>> {
    tessera_bundle_core::family::vision_offer(d, m, o, &VISION_SIDECARS, VISION_PATCH)
}

use tessera_bundle_core::family::read_kfly_sidecar;
use tessera_checkpoint::OfferOverlay;

fn build(ask: &Ask, is_step: bool) -> Result<Built> {
    let mut cfg = parse_config(ask.json, ask.sizes)?;
    if is_step && vis(ask.dir, ask.manifest, ask.overrides)?.is_some() {
        cfg.multimodal = true;
    }
    let fns = [
        program::<PlainLatent>,
        stepper::<PlainLatent>,
        program::<RotatedLatent>,
        stepper::<RotatedLatent>,
    ];
    if is_step
        && !ask.taps.is_empty()
        && let Some(sc) = read_kfly_sidecar(ask.dir, "25,29,33,37,41")?
    {
        let mode = KflyMeldMode::parse(&sc.mode)
            .ok_or_else(|| format!("unknown kfly-meld mode: {}", sc.mode))?;
        cfg.kfly_meld = Some(KflyMeldConfig {
            mode,
            tap_layers: sc.tap_layers,
        });
        let base = tessera_bundle_core::offer_for(ask.dir, ask.manifest, ask.overrides)?;
        let merged: Box<dyn tessera_checkpoint::Offer> =
            Box::new(OfferOverlay::new(sc.offer, base));
        return streamed(merged, ask, is_step, cfg, |c| &mut c.stack, rules, fns);
    }
    open_streamed(ask, is_step, cfg, |c| &mut c.stack, rules, fns)
}

fn step(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, true)
}

fn forward(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, false)
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let mut cfg = parse_config(cut.json, cut.sized(256))?;
    if vis(&cut.dir, cut.manifest, cut.overrides)?.is_some() {
        cfg.multimodal = true;
    }
    let layers = cfg.stack.layers;
    let fns = [stepper::<PlainLatent>, stepper::<RotatedLatent>];
    from_streamed(cut, cfg, layers, rules, fns)
}

pub fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    parse_keys(json, |keys| Config::read(keys, seqs, context))
}

/// Maps traced Hy4-flash weights to checkpoint tensor names.
pub fn rules(c: &Config, rotated: bool) -> Vec<Rule> {
    let mut rules = vec![
        ("embed".into(), "model.embed_tokens".into()),
        ("norm".into(), "model.norm".into()),
    ];
    push_rules(
        &mut rules,
        "hc_head",
        "model.hc_head",
        "fn_w=hc_head_fn base=hc_head_base scale=hc_head_scale",
    );
    if !c.tied {
        rules.push(("head".into(), "lm_head".into()));
    }
    if let Some(kc) = &c.kfly_meld {
        push_rules(
            &mut rules,
            "kfly",
            "kfly",
            "h128 hid_in_signs hid_keep_table hid_swap_table hid_sign_table",
        );
        for ti in 0..kc.tap_layers.len() {
            let p = format!("kfly.kv.{ti}");
            push_rules(
                &mut rules,
                &p,
                &p,
                "in_signs keep_table swap_table sign_table",
            );
        }
    }
    let (mut di, mut si, mut mi, mut ii) = (0usize, 0usize, 0usize, 0usize);
    for l in 0..c.stack.layers as usize {
        let at = format!("model.layers.{l}");
        push_rules(
            &mut rules,
            &format!("attn_hc.{l}"),
            &format!("{at}.hc_attn_layer.hc_pre"),
            "fn_w=hc_fn base=hc_base scale=hc_scale",
        );
        push_rules(
            &mut rules,
            &format!("mlp_hc.{l}"),
            &format!("{at}.hc_mlp_layer.hc_pre"),
            "fn_w=hc_fn base=hc_base scale=hc_scale",
        );
        if let Some(slot) = c.engram_slot(l) {
            let (ep, src) = (format!("engram.{slot}"), format!("{at}.engram_layer"));
            push_rules(
                &mut rules,
                &ep,
                &src,
                "head_norms=lookup_per_head_norms.{} val_w=value_proj val_b=value_proj.bias pre_gamma=unified_pre_gamma",
            );
            for hc in 0..c.hc_mult as usize {
                for (f, s) in [
                    ("key_w", "key_projs"),
                    ("norm_key", "norm_key"),
                    ("norm_query", "norm_query"),
                    ("hc_scales", "unified_per_hc_scales"),
                ] {
                    rules.push((format!("{ep}.{f}.{hc}"), format!("{src}.{s}.{hc}")));
                }
                rules.push((
                    format!("{ep}.key_b.{hc}"),
                    format!("{src}.key_projs.{hc}.bias"),
                ));
            }
        }
        let ap = if c.swa_pattern[l] {
            let p = format!("swa.{si}");
            si += 1;
            p
        } else {
            match &c.index {
                Some(IndexKind::Compressed(_)) => {
                    const IDX: &str = "q_proj=query_projection head_w=head_weight_projection tk_proj=token_key_projection tk_norm=token_key_norm kv_proj=key_value_projection kg_proj=key_gate_projection ape=intra_group_ape k_norm=key_norm";
                    push_rules(
                        &mut rules,
                        &format!("indexers.{di}"),
                        &format!("{at}.self_attn.compressed_indexer"),
                        IDX,
                    );
                }
                Some(IndexKind::Standard(s)) if s.full_layers[l] => {
                    const STD_IDX: &str =
                        "wq=wq_b wk=wk k_norm=k_norm k_bias=k_norm.bias weights=weights_proj";
                    push_rules(
                        &mut rules,
                        &format!("indexers.{ii}"),
                        &format!("{at}.self_attn.indexer"),
                        STD_IDX,
                    );
                    ii += 1;
                }
                _ => {}
            }
            let p = format!("dsa.{di}");
            di += 1;
            p
        };
        rules.push((format!("{ap}.input_norm"), format!("{at}.input_layernorm")));
        const ATTN: &str = "q_a=q_a_proj q_norm=q_a_layernorm q_b=q_b_proj kv_a=kv_a_proj_with_mqa kv_norm=kv_a_layernorm kv_b=kv_b_proj linear_gate o=o_proj sinks=learnable_sink_param";
        push_rules(&mut rules, &ap, &format!("{at}.self_attn"), ATTN);
        if c.post_proj_norm {
            rules.push((
                format!("{ap}.post_proj_norm"),
                format!("{at}.self_attn.post_proj_norm"),
            ));
        }
        if (l as u64) < c.dense_layers {
            let dp = format!("dense.{l}");
            rules.push((
                format!("{dp}.post_attn_norm"),
                format!("{at}.post_attention_layernorm"),
            ));
            if c.post_fc2_norm {
                rules.push((
                    format!("{dp}.post_fc2_norm"),
                    format!("{at}.mlp.post_fc2_norm"),
                ));
            }
            push_rules(
                &mut rules,
                &format!("{dp}.mlp"),
                &format!("{at}.mlp"),
                "gate=gate_proj up=up_proj down=down_proj",
            );
        } else {
            let mp = format!("moe.{mi}");
            mi += 1;
            push_rules(
                &mut rules,
                &mp,
                &at,
                "post_attn_norm=post_attention_layernorm router=mlp.gate router_bias=mlp.gate.e_score_correction_bias",
            );
            if c.latent_moe {
                push_rules(
                    &mut rules,
                    &mp,
                    &at,
                    "routed_down=mlp.routed_expert_down_proj routed_up=mlp.routed_expert_up_proj combine_norm=mlp.combine_output_norm",
                );
            }
            push_routed_mlp(
                &mut rules,
                (&format!("{mp}.shared"), &format!("{at}.mlp.shared_experts")),
                (&format!("{mp}.routed"), "ex_", &format!("{at}.mlp.experts")),
                rotated,
            );
        }
    }
    rules
}

/// Builds the 4-layer on-disk Engram PLE configuration for Hy4-flash.
pub(crate) fn ple(ask: &Ask, weights: &Weights) -> Result<Option<PleConfig>> {
    let cfg = parse_config(ask.json, ask.sizes)?;
    let Some(eng) = &cfg.engram else {
        return Ok(None);
    };
    let plan = parse_engram_plan(eng)?;
    let Weights::Streamed(release) = weights else {
        return Err("Hy4 Engram lookup tables need the open release".into());
    };
    let mut tables = Vec::with_capacity(plan.tables.len());
    for t in plan.tables {
        let lut = release.i64s(&format!(
            "model.layers.{}.engram_layer.lookup_table",
            t.layer_idx
        ))?;
        let max_id = lut.iter().copied().max().unwrap_or(0);
        let path = ask
            .dir
            .join(format!("engram/exlr8-engram-L{:03}.bin", t.layer_idx));
        let expect = t.total_rows as u64 * plan.stride as u64;
        let got = std::fs::metadata(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();
        if got != expect {
            return Err(format!("{}: size {got} != expected {expect}", path.display()).into());
        }
        tables.push(PleTable {
            shards: vec![PleShard::new(path, 0, t.total_rows as u64)],
            format: PleRowFormat::Fp8RowScale {
                stride: plan.stride,
            },
            multipliers: pcg64_odd_multipliers(
                plan.seed + 10_007 * t.layer_id,
                plan.max_ngram,
                max_id + 1,
            ),
            offsets: t.offsets,
            vocab_sizes: t.vocab_sizes,
            token_map: Some(lut.into_iter().map(|v| v as i32).collect()),
            row_dim: None,
            cache_rows: None,
            trellis: None,
        });
    }
    Ok(Some(PleConfig {
        tables,
        pad_token: plan.pad_token,
        stop_at_eos: false,
        row_dim: plan.row_dim,
        cache_rows: PleConfig::DEFAULT_CACHE_ROWS,
    }))
}

/// Describes the Hy4-flash vision tower when present in the checkpoint.
pub(crate) fn vision(ask: &Ask) -> Result<Option<DecoderVision>> {
    const MAX_MERGED: u64 = 4_096;
    let (Some(vcfg), Some((vision_path, _))) = (
        parse_keys(ask.json, |k| VisionConfig::read(k, MAX_MERGED))?,
        vis(ask.dir, ask.manifest, ask.overrides)?,
    ) else {
        return Ok(None);
    };
    Ok(Some(DecoderVision {
        kind: "hy4",
        dir: ask.dir.to_path_buf(),
        vision_path,
        manifest: ask.manifest.map(str::to_string),
        json: ask.json.to_string(),
        pos_grid: vcfg.pos_grid() as usize,
        min_pixels: 4_096,
        max_pixels: 4_194_304,
        image_token: vcfg.image_token,
        max_merged: MAX_MERGED as usize,
        max_hw: None,
    }))
}

tessera_bundle_core::vision!("hy4", load_vision);

/// Loads Hy4-flash vision weights and `image_newline` on worker.
fn load_vision(vis: &DecoderVision) -> Result<LoadedVision> {
    let vcfg = parse_keys(&vis.json, |k| VisionConfig::read(k, vis.max_merged as u64))?
        .ok_or("missing vision_config in config.json")?;
    let mut rules = Vec::new();
    const TOP: &str = "patch_proj=embeddings.patch_embedding patch_bias=embeddings.patch_embedding.bias pos_embed=embeddings.position_embedding perceive.norm=perceive.norm perceive.fc1=perceive.proj.0 perceive.fc1_bias=perceive.proj.0.bias perceive.fc2=perceive.proj.2 perceive.fc2_bias=perceive.proj.2.bias";
    push_rules(&mut rules, "", "vit", TOP);
    const VIT: &str = "ln1=input_layernorm ln1_bias=input_layernorm.bias q=self_attn.q_proj q_bias=self_attn.q_proj.bias k=self_attn.k_proj k_bias=self_attn.k_proj.bias v=self_attn.v_proj v_bias=self_attn.v_proj.bias o=self_attn.o_proj o_bias=self_attn.o_proj.bias ln2=post_attention_layernorm ln2_bias=post_attention_layernorm.bias fc1=mlp.dense_h_to_4h fc1_bias=mlp.dense_h_to_4h.bias fc2=mlp.dense_4h_to_h fc2_bias=mlp.dense_4h_to_h.bias";
    for l in 0..vcfg.depth {
        push_rules(
            &mut rules,
            &format!("layers.{l}"),
            &format!("vit.layers.{l}"),
            VIT,
        );
    }
    let graph = vision_program::<Linear>(&vcfg);
    let (mut loaded, offer) = tessera_bundle_core::family::pull_vision(
        vis,
        &VISION_SIDECARS,
        VISION_PATCH,
        graph,
        vcfg.depth,
        &rules,
    )?;
    loaded.newline = offer.floats("vit.perceive.image_newline").ok();
    Ok(loaded)
}
