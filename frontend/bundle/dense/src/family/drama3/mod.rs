//! Fish Audio Drama-3 (`fish_omni`) directory loading and architecture registration.

tessera_automod::dir!("src/family/drama3", private);

pub use runner::{Drama3Meta, Drama3Runner};
pub use sample::FrameSampling;

use super::qwen4_exp::{FULL, LIN, SplitQkvOffer, find_host_embed_sized, prefix_of};
use std::collections::HashSet;
use std::error::Error;
use std::path::Path;
use tessera_bundle_core::Weights;
use tessera_bundle_core::arch::{
    Ask, Built, Spot, mlp_shared_layers, parse_keys, push_routed_mlp, push_rules, streamed,
};
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::parts::{Cut, from_opened};
use tessera_checkpoint::{Offer, Slice};
use tessera_engine::PleConfig;
use tessera_engine::drama3::{
    Config, program, program_rotated, stepper, stepper_host_embed, stepper_rotated,
};
use tessera_engine::qwen35::Mixing;
use tessera_engine::shared::{CodedExperts, PlainExperts};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Parses Drama-3 `config.json` with launch bounds `[seqs, context]`.
pub(crate) fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    parse_keys(json, |keys| Config::read(keys, seqs, context))
}

/// Opens a Drama-3 checkpoint offer with split GDN QKV/conv1d slices.
pub(crate) fn open_offer(dir: &Path, manifest: Option<&str>, c: &Config) -> Result<Box<dyn Offer>> {
    let keys = (c.linear.key_heads * c.linear.key_dim) as usize;
    let values = (c.linear.value_heads * c.linear.value_dim) as usize;
    Ok(SplitQkvOffer::wrap_sizes(
        tessera_bundle_core::offer(dir, manifest)?,
        keys,
        values,
    ))
}

fn host_embed(
    dir: &Path,
    manifest: Option<&str>,
    user: &[Rule],
    overrides: &tessera_bundle_core::Overrides,
    cfg: &Config,
) -> Result<Option<PleConfig>> {
    find_host_embed_sized(
        dir,
        manifest,
        user,
        overrides,
        (cfg.tied, cfg.stack.vocab, cfg.stack.hidden),
    )
}

/// Weight-mapping rules for Drama-3 backbone (`host_embed` omits `embed`).
pub(crate) fn rules_for(
    c: &Config,
    rotated: bool,
    lm: &str,
    mlp_shared: &HashSet<usize>,
    host_embed: bool,
) -> Vec<Rule> {
    let mut rules = Vec::new();
    if !host_embed {
        rules.push(("embed".into(), format!("{lm}.embed_tokens")));
    }
    rules.push(("norm".into(), format!("{lm}.norm")));
    if !c.tied {
        rules.push(("head".into(), "lm_head".into()));
    }
    for (i, &kind) in c.layers.iter().enumerate() {
        let (dst, src) = (format!("layers.{i}"), format!("{lm}.layers.{i}"));
        push_rules(
            &mut rules,
            &dst,
            &src,
            "ln1=input_layernorm ln2=post_attention_layernorm",
        );
        match kind {
            Mixing::Linear => push_rules(
                &mut rules,
                &format!("{dst}.linear"),
                &format!("{src}.linear_attn"),
                LIN,
            ),
            Mixing::Full => push_rules(
                &mut rules,
                &format!("{dst}.attn"),
                &format!("{src}.self_attn"),
                FULL,
            ),
        }
        let mp = format!("{dst}.moe");
        let tag = if mlp_shared.contains(&i) {
            "shared_experts"
        } else {
            "shared_expert"
        };
        rules.push((format!("{mp}.router"), format!("{src}.mlp.gate")));
        rules.push((
            format!("{mp}.shared.scale"),
            format!("{src}.mlp.shared_expert_gate"),
        ));
        push_routed_mlp(
            &mut rules,
            (&format!("{mp}.shared"), &format!("{src}.mlp.{tag}")),
            (&mp, "", &format!("{src}.mlp.experts")),
            rotated,
        );
    }
    rules
}

fn make_rules(slices: &[Slice], host: bool) -> impl Fn(&Config, bool) -> Vec<Rule> + use<> {
    let lm = prefix_of(slices);
    let shared = mlp_shared_layers(slices, lm);
    move |c, rot| rules_for(c, rot, lm, &shared, host)
}

fn build(ask: &Ask, is_step: bool) -> Result<Built> {
    let cfg = parse_config(ask.json, ask.sizes)?;
    let offer = open_offer(ask.dir, ask.manifest, &cfg)?;
    let hosted =
        is_step && host_embed(ask.dir, ask.manifest, ask.user, ask.overrides, &cfg)?.is_some();
    let make = make_rules(&offer.slices(), hosted);
    let traces: [fn(&Config) -> _; 4] = if hosted {
        [
            program::<PlainExperts>,
            stepper_host_embed::<PlainExperts>,
            program_rotated,
            stepper_host_embed::<CodedExperts>,
        ]
    } else {
        [
            program::<PlainExperts>,
            stepper::<PlainExperts>,
            program_rotated,
            stepper_rotated,
        ]
    };
    streamed(offer, ask, is_step, cfg, |c| &mut c.stack, make, traces)
}

tessera_bundle_core::arch!(
    "drama3",
    [
        Spot::Class("FishOmniModel"),
        Spot::Type("fish_omni"),
        Spot::Type("fish_omni_text"),
    ],
    step: |_, ask| build(ask, true),
    forward: |_, ask| build(ask, false),
    part: |_, cut: &Cut| {
        let cfg = parse_config(cut.json, cut.sized(256))?;
        let layers = cfg.stack.layers;
        let hosted = host_embed(&cut.dir, cut.manifest, &[], cut.overrides, &cfg)?.is_some();
        let make = make_rules(&open_offer(&cut.dir, cut.manifest, &cfg)?.slices(), hosted);
        let open_cfg = cfg.clone();
        let steppers: [fn(&Config) -> _; 2] = if hosted {
            [
                stepper_host_embed::<PlainExperts>,
                stepper_host_embed::<CodedExperts>,
            ]
        } else {
            [stepper::<PlainExperts>, stepper_rotated]
        };
        from_opened(cut, cfg, layers, make, steppers, move |d, m| {
            open_offer(d, m, &open_cfg)
        })
    },
    ple: |ask: &Ask, _: &Weights| {
        let cfg = parse_config(ask.json, ask.sizes)?;
        host_embed(ask.dir, ask.manifest, ask.user, ask.overrides, &cfg)
    },
);
