//! The JSON form of one speculative decoding case.

use serde::Deserialize;

/// A model and drafter pair, a speculator setup, and requests.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub name: String,
    pub model: Model,
    #[serde(default)]
    pub drafter: Draft,
    /// The target seed, then each drafter's: DFlash before MTP.
    pub seeds: Vec<u64>,
    /// Graphs whose last weight is zero.
    #[serde(default)]
    pub zeroed: Vec<Part>,
    #[serde(default = "two")]
    pub depths: Vec<usize>,
    pub modes: Vec<Mode>,
    #[serde(default)]
    pub host_only: bool,
    #[serde(default)]
    pub ranked: Option<Ranked>,
    /// Pages in the shared kept pool. None keeps rows apart.
    #[serde(default)]
    pub paged: Option<u64>,
    /// A kept layout name for the target.
    #[serde(default)]
    pub layout: Option<String>,
    #[serde(default)]
    pub side: Side,
    #[serde(default)]
    pub reuse: bool,
    /// Batch only: run each request alone, in order.
    #[serde(default)]
    pub in_turn: bool,
    pub asks: Vec<Ask>,
    #[serde(default)]
    pub want: Want,
}

fn two() -> Vec<usize> {
    vec![2]
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Family {
    #[default]
    Mla,
    Decoder,
    Kimi,
    Qwen4,
    Ling,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    #[serde(default)]
    pub family: Family,
    #[serde(default)]
    pub indexed: bool,
    #[serde(default)]
    pub ffn: Option<u64>,
    #[serde(default)]
    pub vocab: Option<u64>,
    #[serde(default)]
    pub seqs: Option<u64>,
    #[serde(default)]
    pub layers: Option<u64>,
    #[serde(default)]
    pub tied: Option<bool>,
    /// Tapped layers. None taps what the drafters read.
    #[serde(default)]
    pub taps: Option<Vec<u64>>,
    #[serde(default = "Rows::context")]
    pub context: Rows,
    #[serde(default)]
    pub masked: bool,
    /// Qwen4 only: the dense variant.
    #[serde(default)]
    pub dense: bool,
    /// Qwen4 only: embed through a host PLE table.
    #[serde(default)]
    pub ple: bool,
}

/// `pages` kept pages plus `rows`.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rows {
    #[serde(default)]
    pub pages: usize,
    #[serde(default)]
    pub rows: i64,
}

impl Rows {
    fn context() -> Self {
        Rows { pages: 0, rows: 24 }
    }

    pub fn of(self, page: usize) -> usize {
        usize::try_from(self.pages as i64 * page as i64 + self.rows).expect("rows below zero")
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    #[default]
    Mtp,
    Dflash,
    Dual,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Variant {
    #[default]
    Toy,
    Dflash2,
    Kfly,
    Dspark,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Draft {
    #[serde(default)]
    pub kind: Kind,
    /// MTP only: the head reads the target's logits.
    #[serde(default)]
    pub headless: bool,
    #[serde(default)]
    pub variant: Variant,
    /// DFlash slots. None takes the target's.
    #[serde(default)]
    pub seqs: Option<u64>,
    /// DFlash context. None takes the target's.
    #[serde(default)]
    pub context: Option<Rows>,
    #[serde(default)]
    pub window: Option<u64>,
    #[serde(default)]
    pub target_layers: Option<Vec<u64>>,
    #[serde(default)]
    pub causal: bool,
    /// DFlash graph without its own norm.
    #[serde(default)]
    pub unnormed: bool,
    /// Dual only: rounds before the selector may switch.
    #[serde(default)]
    pub dwell: Option<usize>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Part {
    Target,
    Dflash,
    Mtp,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Single,
    Batch,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Side {
    #[serde(default)]
    pub chunk: Option<Rows>,
    #[serde(default)]
    pub knobs: Vec<(String, String, usize)>,
    #[serde(default)]
    pub spec_len: Option<Len>,
    /// Batch MTP only: rows to keep free at admission.
    #[serde(default)]
    pub headroom: Option<usize>,
}

/// A fixed draft length, or adaptive up to a level.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Len {
    Fixed(usize),
    Adaptive(usize),
}

/// Two ranks over loopback links.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ranked {
    pub moe_tp: bool,
    /// The follower's setup. None copies the leader's.
    #[serde(default)]
    pub follower: Option<Side>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ask {
    pub prompt: Prompt,
    pub max_tokens: usize,
    /// Stop at the greedy answer's token at this index.
    #[serde(default)]
    pub stop_at: Option<usize>,
    /// Batch only: the sink refuses after this many tokens.
    #[serde(default)]
    pub cancel_after: Option<usize>,
    #[serde(default)]
    pub guide: Option<GuideName>,
    /// Batch only: steps to run before this request joins.
    #[serde(default)]
    pub after_steps: Option<usize>,
    /// The prompt follows the last ask's prompt and greedy answer.
    #[serde(default)]
    pub extends: bool,
    /// Seeded sampling, one request for each seed.
    #[serde(default)]
    pub sampling: Option<Sampled>,
}

/// Seeded sampling settings and the seeds to run.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sampled {
    pub temperature: f32,
    #[serde(default)]
    pub top_k: usize,
    #[serde(default = "whole")]
    pub top_p: f32,
    pub seeds: Vec<u64>,
}

fn whole() -> f32 {
    1.0
}

impl Sampled {
    /// The settings with the first seed.
    pub fn of(&self) -> tessera_engine::Sampling {
        tessera_engine::Sampling {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            seed: self.seeds.first().copied(),
            ..tessera_engine::Sampling::default()
        }
    }
}

impl Case {
    /// The case with one ask for each sampled seed.
    pub fn expanded(&self) -> Case {
        let one = |ask: &Ask| -> Vec<Ask> {
            let Some(s) = &ask.sampling else {
                return vec![ask.clone()];
            };
            let each = |&seed: &u64| Ask {
                sampling: Some(Sampled {
                    seeds: vec![seed],
                    ..s.clone()
                }),
                ..ask.clone()
            };
            s.seeds.iter().map(each).collect()
        };
        Case {
            asks: self.asks.iter().flat_map(one).collect(),
            ..self.clone()
        }
    }

    /// Whether some ask samples.
    pub fn sampled(&self) -> bool {
        self.asks.iter().any(|a| a.sampling.is_some())
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum Prompt {
    Ids(Vec<u32>),
    Ramp(Ramp),
}

/// Ids `(i * mul + add) % modulo + base` over `len` rows.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ramp {
    pub len: Rows,
    pub mul: u32,
    pub add: u32,
    #[serde(default = "sixteen")]
    pub modulo: u32,
    #[serde(default)]
    pub base: u32,
    /// Change the last id by one.
    #[serde(default)]
    pub bump: bool,
    /// Ids to append.
    #[serde(default)]
    pub then: Vec<u32>,
}

fn sixteen() -> u32 {
    16
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuideName {
    Thirds,
    Unforked,
    Penalties,
    LightPenalties,
    Stacked,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Used {
    Dflash,
    Mtp,
    Switches,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Want {
    /// Drafts were accepted and saved target steps.
    #[serde(default)]
    pub accepted: bool,
    /// Whether some answer reused kept rows.
    #[serde(default)]
    pub kept: Option<bool>,
    /// Kept rows for each answer.
    #[serde(default)]
    pub kept_counts: Option<Vec<usize>>,
    /// Every greedy answer differs from the first.
    #[serde(default)]
    pub distinct: bool,
    /// Single only: drafters and switches the answers used.
    #[serde(default)]
    pub used: Vec<Used>,
    /// Single MTP only: the drafter reused cached plans.
    #[serde(default)]
    pub plan_hits: bool,
    #[serde(default)]
    pub kernels: Vec<String>,
    /// Drafter weights that each rank holds a share of.
    #[serde(default)]
    pub sharded: Vec<String>,
    /// Drafter weights that each rank holds whole.
    #[serde(default)]
    pub whole: Vec<String>,
    /// A control: some answer differs from plain decode.
    #[serde(default)]
    pub differs: bool,
}
