//! Checkpoint conventions and how a release shows each.

use serde_json::Value;

/// How a release shows a convention.
pub enum Detect {
    /// A test on `config.json`.
    Config(fn(&Value) -> bool),
    /// A tensor name segment that only this convention uses.
    Segment(&'static [&'static str]),
    /// Named in the architecture entry, with no detection.
    Declared,
}

/// The change a convention makes to stored values.
pub enum Effect {
    /// One tensor holds several graph weights, in this row order.
    Split(&'static [&'static str]),
    /// One tensor per expert, stacked on a new first axis.
    StackExperts,
    /// Per-layer row blocks of one tensor, for these fields.
    LayerRows(&'static [&'static str]),
    /// The head reads the embedding.
    TiedHead,
    /// Scale and offset tensors beside each quantized weight.
    QuantPairs,
    /// The stored value is a transform of the graph value.
    Value(&'static str),
    /// Rotary pairs are adjacent (`x0,x1`) and not split halves.
    AdjacentPairs,
}

pub struct Convention {
    pub name: &'static str,
    pub detect: Detect,
    pub effect: Effect,
}

/// Graph fields in the rows of `tensor`, in order.
pub struct Split {
    pub tensor: &'static [&'static str],
    pub fields: &'static [&'static str],
}

/// A missing key means tied, as in Hugging Face.
fn tied(c: &Value) -> bool {
    let key = "tie_word_embeddings";
    let inner = match c["text_config"].is_object() {
        true => &c["text_config"],
        false => c,
    };
    inner[key] != Value::Bool(false) && c[key] != Value::Bool(false)
}

fn quantized(c: &Value) -> bool {
    c["quantization_config"].is_object() || c["quantization"].is_object()
}

fn zero_centered(c: &Value) -> bool {
    let inner = [c, &c["text_config"]];
    let key = "layernorm_zero_centered_gamma";
    inner.iter().any(|c| c[key] == Value::Bool(true))
}

/// Gemma 3n and 4 store the plain scale.
fn gemma(c: &Value) -> bool {
    let kinds = ["gemma", "gemma2", "gemma3", "gemma3_text"];
    c["model_type"].as_str().is_some_and(|k| kinds.contains(&k))
}

pub static CONVENTIONS: &[Convention] = &[
    Convention {
        name: "fused qkv",
        detect: Detect::Segment(&[
            "in_proj_qkv",
            "qkv_proj",
            "query_key_value",
            "c_attn",
            "wqkv",
        ]),
        effect: Effect::Split(&["q", "k", "v"]),
    },
    Convention {
        name: "fused gate_up",
        detect: Detect::Segment(&["gate_up_proj"]),
        effect: Effect::Split(&["gate", "up"]),
    },
    Convention {
        name: "mamba in_proj",
        detect: Detect::Segment(&["in_proj"]),
        effect: Effect::Split(&["gate", "x", "b", "c", "dt"]),
    },
    Convention {
        name: "short conv",
        detect: Detect::Segment(&["conv1d"]),
        effect: Effect::Split(&["conv_q|conv_x", "conv_k|conv_b", "conv_v|conv_c"]),
    },
    Convention {
        name: "per-expert tensors",
        detect: Detect::Segment(&["experts"]),
        effect: Effect::StackExperts,
    },
    Convention {
        name: "per-layer rows",
        detect: Detect::Segment(&["per_layer_model_projection"]),
        effect: Effect::LayerRows(&["ple_in"]),
    },
    Convention {
        name: "tied head",
        detect: Detect::Config(tied),
        effect: Effect::TiedHead,
    },
    Convention {
        name: "quant pairs",
        detect: Detect::Config(quantized),
        effect: Effect::QuantPairs,
    },
    Convention {
        name: "log decay",
        detect: Detect::Segment(&["A_log"]),
        effect: Effect::Value("A = -exp(A_log)"),
    },
    Convention {
        name: "zero-centered norm",
        detect: Detect::Config(zero_centered),
        effect: Effect::Value("scale = 1 + w"),
    },
    Convention {
        name: "gemma norm +1",
        detect: Detect::Config(gemma),
        effect: Effect::Value("scale = 1 + w"),
    },
    Convention {
        name: "adjacent rope pairs",
        detect: Detect::Declared,
        effect: Effect::AdjacentPairs,
    },
];

/// Every split the registry knows.
pub fn splits() -> Vec<Split> {
    let mut out = Vec::new();
    for c in CONVENTIONS {
        if let (Detect::Segment(segs), Effect::Split(fields)) = (&c.detect, &c.effect) {
            out.push(Split {
                tensor: segs,
                fields,
            });
        }
    }
    out
}

/// The tensor segments that hold `field` as per-layer rows.
pub(crate) fn layer_rows(field: &str) -> Option<&'static [&'static str]> {
    for c in CONVENTIONS {
        if let (Detect::Segment(segs), Effect::LayerRows(fields)) = (&c.detect, &c.effect)
            && fields.contains(&field)
        {
            return Some(segs);
        }
    }
    None
}

/// The conventions a release shows, by name.
pub(crate) fn detected(config: &Value, names: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for c in CONVENTIONS {
        let hit = match &c.detect {
            Detect::Config(test) => test(config),
            Detect::Segment(segs) => {
                let mut any = false;
                for n in names {
                    if n.split('.').any(|s| segs.contains(&s)) {
                        any = true;
                        break;
                    }
                }
                any
            }
            Detect::Declared => false,
        };
        if hit {
            match &c.effect {
                Effect::Value(how) => out.push(format!("{}: {how}", c.name)),
                _ => out.push(c.name.to_string()),
            }
        }
    }
    out
}
