//! Helpers that the tests of the bundle crates share.

use crate::names::{Claim, Rule};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::path::Path;
use tessera_checkpoint::{Error, Offer, Slice, Stored};
use tessera_engine::{Graph, PathSeg, Pins, Shape};

/// Each field's Hugging Face and GGUF spellings.
const SPELLINGS: [(&str, &str, &str); 14] = [
    ("embed", "model.embed_tokens", "token_embd"),
    ("head", "lm_head", "output"),
    ("norm", "model.norm", "output_norm"),
    ("ln1", "input_layernorm", "attn_norm"),
    ("ln2", "post_attention_layernorm", "ffn_norm"),
    ("q", "self_attn.q_proj", "attn_q"),
    ("k", "self_attn.k_proj", "attn_k"),
    ("v", "self_attn.v_proj", "attn_v"),
    ("o", "self_attn.o_proj", "attn_output"),
    ("q_norm", "self_attn.q_norm", "attn_q_norm"),
    ("k_norm", "self_attn.k_norm", "attn_k_norm"),
    ("gate", "mlp.gate_proj", "ffn_gate"),
    ("up", "mlp.up_proj", "ffn_up"),
    ("down", "mlp.down_proj", "ffn_down"),
];

/// A weight path's name, Hugging Face's or GGUF's.
pub fn tensor_name(path: &[PathSeg], gguf: bool) -> Option<String> {
    use PathSeg::{Field, Index};
    let (field, layer) = match path {
        [Field(f)] => (f, None),
        [Field(layers), Index(i), .., Field(f)] if layers == "layers" => (f, Some(i)),
        _ => return None,
    };
    let (_, hf, ggml) = SPELLINGS.iter().find(|(name, ..)| name == field)?;
    let (name, blocks) = match gguf {
        true => (ggml, "blk"),
        false => (hf, "model.layers"),
    };
    Some(match layer {
        Some(i) => format!("{blocks}.{i}.{name}.weight"),
        None => format!("{name}.weight"),
    })
}

/// Every weight in one spelling, sized to fit.
pub fn offered(g: &Graph, gguf: bool) -> Vec<Slice> {
    let mut out = Vec::new();
    for w in &g.weights {
        let name = tensor_name(&w.path, gguf).unwrap();
        out.push(slice(name, shape_of(g, &w.ty.shape), Stored::F32));
    }
    out
}

pub fn slice(name: impl Into<String>, shape: impl Into<Vec<usize>>, stored: Stored) -> Slice {
    Slice {
        name: name.into(),
        shape: shape.into(),
        stored,
    }
}

/// `shape` with the sizes `g` fixes.
pub fn shape_of(g: &Graph, shape: &Shape) -> Vec<usize> {
    let axis = |e: &tessera_engine::DimExpr| e.value(&g.dims, &|_| None).unwrap() as usize;
    shape.0.iter().map(axis).collect()
}

/// `stem` as a tensor name: bare, or with `.weight`.
pub fn stem_name(stem: &str, bare: bool) -> String {
    match bare {
        true => stem.to_owned(),
        false => format!("{stem}.weight"),
    }
}

/// Each weight's slice by `rules`. `{}` stems split per expert.
pub fn rule_slices(
    g: &Graph,
    rules: &[Rule],
    stored: Stored,
    bare: impl Fn(&str) -> bool,
) -> Vec<Slice> {
    let mut out = Vec::new();
    for w in &g.weights {
        let path = PathSeg::dotted(&w.path);
        let hit = rules.iter().find(|(p, _)| *p == path);
        let (_, stem) = hit.unwrap_or_else(|| panic!("no rule for {path}"));
        let shape = shape_of(g, &w.ty.shape);
        if stem.contains("{}") {
            for e in 0..shape[0] {
                let name = stem_name(&stem.replace("{}", &e.to_string()), false);
                out.push(slice(name, &shape[1..], stored));
            }
            continue;
        }
        out.push(slice(stem_name(stem, bare(stem)), shape, stored));
    }
    out
}

/// Claims for `attach_mixed`, one per parts list.
pub fn claims(name: &str, paths: &[&[&str]]) -> Vec<Claim> {
    let one = |p: &&[&str]| Claim {
        name: name.into(),
        rows: None,
        parts: p.iter().map(|s| s.to_string()).collect(),
    };
    paths.iter().map(one).collect()
}

/// The pinned form's name for the weight at `dot`.
pub fn pin_form(g: &Graph, pins: &Pins, dot: &str) -> Option<&'static str> {
    let w = g.weights.iter().find(|w| PathSeg::dotted(&w.path) == dot)?;
    Some(pins.form(&w.path).name())
}

/// Slices with f32 values, packed as little-endian f32.
pub struct FloatOffer {
    pub slices: Vec<Slice>,
    pub floats: HashMap<String, Vec<f32>>,
}

impl Offer for FloatOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        let vals = self.floats.get(name).cloned();
        vals.ok_or_else(|| Error::Missing(name.into()))
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        let vals = self.floats(name)?;
        Ok(vals.into_iter().flat_map(f32::to_le_bytes).collect())
    }
}

/// An `Offer` with fixed slices and input scales.
pub struct ScaledOffer {
    pub slices: Vec<Slice>,
    pub scales: HashMap<String, f32>,
}

impl ScaledOffer {
    /// Slices with scales by name.
    pub fn named(slices: Vec<Slice>, scales: &[(&str, f32)]) -> Self {
        Self {
            slices,
            scales: scales.iter().map(|(n, v)| ((*n).into(), *v)).collect(),
        }
    }
}

impl Offer for ScaledOffer {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn input_scale(&self, name: &str) -> Option<f32> {
        self.scales.get(name).copied()
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        Err(Error::Missing(name.into()))
    }
    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        Err(Error::Missing(name.into()))
    }
}

/// A safetensors file. Tensors keep the order they join in.
#[derive(Default)]
pub struct St {
    header: Map<String, Value>,
    data: Vec<u8>,
}

impl St {
    /// Call this before any tensor joins.
    pub fn meta(&mut self, meta: Value) -> &mut Self {
        self.header.insert("__metadata__".into(), meta);
        self
    }

    pub fn raw(&mut self, name: &str, dtype: &str, shape: &[usize], raw: &[u8]) -> &mut Self {
        let from = self.data.len();
        self.data.extend_from_slice(raw);
        let entry =
            json!({"dtype": dtype, "shape": shape, "data_offsets": [from, self.data.len()]});
        self.header.insert(name.into(), entry);
        self
    }

    pub fn f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) -> &mut Self {
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.raw(name, "F32", shape, &raw)
    }

    pub fn zeros(&mut self, name: &str, dtype: &str, shape: &[usize]) -> &mut Self {
        let width = match dtype {
            "F32" => 4,
            "F16" | "BF16" => 2,
            "I8" | "U8" | "F8_E4M3" => 1,
            _ => panic!("no width for {dtype}"),
        };
        let raw = vec![0u8; width * shape.iter().product::<usize>()];
        self.raw(name, dtype, shape, &raw)
    }

    pub fn write(&self, path: &Path) {
        let text = serde_json::to_vec(&self.header).unwrap();
        let mut bytes = (text.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&text);
        bytes.extend_from_slice(&self.data);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }
}

/// `slices` as f32 safetensors. Each slice's values are its index.
pub fn written(dir: &Path, slices: &[Slice]) {
    let mut st = St::default();
    for (at, s) in slices.iter().enumerate() {
        st.f32(&s.name, &s.shape, &vec![at as f32; s.elements()]);
    }
    st.write(&dir.join("model.safetensors"));
}
