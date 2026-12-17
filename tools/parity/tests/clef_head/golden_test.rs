//! The Clef-2 head against torch logits of the reference module.

use serde_json::json;
use tessera_bundle::Overrides;
use tessera_bundle::family::clef_head::open;
use tessera_engine::{Model, Pick, Recipe, Settings, Tensor};

const CONFIG: &str = r#"{"hidden_size":16,"width":8,"heads":2,"feedforward":16,"layers":2,"routing_layers":1,"dropout":0.0}"#;
const H: usize = 16;
const W: usize = 8;
const FF: usize = 16;
const ROWS: usize = 12;
const VOCAB: usize = 20;
type Span = (usize, usize);
/// Each field's own span and its option spans.
const FIELDS: [(Span, &[Span]); 2] = [
    ((1, 3), &[(3, 5), (5, 6), (6, 8)]),
    ((8, 9), &[(9, 10), (10, 12)]),
];
const WANT: [f32; 5] = [0.238_859, -0.404_437, 0.177_103, -0.198_089, -0.278_949];

fn fnv(name: &str) -> u32 {
    let mut h = 2_166_136_261u32;
    for b in name.bytes() {
        h = (h ^ u32::from(b)).wrapping_mul(16_777_619);
    }
    h
}

/// The reference weight of each torch tensor name.
fn values(name: &str, len: usize) -> Vec<f32> {
    let gain = name.contains("norm") && name.ends_with("weight");
    let base = u64::from(fnv(name));
    let at = |i: usize| ((base + i as u64 * 7) % 23) as f64 - 11.0;
    let lift = f64::from(u8::from(gain));
    (0..len).map(|i| (at(i) * 0.02 + lift) as f32).collect()
}

/// F32 tensors in the safetensors layout, in insertion order.
#[derive(Default)]
struct Writer {
    header: serde_json::Map<String, serde_json::Value>,
    data: Vec<u8>,
}

impl Writer {
    fn put(&mut self, name: &str, shape: &[usize]) {
        let from = self.data.len();
        for v in values(name, shape.iter().product()) {
            self.data.extend(v.to_le_bytes());
        }
        let at = [from, self.data.len()];
        let entry = json!({"dtype": "F32", "shape": shape, "data_offsets": at});
        self.header.insert(name.into(), entry);
    }

    fn save(&self, path: &std::path::Path) {
        let text = serde_json::to_vec(&self.header).unwrap();
        let mut bytes = (text.len() as u64).to_le_bytes().to_vec();
        bytes.extend(text);
        bytes.extend(&self.data);
        std::fs::write(path, bytes).unwrap();
    }

    fn norm(&mut self, p: &str, width: usize) {
        self.put(&format!("{p}.weight"), &[width]);
        self.put(&format!("{p}.bias"), &[width]);
    }

    fn linear(&mut self, p: &str, [out, inp]: [usize; 2]) {
        self.put(&format!("{p}.weight"), &[out, inp]);
        self.put(&format!("{p}.bias"), &[out]);
    }

    fn attention(&mut self, p: &str) {
        self.put(&format!("{p}.in_proj_weight"), &[3 * W, W]);
        self.put(&format!("{p}.in_proj_bias"), &[3 * W]);
        self.linear(&format!("{p}.out_proj"), [W, W]);
    }
}

fn write(dir: &std::path::Path) {
    let mut w = Writer::default();
    w.norm("hidden_norm", H);
    for p in ["memory", "question", "option_question", "global"] {
        w.put(&format!("{p}_projection.weight"), &[W, H]);
    }
    w.put("option_context_projection.weight", &[W, H]);
    w.put("option_lexical_projection.weight", &[W, H]);
    w.put("type_embedding.weight", &[3, W]);
    for p in ["option_summary_norm", "field_norm", "option_norm"] {
        w.norm(p, W);
    }
    w.linear("residual_scorer.0", [W, 4 * W]);
    w.linear("residual_scorer.3", [1, W]);
    for p in ["prior_logit_scale", "joint_logit_scale", "residual_gate"] {
        w.put(p, &[]);
    }
    for n in ["query_norm", "memory_norm", "feedforward_norm"] {
        w.norm(&format!("evidence_layers.0.{n}"), W);
    }
    w.attention("evidence_layers.0.attention");
    w.linear("evidence_layers.0.feedforward.0", [FF, W]);
    w.linear("evidence_layers.0.feedforward.3", [W, FF]);
    for i in 0..2 {
        for n in ["norm1", "norm2", "norm3"] {
            w.norm(&format!("layers.{i}.{n}"), W);
        }
        w.attention(&format!("layers.{i}.self_attn"));
        w.attention(&format!("layers.{i}.multihead_attn"));
        w.linear(&format!("layers.{i}.linear1"), [FF, W]);
        w.linear(&format!("layers.{i}.linear2"), [W, FF]);
    }
    w.save(&dir.join("joint_head.safetensors"));
    std::fs::write(dir.join("joint_head_config.json"), CONFIG).unwrap();
}

/// The fourteen graph inputs of the reference record, optionally padded.
fn inputs(pad: Option<[usize; 4]>) -> Vec<Tensor> {
    let mut hidden: Vec<f32> = (0..ROWS * H)
        .map(|i| ((i * 5) % 17) as f32 * 0.1 - 0.8)
        .collect();
    let table: Vec<f32> = (0..VOCAB * H)
        .map(|i| ((i * 3) % 13) as f32 * 0.1 - 0.6)
        .collect();
    let mut span_ids: Vec<u32> = Vec::new();
    for (span, spans) in FIELDS {
        for r in span.0..span.1 {
            span_ids.push(r as u32);
        }
        for &(a, b) in spans {
            for r in a..b {
                span_ids.push(r as u32);
            }
        }
    }
    span_ids.sort_unstable();
    span_ids.dedup();
    let n_spans = span_ids.len();
    let (fields, options) = (
        FIELDS.len(),
        FIELDS.iter().map(|f| f.1.len()).sum::<usize>(),
    );
    let [rows_b, spans_b, fields_b, opts_b] = pad.unwrap_or([ROWS, n_spans, fields, options]);
    // Fill padded hidden rows with non-zero values to prove masking.
    hidden.resize(rows_b * H, 7.5);
    span_ids.resize(spans_b, 0);
    let (mut pool_f, mut pool_o, mut lexical) = (Vec::new(), Vec::new(), Vec::new());
    let (mut owner, mut kinds, mut member) = (Vec::new(), Vec::new(), Vec::new());
    let mean = |(a, b): (usize, usize)| -> Vec<f32> {
        let mut row = vec![0.0f32; spans_b];
        let w = 1.0 / (b - a) as f32;
        for r in a..b {
            let col = span_ids[..n_spans].binary_search(&(r as u32)).unwrap();
            row[col] = w;
        }
        row
    };
    for (field, (span, spans)) in FIELDS.iter().enumerate() {
        pool_f.extend(mean(*span));
        kinds.push([1u32, 0][field]);
        let mut row = vec![-1e30f32; opts_b];
        for &span in *spans {
            pool_o.extend(mean(span));
            owner.push(field as u32);
            let ids: Vec<usize> = (span.0..span.1).map(|i| (i * 7) % VOCAB).collect();
            for d in 0..H {
                let sum: f32 = ids.iter().map(|&t| table[t * H + d]).sum();
                lexical.push(sum / ids.len() as f32);
            }
            row[owner.len() - 1] = 0.0;
        }
        member.extend(row);
    }
    pool_f.resize(fields_b * spans_b, 0.0);
    pool_o.resize(opts_b * spans_b, 0.0);
    lexical.resize(opts_b * H, 0.0);
    owner.resize(opts_b, 0);
    kinds.resize(fields_b, 0);
    for _ in fields..fields_b {
        let mut row = vec![-1e30f32; opts_b];
        row[0] = 0.0;
        member.extend(row);
    }
    let last_row = (ROWS - 1) as u32;
    let last_field = (fields - 1) as u32;
    vec![
        Tensor::f32(vec![rows_b, H], hidden),
        Tensor::u32(vec![spans_b], span_ids),
        Tensor::u32(vec![1], vec![last_row]),
        Tensor::f32(vec![fields_b, spans_b], pool_f),
        Tensor::f32(vec![opts_b, spans_b], pool_o),
        Tensor::f32(vec![opts_b, H], lexical),
        Tensor::u32(vec![opts_b], owner),
        Tensor::u32(vec![fields_b], kinds),
        Tensor::f32(vec![fields_b, opts_b], member),
        Tensor::u32(vec![opts_b], vec![0; opts_b]),
        Tensor::u32(vec![opts_b], vec![last_row; opts_b]),
        Tensor::u32(vec![fields_b], vec![0; fields_b]),
        Tensor::u32(vec![fields_b], vec![last_row; fields_b]),
        Tensor::u32(vec![fields_b], vec![last_field; fields_b]),
    ]
}

#[test]
fn matches_torch() {
    let dir = tessera_testkit::Scratch::new("clef-head");
    write(&dir);
    let head = open(&dir, [32, 8, 16], &Overrides::default()).unwrap();
    let recipe = Recipe {
        pins: head.pins,
        ..Recipe::default()
    };
    let settings = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let mut model = Model::open(head.graph, &recipe, &settings).unwrap();
    for (at, w) in head.weights.iter().enumerate() {
        model.load_one(at as u32, w).unwrap();
    }
    for pad in [None, Some([32, 16, 8, 16])] {
        let out = model.run(&inputs(pad)).unwrap();
        let got = out[0].floats().unwrap();
        for (g, w) in got.iter().zip(WANT) {
            assert!((g - w).abs() < 1e-5, "pad={pad:?} {got:?} vs {WANT:?}");
        }
    }
}
