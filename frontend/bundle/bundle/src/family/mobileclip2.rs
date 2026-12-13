//! MobileCLIP2-B loader (TorchScript `.ts` and OpenCLIP safetensors) and runner.

use std::cell::RefCell;
use std::collections::HashMap;
use std::error::Error;
use std::path::{Path, PathBuf};
use tessera_checkpoint::{File, Offer, Torch};
use tessera_engine::mobileclip2::{
    Config, EOT, FFN, HIDDEN, LAYERS, MAX_CONTEXT, RepRta, SOT, l2_norm, program,
};
use tessera_engine::{Graph, Model, PathSeg, Recipe, Settings, Tensor, Weight, bind};
use tessera_tokenize::hf::Hf;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const WIDTH: usize = HIDDEN as usize;
const MLP_DIM: usize = FFN as usize;
const NUM_LAYERS: usize = LAYERS as usize;
const MAX_CTX: usize = MAX_CONTEXT as usize;

/// Transposes a row-major `[rows, cols]` matrix to `[cols, rows]`.
fn transpose(src: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
    let want = rows * cols;
    if src.len() != want {
        return Err(format!("transpose expected {want} floats, got {}", src.len()).into());
    }
    let mut dst = vec![0.0f32; want];
    for r in 0..rows {
        let base = r * cols;
        for c in 0..cols {
            dst[c * rows + r] = src[base + c];
        }
    }
    Ok(dst)
}

/// Constant indices for one `mobileclip2_b.ts` transformer layer.
fn ts_indices(layer: usize) -> [usize; 12] {
    if layer == 0 {
        [2, 3, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15]
    } else {
        let b = 16 + (layer - 1) * 12;
        std::array::from_fn(|i| b + i)
    }
}

/// Inserts split Q, K, V matrices and biases.
fn insert_qkv(
    map: &mut HashMap<String, Vec<f32>>,
    layer: usize,
    w: Vec<f32>,
    b: Vec<f32>,
) -> Result<()> {
    let mat = WIDTH * WIDTH;
    if w.len() != 3 * mat || b.len() != 3 * WIDTH {
        return Err(format!("layer {layer} QKV shape mismatch").into());
    }
    for (idx, side) in ["q", "k", "v"].iter().enumerate() {
        let ws = w[idx * mat..(idx + 1) * mat].to_vec();
        let bs = b[idx * WIDTH..(idx + 1) * WIDTH].to_vec();
        map.insert(format!("layers.{layer}.{side}.weight"), ws);
        map.insert(format!("layers.{layer}.{side}.bias"), bs);
    }
    Ok(())
}

/// Reads and transposes all 149 tensors from `mobileclip2_b.ts`.
fn load_ts(path: &Path) -> Result<HashMap<String, Vec<f32>>> {
    let torch = Torch::open(path)?;
    let get = |i: usize| torch.floats(&format!("constants.{i}"));
    let mut map = HashMap::with_capacity(173);
    map.insert("embed".into(), get(0)?);
    map.insert("pos".into(), get(1)?);
    for l in 0..NUM_LAYERS {
        let [
            ln1_w,
            ln1_b,
            qkv_w,
            qkv_b,
            o_w,
            o_b,
            ln2_w,
            ln2_b,
            fc1_w,
            fc1_b,
            fc2_w,
            fc2_b,
        ] = ts_indices(l);
        map.insert(format!("layers.{l}.ln1.weight"), get(ln1_w)?);
        map.insert(format!("layers.{l}.ln1.bias"), get(ln1_b)?);
        let qkv = transpose(&get(qkv_w)?, WIDTH, 3 * WIDTH)?;
        insert_qkv(&mut map, l, qkv, get(qkv_b)?)?;
        map.insert(
            format!("layers.{l}.o.weight"),
            transpose(&get(o_w)?, WIDTH, WIDTH)?,
        );
        map.insert(format!("layers.{l}.o.bias"), get(o_b)?);
        map.insert(format!("layers.{l}.ln2.weight"), get(ln2_w)?);
        map.insert(format!("layers.{l}.ln2.bias"), get(ln2_b)?);
        map.insert(
            format!("layers.{l}.fc1.weight"),
            transpose(&get(fc1_w)?, WIDTH, MLP_DIM)?,
        );
        map.insert(format!("layers.{l}.fc1.bias"), get(fc1_b)?);
        map.insert(
            format!("layers.{l}.fc2.weight"),
            transpose(&get(fc2_w)?, MLP_DIM, WIDTH)?,
        );
        map.insert(format!("layers.{l}.fc2.bias"), get(fc2_b)?);
    }
    map.insert("norm.weight".into(), get(148)?);
    map.insert("norm.bias".into(), get(149)?);
    map.insert("proj".into(), transpose(&get(150)?, WIDTH, WIDTH)?);
    Ok(map)
}

/// Reads OpenCLIP `text.*` tensors from a safetensors checkpoint.
fn load_safe(path: &Path) -> Result<HashMap<String, Vec<f32>>> {
    let file = File::open(path)?;
    let prefix = if file.shape("text.token_embedding.weight").is_some() {
        "text."
    } else {
        ""
    };
    let get = |k: &str| file.floats(&format!("{prefix}{k}"));
    let mut map = HashMap::with_capacity(173);
    map.insert("embed".into(), get("token_embedding.weight")?);
    map.insert("pos".into(), get("positional_embedding")?);
    for l in 0..NUM_LAYERS {
        let lp = format!("transformer.resblocks.{l}");
        map.insert(
            format!("layers.{l}.ln1.weight"),
            get(&format!("{lp}.ln_1.weight"))?,
        );
        map.insert(
            format!("layers.{l}.ln1.bias"),
            get(&format!("{lp}.ln_1.bias"))?,
        );
        let qkv_w = get(&format!("{lp}.attn.in_proj_weight"))?;
        let qkv_b = get(&format!("{lp}.attn.in_proj_bias"))?;
        insert_qkv(&mut map, l, qkv_w, qkv_b)?;
        map.insert(
            format!("layers.{l}.o.weight"),
            get(&format!("{lp}.attn.out_proj.weight"))?,
        );
        map.insert(
            format!("layers.{l}.o.bias"),
            get(&format!("{lp}.attn.out_proj.bias"))?,
        );
        map.insert(
            format!("layers.{l}.ln2.weight"),
            get(&format!("{lp}.ln_2.weight"))?,
        );
        map.insert(
            format!("layers.{l}.ln2.bias"),
            get(&format!("{lp}.ln_2.bias"))?,
        );
        map.insert(
            format!("layers.{l}.fc1.weight"),
            get(&format!("{lp}.mlp.c_fc.weight"))?,
        );
        map.insert(
            format!("layers.{l}.fc1.bias"),
            get(&format!("{lp}.mlp.c_fc.bias"))?,
        );
        map.insert(
            format!("layers.{l}.fc2.weight"),
            get(&format!("{lp}.mlp.c_proj.weight"))?,
        );
        map.insert(
            format!("layers.{l}.fc2.bias"),
            get(&format!("{lp}.mlp.c_proj.bias"))?,
        );
    }
    map.insert("norm.weight".into(), get("ln_final.weight")?);
    map.insert("norm.bias".into(), get("ln_final.bias")?);
    let proj = transpose(&get("text_projection")?, WIDTH, WIDTH)?;
    map.insert("proj".into(), proj);
    Ok(map)
}

/// Locates the MobileCLIP2 weight file inside a file or directory.
fn resolve_source(path: &Path) -> Result<(PathBuf, bool)> {
    if path.is_file() {
        let safe = path.extension().is_some_and(|e| e == "safetensors");
        return Ok((path.to_path_buf(), safe));
    }
    for name in ["model.safetensors", "open_clip_model.safetensors"] {
        let p = path.join(name);
        if p.is_file() {
            return Ok((p, true));
        }
    }
    let ts = path.join("mobileclip2_b.ts");
    if ts.is_file() {
        return Ok((ts, false));
    }
    let mut found: Vec<PathBuf> = std::fs::read_dir(path)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "ts"))
        .collect();
    found.sort();
    if let Some(p) = found.into_iter().next() {
        return Ok((p, false));
    }
    Err(format!("no MobileCLIP2 weights in {}", path.display()).into())
}

/// Binds loaded weight vectors to `graph` in declaration order.
fn bind_weights(graph: &Graph, map: HashMap<String, Vec<f32>>) -> Result<Vec<Weight>> {
    let map = RefCell::new(map);
    let raw = bind(graph, |p: &[PathSeg]| {
        let name = PathSeg::dotted(p);
        let data = map.borrow_mut().remove(&name)?;
        Some(Tensor::f32(vec![data.len()], data))
    })?;
    Ok(raw.into_iter().map(Weight::Floats).collect())
}

/// MobileCLIP2-B text encoder and optional CLIP BPE tokenizer.
pub struct MobileClip2 {
    model: Model,
    tokenizer: Option<Hf>,
    max_seqs: usize,
}

impl MobileClip2 {
    /// Loads `RepRta` linear weights under `prefix` from `offer`.
    pub fn load_reprta(offer: &dyn Offer, prefix: &str) -> Result<RepRta> {
        let w12_w = offer.floats(&format!("{prefix}.w12.weight"))?;
        let w12_b = offer.floats(&format!("{prefix}.w12.bias"))?;
        let w3_w = offer.floats(&format!("{prefix}.w3.weight"))?;
        let w3_b = offer.floats(&format!("{prefix}.w3.bias"))?;
        let dim = w3_b.len();
        let hidden = w12_b.len() / 2;
        Ok(RepRta::new(dim, hidden, w12_w, w12_b, w3_w, w3_b)?)
    }

    /// Opens MobileCLIP2-B from a `.ts`, safetensors file, or directory.
    pub fn open(path: &Path, tokenizer: Option<&Path>, settings: &Settings) -> Result<Self> {
        let (source, is_safe) = resolve_source(path)?;
        let map = if is_safe {
            load_safe(&source)?
        } else {
            load_ts(&source)?
        };
        let cfg = Config::release();
        let max_seqs = cfg.stack.max_seqs as usize;
        let graph = program(&cfg);
        let weights = bind_weights(&graph, map)?;
        let mut model = Model::open(graph, &Recipe::default(), settings)?;
        model.load(&weights)?;
        let tok_path = tokenizer.map(Path::to_path_buf).or_else(|| {
            let dir = if path.is_dir() { path } else { path.parent()? };
            ["tokenizer.json", "mobileclip2_tokenizer.json"]
                .into_iter()
                .map(|n| dir.join(n))
                .find(|p| p.is_file())
        });
        let tok = tok_path.as_deref().map(Hf::open).transpose()?;
        Ok(Self {
            model,
            tokenizer: tok,
            max_seqs,
        })
    }

    /// Tokenizes one prompt to CLIP IDs `[SOT, ..., EOT]` (max 77).
    pub fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        let tok = self
            .tokenizer
            .as_ref()
            .ok_or("MobileCLIP2 tokenizer.json not loaded")?;
        let mut ids = tok.encode_special(text)?;
        if ids.first().copied() != Some(SOT) {
            ids.insert(0, SOT);
        }
        if ids.last().copied() != Some(EOT) {
            ids.push(EOT);
        }
        if ids.len() > MAX_CTX {
            ids.truncate(MAX_CTX);
            ids[MAX_CTX - 1] = EOT;
        }
        Ok(ids)
    }

    /// Encodes text prompts into unit-norm 512-dim embeddings.
    pub fn encode(&mut self, texts: &[&str]) -> Result<Vec<Vec<f32>>> {
        let rows: Vec<Vec<u32>> = texts
            .iter()
            .map(|t| self.tokenize(t))
            .collect::<Result<_>>()?;
        self.encode_tokens(&rows)
    }

    /// Encodes tokenized CLIP sequences using causal short-context `T`.
    pub fn encode_tokens(&mut self, rows: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(rows.len());
        for chunk in rows.chunks(self.max_seqs) {
            out.extend(self.encode_batch(chunk)?);
        }
        Ok(out)
    }

    fn encode_batch(&mut self, rows: &[Vec<u32>]) -> Result<Vec<Vec<f32>>> {
        let batch = rows.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        let mut eos = Vec::with_capacity(batch);
        let mut t_len = 1usize;
        for row in rows {
            let (mut best_i, mut best_v) = (0usize, 0u32);
            for (i, &v) in row.iter().take(MAX_CTX).enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            eos.push(best_i);
            t_len = t_len.max(best_i + 1);
        }
        let mut toks = vec![0u32; batch * t_len];
        let mut pos = vec![0u32; batch * t_len];
        for (b, row) in rows.iter().enumerate() {
            let n = row.len().min(t_len);
            toks[b * t_len..b * t_len + n].copy_from_slice(&row[..n]);
            for t in 0..t_len {
                pos[b * t_len + t] = t as u32;
            }
        }
        let inputs = [
            Tensor::u32(vec![batch, t_len], toks),
            Tensor::u32(vec![batch, t_len], pos),
        ];
        let states = self.model.run(&inputs)?[0].floats()?.to_vec();
        let mut out = Vec::with_capacity(batch);
        for (b, &idx) in eos.iter().enumerate() {
            let start = (b * t_len + idx) * WIDTH;
            let mut vec = states[start..start + WIDTH].to_vec();
            l2_norm(&mut vec);
            out.push(vec);
        }
        Ok(out)
    }
}
