//! YOLO26 checkpoint loader with BatchNorm folding.

use super::mobileclip2::MobileClip2;
use std::collections::{BTreeMap, HashMap};
use std::error::Error;
use std::path::{Path, PathBuf};
use tessera_bundle_core::arch::{Arch, Spot, parse_keys};
use tessera_bundle_core::parts::{Cut, Part};
use tessera_checkpoint::{File, Offer, Torch};
use tessera_engine::form::{BF16_FORM, F16_FORM, F32_FORM, FP8_FORM, Load, named};
use tessera_engine::mobileclip2::RepRta;
use tessera_engine::yolo26::{
    Config, MAX_CLASSES, PoseConfig, Scale, YoloeConfig, program, program_pose, program_yoloe,
};
use tessera_engine::{Graph, Op, PathSeg, Pins, Tensor, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Default Ultralytics BatchNorm2d epsilon.
const DEFAULT_BN_EPS: f64 = 1e-3;

/// Pre-folded YOLOE contrastive head for one pyramid level.
#[derive(Clone, Debug)]
pub struct YoloeLevel {
    pub embed_dim: usize,
    pub c3: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub scale: f64,
    pub head_bias: f64,
}

/// Pre-folded YOLOE-26 prompt projection state across pyramid levels.
#[derive(Clone, Debug)]
pub struct YoloeHeadData {
    pub c3: usize,
    pub levels: [YoloeLevel; 3],
    pub reprta: Option<RepRta>,
}

impl YoloeHeadData {
    /// Fuses L2-normalized prompt embeddings into per-level `(w_cls, b_cls)` tensors.
    pub fn fuse_prompts(&self, tpe: &[Vec<f32>]) -> Result<[(Vec<f32>, Vec<f32>); 3]> {
        let nc = tpe.len();
        if nc == 0 {
            return Err("YOLOE requires at least one class prompt".into());
        }
        let dim = self.levels[0].embed_dim;
        for (i, v) in tpe.iter().enumerate() {
            if v.len() != dim {
                return Err(format!("prompt {i} dim {}, expected {dim}", v.len()).into());
            }
        }
        let mut out: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(3);
        for lv in &self.levels {
            let mut w_cls = vec![0.0f32; nc * lv.c3];
            let mut b_cls = vec![0.0f32; nc];
            let mut acc = vec![0.0f64; lv.c3];
            for (c, emb) in tpe.iter().enumerate() {
                acc.fill(0.0);
                let mut b_sum = lv.head_bias;
                for (j, &e) in emb.iter().enumerate() {
                    let alpha = f64::from(e) * lv.scale;
                    b_sum += alpha * f64::from(lv.bias[j]);
                    let w_row = &lv.weight[j * lv.c3..(j + 1) * lv.c3];
                    for (dst, &w) in acc.iter_mut().zip(w_row) {
                        *dst += alpha * f64::from(w);
                    }
                }
                let out_row = &mut w_cls[c * lv.c3..(c + 1) * lv.c3];
                for (dst, &v) in out_row.iter_mut().zip(&acc) {
                    *dst = v as f32;
                }
                b_cls[c] = b_sum as f32;
            }
            out.push((w_cls, b_cls));
        }
        Ok(out.try_into().expect("three pyramid levels"))
    }
}

/// Variant-specific metadata for a loaded YOLO26 model.
#[derive(Clone, Copy, Debug)]
pub enum Yolo26Variant<Y = Box<YoloeHeadData>> {
    Detect,
    Pose { kpts: usize, kpt_dim: usize },
    Yoloe(Y),
}

/// Loaded YOLO26 graph, folded weights, storage pins, and metadata.
pub struct LoadedYolo26 {
    pub config: Config,
    pub variant: Yolo26Variant,
    pub graph: Graph,
    pub weights: Vec<Weight>,
    pub pins: Pins,
    pub labels: Vec<String>,
}

/// Checkpoint source unifying PyTorch `.pt` archives and safetensors offers.
struct Source {
    offer: Box<dyn Offer>,
    shapes: HashMap<String, Vec<usize>>,
    bn_eps: HashMap<String, f64>,
    yaml_scale: Option<Scale>,
    labels: BTreeMap<usize, String>,
    cfg_json: Option<serde_json::Value>,
}

impl Source {
    fn open(path: &Path) -> Result<Self> {
        let mut cfg_json = read_config(path);
        if path.is_file() {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            if matches!(ext, "pt" | "pth" | "bin") {
                return Self::from_torch(Torch::open(path)?, cfg_json);
            }
            if ext == "safetensors" {
                let file = File::open(path)?;
                return Ok(Self::from_offer(Box::new(file), cfg_json));
            }
            return Err(format!("unsupported YOLO26 weight file: {}", path.display()).into());
        }
        if !path.is_dir() {
            return Err(format!("YOLO26 model path not found: {}", path.display()).into());
        }
        if cfg_json.is_none() {
            cfg_json = read_config(&path.join("config.json"));
        }
        let has_st = std::fs::read_dir(path)?
            .flatten()
            .any(|e| e.path().extension().and_then(|x| x.to_str()) == Some("safetensors"));
        if has_st {
            let offer = tessera_bundle_core::offer(path, None)?;
            return Ok(Self::from_offer(offer, cfg_json));
        }
        let pt = single_pt(path)?;
        Self::from_torch(Torch::open(&pt)?, cfg_json)
    }

    fn from_torch(torch: Torch, cfg_json: Option<serde_json::Value>) -> Result<Self> {
        let shapes: HashMap<String, Vec<usize>> = torch
            .slices()
            .into_iter()
            .map(|s| (s.name, s.shape))
            .collect();
        let mut bn_eps = HashMap::new();
        for name in shapes.keys() {
            if let Some(prefix) = name.strip_suffix(".bn.weight")
                && let Some(eps) = torch.scalar(&format!("{prefix}.bn.eps"))
            {
                bn_eps.insert(prefix.to_string(), eps);
            } else if let Some(prefix) = name.strip_suffix(".norm.weight")
                && let Some(eps) = torch.scalar(&format!("{prefix}.norm.eps"))
            {
                bn_eps.insert(format!("{prefix}.norm"), eps);
            }
        }
        let yaml_scale = torch.string("yaml.scale").and_then(Scale::parse);
        let labels = torch.labels().clone();
        Ok(Self {
            offer: Box::new(torch),
            shapes,
            bn_eps,
            yaml_scale,
            labels,
            cfg_json,
        })
    }

    fn from_offer(offer: Box<dyn Offer>, cfg_json: Option<serde_json::Value>) -> Self {
        let shapes = offer
            .slices()
            .into_iter()
            .map(|s| (s.name, s.shape))
            .collect();
        let mut labels = BTreeMap::new();
        if let Some(json) = &cfg_json {
            parse_json_labels(json, &mut labels);
        }
        Self {
            offer,
            shapes,
            bn_eps: HashMap::new(),
            yaml_scale: None,
            labels,
            cfg_json,
        }
    }

    fn has(&self, name: &str) -> bool {
        self.shapes.contains_key(name)
    }

    fn shape(&self, name: &str) -> Option<&[usize]> {
        self.shapes.get(name).map(Vec::as_slice)
    }

    fn eps(&self, prefix: &str) -> f64 {
        self.bn_eps
            .get(prefix)
            .copied()
            .or_else(|| {
                self.cfg_json
                    .as_ref()
                    .and_then(|v| v.get("bn_eps"))
                    .and_then(serde_json::Value::as_f64)
            })
            .unwrap_or(DEFAULT_BN_EPS)
    }

    fn is_yoloe(&self) -> bool {
        self.has("model.23.one2one_cv4.0.logit_scale") || self.has("model.23.cv4.0.logit_scale")
    }

    fn is_pose(&self) -> bool {
        !self.is_yoloe()
            && (self.has("model.23.one2one_cv4_kpts.0.weight")
                || self.has("model.23.cv4_kpts.0.weight"))
    }

    fn infer_config(&self, img_h: u64, img_w: u64, max_seqs: u64) -> Result<Config> {
        let scale = self
            .yaml_scale
            .or_else(|| {
                self.cfg_json
                    .as_ref()
                    .and_then(|v| v.get("scale"))
                    .and_then(serde_json::Value::as_str)
                    .and_then(Scale::parse)
            })
            .or_else(|| self.infer_scale())
            .ok_or("cannot infer YOLO26 scale from checkpoint")?;

        let end2end = self
            .cfg_json
            .as_ref()
            .and_then(|v| v.get("end2end"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or_else(|| self.has("model.23.one2one_cv2.0.0.conv.weight"));

        let cls_key = if end2end {
            "model.23.one2one_cv3.0.2.weight"
        } else {
            "model.23.cv3.0.2.weight"
        };
        let nc = if self.is_yoloe() {
            let fallback = if self.labels.is_empty() {
                80
            } else {
                self.labels.len() as u64
            };
            self.cfg_json
                .as_ref()
                .and_then(|v| v.get("nc"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(fallback)
        } else {
            self.shape(cls_key)
                .and_then(|s| s.first().copied())
                .map(|n| n as u64)
                .or_else(|| {
                    self.cfg_json
                        .as_ref()
                        .and_then(|v| v.get("nc"))
                        .and_then(serde_json::Value::as_u64)
                })
                .unwrap_or(80)
        };

        Ok(Config {
            scale,
            nc,
            img_h,
            img_w,
            max_seqs: max_seqs.max(1),
            end2end,
        })
    }

    fn infer_scale(&self) -> Option<Scale> {
        let c1 = *self.shape("model.0.conv.weight")?.first()?;
        match c1 {
            16 => Some(Scale::N),
            32 => Some(Scale::S),
            96 => Some(Scale::X),
            64 => {
                let deep =
                    self.has("model.2.m.1.cv1.conv.weight") || self.has("model.2.m.1.cv1.weight");
                Some(if deep { Scale::L } else { Scale::M })
            }
            _ => None,
        }
    }

    fn labels_vec(&self, nc: usize) -> Vec<String> {
        if self.labels.is_empty() {
            return Vec::new();
        }
        (0..nc)
            .map(|i| {
                self.labels
                    .get(&i)
                    .cloned()
                    .unwrap_or_else(|| format!("class_{i}"))
            })
            .collect()
    }
}

fn read_config(path: &Path) -> Option<serde_json::Value> {
    let candidate =
        if path.is_file() && path.file_name().and_then(|n| n.to_str()) == Some("config.json") {
            path.to_path_buf()
        } else if path.is_file() {
            path.parent()?.join("config.json")
        } else {
            path.join("config.json")
        };
    let text = std::fs::read_to_string(candidate).ok()?;
    serde_json::from_str(&text).ok()
}

fn parse_json_labels(json: &serde_json::Value, out: &mut BTreeMap<usize, String>) {
    let map = json.get("names").or_else(|| json.get("id2label"));
    match map {
        Some(serde_json::Value::Object(obj)) => {
            for (k, v) in obj {
                if let (Ok(id), Some(label)) = (k.parse::<usize>(), v.as_str()) {
                    out.insert(id, label.to_string());
                }
            }
        }
        Some(serde_json::Value::Array(arr)) => {
            for (i, v) in arr.iter().enumerate() {
                if let Some(label) = v.as_str() {
                    out.insert(i, label.to_string());
                }
            }
        }
        _ => {}
    }
}

fn single_pt(dir: &Path) -> Result<PathBuf> {
    let mut pts: Vec<PathBuf> = std::fs::read_dir(dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && matches!(
                    p.extension().and_then(|x| x.to_str()),
                    Some("pt" | "pth" | "bin")
                )
        })
        .collect();
    pts.sort();
    match pts.len() {
        1 => Ok(pts.remove(0)),
        0 => Err(format!("no .pt or .safetensors weights found in {}", dir.display()).into()),
        _ => Err(format!(
            "multiple .pt files in {}: select one via path or [weights].file",
            dir.display()
        )
        .into()),
    }
}

type Folded = (Vec<f32>, Vec<f32>, Vec<usize>);

/// Folds `Conv2d` and `BatchNorm2d` weights in f64, returning f32.
fn fold_bn(src: &Source, prefix: &str) -> Result<Folded> {
    let w_key = format!("{prefix}.conv.weight");
    let raw_shape = src
        .shape(&w_key)
        .ok_or_else(|| format!("missing tensor {w_key}"))?
        .to_vec();
    let mut w = src.offer.floats(&w_key)?;
    let out_ch = *raw_shape.first().unwrap_or(&0);
    let b_key = format!("{prefix}.conv.bias");
    let conv_bias = if src.has(&b_key) {
        src.offer.floats(&b_key)?
    } else {
        vec![0.0f32; out_ch]
    };
    let bn_w_key = format!("{prefix}.bn.weight");
    if !src.has(&bn_w_key) {
        return Ok((w, conv_bias, raw_shape));
    }
    let gamma = src.offer.floats(&bn_w_key)?;
    let beta = src.offer.floats(&format!("{prefix}.bn.bias"))?;
    let mean = src.offer.floats(&format!("{prefix}.bn.running_mean"))?;
    let var = src.offer.floats(&format!("{prefix}.bn.running_var"))?;
    if out_ch == 0
        || !w.len().is_multiple_of(out_ch)
        || conv_bias.len() != out_ch
        || gamma.len() != out_ch
        || beta.len() != out_ch
        || mean.len() != out_ch
        || var.len() != out_ch
    {
        return Err(format!("mismatched BN tensor shapes under {prefix}").into());
    }
    let eps = src.eps(prefix);
    let fan = w.len() / out_ch;
    let mut bias = vec![0.0f32; out_ch];
    for o in 0..out_ch {
        let scale = f64::from(gamma[o]) / (f64::from(var[o]) + eps).sqrt();
        let row = &mut w[o * fan..(o + 1) * fan];
        for v in row {
            *v = (f64::from(*v) * scale) as f32;
        }
        bias[o] =
            ((f64::from(conv_bias[o]) - f64::from(mean[o])) * scale + f64::from(beta[o])) as f32;
    }
    Ok((w, bias, raw_shape))
}

fn is_pose_pad(name: &str) -> bool {
    name.contains(".one2one_cv4.")
        || name.contains(".cv4.")
        || name.contains(".one2one_cv4_kpts.")
        || name.contains(".cv4_kpts.")
}

/// Reorders PyTorch conv weights into Tessera's row-major layout.
fn layout_conv(
    w: Vec<f32>,
    raw_shape: &[usize],
    want_shape: &[usize],
    allow_pad: bool,
) -> Result<Vec<f32>> {
    if w.len() != raw_shape.iter().product::<usize>() {
        return Err(format!(
            "weight data len {} disagrees with shape {raw_shape:?}",
            w.len()
        )
        .into());
    }
    match (raw_shape, want_shape) {
        ([out, 1, 3, 3], [9, wout]) if out == wout => {
            let mut t = vec![0.0f32; w.len()];
            for o in 0..*out {
                for k in 0..9 {
                    t[k * out + o] = w[o * 9 + k];
                }
            }
            Ok(t)
        }
        ([out, cin, 3, 3], [wout, wfan])
            if wfan.is_multiple_of(9)
                && (*out == *wout && 9 * *cin == *wfan
                    || allow_pad && *out <= *wout && 9 * *cin <= *wfan) =>
        {
            let wcin = *wfan / 9;
            let mut t = vec![0.0f32; *wout * *wfan];
            for o in 0..*out {
                for c in 0..*cin {
                    for k in 0..9 {
                        t[(o * 9 + k) * wcin + c] = w[(o * cin + c) * 9 + k];
                    }
                }
            }
            Ok(t)
        }
        ([out, cin, 1, 1], [wout, wcin])
            if out == wout && (*cin == *wcin || allow_pad && *cin <= *wcin) =>
        {
            if cin == wcin {
                return Ok(w);
            }
            let mut t = vec![0.0f32; *wout * *wcin];
            for o in 0..*out {
                t[o * *wcin..o * *wcin + *cin].copy_from_slice(&w[o * *cin..(o + 1) * *cin]);
            }
            Ok(t)
        }
        ([out], [wout]) if allow_pad && *out <= *wout => {
            let mut t = w;
            t.resize(*wout, 0.0);
            Ok(t)
        }
        _ if raw_shape == want_shape => Ok(w),
        _ => Err(format!(
            "unexpected YOLO26 weight shape {raw_shape:?} for graph shape {want_shape:?}"
        )
        .into()),
    }
}

/// Which graph weights feed `Op::Matmul` directly.
fn matmul_weights(graph: &Graph) -> Vec<bool> {
    let mut flags = vec![false; graph.weights.len()];
    for node in &graph.nodes {
        if node.op == Op::Matmul
            && let Some(&w_id) = node.args.get(1)
            && let Op::Weight(idx) = graph.node(w_id).op
        {
            flags[idx as usize] = true;
        }
    }
    flags
}

fn target_form(name: Option<&str>) -> Result<&'static dyn Load> {
    match name.map(|s| s.to_ascii_lowercase()).as_deref() {
        None | Some("f32") => Ok(F32_FORM),
        Some("f16") => Ok(F16_FORM),
        Some("bf16") => Ok(BF16_FORM),
        Some("fp8") => Ok(FP8_FORM),
        Some("q8_0") => named("q8_0").ok_or_else(|| "q8_0 form unavailable".into()),
        Some(other) => Err(format!("unsupported YOLO26 weight dtype {other:?}").into()),
    }
}

/// Binds, folds, and optionally packs all weights for `graph`.
fn bind_weights(
    src: &Source,
    graph: &Graph,
    linear_form: &'static dyn Load,
) -> Result<(Vec<Weight>, Pins)> {
    let is_mm = matmul_weights(graph);
    let mut folded: HashMap<String, Folded> = HashMap::new();
    let mut weights = Vec::with_capacity(graph.weights.len());
    let mut forms: Vec<&'static dyn Load> = Vec::with_capacity(graph.weights.len());

    for (idx, w) in graph.weights.iter().enumerate() {
        let name = PathSeg::dotted(&w.path);
        let want: Vec<usize> =
            w.ty.shape
                .0
                .iter()
                .map(|e| e.value(&graph.dims, &|_| None).expect("fixed weight dim") as usize)
                .collect();

        let allow_pad = is_pose_pad(&name);
        let data = if let Some(prefix) = name.strip_suffix(".conv.weight") {
            if !folded.contains_key(prefix) {
                folded.insert(prefix.to_string(), fold_bn(src, prefix)?);
            }
            let (fw, _, rshape) = &folded[prefix];
            layout_conv(fw.clone(), rshape, &want, allow_pad)?
        } else if let Some(prefix) = name.strip_suffix(".conv.bias") {
            if !folded.contains_key(prefix) {
                folded.insert(prefix.to_string(), fold_bn(src, prefix)?);
            }
            let (_, fb, _) = &folded[prefix];
            layout_conv(fb.clone(), &[fb.len()], &want, allow_pad)?
        } else {
            let raw_shape = src
                .shape(&name)
                .ok_or_else(|| format!("missing tensor {name}"))?;
            let raw = src.offer.floats(&name)?;
            layout_conv(raw, raw_shape, &want, allow_pad)?
        };

        if data.len() != want.iter().product::<usize>() {
            return Err(format!("weight {name}: got {} values, want {want:?}", data.len()).into());
        }

        let k_dim = want.last().copied().unwrap_or(0);
        let block = linear_form.block();
        let chosen = if is_mm[idx] && linear_form.name() != F32_FORM.name() {
            if block == 1 || k_dim.is_multiple_of(block) {
                linear_form
            } else {
                F16_FORM
            }
        } else {
            F32_FORM
        };
        if chosen.name() != F32_FORM.name() {
            let packed = chosen.pack(&data);
            weights.push(Weight::Packed(chosen, packed));
        } else {
            weights.push(Weight::Floats(Tensor::f32(want, data)));
        }
        forms.push(chosen);
    }
    let pins = tessera_bundle_core::names::pins(graph, &forms, 0);
    Ok((weights, pins))
}

fn pose_config(src: &Source, base: &Config) -> Result<PoseConfig> {
    let (p4, pk) = if base.end2end {
        ("one2one_cv4", "one2one_cv4_kpts")
    } else {
        ("cv4", "cv4_kpts")
    };
    let c4_key = format!("model.23.{p4}.0.0.conv.weight");
    let pk_key = format!("model.23.{pk}.0.weight");
    let c4_raw = *src
        .shape(&c4_key)
        .and_then(|s| s.first())
        .ok_or_else(|| format!("missing {c4_key}"))? as u64;
    let nk = *src
        .shape(&pk_key)
        .and_then(|s| s.first())
        .ok_or_else(|| format!("missing {pk_key}"))? as u64;
    if c4_raw == 0 || nk == 0 {
        return Err(format!("invalid Pose26 head dims: c4_raw={c4_raw}, nk={nk}").into());
    }
    let from_json = src
        .cfg_json
        .as_ref()
        .and_then(|v| v.get("kpt_shape"))
        .and_then(serde_json::Value::as_array)
        .and_then(|a| Some((a.first()?.as_u64()?, a.get(1)?.as_u64()?)));
    let (kpts, kpt_dim) = match from_json {
        Some((k, d)) if k > 0 && (d == 2 || d == 3) && k * d == nk => (k, d),
        Some((k, d)) => {
            return Err(format!("invalid Pose26 kpt_shape [{k}, {d}] for nk={nk}").into());
        }
        None if nk.is_multiple_of(3) => (nk / 3, 3),
        None if nk.is_multiple_of(2) => (nk / 2, 2),
        None => return Err(format!("cannot infer kpt_shape from nk={nk}").into()),
    };
    Ok(PoseConfig {
        base: base.clone(),
        kpts,
        kpt_dim,
        c4_raw,
    })
}

fn load_yoloe_head(src: &Source, base: &Config) -> Result<(YoloeConfig, YoloeHeadData)> {
    let (p3, p4) = if base.end2end {
        ("one2one_cv3", "one2one_cv4")
    } else {
        ("cv3", "cv4")
    };
    let mut levels = Vec::with_capacity(3);
    let mut c3_all = 0usize;
    let mut embed_all = 0usize;
    for i in 0..3 {
        let w_key = format!("model.23.{p3}.{i}.2.weight");
        let b_key = format!("model.23.{p3}.{i}.2.bias");
        let shape = src
            .shape(&w_key)
            .ok_or_else(|| format!("missing {w_key}"))?;
        let [embed_dim, c3, 1, 1] = *shape else {
            return Err(format!("unexpected YOLOE head shape {shape:?} for {w_key}").into());
        };
        if embed_dim == 0 || c3 == 0 {
            return Err(format!("invalid YOLOE head dims {shape:?} for {w_key}").into());
        }
        if i == 0 {
            c3_all = c3;
            embed_all = embed_dim;
        } else if c3 != c3_all || embed_dim != embed_all {
            return Err(format!(
                "inconsistent YOLOE head dims across levels: ({embed_all},{c3_all}) vs ({embed_dim},{c3})"
            )
            .into());
        }
        let mut weight = src.offer.floats(&w_key)?;
        let mut bias = src.offer.floats(&b_key)?;
        if weight.len() != embed_dim * c3 || bias.len() != embed_dim {
            return Err(format!("mismatched YOLOE projection lengths under {w_key}").into());
        }
        let norm = format!("model.23.{p4}.{i}.norm");
        let nw_key = format!("{norm}.weight");
        if src.has(&nw_key) {
            let gamma = src.offer.floats(&nw_key)?;
            let beta = src.offer.floats(&format!("{norm}.bias"))?;
            let mean = src.offer.floats(&format!("{norm}.running_mean"))?;
            let var = src.offer.floats(&format!("{norm}.running_var"))?;
            if gamma.len() != embed_dim
                || beta.len() != embed_dim
                || mean.len() != embed_dim
                || var.len() != embed_dim
            {
                return Err(format!("mismatched BNContrastiveHead shapes under {norm}").into());
            }
            let eps = src.eps(&norm);
            for j in 0..embed_dim {
                let s = f64::from(gamma[j]) / (f64::from(var[j]) + eps).sqrt();
                for v in &mut weight[j * c3..(j + 1) * c3] {
                    *v = (f64::from(*v) * s) as f32;
                }
                bias[j] =
                    ((f64::from(bias[j]) - f64::from(mean[j])) * s + f64::from(beta[j])) as f32;
            }
        }
        let ls = src
            .offer
            .floats(&format!("model.23.{p4}.{i}.logit_scale"))?;
        let hb = src.offer.floats(&format!("model.23.{p4}.{i}.bias"))?;
        if ls.len() != 1 || hb.len() != 1 {
            return Err(format!("invalid YOLOE logit_scale/bias at level {i}").into());
        }
        levels.push(YoloeLevel {
            embed_dim,
            c3,
            weight,
            bias,
            scale: f64::from(ls[0]).exp(),
            head_bias: f64::from(hb[0]),
        });
    }
    let reprta = if src.has("model.23.reprta.m.w12.weight") {
        let r = MobileClip2::load_reprta(&*src.offer, "model.23.reprta.m")?;
        if r.dim != embed_all {
            return Err(format!(
                "YOLOE RepRTA dim {} does not match head embed_dim {embed_all}",
                r.dim
            )
            .into());
        }
        Some(r)
    } else {
        None
    };
    let cfg = YoloeConfig {
        base: base.clone(),
        c3: c3_all as u64,
        max_classes: MAX_CLASSES,
    };
    let data = YoloeHeadData {
        c3: c3_all,
        levels: levels.try_into().expect("three levels"),
        reprta,
    };
    Ok((cfg, data))
}

/// Loads a square YOLO26 model (`imgsz x imgsz`).
pub fn load(path: &Path, imgsz: u64, weight_dtype: Option<&str>) -> Result<LoadedYolo26> {
    load_rect_batched(path, imgsz, imgsz, 1, weight_dtype)
}

/// Loads a rectangular YOLO26 model for `max_seqs` images.
pub fn load_rect_batched(
    path: &Path,
    img_h: u64,
    img_w: u64,
    max_seqs: u64,
    weight_dtype: Option<&str>,
) -> Result<LoadedYolo26> {
    if img_h == 0 || img_w == 0 || !img_h.is_multiple_of(32) || !img_w.is_multiple_of(32) {
        return Err(format!(
            "YOLO26 image size ({img_h}x{img_w}) must be positive multiples of 32"
        )
        .into());
    }
    let src = Source::open(path)?;
    let config = src.infer_config(img_h, img_w, max_seqs)?;
    let labels = src.labels_vec(config.nc as usize);
    let (graph, variant) = if src.is_yoloe() {
        let (ycfg, head) = load_yoloe_head(&src, &config)?;
        (program_yoloe(&ycfg), Yolo26Variant::Yoloe(Box::new(head)))
    } else if src.is_pose() {
        let pcfg = pose_config(&src, &config)?;
        (
            program_pose(&pcfg),
            Yolo26Variant::Pose {
                kpts: pcfg.kpts as usize,
                kpt_dim: pcfg.kpt_dim as usize,
            },
        )
    } else {
        (program(&config), Yolo26Variant::Detect)
    };
    check_counts(&graph)?;
    let form = target_form(weight_dtype)?;
    let (weights, pins) = bind_weights(&src, &graph, form)?;
    Ok(LoadedYolo26 {
        config,
        variant,
        graph,
        weights,
        pins,
        labels,
    })
}

/// Refuses a graph whose largest tensor overflows `u32` kernel counts.
fn check_counts(graph: &Graph) -> Result<()> {
    let size = |name| {
        let dim = graph.dims.iter().find(|d| d.name == name)?;
        Some(dim.size.max())
    };
    for node in &graph.nodes {
        let elems = node.ty.shape.elements(&graph.dims);
        let elems = elems.map_err(|name| format!("YOLO26 tensor has unbound dim {name:?}"))?;
        let Some(n) = elems.eval(&size) else {
            return Err("YOLO26 tensor has an unbound size".into());
        };
        if n > u64::from(u32::MAX) {
            let why = format!("YOLO26 tensor of {n} elements exceeds u32 kernel counts");
            return Err(why.into());
        }
    }
    Ok(())
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let cfg = parse_keys(cut.json, |k| Config::read(k, 640, 1))?;
    let dir = cut.dir.clone();
    Ok(Part::new(program(&cfg), move |g| {
        let src = Source::open(&dir)?;
        bind_weights(&src, g, F32_FORM)
    }))
}

tessera_bundle_core::arch!(
    "yolo26",
    [Spot::Class("Yolo26"), Spot::Type("yolo26")],
    part: part,
);
