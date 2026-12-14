//! The Clef-2 joint schema head beside its backbone.

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tessera_bundle_core::arch::Spot;
use tessera_bundle_core::names::repo;
use tessera_bundle_core::{Overrides, pull};
use tessera_checkpoint::{Error as CpError, Offer, Slice, Stored};
use tessera_engine::clef_head::{Config, program};
use tessera_engine::{Filed, Graph, Pins, Tensor, Weight};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
type Read<T> = std::result::Result<T, CpError>;

const CONFIG: &str = "joint_head_config.json";
const WEIGHTS: &str = "joint_head.safetensors";

tessera_bundle_core::arch!(
    "clef_head",
    [Spot::Class("ClefJointSchemaHead")],
    rules: include_str!("../../names/clef_head.json"),
);

/// The head graph with its weights and their forms.
pub struct Head {
    pub graph: Graph,
    pub weights: Vec<Weight>,
    pub pins: Pins,
}

/// Splits cross-attention `in_proj` tensors into Q and KV parts.
struct SplitCross {
    inner: Box<dyn Offer>,
    slices: Vec<Slice>,
    /// Mapped `(src_name, row_off, row_len, total_rows, row_elems, stored)`.
    map: HashMap<String, (String, usize, usize, usize, usize, Stored)>,
}

impl SplitCross {
    fn wrap(inner: Box<dyn Offer>, width: usize) -> Box<dyn Offer> {
        let total = width * 3;
        let (mut slices, mut map) = (Vec::new(), HashMap::new());
        for s in inner.slices() {
            let split = [
                (".attention.in_proj_weight", ".attention.", ".weight"),
                (
                    ".multihead_attn.in_proj_weight",
                    ".multihead_attn.",
                    ".weight",
                ),
                (".attention.in_proj_bias", ".attention.", ".bias"),
                (".multihead_attn.in_proj_bias", ".multihead_attn.", ".bias"),
            ]
            .into_iter()
            .find_map(|(suf, mid, tail)| {
                s.name
                    .strip_suffix(suf)
                    .map(|p| (format!("{p}{mid}"), tail))
            });
            let Some((pre, tail)) = split.filter(|_| s.shape.first() == Some(&total)) else {
                slices.push(s);
                continue;
            };
            let elems: usize = s.shape[1..].iter().product();
            for (tag, off, len) in [("q_proj", 0, width), ("kv_proj", width, width * 2)] {
                let mut shape = s.shape.clone();
                shape[0] = len;
                let name = format!("{pre}{tag}{tail}");
                map.insert(
                    name.clone(),
                    (s.name.clone(), off, len, total, elems, s.stored),
                );
                slices.push(Slice {
                    name,
                    shape,
                    stored: s.stored,
                });
            }
        }
        Box::new(Self { inner, slices, map })
    }
}

impl Offer for SplitCross {
    fn slices(&self) -> Vec<Slice> {
        self.slices.clone()
    }
    fn is_decoded_float(&self, name: &str) -> bool {
        match self.map.get(name) {
            Some((src, ..)) => self.inner.is_decoded_float(src),
            None => self.inner.is_decoded_float(name),
        }
    }
    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        let Some((src, off, len, _, elems, _)) = self.map.get(name) else {
            return self.inner.floats(name);
        };
        let all = self.inner.floats(src)?;
        let (start, end) = (off * elems, (off + len) * elems);
        all.get(start..end)
            .map(<[f32]>::to_vec)
            .ok_or_else(|| CpError::Format(format!("{name} slice exceeds {}", all.len())))
    }
    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        let Some((src, off, len, total, elems, stored)) = self.map.get(name) else {
            return self.inner.packed(name);
        };
        let raw = self.inner.packed(src)?;
        let Stored::Form(form) = *stored else {
            return Err(CpError::DType(format!("{src} has non-form storage")));
        };
        form.share(&raw, [1, *total, *elems], [*off, *len])
            .ok_or_else(|| CpError::Format(format!("{src} split cut {} blocks", form.name())))
    }
    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        (!self.map.contains_key(name))
            .then(|| self.inner.filed(name))
            .flatten()
    }
    fn origin(&self) -> Option<String> {
        self.inner.origin()
    }
    fn notes(&self) -> Vec<String> {
        self.inner.notes()
    }
}

/// The head in `dir`, bounded by `[rows, fields, options]`.
pub fn open(dir: &Path, bounds: [u64; 3], overrides: &Overrides) -> Result<Head> {
    let config = overrides.read(CONFIG, Some(&dir.join(CONFIG)), |k| Config::read(k, bounds))?;
    let graph = program(&config);
    let raw = tessera_checkpoint::open(&dir.join(WEIGHTS), None)?;
    let offer = SplitCross::wrap(raw, config.width as usize);
    let rules = repo("clef_head").unwrap_or_default();
    let (weights, pins) = pull(&graph, offer.as_ref(), 0, &[&rules])?;
    Ok(Head {
        graph,
        weights,
        pins,
    })
}

const OUTPUT: &str = "lm_head.weight";

/// Output embedding rows, one for each option word.
pub struct Lexicon {
    rows: Rows,
    vocab: usize,
    width: usize,
}

enum Rows {
    Disk(Box<dyn Offer>, Mutex<HashMap<u32, Box<[f32]>>>),
    Whole(Vec<f32>),
}

impl Lexicon {
    /// Opens the output embedding of the backbone in `dir`.
    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_manifest(dir, None)
    }

    /// Opens the output embedding using an optional `manifest`.
    pub fn open_manifest(dir: &Path, manifest: Option<&str>) -> Result<Self> {
        let offer = tessera_bundle_core::offer(dir, manifest)?;
        let slice = (offer.slices().into_iter())
            .find(|s| s.name == OUTPUT)
            .ok_or("the backbone has no lm_head.weight")?;
        let vocab = *slice.shape.first().ok_or("lm_head.weight has no rows")?;
        let width = *slice.shape.last().ok_or("lm_head.weight has no shape")?;
        // A quantized head has no float rows: read it whole.
        let rows = match offer.float_rows(OUTPUT, (0, 1)) {
            Ok(_) => Rows::Disk(offer, Mutex::new(HashMap::new())),
            Err(_) => Rows::Whole(offer.floats(OUTPUT)?),
        };
        Ok(Self { rows, vocab, width })
    }

    /// The mean of the rows for `ids`.
    pub fn mean(&self, ids: &[u32]) -> Result<Vec<f32>> {
        let mut sum = vec![0.0f32; self.width];
        match &self.rows {
            Rows::Disk(offer, cache) => {
                let mut map = cache.lock().map_err(|_| "lexicon cache poisoned")?;
                for &id in ids {
                    let at = id as usize;
                    if at >= self.vocab {
                        return Err(format!("token {id} exceeds vocab {}", self.vocab).into());
                    }
                    let row = match map.entry(id) {
                        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(offer.float_rows(OUTPUT, (at, 1))?.into_boxed_slice())
                        }
                    };
                    for (s, &v) in sum.iter_mut().zip(row.iter()) {
                        *s += v;
                    }
                }
            }
            Rows::Whole(all) => {
                for &id in ids {
                    let at = id as usize;
                    if at >= self.vocab {
                        return Err(format!("token {id} exceeds vocab {}", self.vocab).into());
                    }
                    let row = &all[at * self.width..(at + 1) * self.width];
                    for (s, &v) in sum.iter_mut().zip(row.iter()) {
                        *s += v;
                    }
                }
            }
        }
        let n = ids.len().max(1) as f32;
        for s in &mut sum {
            *s /= n;
        }
        Ok(sum)
    }
}

/// Unique span row indices and compact mean-pool matrices.
pub fn pack_spans(
    questions: &[(usize, usize)],
    options: &[(usize, usize)],
) -> (Tensor, Tensor, Tensor) {
    let (mut seen, mut ids) = (HashMap::<usize, usize>::new(), Vec::<u32>::new());
    for &(from, to) in questions.iter().chain(options) {
        for at in from..to {
            seen.entry(at).or_insert_with(|| {
                ids.push(at as u32);
                ids.len() - 1
            });
        }
    }
    let spans = ids.len();
    let pool = |list: &[(usize, usize)]| {
        let mut out = vec![0.0f32; list.len() * spans];
        for (row, &(from, to)) in out.chunks_mut(spans).zip(list) {
            let w = 1.0 / (to - from) as f32;
            for at in from..to {
                row[seen[&at]] = w;
            }
        }
        Tensor::f32(vec![list.len(), spans], out)
    };
    (
        Tensor::u32(vec![spans], ids),
        pool(questions),
        pool(options),
    )
}
