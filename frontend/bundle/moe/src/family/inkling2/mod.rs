//! Inkling-2 (`inkling2`, `inkling2_loop`) directory loading and weight rules.

#[cfg(test)]
mod inkling2_test;

use std::collections::HashMap;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use tessera_bundle_core::arch::{Arch, Ask, Built, Spot, parse_keys, push_routed, streamed};
use tessera_bundle_core::family::{Tower, pull_vision, vision_desc, vision_offer};
use tessera_bundle_core::names::{Rule, rules as json_rules};
use tessera_bundle_core::parts::{Cut, Part, from_opened};
use tessera_bundle_core::{DecoderVision, LoadedVision};
use tessera_checkpoint::{Offer, Slice, Stored};
use tessera_engine::inkling2::{Coded, Config, Plain, program, stepper};
use tessera_engine::inkling2_vision::{VisionConfig, vision_program};
use tessera_engine::{Filed, Linear, Pins, form::BF16_FORM};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

tessera_bundle_core::arch!(
    "inkling2",
    [
        Spot::Type("inkling2"),
        Spot::Class("Inkling2ForConditionalGeneration"),
        Spot::Type("inkling2_loop"),
        Spot::Class("Inkling2LoopForConditionalGeneration"),
    ],
    step: step,
    forward: forward,
    part: part,
    vision: vision,
);

const VISION_RULES: &str = include_str!("../../../names/inkling2_vision.json");

const TOWER: Tower = Tower {
    kind: "inkling2",
    sidecars: &[
        "dense/exlr8-extra-vision.safetensors",
        "exlr8-extra-vision.safetensors",
    ],
    sentinel: "model.visual.backbone.embeddings.patch_embedding.weight",
    pixels: (1_600, 4_096 * 1_600),
};

/// Describes the Inkling-2 vision tower when `model.visual` is present.
pub(crate) fn vision(ask: &Ask) -> Result<Option<DecoderVision>> {
    let Some(v) = parse_keys(ask.json, |k| VisionConfig::read(k, 1))? else {
        return Ok(None);
    };
    let factor = (v.patch_size * v.merge_size) as usize;
    vision_desc(
        ask,
        &TOWER,
        factor,
        [v.pos_grid as usize, v.image_token as usize],
    )
}

tessera_bundle_core::vision!("inkling2", load_vision);

/// Loads Inkling-2 vision tower weights on the vision worker thread.
pub(crate) fn load_vision(vis: &DecoderVision) -> Result<LoadedVision> {
    let vcfg = parse_keys(&vis.json, |k| VisionConfig::read(k, vis.max_merged as u64))?
        .ok_or("missing vision_config in config.json")?;
    let graph = vision_program::<Linear>(&vcfg);
    let rules = json_rules(VISION_RULES)?;
    let (s, t) = (TOWER.sidecars, TOWER.sentinel);
    let (loaded, _) = pull_vision(vis, s, t, graph, vcfg.depth, &rules)?;
    Ok(loaded)
}

fn open(dir: &Path, manifest: Option<&str>) -> Result<Box<dyn Offer>> {
    Ok(Box::new(Inkling2Offer::new(tessera_bundle_core::offer(
        dir, manifest,
    )?)))
}

fn build(ask: &Ask, is_step: bool) -> Result<Built> {
    let mut cfg = parse_config(ask.json, ask.sizes)?;
    cfg.multimodal = vision(ask)?.is_some();
    let offer = open(ask.dir, ask.manifest)?;
    let plain = [program::<Plain>, stepper::<Plain>];
    let [forward, step] = [program::<Coded>, stepper::<Coded>];
    let traces = [plain[0], plain[1], forward, step];
    let (g, w, pins) = streamed(offer, ask, is_step, cfg, |c| &mut c.stack, rules, traces)?;
    Ok((g, w, bf16_kept(pins)))
}

/// Inkling-2 KV rows default to BF16.
fn bf16_kept(pins: Pins) -> Pins {
    pins.kept(BF16_FORM)
}

fn step(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, true)
}

fn forward(_: &Arch, ask: &Ask) -> Result<Built> {
    build(ask, false)
}

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let mut cfg = parse_config(cut.json, cut.sized(256))?;
    let (dir, m, o) = (&cut.dir, cut.manifest, cut.overrides);
    cfg.multimodal = parse_keys(cut.json, |k| VisionConfig::read(k, 1))?.is_some()
        && vision_offer(dir, m, o, TOWER.sidecars, TOWER.sentinel)?.is_some();
    let layers = cfg.stack.layers;
    let traces = [stepper::<Plain>, stepper::<Coded>];
    Ok(from_opened(cut, cfg, layers, rules, traces, open)?.map_pins(bf16_kept))
}

pub(crate) fn parse_config(json: &str, [seqs, context]: [u64; 2]) -> Result<Config> {
    parse_keys(json, |keys| Config::read(keys, seqs, context))
}

/// Maps traced Inkling-2 weights to checkpoint tensor names.
pub(crate) fn rules(c: &Config, rotated: bool) -> Vec<Rule> {
    let top = "model.llm";
    let mut rules: Vec<Rule> = [
        ("embed", "embed"),
        ("embed_norm", "embed_norm"),
        ("norm", "norm"),
        ("head", "unembed"),
        ("output_query", "attn_res.output_query"),
        ("cross_pass_queries", "middle_cycle_cross_pass_queries"),
        (
            "cross_pass_kv_queries",
            "middle_cycle_cross_pass_kv_queries",
        ),
    ]
    .map(|(dst, src)| (dst.into(), format!("{top}.{src}")))
    .into();
    for l in 0..c.stack.layers as usize {
        let (dst, src) = (format!("layers.{l}"), format!("{top}.layers.{l}"));
        let queries = format!("{top}.attn_res");
        let mut push = |d: &str, s: String| rules.push((format!("{dst}.{d}"), s));
        if l > 0 {
            push("attn_query", format!("{queries}.attn_queries.{}", l - 1));
        }
        push("mlp_query", format!("{queries}.mlp_queries.{l}"));
        let global = c.global[l];
        let own: &[(&str, &str)] = if global {
            &[
                ("q_norm", "q_input_norm"),
                ("k_norm", "k_input_norm"),
                ("v_norm", "v_input_norm"),
                ("attn.k_static", "attn.k_sconv.static_w"),
                ("attn.v_static", "attn.v_sconv.static_w"),
                ("attn.k_wproj", "attn.k_sconv.weight_proj"),
                ("attn.v_wproj", "attn.v_sconv.weight_proj"),
            ]
        } else {
            &[
                ("attn_norm", "attn_norm"),
                ("attn.k_sconv", "attn.k_sconv"),
                ("attn.v_sconv", "attn.v_sconv"),
            ]
        };
        let shared = [
            ("attn.wq", "attn.wq_du"),
            ("attn.wk", "attn.wk_dv"),
            ("attn.wv", "attn.wv_dv"),
            ("attn.wo", "attn.wo_ud"),
            ("attn.wr", "attn.wr_du"),
            ("attn.gate", "attn.gate_attn"),
            ("attn.sink", "attn.attn_sink_proj"),
            ("attn.q_clip", "attn.q_l2_clip.scale"),
            ("attn.rel_clip", "attn.rel_l2_clip.scale"),
            ("attn.rel_proj", "attn.rel_logits_proj.proj"),
            ("attn_sconv", "attn_sconv"),
            ("mlp_sconv", "mlp_sconv"),
            ("mlp_norm", "mlp_norm"),
            ("moe.router", "mlp.gate"),
            ("moe.router_bias", "mlp.gate.bias"),
        ];
        for (d, s) in own.iter().chain(&shared) {
            push(d, format!("{src}.{s}"));
        }
        if c.is_looped() && (c.loop_start..c.loop_end).contains(&(l as u64)) {
            let gates = [("q", "attn"), ("k", "k"), ("v", "v"), ("mlp", "mlp")];
            for ((d, s), part) in gates
                .into_iter()
                .flat_map(|g| ["down", "forget", "gain"].map(|p| (g, p)))
            {
                push(
                    &format!("ctrl.{d}.{part}"),
                    format!("{src}.controllers.{s}.{part}_weight"),
                );
            }
        }
        let experts = (format!("{dst}.moe.experts"), format!("{src}.mlp.experts"));
        push_routed(&mut rules, (&experts.0, "", &experts.1), rotated);
    }
    rules
}

/// How a stored matrix turns into the traced layout.
#[derive(Clone, Copy)]
enum Turn {
    /// `[a, b]` to `[b, a]`.
    Swap,
    /// `[taps, channels]` to `[channels, taps]`, taps reversed.
    SwapFlip,
    /// Rows reversed within each group of this many.
    FlipRows(usize),
}

impl Turn {
    fn shape(self, shape: &[usize]) -> Vec<usize> {
        match self {
            Turn::FlipRows(_) => shape.to_vec(),
            _ => vec![shape[1], shape[0]],
        }
    }

    fn apply(self, [a, b]: [usize; 2], x: &[f32]) -> Vec<f32> {
        let from = |i: usize| match self {
            Turn::Swap => (i % a) * b + i / a,
            Turn::SwapFlip => (a - 1 - i % a) * b + i / a,
            Turn::FlipRows(k) => {
                let row = i / b;
                (row - row % k + (k - 1 - row % k)) * b + i % b
            }
        };
        (0..x.len()).map(|i| x[from(i)]).collect()
    }
    fn apply_bf16(self, [a, b]: [usize; 2], raw: &[u8]) -> Option<Vec<u8>> {
        let Turn::FlipRows(k) = self else {
            return None;
        };
        let row_bytes = b * 2;
        if raw.len() != a * row_bytes {
            return None;
        }
        let mut out = vec![0u8; raw.len()];
        for row in 0..a {
            let src = row - row % k + (k - 1 - row % k);
            out[row * row_bytes..(row + 1) * row_bytes]
                .copy_from_slice(&raw[src * row_bytes..(src + 1) * row_bytes]);
        }
        Some(out)
    }
}

type Turns = HashMap<String, (Turn, [usize; 2], bool)>;

/// Finds each lag-ordered matrix and its turn.
fn turns(slices: &[Slice]) -> Turns {
    let taps = |name: &str| {
        let fixed = name.replace(".weight_proj", ".static_w");
        let found = slices.iter().find(|s| s.name == fixed);
        found.map(|s| s.shape[0])
    };
    let turn = |s: &Slice| {
        let name = s.name.as_str();
        let conv = name.contains("_sconv.");
        if name.ends_with(".rel_logits_proj.proj") {
            Some(Turn::Swap)
        } else if conv && name.ends_with(".static_w") {
            Some(Turn::SwapFlip)
        } else if conv && name.ends_with(".weight_proj") {
            taps(name).map(Turn::FlipRows)
        } else {
            None
        }
    };
    let flat = slices.iter().filter(|s| s.shape.len() == 2);
    let turned = flat.filter_map(|s| {
        let shape = [s.shape[0], s.shape[1]];
        let t = turn(s)?;
        let keep_bf16 = matches!(t, Turn::FlipRows(_)) && s.stored == Stored::BF16;
        Some((s.name.clone(), (t, shape, keep_bf16)))
    });
    turned.collect()
}

/// Reports turned slices in their traced layout.
fn turn_slices(mut slices: Vec<Slice>, turned: &Turns) -> Vec<Slice> {
    for s in &mut slices {
        if let Some(&(turn, _, keep_bf16)) = turned.get(&s.name) {
            s.shape = turn.shape(&s.shape);
            if !keep_bf16 {
                s.stored = Stored::F32;
            }
        }
    }
    slices
}

/// An offer with Inkling-2's lag-ordered tensors turned.
pub(crate) struct Inkling2Offer {
    inner: Box<dyn Offer>,
    /// Turned slice transform, stored shape, and BF16 pack flag.
    turned: Turns,
}

impl Inkling2Offer {
    pub(crate) fn new(inner: Box<dyn Offer>) -> Self {
        let turned = turns(&inner.slices());
        Self { inner, turned }
    }

    fn refuse(&self, name: &str) -> std::result::Result<(), tessera_checkpoint::Error> {
        if self.turned.contains_key(name) {
            let why = format!("{name} is only read as floats");
            return Err(tessera_checkpoint::Error::DType(why));
        }
        Ok(())
    }

    /// Reads a BF16-preserved turned slice, optionally cropped to `rows`.
    fn turned_bf16(&self, name: &str, rows: Option<(usize, usize)>) -> Option<Read<Vec<u8>>> {
        let &(turn, shape, true) = self.turned.get(name)? else {
            return None;
        };
        Some(self.inner.packed(name).and_then(|raw| {
            let full = turn.apply_bf16(shape, &raw).ok_or_else(|| {
                tessera_checkpoint::Error::DType(format!("{name} bf16 turn size"))
            })?;
            match rows {
                Some((first, count)) => {
                    let row = shape[1] * 2;
                    let start = first.checked_mul(row);
                    let end = first.checked_add(count).and_then(|n| n.checked_mul(row));
                    start
                        .zip(end)
                        .and_then(|(s, e)| full.get(s..e))
                        .map(<[u8]>::to_vec)
                        .ok_or_else(|| {
                            tessera_checkpoint::Error::DType(format!("{name} bf16 turn rows"))
                        })
                }
                None => Ok(full),
            }
        }))
    }
}

type Read<T> = std::result::Result<T, tessera_checkpoint::Error>;

impl Offer for Inkling2Offer {
    fn slices(&self) -> Vec<Slice> {
        turn_slices(self.inner.slices(), &self.turned)
    }

    fn floats(&self, name: &str) -> Read<Vec<f32>> {
        let x = self.inner.floats(name)?;
        Ok(match self.turned.get(name) {
            Some(&(turn, shape, _)) => turn.apply(shape, &x),
            None => x,
        })
    }

    fn float_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<f32>> {
        self.refuse(name)?;
        self.inner.float_rows(name, rows)
    }

    fn packed(&self, name: &str) -> Read<Vec<u8>> {
        if let Some(res) = self.turned_bf16(name, None) {
            return res;
        }
        self.refuse(name)?;
        self.inner.packed(name)
    }

    fn i64s(&self, name: &str) -> Read<Vec<i64>> {
        self.inner.i64s(name)
    }

    fn filed(&self, name: &str) -> Option<Arc<dyn Filed>> {
        self.refuse(name).ok()?;
        self.inner.filed(name)
    }

    fn packed_rows(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if let Some(res) = self.turned_bf16(name, Some(rows)) {
            return res;
        }
        self.refuse(name)?;
        self.inner.packed_rows(name, rows)
    }

    fn packed_share(&self, name: &str, rows: (usize, usize)) -> Read<Vec<u8>> {
        if let Some(res) = self.turned_bf16(name, Some(rows)) {
            return res;
        }
        self.refuse(name)?;
        self.inner.packed_share(name, rows)
    }

    fn packed_axis(&self, name: &str, axis: u32, range: (usize, usize)) -> Read<Vec<u8>> {
        if axis == 0
            && let Some(res) = self.turned_bf16(name, Some(range))
        {
            return res;
        }
        self.refuse(name)?;
        self.inner.packed_axis(name, axis, range)
    }

    fn packed_axes(
        &self,
        name: &str,
        axis0: (usize, usize),
        inner: (u32, usize, usize),
    ) -> Read<Vec<u8>> {
        self.refuse(name)?;
        self.inner.packed_axes(name, axis0, inner)
    }

    fn share_align(&self, name: &str) -> Option<[usize; 2]> {
        if self.turned.contains_key(name) {
            return None;
        }
        self.inner.share_align(name)
    }

    fn input_scale(&self, name: &str) -> Option<f32> {
        if self.turned.contains_key(name) {
            return None;
        }
        self.inner.input_scale(name)
    }

    tessera_checkpoint::forward_offer!(
        self.inner, name => name;
        origin, notes, mixed_widths, is_decoded_float, max_readers,
    );
}
