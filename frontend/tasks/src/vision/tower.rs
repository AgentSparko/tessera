//! Shared vision tower worker thread for multimodal chat models.

use crate::Error;
use std::sync::{Mutex, mpsc};
use tessera_bundle::DecoderVision;
pub(crate) use tessera_engine::codec::MakeInputs;
use tessera_engine::codec::{Params, RawSpan, Tower, VisionCodec};
use tessera_engine::progress::Progress;
use tessera_engine::{Dtype, Graph, Model, Pins, Recipe, Settings, Tensor, VisualPrompt};
use tessera_engine::{VisualSpan, Weight};

pub(crate) type ModelReply = mpsc::Sender<Result<Vec<f32>, String>>;
pub(crate) type ModelJob<I> = (I, ModelReply);
pub(crate) type ModelJobs<I> = Mutex<mpsc::Sender<ModelJob<I>>>;
pub(crate) type LoadedParts<M> = (Graph, Vec<Weight>, Pins, M);

/// Spawns a worker hosting one `Model`. Sizing plans `largest` too.
pub(crate) fn spawn_model_worker<I, M, L, F>(
    thread_name: &str,
    settings: Settings,
    load: L,
    into_tensors: F,
    largest: Option<MakeInputs>,
) -> Result<(ModelJobs<I>, M), Error>
where
    I: Send + 'static,
    M: Send + 'static,
    L: FnOnce() -> Result<LoadedParts<M>, String> + Send + 'static,
    F: Fn(I) -> Vec<Tensor> + Send + 'static,
{
    let (tx, rx) = mpsc::channel::<ModelJob<I>>();
    // Sizing counts the tower: load in the caller's scopes.
    let open = crate::worker::scoped(move || {
        let (graph, weights, pins, meta) = load()?;
        let mut model = open_stage((graph, weights, pins), &settings, true)?;
        if let Some(make) = largest {
            model.plan_for(&make()).map_err(|e| e.to_string())?;
        }
        Ok((model, meta))
    });
    let meta = spawn_ready(thread_name, open, move |mut model: Model| {
        while let Ok((packed, reply)) = rx.recv() {
            let _ = reply.send(run_floats(&mut model, &into_tensors(packed)));
        }
    })?;
    Ok((Mutex::new(tx), meta))
}

/// Runs `open` on thread `name`, then `serve` with its state.
pub(crate) fn spawn_ready<S, M: Send + 'static>(
    name: &str,
    open: impl FnOnce() -> Result<(S, M), String> + Send + 'static,
    serve: impl FnOnce(S) + Send + 'static,
) -> Result<M, Error> {
    let (ready_tx, ready_rx) = mpsc::channel::<Result<M, String>>();
    std::thread::Builder::new()
        .name(name.into())
        .spawn(move || match open() {
            Ok((state, meta)) => {
                let _ = ready_tx.send(Ok(meta));
                serve(state);
            }
            Err(e) => drop(ready_tx.send(Err(e))),
        })?;
    let ready = ready_rx.recv();
    let meta = ready.map_err(|_| format!("{name} worker exited before loading"))?;
    meta.map_err(Error::from)
}

/// Every output of `model` on `inputs`, end to end.
pub(crate) fn run_floats(model: &mut Model, inputs: &[Tensor]) -> Result<Vec<f32>, String> {
    let out = model.run(inputs).map_err(|e| e.to_string())?;
    let mut all = Vec::new();
    for t in &out {
        all.extend_from_slice(t.floats().map_err(|e| e.to_string())?);
    }
    Ok(all)
}

/// Opens a tower stage, with `f32` operands when asked.
pub(crate) fn open_stage(
    (graph, weights, pins): (Graph, Vec<Weight>, Pins),
    settings: &Settings,
    f32_operands: bool,
) -> Result<Model, String> {
    let mut recipe = Recipe {
        pins,
        ..Recipe::default()
    };
    if f32_operands && recipe.pins.is_native() {
        recipe.dtype.push(Dtype::new(":operand", "f32")?);
        recipe.settle();
    }
    let progress = Progress::default();
    Model::open_loaded(graph, &recipe, settings, &weights, &progress).map_err(|e| e.to_string())
}

/// Running multimodal vision tower for chat prompts.
pub struct VisionTower {
    codec: &'static dyn VisionCodec,
    jobs: ModelJobs<MakeInputs>,
    params: Params,
    image_token: u32,
}

impl VisionTower {
    /// Loads the vision tower on a dedicated worker thread.
    pub fn open(vis: DecoderVision, settings: Settings) -> Result<Self, Error> {
        let codec = tessera_engine::codec::find(vis.kind)
            .ok_or_else(|| format!("unknown vision kind `{}`", vis.kind))?;
        let max_hw = DecoderVision::parse_image_hw(&vis.json);
        let pos_grid = vis.pos_grid;
        let min_pixels = vis.min_pixels;
        let max_pixels = vis.max_pixels;
        let image_token = vis.image_token;
        let max_merged = vis.max_merged;
        let (jobs, (newline, pos_embed)) = spawn_model_worker(
            "tessera-vision",
            settings,
            move || {
                let l = tessera_bundle::load_vision(&vis).map_err(|e| e.to_string())?;
                Ok((l.graph, l.weights, l.pins, (l.newline, l.pos_embed)))
            },
            |f: MakeInputs| f(),
            None,
        )?;
        Ok(Self {
            codec,
            jobs,
            params: Params {
                pos_embed,
                newline,
                max_hw,
                pos_grid,
                min_pixels,
                max_pixels,
                max_merged,
            },
            image_token,
        })
    }

    /// Model identifier advertised on `/v1/models`.
    pub fn model_name(&self) -> &'static str {
        self.codec.model_name()
    }

    /// Fallback `(image_mark, wrapped_mark)` when a template drops images.
    pub fn image_marks(&self) -> Option<(&'static str, &'static str)> {
        self.codec.image_marks()
    }

    /// Encodes images and expands placeholder tokens.
    pub fn encode(
        &self,
        prompt: Vec<u32>,
        raw_images: &[Vec<u8>],
    ) -> Result<(Vec<u32>, VisualPrompt), Error> {
        let (all_embeds, hidden, raw_spans) = self.codec.encode(self, raw_images)?;
        if self.codec.prepend_visual() {
            let total = raw_spans.first().map_or(0, |s| s.0 as usize);
            let text: Vec<u32> = prompt
                .into_iter()
                .filter(|&id| id != self.image_token)
                .collect();
            let mut expanded = Vec::with_capacity(total + text.len());
            expanded.resize(total, self.image_token);
            expanded.extend_from_slice(&text);
            let spans = raw_spans
                .into_iter()
                .map(|(len, embed_off, grid_h, grid_w, row_stride)| VisualSpan {
                    pos: 0,
                    len,
                    embed_off,
                    grid_h,
                    grid_w,
                    row_stride,
                })
                .collect();
            return Ok((
                expanded,
                VisualPrompt {
                    embeddings: all_embeds,
                    hidden,
                    spans,
                },
            ));
        }
        expand_prompt(prompt, self.image_token, raw_spans, all_embeds, hidden)
    }
}

impl Tower for VisionTower {
    fn run(&self, inputs: MakeInputs) -> Result<Vec<f32>, Error> {
        let (tx, rx) = mpsc::channel();
        self.jobs
            .lock()
            .map_err(|_| "vision worker poisoned")?
            .send((inputs, tx))
            .map_err(|_| "vision worker stopped")?;
        rx.recv()
            .map_err(|_| "vision worker dropped reply")?
            .map_err(Error::from)
    }

    fn params(&self) -> &Params {
        &self.params
    }
}

/// Expands single placeholder tokens into full visual spans.
pub(crate) fn expand_prompt(
    prompt: Vec<u32>,
    image_token: u32,
    raw_spans: Vec<RawSpan>,
    embeddings: Vec<f32>,
    hidden: usize,
) -> Result<(Vec<u32>, VisualPrompt), Error> {
    let mut expanded = Vec::with_capacity(prompt.len() + embeddings.len() / hidden.max(1));
    let mut spans = Vec::with_capacity(raw_spans.len());
    let mut img_i = 0usize;
    for tok in prompt {
        if tok == image_token {
            let Some(&(len, embed_off, grid_h, grid_w, row_stride)) = raw_spans.get(img_i) else {
                return Err("more image tokens in prompt than supplied images".into());
            };
            spans.push(VisualSpan {
                pos: expanded.len() as u32,
                len,
                embed_off,
                grid_h,
                grid_w,
                row_stride,
            });
            expanded.resize(expanded.len() + len as usize, image_token);
            img_i += 1;
        } else {
            expanded.push(tok);
        }
    }
    if img_i != raw_spans.len() {
        return Err(format!(
            "prompt had {img_i} image placeholders for {} images",
            raw_spans.len()
        )
        .into());
    }
    Ok((
        expanded,
        VisualPrompt {
            embeddings,
            hidden,
            spans,
        },
    ))
}
