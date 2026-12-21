//! Qwen3-VL-Embedding bundle loader: vision tower and packed text backbone.

use std::error::Error;
use std::path::Path;
use tessera_bundle_core::arch::{Embeds, Encoder, Shape, Spot, Vision};
use tessera_bundle_core::family::pixel_bounds;
use tessera_bundle_core::names::repo;
use tessera_bundle_core::{Loaded, Overrides, pull_raw};
use tessera_engine::Linear;
use tessera_engine::qwen3_vl::{Config, text_program, vision_program};
use tessera_tokenize::hf::Hf;

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

const DEFAULT_MIN_PIXELS: usize = 4_096;
const DEFAULT_MAX_PIXELS: usize = 1_310_720;
const MAX_MERGED: u64 = 4_096;

tessera_bundle_core::arch!(
    "qwen3_vl",
    [Spot::Type("qwen3_vl")],
    rules: include_str!("../../names/qwen3_vl.json"),
    embed: Embeds {
        shape: Shape {
            max_tokens: 32_768,
            seqs: 256,
            rows: 16_384,
        },
        open: encoder,
    },
);

/// Loads the Qwen3-VL text backbone and vision tower from `dir`.
fn encoder(
    dir: &Path,
    [seqs, max_tokens]: [u64; 2],
    _: bool,
    manifest: Option<&str>,
    overrides: &Overrides,
) -> Result<Encoder> {
    let max_rows = match overrides.embed_shape() {
        Some(s) => s.rows.max(s.max_tokens) as u64,
        None => max_tokens.max(16_384),
    };
    let cfg = overrides.config(dir, |k| Config::read(k, seqs, max_rows, MAX_MERGED))?;
    let (min_pixels, max_pixels) = pixel_bounds(dir, (DEFAULT_MIN_PIXELS, DEFAULT_MAX_PIXELS));
    let text_graph = text_program::<Linear>(&cfg.text);
    let vis_graph = vision_program::<Linear>(&cfg.vision);
    let rules = repo("qwen3_vl").unwrap_or_default();
    let offer = tessera_checkpoint::open(dir, manifest)?;
    // Warm cached slice inventory once before pulling weights.
    let _ = offer.slices();
    let tok_path = dir.join("tokenizer.json");
    let scopes = tessera_engine::sizer::Scopes::current();
    let (text_res, vis_res, tok_res) = std::thread::scope(|scope| {
        let t_tok = scope.spawn(|| Hf::open(&tok_path));
        let t_vis = scope.spawn(|| {
            scopes.clone().run(|| {
                pull_raw(
                    &vis_graph,
                    offer.as_ref(),
                    cfg.vision.depth,
                    &[&rules],
                    &|_| None,
                )
            })
        });
        let text_res = pull_raw(
            &text_graph,
            offer.as_ref(),
            cfg.text.layers,
            &[&rules],
            &|_| None,
        );
        let vis_res = t_vis.join().expect("vision weights");
        let tok_res = t_tok.join().expect("tokenizer");
        (text_res, vis_res, tok_res)
    });
    let (raw_text, pins) = text_res?;
    let (raw_vis, vis_pins) = vis_res?;
    let weights = raw_text.into_iter().map(Loaded::into_weight).collect();
    let vis_weights = raw_vis.into_iter().map(Loaded::into_weight).collect();
    let tokenizer = tok_res?;
    Ok(Encoder {
        graph: text_graph,
        weights,
        pins,
        tokenizer,
        vision: Some(Vision {
            graph: vis_graph,
            weights: vis_weights,
            pins: vis_pins,
            pos_grid: cfg.vision.pos_grid() as usize,
            min_pixels,
            max_pixels,
            image_token: cfg.vision.image_token,
            deepstack: cfg.vision.deepstack_indexes.len(),
            max_merged: MAX_MERGED as usize,
        }),
        hidden: cfg.text.hidden as usize,
    })
}
