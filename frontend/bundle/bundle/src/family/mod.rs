//! Model families, each registered with `arch!`.

/// Defines a MiniMax-H3 decoder read from diffusers folder `$sub`.
macro_rules! minimax_decoder {
    (
        $name:literal,
        $class:literal,
        $rules:expr,
        $sub:literal,
        $engine:ident,
        [$seqs:expr, $rows:expr] $(,)?
    ) => {
        use std::error::Error;
        use std::path::Path;
        use tessera_bundle_core::arch::{Arch, Spot};
        use tessera_bundle_core::names::repo;
        use tessera_bundle_core::parts::{Cut, Part};
        use tessera_bundle_core::{Overrides, pull};
        use tessera_engine::DimName::{Rows, Seqs};
        use tessera_engine::minimax_h3::$engine::{Config, program};
        use tessera_engine::{Graph, Pins, Weight};

        type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

        fn part(_: &Arch, cut: &Cut) -> Result<Part> {
            let root = cut.root();
            let sizes = [cut.at(Seqs, $seqs), cut.at(Rows, $rows)];
            let graph = graph(&root, sizes, &Overrides::default())?;
            Ok(Part::new(graph, move |g| weights(&root, g)))
        }

        tessera_bundle_core::arch!($name, [Spot::Class($class)], rules: $rules, part: part);

        #[doc = concat!("The decoder `dir/", $sub, "/config.json` describes.")]
        pub fn graph(dir: &Path, [seqs, rows]: [u64; 2], overrides: &Overrides) -> Result<Graph> {
            const FILE: &str = concat!($sub, "/config.json");
            let config = overrides.read(FILE, Some(&dir.join(FILE)), |k| {
                Config::read(k, seqs, rows)
            })?;
            Ok(program(&config))
        }

        #[doc = concat!("The weights `graph` reads from `dir/", $sub, "`, and their forms.")]
        pub fn weights(dir: &Path, graph: &Graph) -> Result<(Vec<Weight>, Pins)> {
            let offer = tessera_bundle_core::offer(&dir.join($sub), None)?;
            let rules = repo($name).unwrap_or_default();
            pull(graph, &*offer, 0, &[&rules])
        }
    };
}

pub(crate) mod audio_codec;
pub mod clef_head;
pub mod encoder;
pub mod flux2;
pub mod flux3;
pub mod minimax_h3;
pub mod minimax_h3_audio;
pub mod minimax_h3_vae;
pub mod mobileclip2;
#[cfg(test)]
mod mobileclip2_test;
pub mod modded_dac;
pub mod nemotron_asr_stream;
pub mod nemotron_diar;
pub mod nemotron_parse;
pub mod qwen3_tts_codec;
pub(crate) mod qwen3_vl;
pub mod qwen_image;
pub mod qwen_image_vae;
pub mod silero_vad;
#[cfg(test)]
mod silero_vad_test;
pub mod tagger;
pub mod vae;
pub mod yolo26;

pub mod mla {
    pub use tessera_bundle_moe::family::mla::{config, release, rules};
}

pub mod qwen35 {
    pub use tessera_bundle_dense::family::qwen35::{config, open};
}

/// Streams `dir/transformer` weights for `family` under optional `manifest`.
pub(super) fn stream_transformer(
    dir: &std::path::Path,
    graph: tessera_engine::Graph,
    family: &str,
    manifest: Option<&str>,
) -> Result<
    (
        tessera_engine::Graph,
        tessera_bundle_core::Weights,
        tessera_engine::Pins,
    ),
    Box<dyn std::error::Error + Send + Sync>,
> {
    let offer = tessera_bundle_core::offer(&dir.join("transformer"), manifest)?;
    let rules = tessera_bundle_core::names::repo(family).unwrap_or_default();
    tessera_bundle_core::streamed(graph, offer, 0, rules)
}

/// A part whose weights `load` pulls from `cut`'s checkpoint.
pub(super) fn offer_part(
    cut: &tessera_bundle_core::parts::Cut,
    graph: tessera_engine::Graph,
    load: impl Fn(
        &tessera_engine::Graph,
        &dyn tessera_checkpoint::Offer,
    ) -> Result<
        (Vec<tessera_engine::Weight>, tessera_engine::Pins),
        Box<dyn std::error::Error + Send + Sync>,
    > + Send
    + Sync
    + 'static,
) -> tessera_bundle_core::parts::Part {
    let dir = cut.dir.clone();
    let manifest = cut.manifest.map(str::to_string);
    tessera_bundle_core::parts::Part::new(graph, move |g| {
        let base = tessera_bundle_core::offer(&dir, manifest.as_deref())?;
        load(g, base.as_ref())
    })
}
