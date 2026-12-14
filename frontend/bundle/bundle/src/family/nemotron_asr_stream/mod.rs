//! Nemotron-3.5-ASR-Streaming-0.6B (`Nemotron3_5AsrForRNNT`) bundle and runner.

mod metrics;
mod offer;
mod runner;
#[cfg(test)]
mod runner_test;
mod words;
mod worker;

pub use runner::{
    AsrRunnerInfo, AsrSessionConfig, AsrStreamError, NemotronAsrSession, NemotronAsrStreamRunner,
};
pub use words::{AsrDelta, OfflineOutput, TimedWord};

use offer::{AsrStreamOffer, enc_rules};
use std::error::Error;
use tessera_bundle_core::arch::{Arch, Spot, parse_keys};
use tessera_bundle_core::parts::{Cut, Part};
use tessera_bundle_core::pull;
use tessera_engine::Linear;
use tessera_engine::nemotron_asr_stream::{Config, encoder_program};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

fn part(_: &Arch, cut: &Cut) -> Result<Part> {
    let [_, max_frames] = cut.sized(256);
    let cfg = parse_keys(cut.json, |k| Config::read(k, max_frames))?;
    let dir = cut.dir.clone();
    let manifest = cut.manifest.map(str::to_string);
    let layers = cfg.encoder.layers;
    let rules = enc_rules(layers);
    Ok(Part::new(encoder_program::<Linear>(&cfg), move |g| {
        let base = tessera_bundle_core::offer(&dir, manifest.as_deref())?;
        let offer = AsrStreamOffer::wrap(base.as_ref());
        pull(g, &offer, layers, &[&rules])
    }))
}

tessera_bundle_core::arch!(
    "nemotron_asr_stream",
    [
        Spot::Class("Nemotron3_5AsrForRNNT"),
        Spot::Type("nemotron3_5_asr"),
    ],
    part: part,
);
