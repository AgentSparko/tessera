//! Draft models that speculate for a target model.

mod df2p;
pub mod dflash;
mod dflash_ple;
#[cfg(test)]
mod dflash_ple_test;
#[cfg(test)]
mod dflash_test;
pub mod ds41_dspark;
#[cfg(test)]
mod ds41_dspark_test;
pub mod hy4_dfly;
pub mod mtp;
#[cfg(test)]
mod mtp_test;

use std::error::Error;
use tessera_bundle_core::names::Rule;
use tessera_bundle_core::repack::{self, Repack};
use tessera_checkpoint::Offer;
use tessera_engine::{Graph, PathSeg, Pins};

/// Resolves drafter pins with an optional explicit head override.
pub(crate) fn head_pins(
    graph: &Graph,
    offer: &dyn Offer,
    layers: u64,
    rules: &[&[Rule]],
    head: Option<&str>,
    pick: impl Fn(&[PathSeg], [usize; 2]) -> Option<Repack>,
) -> Result<Pins, Box<dyn Error + Send + Sync>> {
    let want = match head {
        None | Some("native") => None,
        Some(form) => Some(repack::head_repack(form)?),
    };
    let out = repack::pins(graph, offer, layers, rules, |path, dims| {
        if repack::is_head(path) && head.is_some() {
            want
        } else {
            pick(path, dims)
        }
    })?;
    if let Some(target) = want {
        let name = target.form.name();
        let got = graph
            .weights
            .iter()
            .find(|w| repack::is_head(&w.path))
            .map(|w| out.form(&w.path).name());
        if got != Some(name) {
            let why = got.map_or_else(
                || "drafter has no `head` weight".into(),
                |g| format!("draft `head` stayed `{g}`"),
            );
            return Err(format!("--draft-head-dtype `{name}` unsupported: {why}").into());
        }
    }
    Ok(out)
}
