//! Host rotary tables for releases that scale their rotation.

use crate::names::Rule;
use tessera_checkpoint::{Floats, Offer, OfferOverlay};
use tessera_engine::rope_scale::Scaled;

const NAMES: [(&str, &str); 2] = [
    ("rope_tables.0", "__rope.cos"),
    ("rope_tables.1", "__rope.sin"),
];

/// `offer`, with `scaled`'s cos and sin tables over `positions` rows.
pub fn with_tables(
    offer: Box<dyn Offer>,
    scaled: Option<&Scaled>,
    positions: u64,
) -> Box<dyn Offer> {
    let Some(scaled) = scaled else {
        return offer;
    };
    let [cos, sin] = scaled.tables(positions);
    let shape = vec![positions as usize, scaled.inv_freq.len()];
    let tables = Floats::default()
        .with(NAMES[0].1, shape.clone(), cos)
        .with(NAMES[1].1, shape, sin);
    Box::new(OfferOverlay::new(Box::new(tables), offer))
}

/// The rules naming the tables, when `scaled`.
pub fn rules(scaled: bool) -> Vec<Rule> {
    let mut out = Vec::new();
    if scaled {
        for (path, name) in NAMES {
            out.push((path.into(), name.into()));
        }
    }
    out
}
