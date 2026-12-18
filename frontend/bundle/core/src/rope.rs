//! Host rotary tables for releases that scale their rotation.

use crate::names::Rule;
use tessera_checkpoint::{Error, Offer, OfferOverlay, Slice, Stored};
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

/// Host-computed f32 tensors by name.
#[derive(Default)]
pub struct Floats(std::collections::HashMap<String, (Vec<usize>, Vec<f32>)>);

impl Floats {
    /// Adds `values` as `name` with `shape`.
    pub fn with(mut self, name: &str, shape: Vec<usize>, values: Vec<f32>) -> Self {
        assert_eq!(shape.iter().product::<usize>(), values.len(), "{name}");
        self.0.insert(name.to_string(), (shape, values));
        self
    }

    fn get(&self, name: &str) -> Result<&(Vec<usize>, Vec<f32>), Error> {
        self.0
            .get(name)
            .ok_or_else(|| Error::DType(format!("{name}: not a host tensor")))
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Offer for Floats {
    fn slices(&self) -> Vec<Slice> {
        let mut out = Vec::new();
        for (name, (shape, _)) in &self.0 {
            out.push(Slice {
                name: name.clone(),
                shape: shape.clone(),
                stored: Stored::F32,
            });
        }
        out
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>, Error> {
        Ok(self.get(name)?.1.clone())
    }

    fn packed(&self, name: &str) -> Result<Vec<u8>, Error> {
        Ok(f32_bytes(&self.get(name)?.1))
    }

    fn packed_rows(&self, name: &str, (first, count): (usize, usize)) -> Result<Vec<u8>, Error> {
        let (shape, v) = self.get(name)?;
        let stride: usize = shape[1..].iter().product();
        let range = first * stride..(first + count) * stride;
        let rows = v.get(range).ok_or_else(|| {
            Error::DType(format!("{name}: rows {first}+{count} out of {}", shape[0]))
        })?;
        Ok(f32_bytes(rows))
    }
}
