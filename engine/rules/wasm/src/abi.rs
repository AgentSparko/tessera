//! The JSON a module and the host exchange.

use serde::Deserialize;
use tessera_graph::DimName;
pub(crate) use tessera_guest::site::{Input, Kept, Kind, Lane, Place, Scalar, Shape, Site, Unread};

/// The version of this exchange the host reads.
pub(crate) use tessera_guest::ABI;

/// The return value of `manifest()`.
pub(crate) type Manifest = tessera_guest::site::Manifest<String>;

/// One kernel's source, the same for every launch.
pub(crate) type Text = tessera_guest::site::Kernel<String>;

/// One recipe file, by its path inside the recipe.
pub(crate) type File = tessera_guest::site::File<String>;

/// A u32 argument, fixed or read at launch.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum Count {
    Fixed(u32),
    Dim {
        dim: DimName,
        #[serde(default = "one")]
        mul: usize,
    },
}

fn one() -> usize {
    1
}

/// The answer of `propose`: offers, or an unread site.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum Answer {
    Offers(Option<Vec<Entry>>),
    Unread(Unread),
}

/// One entry `propose` offers. `null` offers none.
#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum Entry {
    Launch(Offer),
    Sum(Sum),
}

/// Sums draft `all_reduce` across ranks, as a new draft.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Sum {
    pub all_reduce: usize,
    #[serde(default)]
    pub writes: Option<usize>,
}

/// One launch, in the host's form.
pub(crate) type Offer = tessera_guest::site::Offer<String, Count>;
