//! The model catalog: vetted picks for each model family.

use crate::{Error, Recipe};
use serde::Deserialize;
use std::sync::OnceLock;
use std::time::Duration;

/// Where the current catalog is published.
const URL: &str = "https://tessera.kindlingai.dev/catalog.json";

/// The catalog at build time, for when `URL` fails.
const EMBEDDED: &str = include_str!("../catalog.json");

/// Words dropped before a family match.
const FILLER: [&str; 8] = ["a", "an", "the", "model", "models", "start", "run", "me"];

/// The whole catalog.
#[derive(Debug, Deserialize)]
pub struct Catalog {
    pub families: Vec<Family>,
}

/// The picks for one model family, best first.
#[derive(Debug, Deserialize)]
pub struct Family {
    pub family: String,
    pub aliases: Vec<String>,
    pub picks: Vec<Pick>,
}

/// One recipe, and what it needs.
#[derive(Debug, Deserialize)]
pub struct Pick {
    /// Read by [`Pick::recipe`], so one unreadable pick skips alone.
    recipe: serde_json::Value,
    pub needs: Needs,
    pub tested: Vec<String>,
}

/// The memory and tesserax version a pick requires.
#[derive(Debug, Deserialize)]
pub struct Needs {
    /// Weight bytes in memory.
    pub bytes: u64,
    /// `>=major.minor.patch`: the first tesserax that runs the pick.
    pub tesserax: String,
}

/// Why a family has no pick for a machine.
#[derive(Debug, PartialEq)]
pub enum Miss {
    /// Every pick needs more memory. Holds the least.
    Memory(u64),
    /// The best pick that fits needs a newer tesserax.
    Version,
}

impl Catalog {
    /// The catalog built into this binary.
    pub fn embedded() -> Result<Self, Error> {
        Self::parse(EMBEDDED)
    }

    /// Reads catalog `text`.
    pub fn parse(text: &str) -> Result<Self, Error> {
        serde_json::from_str(text).map_err(|e| Error::Catalog(e.to_string()))
    }

    /// The published catalog, else the embedded one. Read once.
    pub fn current() -> &'static Catalog {
        static CURRENT: OnceLock<Catalog> = OnceLock::new();
        CURRENT.get_or_init(|| {
            let fetched = fetch(URL).and_then(|text| Self::parse(&text));
            fetched.unwrap_or_else(|e| {
                eprintln!("tesserax: {e}: using the catalog built into this binary");
                Self::embedded().expect("the embedded catalog reads")
            })
        })
    }

    /// The family `words` names, by name or alias.
    pub fn find(&self, words: &str) -> Option<&Family> {
        let words = squash(words);
        let named = |family: &&Family| {
            let names = std::iter::once(&family.family).chain(&family.aliases);
            names.into_iter().any(|name| squash(name) == words)
        };
        self.families
            .iter()
            .find(named)
            .filter(|_| !words.is_empty())
    }
}

impl Pick {
    /// The recipe, read on demand.
    pub fn recipe(&self) -> Result<Recipe, Error> {
        Recipe::deserialize(&self.recipe).map_err(|e| Error::Catalog(e.to_string()))
    }
}

impl Family {
    /// The first readable pick that fits. `None` ignores gates.
    pub fn pick(&self, version: Option<&str>, bytes: u64) -> Result<(&Pick, Recipe), Miss> {
        let mut least: Option<u64> = None;
        for pick in &self.picks {
            if pick.needs.bytes > bytes {
                least = Some(least.map_or(pick.needs.bytes, |l| l.min(pick.needs.bytes)));
                continue;
            }
            // An old build asks to upgrade, never falls back.
            if !version.is_none_or(|v| pick.needs.runs_on(v)) {
                return Err(Miss::Version);
            }
            if let Ok(recipe) = pick.recipe() {
                return Ok((pick, recipe));
            }
        }
        least.map_or(Err(Miss::Version), |l| Err(Miss::Memory(l)))
    }
}

impl Needs {
    /// Whether tesserax `version` meets the `tesserax` gate.
    pub fn runs_on(&self, version: &str) -> bool {
        let gate = self.tesserax.trim().trim_start_matches(">=");
        match (triple(gate), triple(version)) {
            (Some(gate), Some(version)) => version >= gate,
            _ => false,
        }
    }
}

/// `major.minor.patch` as numbers.
fn triple(text: &str) -> Option<[u64; 3]> {
    let core = text.split(['-', '+']).next()?;
    let mut parts = core.split('.').map(|p| p.parse::<u64>().ok());
    let out = [parts.next()??, parts.next()??, parts.next()??];
    parts.next().is_none().then_some(out)
}

/// `text` as lower case words, without filler.
fn squash(text: &str) -> String {
    let lower = text.to_lowercase();
    let words = lower.split(|c: char| !c.is_alphanumeric() && c != '.');
    let kept: Vec<&str> = words
        .map(|w| w.trim_matches('.'))
        .filter(|w| !w.is_empty() && !FILLER.contains(w))
        .collect();
    kept.join(" ")
}

/// The body at `url`, with redirects followed.
pub(crate) fn fetch(url: &str) -> Result<String, Error> {
    let http = |e: ureq::Error| Error::Http(url.into(), e.to_string());
    let agent = tessera_http::client::builder()
        .timeout(Duration::from_secs(5))
        .build();
    let reply = agent.get(url).call().map_err(http)?;
    reply
        .into_string()
        .map_err(|e| Error::Http(url.into(), e.to_string()))
}

/// The body at `url`, or `None` on HTTP 404.
pub(crate) fn fetch_optional(url: &str) -> Result<Option<String>, Error> {
    let agent = tessera_http::client::builder()
        .timeout(Duration::from_secs(5))
        .build();
    match agent.get(url).call() {
        Ok(reply) => reply
            .into_string()
            .map(Some)
            .map_err(|e| Error::Http(url.into(), e.to_string())),
        Err(ureq::Error::Status(404, _)) => Ok(None),
        Err(e) => Err(Error::Http(url.into(), e.to_string())),
    }
}
