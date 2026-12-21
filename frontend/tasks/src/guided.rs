//! Guides that hold answers to a format.

use crate::Error;
use crate::api::Format;
use std::sync::Arc;
use tessera_engine::{Allowed, Fault, Guide};
use tessera_tokenize::hf::Hf;

/// Grammar matcher over a bounded subspan without EOS.
pub trait Subspan: Send {
    fn allowed(&mut self) -> Result<Allowed, Fault>;
    fn forced(&mut self) -> Vec<u32>;
    fn accept(&mut self, id: u32) -> Result<(), Fault>;
    fn finished(&mut self) -> bool;
    fn fork(&self) -> Box<dyn Subspan>;
}

/// Makes one guide per answer, for one loaded model.
pub trait Guides: Send + Sync {
    /// A format the model cannot follow gives `Refused`.
    fn guide(&self, format: &Format) -> Result<Box<dyn Guide>, Error>;

    /// Token id when `token` is a tokenizer special token.
    fn special_id(&self, _token: &str) -> Option<u32> {
        None
    }

    /// Builds a subspan matcher from a Lark grammar.
    fn lark_subspan(
        &self,
        _grammar: &str,
        _stop_on_accept: bool,
    ) -> Result<Box<dyn Subspan>, Error> {
        Err("lark subspan is unavailable".into())
    }
}

#[cfg(feature = "guided")]
fn allowed_mask(matcher: &mut tessera_grammar::Matcher) -> Result<Allowed, Fault> {
    let mut bits = vec![0; matcher.words()];
    matcher.mask(&mut bits)?;
    Ok(Allowed::from_bits(bits))
}

#[cfg(feature = "guided")]
#[derive(Clone)]
struct GrammarGuide(tessera_grammar::Matcher);

#[cfg(feature = "guided")]
impl Guide for GrammarGuide {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        allowed_mask(&mut self.0)
    }

    fn forced(&mut self) -> Vec<u32> {
        self.0.forced()
    }

    fn accept(&mut self, id: u32) -> Result<(), Fault> {
        self.0.accept(id)
    }

    fn done(&self) -> bool {
        self.0.stopped()
    }

    /// Copies the parse state. Lexer caches stay shared.
    fn fork(&self) -> Option<Box<dyn Guide>> {
        Some(Box::new(self.clone()))
    }
}

#[cfg(feature = "guided")]
#[derive(Clone)]
struct GrammarSubspan {
    inner: tessera_grammar::Matcher,
    stop_on_accept: bool,
}

#[cfg(feature = "guided")]
impl Subspan for GrammarSubspan {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        allowed_mask(&mut self.inner)
    }

    fn forced(&mut self) -> Vec<u32> {
        self.inner.forced()
    }

    fn accept(&mut self, id: u32) -> Result<(), Fault> {
        self.inner.accept(id)
    }

    fn finished(&mut self) -> bool {
        if !self.inner.accepting() {
            return false;
        }
        if self.stop_on_accept {
            return true;
        }
        let mut bits = vec![0; self.inner.words()];
        self.inner.mask(&mut bits).is_ok() && bits.iter().all(|&w| w == 0)
    }

    fn fork(&self) -> Box<dyn Subspan> {
        Box::new(self.clone())
    }
}

#[cfg(feature = "guided")]
impl Guides for tessera_grammar::Vocab {
    fn guide(&self, format: &Format) -> Result<Box<dyn Guide>, Error> {
        let made = match format {
            Format::Object => self.object(),
            Format::Schema(schema) => self.schema(schema.clone()),
        };
        match made {
            Ok(matcher) => Ok(Box::new(GrammarGuide(matcher))),
            Err(e) => Err(Box::new(crate::api::Refused(
                e.to_string(),
                "response_format",
            ))),
        }
    }

    fn special_id(&self, token: &str) -> Option<u32> {
        if !self.is_special(token) {
            return None;
        }
        let ids = self.tokenize(token.as_bytes());
        (ids.len() == 1).then(|| ids[0])
    }

    fn lark_subspan(&self, grammar: &str, stop_on_accept: bool) -> Result<Box<dyn Subspan>, Error> {
        let inner = self.lark(grammar)?.without_eos();
        Ok(Box::new(GrammarSubspan {
            inner,
            stop_on_accept,
        }))
    }
}

/// Guides for a model's tokenizer, stop ids and mask words.
#[cfg(feature = "guided")]
pub fn guides(tokenizer: &Hf, stop: &[u32], words: usize) -> Result<Arc<dyn Guides>, Error> {
    let json = tokenizer.json()?;
    let vocab = tessera_grammar::Vocab::new(json.as_bytes(), stop, words * 32)?;
    Ok(Arc::new(vocab))
}

/// This build has no guides.
#[cfg(not(feature = "guided"))]
pub fn guides(_: &Hf, _: &[u32], _: usize) -> Result<Arc<dyn Guides>, Error> {
    Err("this build has no guided decoding: enable the `guided` feature".into())
}
