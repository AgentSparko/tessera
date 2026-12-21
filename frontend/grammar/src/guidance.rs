//! Grammars through llguidance.

use crate::Error;
use llguidance::api::TopLevelGrammar;
use llguidance::{ParserFactory, token_bytes_from_tokenizer_json};
use std::collections::HashSet;
use std::sync::Arc;
use tessera_tokenize::hf::Hf;
use toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

/// The token tree and the tokenizer, in llguidance's types.
struct Env {
    trie: TokTrie,
    hf: Hf,
}

impl TokenizerEnv for Env {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        // Forced bytes may end inside a character.
        let valid = std::str::from_utf8(s).map_or_else(|e| e.valid_up_to(), |_| s.len());
        let (text, rest) = s.split_at(valid);
        let text = std::str::from_utf8(text).unwrap_or_default();
        let mut ids = self.hf.encode(text).unwrap_or_default();
        ids.extend(self.trie.greedy_tokenize(rest));
        ids
    }
}

/// One model's tokens, built once and shared.
pub struct Vocab {
    factory: ParserFactory,
    stops: Arc<[u32]>,
    specials: HashSet<String>,
    rows: usize,
}

impl Vocab {
    /// `rows` may exceed the tokenizer's ids. Masks clear the rest.
    pub fn new(tokenizer_json: &[u8], stops: &[u32], rows: usize) -> Result<Self, Error> {
        let json: serde_json::Value = serde_json::from_slice(tokenizer_json)?;
        let words = token_bytes_from_tokenizer_json(&json)?;
        let &eos = stops.first().ok_or("a grammar needs a stop id")?;
        if words.len() > rows || eos as usize >= words.len() {
            return Err(format!("{} tokens do not fit {rows} rows", words.len()).into());
        }
        let mut specials = HashSet::new();
        if let Some(added) = json.get("added_tokens").and_then(|v| v.as_array()) {
            for entry in added {
                if entry.get("special").and_then(|v| v.as_bool()) != Some(true) {
                    continue;
                }
                if let Some(content) = entry.get("content").and_then(|v| v.as_str()) {
                    specials.insert(content.to_string());
                }
            }
        }
        let info = TokRxInfo::new(words.len() as u32, eos);
        let env = Env {
            trie: TokTrie::from(&info, &words),
            hf: Hf::from_json(tokenizer_json)?,
        };
        let env: TokEnv = Arc::new(env);
        Ok(Self {
            factory: ParserFactory::new_simple(&env)?,
            stops: stops.into(),
            specials,
            rows,
        })
    }

    /// The `u32` words of one mask.
    pub fn words(&self) -> usize {
        self.rows.div_ceil(32)
    }

    /// Whether `token` is a special token.
    pub fn is_special(&self, token: &str) -> bool {
        self.specials.contains(token)
    }

    /// Ids for `bytes`, even when they end inside a character.
    pub fn tokenize(&self, bytes: &[u8]) -> Vec<u32> {
        self.factory.tok_env().tokenize_bytes(bytes)
    }

    /// Answers that match a JSON schema.
    pub fn schema(&self, schema: serde_json::Value) -> Result<Matcher, Error> {
        self.matcher(TopLevelGrammar::from_json_schema(schema))
    }

    /// Answers that are any JSON object.
    pub fn object(&self) -> Result<Matcher, Error> {
        self.schema(serde_json::json!({ "type": "object" }))
    }

    /// Answers that match a regular expression.
    pub fn regex(&self, rx: &str) -> Result<Matcher, Error> {
        self.matcher(TopLevelGrammar::from_regex(rx))
    }

    /// Answers that match a Lark grammar.
    pub fn lark(&self, grammar: &str) -> Result<Matcher, Error> {
        self.matcher(TopLevelGrammar::from_lark(grammar.to_string()))
    }

    fn matcher(&self, grammar: TopLevelGrammar) -> Result<Matcher, Error> {
        let parser = self.factory.create_parser(grammar)?;
        Ok(Matcher {
            inner: llguidance::Matcher::new(Ok(parser)),
            stops: self.stops.clone(),
            words: self.words(),
            subspan: false,
        })
    }
}

/// One answer's place in its grammar.
#[derive(Clone)]
pub struct Matcher {
    inner: llguidance::Matcher,
    stops: Arc<[u32]>,
    words: usize,
    subspan: bool,
}

impl Matcher {
    /// Excludes stop tokens from masks.
    pub fn without_eos(mut self) -> Self {
        self.subspan = true;
        self
    }

    /// The `u32` words of one mask.
    pub fn words(&self) -> usize {
        self.words
    }

    /// One bit per row, set where the next token fits.
    pub fn mask(&mut self, out: &mut [u32]) -> Result<(), Error> {
        if out.len() != self.words {
            return Err(format!("a mask holds {} words, not {}", self.words, out.len()).into());
        }
        let allowed = self.inner.compute_mask_or_eos()?;
        let bits = allowed.as_slice();
        out.fill(0);
        let n = bits.len().min(out.len());
        out[..n].copy_from_slice(&bits[..n]);
        // Bits past the token tree's end stay clear.
        let tokens = allowed.len();
        if let Some(word) = out.get_mut(tokens / 32) {
            *word &= (1u32 << (tokens % 32)) - 1;
        }
        out.iter_mut().skip(tokens / 32 + 1).for_each(|w| *w = 0);
        if self.subspan {
            for &s in self.stops.iter() {
                if let Some(word) = out.get_mut(s as usize / 32) {
                    *word &= !(1u32 << (s % 32));
                }
            }
        } else if allowed.is_allowed(self.stops[0]) {
            // The end token stands for every stop id.
            for &s in self.stops.iter() {
                out[s as usize / 32] |= 1 << (s % 32);
            }
        }
        Ok(())
    }

    /// Moves past `id`. A stop id ends the grammar.
    pub fn accept(&mut self, id: u32) -> Result<(), Error> {
        let id = if self.stops.contains(&id) {
            self.stops[0]
        } else {
            id
        };
        Ok(self.inner.consume_token(id)?)
    }

    /// Tokens the grammar forces next, already accepted.
    pub fn forced(&mut self) -> Vec<u32> {
        self.inner.consume_ff_tokens()
    }

    /// Whether the answer may end here.
    pub fn accepting(&mut self) -> bool {
        self.inner.is_accepting().unwrap_or(false)
    }

    /// Whether the grammar ended or failed. Every later token fails.
    pub fn stopped(&self) -> bool {
        self.inner.is_stopped()
    }
}
