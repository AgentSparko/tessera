//! Clef-2: a backbone and a schema head decide fields jointly.

mod record;
#[cfg(test)]
mod record_test;

use crate::Error;
use crate::api::{Decide, Decided, Record, Scored, Tokens};
use record::{Encoded, refused};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tessera_bundle::Overrides;
use tessera_bundle::family::clef_head::{
    ClefLimits, ClefPool, ClefTimer, Lexicon, PREP_SECONDS, PreparedHead, REQUEST_SECONDS,
    prepare_head,
};
use tessera_engine::progress::Progress;
use tessera_engine::{Pins, Recipe, Settings};
use tessera_tokenize::hf::Hf;

/// Optional server overrides for opening Clef-2.
pub struct ClefLoad {
    pub manifest: Option<String>,
    pub weight_dtype: Option<String>,
    pub slots: Option<usize>,
    pub batch_rows: Option<usize>,
    pub recipe: Box<dyn FnOnce(Pins) -> Recipe + Send>,
}

struct Prep {
    tokenizer: Hf,
    lexicon: Lexicon,
    limits: ClefLimits,
}

type Ready = (Vec<u32>, Vec<Vec<String>>, PreparedHead);

impl Prep {
    fn prepare(&self, record: &Record) -> Result<Ready, Error> {
        let l = self.limits;
        if record.fields.len() > l.fields {
            return Err(refused(format!("at most {} questions", l.fields)));
        }
        let tokens = |text: &str| self.tokenizer.encode_special(text);
        let Encoded { ids, fields } = record::encode(&tokens, record, l.rows)?;
        let options: usize = fields.iter().map(|f| f.options.len()).sum();
        if options > l.options {
            return Err(refused(format!(
                "at most {} options over all questions",
                l.options
            )));
        }
        let questions: Vec<_> = fields.iter().map(|f| f.question).collect();
        let spans: Vec<_> = fields.iter().flat_map(|f| f.options.clone()).collect();
        let owner: Vec<u32> = (fields.iter().enumerate())
            .flat_map(|(i, f)| vec![i as u32; f.options.len()])
            .collect();
        let kinds: Vec<u32> = fields.iter().map(|f| f.kind).collect();
        let names = fields.into_iter().map(|f| f.names).collect();
        let head = prepare_head(&self.lexicon, &ids, &questions, &spans, &owner, &kinds)?;
        Ok((ids, names, head))
    }
}

fn finish(logits: Vec<f32>, names: Vec<Vec<String>>, tokens: usize) -> Decided {
    let (mut at, mut out) = (0, Vec::with_capacity(names.len()));
    for list in names {
        let next = at + list.len();
        out.push(Scored {
            names: list,
            logits: logits[at..next].to_vec(),
        });
        at = next;
    }
    Decided {
        fields: out,
        tokens,
    }
}

/// Clef-2 worker with caller-side prep and ragged GPU micro-batching.
pub struct ClefWorker {
    prep: Arc<Prep>,
    pool: ClefPool,
}

impl ClefWorker {
    /// Opens Clef-2 on a dedicated GPU thread.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        config: Overrides,
        load: ClefLoad,
        progress: Progress,
    ) -> Result<Self, Error> {
        let limits = ClefLimits::read(&config, load.slots, load.batch_rows)?;
        let tokenizer = Hf::open_dir(&dir)?;
        let lexicon = Lexicon::open_manifest(&dir, load.manifest.as_deref())?;
        let pool = ClefPool::open(
            dir,
            limits,
            load.manifest,
            load.weight_dtype,
            load.recipe,
            settings,
            config,
            progress,
        )?;
        let prep = Arc::new(Prep {
            tokenizer,
            lexicon,
            limits,
        });
        Ok(Self { prep, pool })
    }
}

impl Decide for ClefWorker {
    fn decide(&self, record: &Record) -> Result<Decided, Error> {
        let started = Instant::now();
        let _req = ClefTimer::from(&REQUEST_SECONDS, started);
        let flight = self.pool.enter();
        let (ids, names, head) = {
            let _prep = ClefTimer::from(&PREP_SECONDS, started);
            self.prep.prepare(record)?
        };
        let tokens = ids.len();
        let logits = self.pool.score(ids, head, flight)?;
        Ok(finish(logits, names, tokens))
    }
}

impl Tokens for ClefWorker {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        self.prep.tokenizer.encode_special(text)
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.prep.tokenizer.decode(ids)
    }
}
