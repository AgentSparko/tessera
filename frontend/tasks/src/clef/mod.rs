//! Clef-2: a backbone and a schema head decide fields jointly.

mod record;
#[cfg(test)]
mod record_test;

use crate::Error;
use crate::api::{Decide, Decided, Record, Scored, Tokens};
use crate::worker::Worker;
use record::{Encoded, refused};
use std::path::{Path, PathBuf};
use tessera_bundle::Overrides;
use tessera_bundle::family::clef_head::{self, Lexicon};
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::{Model, PleStore, Recipe, Row, Settings, Tensor};
use tessera_tokenize::hf::Hf;

/// Scores added to options a field does not own.
const OFF: f32 = -1e30;

/// The recipe's `[config.pipeline]` bounds on one record.
#[derive(Clone, Copy)]
struct Limits {
    /// Prompt tokens, the state cut to fit.
    rows: usize,
    fields: usize,
    /// Options over all fields.
    options: usize,
}

impl Limits {
    fn read(config: &Overrides) -> Result<Self, Error> {
        let read = config.read("pipeline", None, |k| Limits {
            rows: k.or(&["rows"], 16384),
            fields: k.or(&["fields"], 64),
            options: k.or(&["options"], 512),
        });
        read.map_err(|e| format!("clef [config.pipeline]:\n{e}").into())
    }
}

pub struct Clef {
    tokenizer: Hf,
    backbone: Model,
    ple: Option<PleStore>,
    head: Model,
    lexicon: Lexicon,
    limits: Limits,
}

/// `spans` as rows that each hold their span's mean.
fn pools(spans: &[(usize, usize)], rows: usize) -> Tensor {
    let mut out = vec![0.0f32; spans.len() * rows];
    for (row, &(from, to)) in out.chunks_mut(rows).zip(spans) {
        row[from..to].fill(1.0 / (to - from) as f32);
    }
    Tensor::f32(vec![spans.len(), rows], out)
}

impl Clef {
    /// Loads the backbone and head in `dir` where `settings` say.
    pub fn open(
        dir: &Path,
        settings: &Settings,
        config: &Overrides,
        progress: &Progress,
    ) -> Result<Self, Error> {
        let limits = Limits::read(config)?;
        let reading = progress.step("read model", Unit::Items, None);
        let sizes = [1, limits.rows as u64];
        let h = tessera_bundle::hidden(dir, sizes, config)?;
        let tokenizer = Hf::open_dir(dir)?;
        let lexicon = Lexicon::open(dir)?;
        let bounds = [limits.rows, limits.fields, limits.options].map(|n| n as u64);
        let head = clef_head::open(dir, bounds, config)?;
        reading.finish();
        let recipe = Recipe {
            pins: h.pins,
            ..Recipe::default()
        };
        let count = h.graph.weights.len() as u32;
        let compiling = progress.step("compile", Unit::Items, None);
        let mut backbone = Model::open(h.graph, &recipe, settings)?;
        compiling.finish();
        h.weights
            .each_counted(progress, count, |_| None, |at, w| backbone.load_one(at, w))?;
        let ple = h.ple.map(PleStore::open).transpose()?;
        let recipe = Recipe {
            pins: head.pins,
            ..Recipe::default()
        };
        let head = Model::open_loaded(head.graph, &recipe, settings, &head.weights, progress)?;
        Ok(Self {
            tokenizer,
            backbone,
            ple,
            head,
            lexicon,
            limits,
        })
    }

    pub fn tokenizer(&self) -> &Hf {
        &self.tokenizer
    }

    /// The backbone's last hidden state of each prompt row.
    fn rows(&mut self, ids: &[u32]) -> Result<Tensor, Error> {
        let n = ids.len();
        let mut inputs = vec![
            Tensor::u32(vec![1, n], ids.to_vec()),
            Tensor::u32(vec![1, n], (0..n as u32).collect()),
        ];
        if let Some(ple) = &mut self.ple {
            let rows: Vec<Row> = ids
                .iter()
                .enumerate()
                .map(|(at, &token)| Row {
                    slot: 0,
                    token,
                    position: at as u32,
                })
                .collect();
            let table = ple.fill(&rows, n)?;
            let width = table.floats()?.len() / n;
            inputs.push(table.reshaped(vec![1, n, width]));
        }
        let mut got = self.backbone.run(&inputs)?;
        let hidden = got.remove(0);
        let width = hidden.floats()?.len() / n;
        Ok(hidden.reshaped(vec![n, width]))
    }

    /// Every field's logits for `record`.
    pub fn decide(&mut self, record: &Record) -> Result<Decided, Error> {
        let limits = self.limits;
        if record.fields.len() > limits.fields {
            return Err(refused(format!("at most {} questions", limits.fields)));
        }
        let tokens = |text: &str| self.tokenizer.encode_special(text);
        let Encoded { ids, fields } = record::encode(&tokens, record, limits.rows)?;
        let options: usize = fields.iter().map(|f| f.options.len()).sum();
        if options > limits.options {
            return Err(refused(format!(
                "at most {} options over all questions",
                limits.options
            )));
        }
        let n = ids.len();
        let rows = self.rows(&ids)?;
        let width = rows.floats()?.len() / n;
        let questions: Vec<_> = fields.iter().map(|f| f.question).collect();
        let spans: Vec<_> = fields.iter().flat_map(|f| f.options.clone()).collect();
        let mut lexical = Vec::with_capacity(options * width);
        for &(from, to) in &spans {
            lexical.extend(self.lexicon.mean(&ids[from..to])?);
        }
        let owner: Vec<u32> = (fields.iter().enumerate())
            .flat_map(|(i, f)| vec![i as u32; f.options.len()])
            .collect();
        let mut member = vec![OFF; fields.len() * options];
        for (o, &f) in owner.iter().enumerate() {
            member[f as usize * options + o] = 0.0;
        }
        let mut last = vec![0.0f32; n];
        last[n - 1] = 1.0;
        let inputs = [
            rows,
            pools(&questions, n),
            pools(&spans, n),
            Tensor::f32(vec![1, n], last),
            Tensor::f32(vec![options, width], lexical),
            Tensor::u32(vec![options], owner),
            Tensor::u32(vec![fields.len()], fields.iter().map(|f| f.kind).collect()),
            Tensor::f32(vec![fields.len(), options], member),
        ];
        let got = self.head.run(&inputs)?;
        let all = got[0].floats()?;
        let mut at = 0;
        let mut out = Vec::with_capacity(fields.len());
        for f in fields {
            let next = at + f.options.len();
            out.push(Scored {
                names: f.names,
                logits: all[at..next].to_vec(),
            });
            at = next;
        }
        Ok(Decided {
            fields: out,
            tokens: n,
        })
    }
}

impl Worker<Clef> {
    /// Opens Clef-2 on a new thread.
    pub fn open(
        dir: PathBuf,
        settings: Settings,
        config: Overrides,
        progress: Progress,
    ) -> Result<Self, Error> {
        Worker::spawn(move || {
            let clef = Clef::open(&dir, &settings, &config, &progress)?;
            progress.note("clef loaded");
            Ok(clef)
        })
    }
}

impl Decide for Worker<Clef> {
    fn decide(&self, record: &Record) -> Result<Decided, Error> {
        let record = record.clone();
        self.run(move |c| c.decide(&record))?
    }
}

impl Tokens for Worker<Clef> {
    fn encode(&self, text: &str) -> Result<Vec<u32>, Error> {
        let text = text.to_string();
        self.run(move |c| c.tokenizer().encode_special(&text))?
    }

    fn decode(&self, ids: &[u32]) -> String {
        let ids = ids.to_vec();
        self.run(move |c| c.tokenizer().decode(&ids))
            .unwrap_or_default()
    }
}
