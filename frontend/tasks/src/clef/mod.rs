//! Clef-2: a backbone and a schema head decide fields jointly.

mod record;
#[cfg(test)]
mod record_test;

use crate::Error;
use crate::api::{Decide, Decided, Record, Scored};
use crate::worker::{Words, Worker};
use record::{Encoded, refused};
use std::path::{Path, PathBuf};
use tessera_bundle::Overrides;
use tessera_bundle::family::clef_head::{self, Lexicon, pack_spans};
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::{
    Compute, Model, Pins, PleStore, Recipe, Row, Settings, StepRunner, Tensor, Wants,
};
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
    /// Backbone rows per prefill chunk.
    chunk_rows: usize,
}

impl Limits {
    fn read(config: &Overrides) -> Result<Self, Error> {
        let mut l = config
            .read("pipeline", None, |k| Limits {
                rows: k.or(&["rows"], 16384),
                fields: k.or(&["fields"], 64),
                options: k.or(&["options"], 512),
                chunk_rows: k.or(&["chunk_rows"], 4096),
            })
            .map_err(|e| format!("clef [config.pipeline]:\n{e}"))?;
        l.chunk_rows = l.chunk_rows.clamp(1, l.rows.max(1));
        Ok(l)
    }
}

pub struct Clef {
    tokenizer: Hf,
    backbone: StepRunner,
    ple: Option<PleStore>,
    head: Model,
    lexicon: Lexicon,
    limits: Limits,
}

/// Native GPU recipe with BF16 compute when on GPU.
fn recipe_for(pins: Pins, s: &Settings) -> Recipe {
    let compute = s.gpu().map_or(Compute::Exact, |_| Compute::Bf16);
    Recipe {
        pins: pins.default_native(),
        compute,
        ..Recipe::default()
    }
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
        let h = tessera_bundle::hidden_step(dir, [1, limits.rows as u64], config, None)?
            .ok_or("model has no hidden-state step graph")?;
        let (tokenizer, lexicon) = (Hf::open_dir(dir)?, Lexicon::open(dir)?);
        let bounds = [limits.rows, limits.fields, limits.options].map(|n| n as u64);
        let head = clef_head::open(dir, bounds, config)?;
        reading.finish();
        let (rec, n) = (recipe_for(h.pins, settings), h.graph.weights.len() as u32);
        let compiling = progress.step("compile", Unit::Items, None);
        let mut backbone = StepRunner::open(h.graph, limits.rows, &rec, settings)?;
        compiling.finish();
        h.weights
            .each_counted(progress, n, |_| None, |i, w| backbone.load_one(i, w))?;
        let ple = h.ple.map(PleStore::open).transpose()?;
        let hrec = recipe_for(head.pins, settings);
        let head = Model::open_loaded(head.graph, &hrec, settings, &head.weights, progress)?;
        Ok(Self {
            tokenizer,
            backbone,
            ple,
            head,
            lexicon,
            limits,
        })
    }

    /// The backbone's last hidden state of each prompt row.
    fn rows(&mut self, ids: &[u32]) -> Result<Tensor, Error> {
        let (n, chunk, mut all, mut width) = (ids.len(), self.limits.chunk_rows, Vec::new(), 0);
        for start in (0..n).step_by(chunk) {
            let (end, len) = ((start + chunk).min(n), (start + chunk).min(n) - start);
            let mut inputs = vec![
                Tensor::u32(vec![len], ids[start..end].to_vec()),
                Tensor::u32(vec![len], (start as u32..end as u32).collect()),
                Tensor::u32(vec![len], vec![0u32; len]),
            ];
            if let Some(ple) = &mut self.ple {
                let row = |at| Row {
                    slot: 0,
                    token: ids[at],
                    position: at as u32,
                };
                inputs.push(ple.fill(&(start..end).map(row).collect::<Vec<_>>(), len)?);
            }
            let hidden = self
                .backbone
                .run_step(0, &inputs, len, end - 1, 1, Wants::ALL)?
                .remove(0);
            let w = hidden.floats()?.len() / len;
            if start == 0 && end == n {
                return Ok(hidden.reshaped(vec![n, w]));
            }
            width = w;
            all.extend_from_slice(hidden.floats()?);
        }
        Ok(Tensor::f32(vec![n, width], all))
    }

    /// Every field's logits for `record`.
    pub fn decide(&mut self, record: &Record) -> Result<Decided, Error> {
        let l = self.limits;
        if record.fields.len() > l.fields {
            return Err(refused(format!("at most {} questions", l.fields)));
        }
        let tokens = |text: &str| self.tokenizer.encode_special(text);
        let Encoded { ids, fields } = record::encode(&tokens, record, l.rows)?;
        let options: usize = fields.iter().map(|f| f.options.len()).sum();
        if options > l.options {
            let msg = format!("at most {} options over all questions", l.options);
            return Err(refused(msg));
        }
        let n = ids.len();
        let rows = self.rows(&ids)?;
        let width = rows.floats()?.len() / n;
        let qs: Vec<_> = fields.iter().map(|f| f.question).collect();
        let spans: Vec<_> = fields.iter().flat_map(|f| f.options.clone()).collect();
        let (span_ids, pool_f, pool_o) = pack_spans(&qs, &spans);
        let mut lexical = Vec::with_capacity(options * width);
        for &(from, to) in &spans {
            lexical.extend(self.lexicon.mean(&ids[from..to])?);
        }
        let mut owner = Vec::with_capacity(options);
        for (i, f) in fields.iter().enumerate() {
            owner.resize(owner.len() + f.options.len(), i as u32);
        }
        let mut member = vec![OFF; fields.len() * options];
        for (o, &f) in owner.iter().enumerate() {
            member[f as usize * options + o] = 0.0;
        }
        let inputs = [
            rows,
            span_ids,
            Tensor::u32(vec![1], vec![(n - 1) as u32]),
            pool_f,
            pool_o,
            Tensor::f32(vec![options, width], lexical),
            Tensor::u32(vec![options], owner),
            Tensor::u32(vec![fields.len()], fields.iter().map(|f| f.kind).collect()),
            Tensor::f32(vec![fields.len(), options], member),
        ];
        let got = self.head.run(&inputs)?;
        let all = got[0].floats()?;
        let (mut at, mut out) = (0, Vec::with_capacity(fields.len()));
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

impl Words for Clef {
    fn words(&self) -> &Hf {
        &self.tokenizer
    }
}
