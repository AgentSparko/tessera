//! Prompts as a decoder's residual rows, as FLUX.2 reads text.

use crate::Error;
use std::path::Path;
use tessera_bundle::Overrides;
use tessera_bundle::taps::tapped;
use tessera_chat::{Message, Template};
use tessera_engine::progress::{Progress, Unit};
use tessera_engine::{Model, Recipe, Settings, Tensor};
use tessera_tokenize::hf::Hf;

pub struct Features {
    model: Model,
    tokenizer: Hf,
    template: Template,
    pad: u32,
    /// The most rows per prompt, pads included.
    rows: usize,
    /// Round each prompt up to this many rows, else `rows`.
    pub multiple: Option<usize>,
    /// The position every pad row takes, else its row index.
    pub pad_position: Option<u32>,
}

impl Features {
    /// The model and tokenizer dirs, sized for one launch.
    pub fn open(
        dirs: [&Path; 2],
        settings: &Settings,
        layers: &[u64],
        [seqs, rows]: [usize; 2],
        config: &Overrides,
        progress: &Progress,
    ) -> Result<Self, Error> {
        let reading = progress.step("read model", Unit::Items, None);
        let t = tapped(dirs, [seqs as u64, rows as u64], layers, config)?;
        reading.finish();
        let recipe = Recipe {
            pins: t.pins,
            ..Recipe::default()
        };
        let count = t.graph.weights.len() as u32;
        let compiling = progress.step("compile", Unit::Items, None);
        let mut model = Model::open(t.graph, &recipe, settings)?;
        compiling.finish();
        t.weights
            .each_counted(progress, count, |_| None, |at, w| model.load_one(at, w))?;
        Ok(Self {
            model,
            tokenizer: t.tokenizer,
            template: Template::load(dirs[1])?.ok_or("no chat template")?,
            pad: t.pad,
            rows,
            multiple: None,
            pad_position: None,
        })
    }

    /// The prompt as a user turn, without thinking.
    pub fn ids(&self, prompt: &str) -> Result<Vec<u32>, Error> {
        let message = Message::text("user", prompt);
        let text = self.template.render(&[message], false)?;
        let mut ids = self.tokenizer.encode_special(&text)?;
        ids.truncate(self.rows);
        Ok(ids)
    }

    /// Each prompt's rows, padded. Pads read only the prompt.
    pub fn encode(&mut self, prompts: &[&str]) -> Result<Vec<Vec<f32>>, Error> {
        let ids = prompts.iter().map(|p| self.ids(p));
        let ids: Vec<Vec<u32>> = ids.collect::<Result<_, _>>()?;
        let Some(multiple) = self.multiple else {
            return self.run(&ids, self.rows);
        };
        let mut out = Vec::new();
        for one in ids {
            let rows = window(one.len(), multiple).min(self.rows);
            out.extend(self.run(&[one], rows)?);
        }
        Ok(out)
    }

    fn run(&mut self, prompts: &[Vec<u32>], rows: usize) -> Result<Vec<Vec<f32>>, Error> {
        let pad = (self.pad, self.pad_position);
        let inputs = layout(prompts, rows, pad);
        let n = prompts.len();
        let out = self.model.run(&inputs)?[0].floats()?.to_vec();
        Ok(out.chunks(out.len() / n).map(<[f32]>::to_vec).collect())
    }
}

/// `len` rounded up to a multiple.
pub(crate) fn window(len: usize, multiple: usize) -> usize {
    len.max(1).div_ceil(multiple) * multiple
}

/// Tokens, positions and key lists, `rows` a prompt.
pub(crate) fn layout(
    prompts: &[Vec<u32>],
    rows: usize,
    (pad, at): (u32, Option<u32>),
) -> [Tensor; 3] {
    let (mut tokens, mut lists, mut positions) = (Vec::new(), Vec::new(), Vec::new());
    for ids in prompts {
        let len = ids.len().max(1);
        tokens.extend(ids.iter().copied().chain(std::iter::repeat(pad)).take(rows));
        for row in 0..rows {
            let last = row.min(len - 1);
            lists.extend((0..rows).map(|j| if j <= last { j as u32 } else { rows as u32 }));
            positions.push(at.filter(|_| row >= len).unwrap_or(row as u32));
        }
    }
    let n = prompts.len();
    [
        Tensor::u32(vec![n, rows], tokens),
        Tensor::u32(vec![n, rows], positions),
        Tensor::u32(vec![n, rows, rows], lists),
    ]
}
