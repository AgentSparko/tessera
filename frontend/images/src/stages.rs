//! The text, flow and decoder stages of a picture pipeline.

use crate::flow::Lower;
use std::path::PathBuf;
use tessera_bundle::Overrides;
use tessera_engine::Settings;
use tessera_engine::progress::Progress;
use tessera_tasks::Error;

/// A diffusers repository, in Hugging Face's layout.
pub(crate) struct Repo<P> {
    pub(crate) dir: PathBuf,
    pub(crate) settings: Settings,
    pub(crate) config: Overrides,
    pub(crate) lower: Lower,
    /// Latent tokens a side, at most.
    pub(crate) largest: usize,
    /// The model's own pipeline settings.
    pub(crate) plan: P,
}

impl<P> Repo<P> {
    pub(crate) fn new(
        (dir, settings): (PathBuf, Settings),
        (config, lower): (Overrides, Lower),
        largest: usize,
        plan: P,
    ) -> Self {
        Self {
            dir,
            settings,
            config,
            lower,
            largest,
            plan,
        }
    }
}

/// Opens each stage of a picture pipeline.
pub(crate) trait Source {
    type Text;
    type Flow;
    type Pictures;
    fn text(&self, progress: &Progress) -> Result<Self::Text, Error>;
    fn flow(&self, progress: &Progress) -> Result<Self::Flow, Error>;
    /// The decoder for `grid` (`[height, width]`) tokens.
    fn pictures(&self, grid: [usize; 2], progress: &Progress) -> Result<Self::Pictures, Error>;
}

/// The stages of `S`. Offloaded stages drop after use.
pub(crate) struct Stages<S: Source> {
    pub(crate) source: S,
    text: Option<S::Text>,
    flow: Option<S::Flow>,
    pictures: Option<([usize; 2], S::Pictures)>,
    offload: bool,
}

/// Tokens in `grid`, checked against `largest` and `noise`.
pub(crate) fn rows(
    [h, w]: [usize; 2],
    largest: usize,
    noise: &[f32],
    width: usize,
) -> Result<usize, Error> {
    let max_side = largest.saturating_mul(2);
    let rows = (h > 0 && w > 0 && h <= max_side && w <= max_side)
        .then(|| h.checked_mul(w))
        .flatten()
        .filter(|&r| r <= largest.saturating_mul(largest) && noise.len() == r * width);
    rows.ok_or_else(|| format!("{} noise values for {h}x{w} tokens", noise.len()).into())
}

/// Runs `f` on the stage in `slot`, opened if empty.
fn using<T, R>(
    slot: &mut Option<T>,
    offload: bool,
    open: impl FnOnce() -> Result<T, Error>,
    f: impl FnOnce(&mut T) -> Result<R, Error>,
) -> Result<R, Error> {
    let mut stage = match slot.take() {
        Some(stage) => stage,
        None => open()?,
    };
    let out = f(&mut stage);
    if !offload {
        *slot = Some(stage);
    }
    out
}

impl<S: Source> Stages<S> {
    /// Loads the text and flow stages, unless `offload` is set.
    pub(crate) fn open(
        source: S,
        offload: bool,
        largest: usize,
        progress: &Progress,
    ) -> Result<Self, Error> {
        let counting = tessera_engine::sizer::counting();
        let mut stages = Self {
            source,
            text: None,
            flow: None,
            pictures: None,
            offload,
        };
        if !offload {
            stages.text = Some(stages.source.text(progress)?);
            stages.flow = Some(stages.source.flow(progress)?);
        } else if counting {
            drop(stages.source.text(progress)?);
            drop(stages.source.flow(progress)?);
        }
        if counting {
            drop(stages.source.pictures([largest; 2], progress)?);
        }
        Ok(stages)
    }

    pub(crate) fn text<R>(
        &mut self,
        f: impl FnOnce(&mut S::Text) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let open = || self.source.text(&Progress::default());
        using(&mut self.text, self.offload, open, f)
    }

    pub(crate) fn flow<R>(
        &mut self,
        f: impl FnOnce(&mut S::Flow) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let open = || self.source.flow(&Progress::default());
        using(&mut self.flow, self.offload, open, f)
    }

    /// Runs `f` on the decoder for `grid`.
    pub(crate) fn pictures<R>(
        &mut self,
        grid: [usize; 2],
        f: impl FnOnce(&mut S::Pictures) -> Result<R, Error>,
    ) -> Result<R, Error> {
        self.pictures = self.pictures.take().filter(|(held, _)| *held == grid);
        let open = || Ok((grid, self.source.pictures(grid, &Progress::default())?));
        using(&mut self.pictures, self.offload, open, |(_, p)| f(p))
    }
}
