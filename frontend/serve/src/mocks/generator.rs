//! Answers for `/v1/completions` and `/v1/chat/completions`.

use std::sync::Mutex;
use tessera_tasks::Error;
use tessera_tasks::api::{Finish, Format, Generator, Params, Read, Refused, Score, Sink, Step};

/// Answers "hello" in two tokens, or custom `pieces`.
#[derive(Default)]
pub struct MockGenerator {
    /// The params of the last answer.
    pub asked: Mutex<Option<Params>>,
    /// The prompt of the last answer.
    pub prompt: Mutex<Vec<u32>>,
    /// Custom output chunks, with the last sent in `Done`.
    pub pieces: Vec<String>,
    /// Optional vision tower name for `/v1/models` card tests.
    pub vision_model: Option<&'static str>,
    /// Finish reason emitted on `Step::Done` (defaults to `Finish::Stop`).
    pub finish: Option<Finish>,
    /// Optional speculative stats emitted before `Step::Done`.
    pub spec: Option<tessera_engine::SpecStats>,
}

impl MockGenerator {
    /// Answers `pieces`, the last sent in `Done`.
    pub(crate) fn saying(pieces: &[&str]) -> Self {
        let pieces = pieces.iter().map(|&p| p.into()).collect();
        Self {
            pieces,
            ..Self::default()
        }
    }

    /// Takes the params of the last answer.
    pub(crate) fn took(&self) -> Params {
        self.asked.lock().unwrap().take().unwrap()
    }
}

impl Generator for MockGenerator {
    fn vision_model(&self) -> Option<&'static str> {
        self.vision_model
    }

    fn prepare_visual(
        &self,
        prompt: Vec<u32>,
        _images: &[Vec<u8>],
    ) -> Result<(Vec<u32>, tessera_engine::VisualPrompt), Error> {
        if self.vision_model.is_none() {
            return Err("this model has no vision tower".into());
        }
        Ok((prompt, tessera_engine::VisualPrompt::default()))
    }

    fn generate_visual(
        &self,
        prompt: Vec<u32>,
        visual: Option<tessera_engine::VisualPrompt>,
        params: Params,
        sink: Sink,
    ) -> Result<(), Error> {
        if visual.is_some() && self.vision_model.is_none() {
            return Err("this model has no vision tower".into());
        }
        self.generate(prompt, params, sink)
    }

    fn generate(&self, prompt: Vec<u32>, params: Params, mut sink: Sink) -> Result<(), Error> {
        // Schemas that are not objects are refused, as llguidance does.
        if let Some(Format::Schema(schema)) = &params.format
            && !schema.is_object()
        {
            return Err(Box::new(Refused(
                "a schema is an object".into(),
                "response_format",
            )));
        }
        *self.asked.lock().unwrap() = Some(params);
        *self.prompt.lock().unwrap() = prompt;
        let finish = self.finish.unwrap_or(Finish::Stop);
        let (text, finish, tokens, cached) = if let Some((last, head)) = self.pieces.split_last() {
            for (i, piece) in head.iter().enumerate() {
                sink(token(i as u32 + 1, piece));
            }
            (last.clone(), finish, self.pieces.len(), 0)
        } else {
            sink(token(1, "he"));
            sink(token(2, ""));
            ("llo".into(), Finish::Stop, 2, 3)
        };
        if let Some(spec) = &self.spec {
            sink(Step::Spec(spec.clone()));
        }
        sink(Step::Done {
            text,
            finish,
            tokens,
            cached,
        });
        Ok(())
    }
}

impl Score for MockGenerator {
    /// Each read's logits favor its last id.
    fn score(&self, _prompt: Vec<u32>, reads: Vec<Read>) -> Result<Vec<Vec<f32>>, Error> {
        let rising = |r: &Read| (0..r.ids.len()).map(|i| i as f32).collect();
        Ok(reads.iter().map(rising).collect())
    }
}

/// A token step.
pub(crate) fn token(id: u32, text: &str) -> Step {
    let text = text.into();
    Step::Token { id, text }
}

/// A `Stop` end after `tokens`, with nothing cached.
pub(crate) fn done(text: &str, tokens: usize) -> Step {
    let (text, finish, cached) = (text.into(), Finish::Stop, 0);
    Step::Done {
        text,
        finish,
        tokens,
        cached,
    }
}

/// Sends `steps` until the sink stops. `guides` answers `supports_guides`.
pub(crate) struct StepsMock {
    pub(crate) steps: Vec<Step>,
    pub(crate) guides: bool,
}

impl Generator for StepsMock {
    fn supports_guides(&self) -> bool {
        self.guides
    }

    fn generate(&self, _: Vec<u32>, _: Params, mut sink: Sink) -> Result<(), Error> {
        for step in &self.steps {
            if !sink(step.clone()) {
                break;
            }
        }
        Ok(())
    }
}

/// Emits one step, then keeps `Sink` alive without sending `Done`.
pub(crate) struct HoldMock(pub(crate) Step, pub(crate) Mutex<Option<Sink>>);
impl Generator for HoldMock {
    fn supports_guides(&self) -> bool {
        false
    }
    fn generate(&self, _: Vec<u32>, _: Params, mut s: Sink) -> Result<(), Error> {
        s(self.0.clone());
        *self.1.lock().unwrap() = Some(s);
        Ok(())
    }
}
