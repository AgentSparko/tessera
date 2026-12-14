//! `ask` and `chat`: answers from a text model.

use super::{Run, Sink, Task, Usage};
use crate::Error;
use crate::api::{Format, Model, Params, Refused, Step};
use std::borrow::Cow;
use std::sync::mpsc;
use tessera_chat::Message;

impl Model {
    /// The messages as one prompt, by the model's template.
    pub fn render(&self, messages: &[Message]) -> Result<String, Error> {
        let none = || Refused("the model has no chat template".into(), "messages");
        self.chat.as_ref().ok_or_else(none)?.render(messages, false)
    }

    /// The answer to `prompt`, each piece passed to `each`.
    pub fn answer(
        &self,
        prompt: &str,
        max_tokens: Option<usize>,
        format: Option<Format>,
        each: &mut dyn FnMut(&str),
    ) -> Result<String, Error> {
        self.answer_with((prompt, false), max_tokens, format, each)
    }

    /// As `answer`, for a prompt the chat template rendered.
    pub fn answer_chat(
        &self,
        prompt: &str,
        max_tokens: Option<usize>,
        format: Option<Format>,
        each: &mut dyn FnMut(&str),
    ) -> Result<String, Error> {
        self.answer_with((prompt, true), max_tokens, format, each)
    }

    fn answer_with(
        &self,
        (prompt, chat): (&str, bool),
        max_tokens: Option<usize>,
        format: Option<Format>,
        each: &mut dyn FnMut(&str),
    ) -> Result<String, Error> {
        let none = || Refused("the model does not generate text".into(), "model");
        let generator = self.generator.as_ref().ok_or_else(none)?;
        let ids = match chat {
            true => self.tokens.encode_chat(prompt)?,
            false => self.tokens.encode(prompt)?,
        };
        let room = self.info.context.saturating_sub(ids.len());
        if ids.is_empty() || room == 0 {
            return Err("the prompt does not fit the context".into());
        }
        let max_tokens = max_tokens.map_or(room, |n| n.min(room));
        let params = Params {
            max_tokens,
            format,
            ..Params::default()
        };
        let (mut answer, (sink, steps)) = (String::new(), mpsc::channel());
        generator.generate(ids, params, Box::new(move |step| sink.send(step).is_ok()))?;
        while let Ok(step) = steps.recv() {
            let (text, done) = match step {
                Step::Token { text, .. } | Step::Text { text, .. } => (text, false),
                Step::Done { text, .. } => (text, true),
                _ => continue,
            };
            each(&text);
            answer += &text;
            if done {
                return Ok(answer);
            }
        }
        Err("the engine stopped".into())
    }
}

/// Answer one prompt, from stdin if none.
#[derive(Task)]
#[task(kind = "generate")]
pub struct Ask {
    /// The most tokens in the answer.
    #[arg(value = "<n>")]
    pub max_tokens: Option<usize>,
    /// Flags the generate pipeline owns, passed to the load.
    #[arg(extra)]
    pub pipeline: Vec<String>,
    /// The prompt to answer.
    #[arg(positional)]
    pub prompt: String,
}

impl Run<&Model> for Ask {
    fn run(self, model: &Model, sink: &mut dyn Sink) -> Result<(), Error> {
        let raw = self.prompt.trim();
        if raw.is_empty() {
            return Err(Usage("ask needs a prompt".into()).into());
        }
        let aug = model
            .recall
            .as_ref()
            .map_or(Cow::Borrowed(raw), |r| r.augment_prompt(raw));
        let (prompt, each) = (aug.as_ref(), &mut |t: &str| sink.text(t));
        let marks = model.chat.as_ref().is_some_and(|c| c.marks_data());
        match model.render(&[Message::text("user", prompt)]) {
            Ok(text) => model.answer_chat(&text, self.max_tokens, None, each)?,
            Err(e) if marks => return Err(e),
            Err(_) => model.answer(prompt, self.max_tokens, None, each)?,
        };
        Ok(())
    }
}

/// Talk with the model, one line a turn.
#[derive(Task)]
#[task(kind = "generate")]
pub struct Chat {
    /// The most tokens in each answer.
    #[arg(value = "<n>")]
    pub max_tokens: Option<usize>,
    /// Flags the generate pipeline owns, passed to the load.
    #[arg(extra)]
    pub pipeline: Vec<String>,
}

impl Run<&Model> for Chat {
    fn run(self, model: &Model, sink: &mut dyn Sink) -> Result<(), Error> {
        let mut history = Vec::new();
        sink.model(&model.info.name);
        while let Some(line) = sink.turn() {
            if line.trim().is_empty() {
                break;
            }
            history.push(Message::text("user", line.trim()));
            let (mut each, mut msgs) = (|t: &str| sink.text(t), history.clone());
            if let Some(r) = &model.recall {
                r.augment_messages(&mut msgs);
            }
            let answer = model
                .render(&msgs)
                .and_then(|t| model.answer_chat(&t, self.max_tokens, None, &mut each));
            match answer {
                Ok(text) => history.push(Message::text("assistant", text.trim())),
                Err(e) => {
                    history.pop();
                    sink.note(&e.to_string());
                }
            }
        }
        Ok(())
    }
}
