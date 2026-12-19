//! Answers read from a step channel.

use super::{Sink, Step};
use crate::Error;
use std::sync::mpsc::{self, Receiver};

/// A sink, and the receiver of its steps.
pub(crate) fn channel() -> (Sink, Receiver<Step>) {
    let (tx, rx) = mpsc::channel();
    (Box::new(move |s| tx.send(s).is_ok()), rx)
}

/// The token ids and text of `steps`, read to `Done`.
pub(crate) fn collect(
    steps: Receiver<Step>,
    each: &mut dyn FnMut(&str),
) -> Result<(Vec<u32>, String), Error> {
    let (mut ids, mut all) = (Vec::new(), String::new());
    for step in steps {
        let (text, done) = match step {
            Step::Logprob(_) | Step::PromptLogprobs(_) | Step::Spec(_) => continue,
            Step::Token { id, text } => {
                ids.push(id);
                (text, false)
            }
            Step::Text { text, .. } => (text, false),
            Step::Done { text, .. } => (text, true),
            Step::Error { message, .. } => return Err(message.into()),
        };
        each(&text);
        all += &text;
        if done {
            return Ok((ids, all));
        }
    }
    Err("the engine stopped".into())
}
