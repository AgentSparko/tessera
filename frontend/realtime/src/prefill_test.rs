use crate::prefill::Prompt;
use tessera_chat::{Message, RenderOptions};
use tessera_tasks::Error;
use tessera_tasks::api::{Chat, LiveSequence, Params, Sink};

/// Bytes as tokens. Lines are `role:text`.
pub(crate) struct Bytes;
impl Chat for Bytes {
    fn render_options(&self, messages: &[Message], _: &RenderOptions) -> Result<String, Error> {
        let line = |m: &Message| format!("{}:{}\n", m.role, m.content.as_deref().unwrap_or(""));
        Ok(messages.iter().map(line).collect())
    }
    fn marks_data(&self) -> bool {
        true
    }
}

#[derive(Default)]
pub(crate) struct Live(
    Vec<String>,
    bool,
    Option<std::sync::mpsc::Sender<(Vec<u32>, Sink)>>,
);
impl Live {
    pub(crate) fn with_tx(tx: std::sync::mpsc::Sender<(Vec<u32>, Sink)>) -> Self {
        Self(Vec::new(), false, Some(tx))
    }
}
impl LiveSequence for Live {
    fn set(&mut self, ids: Vec<u32>) -> Result<usize, Error> {
        self.0.push(ids.iter().map(|&i| i as u8 as char).collect());
        Ok(ids.len())
    }
    fn peek(&mut self, ids: Vec<u32>) -> Result<Vec<f32>, Error> {
        self.0.push(format!("peek {ids:?}"));
        (!self.1).then(|| vec![0.5]).ok_or("peek failed".into())
    }
    fn mark(&mut self) -> Result<(), Error> {
        self.0.push("mark".into());
        Ok(())
    }
    fn rewind(&mut self) -> Result<(), Error> {
        self.0.push("rewind".into());
        Ok(())
    }
    fn generate(&mut self, _: Params, sink: Sink) -> Result<(), Error> {
        let tx = self.2.as_ref().ok_or("unused")?;
        tx.send((Vec::new(), sink)).map_err(|_| "stopped".into())
    }
    fn cancel(&mut self) -> Result<(), Error> {
        Ok(())
    }
}

#[test]
fn score_marks_stable() {
    let mut prompt = Prompt {
        chat: &Bytes,
        tokens: &crate::realtime_test::Mock(false),
        history: &mut Vec::new(),
        instructions: None,
        tools: &[],
        context: 1000,
    };
    let mut live = Live::default();
    assert_eq!(prompt.score(&mut live, " ab cd ").unwrap(), Some(0.5));
    assert_eq!(live.0, ["user:ab", "mark", "user:ab cd", "peek [10]"]);
    live.1 = true;
    assert!(prompt.score(&mut live, " ab cd ").is_err());
    assert_eq!(live.0.last().unwrap(), "rewind");
}
