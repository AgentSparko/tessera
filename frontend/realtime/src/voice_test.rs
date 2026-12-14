use crate::voice::{Clauser, Pace};
use std::collections::VecDeque;
use std::time::Duration;
use tessera_tasks::Error;
use tessera_tasks::api::*;

pub(crate) struct Engine;

struct Clauses(bool);

impl SpeechClauses for Clauses {
    fn say(&mut self, text: &str, mut sink: SpeechSink) -> Result<(), Error> {
        assert_eq!(text, text.trim());
        if self.0 {
            return Err("closed".into());
        }
        let pcm: Vec<u8> = (0..4410i16).flat_map(|i| (i * 3).to_le_bytes()).collect();
        sink(SpeechStep::Chunk(SpeechChunk {
            frames: 1,
            pcm,
            codes: Vec::new(),
        }));
        sink(SpeechStep::Done {
            finish: Finish::Stop,
            frames: 1,
        });
        Ok(())
    }

    fn cancel(&mut self) {
        self.0 = true;
    }
}

impl Speech for Engine {
    fn info(&self) -> SpeechInfo {
        SpeechInfo {
            sample_rate: 44_100,
            codebooks: 1,
            frame_samples: 4410,
            eos_token: 0,
            semantic_start: 0,
            max_prompt_rows: 0,
            model: "mock",
        }
    }

    fn synthesize(
        &self,
        _: Vec<i32>,
        _: usize,
        _: SpeechParams,
        _: SpeechSink,
    ) -> Result<(), Error> {
        Err("unused".into())
    }

    fn open_clauses(
        &self,
        _: Option<&str>,
        _: SpeechParams,
    ) -> Result<Box<dyn SpeechClauses>, Error> {
        Ok(Box::new(Clauses(false)))
    }
}

#[test]
fn clause_boundaries() {
    let mut split = Clauser::default();
    let mut q = VecDeque::new();
    split.push("one two three four sev", &mut q);
    split.push("en, for 3.5 dollars; ok?", &mut q);
    assert_eq!(q, ["one two three four", " seven, for 3.5 dollars;"]);
    assert_eq!(split.finish(), (" ok?".into(), true));
    let mut split = Clauser::default();
    split.push("  ...", &mut q);
    assert_eq!(split.finish(), ("  ...".into(), false));
}

#[test]
fn held_playback_clock() {
    let t0 = Duration::ZERO;
    let ms = Duration::from_millis;
    let mut pace = Pace::default();
    pace.hold(t0);
    pace.add(t0, ms(100));
    pace.add(t0 + ms(40), ms(100));
    assert_eq!(pace.lead(t0 + ms(500)), ms(200));
    pace.release(t0 + ms(500));
    assert_eq!(pace.lead(t0 + ms(600)), ms(100));
    assert_eq!(pace.lead(t0 + ms(800)), Duration::ZERO);
}
