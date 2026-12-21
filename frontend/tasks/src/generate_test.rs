use crate::Error;
use crate::api::{Finish, Format, Generator, Params, Refused, Step, ToolChoice, channel, collect};
use crate::generate::{Generate, Queued, STRICT_BYPASSED, Steer};
use crate::guided::Guides;
use crate::scopes::{think_limit, think_phase};
use std::sync::{Arc, Mutex, mpsc};
use tessera_chat::ResponseParser;
use tessera_engine::{Event, Guide, Prefix, Reason, ThinkLimit, ThinkPhase, TokenSeq};
use tessera_tokenize::hf::Hf;

/// A tokenizer with the one word `a`.
const TINY: &[u8] = br#"{"model": {"type": "WordLevel", "vocab": {"a": 0}, "unk_token": "a"}}"#;

struct Open;

impl Guides for Open {
    fn guide(&self, _: &Format) -> Result<Box<dyn Guide>, Error> {
        Ok(Box::new(Prefix(Vec::new())))
    }
}

fn make_queued(file: &[u8], steer: Steer, jobs: mpsc::Sender<crate::generate::Job>) -> Queued {
    Queued {
        generate: Arc::new(Generate {
            tokenizer: Hf::from_json(file).unwrap(),
            template: None,
            response: None,
            stop: Vec::new(),
            steer,
            sampling: false,
            vision: None,
            audio: None,
            loop_guard: None,
        }),
        jobs: Mutex::new(jobs),
        sent: None,
        live: None,
        speech_start: None,
    }
}

/// Queues `params` and drops the steps.
fn ask(queued: &Queued, tokens: Vec<u32>, params: Params) -> Result<(), Error> {
    queued.generate(tokens, params, Box::new(|_| true))
}

/// The request field that refuses `params`.
fn refused(queued: &Queued, params: Params) -> &'static str {
    let error = ask(queued, vec![0], params).unwrap_err();
    error.downcast_ref::<Refused>().unwrap().1
}

/// Thinking params with room for 40 tokens.
fn thinking(thinking_budget: Option<u32>) -> Params {
    Params {
        max_tokens: 40,
        starts_thinking: true,
        thinking_budget,
        ..Params::default()
    }
}

type Change = fn(&mut Params);

fn done(tokens: usize, cached: usize) -> Step {
    Step::Done {
        text: String::new(),
        finish: Finish::Stop,
        tokens,
        cached,
    }
}

/// An answer needs `Done`. A closed channel is an error.
#[test]
fn collect_needs_done() {
    for ends in [false, true] {
        let (mut sink, steps) = channel();
        let text = "a".to_string();
        assert!(sink(Step::Token { id: 3, text }));
        if ends {
            sink(done(1, 0));
        }
        drop(sink);
        let got = collect(steps, &mut |_| {}).map_err(|e| e.to_string());
        let want = (vec![3], "a".to_string());
        assert_eq!(got, ends.then_some(want).ok_or("the engine stopped".into()));
    }
}

#[test]
fn speculative_engine_gate() {
    let (jobs, queue) = mpsc::channel();
    let solo = make_queued(TINY, Steer::Guided(Some(Arc::new(Open))), jobs.clone());
    let b = &make_queued(TINY, Steer::Unguided("batched speculative decoding"), jobs);
    assert!(
        solo.supports_guides()
            && solo.supports_guided_formats()
            && !crate::api::Chat::has_template(&*solo.generate)
    );
    assert!(!b.supports_guides() && !b.supports_guided_formats());
    let with = |f: Change| {
        let mut p = Params::default();
        f(&mut p);
        p
    };
    let format: Change = |p| {
        p.format = Some(Format::Object);
        p.penalties.presence = 0.5;
    };
    ask(&solo, vec![0], with(format)).unwrap();
    ask(b, vec![0], with(|p| p.logprobs = Some(2))).unwrap();
    assert!(queue.try_recv().unwrap().request.guide.is_some());
    let cases: [(&Queued, Change, &str); 8] = [
        (b, format, "response_format"),
        (b, |p| p.penalties.presence = 0.5, "presence_penalty"),
        (b, |p| p.penalties.frequency = 0.5, "frequency_penalty"),
        (b, |p| p.penalties.repetition = 1.1, "repetition_penalty"),
        (b, |p| p.min_tokens = 4, "min_tokens"),
        (b, |p| p.tool_choice = ToolChoice::Required, "tool_choice"),
        (&solo, |p| p.sampling.temperature = 0.8, "temperature"),
        (
            &solo,
            |p| p.sampling.think_temperature = Some(0.9),
            "think_temperature",
        ),
    ];
    for (queued, change, field) in cases {
        assert_eq!(refused(queued, with(change)), field);
    }
    check_stop_token_identity();
}

fn check_stop_token_identity() {
    let file = r#"{"model":{"type":"WordLevel","vocab":{"preface ":0,"<think>é":1},"unk_token":"preface "},"decoder":{"type":"Fuse"}}"#.as_bytes();
    let (jobs, queue) = mpsc::channel();
    let queued = make_queued(file, Steer::Guided(None), jobs);
    assert!(queued.supports_guides() && !queued.supports_guided_formats());
    let (sink, rx) = channel();
    let params = Params {
        stop: vec!["ZZ".into()],
        ..Params::default()
    };
    queued.generate(vec![0], params, sink).unwrap();
    let (_, mut engine_sink) = queue.recv().unwrap().into_parts();
    assert!(engine_sink(Event::Spec {
        drafted: 4,
        accepted: 2,
    }));
    assert!(engine_sink(Event::Token(0)));
    assert!(engine_sink(Event::Token(1)));
    assert!(!engine_sink(Event::Done(Reason::Stop)));
    let steps: Vec<Step> = rx.try_iter().collect();
    let mut want_spec = tessera_engine::SpecStats::default();
    want_spec.record(4, 2);
    let text = |token, t: &str| Step::Text {
        token,
        text: t.into(),
    };
    assert_eq!(
        steps,
        vec![
            text(1, "preface"),
            text(1, " "),
            text(2, "<think>"),
            text(2, "é"),
            Step::Spec(want_spec),
            done(2, 0),
        ]
    );
}

/// Thinking limits and phases accept up to four-token markers.
#[test]
fn think_limit_markers() {
    let vocab = r#"{"model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0,"<think>":1,"</think>":2,"<|open|>":3,"<|close|>":4,"think":5,"<|sep|>":6}},"pre_tokenizer":{"type":"WhitespaceSplit"}}"#;
    let cfg =
        r#"{"response_template":{"fields":{"thinking":{"open":"<think>","close":"</think>"}}}}"#;
    let tok = Hf::from_json(vocab.as_bytes()).unwrap();
    let p = ResponseParser::from_config(cfg).unwrap();
    let params = Params {
        thinking_budget: Some(0),
        starts_thinking: true,
        ..Params::default()
    };
    let limit = |open, close| ThinkLimit {
        open,
        close,
        budget: 0,
        inside: true,
    };
    let free = think_limit(p.as_ref(), &tok, &Params::default());
    assert_eq!(free.unwrap(), None);
    let mut phase_params = Params {
        starts_thinking: true,
        ..Params::default()
    };
    phase_params.sampling.think_temperature = Some(0.9);
    let free = think_phase(p.as_ref(), &tok, &Params::default());
    assert_eq!(free.unwrap(), None);
    // 3-token XTML-style markers are accepted (up to 4 tokens).
    let xtml_cfg = r#"{"response_template":{"fields":{"thinking":{"open":"<|open|> think <|sep|>","close":"<|close|> think <|sep|>"}}}}"#;
    let xtml_p = ResponseParser::from_config(xtml_cfg).unwrap();
    let xtml_open = TokenSeq::from_slice(&[3, 5, 6]).unwrap();
    let xtml_close = TokenSeq::from_slice(&[4, 5, 6]).unwrap();
    for (parser, open, close) in [
        (&p, TokenSeq::one(1), TokenSeq::one(2)),
        (&xtml_p, xtml_open, xtml_close),
    ] {
        let got = think_limit(parser.as_ref(), &tok, &params).unwrap();
        assert_eq!(got, Some(limit(open, close)));
        let inside = true;
        let got = think_phase(parser.as_ref(), &tok, &phase_params).unwrap();
        assert_eq!(
            got,
            Some(ThinkPhase {
                open,
                close,
                inside
            })
        );
    }
    // Markers exceeding 4 tokens are still refused.
    let long = ResponseParser::from_config(&cfg.replace("</think>", "</think> a a a a")).unwrap();
    for parser in [None, long.as_ref()] {
        let refused = think_limit(parser, &tok, &params).unwrap_err();
        assert_eq!(refused.1, "thinking_budget");
        let refused = think_phase(parser, &tok, &phase_params).unwrap_err();
        assert_eq!(refused.1, "think_temperature");
    }
}

#[test]
fn think_temp_defaults() {
    let defaults = crate::api::SamplingDefaults {
        temperature: Some(0.6),
        think_temperature: Some(0.9),
        top_p: Some(0.95),
        top_k: Some(20),
        min_p: Some(0.0),
    };
    let pick = |temperature, think| {
        let s = defaults.resolve(temperature, think, None, None, None, None);
        s.map(|s| (s.temperature, s.think_temperature))
    };
    assert_eq!(pick(None, None).unwrap(), (0.6, Some(0.9)));
    for explicit in [0.0, 0.7] {
        assert_eq!(pick(Some(explicit), None).unwrap(), (explicit, None));
    }
    assert_eq!(pick(Some(0.6), Some(1.0)).unwrap(), (0.6, Some(1.0)));
    assert_eq!(pick(None, Some(1.0)).unwrap(), (0.6, Some(1.0)));
    for bad in [-0.1, f32::NAN] {
        assert_eq!(pick(None, Some(bad)).unwrap_err().1, "think_temperature");
    }
}

#[cfg(feature = "guided")]
#[test]
fn grammar_guide_forks() {
    let json = br#"{"version":"1.0","added_tokens":[{"id":5,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","vocab":{"{":0,"}":1,"\"a\"":2,":":3,"1":4},"merges":[]}}"#;
    let tok = Hf::from_json(json).unwrap();
    let set = crate::guided::guides(&tok, &[5], 1).unwrap();
    let schema = serde_json::json!({
        "type": "object",
        "properties": { "a": { "type": "integer" } },
        "required": ["a"],
        "additionalProperties": false
    });
    let mut g = set.guide(&Format::Schema(schema)).unwrap();
    let mut fork = g.fork().unwrap();
    assert_eq!(fork.allowed().unwrap(), tessera_engine::Allowed::One(0));
    fork.accept(0).unwrap();
    assert_eq!(fork.allowed().unwrap(), tessera_engine::Allowed::One(2));
    assert_eq!(g.allowed().unwrap(), tessera_engine::Allowed::One(0));
}

/// A thinking model with a loop guard, and its queue.
fn guarded(server: Option<&str>) -> (Queued, mpsc::Receiver<crate::generate::Job>) {
    let vocab = r#"{"model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0,"b":1,"c":2,"x":3,"z":4,"<think>":5,"</think>":6,"y":7}},"pre_tokenizer":{"type":"WhitespaceSplit"}}"#;
    let cfg =
        r#"{"response_template":{"fields":{"thinking":{"open":"<think>","close":"</think>"}}}}"#;
    let (jobs, queue) = mpsc::channel();
    let mut queued = make_queued(vocab.as_bytes(), Steer::Guided(None), jobs);
    let g = Arc::get_mut(&mut queued.generate).unwrap();
    g.response = ResponseParser::from_config(cfg).unwrap();
    g.loop_guard = server.map(|s| tessera_loopguard::Spec::parse(s).unwrap().unwrap());
    (queued, queue)
}

/// A looping answer's run requests, client ids and last step.
fn guard_run(mode: &str, after: &[u32]) -> (Vec<tessera_engine::Request>, Vec<u32>, Step) {
    let (queued, queue) = guarded(Some(&format!("{mode},min=4,text=z")));
    let (sink, rx) = channel();
    queued
        .generate(vec![7, 7], thinking(Some(100)), sink)
        .unwrap();
    let (first, mut engine) = queue.try_recv().unwrap().into_parts();
    assert!(engine(Event::Kept(2)));
    let fed: Vec<bool> = [0, 1, 2, 3]
        .repeat(3)
        .into_iter()
        .map(|t| engine(Event::Token(t)))
        .collect();
    assert_eq!(
        fed.iter().filter(|&&f| f).count(),
        11,
        "the 12th token fires"
    );
    assert!(!engine(Event::Done(Reason::Stop)));
    let (second, mut engine) = queue.try_recv().unwrap().into_parts();
    assert!(engine(Event::Kept(14)));
    after.iter().for_each(|&t| _ = engine(Event::Token(t)));
    engine(Event::Done(Reason::Stop));
    let steps: Vec<Step> = rx.try_iter().collect();
    let ids = steps.iter().filter_map(|s| match s {
        Step::Token { id, .. } => Some(*id),
        _ => None,
    });
    (
        vec![first, second],
        ids.collect(),
        steps.last().unwrap().clone(),
    )
}

#[test]
fn guard_resumes_run() {
    let (runs, ids, last) = guard_run("phrase", &[6, 7]);
    let reply = [[0, 1, 2, 3].repeat(3), vec![4]].concat();
    assert_eq!(runs[1].tokens, [vec![7, 7], reply.clone()].concat());
    assert_eq!((runs[1].max_tokens, runs[0].max_tokens), (40 - 13, 40));
    let limit = runs[0].think.unwrap();
    assert_eq!(
        runs[1].think,
        Some(ThinkLimit {
            budget: 100 - 13,
            ..limit
        })
    );
    assert_eq!(ids, [reply, vec![6, 7]].concat());
    assert_eq!(last, done(15, 2));
    // A close goes on outside the block.
    let (runs, ids, _) = guard_run("close", &[7]);
    assert_eq!(runs[1].tokens[2 + 13..], [6]);
    assert!(!runs[1].think.unwrap().inside);
    assert_eq!(ids[12..], [4, 6, 7]);
}

#[test]
fn guard_keeps_budget() {
    let (queued, queue) = guarded(Some("phrase,min=4,text=z"));
    let feed = |budget, ids: &[u32]| {
        ask(&queued, vec![7, 7], thinking(Some(budget))).unwrap();
        let (_, mut engine) = queue.try_recv().unwrap().into_parts();
        let fed = ids.iter().all(|&t| engine(Event::Token(t)));
        engine(Event::Done(Reason::Stop));
        (fed, queue.try_recv().ok().map(|j| j.into_parts().0))
    };
    let loops = [0, 1, 2, 3].repeat(3);
    // The phrase fits budget 13 only: one token.
    assert!(matches!(feed(12, &loops), (true, None)));
    let (fed, next) = feed(13, &loops);
    assert!(!fed && next.unwrap().think.unwrap().budget == 0);
    // Copies in an earlier think block do not count.
    let blocks = [[0, 1, 2, 3].repeat(2), vec![6, 7, 5, 0, 1, 2, 3]].concat();
    assert!(matches!(feed(100, &blocks), (true, None)));
}

#[test]
fn guard_steps_aside() {
    let (queued, queue) = guarded(Some("phrase,min=4"));
    let logprobs = Params {
        logprobs: Some(1),
        ..thinking(None)
    };
    ask(&queued, vec![7], logprobs.clone()).unwrap();
    let (_, mut engine) = queue.try_recv().unwrap().into_parts();
    let loops = [0, 1, 2, 3].repeat(6);
    assert!(loops.into_iter().all(|t| engine(Event::Token(t))));
    let asked = Params {
        loop_guard: tessera_loopguard::Ask::On,
        ..logprobs
    };
    assert_eq!(refused(&queued, asked.clone()), "loop_guard");
    let plain = make_queued(TINY, Steer::Guided(None), mpsc::channel().0);
    let asked = Params {
        logprobs: None,
        ..asked
    };
    let error = ask(&plain, vec![0], asked).unwrap_err();
    assert!(error.to_string().contains("think markers"));
}

#[test]
fn strict_tool_bypass() {
    let (tx, _rx) = mpsc::channel();
    let (mut p, before) = (Params::default(), STRICT_BYPASSED.get());
    let parameters = Some(serde_json::json!({}));
    p.tools.push(crate::api::ToolSpec { name: "p".into(), parameters, strict: true });
    assert!(p.parallel_tool_calls && p.tools[0].parameters.is_some());
    for steer in [Steer::Guided(None), Steer::Unguided("unguided")] {
        ask(&make_queued(TINY, steer, tx.clone()), vec![0], p.clone()).unwrap();
    }
    p.tools[0].strict = false;
    ask(&make_queued(TINY, Steer::Guided(None), tx), vec![0], p).unwrap();
    assert_eq!(STRICT_BYPASSED.get() - before, 2);
}
