use serde_json::{Value, json};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;
use tessera_http::{Body, Limits, Response, base64, base64_decode, run};
use tessera_load::live::audio::{RATE, Voiced, parse_wav, voiced_turns};
use tessera_load::live::score::{Anchor, Event, Seen, Server, Wait, score};
use tessera_load::live::wer::{wer, words};
use tessera_load::live::{Config, Secret, run_pcm};
use tessera_ws::{Message, WebSocket, WsSender, accept};

fn tone(ms: usize) -> Vec<i16> {
    (0..ms * RATE / 1000)
        .map(|i| if i % 32 < 16 { 8000 } else { -8000 })
        .collect()
}

fn silence(ms: usize) -> Vec<i16> {
    vec![0; ms * RATE / 1000]
}

fn wav(channels: u16, pcm: &[i16]) -> Vec<u8> {
    let mut out = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&(RATE as u32).to_le_bytes());
    out.extend_from_slice(&(RATE as u32 * 2).to_le_bytes());
    out.extend_from_slice(&[2, 0, 16, 0]);
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(pcm.len() as u32 * 2).to_le_bytes());
    for s in pcm {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[test]
fn finds_turns_and_wer() {
    let mut pcm = [tone(50), silence(200), tone(50), silence(700)].concat();
    pcm.extend(tone(20));
    pcm.extend(silence(1500));
    pcm.extend(tone(100));
    let bytes = wav(1, &pcm);
    assert_eq!(parse_wav(&bytes).unwrap(), pcm);
    assert!(
        parse_wav(&wav(2, &pcm))
            .unwrap_err()
            .to_string()
            .contains("mono")
    );
    // The click is dropped. The 200 ms gap merges.
    let turns = voiced_turns(&pcm, -45.0, 1000);
    let at = |ms: usize| ms * RATE / 1000;
    let want = [
        Voiced {
            start: 0,
            end: at(300),
        },
        Voiced {
            start: at(2520),
            end: at(2620),
        },
    ];
    assert_eq!(turns, want);

    assert_eq!(words("Hello, World! it's"), ["hello", "world", "it's"]);
    let hyp = words("the cat sat the mat dog");
    let w = wer(&words("the cat sat on the mat"), &hyp);
    assert_eq!((w.errors, w.reference_words), (2, 6));
}

fn seen(at_ms: f64, event: Event) -> Seen {
    Seen { at_ms, event }
}

fn server() -> Server {
    Server {
        status: "completed".into(),
        smart_status: Some("none".into()),
        tts_rtf: Some(0.5),
        ms: [("e2e_ms".to_string(), 500.0)].into(),
    }
}

fn done(status: &str, latency: Option<Server>) -> Event {
    Event::Done {
        status: status.into(),
        latency: Ok(latency),
    }
}

#[test]
fn scores_turns() {
    let anchor = |first_ms, last_ms| Anchor {
        audio_start_ms: 0.0,
        audio_end_ms: 0.0,
        first_ms,
        last_ms,
    };
    let anchors = [
        anchor(100.0, 500.0),
        anchor(2000.0, 2400.0),
        anchor(4000.0, 4400.0),
    ];
    let events = [
        seen(300.0, Event::Delta("hel".into())),
        seen(450.0, Event::Delta("lo ".into())),
        seen(560.0, Event::Delta("world".into())),
        seen(600.0, Event::Stopped),
        seen(650.0, Event::Completed("Hello world".into())),
        seen(900.0, Event::Audio(960)),
        seen(950.0, done("completed", Some(server()))),
        seen(2500.0, Event::Completed("again".into())),
        seen(2600.0, done("completed", None)),
        seen(4500.0, Event::Completed("third".into())),
        seen(4600.0, Event::Audio(960)),
        seen(4700.0, done("cancelled", None)),
    ];
    let text = [
        events[4].clone(),
        seen(700.0, Event::ReplyText),
        seen(810.0, Event::ReplyText),
        events[6].clone(),
    ];
    assert!(score(&anchors, &text[..3], Wait::TextDone)[0].pending);
    let reply = &score(&anchors, &text, Wait::TextDone)[0];
    assert_eq!((reply.first_text_ms, reply.error), (Some(200.0), None));
    for (event, wait) in [
        (Event::ReplyText, Wait::TextDone),
        (Event::Audio(960), Wait::ResponseDone),
    ] {
        let early = [seen(410.0, event), events[4].clone(), events[6].clone()];
        assert_eq!(
            score(&anchors, &early, wait)[0].error,
            Some("reply_before_speech_end")
        );
    }
    assert_eq!(
        score(&anchors, &events, Wait::TextDone)[0].error,
        Some("no_first_text")
    );
    let turns = score(&anchors, &events, Wait::ResponseDone);
    let first = &turns[0];
    assert_eq!(first.first_partial_ms, Some(200.0));
    assert_eq!(first.text_complete_ms, Some(60.0));
    assert_eq!(first.speech_stopped_ms, Some(100.0));
    assert_eq!(first.final_ms, Some(150.0));
    assert_eq!(first.first_audio_ms, Some(400.0));
    assert!(first.error.is_none() && !first.pending);
    assert_eq!(first.server, Some(server()));
    let second = &turns[1];
    assert_eq!(second.final_ms, Some(100.0));
    assert_eq!(second.error, Some("no_first_audio"));
    assert!(!second.pending, "response.done without audio is final");
    let third = &turns[2];
    assert_eq!(
        (third.error, third.bad_responses),
        (Some("response_cancelled"), 1)
    );
    // Audio ends a first-audio wait, not a response wait.
    assert!(score(&anchors, &events[..6], Wait::ResponseDone)[0].pending);
    assert!(!score(&anchors, &events[..6], Wait::FirstAudio)[0].pending);
    assert!(score(&anchors, &events[..2], Wait::FirstAudio)[0].pending);
}

#[derive(Clone, Copy, PartialEq)]
enum Behavior {
    Reply,
    NoAudio,
    Cancelled,
    Silent,
    Refuse,
}

/// Fake server. Replies after hearing `reply_at` samples.
fn serve(behavior: Behavior, reply_at: usize) -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap().to_string();
    let heard = Arc::new(AtomicUsize::new(0));
    let counter = heard.clone();
    thread::spawn(move || {
        run(listener, Limits::default(), move |req| {
            if behavior == Behavior::Refuse {
                return Response::json(400, &json!({"error": {"message": "bad profile"}}));
            }
            let lookahead = req
                .query_param("lookahead")
                .map(|v| v.parse::<usize>().unwrap());
            if lookahead.is_none() && req.header("authorization") != Some("Bearer secret-token") {
                return Response::json(401, &json!({"error": {"message": "no key"}}));
            }
            let headers = accept(req, &["realtime"]).unwrap();
            let counter = counter.clone();
            Response {
                status: 101,
                body: Body::Upgrade {
                    headers,
                    run: Box::new(move |stream, buf| {
                        let ws = WebSocket::server(stream, buf, 1 << 20).unwrap();
                        converse(ws, behavior, lookahead, reply_at, &counter);
                    }),
                },
            }
        })
    });
    (addr, heard)
}

fn reply(behavior: Behavior, tx: &WsSender) {
    let audio = base64(&[0u8; 480]);
    let events = [
        json!({"type": "input_audio_buffer.speech_stopped"}),
        json!({"type": "conversation.item.input_audio_transcription.delta", "delta": "hello"}),
        json!({"type": "conversation.item.input_audio_transcription.delta", "delta": " world"}),
        json!({"type": "conversation.item.input_audio_transcription.completed",
               "transcript": "hello world"}),
        json!({"type": "response.output_audio.delta", "delta": audio}),
    ];
    for event in events {
        let kind = event["type"].as_str().unwrap();
        if behavior == Behavior::NoAudio && kind == "response.output_audio.delta" {
            tx.send_text(r#"{"type":"response.output_text.delta","delta":"Hi"}"#)
                .unwrap();
            continue;
        }
        tx.send_text(&event.to_string()).unwrap();
    }
    // The response ends after the audio.
    thread::sleep(Duration::from_millis(100));
    let status = if behavior == Behavior::Cancelled {
        "cancelled"
    } else {
        "completed"
    };
    let latency =
        r#"{"status":"completed","e2e_s":0.5,"llm_s":0.25,"tts_ttfa_s":null,"version":2}"#;
    let done = json!({"type": "response.done", "response": {
        "status": status,
        "metadata": {"speech_to_speech.turn_latency": latency, "other": "ignored"},
    }});
    tx.send_text(&done.to_string()).unwrap();
}

fn converse(
    mut ws: WebSocket,
    behavior: Behavior,
    lookahead: Option<usize>,
    reply_at: usize,
    heard: &AtomicUsize,
) {
    let tx = ws.sender();
    tx.send_text(r#"{"type":"session.created","session":{}}"#)
        .unwrap();
    let mut samples = 0;
    while let Ok(Some(Message::Text(text))) = ws.recv() {
        let event: Value = serde_json::from_str(&text).unwrap();
        match event["type"].as_str().unwrap() {
            "session.update" => {
                let rate = event.pointer("/session/audio/input/format/rate").cloned();
                let echo = json!({
                    "input_audio_transcription": {"lookahead": lookahead},
                    "audio": {"input": {"format": {"rate": rate}}},
                });
                // Legacy sessions use an implicit format.
                let session = if lookahead.is_some() {
                    echo
                } else {
                    assert_eq!(event["session"], json!({"type": "realtime"}));
                    json!({})
                };
                let ready = json!({"type": "session.updated", "session": session});
                tx.send_text(&ready.to_string()).unwrap();
            }
            "input_audio_buffer.append" => {
                let bytes = base64_decode(event["audio"].as_str().unwrap()).unwrap();
                let before = samples;
                samples += bytes.len() / 2;
                heard.fetch_add(bytes.len() / 2, Ordering::SeqCst);
                if before < reply_at && samples >= reply_at && behavior != Behavior::Silent {
                    reply(behavior, &tx);
                }
            }
            other => panic!("unexpected event {other}"),
        }
    }
}

fn config(addr: String) -> Config {
    Config {
        addr,
        reference: Some("Hello, world.".into()),
        lookahead: vec![3],
        runs: 2,
        warmup: 0,
        conversation: true,
        tail_ms: 200,
        timeout_ms: 500,
        ..Config::default()
    }
}

fn clip() -> Vec<i16> {
    [silence(40), tone(200)].concat()
}

#[test]
fn replays_paced_audio() {
    // Reply two chunks after the last voiced sample.
    let (addr, heard) = serve(Behavior::Reply, 3840 + 2 * 320);
    let cfg = config(addr);
    let report = run_pcm(&cfg, clip()).unwrap();
    // The server drains its socket after the run.
    for _ in 0..200 {
        if heard.load(Ordering::SeqCst) >= 2 * (3840 + 3200) {
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(heard.load(Ordering::SeqCst), 2 * (3840 + 3200));
    assert!(!report.failed(), "{report:?}");
    let profile = &report.profiles[0];
    assert_eq!(profile.asr_chunk_ms, Some(320));
    let summary = &profile.summary;
    assert_eq!(summary.wer.as_ref().unwrap().span.p95, 0.0);
    assert_eq!(summary.tentative_wer.as_ref().unwrap().span.p95, 0.0);
    assert_eq!(summary.first_audio_ms.as_ref().unwrap().n, 2);
    assert_eq!(summary.server["e2e_ms"].span.p50, 500.0);
    assert_eq!(summary.server["llm_ms"].span.p50, 250.0);
    assert!(!summary.server.contains_key("tts_ttfa_ms"));
    for run in &profile.runs {
        let t = &run.turns[0];
        let order = [
            t.speech_stopped_ms,
            t.text_complete_ms,
            t.final_ms,
            t.first_audio_ms,
            t.response_done_ms,
        ];
        assert!(
            t.last_sent_ms >= t.audio_end_ms,
            "sent no earlier than spoken"
        );
        assert!(order[0].unwrap() > 0.0, "reply follows later audio");
        assert!(
            order.windows(2).all(|w| w[0].unwrap() <= w[1].unwrap()),
            "{order:?}"
        );
    }
}

#[test]
fn reports_failures() {
    let (addr, _) = serve(Behavior::NoAudio, 3840 + 640);
    let report = run_pcm(&config(addr), clip()).unwrap();
    let turn = &report.profiles[0].runs[0].turns[0];
    assert_eq!(turn.error, Some("no_first_audio"));
    assert_eq!(report.profiles[0].failed_turns, 2);

    let (addr, _) = serve(Behavior::NoAudio, 3840 + 640);
    let mut cfg = config(addr);
    cfg.session = Some(json!({"output_modalities":["text"]}));
    let report = run_pcm(&cfg, clip()).unwrap();
    assert!(!report.failed(), "{report:?}");
    assert_eq!(
        report.profiles[0].summary.first_text_ms.as_ref().unwrap().n,
        2
    );

    let (addr, _) = serve(Behavior::Cancelled, 3840 + 640);
    let report = run_pcm(
        &Config {
            runs: 1,
            ..config(addr)
        },
        clip(),
    )
    .unwrap();
    let turn = &report.profiles[0].runs[0].turns[0];
    assert_eq!(turn.error, Some("response_cancelled"));
    assert!(turn.first_audio_ms.is_some() && turn.server.is_some());
    let summary = &report.profiles[0].summary;
    assert_eq!(summary.bad_responses, 1);
    assert!(summary.first_audio_ms.is_none());
    assert!(summary.server.is_empty());
    assert_eq!(summary.wer.as_ref().unwrap().n, 1);

    let (addr, _) = serve(Behavior::Silent, 0);
    let report = run_pcm(
        &Config {
            runs: 1,
            ..config(addr)
        },
        clip(),
    )
    .unwrap();
    assert_eq!(report.profiles[0].runs[0].turns[0].error, Some("no_final"));

    let (addr, _) = serve(Behavior::Refuse, 0);
    let report = run_pcm(
        &Config {
            runs: 1,
            ..config(addr)
        },
        clip(),
    )
    .unwrap();
    let error = report.profiles[0].runs[0].error.as_ref().unwrap();
    assert!(error.starts_with("connect: upgrade refused"), "{error}");
    assert!(report.failed());
}

#[test]
fn baseline_sends_bearer() {
    let (addr, _) = serve(Behavior::Reply, 3840 + 640);
    let base = Config {
        baseline: true,
        runs: 1,
        bearer: Some(Secret("secret-token".into())),
        ..config(addr)
    };
    let report = run_pcm(&base, clip()).unwrap();
    assert!(!report.failed(), "{report:?}");
    let profile = &report.profiles[0];
    assert_eq!((profile.lookahead, profile.asr_chunk_ms), (None, None));
    assert!(profile.summary.first_audio_ms.is_some());

    let wrong = Config {
        bearer: Some(Secret("wrong-token".into())),
        ..base.clone()
    };
    let report = run_pcm(&wrong, clip()).unwrap();
    let error = report.profiles[0].runs[0].error.as_ref().unwrap();
    assert!(
        error.contains("401") && !error.contains("wrong-token"),
        "{error}"
    );

    let split = Config {
        bearer: Some(Secret("a\r\nX: y".into())),
        ..base
    };
    let report = run_pcm(&split, clip()).unwrap();
    let error = report.profiles[0].runs[0].error.as_ref().unwrap();
    assert!(error.contains("line break"), "{error}");
}
