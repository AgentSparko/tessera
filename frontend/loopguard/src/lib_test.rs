use crate::{Action, Ask, DEFAULT_TEXT, Detector, Hit, LoopGuard, Mode, Spec};
use serde_json::json;

fn spec(s: &str) -> Spec {
    Spec::parse(s).unwrap().unwrap()
}

fn hits(s: &Spec, prompt: &[u32], toks: &[u32]) -> Vec<Hit> {
    let mut d = Detector::new(s);
    toks.iter().filter_map(|&t| d.push(t, prompt)).collect()
}

/// `n` tokens in which no window repeats.
fn fresh(from: u32, n: u32) -> Vec<u32> {
    (from..from + n).collect()
}

#[test]
fn third_copy_fires() {
    let s = spec("min=8,copies=3");
    let unit = fresh(1000, 20);
    let mut toks = fresh(0, 50);
    (0..5).for_each(|_| toks.extend(&unit));
    let h = hits(&s, &[], &toks)[0];
    let third = 50 + 2 * 20 + 7;
    assert_eq!((h.at, h.run, h.period, h.copies), (third, 28, 20, 3));
    // Overlapping copies of a one-token loop count every `min` tokens.
    let mut toks = fresh(0, 30);
    toks.extend([7u32; 40]);
    let h = hits(&s, &[], &toks)[0];
    assert_eq!((h.at, h.copies, h.period), (30 + 7 + 16, 3, 1));
    // Two copies fire only with a long repeat.
    let mut toks = unit.clone();
    toks.extend(fresh(0, 100));
    toks.extend(&unit);
    assert!(hits(&s, &[], &toks).is_empty());
    let h = hits(&spec("min=8,long=12"), &[], &toks)[0];
    assert_eq!((h.at, h.run, h.period), (100 + 20 + 11, 12, 120));
}

#[test]
fn prompt_quotes_pass() {
    let s = spec("min=8,copies=3");
    let file = fresh(3000, 40);
    let prompt = [fresh(0, 500), file.clone(), fresh(600, 100)].concat();
    let mut toks = Vec::new();
    for k in 0..4 {
        toks.extend(&file);
        toks.extend(fresh(10_000 + 100 * k, 20));
    }
    assert!(hits(&s, &prompt, &toks).is_empty());
    let own = fresh(30_000, 15);
    let looped: Vec<u32> = (0..4).flat_map(|_| own.clone()).collect();
    assert!(!hits(&s, &prompt, &looped).is_empty());
    // The prompt is hashed only once a window fires.
    let mut d = Detector::new(&s);
    fresh(40_000, 200)
        .into_iter()
        .for_each(|t| _ = d.push(t, &prompt));
    assert!(!d.read_prompt());
}

#[test]
fn modes_insert() {
    let mut toks = fresh(0, 30);
    (0..12).for_each(|_| toks.extend(fresh(1000, 20)));
    let (phrase, close) = (vec![90u32, 91], vec![4u32]);
    let run = |s: &str| {
        let mut g = LoopGuard::new(spec(s), phrase.clone(), close.clone());
        let mut out = Vec::new();
        for &t in &toks {
            if let Some((h, a)) = g.push(t, &[]) {
                if let Some(a) = &a {
                    g.inserted(&a.tokens, &[]);
                }
                let closes = a.as_ref().is_some_and(|a| a.closes);
                out.push((h, a));
                if closes {
                    break;
                }
            }
        }
        (out, g.spent())
    };
    let act = |tokens, closes| Some(Action { tokens, closes });
    let open = act(phrase.clone(), false);
    let shut = act([&phrase[..], &close].concat(), true);
    let (p, spent) = run("phrase,min=8,max=2");
    assert!(spent && p.len() == 2 && p.iter().all(|(_, a)| *a == open));
    let (c, _) = run("close,min=8");
    assert_eq!((c.len(), &c[0].1), (1, &shut));
    let (pc, _) = run("phrase-close,min=8");
    assert!(pc[0].1 == open && pc[1].1 == shut);
    let (pc, _) = run("phrase-close,min=8,window=4");
    assert!(pc.iter().all(|(_, a)| *a == open));
    let (l, _) = run("log,min=8,max=5,window=50");
    assert!(l.len() >= 2 && l.iter().all(|(_, a)| a.is_none()));
    assert!(l.windows(2).all(|w| w[1].0.at - w[0].0.at >= 50));
}

/// A request's `loop_guard` value, through serde.
fn ask(v: serde_json::Value) -> Result<Ask, String> {
    serde_json::from_value(v).map_err(|e| e.to_string())
}

#[test]
fn specs_compose() {
    let all =
        |raw: &[&str]| Spec::parse_all(&raw.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    assert_eq!(all(&[]).unwrap(), None);
    assert_eq!(all(&["off"]).unwrap(), None);
    assert_eq!(all(&["on"]).unwrap(), Some(Spec::default()));
    let s = all(&["phrase;min=32,copies=4", "max=3,window=256,long=128"])
        .unwrap()
        .unwrap();
    let got = (s.mode, s.min, s.copies, s.max, s.window, s.long);
    assert_eq!(got, (Mode::Phrase, 32, 4, 3, 256, 128));
    assert_eq!(s.text, DEFAULT_TEXT);
    let s = spec("close,text=Stop, decide;\\n\\tnow\\\\");
    assert_eq!(
        (s.mode, s.text.as_str()),
        (Mode::Close, "Stop, decide;\n\tnow\\")
    );
    for (bad, why) in [
        (vec!["min=64", "min=32"], "given twice"),
        (vec!["off;min=32"], "cannot combine"),
        (vec!["loud"], "want log, phrase"),
        (vec!["phrase,close"], "want key=value"),
        (vec!["copies=1"], "from 2"),
        (vec!["speed=3"], "want mode, min"),
        (vec!["text="], "at least 1"),
        (vec!["text=a\\x"], "unknown escape"),
        (vec!["long=10"], "at least min"),
        (vec!["@/nonexistent/lg.yaml"], "nonexistent"),
    ] {
        let e = all(&bad).expect_err(why);
        assert!(e.contains(why), "{bad:?}: {e}");
    }
    let e = ask(json!("@lg.yaml")).unwrap_err();
    assert!(e.contains("--loop-guard only"), "{e}");
    assert!(ask(json!(3)).is_err());
}

#[test]
fn requests_override() {
    let server = spec("phrase");
    let on = |a: Ask, aside: Option<&'static str>| a.resolve(Some(&server), aside).unwrap();
    assert_eq!(Ask::Server.resolve(None, None).unwrap(), None);
    assert_eq!(on(Ask::Server, None), Some(server.clone()));
    assert_eq!(on(Ask::Server, Some("logprobs")), None);
    assert_eq!(on(ask(json!(false)).unwrap(), None), None);
    let default = ask(json!(true)).unwrap().resolve(None, None).unwrap();
    assert_eq!(default, Some(Spec::default()));
    assert_eq!(ask(json!("off")).unwrap(), Ask::Off);
    let asked = ask(json!("close,min=8")).unwrap();
    let refused = asked
        .resolve(Some(&server), Some("tool_choice"))
        .unwrap_err();
    assert!(refused.1 == "loop_guard" && refused.0.contains("tool_choice"));
}

#[test]
fn yaml_files_compose() {
    let at = |name: &str| format!("@{}/src/{name}", env!("CARGO_MANIFEST_DIR"));
    let file = at("loop_guard.yaml");
    let s = Spec::parse_all(&[file.clone(), "copies=5".into()]);
    let s = s.unwrap().unwrap();
    assert_eq!(
        (s.mode, s.min, s.copies, s.text.as_str()),
        (Mode::PhraseClose, 16, 5, "a \"b\"\n")
    );
    let e = Spec::parse_all(&[file.clone(), file]).unwrap_err();
    assert!(e.contains("given twice"), "{e}");
    let e = Spec::parse_all(&[at("loop_guard_bad.yaml")]).unwrap_err();
    assert!(e.contains("after the closing"), "{e}");
}
