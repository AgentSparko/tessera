use super::{refuse, unshared};
use crate::start::Options;
use crate::task::pick;

fn live(given: &[(&str, &str)]) -> Options {
    let mut o = Options::default();
    assert!(o.flag("--task", "live".into()).is_some());
    for (flag, value) in given {
        assert!(o.flag(flag, (*value).into()).is_some(), "{flag}");
    }
    o
}

#[test]
fn live_flags() {
    let mut o = live(&[("--asr", "a"), ("--tts", "t"), ("--tts-slots", "2")]);
    assert!(o.live() && refuse(&o).is_ok());
    assert_eq!(pick(&o).unwrap().task, "live");
    assert!(o.flag("--tts-slots", "0".into()).is_none());
    assert!(o.flag("--asr-batch", "0".into()).is_none());
    let err = |o: &Options| refuse(o).unwrap_err();
    assert!(err(&live(&[])).contains("--asr"));
    assert!(err(&live(&[("--asr", "a"), ("--codec-path", "c")])).contains("needs --tts"));
    assert!(err(&live(&[("--asr", "a"), ("--live-tts-ahead-ms", "300")])).contains("needs --tts"));
    assert!(err(&live(&[("--asr", "a"), ("--draft", "d")])).contains("--draft"));
    let mut ranked = live(&[("--asr", "a")]);
    ranked
        .flag("--peers", "127.0.0.1:1,127.0.0.2:1".into())
        .unwrap();
    assert!(err(&ranked).contains("ranks"));
    o.also.push(Options::default());
    assert!(unshared(&o).unwrap_err().contains("--also"));
    assert!(unshared(&Options::default()).is_ok());
}
