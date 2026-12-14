use crate::vad::{EnergyVad, TurnManager, VadAction, decide};

fn stopped(a: &VadAction) -> bool {
    matches!(a, VadAction::SpeechStopped { .. })
}

fn manager() -> TurnManager {
    let vad = crate::protocol::SessionIntent::Conversation.vad();
    TurnManager::new(Some(vad), Box::new(EnergyVad))
}

#[test]
fn silence_after_reopen() {
    for (probability, frames) in [(1.0, 8), (0.0, 30), (f32::NAN, 10)] {
        let mut turns = manager();
        let feedback = turns.semantic(true);
        let mut pause = |reopen| {
            let events = turns.push(&[0.2; 320]).unwrap();
            assert_eq!(matches!(events[0], VadAction::Reopened), reopen);
            let events = turns.push(&[0.; 1280]).unwrap();
            let Some(VadAction::Tentative { epoch }) = events.last() else {
                panic!("missing pause")
            };
            *epoch
        };
        let old = pause(false);
        let open = pause(true);
        decide(&feedback, open, probability);
        decide(&feedback, old, 0.5);
        let events = turns.push(&vec![0.; 320 * (frames - 4)]).unwrap();
        assert_eq!(events.iter().position(stopped), Some(frames - 4));
    }
}

#[test]
fn fixed_silence_quiet_words() {
    let mut turns = manager();
    turns.semantic(true);
    let mut vad = turns.vad().unwrap();
    vad.silence_duration_ms = 160;
    turns.set_vad(Some(vad));
    turns.fix_silence();
    vad.prefix_padding_ms = 40;
    turns.set_vad(Some(vad));
    turns.push(&[0.; 320]).unwrap();
    turns.push(&[0.3; 320]).unwrap();
    let quiet = turns.push(&[0.006; 320 * 10]).unwrap();
    assert!(quiet.iter().all(|e| matches!(e, VadAction::Audio(_))));
    let end = turns.push(&[0.; 320 * 8]).unwrap();
    assert_eq!(end.iter().position(stopped), Some(8));
}

#[test]
fn semantic_hold_level() {
    let count = |on, floor, middle: [f32; 3]| {
        let mut turns = manager();
        turns.semantic(on);
        let levels = [floor, 0.3, middle[0], middle[1], middle[2], 0.3, floor];
        let lengths = [10, 6, 3, 3, 6, 6, 20];
        let pcm: Vec<_> = levels
            .into_iter()
            .zip(lengths)
            .flat_map(|(v, n)| std::iter::repeat_n(v, n * 320))
            .collect();
        turns
            .push(&pcm)
            .unwrap()
            .into_iter()
            .filter(stopped)
            .count()
    };
    for middle in [[0.006; 3], [0.02, 0.008, 0.005]] {
        assert_eq!(count(false, 0.0005, middle), 2);
        assert_eq!(count(true, 0.0005, middle), 1);
    }
    assert_eq!(count(true, 0.0005, [0.0005; 3]), 2);
    assert_eq!(count(true, 0.012, [0.012; 3]), 2);
}
