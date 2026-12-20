//! Seeded speculative verify matches plain sampling token for token.

use tessera_engine_hooks::sample::{Sampler, Sampling, Target, accept, argmax};
use tessera_engine_hooks::{Pick, Request};
use tessera_run::VerifyRow;

const VOCAB: usize = 64;

/// Seeded verify checks, with the old walk as control.
pub(crate) fn run_seeded_checks() {
    seeded_matches_plain();
    residual_differs_plain();
    acceptance_matches_residual();
}

/// Card sampling: temperature 1, top-k 20, top-p 0.95.
fn card(seed: u64) -> Sampling {
    Sampling {
        temperature: 1.0,
        top_k: 20,
        top_p: 0.95,
        seed: Some(seed),
        ..Sampling::default()
    }
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A toy target, peaked and keyed by the last ids.
fn logits(history: &[u32]) -> Vec<f32> {
    let key = history
        .iter()
        .rev()
        .take(3)
        .fold(7u64, |h, &t| mix(h ^ u64::from(t)));
    let row = |i: usize| {
        let r = mix(key ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let u = (r >> 40) as f32 / (1u64 << 24) as f32;
        // A few ids get most of the weight.
        if r & 15 == 0 { 5.0 + 3.0 * u } else { 2.0 * u }
    };
    let mut out: Vec<f32> = (0..VOCAB).map(row).collect();
    // It leans toward copying earlier text.
    if let Some((&last, before)) = history.split_last()
        && let Some(p) = before.iter().rposition(|&t| t == last)
    {
        out[history[p + 1] as usize] += 4.0;
    }
    out
}

/// How drafts are made.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Drafter {
    /// The target's likeliest id, as MTP drafts.
    Top,
    /// Ids drawn from the target with their own stream.
    Drawn,
    /// The ids after the tail's last match, as suffix drafts.
    Suffix,
}

fn draft(kind: Drafter, history: &[u32], k: usize, noise: &mut Sampler) -> Vec<u32> {
    let mut out = Vec::new();
    let mut h = history.to_vec();
    while out.len() < k {
        let mut row = logits(&h);
        let id = match kind {
            Drafter::Top => argmax(&row, None),
            Drafter::Drawn => noise.draw_row(&mut row, None, &[]),
            Drafter::Suffix => {
                let tail = &h[h.len() - 2..];
                let at = h[..h.len() - 1].windows(2).rposition(|w| w == tail);
                match at {
                    Some(p) => h[p + 2],
                    None => break,
                }
            }
        };
        out.push(id);
        h.push(id);
    }
    out
}

/// Takes `ids` up to a stop or `max` tokens.
fn take(out: &mut Vec<u32>, ids: &[u32], stop: &[u32], max: usize) -> bool {
    for &id in ids {
        out.push(id);
        if stop.contains(&id) || out.len() >= max {
            return true;
        }
    }
    false
}

/// Plain decode: one draw per token.
fn plain(cfg: Sampling, prompt: &[u32], stop: &[u32], max: usize) -> Vec<u32> {
    let mut s = Sampler::new(cfg);
    let (mut h, mut out) = (prompt.to_vec(), Vec::new());
    loop {
        let id = s.draw_row(&mut logits(&h), None, &[]);
        h.push(id);
        if take(&mut out, &[id], stop, max) {
            return out;
        }
    }
}

/// How the target answers verify rows.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Verify {
    /// Host logits through `Sampler::verify`.
    Host,
    /// The device's verify rows, by their host twin.
    Device,
}

/// Device verify, each row drawn as `Pick::of` asks.
fn device(s: &mut Sampler, request: &Request, drafts: &[u32], rows: &[Vec<f32>]) -> (usize, u32) {
    let picks = Pick::draws(&Pick::of(request, s, drafts, 0));
    assert_eq!(picks.len(), drafts.len() + 1, "every row draws");
    let twin = |(v, row): (&VerifyRow, &Vec<f32>)| {
        let p = v.sample;
        let cfg = Sampling {
            temperature: p.temp,
            top_p: p.top_p,
            top_k: p.top_k as usize,
            min_p: p.min_p,
            ..Sampling::default()
        };
        let w = Sampler::new(cfg).weights(&mut row.clone(), None, &[]);
        (w.drawn(v.draft, p.unit), w)
    };
    let drawn: Vec<_> = picks.iter().zip(rows).map(twin).collect();
    if s.residual {
        let units: Vec<f32> = (0..=drafts.len()).map(|_| s.unit()).collect();
        let held: Vec<_> = drawn.iter().map(|d| d.0).collect();
        return accept(drafts, Target::Held(&held, &units));
    }
    let ids: Vec<u32> = drawn.iter().map(|d| d.0.id).collect();
    let got = accept(drafts, Target::Ids(&ids));
    (0..=got.0).for_each(|_| _ = s.unit());
    got
}

/// Tokens, drafts held, drafts made and verify rounds.
type Spec = (Vec<u32>, usize, usize, usize);

/// Speculative decode, one verify round at a time.
fn spec(
    (cfg, residual): (Sampling, bool),
    (prompt, stop, max): (&[u32], &[u32], usize),
    (kind, k, verify): (Drafter, usize, Verify),
) -> Spec {
    let request = Request {
        sampling: cfg,
        ..Request::default()
    };
    let mut s = Sampler::new(cfg).with_residual(residual);
    let mut noise = Sampler::new(card(cfg.seed.unwrap_or(0) ^ 0x5eed));
    let (mut h, mut out) = (prompt.to_vec(), Vec::new());
    // The anchor comes from the prompt's last row.
    let anchor = s.draw_row(&mut logits(&h), None, &[]);
    h.push(anchor);
    let (mut held, mut drafted, mut rounds) = (0, 0, 0);
    if take(&mut out, &[anchor], stop, max) {
        return (out, held, drafted, rounds);
    }
    loop {
        let room = max - out.len() - 1;
        let drafts = draft(kind, &h, k.min(room), &mut noise);
        let rows: Vec<Vec<f32>> = (0..=drafts.len())
            .map(|i| logits(&[&h[..], &drafts[..i]].concat()))
            .collect();
        let (acc, bonus) = match verify {
            Verify::Host => s.verify(&drafts, &mut rows.concat(), VOCAB, &[], 0),
            Verify::Device => device(&mut s, &request, &drafts, &rows),
        };
        (held, drafted, rounds) = (held + acc, drafted + drafts.len(), rounds + 1);
        let ids: Vec<u32> = drafts[..acc].iter().copied().chain([bonus]).collect();
        h.extend(&ids);
        if take(&mut out, &ids, stop, max) {
            return (out, held, drafted, rounds);
        }
    }
}

const PROMPTS: [&[u32]; 4] = [
    &[3, 9, 4, 11],
    &[2, 5, 1, 8, 3, 6, 4],
    &[7, 7, 7],
    &[40, 1, 63, 12, 5],
];

/// Exact verify: every seed, prompt, drafter and depth matches plain.
fn seeded_matches_plain() {
    let kinds = [Drafter::Top, Drafter::Drawn, Drafter::Suffix];
    let (mut runs, mut held, mut drafted, mut tokens) = (0, 0, 0, 0);
    for seed in 1..=40u64 {
        for prompt in PROMPTS {
            let want = plain(card(seed), prompt, &[], 48);
            // A stop on the first draw, and one later on.
            let first = plain(card(seed), prompt, &want[..1], 48);
            let later = plain(card(seed), prompt, &want[9..10], 48);
            assert_eq!((first.len(), first[0]), (1, want[0]));
            for kind in kinds {
                for k in [1, 3, 5] {
                    for v in [Verify::Host, Verify::Device] {
                        let at = format!("seed {seed} {prompt:?} {kind:?} k {k} {v:?}");
                        let run = |stop: &[u32]| {
                            spec((card(seed), false), (prompt, stop, 48), (kind, k, v))
                        };
                        let got = run(&[]);
                        assert_eq!(got.0, want, "{at}");
                        assert_eq!(run(&want[..1]).0, first, "{at} first stop");
                        assert_eq!(run(&want[9..10]).0, later, "{at} later stop");
                        (runs, held, drafted) = (runs + 3, held + got.1, drafted + got.2);
                        tokens += want.len();
                    }
                }
            }
        }
    }
    assert!(
        held * 5 > drafted,
        "drafts held {held}/{drafted}: too few to test"
    );
    eprintln!("exact: {runs}/{runs} match plain, drafts held {held}/{drafted}, {tokens} tokens");
}

/// The old residual verify differs from plain: the control.
fn residual_differs_plain() {
    let (mut same, mut runs) = (0, 0);
    for seed in 1..=40u64 {
        for prompt in PROMPTS {
            let want = plain(card(seed), prompt, &[], 48);
            for v in [Verify::Host, Verify::Device] {
                let got = spec((card(seed), true), (prompt, &[], 48), (Drafter::Top, 3, v));
                (same, runs) = (same + usize::from(got.0 == want), runs + 1);
            }
        }
    }
    eprintln!("residual: {same}/{runs} match plain");
    assert!(same * 4 < runs, "residual matched plain {same}/{runs}");
}

/// Both walks hold drafts at the target's odds.
fn acceptance_matches_residual() {
    for kind in [Drafter::Top, Drafter::Drawn, Drafter::Suffix] {
        for k in [1, 3] {
            let mut rate = [0f64; 2];
            for (r, residual) in [false, true].into_iter().enumerate() {
                let (mut held, mut drafted, mut tokens, mut steps) = (0, 0, 0, 0);
                for seed in 1..=150u64 {
                    for prompt in PROMPTS {
                        let at = (prompt, &[][..], 64);
                        let got = spec((card(seed), residual), at, (kind, k, Verify::Host));
                        (held, drafted) = (held + got.1, drafted + got.2);
                        tokens += got.0.len() - 1;
                        steps += got.3;
                    }
                }
                rate[r] = held as f64 / drafted.max(1) as f64;
                let per = tokens as f64 / steps as f64;
                let name = ["exact", "residual"][r];
                eprintln!(
                    "{kind:?} k {k} {name}: held {held}/{drafted} ({:.4}), {per:.3} tok/step",
                    rate[r]
                );
            }
            assert!((rate[0] - rate[1]).abs() < 0.02, "{kind:?} k {k}: {rate:?}");
        }
    }
}
