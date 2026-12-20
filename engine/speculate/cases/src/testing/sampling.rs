//! Sampling, thinking-limit, and think-phase checks.

mod seeded;
pub(super) mod shaped;

use tessera_engine_hooks::gumbel::{GumbelKey, decode_lattice, decode_logits};
use tessera_engine_hooks::sample::{Sampler, Sampling, Target, accept, top_above};
use tessera_engine_hooks::{Allowed, Edit, Pick, Request, ThinkLimit, ThinkPhase, TokenSeq};

const LIMIT: ThinkLimit = ThinkLimit {
    open: TokenSeq::one(1),
    close: TokenSeq::one(2),
    budget: 3,
    inside: false,
};

fn pick(s: &mut Sampler, logits: &mut [f32], allowed: Option<&Allowed>) -> u32 {
    let rows = [s.weights(logits, allowed, &[])];
    let units = [s.unit()];
    accept(&[], Target::Drawn(&rows, &units)).1
}

/// Runs all sampler, think-limit, and think-phase checks.
pub fn run_sampling_checks() {
    seed_reproduces_stream();
    draw_share();
    draws_follow_ids();
    wide_scan_plain();
    top_above_naive();
    think_limit_holds();
    think_limit_bounds();
    think_phase_sampling();
    seeded::run_seeded_checks();
}

fn seed_reproduces_stream() {
    let mut logits = [1.0, 1.5, 1.4, 0.8, 1.2];
    let cfg = Sampling {
        temperature: 0.8,
        seed: Some(42),
        ..Sampling::default()
    };
    let mut draw = |c| {
        let mut s = Sampler::new(c);
        let one = Allowed::One(0);
        // A forced pick draws too.
        pick(&mut s, &mut logits, Some(&one));
        let picks = (0..16).map(|_| pick(&mut s, &mut logits, None));
        (picks.collect::<Vec<_>>(), s.unit())
    };
    assert_eq!(draw(cfg), draw(cfg));
    let other = Sampling {
        seed: Some(7),
        ..cfg
    };
    assert_ne!(draw(cfg), draw(other));
}

fn draw_share() {
    let mut logits: Vec<f32> = (0..4096).map(|i| ((i * 7919) % 97) as f32 * -0.1).collect();
    let n = 1 << 16;
    let settings = [
        (1.0, 1.0, 0, 0.0),
        (0.7, 0.9, 0, 0.0),
        (0.8, 0.95, 40, 0.0),
        (0.6, 1.0, 0, 0.05),
    ];
    for (temperature, top_p, top_k, min_p) in settings {
        let cfg = Sampling {
            temperature,
            top_p,
            top_k,
            min_p,
            seed: Some(0),
            ..Sampling::default()
        };
        let w = Sampler::new(cfg).weights(&mut logits, None, &[]);
        let mut count = vec![0u32; logits.len()];
        for j in 0..n {
            count[w.draw((j as f32 + 0.5) / n as f32) as usize] += 1;
        }
        for (id, &c) in count.iter().enumerate() {
            let want = f64::from(w.share(id as u32)) * f64::from(n);
            assert!(
                want > 0.0 || c == 0,
                "{cfg:?} id {id}: drawn outside the set"
            );
            assert!(
                (f64::from(c) - want).abs() < 1.01,
                "{cfg:?} id {id}: {c} vs {want}"
            );
        }
    }
}

fn draws_follow_ids() {
    let t1 = Sampling {
        temperature: 1.0,
        ..Sampling::default()
    };
    let cut = Sampling {
        top_p: 0.99,
        top_k: 3,
        ..t1
    };
    let w = Sampler::new(cut).weights(&mut [1.0, 5.0, 3.0, -9.0], None, &[]);
    assert_eq!((w.draw(0.0), w.draw(0.999)), (0, 2));
    // A listed id counts once.
    let few = Allowed::Few(vec![1, 0, 1, 1, 1, 1, 1, 1]);
    let w = Sampler::new(t1).weights(&mut [0.0, 0.0], Some(&few), &[]);
    assert_eq!((w.draw(0.25), w.draw(0.75)), (0, 1));
    // Draft 0 holds unit 0.5, as its draw does.
    let row = || Sampler::new(t1).weights(&mut [0.0, -(2.0f32.powi(-24))], None, &[]);
    assert_eq!(row().draw(0.5), 0);
    let rows = [row(), row()];
    assert_eq!(accept(&[0], Target::Drawn(&rows, &[0.5, 0.5])), (1, 0));
}

fn wide_scan_plain() {
    let mut logits: Vec<f32> = (0..1037).map(|i| (i * 7919 % 613) as f32 / 40.0).collect();
    (logits[5], logits[300], logits[1036]) = (f32::NAN, f32::INFINITY, 15.4);
    let cfg = Sampling {
        temperature: 0.7,
        top_p: 0.95,
        top_k: 40,
        seed: Some(1),
        ..Default::default()
    };
    let (s, all) = (Sampler::new(cfg), Allowed::Except(Vec::new()));
    let wide = s.weights(&mut logits.clone(), None, &[]);
    assert_eq!(wide, s.weights(&mut logits, Some(&all), &[]));
}

fn think_limit_holds() {
    let think = Some(ThinkLimit { budget: 2, ..LIMIT });
    let greedy = Request {
        think,
        ..Request::default()
    };
    assert!(!greedy.fast_greedy());
    let mut s = Sampler::of(&greedy);
    s.saw(&[1, 0, 3, 2]);
    let opens = [0.0, 5.0, 1.0, 3.0];
    assert_eq!(s.verify(&[1], &mut opens.repeat(2), 4, &[], 0), (0, 3));
    let rows = [0.0, 1.0, 2.0, 5.0].repeat(3);
    let stops = Request {
        think,
        stop: vec![3],
        ..Request::default()
    };
    for (reply, want) in [(&[1, 0, 3, 2][..], (0, 2)), (&[1, 0, 2], (1, 3))] {
        let mut s = Sampler::of(&stops);
        s.saw(reply);
        assert_eq!(s.verify(&[3], &mut rows.clone(), 4, &[], 0), want);
    }
    let sampling = Sampling {
        temperature: 1.0,
        seed: Some(5),
        ..Sampling::default()
    };
    for request in [
        greedy,
        Request {
            sampling,
            think,
            ..Request::default()
        },
    ] {
        let mut s = Sampler::of(&request);
        s.saw(&[1, 0]);
        if request.sampling.greedy() {
            assert_eq!(s.verify(&[3, 3], &mut rows.clone(), 4, &[], 0), (1, 2));
        }
        for _ in 0..32 {
            let (held, next) = s.verify(&[3, 3], &mut rows.clone(), 4, &[], 0);
            assert!(held == 0 || (held, next) == (1, 2), "{held} {next}");
        }
        s.saw(&[3]);
        assert!(s.bound() && s.draw_row(&mut rows.clone()[..4], None, &[]) == 2);
    }
}

fn think_limit_bounds() {
    let at = |t: tessera_engine_hooks::Thought| (t.inside, t.spent, t.cut);
    assert_eq!(at(LIMIT.of(&[0, 2, 1, 0, 2, 0, 1, 1])), (true, 2, false));
    let (mut open, mut zero) = (LIMIT, LIMIT);
    (open.inside, zero.budget) = (true, 0);
    assert_eq!(at(open.of(&[0, 2, 0])), (false, 1, false));
    let (close, no_open) = (Some(Allowed::One(2)), Some(Allowed::Except(vec![1])));
    let cut = Some(Allowed::Except(vec![1, 9]));
    let few = Allowed::Few(vec![0, 3]);
    let cases: [(_, &[u32], _, _); 9] = [
        (LIMIT, &[1, 0, 0], None, None),
        (LIMIT, &[1, 0, 0, 0], None, close.clone()),
        (LIMIT, &[1, 0, 2, 0, 1, 0, 0], None, close.clone()),
        (LIMIT, &[1, 0, 0, 0, 2], None, cut.clone()),
        (LIMIT, &[1, 0, 0, 0, 2, 0], None, no_open.clone()),
        (LIMIT, &[1, 0, 2], None, None),
        (zero, &[], None, no_open),
        (zero, &[1, 2], None, cut),
        (LIMIT, &[1, 0, 0, 0], Some(&few), Some(few.clone())),
    ];
    for (limit, reply, allowed, want) in cases {
        assert_eq!(
            limit.narrow(limit.of(reply), allowed, None, &[9]),
            want,
            "{reply:?}"
        );
    }
    // Multi-token markers force close sequentially and ban final open.
    let xtml = ThinkLimit {
        open: TokenSeq::from_slice(&[10, 11, 12]).unwrap(),
        close: TokenSeq::from_slice(&[20, 11, 12]).unwrap(),
        budget: 2,
        inside: true,
    };
    assert_eq!(xtml.narrow(xtml.of(&[5]), None, None, &[9]), None);
    assert_eq!(
        xtml.narrow(xtml.of(&[5, 6]), None, None, &[9]),
        Some(Allowed::One(20))
    );
    assert_eq!(
        xtml.narrow(xtml.of(&[5, 6, 20]), None, None, &[9]),
        Some(Allowed::One(11))
    );
    assert_eq!(
        xtml.narrow(xtml.of(&[5, 6, 20, 11]), None, None, &[9]),
        Some(Allowed::One(12))
    );
    // Partial natural close finishes without duplicating the first token.
    assert_eq!(
        xtml.narrow(xtml.of(&[5, 20]), None, None, &[9]),
        Some(Allowed::One(11))
    );
    // After close, ban stop but keep the first open token.
    assert_eq!(
        xtml.narrow(xtml.of(&[5, 6, 20, 11, 12]), None, None, &[9]),
        Some(Allowed::Except(vec![9]))
    );
    // First open token stays allowed until its prefix matches.
    assert_eq!(
        xtml.narrow(xtml.of(&[5, 6, 20, 11, 12, 10]), None, None, &[9]),
        None
    );
    assert_eq!(
        xtml.narrow(xtml.of(&[5, 6, 20, 11, 12, 10, 11]), None, None, &[9]),
        Some(Allowed::Except(vec![12]))
    );
}

fn think_phase_sampling() {
    let phase = ThinkPhase {
        open: TokenSeq::one(1),
        close: TokenSeq::one(2),
        inside: true,
    };
    let sampling = Sampling {
        temperature: 0.0,
        think_temperature: Some(0.9),
        top_p: 0.95,
        top_k: 20,
        min_p: 0.0,
        seed: Some(11),
    };
    let req = Request {
        sampling,
        think_phase: Some(phase),
        ..Request::default()
    };
    assert!(!sampling.greedy() && !req.fast_greedy());
    let mut s = Sampler::of(&req).with_gumbel(true);
    assert!(
        s.in_think() && s.active_temp() == 0.9 && s.gumbel_key(0).unwrap().active_temp() == 0.9
    );
    assert!(s.weights(&mut [1.0, 2.0, 1.8, 1.5], None, &[]).share(2) > 0.0);
    s.saw(&[0, 2]);
    assert!(
        !s.in_think() && s.active_temp() == 0.0 && s.gumbel_key(0).unwrap().active_temp() == 0.0
    );
    assert_eq!(
        s.weights(&mut [1.0, 2.0, 1.8, 1.5], None, &[]).share(1),
        1.0
    );
    s.saw(&[1]);
    assert!(s.in_think() && s.active_temp() == 0.9);
    let mut sure = [
        20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0, 0.0, 1.0, 1.01, 1.0, 1.0,
    ];
    assert_eq!(
        Sampler::of(&req).verify(&[0, 2], &mut sure, 4, &[], 0),
        (2, 1)
    );
    let preq = Request {
        sampling: Sampling {
            temperature: 0.6,
            think_temperature: Some(0.9),
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            seed: Some(7),
        },
        think_phase: Some(phase),
        ..Request::default()
    };
    let ps = Sampler::of(&preq);
    let temps = |d: &[u32]| -> Vec<f32> {
        Pick::of(&preq, &ps, d, 0)
            .into_iter()
            .map(|p| match p {
                Pick::Draw(r) => r.sample.temp,
                _ => -1.0,
            })
            .collect()
    };
    assert_eq!(temps(&[5, 2, 8]), vec![0.9, 0.9, 0.6, 0.6]);
    assert_eq!(temps(&[2, 1, 9]), vec![0.9, 0.6, 0.9, 0.9]);
    let cl = [1.0f32, 1.05, 0.95, 1.02];
    let (mut tp, mut ap) = (Vec::new(), Vec::new());
    for seed in 1u64..=32 {
        let mut t = Sampler::of(&Request {
            sampling: Sampling {
                temperature: 1.0,
                think_temperature: Some(0.0),
                seed: Some(seed),
                ..Sampling::default()
            },
            think_phase: Some(phase),
            ..Request::default()
        });
        tp.push(t.draw_row(&mut cl.clone(), None, &[]));
        t.saw(&[2]);
        ap.push(t.draw_row(&mut cl.clone(), None, &[]));
    }
    assert!(tp.iter().all(|&id| id == 1) && ap.iter().any(|&id| id != 1));
    let gs = Sampling {
        temperature: 0.0,
        think_temperature: Some(1.0),
        top_p: 0.95,
        top_k: 20,
        min_p: 0.0,
        seed: Some(77),
    };
    let gk = GumbelKey {
        sampling: gs,
        think_phase: Some((phase, phase.start())),
        seed: 77,
        pos: 0,
        draft_temp_cap: None,
    };
    let (r0, r1, r2) = (
        [1.5f32, 1.8, 0.2, 1.7],
        [-10.0, -10.0, 20.0, -10.0],
        [2.0, 0.5, 1.9, 2.0],
    );
    let drafted = decode_logits(&[r0, r1, r2].concat(), None, None, (3, false), &[Some(gk)])
        .unwrap()[0]
        .0
        .clone();
    assert_eq!((drafted[1], drafted[2]), (2, 0));
    let (lat, lp) = decode_lattice(
        &[0, 1, 2, 3].repeat(3),
        &[[r0; 4], [r1; 4], [r2; 4]].concat().concat(),
        3,
        4,
        &[Some(gk)],
    )
    .pop()
    .unwrap();
    assert!(lat == drafted && lp.unwrap().iter().all(|v| v.is_finite() && *v <= 0.0));
    let mut ver = Sampler::of(&Request {
        sampling: gs,
        think_phase: Some(phase),
        ..Request::default()
    })
    .with_gumbel(true);
    assert_eq!(
        ver.verify(&drafted, &mut [r0, r1, r2, r2].concat(), 4, &[], 0),
        (3, 0)
    );
}

/// Scanned top k: k best by logit, in id order.
fn top_above_naive() {
    let signed = [-0.0f32, 0.0, -0.0, 0.0, f32::NAN, f32::INFINITY];
    assert_eq!(top_above(&signed, -0.0, 0), []);
    assert_eq!(top_above(&signed, -0.0, 3), [(0, -0.0), (1, 0.0), (3, 0.0)]);
    let (mut s, all) = (0x9e37_79b9_7f4a_7c15u64, Allowed::Except(Vec::new()));
    for case in 0..800usize {
        let (n, k) = ([3, 17, 300, 5003][case % 4], [1, 2, 20, 64, 300][case % 5]);
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) % 512) as f32 / [1.0, 16.0][case % 2]
        };
        let mut v: Vec<f32> = (0..n).map(|_| next()).collect();
        (v[0], v[n - 1]) = [(v[0], v[n - 1]), (f32::NAN, f32::INFINITY)][case % 2];
        if case % 7 == 0 {
            v[n / 2] = f32::NEG_INFINITY;
        }
        let floor = next() / 2.0;
        let mut want: Vec<(u32, f32)> = (0..n as u32).map(|i| (i, v[i as usize])).collect();
        want.retain(|c| c.1.is_finite() && c.1 >= floor);
        want.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        want.truncate(k);
        want.sort_by_key(|c| c.0);
        assert_eq!(top_above(&v, floor, k), want, "case {case}");
        let (temperature, top_p, min_p) =
            [(1.0, 0.95, 0.0), (0.6, 1.0, 0.0), (1.3, 0.5, 0.02)][case % 3];
        let sam = Sampler::new(Sampling {
            temperature,
            top_p,
            top_k: k,
            min_p,
            seed: Some(case as u64),
            ..Sampling::default()
        });
        let edits = [
            Edit {
                id: 0,
                add: -0.7,
                rep: 1.2,
            },
            Edit {
                id: (n / 2) as u32,
                add: -1.1,
                rep: 1.15,
            },
        ];
        assert_eq!(
            sam.weights(&mut v.clone(), None, &edits),
            sam.weights(&mut v, Some(&all), &edits),
            "weights {case}"
        );
    }
}
