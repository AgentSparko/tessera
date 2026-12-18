//! Exactness, lattice, and Philox unit tests for Gumbel-Max coupling.
use super::{GumbelKey, bits_to_uniform, draw_logits, noise, philox4x32, walk_lattice};
use crate::Allowed;
use crate::sample::{Sampler, Sampling, Target, accept};
#[test]
fn philox_exact_kl() {
    assert_eq!(
        philox4x32([0, 0, 0, 0], [0, 0]),
        [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
    );
    for b in [0u64, (1u64 << 52) - 1] {
        let u = bits_to_uniform(b);
        assert!(u > 0.0 && u < 1.0 && (-(-u.ln()).ln()).is_finite());
    }
    let inf = Sampling {
        temperature: f32::INFINITY,
        ..Sampling::default()
    };
    let wi = Sampler::new(inf).weights(&mut [f32::MAX, -f32::MAX], None, &[]);
    assert!((wi.share(0) - 0.5).abs() < 1e-6 && (wi.share(1) - 0.5).abs() < 1e-6);
    let logits = [2.1f32, 1.8, 1.5, 1.0, 0.4, -0.2, -1.0, -2.5];
    let cfgs = [
        (0.6f32, 1.0f32, 0usize, 0.0f32, None),
        (0.8, 0.92, 6, 0.02, Some(Allowed::Except(vec![1, 5]))),
        (1.0, 1.0, 0, 0.0, None),
    ];
    let n = 100_000usize;
    for (ci, &(temperature, top_p, top_k, min_p, ref allowed)) in cfgs.iter().enumerate() {
        let seed = 9001 + ci as u64;
        let mut cfg = Sampling::default();
        (cfg.temperature, cfg.top_p, cfg.top_k, cfg.min_p, cfg.seed) =
            (temperature, top_p, top_k, min_p, Some(seed));
        let w = Sampler::new(cfg).weights(&mut logits.clone(), allowed.as_ref(), &[]);
        let (mut counts, rows) = (vec![0usize; logits.len()], [w.clone(), w.clone()]);
        for pos in 0..n as u64 {
            let id = w.draw_gumbel(seed, pos);
            let adv = (pos as u32) % logits.len() as u32;
            let (acc, bonus) = accept(&[adv], Target::Gumbel(&rows, seed, pos));
            assert_eq!(if acc == 1 { adv } else { bonus }, id);
            counts[id as usize] += 1;
        }
        let mut chi2 = 0.0f64;
        for (id, &c) in counts.iter().enumerate() {
            let p = f64::from(w.share(id as u32));
            if p == 0.0 {
                assert_eq!(c, 0);
            } else {
                chi2 += (c as f64 - p * n as f64).powi(2) / (p * n as f64);
            }
        }
        assert!(chi2 < 24.32, "cfg {ci}: chi2={chi2:.2}");
    }
}
#[test]
fn lattice_couples() {
    let mut cfg = Sampling::default();
    (cfg.temperature, cfg.top_p, cfg.seed) = (0.9, 0.95, Some(314));
    let key_of = |sampling, seed, pos| GumbelKey {
        sampling,
        think_phase: None,
        seed,
        pos,
        draft_temp_cap: None,
    };
    let key = key_of(cfg, 314, 10);
    let (r0, r1) = ([1.2f32, 2.0, 1.9, 0.5], [0.7f32, 1.5, 2.1, 1.8]);
    let drafted = draw_logits(
        &[r0, r1].concat(),
        4,
        2,
        Some(key),
        None,
        None,
        &mut Vec::new(),
    )
    .unwrap();
    let mut ver = Sampler::new(cfg).with_gumbel(true);
    ver.gumbel = Some((314, 10));
    let (accepted, _) = ver.verify(&drafted, &mut [r0, r1, r0].concat(), 4, &[], 0);
    assert_eq!(accepted, 2);
    let scores = [[r0; 4], [r1; 4]].concat().concat();
    let (lat, lp) = walk_lattice(&[0, 1, 2, 3, 0, 1, 2, 3], &scores, 2, 4, Some(key));
    assert_eq!(lat, drafted);
    assert!(lp.iter().all(|v| v.is_finite() && *v <= 0.0) && noise(1, 2, 3).is_finite());
    // NaN lattice score reports NaN confidence and rejects short slices.
    assert!(walk_lattice(&[0, 1], &[0.0, f32::NAN, 0.0, 0.0], 1, 2, None).1[0].is_nan());
    assert!(super::decode_logits(&r0, Some(&[]), None, (1, false), &[None]).is_none());
    assert!(super::decode_logits(&[], None, None, (2, false), &[Some(key)]).is_none());
    let mut tie = Sampling::default();
    (tie.temperature, tie.top_k, tie.seed) = (1.0, 1, Some(9));
    let (tied, _) = walk_lattice(&[7, 3], &[1.0; 4], 1, 2, Some(key_of(tie, 9, 0)));
    assert_eq!(tied, vec![3]);
    let m4 = [10u32, 11, 12, 13];
    for (markov, k) in [(false, None), (true, Some(key))] {
        assert!(
            super::decode_logits_mapped(&r0, Some(&[4]), None, (1, markov), &[k], Some(&m4))
                .is_none()
        );
    }
}
