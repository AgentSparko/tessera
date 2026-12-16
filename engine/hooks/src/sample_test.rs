use crate::sample::{Sampling, check_top, exp_f32};
use crate::{Request, ThinkLimit, ThinkPhase, TokenSeq};
use tessera_engine_comm::{Reader, Writer};

const LIMIT: ThinkLimit = ThinkLimit {
    open: TokenSeq::one(1),
    close: TokenSeq::one(2),
    budget: 3,
    inside: false,
};

/// `exp_f32` keeps within one ulp of `e^x`.
#[test]
fn exp_f32_within_ulp() {
    assert_eq!(exp_f32(0.0), 1.0);
    let steps = 1 << 20;
    for i in 0..=steps {
        let x = -87.0 * i as f32 / steps as f32;
        let want = f64::from(x).exp();
        let near = want as f32;
        let ulp = f64::from(f32::from_bits(near.to_bits() + 1) - near);
        let err = (f64::from(exp_f32(x)) - want).abs();
        assert!(err <= ulp, "x {x}: off by {} ulp", err / ulp);
    }
}

#[test]
fn top_logprobs_sorted() {
    let logits = [1.0f32, 3.0, 2.0, f32::NEG_INFINITY];
    let (chosen, top) = crate::sample::top_logprobs(&logits, 2, 3);
    let max = 3.0f64;
    let lse = max + ((1.0 - max).exp() + 1.0 + (2.0 - max).exp()).ln();
    assert!((chosen - (2.0 - lse) as f32).abs() < 1e-5);
    assert_eq!(top.len(), 3);
    assert_eq!(top[0].0, 1);
    assert_eq!(top[1].0, 2);
    assert_eq!(top[2].0, 0);
}

/// Follower ranks decode thinking limits, phase, and logprobs.
#[test]
fn think_crosses_ranks() {
    let phase = Some(ThinkPhase {
        open: TokenSeq::one(1),
        close: TokenSeq::one(2),
        inside: true,
    });
    let multi_open = TokenSeq::from_slice(&[10, 11, 12]).unwrap();
    let multi_close = TokenSeq::from_slice(&[20, 11, 12]).unwrap();
    let multi_limit = Some(ThinkLimit {
        open: multi_open,
        close: multi_close,
        budget: 64,
        inside: true,
    });
    let multi_phase = Some(ThinkPhase {
        open: multi_open,
        close: multi_close,
        inside: true,
    });
    for (think, think_phase, think_temperature, logprobs, prompt_logprobs) in [
        (Some(LIMIT), phase, Some(0.9), Some(0), Some(0)),
        (multi_limit, multi_phase, Some(0.6), Some(2), Some(3)),
        (None, None, None, None, None),
        (None, phase, Some(0.0), Some(5), Some(1)),
    ] {
        let mut w = Writer(Vec::new());
        let request = Request {
            think,
            think_phase,
            logprobs,
            prompt_logprobs,
            sampling: Sampling {
                think_temperature,
                ..Sampling::default()
            },
            ..Request::default()
        };
        request.encode(&mut w);
        let got = Request::decode(&mut Reader(&w.0)).map(|r| {
            (
                r.think,
                r.think_phase,
                r.sampling.think_temperature,
                r.logprobs,
                r.prompt_logprobs,
            )
        });
        assert_eq!(
            got,
            Some((
                think,
                think_phase,
                think_temperature,
                logprobs,
                prompt_logprobs
            ))
        );
    }
    assert_eq!(crate::sample::prompt_lp_chunk(154_880, 8192, 192), 324);
    assert_eq!(crate::sample::prompt_lp_chunk(248_320, 8192, 192), 202);
    assert_eq!(crate::sample::prompt_lp_chunk(154_880, 8192, 64), 108);
    assert_eq!(crate::sample::prompt_lp_chunk(64, 16, 192), 16);
    let p = crate::sample::PromptLpPlan::of(0, 4, 8, 2, 2);
    assert!(!p.is_last && !p.need_gen && p.scored() == 2 && p.picks() == vec![2, 3]);
    let p2 = crate::sample::PromptLpPlan::of(0, 4, 4, 2, 3);
    assert!(p2.is_last && p2.need_gen && p2.scored() == 0 && p2.picks() == vec![3]);
    let p3 = crate::sample::PromptLpPlan::of(0, 1, 1, 0, 0);
    assert!(p3.is_last && !p3.need_gen && p3.pick_n == 0 && p3.picks().is_empty());
    let p4 = crate::sample::PromptLpPlan::of(0, 9, 9, 0, 8);
    assert!(
        p4.is_last && !p4.need_gen && p4.pick_n > 0 && p4.scored() == 0 && p4.picks().is_empty()
    );
}

/// Device picks off a normal logit take the host argmax.
#[test]
fn device_top_falls_back() {
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let logits = [1.0, inf, 2.0, 3.0, 4.0, 1.5, nan, -inf, nan];
    let mut ids = [1, 1, 3];
    check_top(&mut ids, |_| true, 3, |r| Ok::<_, ()>(logits[r].to_vec())).unwrap();
    assert_eq!(ids, [2, 1, 0]);
}
