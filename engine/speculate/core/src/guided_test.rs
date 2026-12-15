use crate::guided::{GuidedSeq, walk_ff};
use tessera_engine_hooks::Request;
use tessera_engine_hooks::guide::{Allowed, Fault, Guide, Rules};
use tessera_engine_hooks::sample::plan::WalkPlan;
use tessera_engine_hooks::sample::{Sampler, Sampling};

#[derive(Clone)]
struct MockGuide(usize, Vec<Action>);

#[derive(Clone)]
enum Action {
    Pick(Allowed),
    Force(Vec<u32>),
    End,
}

impl Guide for MockGuide {
    fn allowed(&mut self) -> Result<Allowed, Fault> {
        match self.1.get(self.0) {
            Some(Action::Pick(a)) => Ok(a.clone()),
            _ => Ok(Allowed::Any),
        }
    }

    fn forced(&mut self) -> Vec<u32> {
        if let Some(Action::Force(ids)) = self.1.get(self.0) {
            self.0 += 1;
            return ids.clone();
        }
        Vec::new()
    }

    fn accept(&mut self, id: u32) -> Result<(), Fault> {
        match self.1.get(self.0) {
            Some(Action::Pick(a)) if a.allows(id) => {
                self.0 += 1;
                Ok(())
            }
            _ => Err("bad".into()),
        }
    }

    fn done(&self) -> bool {
        matches!(self.1.get(self.0), Some(Action::End))
    }

    fn fork(&self) -> Option<Box<dyn Guide>> {
        Some(Box::new(self.clone()))
    }
}

#[test]
fn walk_ff_splices_span() {
    let g = MockGuide(
        0,
        vec![
            Action::Pick(Allowed::Few(vec![10, 11])),
            Action::Force(vec![20, 21, 22]),
            Action::Pick(Allowed::Few(vec![30, 31])),
            Action::Force(vec![40]),
            Action::Pick(Allowed::Few(vec![50, 51])),
            Action::End,
        ],
    );
    let first: Rules = (Allowed::Few(vec![10, 11]), Vec::new());
    let w = |d: &[u32], m, s| walk_ff(&g, first.clone(), d, m, s, 0, Some(None), |_| true);
    let plan = w(&[10, 99], 8, &[]);
    assert_eq!(plan.tokens, vec![10, 20, 21, 22]);
    assert_eq!(plan.forced, vec![false, true, true, true]);
    assert_eq!(plan.rules[4].0, Allowed::Few(vec![30, 31]));
    assert_eq!(plan.pick_rows(5).0, vec![5, 9]);
    assert_eq!(plan.expand_ids(&[10, 31]), vec![10, 20, 21, 22, 31]);
    assert!(w(&[10], 3, &[]).tokens.is_empty());
    assert_eq!(w(&[10], 8, &[21]).tokens, vec![10, 20]);
    // Cursor aligns across multiple forced spans when drafts match.
    let mp = w(&[10, 20, 21, 22, 30, 40, 50], 8, &[]);
    assert_eq!(mp.tokens, vec![10, 20, 21, 22, 30, 40, 50]);
    assert_eq!(mp.forced, vec![false, true, true, true, false, true, false]);
    assert_eq!(mp.pick_rows(0).0, vec![0, 4, 6, 7]);
    assert_eq!(
        w(&[10, 20, 21, 22, 30, 99], 8, &[]).tokens,
        vec![10, 20, 21, 22, 30, 40]
    );
}

#[test]
fn seq_drains_forced() {
    let g = MockGuide(
        0,
        vec![
            Action::Pick(Allowed::Few(vec![10, 11])),
            Action::Force(vec![20, 21]),
            Action::Pick(Allowed::Few(vec![30, 31])),
            Action::Force(vec![40]),
            Action::Pick(Allowed::Few(vec![50])),
        ],
    );
    let plan = WalkPlan {
        tokens: vec![10, 20, 21, 30, 40],
        forced: vec![false, true, true, false, true],
        rules: vec![
            (Allowed::Few(vec![10, 11]), Vec::new()),
            (Allowed::Any, Vec::new()),
            (Allowed::Any, Vec::new()),
            (Allowed::Few(vec![30, 31]), Vec::new()),
            (Allowed::Any, Vec::new()),
            (Allowed::Few(vec![50]), Vec::new()),
        ],
    };
    for (acc, bonus, want, q) in [
        (3, 30, vec![10, 20, 21, 30, 40], &[40u32][..]),
        (5, 50, vec![10, 20, 21, 30, 40, 50], &[][..]),
    ] {
        let mut req = Request {
            guide: Some(Box::new(g.clone())),
            ..Request::default()
        };
        let mut gs = GuidedSeq::of(&mut req).unwrap();
        let mut out = Vec::new();
        assert!(
            gs.settle(None, |id, _| {
                out.push(id);
                None
            })
            .is_none()
        );
        let done = gs.apply_accepted(&plan, 0, acc, bonus, Vec::new(), None, |id, _| {
            out.push(id);
            None
        });
        assert_eq!((done, out, gs.queue()), (None, want, q));
    }
}

#[test]
fn verify_plan_sparse_lps() {
    let plan = WalkPlan {
        tokens: vec![1, 2, 3],
        forced: vec![false, true, true],
        rules: vec![
            (Allowed::Few(vec![0, 1]), Vec::new()),
            (Allowed::Any, Vec::new()),
            (Allowed::Any, Vec::new()),
            (Allowed::Few(vec![2, 3]), Vec::new()),
        ],
    };
    let mut s = Sampler::new(Sampling::default());
    let mut logits = vec![0.1, 5.0, 9.0, 0.0, 9.0, 8.0, 1.0, 4.0];
    let (acc, bonus, lps) = s.verify_plan_lps(&plan, 0, (&[], 0), &mut logits, 4, Some(2));
    assert_eq!((acc, bonus, lps.len()), (3, 3, 2));
    let mut rej = vec![6.0, 1.0, 9.0, 0.0, 0.0, 0.0, 0.0, 5.0];
    let (acc2, bonus2, lps2) = s.verify_plan_lps(&plan, 0, (&[], 0), &mut rej, 4, Some(2));
    assert_eq!((acc2, bonus2, lps2.len()), (0, 0, 1));
    let sp = Sampling {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        seed: Some(0),
        ..Sampling::default()
    };
    let eq_plan = WalkPlan {
        tokens: vec![1, 2],
        forced: vec![false, true],
        rules: vec![
            (Allowed::Few(vec![0, 1, 2]), Vec::new()),
            (Allowed::Any, Vec::new()),
            (Allowed::Few(vec![0, 1, 2]), Vec::new()),
        ],
    };
    let (mut sa, mut sb) = (Sampler::new(sp), Sampler::new(sp));
    let mut la = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mut lb = la[..3].to_vec();
    let (acc3, bonus3, lps3) = sa.verify_plan_lps(&eq_plan, 0, (&[], 0), &mut la, 3, Some(2));
    let (direct, dlp) = sb.draw_lp(&mut lb, Some(&Allowed::Few(vec![0, 1, 2])), &[], Some(2));
    assert_eq!((acc3, bonus3, &lps3[0]), (0, direct, &dlp));
    assert_eq!(sa.unit(), sb.unit());
}

#[test]
fn min_tokens_eos_guide() {
    let g = MockGuide(0, vec![Action::Pick(Allowed::Few(vec![7, 8])), Action::End]);
    let mut req = Request {
        guide: Some(Box::new(g)),
        stop: vec![7, 8],
        min_tokens: 1,
        max_tokens: 4,
        ..Request::default()
    };
    let mut gs = GuidedSeq::of(&mut req).unwrap();
    assert!(gs.settle(None, |_, _| None).is_none());
    assert_eq!(gs.greedy_next(None).0, Allowed::Few(vec![7, 8]));
    let mut made = 0usize;
    let done = gs.take_one(7, None, None, |id, _| {
        tessera_engine_hooks::sample::take(&req, &mut made, id, || true)
    });
    assert_eq!((made, done), (1, Some(tessera_engine_hooks::Reason::Stop)));
    // Think close token survives min_tokens ban.
    let treq = Request {
        stop: vec![2],
        min_tokens: 2,
        max_tokens: 4,
        think: Some(tessera_engine_hooks::ThinkLimit {
            open: tessera_engine_hooks::TokenSeq::one(1),
            close: tessera_engine_hooks::TokenSeq::one(2),
            budget: 0,
            inside: true,
        }),
        ..Request::default()
    };
    let mut sampler = Sampler::of(&treq);
    let mut logits = vec![0.0, 0.0, -5.0, 9.0];
    let (id, _) = sampler.draw_lp_held(&mut logits, None, &[], (&treq.stop, treq.min_tokens), None);
    assert_eq!(id, 2);
    // Plain min_tokens without think still bans stop on host logits.
    let hreq = Request {
        stop: vec![0],
        min_tokens: 2,
        max_tokens: 4,
        logprobs: Some(1),
        ..Request::default()
    };
    let mut hs = Sampler::of(&hreq);
    let mut hl = vec![9.0, 2.0, 1.0];
    let (hid, _) = hs.draw_lp_held(&mut hl, None, &[], (&hreq.stop, hreq.min_tokens), Some(1));
    assert_eq!(hid, 1);
    // Short bitmask bans stop id and keeps tail tokens.
    let short = Allowed::Bits(vec![u32::MAX]);
    let mut bl = vec![0.0; 65];
    bl[32] = 9.0;
    bl[33] = 5.0;
    bl[64] = 8.0;
    let (bid, _) = hs.draw_lp_held(&mut bl, Some(&short), &[], (&[32], 1), None);
    assert_eq!(bid, 64);
}
