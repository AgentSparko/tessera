use super::BatchCore;
use super::admit::Ask;
use super::mode::{Flight, Mode};
use super::tuned::{Policy, lone};
use super::wire::{decode_round, encode_round};
use crate::solo::decode_told;
use crate::suffix::SuffixCfg;
use tessera_engine::testing::open_engine;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::Error;
use tessera_lower::{Recipe, Settings};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_testkit::{Noise, weights};
use tessera_trace::Norm;

const ASK: Ask = Ask {
    busy: true,
    free: 300,
    prompt: 100,
};
const ONE: Flight = Flight {
    active: 1,
    prefilling: 0,
};

fn with_core(check: impl FnOnce(&mut BatchCore)) {
    let g = stepper::<Norm, Swiglu>(&Config::toy(2, 32));
    let (recipe, settings) = (Recipe::default(), Settings::default());
    let mut engine = open_engine(&g, &weights(&g, &mut Noise(3)), 32, &recipe, &settings);
    check(&mut BatchCore::new(&mut engine, 2, 32, false));
}

fn probe(core: &mut BatchCore) -> (usize, [usize; 2], bool) {
    (core.prefill_chunk, core.pool, core.admit.admit(ASK))
}

#[test]
fn knobs_set_policies() {
    with_core(|core| {
        assert_eq!(
            (probe(core), core.grown(8)),
            ((2048, [200, 200], false), 16)
        );
        let set = |_: &str, name: &str| (name != "keep_percent").then_some(150);
        core.tune(&set);
        assert_eq!(probe(core), (150, [150, 200], true));
        assert_eq!(core.draft_temp_cap_milli, 150);
        assert_eq!(core.draft_temp_cap(), Some(0.15));
        assert_eq!(core.prefill_cap(false), 150);
        assert_eq!(core.prefill_cap(true), 150);
        let cap = |k: &str, name: &str| (k == "batch" && name == "prefill_rows").then_some(64);
        core.tune(&cap);
        assert_eq!((core.prefill_cap(false), core.prefill_cap(true)), (150, 64));
        core.tune(&|_, _| None);
        assert_eq!(
            (core.prefill_cap(false), core.prefill_cap(true)),
            (150, 150)
        );
        assert_eq!(core.draft_temp_cap_milli, 0);
        assert_eq!(core.draft_temp_cap(), None);
        assert_eq!(probe(core), (150, [200, 200], false));
        let mode = lone(&set);
        assert_eq!((mode.promote(ONE, 149), mode.tail(150)), (false, true));
    });
}

#[test]
fn policy_sends_depth_probe() {
    let sent = Policy {
        chunk: 64,
        prefill_rows: 0,
        pool: [150, 200],
        lone: lone(&|_, _| Some(3)),
        probe: 7,
        suffix: SuffixCfg {
            min_len: 5,
            max_k: 12,
            bypass_min: 7,
        },
        gumbel: false,
        draft_temp_cap_milli: 0,
        draft_off: false,
    };
    let mut w = Writer(Vec::new());
    sent.encode(&mut w);
    assert_eq!(Policy::decode(&mut Reader(&w.0)), Some(sent));
    let capped = Policy {
        gumbel: true,
        draft_temp_cap_milli: 500,
        ..sent
    };
    let mut wc = Writer(Vec::new());
    capped.encode(&mut wc);
    assert_eq!(Policy::decode(&mut Reader(&wc.0)), Some(capped));
    assert_eq!(wc.0.len(), w.0.len() + 8);
    let off = Policy {
        draft_off: true,
        ..capped
    };
    let mut wo = Writer(Vec::new());
    off.encode(&mut wo);
    assert_eq!(Policy::decode(&mut Reader(&wo.0)), Some(off));
    let capped_pf = Policy {
        prefill_rows: 32,
        ..off
    };
    let mut wp = Writer(Vec::new());
    capped_pf.encode(&mut wp);
    assert_eq!(Policy::decode(&mut Reader(&wp.0)), Some(capped_pf));
    let round = encode_round((9, 0), (&[1], &[]), (None, sent, &[], None));
    assert!(decode_told(&round, decode_round).unwrap().is_some());
    let spec = crate::spec_len::SpecLen::fixed(3).tuned(&|_, n| (n == "lp_scale").then_some(1450));
    let synced = encode_round((9, 4), (&[], &[]), (None, off, &[], Some(&spec)));
    let decoded = decode_told(&synced, decode_round).unwrap().unwrap();
    assert_eq!((decoded.0, decoded.6), ((9, 4), Some(spec)));
    let cut = decode_told(&round[..round.len() - 1], decode_round);
    assert!(matches!(cut, Err(Error::Wire)));
    assert!(decode_told(&[], decode_round).unwrap().is_none());
}
