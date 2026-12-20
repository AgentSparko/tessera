use super::BatchCore;
use super::admit::Ask;
use super::mode::{Flight, Mode};
use super::tuned::lone;
use crate::dual::DualSelector;
use crate::spec_len::SpecLen;
use tessera_engine::testing::open_engine;
use tessera_lower::{Reader, Writer};
use tessera_lower::{Recipe, Settings};
use tessera_models::decoder::{Config, stepper};
use tessera_models::shared::Swiglu;
use tessera_speculate_core::adaptive::ModeTokens;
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
    let big = (1usize << 32) + 1;
    let mut mtoks = ModeTokens::default();
    mtoks.backticks.insert(9, "```".to_owned());
    (mtoks.tool_open, mtoks.tool_close) = (vec![3, 4], vec![5]);
    let sel = DualSelector::new(SpecLen::fixed(1), SpecLen::fixed(2))
        .with_dwell(big + 1)
        .with_probe(big + 4)
        .with_mode_tokens(mtoks.clone());
    let mut sw = Writer(Vec::new());
    sel.encode(&mut sw);
    let sdec = DualSelector::decode(&mut Reader(&sw.0)).unwrap();
    assert_eq!((sdec.dwell, sdec.probe_every), (big + 1, big + 4));
    assert_eq!(sdec.mode_tokens(), mtoks);
}

/// Served `spec` knobs: recipe or env, then the chip table.
#[test]
fn served_spec_knobs() {
    fn at(k: &tessera_lower::Knobs, chip: &str, kernel: &str, name: &str) -> Option<usize> {
        let target = tessera_lower::module::Target { rows: 0, chip };
        super::tuned::served_knob(k, kernel, name, &target)
    }
    let none = tessera_lower::Knobs::default();
    assert_eq!(at(&none, "0xe223", "spec", "exact_sampled"), Some(1));
    assert_eq!(at(&none, "0x1234", "spec", "exact_sampled"), None);
    for (spec, want) in [("spec:exact_sampled=0", 0), ("spec:exact_sampled=1", 1)] {
        let mut set = tessera_lower::Knobs::default();
        set.parse(spec).unwrap();
        assert_eq!(at(&set, "0xe223", "spec", "exact_sampled"), Some(want));
        assert_eq!(at(&set, "0x1234", "spec", "exact_sampled"), Some(want));
    }
    let mut set = tessera_lower::Knobs::default();
    set.parse("batch:rows=7").unwrap();
    let t = tessera_lower::module::Target {
        rows: 0,
        chip: "0xe223",
    };
    assert_eq!(
        at(&set, "0xe223", "batch", "rows"),
        set.at("batch", "rows", &t)
    );
    assert_eq!(at(&none, "0xe223", "batch", "decode_steps"), None);
    with_core(|core| {
        assert!(core.residual_verify);
        core.tune(&|k, n| at(&none, "0xe223", k, n));
        assert!(!core.residual_verify);
        core.tune(&|k, n| at(&none, "0x1234", k, n));
        assert!(core.residual_verify);
    });
}
