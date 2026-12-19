use tessera_engine::comm::Sockets;
use tessera_engine::qwen4_exp::{Config, Moe, mtp_config, mtp_stepper, mtp_tap_layer, stepper};
use tessera_engine::testing::{float_weights, loopback_links, ple_table, two_place};
use tessera_engine::{Engine, PleStore, Recipe, Row, Settings};
use tessera_engine_hooks::Hooks;
use tessera_speculate_draft::{Drafter, MtpDrafter};

fn pair(s: &Settings, links: Option<[Sockets; 2]>) -> (Engine, MtpDrafter) {
    let mut c = Config::tiny();
    c.stack.taps = vec![mtp_tap_layer(&c)];
    (c.stack.max_seqs, c.stack.max_context) = (1, 24);
    let (g, mg) = (stepper::<Moe>(&c), mtp_stepper::<Moe>(&mtp_config(&c)));
    let (r, (gc, mc)) = (&Recipe::default(), (g.clone(), mg.clone()));
    let (mut e, mut d) = match links {
        Some([sums, ctl]) => {
            let [t, m] = Drafter::share_transport(Box::new(sums));
            (
                Engine::open_ranked(gc, 24, (r, s), two_place(true), t, Box::new(ctl)).unwrap(),
                MtpDrafter::open_ranked(mc, 24, (r, s), two_place(true), m).unwrap(),
            )
        }
        None => (
            Engine::open(gc, 24, r, s).unwrap(),
            MtpDrafter::open(mc, 24, r, s).unwrap(),
        ),
    };
    e.load(&float_weights(&g, 31)).unwrap();
    d.load(&float_weights(&mg, 37)).unwrap();
    e.set_ple(PleStore::open(ple_table().1).unwrap());
    (e, d)
}

fn probe(s: &Settings, tp: bool) -> (Vec<u32>, bool, bool) {
    let toks = [(0u32, 1u32), (1, 3), (2, 5), (3, 2)];
    let hid_of = |n| -> Vec<f32> { (0..n).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect() };
    let [[s0, s1], [c0, c1]] = loopback_links();
    let sf = s.clone();
    let f = tp.then(|| {
        std::thread::spawn(move || {
            let (mut t, mut d) = pair(&sf, Some([s1, c1]));
            t.follow().unwrap();
            let h = hid_of(d.hidden());
            for (p, tok) in toks {
                d.step_taps(&mut t, p, &[tok], &h).unwrap();
            }
        })
    });
    let (mut t, mut d) = pair(s, tp.then_some([s0, c0]));
    let mut out = Vec::new();
    let push = |out: &mut Vec<u32>, v: &[f32]| out.extend(v.iter().map(|x| x.to_bits()));
    for (position, token) in toks {
        let (ids, p) = t
            .step_taps(&[Row {
                slot: 0,
                token,
                position,
            }])
            .unwrap();
        out.extend(ids);
        push(&mut out, &p);
    }
    let side = t.runner().plan().steps.iter().any(|st| st.lane == 3);
    let _ = tp.then(|| t.dismiss().unwrap());
    let h = hid_of(d.hidden());
    for (p, tok) in toks {
        let outs = d.step_taps(&mut t, p, &[tok], &h).unwrap();
        assert!(outs.len() >= 2);
        outs.iter().for_each(|o| push(&mut out, o));
    }
    let _ = f.map(|h| h.join().unwrap());
    (out, side, d.has_lane(3))
}

fn check_pair(base: &Settings, tp: bool) {
    let run = |r| {
        let mut s = base.clone();
        s.legacy_knobs = vec![("lanes:router".into(), r)];
        probe(&s, tp)
    };
    let off = run(0);
    assert!(!off.1 && !off.2, "tp={tp}");
    let want = (off.0, true, true);
    for _ in 0..3 {
        assert_eq!(run(1), want, "tp={tp}");
    }
}

#[test]
fn router_lane_outputs() {
    for base in tessera_run_device::testing::runs() {
        if base.gpu() == Some(tessera_lower::Backend::Cuda) {
            check_pair(&base, false);
            check_pair(&base, true);
        }
    }
}
