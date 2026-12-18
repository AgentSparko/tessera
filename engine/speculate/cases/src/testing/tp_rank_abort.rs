//! Rank host-transport abort and separate-control drain tests.
use super::tp_kv_grow::{dflash_pair, dfly_graphs, load_dfly, open_target, req, vocab_of};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use tessera_engine::Recipe;
use tessera_engine::comm::{Error as CommError, Transport};
use tessera_engine::testing::{float_weights, host_settings, loopback_links, two_place};
use tessera_engine_hooks::{Error as HookError, Hooks, TapsIn};
use tessera_graph::{DimExpr, Node, NodeId, Op, Role, Shape, TensorType, View};
use tessera_run::Error as RunError;
use tessera_speculate::{BatchDFlash, DflyDrafter, Drafter};
use tessera_speculate_core::dfly::DflySeq;
struct CapTransport<T> {
    inner: T,
    cap: usize,
    armed: Arc<AtomicBool>,
}
impl<T: Transport> Transport for CapTransport<T> {
    fn rank(&self) -> u32 {
        self.inner.rank()
    }
    fn ranks(&self) -> u32 {
        self.inner.ranks()
    }
    fn exchange(&mut self, part: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        if self.armed.load(Ordering::SeqCst) && part.len() > self.cap {
            return Err(CommError::Fit("cap".into()));
        }
        self.inner.exchange(part)
    }
}
/// Separate-control drafter agrees on sums before control on Fit.
pub fn tp_drafter_sums_first() {
    let (tg, dg, _) = dflash_pair();
    let prompt = [1u32, 2, 3];
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let [[ds0, ds1], _] = loopback_links();
    let armed = Arc::new(AtomicBool::new(false));
    let (tg_f, dg_f, r_f, st_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let mut te = open_target(&tg_f, 197, (&r_f, &st_f), Box::new(s1), Box::new(c1));
        let mut dr = open_dflash_cap(dg_f.clone(), &st_f, Box::new(ds1));
        dr.load(&float_weights(&dg_f, 211)).unwrap();
        let mut b = BatchDFlash::new(&mut te, &mut dr).unwrap();
        b.follow().is_err()
    });
    let capped = CapTransport {
        inner: ds0,
        cap: 16,
        armed: armed.clone(),
    };
    let mut te = open_target(&tg, 197, (&recipe, &settings), Box::new(s0), Box::new(c0));
    let mut dr = open_dflash_cap(dg.clone(), &settings, Box::new(capped));
    dr.load(&float_weights(&dg, 211)).unwrap();
    let mut b = BatchDFlash::new(&mut te, &mut dr).unwrap();
    armed.store(true, Ordering::SeqCst);
    b.submit(req(&prompt, 4), Box::new(|_| true));
    let mut res = Ok(true);
    while matches!(res, Ok(true)) {
        res = b.step();
    }
    assert!(f.join().unwrap() && res.is_err());
}
fn open_dflash_cap(
    dg: tessera_graph::Graph,
    st: &tessera_engine::Settings,
    ds: Box<dyn Transport>,
) -> Drafter {
    Drafter::open_ranked(
        dg,
        64,
        4,
        0,
        (&Recipe::default(), st),
        two_place(false),
        ds,
        None,
    )
    .unwrap()
}
/// Ragged `agree_bytes` Fit aborts cleanly across ranks.
pub fn tp_agree_bytes_fit() {
    let (tg, dg, _) = dflash_pair();
    let vocab = vocab_of(&dg);
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let armed = Arc::new(AtomicBool::new(false));
    let bar = Arc::new(Barrier::new(2));
    let (tg_f, dg_f, r_f, st_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let (armed_f, bar_f) = (Arc::clone(&armed), Arc::clone(&bar));
    let f = std::thread::spawn(move || {
        let cap1 = CapTransport {
            inner: s1,
            cap: 256,
            armed: armed_f,
        };
        let [ts, ds] = Drafter::share_transport(Box::new(cap1));
        let mut te = open_target(&tg_f, 197, (&r_f, &st_f), ts, Box::new(c1));
        let mut dr = open_dflash_cap(dg_f, &st_f, Box::new(ds));
        bar_f.wait();
        bar_f.wait();
        let err = dr.agree_solo_cfg(&mut te, 64, false);
        let ok = matches!(err, Err(HookError::Rows));
        te.agree_sums_prep(Ok(())).unwrap();
        ok
    });
    let cap0 = CapTransport {
        inner: s0,
        cap: 256,
        armed: Arc::clone(&armed),
    };
    let [ts, ds] = Drafter::share_transport(Box::new(cap0));
    let mut te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c0));
    let mut dr = open_dflash_cap(dg, &settings, Box::new(ds));
    dr.set_d2t((0..vocab).collect()).unwrap();
    bar.wait();
    armed.store(true, Ordering::SeqCst);
    bar.wait();
    let err = dr.agree_solo_cfg(&mut te, 64, false);
    let ok = matches!(err, Err(HookError::Run(RunError::Comm(CommError::Fit(_)))));
    te.agree_sums_prep(Ok(())).unwrap();
    assert!(f.join().unwrap() && ok);
}
/// Short DFly `Tokens` output fails vote without panicking.
pub fn tp_dfly_short_ids() {
    let (_, tg, dg, dcfg) = dfly_graphs();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    fn mk_seqs(taps: &[f32]) -> [DflySeq<'_>; 2] {
        [0u32, 1].map(|slot| DflySeq {
            slot,
            ctx_start: 0,
            ctx_len: 1,
            taps: TapsIn::Host(taps),
            anchor_row: 0,
            anchor_pos: 1,
            mrope_delta: 0,
            bonus_tok: 1,
        })
    }
    let mask = dcfg.mask_token;
    let open = move |tg_g: &tessera_graph::Graph,
                     dg_g: &tessera_graph::Graph,
                     r: &Recipe,
                     st: &tessera_engine::Settings,
                     s,
                     c| {
        let [ts, ds] = Drafter::share_transport(Box::new(s));
        let te = open_target(tg_g, 7, (r, st), ts, Box::new(c));
        let mut dr =
            DflyDrafter::open_ranked(dg_g.clone(), 64, mask, (r, st), two_place(false), ds)
                .unwrap();
        load_dfly(&mut dr, &float_weights(dg_g, 19));
        (te, dr)
    };
    let (tg_f, dg_f, r_f, st_f) = (tg.clone(), dg.clone(), recipe.clone(), settings.clone());
    let f = std::thread::spawn(move || {
        let (mut te, mut dr) = open(&tg_f, &dg_f, &r_f, &st_f, s1, c1);
        let outs = &mut dr.core.graph.entries[0].outputs;
        let at = outs.iter().position(|p| p.role == Role::Tokens).unwrap();
        let src = outs[at].node;
        let n = dr.core.graph.node(src);
        let ty = TensorType {
            shape: Shape(vec![DimExpr::Const(1)]),
            ..n.ty.clone()
        };
        let (sliced, numerics) = (NodeId(dr.core.graph.nodes.len() as u32), n.numerics);
        dr.core.graph.nodes.push(Node {
            op: Op::View(View::Slice {
                axis: 0,
                start: 0.into(),
                len: 1.into(),
            }),
            args: vec![src],
            ty,
            numerics,
        });
        dr.core.graph.entries[0].outputs[at].node = sliced;
        let taps = vec![0.0f32; dr.tap_width()];
        let seqs = mk_seqs(&taps);
        let wants = dr.draft_wants();
        let ok = matches!(
            dr.step_batch_synced(&mut te, &seqs, wants, true),
            Err(HookError::Rows)
        );
        te.agree_sums_prep(Ok(())).unwrap();
        ok
    });
    let (mut te, mut dr) = open(&tg, &dg, &recipe, &settings, s0, c0);
    let taps = vec![0.0f32; dr.tap_width()];
    let seqs = mk_seqs(&taps);
    let wants = dr.draft_wants();
    let ok = matches!(
        dr.step_batch_synced(&mut te, &seqs, wants, true),
        Err(HookError::RowPlace)
    );
    te.agree_sums_prep(Ok(())).unwrap();
    assert!(f.join().unwrap() && ok);
}
/// Batched D2T preflight and control Fit abort cleanly across ranks.
pub fn tp_batch_d2t_cap() {
    let (tg, dg, _) = dflash_pair();
    let vocab = vocab_of(&dg);
    let d2t: Vec<u32> = (0..vocab).collect();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[s0, s1], [c0, c1]] = loopback_links();
    let armed_c = Arc::new(AtomicBool::new(false));
    let armed_s = Arc::new(AtomicBool::new(false));
    let bar = Arc::new(Barrier::new(2));
    let (tg_f, dg_f, r_f, st_f, d2t_f) = (
        tg.clone(),
        dg.clone(),
        recipe.clone(),
        settings.clone(),
        d2t.clone(),
    );
    let (ac_f, as_f, bar_f) = (Arc::clone(&armed_c), Arc::clone(&armed_s), Arc::clone(&bar));
    let f = std::thread::spawn(move || {
        let cs = CapTransport {
            inner: s1,
            cap: 64,
            armed: as_f,
        };
        let cc = CapTransport {
            inner: c1,
            cap: 64,
            armed: ac_f,
        };
        let [ts, ds] = Drafter::share_transport(Box::new(cs));
        let mut te = open_target(&tg_f, 197, (&r_f, &st_f), ts, Box::new(cc));
        let mut dr = open_dflash_cap(dg_f, &st_f, Box::new(ds));
        dr.set_d2t(d2t_f).unwrap();
        bar_f.wait();
        bar_f.wait();
        let ok_ctrl = BatchDFlash::new(&mut te, &mut dr).is_ok();
        bar_f.wait();
        bar_f.wait();
        let ok_sums = matches!(
            BatchDFlash::new(&mut te, &mut dr),
            Err(HookError::Run(RunError::Comm(CommError::Fit(_))))
        );
        te.agree_sums_prep(Ok(())).unwrap();
        let ok_told = matches!(te.told(&[]), Err(HookError::Wire));
        [ok_ctrl, ok_sums, ok_told]
    });
    let cs = CapTransport {
        inner: s0,
        cap: 64,
        armed: Arc::clone(&armed_s),
    };
    let cc = CapTransport {
        inner: c0,
        cap: 64,
        armed: Arc::clone(&armed_c),
    };
    let [ts, ds] = Drafter::share_transport(Box::new(cs));
    let mut te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(cc));
    let mut dr = open_dflash_cap(dg, &settings, Box::new(ds));
    dr.set_d2t(d2t).unwrap();
    bar.wait();
    armed_c.store(true, Ordering::SeqCst);
    bar.wait();
    let ok_ctrl = BatchDFlash::new(&mut te, &mut dr).is_ok();
    bar.wait();
    armed_s.store(true, Ordering::SeqCst);
    bar.wait();
    let ok_sums = matches!(
        BatchDFlash::new(&mut te, &mut dr),
        Err(HookError::Run(RunError::Comm(CommError::Fit(_))))
    );
    te.agree_sums_prep(Ok(())).unwrap();
    let ok_told = matches!(
        te.told(&[1u8; 80]),
        Err(HookError::Run(RunError::Comm(CommError::Fit(_))))
    );
    assert_eq!(f.join().unwrap(), [true, true, true]);
    assert!(ok_ctrl && ok_sums && ok_told);
}
/// Oversized solo TTT delta aborts cleanly without deadlock.
pub fn tp_ctrl_abort_edges() {
    use tessera_models::{decoder, dflash, shared::Swiglu};
    use tessera_speculate::Speculate;
    use tessera_trace::Norm;
    let (r, st) = (Recipe::default(), host_settings());
    let mut tc = decoder::Config::toy(1, 48);
    (tc.tied, tc.stack.taps) = (false, vec![1, 2]);
    let tg = decoder::stepper::<Norm, Swiglu>(&tc);
    let sp = crate::testing::target_spec(tc.stack.vocab, tc.stack.hidden, tc.stack.layers, false);
    let mut dc = dflash::Config::toy(&sp, 4, 0, 1, 48);
    dc.sample_from_anchor = true;
    dc.markov = Some(dflash::MarkovConfig {
        rank: 8,
        confidence: Some(true),
    });
    let dg = dflash::stepper::<Norm>(&dc);
    let mut tr = Recipe::default();
    tr.shape.parse("spec:ttt_lr=1000").unwrap();
    tr.shape.parse("spec:ttt_every=1").unwrap();
    let [[s0, s1], [c0, c1]] = loopback_links();
    let (tg_f, dg_f, r_f, tr_f, st_f) = (tg.clone(), dg.clone(), r.clone(), tr.clone(), st.clone());
    let f = std::thread::spawn(move || {
        let mut te = open_target(&tg_f, 221, (&r_f, &st_f), Box::new(s1), Box::new(c1));
        let mut dr = Drafter::open(dg_f.clone(), 48, 4, 0, &tr_f, &st_f).unwrap();
        dr.load(&float_weights(&dg_f, 223)).unwrap();
        matches!(
            Speculate::new(&mut te, &mut dr).unwrap().follow(),
            Err(HookError::Wire)
        )
    });
    let armed_t = Arc::new(AtomicBool::new(false));
    let cc = CapTransport {
        inner: c0,
        cap: 16,
        armed: Arc::clone(&armed_t),
    };
    let mut te = open_target(&tg, 221, (&r, &st), Box::new(s0), Box::new(cc));
    let mut dr = Drafter::open(dg.clone(), 48, 4, 0, &tr, &st).unwrap();
    dr.load(&float_weights(&dg, 223)).unwrap();
    let mut seen = 0usize;
    let lead_err =
        Speculate::new(&mut te, &mut dr)
            .unwrap()
            .generate(req(&[1, 2, 3, 4], 4), &mut |ev| {
                if matches!(ev, tessera_engine::Event::Token(_)) {
                    seen += 1;
                    armed_t.store(true, Ordering::SeqCst);
                }
                true
            });
    assert!(
        seen > 0
            && matches!(
                lead_err,
                Err(HookError::Run(RunError::Comm(CommError::Fit(_))))
            )
            && f.join().unwrap(),
        "seen={seen} lead={lead_err:?}"
    );
}
