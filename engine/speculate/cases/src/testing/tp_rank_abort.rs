//! Rank host-transport abort and separate-control drain tests.
use super::drive::Lockstep;
use super::ranks;
use super::tp_kv_grow::vocab_of;
use super::tp_kv_grow::{
    dflash_pair, dfly_graphs, dfly_rank, lockstep, open_target, ranked_dflash,
};
use super::tp_solo_edge::ttt_pair;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use tessera_engine::comm::{Error as CommError, Sockets, Transport};
use tessera_engine::testing::{float_weights, host_settings, loopback_links, req};
use tessera_engine::{Engine, Recipe};
use tessera_engine_hooks::{Error as HookError, Hooks, TapsIn};
use tessera_graph::{DimExpr, Node, NodeId, Op, Role, Shape, TensorType, View};
use tessera_run::Error as RunError;
use tessera_speculate::{BatchDFlash, DflyDrafter, Drafter, Speculate};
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
fn capped(inner: Sockets, cap: usize, armed: &Arc<AtomicBool>) -> CapTransport<Sockets> {
    let armed = Arc::clone(armed);
    CapTransport { inner, cap, armed }
}
fn fit<T>(res: Result<T, HookError>) -> bool {
    matches!(res, Err(HookError::Run(RunError::Comm(CommError::Fit(_)))))
}
/// Separate-control drafter agrees on sums before control on Fit.
pub fn tp_drafter_sums_first() {
    let (tg, dg) = dflash_pair();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let [[ds0, ds1], _] = loopback_links();
    let armed = Arc::new(AtomicBool::new(false));
    let ds = [ds0, ds1].map(|d| Mutex::new(Some(d)));
    let open = |rank: u32, s, c| {
        let te = open_target(&tg, 197, (&recipe, &settings), Box::new(s), Box::new(c));
        let d = ds[rank as usize].lock().unwrap().take().unwrap();
        let tr: Box<dyn Transport> = match rank {
            0 => Box::new(capped(d, 16, &armed)),
            _ => Box::new(d),
        };
        (te, ranked_dflash(&dg, Some(211), (&recipe, &settings), tr))
    };
    let res = lockstep(open, req(&[1, 2, 3], 4), |(te, dr), r| {
        let mut b = BatchDFlash::new(te, dr).unwrap();
        armed.fetch_or(r.is_some(), Ordering::SeqCst);
        b.lockstep(r)
    });
    assert!(res.iter().all(Result::is_err));
}
/// Ragged `agree_bytes` Fit aborts cleanly across ranks.
pub fn tp_agree_bytes_fit() {
    let (tg, dg) = dflash_pair();
    let vocab = vocab_of(&dg);
    let (recipe, settings) = (Recipe::default(), host_settings());
    let armed = Arc::new(AtomicBool::new(false));
    let bar = Barrier::new(2);
    let open = |_, s, c| {
        let [ts, ds] = Drafter::share_transport(Box::new(capped(s, 256, &armed)));
        let te = open_target(&tg, 197, (&recipe, &settings), ts, Box::new(c));
        (te, ranked_dflash(&dg, None, (&recipe, &settings), ds))
    };
    let (lead, fol) = ranks(
        open,
        |(te, dr)| {
            dr.set_d2t((0..vocab).collect()).unwrap();
            bar.wait();
            armed.store(true, Ordering::SeqCst);
            bar.wait();
            let ok = fit(dr.agree_solo_cfg(te, 64, false));
            te.agree_sums_prep(Ok(())).unwrap();
            ok
        },
        |(te, dr)| {
            bar.wait();
            bar.wait();
            let ok = matches!(dr.agree_solo_cfg(te, 64, false), Err(HookError::Rows));
            te.agree_sums_prep(Ok(())).unwrap();
            ok
        },
    );
    assert!(fol && lead);
}
/// Short DFly `Tokens` output fails vote without panicking.
pub fn tp_dfly_short_ids() {
    let (_, tg, dg, dcfg) = dfly_graphs();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let step = |te: &mut Engine, dr: &mut DflyDrafter| {
        let taps = vec![0.0f32; dr.tap_width()];
        let seqs = [0u32, 1].map(|slot| DflySeq {
            slot,
            ctx_start: 0,
            ctx_len: 1,
            taps: TapsIn::Host(&taps),
            anchor_row: 0,
            anchor_pos: 1,
            mrope_delta: 0,
            bonus_tok: 1,
        });
        let wants = dr.draft_wants();
        let res = dr.step_batch_synced(te, &seqs, wants, true).map(drop);
        te.agree_sums_prep(Ok(())).unwrap();
        res
    };
    let (lead, fol) = ranks(
        |_, s, c| dfly_rank((&tg, &dg, dcfg.mask_token), (&recipe, &settings), (s, c)),
        |(te, dr)| step(te, dr),
        |(te, dr)| {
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
            step(te, dr)
        },
    );
    assert!(matches!(lead, Err(HookError::RowPlace)), "{lead:?}");
    assert!(matches!(fol, Err(HookError::Rows)), "{fol:?}");
}
/// Batched D2T preflight and control Fit abort cleanly across ranks.
pub fn tp_batch_d2t_cap() {
    let (tg, dg) = dflash_pair();
    let d2t: Vec<u32> = (0..vocab_of(&dg)).collect();
    let (recipe, settings) = (Recipe::default(), host_settings());
    let armed_c = Arc::new(AtomicBool::new(false));
    let armed_s = Arc::new(AtomicBool::new(false));
    let bar = Barrier::new(2);
    let open = |_, s, c| {
        let [ts, ds] = Drafter::share_transport(Box::new(capped(s, 64, &armed_s)));
        let te = open_target(
            &tg,
            197,
            (&recipe, &settings),
            ts,
            Box::new(capped(c, 64, &armed_c)),
        );
        let mut dr = ranked_dflash(&dg, None, (&recipe, &settings), ds);
        dr.set_d2t(d2t.clone()).unwrap();
        (te, dr)
    };
    let opens = |(te, dr): &mut (Engine, Drafter), lead: bool| {
        bar.wait();
        armed_c.fetch_or(lead, Ordering::SeqCst);
        bar.wait();
        let ok_ctrl = BatchDFlash::new(te, dr).is_ok();
        bar.wait();
        armed_s.fetch_or(lead, Ordering::SeqCst);
        bar.wait();
        let ok_sums = fit(BatchDFlash::new(te, dr));
        te.agree_sums_prep(Ok(())).unwrap();
        (ok_ctrl, ok_sums)
    };
    let (lead, fol) = ranks(
        open,
        |p| {
            let (ok_ctrl, ok_sums) = opens(p, true);
            [ok_ctrl, ok_sums, fit(p.0.told(&[1u8; 80]))]
        },
        |p| {
            let (ok_ctrl, ok_sums) = opens(p, false);
            [
                ok_ctrl,
                ok_sums,
                matches!(p.0.told(&[]), Err(HookError::Wire)),
            ]
        },
    );
    assert_eq!(fol, [true, true, true]);
    assert_eq!(lead, [true, true, true]);
}
/// Oversized solo TTT delta aborts cleanly without deadlock.
pub fn tp_ctrl_abort_edges() {
    let (tg, dg) = ttt_pair();
    let (r, st) = (Recipe::default(), host_settings());
    let mut tr = Recipe::default();
    tr.shape.parse("spec:ttt_lr=1000").unwrap();
    tr.shape.parse("spec:ttt_every=1").unwrap();
    let armed_t = Arc::new(AtomicBool::new(false));
    let open = |rank, s, c| {
        let ctl: Box<dyn Transport> = match rank {
            0 => Box::new(capped(c, 16, &armed_t)),
            _ => Box::new(c),
        };
        let te = open_target(&tg, 221, (&r, &st), Box::new(s), ctl);
        let mut dr = Drafter::open(dg.clone(), 48, 4, 0, &tr, &st).unwrap();
        dr.load(&float_weights(&dg, 223)).unwrap();
        (te, dr)
    };
    let ((seen, lead_err), fol) = ranks(
        open,
        |(te, dr)| {
            let mut seen = 0usize;
            let res = Speculate::new(te, dr)
                .unwrap()
                .generate(req(&[1, 2, 3, 4], 4), &mut |ev| {
                    if matches!(ev, tessera_engine::Event::Token(_)) {
                        seen += 1;
                        armed_t.store(true, Ordering::SeqCst);
                    }
                    true
                });
            (seen, res.map(drop))
        },
        |(te, dr)| Speculate::new(te, dr).unwrap().follow(),
    );
    assert!(seen > 0);
    assert!(matches!(fol, Err(HookError::Wire)), "{fol:?}");
    let fit_err = matches!(
        &lead_err,
        Err(HookError::Run(RunError::Comm(CommError::Fit(_))))
    );
    assert!(fit_err, "{lead_err:?}");
}
