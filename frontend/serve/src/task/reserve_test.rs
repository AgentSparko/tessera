use super::DraftSwap::{Kept as K, Rebudget as Rb};
use super::{rebudget_pair as rp, swap_dflash_draft as sdd, try_draft_swap as tds};
use std::cell::{Cell, RefCell};
use std::sync::Arc;
use tessera_engine::{DraftAllowance as Da, Memory, Recipe as R, open_target_with_reserve as ot};
#[test]
fn draft_only_checks_peak() {
    type D = (R, u64, u64, Option<Arc<()>>);
    let [mut dev, mut byt] = [0, 1].map(|_| tessera_engine::testing::host_settings());
    let (cur, g1, g2, f, u) = (R::default(), 1u64 << 30, 2u64 << 30, false, u64::from);
    let da = |peak, charge| Da { peak, charge };
    (dev.memory, byt.memory) = (Memory::Device, Memory::Bytes(8 * g1));
    let [big, ok, bad] = [8, 4, 2].map(|v| {
        let mut r = cur.clone();
        (r.shape.set("spec:tree_budget", v).unwrap(), r).1
    });
    let ([opn, wrm], cred, live) = ([0; 2].map(Cell::new), da(g2, g1), Arc::new(()));
    let (rd, c1) = ((|d: &D| d.1, |d: &D, _: _| d.2), (&dev, None, cred));
    let w = |_: &mut D| -> Result<(), String> { (wrm.set(wrm.get() + 1), Ok(())).1 };
    let g = |r: &R, z: bool, l| (r.clone(), g1 * u(!z), g2 + u(r == &big), l);
    let no = |_: &R| Err((opn.set(opn.get() + 1), "no").1.into());
    let (d0, p1) = (g(&cur, f, Some(live.clone())), (&cur, ok.clone()));
    let (k, uu, s, e) = sdd(d0, p1.clone(), c1, no, rd, w).unwrap();
    assert!(uu == cur && k.0 == cur && !s && e.is_some() && opn.get() + wrm.get() == 0);
    assert!((Arc::strong_count(&live), drop(k), Arc::strong_count(&live)) == (2, (), 1));
    let (p2, c2) = ((&cur, big.clone()), (&byt, None, da(g2, g2)));
    let (_, uu, s, e) = sdd(g(&cur, true, None), p2, c2, |r| Ok(g(r, true, None)), rd, w).unwrap();
    assert!(uu == cur && s && e.is_some() && wrm.get() == 1);
    let sw = |n: &R, a, b| {
        let i = Cell::new(0);
        let z = |r: &R| (r != &bad).then_some([a, b][i.replace(1)]);
        let mk = |r: &R| z(r).map(|q| g(r, q, None)).ok_or("bad".into());
        tds((&cur, n), c1, mk, rd, |_| Ok(()))
    };
    let kt = |r, q: &R, e| matches!(sw(r, f, f), Ok(K(_, x, z)) if *x == *q && z.is_some() == e);
    let rb = |r, x, y, e| matches!(sw(r, x, y), Ok(Rb(z)) if z.is_some() == e);
    assert!(kt(&ok, &ok, f) && kt(&bad, &cur, true) && rb(&ok, true, f, f));
    assert!(rb(&big, f, f, f) && rb(&bad, f, true, true));
    for (dn, pr, wl, wr, wd, wa, we) in [
        (&big, None, "dt", &ok, &big, da(g2 + g1, g2), None),
        (&bad, None, "ddt", &cur, &cur, cred, Some("bad")),
        (&bad, Some("p"), "dt", &cur, &cur, cred, Some("p")),
    ] {
        let (log, pe) = (RefCell::new(String::new()), pr.map(str::to_owned));
        let op = |tr: &R, dr: &R| {
            log.borrow_mut().push('d');
            (dr != &bad).then_some(()).ok_or("bad")?;
            let f = |_: &_| Ok((log.borrow_mut().push('t'), tr.clone()).1);
            let (t, a) = ot(&dev, None, |_| g2 + u64::from(dr == &big) * g1, g1, g1, f)?;
            Ok((t, dr.clone(), (), a))
        };
        let o = rp(p1.clone(), (&cur, Some(dn), true), pe, op).unwrap();
        assert!(*log.borrow() == wl && o.recipe == *wr && o.draft_recipe == *wd);
        assert!(o.reserved == wa && o.err.as_deref() == we);
    }
}
