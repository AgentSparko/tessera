use crate::kept::Kept;
use crate::{Lanes, Row};

fn row(slot: u32, pos: u32) -> Row {
    crate::ple_test::row(slot, 0, pos)
}

/// Keeps a 40-row tail with snapshots.
fn keep_tail(kept: &mut Kept, tok: Vec<u32>, snaps: Vec<(usize, u32)>, drop: usize) -> u32 {
    let a = kept.admit_exact_snap(&tok, drop).unwrap();
    if drop == 0 {
        kept.grow(a.slot, tok.len()).unwrap();
    }
    kept.finish_exact_snaps(a.slot, tok, snaps, 40);
    a.slot
}

type Host = (Vec<(u32, u32)>, usize);
fn room(h: &mut Host, n: usize) -> bool {
    h.0.len() + n <= h.1
}
fn clear(h: &mut Host, s: u32, keep: &[u32]) {
    h.0.retain(|x| x.0 != s || keep.contains(&x.1));
}

fn check_churn(kept: &mut Kept, host: &mut Host, slots: usize, t: u32, cap: usize) -> [u32; 2] {
    host.1 = cap;
    let pair = [t, t + 50].map(|x| (x, kept.admit_exact_snap(&[x; 40], 0).unwrap().slot));
    let last = pair.map(|p| p.1);
    let mut snaps = [Vec::new(), Vec::new()];
    for (pos, id) in [(10, 6), (20, 7), (30, 4)] {
        for (&(_, slot), s) in pair.iter().zip(&mut snaps) {
            if room(host, crate::snap_need(id, slots)) {
                host.0.push((slot, id));
                s.push((pos, id));
            }
        }
    }
    for ((x, slot), s) in pair.into_iter().zip(snaps) {
        assert!(s.contains(&(30, 4)) && host.0.len() <= host.1);
        kept.finish_exact_snaps(slot, vec![x; 40], s, 40);
        kept.release(host, slot, room, clear);
        assert!(slot == last[1] || host.0.contains(&(last[1], 4)));
    }
    let held = |s: u32| kept.snap_ids(s).iter().all(|&id| host.0.contains(&(s, id)));
    assert!((0..slots as u32).all(held));
    last
}

/// Evicted tails release snapshots and marks spare tails.
#[test]
fn evicted_tails() {
    let mut k = Kept::paged(2, 64, 4, 16);
    let a = keep_tail(&mut k, vec![1; 40], vec![(20, 6)], 0);
    assert_eq!((k.snap_ids(a), k.take_gone()), (vec![6], vec![]));
    let b = k.admit_exact_snap(&[2; 60], 0).unwrap();
    k.grow(b.slot, 60).unwrap();
    assert_eq!((b.slot != a, k.take_gone()), (true, vec![a]));
    assert!(k.snap_ids(a).is_empty());

    let short = |x| [7; 8].into_iter().chain([x; 10]).collect::<Vec<u32>>();
    let long = || [7; 8].into_iter().chain([1; 32]).collect::<Vec<u32>>();
    let (mut kept, mut plain) = (Kept::new(3, 64), Kept::new(3, 64));
    kept.hold_evicted();
    let a = keep_tail(&mut kept, long(), vec![(6, 0)], 39);
    let p = keep_tail(&mut plain, long(), vec![(6, 0)], 39);
    let c = kept.admit_exact_snap(&short(3), 17).unwrap();
    let ev = kept.take_evicted();
    assert_eq!((c.skip, kept.snap_ids(a), ev), (0, vec![0], None));
    kept.admit_exact_snap(&[5; 20], 19).unwrap();
    let d = kept.admit_exact_snap(&short(4), 17).unwrap();
    assert_eq!((d.slot, d.skip, d.restored), (a, 6, Some(0)));
    let gone = kept.take_evicted().map(|(s, t)| (s, t.len()));
    assert_eq!(gone, Some((a, 40)));
    assert_eq!(plain.admit_exact_snap(&short(3), 17).unwrap().slot, p);
    let (n, mut tr) = (131_072usize, crate::SnapTrack::default());
    for fed in (2048..=n).step_by(2048) {
        let id = tr.pick_id(fed, n);
        tr.record(fed, id);
        assert!(tr.snaps.iter().filter(|&&(_, s)| s >= 6).count() <= 4);
    }
    let landmarks: Vec<usize> = tr
        .snaps
        .iter()
        .filter_map(|&(p, s)| (s >= 6).then_some(p))
        .collect();
    assert!(
        landmarks.iter().any(|&p| (4096..=57_344).contains(&p)),
        "expected 4K-56K landmark retained across 128K sweep, got {landmarks:?}"
    );
    assert!(
        landmarks.contains(&4096),
        "expected earliest 4K landmark retained, got {landmarks:?}"
    );
    let s = crate::SnapTrack::adopted(vec![(4096, 6), (8192, 7), (12288, 8), (16384, 9)], Some(6));
    assert_eq!(s.next_landmark(), 7);
}

/// Idle drop order and prompt-end cap preservation.
#[test]
fn snap_cap_order() {
    let mut kept = Kept::new(2, 64);
    let s4 = || vec![(8, 2), (10, 6), (20, 7), (30, 4)];
    let x = keep_tail(&mut kept, vec![1; 40], s4(), 39);
    let y = keep_tail(&mut kept, vec![2; 40], s4(), 39);
    let old = x.max(y);
    let new = keep_tail(&mut kept, vec![1 + u32::from(y < x); 40], s4(), 39);
    assert_eq!(kept.drop_idle_snap(), Some(old));
    assert_eq!(kept.snap_ids(old), vec![2, 7, 4]);
    let rest: Vec<u32> = std::iter::from_fn(|| kept.drop_idle_snap()).collect();
    assert_eq!(rest, vec![old, new, new, old, new]);
    assert_eq!((kept.snap_ids(old), kept.snap_ids(new)), (vec![2], vec![2]));

    assert_eq!([3, 5, 6].map(|id| crate::snap_need(id, 2)), [0, 1, 3]);
    let (slots, mut host, mut last) = (6, (Vec::new(), 0), [0, 0]);
    let mut kept = Kept::new(slots, 64);
    for (t, cap) in [(1, 2), (2, 2), (3, 2), (4, 10)] {
        last = check_churn(&mut kept, &mut host, slots, t, cap);
    }
    assert_eq!(last.map(|s| kept.snap_ids(s)), [vec![4], vec![6, 7, 4]]);
}

#[test]
fn exact_tail_adopt() {
    let mut paged = Kept::paged(2, 64, 8, 16);
    let mut lanes = Lanes::new(16, 8, 2, 8);
    let s0 = paged.admit_exact_snap(&[1, 2, 3, 4], 3).unwrap().slot;
    let s1 = paged.admit_exact_snap(&[9, 8, 7], 2).unwrap().slot;
    let r0: Vec<Row> = (0..4).map(|p| row(s0, p)).collect();
    let r1: Vec<Row> = (0..3).map(|p| row(s1, p)).collect();
    paged.grow_rows(&r0, &mut lanes).unwrap();
    paged.grow_rows(&r1, &mut lanes).unwrap();
    paged.finish_exact_snaps(s0, vec![1, 2, 3, 4], vec![], 0);
    paged.finish_exact_snaps(s1, vec![9, 8, 7], vec![], 0);
    // Out-of-order continuations adopt their own physical slots.
    let a0 = paged.admit_exact_snap(&[1, 2, 3, 4, 5], 4).unwrap();
    assert_eq!((a0.slot, a0.skip), (s0, 4));
    let a1 = paged.admit_exact_snap(&[9, 8, 7, 6], 3).unwrap();
    assert_eq!((a1.slot, a1.skip), (s1, 3));
    assert_eq!(paged.totals().hits, 2);
}

#[test]
fn prompt_boundary_adopt() {
    let mut dense = Kept::new(2, 32).with_slack(4);
    let a = dense.admit_exact_snap(&[1, 2, 3, 4], 3).unwrap();
    assert_eq!((a.skip, a.restored), (0, None));
    dense.finish_exact_snaps(a.slot, vec![1, 2, 3, 4, 5, 6], vec![(4, 0)], 6);
    // Exact tail wins without snapshot restore.
    let a0 = dense.admit_exact_snap(&[1, 2, 3, 4, 5, 6, 7], 6).unwrap();
    assert_eq!((a0.slot, a0.skip, a0.restored), (a.slot, 6, None));
    dense.finish_exact_snaps(a0.slot, vec![1, 2, 3, 4, 5, 6, 7, 8], vec![(4, 0)], 8);
    // Diverging reply rewinds to prompt boundary within ring slack.
    let a1 = dense.admit_exact_snap(&[1, 2, 3, 4, 9, 10], 5).unwrap();
    assert_eq!((a1.slot, a1.skip, a1.restored), (a.slot, 4, Some(0)));
    // Overrunning ring slack disables prompt-boundary fallback.
    dense.finish_exact_snaps(a1.slot, vec![1, 2, 3, 4, 9, 10], vec![(4, 0)], 9);
    let miss = dense.admit_exact_snap(&[1, 2, 3, 4, 11], 4).unwrap();
    assert_eq!((miss.skip, miss.restored), (0, None));

    let mut paged = Kept::paged(2, 64, 8, 4).with_slack(4);
    let mut lanes = Lanes::new(4, 8, 2, 8);
    let p0 = paged.admit_exact_snap(&[1, 2, 3, 4, 5], 4).unwrap();
    let rows: Vec<Row> = (0..8).map(|p| row(p0.slot, p)).collect();
    paged.grow_rows(&rows, &mut lanes).unwrap();
    paged.finish_exact_snaps(p0.slot, vec![1, 2, 3, 4, 5, 6, 7, 8], vec![(5, 0)], 8);
    let p1 = paged.admit_exact_snap(&[1, 2, 3, 4, 5, 9], 5).unwrap();
    assert_eq!((p1.slot, p1.skip, p1.restored), (p0.slot, 5, Some(0)));
}

#[test]
fn periodic_rewind() {
    let mut k = Kept::new(2, 128).with_slack(6).with_rewind_stride(2);
    let short: Vec<u32> = (1..=30).collect();
    let s0 = k.admit_exact_snap(&short, 29).unwrap();
    k.finish_exact_snaps(s0.slot, (1..=32).collect(), vec![], 32);
    // Skips tiny template-only rewinds below EXACT_TAIL_SPLIT.
    assert_eq!(k.admit_exact_snap(&short, 29).unwrap().skip, 0);
    let long: Vec<u32> = (1..=70).collect();
    let a = k.admit_exact_snap(&long, 69).unwrap();
    k.finish_exact_snaps(a.slot, (1..=72).collect(), vec![], 72);
    // Aligns down to stride 2 within ring slack without snapshots.
    let h = k.admit_exact_snap(&long, 69).unwrap();
    assert_eq!((h.slot, h.skip, h.restored), (a.slot, 68, None));
    // Blocks rewind below the raised YOCO floor.
    k.finish_exact_snaps(h.slot, long.clone(), vec![], 70);
    k.set_exact_floor(h.slot, 69);
    let miss = k.admit_exact_snap(&long, 69).unwrap();
    assert_eq!((miss.skip, miss.restored), (0, None));
    // Stride 0 never rewinds without a snapshot.
    let mut off = Kept::new(2, 128).with_slack(6);
    let o = off.admit_exact_snap(&long, 69).unwrap();
    off.finish_exact_snaps(o.slot, (1..=72).collect(), vec![], 72);
    assert_eq!(off.admit_exact_snap(&long, 69).unwrap().skip, 0);
}
