use crate::Row;
use crate::kept::{FIRST_BUCKET, Kept, PROMPT_END};
use crate::lanes::Lanes;
use tessera_kv::Move;

fn row(slot: u32, pos: u32) -> Row {
    Row {
        slot,
        token: pos,
        position: pos,
    }
}

fn rows(slot: u32, at: std::ops::Range<u32>) -> Vec<Row> {
    at.map(|p| row(slot, p)).collect()
}

#[test]
fn tier_demote_reuse() {
    let (slots, context, page) = (2, 128, 16);
    let (kv_pages, idx_pages) = (4, 16);
    let mut lanes = Lanes::new_split(page, slots * (context / page), slots, kv_pages, idx_pages);
    lanes.enable_tier(idx_pages, Box::new(tessera_kv::Aged::default()));
    assert!(lanes.tiered());
    assert_eq!(lanes.pages(), idx_pages);
    let mut kept = Kept::paged(slots, context, lanes.pages(), page);
    let moves = std::cell::RefCell::new(Vec::new());
    let mut note = |kind, pairs: &[(u32, u32)]| {
        moves.borrow_mut().push((kind, pairs.len()));
        Ok(true)
    };
    let (s0, _) = kept.admit(&[1; 80], 0).unwrap();
    let rows0 = rows(s0, 0..80);
    kept.grow_rows_tiered(&rows0[..64], &mut lanes, &mut note)
        .unwrap();
    assert!(moves.borrow().is_empty());
    // Five pages exceed four VRAM pages, demoting older pages.
    kept.grow_rows_tiered(&rows0[64..80], &mut lanes, &mut note)
        .unwrap();
    // The tail page's reserve starts one more copy.
    assert_eq!(*moves.borrow(), [(Move::Demote, 3), (Move::Depart, 1)]);
    let kv_tbl = lanes.pending()[0].1.to_vec();
    let host_bit = 1u32 << 30;
    assert!(kv_tbl[..5].iter().any(|&e| (e & host_bit) != 0));
    assert_eq!(kv_tbl[4] & host_bit, 0, "written tail page stays in VRAM");

    // Prefix reuse keeps host pages in host RAM.
    kept.finish(s0, (0..80).collect());
    let prompt: Vec<u32> = (0..80).chain([99]).collect();
    let (s1, skip) = kept.admit(&prompt, 80).unwrap();
    assert_eq!(skip, 80);
    kept.grow_rows_tiered(&[row(s1, 80)], &mut lanes, &mut note)
        .unwrap();
    assert_eq!(moves.borrow()[2..], [(Move::Settle, 0)]);
}

#[test]
fn tail_cow_adopt() {
    let (slots, context, page) = (2, 64, 16);
    let (kv_pages, idx_pages) = (4, 16);
    let mut lanes = Lanes::new_split(page, slots * (context / page), slots, kv_pages, idx_pages);
    lanes.enable_tier(idx_pages, Box::new(tessera_kv::Aged::default()));
    let mut kept = Kept::paged(slots, context, lanes.pages(), page);
    let mut allow = |_: Move, _: &[(u32, u32)]| Ok(true);
    let (s0, _) = kept.admit(&[1; 20], 0).unwrap();
    let grown = kept.grow_rows_tiered(&rows(s0, 0..20), &mut lanes, &mut allow);
    assert!(grown.unwrap().is_empty());
    kept.finish(s0, (0..20).collect());
    let prompt: Vec<u32> = (0..20).chain([99]).collect();
    let (s1, skip) = kept.admit(&prompt, 20).unwrap();
    assert_eq!(skip, 20);
    let ops = kept
        .grow_rows_tiered(&[row(s1, 20)], &mut lanes, &mut allow)
        .unwrap();
    assert_eq!(ops.len(), 2);
    assert_eq!((ops[0].1.rows, ops[0].2), (4, Some(true)));
    assert_eq!((ops[1].1.rows, ops[1].2), (4, Some(false)));

    // Non-split tiered COW emits one physical copy for all tensors.
    let mut dense = Lanes::new(page, slots * (context / page), slots, kv_pages);
    dense.enable_tier(
        slots * (context / page),
        Box::new(tessera_kv::Aged::default()),
    );
    assert!(dense.tiered() && !dense.split());
    let mut dense_kept = Kept::paged(slots, context, dense.pages(), page);
    let (d0, _) = dense_kept.admit(&[1; 20], 0).unwrap();
    let drows = rows(d0, 0..20);
    dense_kept
        .grow_rows_tiered(&drows, &mut dense, &mut allow)
        .unwrap();
    dense_kept.finish(d0, (0..20).collect());
    let (d1, dskip) = dense_kept.admit(&prompt, 20).unwrap();
    assert_eq!(dskip, 20);
    let dops = dense_kept
        .grow_rows_tiered(&[row(d1, 20)], &mut dense, &mut allow)
        .unwrap();
    assert_eq!(dops.len(), 1);
    assert_eq!((dops[0].1.rows, dops[0].2), (4, None));

    // Tight 1-slot pool adopts partial tail in place.
    let mut tight = Kept::paged(1, 32, 2, 16);
    let mut tight_lanes = Lanes::new(16, 2, 1, 2);
    let (t0, _) = tight.admit(&[1; 10], 0).unwrap();
    tight.grow_rows(&rows(t0, 0..10), &mut tight_lanes).unwrap();
    tight.finish(t0, (0..10).collect());
    let (t1, tskip) = tight
        .admit(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 50], 10)
        .unwrap();
    assert_eq!(tskip, 10);
    assert!(
        tight
            .grow_rows(&[row(t1, 10)], &mut tight_lanes)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn exact_tail_adopt() {
    let mut paged = Kept::paged(2, 64, 8, 16);
    let mut lanes = Lanes::new(16, 8, 2, 8);
    let s0 = paged.admit_exact_snap(&[1, 2, 3, 4], 3).unwrap().slot;
    let s1 = paged.admit_exact_snap(&[9, 8, 7], 2).unwrap().slot;
    paged.grow_rows(&rows(s0, 0..4), &mut lanes).unwrap();
    paged.grow_rows(&rows(s1, 0..3), &mut lanes).unwrap();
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
    paged.grow_rows(&rows(p0.slot, 0..8), &mut lanes).unwrap();
    paged.finish_exact_snaps(p0.slot, vec![1, 2, 3, 4, 5, 6, 7, 8], vec![(5, 0)], 8);
    let p1 = paged.admit_exact_snap(&[1, 2, 3, 4, 5, 9], 5).unwrap();
    assert_eq!((p1.slot, p1.skip, p1.restored), (p0.slot, 5, Some(0)));
}

#[test]
fn multi_snap_prefix_adopt() {
    use crate::SnapTrack;
    let mut kept = Kept::paged(2, 64, 16, 4);
    let mut lanes = Lanes::new(4, 16, 2, 16);
    let doc: Vec<u32> = (1..=16).collect();
    let a0 = kept.admit_exact_snap(&doc, 15).unwrap();
    let rows0 = rows(a0.slot, 0..20);
    kept.grow_rows(&rows0, &mut lanes).unwrap();
    let hist = [&doc[..], &[21, 22, 23, 24]].concat();
    kept.finish_exact_snaps(a0.slot, hist, vec![(4, 0), (8, 1), (12, 2), (16, 3)], 20);

    // Diverging at 10 hits snap 1 (pos 8).
    let q2 = [&doc[..10], &[99, 98, 97]].concat();
    let a1 = kept.admit_exact_snap(&q2, q2.len() - 1).unwrap();
    assert_eq!((a1.slot, a1.skip, a1.restored), (a0.slot, 8, Some(1)));
    assert_eq!(a1.snaps, vec![(4, 0), (8, 1)]);

    // SnapTrack never clobbers pinned snap 1 across subsequent writes.
    let mut tr = SnapTrack::adopted(a1.snaps, a1.restored);
    let cid = tr.chunk_id();
    assert_ne!(cid, 1);
    tr.record(10, cid);
    let tid = tr.tail_id();
    assert_eq!(tid, 2);
    tr.record(11, tid);
    let pid = tr.prompt_id();
    assert_eq!(pid, 3);
    tr.record(13, pid);
    let h2 = [&q2[..], &[77]].concat();
    kept.grow_rows(&rows(a1.slot, 8..h2.len() as u32), &mut lanes)
        .unwrap();
    kept.finish_exact_snaps(a1.slot, h2, tr.into_snaps(), 14);

    // Query 3 diverging at 9 still hits snap 1.
    let q3 = [&doc[..9], &[88, 87]].concat();
    let a2 = kept.admit_exact_snap(&q3, q3.len() - 1).unwrap();
    assert_eq!((a2.slot, a2.skip, a2.restored), (a0.slot, 8, Some(1)));

    // Long sampled prompts keep n-64 distinct from n-1.
    let mut long = SnapTrack::default();
    let tail = long.pick_id(448, 512);
    let pen = long.pick_id(511, 512);
    assert_eq!(tail, 2);
    assert_ne!(pen, tail);

    // Landmarks stay separate from rolling chunks and fork without truncating.
    let c4 = long.pick_id(4096, 16384);
    long.record(4096, c4);
    assert!(c4 >= 4 && long.pick_id(6144, 16384) < 2);
    let mut fk = Kept::paged(2, 64, 16, 4);
    let mut fl = Lanes::new(4, 16, 2, 16);
    let p0 = fk.admit_exact_snap(&doc, 15).unwrap();
    fk.grow_rows(&rows0, &mut fl).unwrap();
    fk.finish_exact_snaps(p0.slot, doc.clone(), vec![(8, 4)], 16);
    let f1 = fk
        .admit_exact_snap(&[1, 2, 3, 4, 5, 6, 7, 8, 99], 8)
        .unwrap();
    assert_ne!(f1.slot, p0.slot);
    assert_eq!(
        (f1.source_slot, f1.skip, f1.restored),
        (p0.slot, 8, Some(4))
    );
    // Sliding rings adopt in place instead of cross-slot forking.
    let mut rk = Kept::paged(2, 64, 16, 4).with_slack(16);
    let r0 = rk.admit_exact_snap(&doc, 15).unwrap().slot;
    rk.grow(r0, 16).unwrap();
    rk.finish_exact_snaps(r0, doc, vec![(8, 4), (12, 6)], 16);
    let r1 = rk.admit_exact_snap(&[50; 9], 0).unwrap().slot;
    rk.grow(r1, 9).unwrap();
    rk.finish_exact_snaps(r1, vec![50; 9], vec![], 9);
    let q: Vec<u32> = (1..=12).chain([99]).collect();
    let ra = rk.admit_exact_snap(&q, 12).unwrap();
    assert_eq!((ra.slot, ra.source_slot, ra.skip), (r0, r0, 12));
    assert_eq!((ra.restored, ra.snaps.len()), (Some(6), 2));
    assert_eq!(rk.admit_exact_snap(&[50; 10], 9).unwrap().slot, r1);
}

#[test]
fn mtp_shifted_adopt() {
    let mut k = Kept::new(2, 32).with_slack(8);
    let a = k.admit_mtp(&[1, 2, 3, 4], true, true).unwrap();
    assert_eq!(a.skip, 0);
    // Tail holds five rows plus the next token.
    k.finish_exact_snaps(a.slot, vec![1, 2, 3, 4, 5, 6], vec![(4, 0)], 6);
    let t = k.admit_mtp(&[1, 2, 3, 4, 5, 6], true, true).unwrap();
    assert_eq!((t.slot, t.skip, t.restored), (a.slot, 5, None));
    k.finish_exact_snaps(t.slot, vec![1, 2, 3, 4, 5, 6], vec![(4, 0)], 6);
    let s = k.admit_mtp(&[1, 2, 3, 4, 5, 9], true, true).unwrap();
    assert_eq!((s.skip, s.restored), (4, Some(0)));
    k.finish_exact_snaps(s.slot, vec![1, 2, 3, 4, 5, 6], vec![(4, 0)], 6);
    // Snapshot four needs token five to match.
    let m = k.admit_mtp(&[1, 2, 3, 4, 9], true, true).unwrap();
    assert_eq!((m.skip, m.restored), (0, None));
}

/// Host landmarks one slot keeps after `turns` growing agent turns.
fn landmarks_after(turns: u32, resend: bool) -> (usize, usize, usize) {
    use crate::SnapTrack;
    let mut kept = Kept::new(1, 1 << 20);
    // Saved position per (slot, ID), like the snapshot store.
    let mut saved = std::collections::HashMap::new();
    let mut prompt: Vec<u32> = (0..6000).map(|i| i % 50 + 1).collect();
    let mut ends = Vec::new();
    for turn in 0..turns {
        let len = prompt.len();
        ends.push(len);
        let a = kept.admit_exact_snap(&prompt, len - 1).unwrap();
        // Resends resume at the live tail, edits at prompt ends.
        assert!(turn == 0 || a.skip + if resend { 1001 } else { 1100 } == len);
        saved.retain(|&(s, id), _| s != a.slot || id < PROMPT_END || a.keep().contains(&id));
        let at = a.restored.map(|id| saved[&(a.source_slot, id)]);
        assert_eq!(at, (turn > 0 && !resend).then_some(a.skip));
        let mut track = SnapTrack::adopted(a.snaps, a.restored);
        let mut fed = a.skip;
        // Chunks of 2048 rows, cut for the near-end checkpoint.
        while fed < len {
            let cut = if fed + 64 < len { len - 64 } else { len };
            fed = (fed + 2048).min(cut);
            let id = track.pick_id(fed, len);
            assert!(fed < len || (PROMPT_END..FIRST_BUCKET).contains(&id));
            saved.insert((a.slot, id), fed);
            track.record(fed, id);
        }
        let reply: Vec<u32> = (0..100).map(|i| (i * 3 + turn) % 50 + 1).collect();
        let history = [&prompt[..], &reply[..99]].concat();
        kept.finish_exact_snaps(a.slot, history, track.into_snaps(), len + 99);
        let ids = kept.snap_ids(a.slot);
        saved.retain(|&(s, id), _| s != a.slot || id < PROMPT_END || ids.contains(&id));
        let mut next = [&prompt[..], &reply[..]].concat();
        if !resend {
            next[len] = 99;
        }
        next.extend((0..1000).map(|i| (i * 7 + turn) % 50 + 1));
        prompt = next;
    }
    // An edit right after the second-last turn's prompt end.
    let back = ends[ends.len() - 2];
    let edit = [&prompt[..back], &[99, 98]].concat();
    let a = kept.admit_exact_snap(&edit, edit.len() - 1).unwrap();
    // The edit keeps only the snapshots it resumes from.
    saved.retain(|&(_, id), _| id < PROMPT_END || a.keep().contains(&id));
    assert_eq!(a.restored.map(|id| saved[&(a.slot, id)]), Some(a.skip));
    let held = saved.keys().filter(|&&(_, id)| id >= PROMPT_END).count();
    (held, prompt.len(), back - a.skip)
}

#[test]
fn landmarks_stay_bounded() {
    for resend in [true, false] {
        let (held, len, short) = landmarks_after(20, resend);
        assert!(
            len > 24_576 && held <= 2 && short == 0,
            "resend {resend}: {held} at {len}, {short} short"
        );
    }
}

/// Tails a failed adoption drops report once their slots idle.
#[test]
fn failed_adopt_reports_gone() {
    let mut kept = Kept::paged(3, 128, 8, 16);
    let tail: Vec<u32> = (1..=40).collect();
    let mut held = Vec::new();
    for _ in 0..2 {
        let a = kept.admit_exact_snap(&tail, 0).unwrap();
        kept.grow(a.slot, 40).unwrap();
        kept.finish_exact_snaps(a.slot, tail.clone(), vec![(20, 6)], 40);
        held.push(a.slot);
    }
    // Retained tails keep their snapshots through cleanup.
    assert_eq!(kept.take_gone(), Vec::<u32>::new());
    assert!(held.iter().all(|&s| kept.snap_ids(s) == [6]));
    let c = kept.admit_exact_snap(&[9; 128], 0).unwrap();
    kept.grow(c.slot, 128).unwrap();
    assert!(
        kept.admit_exact_snap(&[&tail[..], &[7]].concat(), 40)
            .is_none()
    );
    kept.finish(c.slot, Vec::new());
    held.sort_unstable();
    assert_eq!(kept.take_gone(), held);
    // A miss that drops a tail, then fails, reports it.
    let mut kept = Kept::paged(3, 128, 8, 16);
    let tails = [1, 2].map(|t| {
        let a = kept.admit_exact_snap(&[t; 40], 0).unwrap();
        kept.grow(a.slot, 40).unwrap();
        kept.finish_exact_snaps(a.slot, vec![t; 40], vec![(20, 6)], 40);
        a.slot
    });
    let c = kept.admit_exact_snap(&[9; 64], 0).unwrap();
    kept.grow(c.slot, 64).unwrap();
    assert!(kept.admit_exact_snap(&[8; 128], 0).is_none());
    kept.finish(c.slot, Vec::new());
    // One tail is gone. The other keeps its ID.
    let gone = kept.take_gone();
    let live = tails.iter().find(|s| !gone.contains(s));
    assert_eq!(
        (gone.len(), live.map(|&s| kept.snap_ids(s))),
        (1, Some(vec![6]))
    );
}

#[test]
fn atomic_batch_grow() {
    let mut kept = Kept::paged(2, 16, 3, 4);
    let (a, _) = kept.admit(&[1; 4], 0).unwrap();
    let (b, _) = kept.admit(&[2; 4], 0).unwrap();
    let mut lanes = vec![Vec::<u32>::new(); 2];
    kept.grow_rows_with(&[row(a, 3), row(b, 3)], |s, p| {
        lanes[s as usize] = p.to_vec();
    })
    .unwrap();
    let err = kept
        .grow_rows_with(&[row(a, 4), row(b, 4)], |s, p| {
            lanes[s as usize] = p.to_vec();
        })
        .unwrap_err();
    assert!(matches!(
        err,
        crate::Error::Kept(tessera_kv::Error::NoRoom(_))
    ));
    assert_eq!(kept.pages(a).unwrap(), lanes[a as usize].as_slice());
    kept.finish(b, vec![]);
    kept.grow_rows_with(&[row(a, 4)], |s, p| lanes[s as usize] = p.to_vec())
        .unwrap();
    assert_eq!(kept.pages(a).unwrap().len(), 2);
    assert_eq!(kept.pages(a).unwrap(), lanes[a as usize].as_slice());
}
