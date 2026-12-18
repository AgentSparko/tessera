use crate::Request;
use crate::sample::{Sampler, Sampling};
use tessera_engine_comm::{Reader, Writer};

#[test]
fn top_k_saturates() {
    // Past u32, top_k still keeps every id.
    let sampling = Sampling {
        temperature: 1.0,
        top_k: u32::MAX as usize + 2,
        seed: Some(7),
        ..Sampling::default()
    };
    let request = Request {
        min_tokens: 5,
        sampling,
        ..Request::default()
    };
    let mut w = Writer(Vec::new());
    request.encode(&mut w);
    let decoded = Request::decode(&mut Reader(&w.0)).unwrap();
    assert_eq!(decoded.min_tokens, 5);
    let got = decoded.sampling;
    assert_eq!(got.top_k, u32::MAX as usize);
    // Rank 0 and a follower draw the same ids.
    let draw = |s: Sampling| {
        let mut sampler = Sampler::new(s);
        (0..64)
            .map(|_| {
                sampler
                    .draw_lp(&mut [0.0, 1.0, 2.0, 3.0], None, &[], None)
                    .0
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(draw(sampling), draw(got));
}

#[test]
fn state_ops_roundtrip() {
    use crate::slot_snaps::{decode_state_ops, encode_state_ops, state_op_words};
    use crate::{
        Head, Row, StateOp, check_launch_head, decode_launch, decode_state_frame, encode_launch,
        encode_state_frame, lanes::decode_patches,
    };
    use tessera_lower::Wants;

    let ops = vec![
        StateOp::Save(0, 1),
        StateOp::Restore(2, 0, 4),
        StateOp::Clear(1, vec![4, 8]),
        StateOp::SeedPle(2, vec![11, 22, 33]),
        StateOp::HintPle(1, 16, vec![7, 8, 9]),
    ];
    let frame = encode_state_frame(5, &ops);
    assert_eq!(frame.len(), (1 + state_op_words(&ops)) * 4);
    assert_eq!(decode_state_frame(&frame[4..]), Some(ops.clone()));
    let mut bad = Writer(Vec::new());
    bad.u32(1).u32(99).u32(0).u32(0);
    assert!(decode_state_ops(&mut Reader(&bad.0)).is_none());
    assert!(decode_state_frame(&frame[4..frame.len() - 4]).is_none());
    let mut w = Writer(Vec::new());
    encode_state_ops(&mut w, &ops);
    assert_eq!(decode_state_frame(&w.0), Some(ops.clone()));

    let row = [Row {
        slot: 0,
        token: 7,
        position: 2,
    }];
    let enc = |rs, p, h, o| encode_launch(rs, p, &h, Wants::NONE, &[], &[], o);
    for head in [
        Head::Full(None),
        Head::Full(Some(vec![1])),
        Head::Sparse(vec![2, 3], 2),
        Head::Edited(vec![1], vec![4, 5, 6], 1),
    ] {
        let mut hw = Writer(Vec::new());
        crate::encode_head(&mut hw, &head);
        let got = crate::decode_head(&mut Reader(&hw.0)).unwrap();
        let mut hw2 = Writer(Vec::new());
        crate::encode_head(&mut hw2, &got);
        assert_eq!(hw.0, hw2.0);
        let mut bytes = enc(&row, &[0], head, &ops);
        assert_eq!(decode_launch(&bytes).unwrap().state_ops, ops);
        bytes.push(0);
        assert!(decode_launch(&bytes).is_none());
    }
    // Reject bad row counts, picks, heads, slots, and oversized counts.
    assert!(decode_launch(&enc(&[], &[], Head::Full(None), &ops)).is_none());
    assert!(decode_launch(&enc(&row, &[1], Head::Full(None), &[])).is_none());
    assert!(decode_launch(&enc(&row, &[0, 0], Head::Full(None), &[])).is_none());
    assert!(decode_launch(&enc(&row, &[0], Head::Sparse(vec![1], 2), &[])).is_none());
    assert!(decode_launch(&enc(&row, &[0], Head::Edited(vec![1], vec![4], 1), &[])).is_none());
    assert!(check_launch_head(1, &[0], &Head::Full(Some(vec![])), Some(2), None).is_err());
    assert!(
        check_launch_head(
            1,
            &[0],
            &Head::Edited(vec![], vec![1, 2, 3], 1),
            Some(2),
            Some(1)
        )
        .is_err()
    );
    assert!(check_launch_head(1, &[0, 0], &Head::Sparse(vec![1, 2], 1), None, None).is_err());
    assert!(check_launch_head(1, &[], &Head::Sparse(vec![], 0), None, None).is_err());
    assert!(crate::state_ops_fit::<4>(&ops, 3, None) && !crate::state_ops_fit::<4>(&ops, 2, None));
    for bad in [
        StateOp::Save(0, u32::MAX),
        StateOp::Restore(0, 0, u32::MAX),
        StateOp::SeedPle(u32::MAX, vec![1]),
        StateOp::HintPle(u32::MAX, 0, vec![1]),
        StateOp::HintPle(0, 0, vec![]),
        StateOp::HintPle(0, u32::MAX, vec![1]),
    ] {
        assert!(!crate::state_ops_fit::<4>(&[bad], 4, None));
    }
    let has = |_d, s, id| s == 0 && matches!(id, 2 | 4);
    let fit = |o: &[StateOp]| crate::state_ops_fit::<4>(o, 4, Some(&has));
    let clr = StateOp::Clear(0, vec![]);
    assert!(!fit(&[clr.clone(), StateOp::Restore(1, 0, 6)]));
    assert!(!fit(&[clr.clone(), StateOp::Restore(1, 0, 4)]));
    assert!(fit(&[clr, StateOp::Restore(1, 0, 2)]));
    assert!(fit(&[StateOp::Save(0, 6), StateOp::Restore(1, 0, 6)]));
    let mut bad_head = enc(&row, &[0], Head::Full(None), &[]);
    bad_head[..4].copy_from_slice(&99u32.to_le_bytes());
    assert!(decode_launch(&bad_head).is_none());
    let mut bad_rows = vec![0u8; 56];
    bad_rows[24] = 4;
    assert!(decode_launch(&bad_rows).is_none());
    let huge = [u32::MAX; 4]
        .iter()
        .flat_map(|n| n.to_le_bytes())
        .collect::<Vec<_>>();
    assert!(decode_patches(&mut Reader(&huge)).is_none());
    let mut huge_copies = vec![0u8; 20];
    huge_copies[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_launch(&huge_copies).is_none());
}
