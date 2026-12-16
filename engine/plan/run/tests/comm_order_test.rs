//! Verifies canonical crossing-op ordering and defensive rank guards.

use tessera_engine_comm::{Error as CommError, Transport};
use tessera_graph::NodeId;
use tessera_interp::Tensor;
use tessera_lower::kernels::{AllGather, GatherRows, Map, ReduceScatter};
use tessera_lower::{
    Home, KernelRef, Op, Plan, Selected, Val, Value, assign, assign_waves, schedule, schedule_waves,
};
use tessera_mem::DType;
use tessera_run::testing::{all_reduce, host, op as base_op, value};
use tessera_run::{Error as RunError, Loopback, Rank, Run};

fn single_cross(
    rank: u32,
    ranks: u32,
    in_lens: &[usize],
    read_in: usize,
    out_len: usize,
    kernel: KernelRef,
    cover: NodeId,
) -> Plan {
    let mut values: Vec<Value> = in_lens
        .iter()
        .enumerate()
        .map(|(i, &n)| value(n, Home::Input(i as u32)))
        .collect();
    let out = Val(values.len() as u32);
    values.push(value(out_len, Home::Temp));
    let inputs: Vec<Val> = (0..in_lens.len()).map(|i| Val(i as u32)).collect();
    let s = Selected {
        values,
        ops: vec![Op {
            rule: "cross",
            covers: vec![cover],
            ..base_op(kernel, vec![Val(read_in as u32)], out)
        }],
        inputs,
        outputs: vec![(out, vec![out_len])],
        ranks,
        rank,
        ..Selected::default()
    };
    assign(&s, &[0])
}

struct ScriptedPeer {
    packets: Vec<Vec<u8>>,
}

impl Transport for ScriptedPeer {
    fn rank(&self) -> u32 {
        0
    }
    fn ranks(&self) -> u32 {
        self.packets.len() as u32
    }
    fn exchange(&mut self, part: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        let mut out = self.packets.clone();
        out[0] = part.to_vec();
        Ok(out)
    }
}

fn parallel_branches(a_len: usize, b_len: usize) -> Selected {
    let map = || KernelRef::new(Map::plain(Vec::new()));
    let ar = || all_reduce(64);
    let op = |kernel, reads, write, covers| Op {
        covers,
        ..base_op(kernel, reads, write)
    };
    // Two independent branches ending in crossing ops.
    let values = vec![
        value(64, Home::Input(0)),
        value(a_len, Home::Temp),
        value(64, Home::Temp),
        value(64, Home::Temp),
        value(b_len, Home::Temp),
        value(64, Home::Temp),
        value(64, Home::Temp),
        value(64, Home::Temp),
    ];
    let ops = vec![
        op(map(), vec![Val(0)], Val(1), vec![NodeId(18)]),
        op(map(), vec![Val(1)], Val(2), vec![NodeId(19)]),
        op(ar(), vec![Val(2)], Val(3), vec![NodeId(20)]),
        op(map(), vec![Val(0)], Val(4), vec![NodeId(8)]),
        op(map(), vec![Val(4)], Val(5), vec![NodeId(9)]),
        op(ar(), vec![Val(5)], Val(6), vec![NodeId(10)]),
        op(map(), vec![Val(3), Val(6)], Val(7), vec![NodeId(21)]),
    ];
    Selected {
        values,
        ops,
        inputs: vec![Val(0)],
        outputs: vec![(Val(7), vec![64])],
        ranks: 6,
        ..Selected::default()
    }
}

#[test]
fn schedule_ignores_ragged() {
    // Flip branch sizes between ranks.
    let r0 = parallel_branches(128, 256);
    let r1 = parallel_branches(256, 128);
    let covers = |s: &Selected, ord: &[usize]| -> Vec<Vec<NodeId>> {
        ord.iter()
            .filter(|&&i| s.ops[i].kernel.crosses())
            .map(|&i| s.ops[i].covers.clone())
            .collect()
    };
    for (o0, o1) in [
        (schedule(&r0), schedule(&r1)),
        (schedule_waves(&r0), schedule_waves(&r1)),
    ] {
        let want = vec![vec![NodeId(10)], vec![NodeId(20)]];
        assert_eq!(covers(&r0, &o0), want);
        assert_eq!(covers(&r1, &o1), want);
    }
}

#[test]
fn loopback_checks_covers() {
    let make_plan = |rank: u32, first: NodeId, second: NodeId| {
        let op = |reads, write, cover| Op {
            rule: "all_reduce",
            covers: vec![cover],
            ..base_op(all_reduce(8), reads, write)
        };
        let s = Selected {
            values: vec![
                value(8, Home::Input(0)),
                value(8, Home::Temp),
                value(8, Home::Temp),
            ],
            ops: vec![
                op(vec![Val(0)], Val(1), first),
                op(vec![Val(1)], Val(2), second),
            ],
            inputs: vec![Val(0)],
            outputs: vec![(Val(2), vec![8])],
            ranks: 2,
            rank,
            ..Selected::default()
        };
        assign(&s, &[0, 1])
    };
    let p0 = make_plan(0, NodeId(10), NodeId(20));
    let p1 = make_plan(1, NodeId(20), NodeId(10));
    let mut lb = Loopback::open(&[p0, p1], &host()).unwrap();
    let input = Tensor::f32(vec![8], vec![1.0; 8]);
    let err = lb.run(&[input.view()]).unwrap_err();
    assert!(matches!(err, RunError::RankOrder), "got {err:?}");
}

#[test]
fn rank_checks_len() {
    let plan = single_cross(0, 2, &[8], 0, 8, all_reduce(8), NodeId(1));
    let peer = ScriptedPeer {
        packets: vec![Vec::new(), vec![0u8; 64]],
    };
    let mut rank = Rank::open(plan, &host(), peer).unwrap();
    let input = Tensor::f32(vec![8], vec![1.0; 8]);
    let err = rank.run(&[input.view()]).unwrap_err();
    assert!(matches!(err, RunError::RankOrder), "got {err:?}");
}

#[test]
fn gather_checks_elem() {
    let ag = || {
        KernelRef::new(AllGather {
            len: 8,
            rows: 2,
            bf16: false,
            widths: Vec::new(),
        })
    };
    // Reject packets that split F32 elements across rows.
    let bad = ScriptedPeer {
        packets: vec![Vec::new(), vec![0u8; 4], vec![0u8; 12]],
    };
    let mut r_bad = Rank::open(
        single_cross(0, 3, &[4], 0, 8, ag(), NodeId(3)),
        &host(),
        bad,
    )
    .unwrap();
    let in4 = Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    let err = r_bad.run(&[in4.view()]).unwrap_err();
    assert!(matches!(err, RunError::RankOrder), "got {err:?}");

    // Allow ragged whole-element packets per rank.
    let f_bytes = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let good = ScriptedPeer {
        packets: vec![Vec::new(), f_bytes(&[5.0, 6.0]), f_bytes(&[7.0, 8.0])],
    };
    let mut r_ok = Rank::open(
        single_cross(0, 3, &[4], 0, 8, ag(), NodeId(3)),
        &host(),
        good,
    )
    .unwrap();
    let out = r_ok.run(&[in4.view()]).unwrap();
    assert_eq!(
        out[0].floats().unwrap(),
        &[1.0, 2.0, 5.0, 7.0, 3.0, 4.0, 6.0, 8.0]
    );

    // Reject odd-element counts per row in Loopback AllGather.
    let p0 = single_cross(0, 2, &[3, 5], 0, 8, ag(), NodeId(4));
    let p1 = single_cross(1, 2, &[3, 5], 1, 8, ag(), NodeId(4));
    let mut lb = Loopback::open(&[p0, p1], &host()).unwrap();
    let (a, b) = (
        Tensor::f32(vec![3], vec![1.0; 3]),
        Tensor::f32(vec![5], vec![2.0; 5]),
    );
    let err = lb.run(&[a.view(), b.view()]).unwrap_err();
    assert!(matches!(err, RunError::RankOrder), "got {err:?}");
}

#[test]
fn allgather_checks_rows() {
    // Reject mismatched row counts across Loopback ranks.
    let k0 = KernelRef::new(AllGather {
        len: 8,
        rows: 2,
        bf16: false,
        widths: Vec::new(),
    });
    let k1 = KernelRef::new(AllGather {
        len: 8,
        rows: 4,
        bf16: false,
        widths: Vec::new(),
    });
    let p0 = single_cross(0, 2, &[4], 0, 8, k0, NodeId(7));
    let p1 = single_cross(1, 2, &[4], 0, 8, k1, NodeId(7));
    let mut lb = Loopback::open(&[p0, p1], &host()).unwrap();
    let input = Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    let err = lb.run(&[input.view()]).unwrap_err();
    assert!(matches!(err, RunError::RankOrder), "got {err:?}");

    // Allow unequal whole-element widths with matching rows.
    let kg = || {
        KernelRef::new(AllGather {
            len: 8,
            rows: 2,
            bf16: false,
            widths: Vec::new(),
        })
    };
    let q0 = single_cross(0, 2, &[6, 2], 0, 8, kg(), NodeId(8));
    let q1 = single_cross(1, 2, &[6, 2], 1, 8, kg(), NodeId(8));
    let mut lb_ok = Loopback::open(&[q0, q1], &host()).unwrap();
    let (a, b) = (
        Tensor::f32(vec![6], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        Tensor::f32(vec![2], vec![7.0, 8.0]),
    );
    let out = lb_ok.run(&[a.view(), b.view()]).unwrap();
    assert_eq!(
        out[0].floats().unwrap(),
        &[1.0, 2.0, 3.0, 7.0, 4.0, 5.0, 6.0, 8.0]
    );
}

#[test]
fn scatter_checks_bounds() {
    let rs = |start: usize| {
        KernelRef::new(ReduceScatter {
            start,
            total: 4,
            wire: DType::F32,
            bf16: false,
        })
    };
    // Reject out-of-range ReduceScatter slice instead of panicking.
    let p0 = single_cross(0, 2, &[4], 0, 3, rs(0), NodeId(9));
    let p1 = single_cross(1, 2, &[4], 0, 2, rs(3), NodeId(9));
    let mut lb = Loopback::open(&[p0, p1], &host()).unwrap();
    let input = Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    let err = lb.run(&[input.view()]).unwrap_err();
    assert!(matches!(err, RunError::RankOrder), "got {err:?}");

    // Allow unequal valid ReduceScatter slices across ranks.
    let gather_rows = |start| {
        let wire = DType::F32;
        KernelRef::new(GatherRows {
            start,
            len: 4,
            wire,
            bf16: false,
        })
    };
    let scatter_gather = |rank: u32, start: usize, len: usize| {
        let s = Selected {
            values: vec![
                value(4, Home::Input(0)),
                value(len, Home::Temp),
                value(4, Home::Temp),
            ],
            ops: vec![
                Op {
                    rule: "cross",
                    covers: vec![NodeId(9)],
                    ..base_op(rs(start), vec![Val(0)], Val(1))
                },
                Op {
                    rule: "cross",
                    covers: vec![NodeId(10)],
                    ..base_op(gather_rows(start), vec![Val(1)], Val(2))
                },
            ],
            inputs: vec![Val(0)],
            outputs: vec![(Val(2), vec![4])],
            ranks: 2,
            rank,
            ..Selected::default()
        };
        assign(&s, &[0, 1])
    };
    let q0 = scatter_gather(0, 0, 3);
    let q1 = scatter_gather(1, 3, 1);
    let mut lb_ok = Loopback::open(&[q0, q1], &host()).unwrap();
    let out = lb_ok.run(&[input.view()]).unwrap();
    assert_eq!(out[0].floats().unwrap(), &[2.0, 4.0, 6.0, 8.0]);
}

#[test]
fn comm_producer_overlap() {
    let map = || KernelRef::new(Map::plain(Vec::new()));
    let ar = || all_reduce(64);
    let op = |kernel, reads, write, cover| Op {
        covers: vec![NodeId(cover)],
        ..base_op(kernel, reads, write)
    };
    // Shared branch allocates less yet waits for AR.
    let values = vec![
        value(64, Home::Input(0)),
        value(16, Home::Temp),
        value(256, Home::Temp),
        value(64, Home::Temp),
        value(64, Home::Temp),
        value(64, Home::Temp),
        value(64, Home::Temp),
    ];
    let ops = vec![
        op(map(), vec![Val(0)], Val(1), 1),
        op(map(), vec![Val(0)], Val(2), 2),
        op(map(), vec![Val(2)], Val(3), 3),
        op(ar(), vec![Val(3)], Val(4), 4),
        op(map(), vec![Val(4), Val(1)], Val(5), 5),
        op(ar(), vec![Val(5)], Val(6), 6),
    ];
    let s = Selected {
        values,
        ops,
        inputs: vec![Val(0)],
        outputs: vec![(Val(6), vec![64])],
        ranks: 6,
        ..Selected::default()
    };
    let ord = schedule(&s);
    let pos = |id| ord.iter().position(|&x| x == id).unwrap();
    // Routed chain finishes before AR so shared overlaps it.
    assert!(pos(1) < pos(2) && pos(2) < pos(3));
    assert!(pos(3) < pos(0) && pos(0) < pos(4) && pos(4) < pos(5));
    let plan = assign(&s, &ord);
    let (ar_step, shared_step) = (&plan.steps[pos(3)], &plan.steps[pos(0)]);
    assert_eq!((ar_step.lane, shared_step.lane), (1, 0));
    let (ar_in, sh_out) = (ar_step.reads[0], shared_step.write);
    assert!(
        ar_in.buffer != sh_out.buffer
            || ar_in.offset >= sh_out.offset + sh_out.bytes()
            || sh_out.offset >= ar_in.offset + ar_in.bytes()
    );
    let scratch = |p: &Plan| -> usize { p.buffers.iter().sum() };
    // Unjoined output collectives keep baseline scratch in both modes.
    let n = 1024usize;
    let mut u_vals = vec![value(n, Home::Input(0))];
    let (mut u_ops, mut u_outs) = (Vec::new(), Vec::new());
    for b in 0..8u32 {
        let mid_n = if b == 0 { 2 * n } else { n };
        let mid = Val(u_vals.len() as u32);
        u_vals.push(value(mid_n, Home::Temp));
        let out = Val(u_vals.len() as u32);
        u_vals.push(value(n, Home::Temp));
        u_ops.push(op(map(), vec![Val(0)], mid, 100 + b * 2));
        u_ops.push(op(ar(), vec![mid], out, 101 + b * 2));
        u_outs.push((out, vec![n]));
    }
    let unjoined = Selected {
        values: u_vals,
        ops: u_ops,
        inputs: vec![Val(0)],
        outputs: u_outs,
        ranks: 2,
        ..Selected::default()
    };
    for (ord, plan) in [
        (schedule(&unjoined), assign(&unjoined, &schedule(&unjoined))),
        (
            schedule_waves(&unjoined),
            assign_waves(&unjoined, &schedule_waves(&unjoined)),
        ),
    ] {
        assert_eq!(ord.len(), unjoined.ops.len());
        assert!(plan.steps.iter().all(|st| st.lane == 0));
        assert_eq!(scratch(&plan), 11 * n * 4);
    }
    // Shared join with parallel collectives and sibling keeps scratch bounded.
    let mut s_vals = vec![value(n, Home::Input(0))];
    let (mut s_ops, mut s_reads) = (Vec::new(), Vec::new());
    let side_mid = Val(s_vals.len() as u32);
    s_vals.push(value(7 * n, Home::Temp));
    let side = Val(s_vals.len() as u32);
    s_vals.push(value(n, Home::Temp));
    s_ops.push(op(map(), vec![Val(0)], side_mid, 220));
    s_ops.push(op(map(), vec![side_mid], side, 221));
    s_reads.push(side);
    for b in 0..8u32 {
        let is_rs = b == 7;
        let in_n = if is_rs { 7 * n } else { n };
        let mid = Val(s_vals.len() as u32);
        s_vals.push(value(in_n, Home::Temp));
        let out = Val(s_vals.len() as u32);
        s_vals.push(value(n, Home::Temp));
        let comm = if is_rs {
            KernelRef::new(ReduceScatter {
                start: 0,
                total: in_n,
                wire: DType::F32,
                bf16: false,
            })
        } else {
            ar()
        };
        s_ops.push(op(map(), vec![Val(0)], mid, 200 + b * 2));
        s_ops.push(op(comm, vec![mid], out, 201 + b * 2));
        s_reads.push(out);
    }
    let joined = Val(s_vals.len() as u32);
    s_vals.push(value(n, Home::Temp));
    s_ops.push(op(map(), s_reads, joined, 222));
    let shared = Selected {
        values: s_vals,
        ops: s_ops,
        inputs: vec![Val(0)],
        outputs: vec![(joined, vec![n])],
        ranks: 7,
        ..Selected::default()
    };
    for (ord, plan, want) in [
        (
            schedule(&shared),
            assign(&shared, &schedule(&shared)),
            24 * n * 4,
        ),
        (
            schedule_waves(&shared),
            assign_waves(&shared, &schedule_waves(&shared)),
            30 * n * 4,
        ),
    ] {
        let rs_pos = ord.iter().position(|&x| x == 17).unwrap();
        let side_pos = ord.iter().position(|&x| x == 1).unwrap();
        assert!(side_pos < rs_pos);
        assert_eq!(plan.steps[rs_pos].lane, 0);
        assert_eq!(scratch(&plan), want);
    }
    // Single-collective join skips overlap when sibling peak exceeds baseline.
    let single = Selected {
        values: vec![
            value(n, Home::Input(0)),
            value(2 * n, Home::Temp),
            value(2 * n, Home::Temp),
            value(n, Home::Temp),
            value(2 * n, Home::Temp),
            value(3 * n, Home::Temp),
            value(n, Home::Temp),
            value(n, Home::Temp),
        ],
        ops: vec![
            op(map(), vec![Val(0)], Val(1), 300),
            op(all_reduce(2 * n), vec![Val(1)], Val(2), 301),
            op(map(), vec![Val(0)], Val(3), 302),
            op(map(), vec![Val(3)], Val(4), 303),
            op(map(), vec![Val(4)], Val(5), 304),
            op(map(), vec![Val(5)], Val(6), 305),
            op(map(), vec![Val(2), Val(6)], Val(7), 306),
        ],
        inputs: vec![Val(0)],
        outputs: vec![(Val(7), vec![n])],
        ranks: 2,
        ..Selected::default()
    };
    for plan in [
        assign(&single, &schedule(&single)),
        assign_waves(&single, &schedule_waves(&single)),
    ] {
        assert!(plan.steps.iter().all(|st| st.lane == 0));
        assert_eq!(scratch(&plan), 7 * n * 4);
    }
}

#[test]
fn unpack_scratch_bounded() {
    let map = || KernelRef::new(Map::plain(Vec::new()));
    let ar = all_reduce;
    let op = |kernel, reads, write, cover| Op {
        covers: vec![NodeId(cover)],
        ..base_op(kernel, reads, write)
    };
    let (layers, act_n, w_n) = (16u32, 64usize, 4096usize);
    let mut vals = vec![value(act_n, Home::Input(0))];
    let mut ops = Vec::new();
    let mut act = Val(0);
    for l in 0..layers {
        let w = Val(vals.len() as u32);
        vals.push(value(w_n, Home::Weight(l)));
        let unpacked = Val(vals.len() as u32);
        vals.push(value(w_n, Home::Temp));
        let prep = Val(vals.len() as u32);
        vals.push(value(act_n, Home::Temp));
        let mm = Val(vals.len() as u32);
        vals.push(value(act_n, Home::Temp));
        let next = Val(vals.len() as u32);
        vals.push(value(act_n, Home::Temp));
        ops.push(op(map(), vec![w], unpacked, l * 4));
        ops.push(op(map(), vec![act], prep, l * 4 + 1));
        ops.push(op(map(), vec![prep, unpacked], mm, l * 4 + 2));
        ops.push(op(ar(act_n), vec![mm], next, l * 4 + 3));
        act = next;
    }
    let s = Selected {
        values: vals,
        ops,
        inputs: vec![Val(0)],
        outputs: vec![(act, vec![act_n])],
        ranks: 5,
        ..Selected::default()
    };
    let max_bytes = (w_n + 4 * act_n) * 4;
    for (ord, plan) in [
        (schedule(&s), assign(&s, &schedule(&s))),
        (schedule_waves(&s), assign_waves(&s, &schedule_waves(&s))),
    ] {
        assert_eq!(ord.len(), s.ops.len());
        assert!(
            plan.scratch() <= max_bytes,
            "hoisted unpack scratch: {} > {max_bytes}",
            plan.scratch()
        );
    }
    // Two-weight fan-in branches keep scratch bounded in both modes.
    let (branches, big_n, sm_n) = (32u32, 65_536usize, 256usize);
    let mut f_vals = vec![value(big_n, Home::Input(0))];
    let (mut f_ops, mut f_outs) = (Vec::new(), Vec::new());
    for b in 0..branches {
        let w1 = Val(f_vals.len() as u32);
        f_vals.push(value(sm_n, Home::Weight(2 * b)));
        let w2 = Val(f_vals.len() as u32);
        f_vals.push(value(sm_n, Home::Weight(2 * b + 1)));
        let act = Val(f_vals.len() as u32);
        f_vals.push(value(big_n, Home::Temp));
        let u = Val(f_vals.len() as u32);
        f_vals.push(value(sm_n, Home::Temp));
        let v = Val(f_vals.len() as u32);
        f_vals.push(value(sm_n, Home::Temp));
        let out = Val(f_vals.len() as u32);
        f_vals.push(value(1, Home::Temp));
        f_ops.push(op(map(), vec![Val(0)], act, 500 + b * 4));
        f_ops.push(op(map(), vec![w1], u, 501 + b * 4));
        f_ops.push(op(map(), vec![w2], v, 502 + b * 4));
        f_ops.push(op(map(), vec![act, u, v], out, 503 + b * 4));
        f_outs.push((out, vec![1]));
    }
    let fanin = Selected {
        values: f_vals,
        ops: f_ops,
        inputs: vec![Val(0)],
        outputs: f_outs,
        ranks: 1,
        ..Selected::default()
    };
    // Stay below the 32-branch baselines in both modes.
    for (ord, plan, cap) in [
        (schedule(&fanin), assign(&fanin, &schedule(&fanin)), 590_080),
        (
            schedule_waves(&fanin),
            assign_waves(&fanin, &schedule_waves(&fanin)),
            852_224,
        ),
    ] {
        assert_eq!(ord.len(), fanin.ops.len());
        assert!(
            plan.scratch() <= cap,
            "two-weight fan-in scratch: {} > {cap}",
            plan.scratch()
        );
    }
}
