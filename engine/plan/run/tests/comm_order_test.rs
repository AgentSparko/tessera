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

fn map() -> KernelRef {
    KernelRef::new(Map::plain(Vec::new()))
}

/// An op of `kernel` covering node `cover`.
fn op(kernel: KernelRef, reads: Vec<Val>, write: Val, cover: u32) -> Op {
    Op {
        covers: vec![NodeId(cover)],
        ..base_op(kernel, reads, write)
    }
}

/// Pushes a value of `len` floats. Returns its id.
fn push(vals: &mut Vec<Value>, len: usize, home: Home) -> Val {
    vals.push(value(len, home));
    Val(vals.len() as u32 - 1)
}

/// Input `Val(0)` of `input` floats, then temps of `temps` floats.
fn fed(input: usize, temps: &[usize]) -> Vec<Value> {
    let mut vals = vec![value(input, Home::Input(0))];
    vals.extend(temps.iter().map(|&n| value(n, Home::Temp)));
    vals
}

/// A selection reading input `Val(0)` over `ranks` ranks.
fn selected(
    values: Vec<Value>,
    ops: Vec<Op>,
    outputs: Vec<(Val, Vec<usize>)>,
    ranks: u32,
) -> Selected {
    let inputs = vec![Val(0)];
    Selected {
        values,
        ops,
        inputs,
        outputs,
        ranks,
        ..Selected::default()
    }
}

/// `s` ordered and assigned in plain and wave modes.
fn both(s: &Selected) -> [(Vec<usize>, Plan); 2] {
    let (plain, waves) = (schedule(s), schedule_waves(s));
    let (a, b) = (assign(s, &plain), assign_waves(s, &waves));
    [(plain, a), (waves, b)]
}

/// An F32 all-gather of 8 floats over `rows` rows.
fn ag(rows: usize) -> KernelRef {
    let widths = Vec::new();
    KernelRef::new(AllGather {
        len: 8,
        rows,
        bf16: false,
        widths,
    })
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
    let ar = || all_reduce(64);
    // Two independent branches ending in crossing ops.
    let values = fed(64, &[a_len, 64, 64, b_len, 64, 64, 64]);
    let ops = vec![
        op(map(), vec![Val(0)], Val(1), 18),
        op(map(), vec![Val(1)], Val(2), 19),
        op(ar(), vec![Val(2)], Val(3), 20),
        op(map(), vec![Val(0)], Val(4), 8),
        op(map(), vec![Val(4)], Val(5), 9),
        op(ar(), vec![Val(5)], Val(6), 10),
        op(map(), vec![Val(3), Val(6)], Val(7), 21),
    ];
    selected(values, ops, vec![(Val(7), vec![64])], 6)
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
            values: fed(8, &[8, 8]),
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
    // Reject packets that split F32 elements across rows.
    let bad = ScriptedPeer {
        packets: vec![Vec::new(), vec![0u8; 4], vec![0u8; 12]],
    };
    let plan = || single_cross(0, 3, &[4], 0, 8, ag(2), NodeId(3));
    let mut r_bad = Rank::open(plan(), &host(), bad).unwrap();
    let in4 = Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    let err = r_bad.run(&[in4.view()]).unwrap_err();
    assert!(matches!(err, RunError::RankOrder), "got {err:?}");

    // Allow ragged whole-element packets per rank.
    let f_bytes = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let good = ScriptedPeer {
        packets: vec![Vec::new(), f_bytes(&[5.0, 6.0]), f_bytes(&[7.0, 8.0])],
    };
    let mut r_ok = Rank::open(plan(), &host(), good).unwrap();
    let out = r_ok.run(&[in4.view()]).unwrap();
    assert_eq!(
        out[0].floats().unwrap(),
        &[1.0, 2.0, 5.0, 7.0, 3.0, 4.0, 6.0, 8.0]
    );

    // Reject odd-element counts per row in Loopback AllGather.
    let p0 = single_cross(0, 2, &[3, 5], 0, 8, ag(2), NodeId(4));
    let p1 = single_cross(1, 2, &[3, 5], 1, 8, ag(2), NodeId(4));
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
    let p0 = single_cross(0, 2, &[4], 0, 8, ag(2), NodeId(7));
    let p1 = single_cross(1, 2, &[4], 0, 8, ag(4), NodeId(7));
    let mut lb = Loopback::open(&[p0, p1], &host()).unwrap();
    let input = Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    let err = lb.run(&[input.view()]).unwrap_err();
    assert!(matches!(err, RunError::RankOrder), "got {err:?}");

    // Allow unequal whole-element widths with matching rows.
    let q0 = single_cross(0, 2, &[6, 2], 0, 8, ag(2), NodeId(8));
    let q1 = single_cross(1, 2, &[6, 2], 1, 8, ag(2), NodeId(8));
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
        let cross = |kernel, read, write, cover| Op {
            rule: "cross",
            ..op(kernel, vec![Val(read)], Val(write), cover)
        };
        let s = Selected {
            values: fed(4, &[len, 4]),
            ops: vec![
                cross(rs(start), 0, 1, 9),
                cross(gather_rows(start), 1, 2, 10),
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
    let ar = || all_reduce(64);
    // Shared branch allocates less yet waits for AR.
    let values = fed(64, &[16, 256, 64, 64, 64, 64]);
    let ops = vec![
        op(map(), vec![Val(0)], Val(1), 1),
        op(map(), vec![Val(0)], Val(2), 2),
        op(map(), vec![Val(2)], Val(3), 3),
        op(ar(), vec![Val(3)], Val(4), 4),
        op(map(), vec![Val(4), Val(1)], Val(5), 5),
        op(ar(), vec![Val(5)], Val(6), 6),
    ];
    let s = selected(values, ops, vec![(Val(6), vec![64])], 6);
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
        let mid = push(&mut u_vals, if b == 0 { 2 * n } else { n }, Home::Temp);
        let out = push(&mut u_vals, n, Home::Temp);
        u_ops.push(op(map(), vec![Val(0)], mid, 100 + b * 2));
        u_ops.push(op(ar(), vec![mid], out, 101 + b * 2));
        u_outs.push((out, vec![n]));
    }
    let unjoined = selected(u_vals, u_ops, u_outs, 2);
    for (ord, plan) in both(&unjoined) {
        assert_eq!(ord.len(), unjoined.ops.len());
        assert!(plan.steps.iter().all(|st| st.lane == 0));
        assert_eq!(scratch(&plan), 11 * n * 4);
    }
    // Shared join with parallel collectives and sibling keeps scratch bounded.
    let mut s_vals = vec![value(n, Home::Input(0))];
    let (mut s_ops, mut s_reads) = (Vec::new(), Vec::new());
    let side_mid = push(&mut s_vals, 7 * n, Home::Temp);
    let side = push(&mut s_vals, n, Home::Temp);
    s_ops.push(op(map(), vec![Val(0)], side_mid, 220));
    s_ops.push(op(map(), vec![side_mid], side, 221));
    s_reads.push(side);
    for b in 0..8u32 {
        let is_rs = b == 7;
        let in_n = if is_rs { 7 * n } else { n };
        let mid = push(&mut s_vals, in_n, Home::Temp);
        let out = push(&mut s_vals, n, Home::Temp);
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
    let joined = push(&mut s_vals, n, Home::Temp);
    s_ops.push(op(map(), s_reads, joined, 222));
    let shared = selected(s_vals, s_ops, vec![(joined, vec![n])], 7);
    for ((ord, plan), want) in both(&shared).into_iter().zip([24, 30]) {
        let rs_pos = ord.iter().position(|&x| x == 17).unwrap();
        let side_pos = ord.iter().position(|&x| x == 1).unwrap();
        assert!(side_pos < rs_pos);
        assert_eq!(plan.steps[rs_pos].lane, 0);
        assert_eq!(scratch(&plan), want * n * 4);
    }
    // Single-collective join skips overlap when sibling peak exceeds baseline.
    let values = fed(n, &[2 * n, 2 * n, n, 2 * n, 3 * n, n, n]);
    let ops = vec![
        op(map(), vec![Val(0)], Val(1), 300),
        op(all_reduce(2 * n), vec![Val(1)], Val(2), 301),
        op(map(), vec![Val(0)], Val(3), 302),
        op(map(), vec![Val(3)], Val(4), 303),
        op(map(), vec![Val(4)], Val(5), 304),
        op(map(), vec![Val(5)], Val(6), 305),
        op(map(), vec![Val(2), Val(6)], Val(7), 306),
    ];
    let single = selected(values, ops, vec![(Val(7), vec![n])], 2);
    for (_, plan) in both(&single) {
        assert!(plan.steps.iter().all(|st| st.lane == 0));
        assert_eq!(scratch(&plan), 7 * n * 4);
    }
}

#[test]
fn unpack_scratch_bounded() {
    let (layers, act_n, w_n) = (16u32, 64usize, 4096usize);
    let mut vals = vec![value(act_n, Home::Input(0))];
    let mut ops = Vec::new();
    let mut act = Val(0);
    for l in 0..layers {
        let w = push(&mut vals, w_n, Home::Weight(l));
        let unpacked = push(&mut vals, w_n, Home::Temp);
        let prep = push(&mut vals, act_n, Home::Temp);
        let mm = push(&mut vals, act_n, Home::Temp);
        let next = push(&mut vals, act_n, Home::Temp);
        ops.push(op(map(), vec![w], unpacked, l * 4));
        ops.push(op(map(), vec![act], prep, l * 4 + 1));
        ops.push(op(map(), vec![prep, unpacked], mm, l * 4 + 2));
        ops.push(op(all_reduce(act_n), vec![mm], next, l * 4 + 3));
        act = next;
    }
    let s = selected(vals, ops, vec![(act, vec![act_n])], 5);
    let max_bytes = (w_n + 4 * act_n) * 4;
    for (ord, plan) in both(&s) {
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
        let w1 = push(&mut f_vals, sm_n, Home::Weight(2 * b));
        let w2 = push(&mut f_vals, sm_n, Home::Weight(2 * b + 1));
        let act = push(&mut f_vals, big_n, Home::Temp);
        let u = push(&mut f_vals, sm_n, Home::Temp);
        let v = push(&mut f_vals, sm_n, Home::Temp);
        let out = push(&mut f_vals, 1, Home::Temp);
        f_ops.push(op(map(), vec![Val(0)], act, 500 + b * 4));
        f_ops.push(op(map(), vec![w1], u, 501 + b * 4));
        f_ops.push(op(map(), vec![w2], v, 502 + b * 4));
        f_ops.push(op(map(), vec![act, u, v], out, 503 + b * 4));
        f_outs.push((out, vec![1]));
    }
    let fanin = selected(f_vals, f_ops, f_outs, 1);
    // Stay below the 32-branch baselines in both modes.
    for ((ord, plan), cap) in both(&fanin).into_iter().zip([590_080, 852_224]) {
        assert_eq!(ord.len(), fanin.ops.len());
        assert!(
            plan.scratch() <= cap,
            "two-weight fan-in scratch: {} > {cap}",
            plan.scratch()
        );
    }
}
