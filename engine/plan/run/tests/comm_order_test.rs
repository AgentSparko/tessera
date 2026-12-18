//! Verifies canonical crossing-op ordering and defensive rank guards.

use tessera_engine_comm::{Error as CommError, Transport};
use tessera_graph::NodeId;
use tessera_interp::Tensor;
use tessera_lower::kernels::{AllGather, AllReduce, GatherRows, Map, ReduceScatter};
use tessera_lower::{
    Home, KernelRef, Op, Plan, Selected, Slot, Step, Val, Value, assign, assign_waves, schedule,
    schedule_waves,
};
use tessera_mem::DType;
use tessera_run::testing::{all_reduce, host, op as base_op, value};
use tessera_run::{Base, Error as RunError, Loopback, Rank, RankRun, Run, Sum};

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

struct PairLink(
    u32,
    std::sync::mpsc::Sender<Vec<u8>>,
    std::sync::mpsc::Receiver<Vec<u8>>,
);
impl Transport for PairLink {
    fn rank(&self) -> u32 {
        self.0
    }
    fn ranks(&self) -> u32 {
        2
    }
    fn exchange(&mut self, part: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        let err = || CommError::Link("closed".into());
        self.1.send(part.to_vec()).map_err(|_| err())?;
        let peer = self.2.recv().map_err(|_| err())?;
        let (a, b) = (part.to_vec(), peer);
        Ok(if self.0 == 0 { vec![a, b] } else { vec![b, a] })
    }
}

struct FailRun {
    inner: Box<dyn Run>,
    flags: [bool; 4],
    split_at: Option<usize>,
}

macro_rules! fwd_fail {
    (mut $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&mut self, $($a: $t),*) -> $r { self.inner.$f($($a),*) }
    };
    (ref $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&self, $($a: $t),*) -> $r { self.inner.$f($($a),*) }
    };
}

impl Run for FailRun {
    fwd_fail!(ref base() -> &Base);
    fwd_fail!(mut base_mut() -> &mut Base);
    fwd_fail!(mut replan(p: &Plan) -> Result<(), RunError>);
    fwd_fail!(mut repeat(s: usize, t: usize) -> Result<f64, RunError>);
    fwd_fail!(ref device() -> String);
    fwd_fail!(ref platform() -> tessera_gpukit::Platform);
    fwd_fail!(ref precision() -> tessera_codegen::Precision);
    fn submit(&mut self, s: std::ops::Range<usize>) -> Result<(), RunError> {
        if self.flags[0] {
            Err(RunError::NoGrids)
        } else {
            self.inner.submit(s)
        }
    }
    fn read(&self, s: Slot) -> Result<Tensor, RunError> {
        if self.flags[1] {
            Err(RunError::NoGrids)
        } else {
            self.inner.read(s)
        }
    }
    fn address(&self, s: Slot) -> Option<u64> {
        self.flags[3].then(|| 0x1000 + u64::from(s.buffer) * 256)
    }
}

impl RankRun for FailRun {
    fn can_graph(&self, _: std::ops::Range<usize>) -> bool {
        self.flags[2]
    }
    fn refresh_with(&mut self, _: Option<&mut (dyn Sum + 'static)>) -> Result<(), RunError> {
        Ok(())
    }
    fn replan_with(
        &mut self,
        p: &Plan,
        _: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(), RunError> {
        self.inner.replan(p)
    }
    fn run_with(
        &mut self,
        s: std::ops::Range<usize>,
        _: bool,
        _: bool,
        _: &mut (dyn Sum + 'static),
    ) -> Result<Option<usize>, RunError> {
        if self.flags[0] {
            return Err(RunError::NoGrids);
        }
        if let Some(at) = self.split_at.take() {
            return Ok(Some(at));
        }
        self.inner.submit(s).map(|()| None)
    }
    fn finish_device(&self) -> Result<(), RunError> {
        Ok(())
    }
    fn retain(&mut self) {}
}

struct DeclineGrid(bool);
impl Sum for DeclineGrid {
    fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), RunError> {
        Ok(())
    }
    fn gather(&mut self, _: u64, _: u64, _: usize, _: usize, _: usize) -> Result<bool, RunError> {
        Ok(false)
    }
    fn capturable(&self) -> bool {
        self.0
    }
}

fn two_step_cross(rank: u32, in_n: usize, out_n: usize, cross: KernelRef) -> Plan {
    let mk = |k, r, w, c| Op {
        rule: "t",
        covers: vec![NodeId(c)],
        ..base_op(k, vec![r], w)
    };
    let s = Selected {
        values: vec![
            value(in_n, Home::Input(0)),
            value(in_n, Home::Temp),
            value(out_n, Home::Temp),
        ],
        ops: vec![
            mk(KernelRef::new(Map::plain(Vec::new())), Val(0), Val(1), 1),
            mk(cross, Val(1), Val(2), 2),
        ],
        inputs: vec![Val(0)],
        outputs: vec![(Val(2), vec![out_n])],
        ranks: 2,
        rank,
        ..Selected::default()
    };
    assign(&s, &[0, 1])
}

fn fail_rank(p: Plan, l: PairLink, flags: [bool; 4], split_at: Option<usize>) -> Rank<PairLink> {
    let inner = tessera_run::open(p, &host()).unwrap();
    let r = Rank::with_runner(
        Box::new(FailRun {
            inner,
            flags,
            split_at,
        }),
        l,
    )
    .unwrap();
    if flags[3] {
        r.with_grid(Some(Box::new(DeclineGrid(flags[2])))).unwrap()
    } else {
        r
    }
}

fn check_abort(steps: usize, r: &mut Rank<PairLink>, want_order: bool) {
    let ran = r.submit(0..steps);
    if want_order {
        assert!(matches!(r.agree_prep(ran), Err(RunError::RankOrder)));
    } else {
        assert!(matches!(ran, Err(RunError::NoGrids)));
        assert!(matches!(r.agree_prep(ran), Err(RunError::NoGrids)));
    }
    r.agree_prep(Ok(())).unwrap();
}

fn pair_links() -> (PairLink, PairLink) {
    let ((tx0, rx1), (tx1, rx0)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel());
    (PairLink(0, tx0, rx0), PairLink(1, tx1, rx1))
}

#[test]
fn tp_precross_abort() {
    for prof in [false, true] {
        for fail in [true, false] {
            let (l0, l1) = pair_links();
            let (p0, p1) = (
                two_step_cross(0, 8, 8, all_reduce(8)),
                two_step_cross(1, 8, 8, all_reduce(8)),
            );
            let h = std::thread::spawn(move || {
                let mut r1 = Rank::open(p1, &host(), l1).unwrap();
                r1.profiling(prof);
                let v = Tensor::f32(vec![8], vec![1.0; 8]);
                r1.feed(&[v.view()]).unwrap();
                check_abort(r1.plan().steps.len(), &mut r1, true);
            });
            let mut r0 = fail_rank(p0, l0, [fail, !fail, false, false], None);
            r0.profiling(prof);
            let v = Tensor::f32(vec![8], vec![1.0; 8]);
            r0.feed(&[v.view()]).unwrap();
            check_abort(r0.plan().steps.len(), &mut r0, false);
            h.join().unwrap();
        }
    }
}

#[test]
fn tp_grid_abort() {
    let ag = || {
        KernelRef::new(AllGather {
            len: 8,
            rows: 1,
            bf16: false,
            widths: Vec::new(),
        })
    };
    for g in [false, true] {
        let (l0, l1) = pair_links();
        let (p0, p1) = (two_step_cross(0, 4, 8, ag()), two_step_cross(1, 4, 8, ag()));
        let h = std::thread::spawn(move || {
            let mut r1 = fail_rank(p1, l1, [false, false, g, true], g.then_some(1));
            let v = Tensor::f32(vec![4], vec![2.0; 4]);
            r1.feed(&[v.view()]).unwrap();
            check_abort(2, &mut r1, true);
        });
        let mut r0 = fail_rank(p0, l0, [true, false, g, true], None);
        check_abort(2, &mut r0, false);
        h.join().unwrap();
    }
}

struct CapLink<T>(T, usize);
impl<T: Transport> Transport for CapLink<T> {
    fn rank(&self) -> u32 {
        self.0.rank()
    }
    fn ranks(&self) -> u32 {
        self.0.ranks()
    }
    fn exchange(&mut self, part: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        if part.len() > self.1 {
            return Err(CommError::Fit("cap".into()));
        }
        self.0.exchange(part)
    }
}

fn cross_step(kernel: KernelRef, rule: &'static str, read: Slot, write: Slot) -> Step {
    Step {
        kernel,
        rule,
        site: None,
        reads: vec![read],
        write,
        also: Vec::new(),
        covers: vec![NodeId(0)],
        lane: 1,
        table: None,
        index_table: None,
        zone: 0,
    }
}

#[test]
fn tp_rank_fit_u32() {
    let ag_plan = |rank, in_len, out_len| Plan {
        id: Plan::fresh(),
        rank,
        ranks: 2,
        buffers: vec![in_len * 4, out_len * 4],
        zones: vec![0, 0],
        steps: vec![cross_step(
            KernelRef::new(AllGather {
                len: out_len,
                rows: 1,
                bf16: false,
                widths: Vec::new(),
            }),
            "all_gather",
            Slot::floats(0, in_len),
            Slot::floats(1, out_len),
        )],
        ..Plan::default()
    };
    let (l0, l1) = pair_links();
    let (c0, c1) = (CapLink(l0, 16), CapLink(l1, 16));
    let (p0, p1) = (ag_plan(0, 8, 12), ag_plan(1, 4, 12));
    let h = std::thread::spawn(move || {
        let mut r1 = Rank::open(p1, &host(), c1).unwrap();
        r1.write(
            Slot::floats(0, 4),
            Tensor::f32(vec![4], vec![1.0; 4]).view(),
        )
        .unwrap();
        let ran = r1.submit(0..1);
        assert!(matches!(r1.agree_prep(ran), Err(RunError::RankOrder)));
        r1.agree_prep(Ok(())).unwrap();
    });
    let mut r0 = Rank::open(p0, &host(), c0).unwrap();
    r0.write(
        Slot::floats(0, 8),
        Tensor::f32(vec![8], vec![1.0; 8]).view(),
    )
    .unwrap();
    let ran = r0.submit(0..1);
    assert!(matches!(
        r0.agree_prep(ran),
        Err(RunError::Comm(CommError::Fit(_)))
    ));
    r0.agree_prep(Ok(())).unwrap();
    h.join().unwrap();
    // Non-float U32 AllReduce aborts cleanly.
    let u32_plan = |rank| Plan {
        id: Plan::fresh(),
        rank,
        ranks: 2,
        buffers: vec![16, 16],
        zones: vec![0, 0],
        steps: vec![cross_step(
            KernelRef::new(AllReduce {
                len: 4,
                wire: DType::F32,
                bf16: false,
            }),
            "all_reduce",
            Slot {
                form: tessera_lower::form::U32_FORM,
                ..Slot::floats(0, 4)
            },
            Slot::floats(1, 4),
        )],
        ..Plan::default()
    };
    let (u0, u1) = pair_links();
    let (p0, p1) = (u32_plan(0), u32_plan(1));
    let h = std::thread::spawn(move || {
        let mut r1 = Rank::open(p1, &host(), u1).unwrap();
        let ran = r1.submit(0..1);
        assert!(matches!(r1.agree_prep(ran), Err(RunError::RankOrder)));
        r1.agree_prep(Ok(())).unwrap();
    });
    let mut r0 = Rank::open(p0, &host(), u0).unwrap();
    let ran = r0.submit(0..1);
    assert!(matches!(r0.agree_prep(ran), Err(RunError::RankOrder)));
    r0.agree_prep(Ok(())).unwrap();
    h.join().unwrap();
}
