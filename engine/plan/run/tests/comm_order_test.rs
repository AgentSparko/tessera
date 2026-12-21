//! Verifies canonical crossing-op ordering and defensive rank guards.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use tessera_engine_comm::{Error as CommError, Transport};
use tessera_graph::NodeId;
use tessera_interp::Tensor;
use tessera_lower::kernels::{AllGather, GatherRows, Map, ReduceScatter};
use tessera_lower::{
    Home, KernelRef, Op, Plan, Selected, Slot, Step, Val, Value, assign, assign_waves, schedule,
    schedule_waves,
};
use tessera_mem::DType;
use tessera_run::testing::{
    Pair, Scripted, all_reduce, host, op as base_op, pair, step as base_step, value,
};
use tessera_run::{
    Base, Drawn, Error as RunError, Loopback, Rank, RankRun, Run, SampleRow, Sum, VerifyRow,
};

/// `ops` in order on rank `rank`, writing the last value.
fn ranked(rank: u32, ranks: u32, inputs: u32, values: Vec<Value>, ops: Vec<Op>) -> Plan {
    let last = values.len() - 1;
    let outputs = vec![(Val(last as u32), vec![values[last].len])];
    let order: Vec<usize> = (0..ops.len()).collect();
    let s = Selected {
        values,
        ops,
        inputs: (0..inputs).map(Val).collect(),
        outputs,
        ranks,
        rank,
        ..Selected::default()
    };
    assign(&s, &order)
}

/// One `cross` op of `kernel` reading input `read_in`.
fn single_cross(
    rank: u32,
    ranks: u32,
    in_lens: &[usize],
    read_in: u32,
    out_len: usize,
    kernel: KernelRef,
    cover: u32,
) -> Plan {
    let mut values: Vec<Value> = Vec::new();
    for (i, &n) in in_lens.iter().enumerate() {
        values.push(value(n, Home::Input(i as u32)));
    }
    let out = push(&mut values, out_len, Home::Temp);
    let cross = Op {
        rule: "cross",
        ..op(kernel, vec![Val(read_in)], out, cover)
    };
    ranked(rank, ranks, in_lens.len() as u32, values, vec![cross])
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

/// An F32 all-gather of `len` floats over `rows` rows.
fn ag(len: usize, rows: usize) -> KernelRef {
    let widths = Vec::new();
    KernelRef::new(AllGather {
        len,
        rows,
        bf16: false,
        widths,
    })
}

/// An F32 reduce-scatter from `start` of `total` floats.
fn rs(start: usize, total: usize) -> KernelRef {
    let wire = DType::F32;
    KernelRef::new(ReduceScatter {
        start,
        total,
        wire,
        bf16: false,
    })
}

/// Whether slots `a` and `b` are disjoint.
fn apart(a: Slot, b: Slot) -> bool {
    a.buffer != b.buffer || a.offset >= b.offset + b.bytes() || b.offset >= a.offset + a.bytes()
}

/// Output 0 of `plans` over a loopback, fed f32 `inputs`.
fn looped(plans: [Plan; 2], inputs: &[&[f32]]) -> Result<Vec<f32>, RunError> {
    let mut lb = Loopback::open(&plans, &host()).unwrap();
    let fed: Vec<Tensor> = (inputs.iter())
        .map(|v| Tensor::f32(vec![v.len()], v.to_vec()))
        .collect();
    let views: Vec<_> = fed.iter().map(Tensor::view).collect();
    Ok(lb.run(&views)?[0].floats().unwrap().to_vec())
}

/// Whether `r` failed on rank disagreement.
fn disordered<T>(r: Result<T, RunError>) -> bool {
    matches!(r, Err(RunError::RankOrder))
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
    let make_plan = |rank, first, second| {
        let op = |reads, write, cover| Op {
            rule: "all_reduce",
            ..op(all_reduce(8), reads, write, cover)
        };
        let ops = vec![
            op(vec![Val(0)], Val(1), first),
            op(vec![Val(1)], Val(2), second),
        ];
        ranked(rank, 2, 1, fed(8, &[8, 8]), ops)
    };
    let plans = [make_plan(0, 10, 20), make_plan(1, 20, 10)];
    assert!(disordered(looped(plans, &[&[1.0; 8]])));
}

#[test]
fn rank_checks_len() {
    let plan = single_cross(0, 2, &[8], 0, 8, all_reduce(8), 1);
    let peer = Scripted {
        packets: vec![Vec::new(), vec![0u8; 64]],
    };
    let mut rank = Rank::open(plan, &host(), peer).unwrap();
    let input = Tensor::f32(vec![8], vec![1.0; 8]);
    assert!(disordered(rank.run(&[input.view()])));
}

#[test]
fn gather_checks_elem() {
    // Reject packets that split F32 elements across rows.
    let bad = Scripted {
        packets: vec![Vec::new(), vec![0u8; 4], vec![0u8; 12]],
    };
    let plan = || single_cross(0, 3, &[4], 0, 8, ag(8, 2), 3);
    let mut r_bad = Rank::open(plan(), &host(), bad).unwrap();
    let in4 = Tensor::f32(vec![4], vec![1.0, 2.0, 3.0, 4.0]);
    assert!(disordered(r_bad.run(&[in4.view()])));

    // Allow ragged whole-element packets per rank.
    let f_bytes = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let good = Scripted {
        packets: vec![Vec::new(), f_bytes(&[5.0, 6.0]), f_bytes(&[7.0, 8.0])],
    };
    let mut r_ok = Rank::open(plan(), &host(), good).unwrap();
    let out = r_ok.run(&[in4.view()]).unwrap();
    assert_eq!(
        out[0].floats().unwrap(),
        &[1.0, 2.0, 5.0, 7.0, 3.0, 4.0, 6.0, 8.0]
    );

    // Reject odd-element counts per row in Loopback AllGather.
    let p = |rank| single_cross(rank, 2, &[3, 5], rank, 8, ag(8, 2), 4);
    assert!(disordered(looped([p(0), p(1)], &[&[1.0; 3], &[2.0; 5]])));
}

#[test]
fn allgather_checks_rows() {
    // Reject mismatched row counts across Loopback ranks.
    let p = |rank, rows| single_cross(rank, 2, &[4], 0, 8, ag(8, rows), 7);
    assert!(disordered(looped(
        [p(0, 2), p(1, 4)],
        &[&[1.0, 2.0, 3.0, 4.0]]
    )));

    // Allow unequal whole-element widths with matching rows.
    let q = |rank| single_cross(rank, 2, &[6, 2], rank, 8, ag(8, 2), 8);
    let out = looped(
        [q(0), q(1)],
        &[&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[7.0, 8.0]],
    );
    assert_eq!(out.unwrap(), [1.0, 2.0, 3.0, 7.0, 4.0, 5.0, 6.0, 8.0]);
}

#[test]
fn scatter_checks_bounds() {
    let rs = |start| rs(start, 4);
    // Reject out-of-range ReduceScatter slice instead of panicking.
    let p0 = single_cross(0, 2, &[4], 0, 3, rs(0), 9);
    let p1 = single_cross(1, 2, &[4], 0, 2, rs(3), 9);
    let input: &[f32] = &[1.0, 2.0, 3.0, 4.0];
    assert!(disordered(looped([p0, p1], &[input])));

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
    let scatter_gather = |rank, start, len| {
        let cross = |kernel, read, write, cover| Op {
            rule: "cross",
            ..op(kernel, vec![Val(read)], Val(write), cover)
        };
        let ops = vec![
            cross(rs(start), 0, 1, 9),
            cross(gather_rows(start), 1, 2, 10),
        ];
        ranked(rank, 2, 1, fed(4, &[len, 4]), ops)
    };
    let q = [scatter_gather(0, 0, 3), scatter_gather(1, 3, 1)];
    assert_eq!(looped(q, &[input]).unwrap(), [2.0, 4.0, 6.0, 8.0]);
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
    assert!(apart(ar_step.reads[0], shared_step.write));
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
        let comm = if is_rs { rs(0, in_n) } else { ar() };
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

type Log = Arc<Mutex<Vec<(bool, bool)>>>;
struct FailRun(Box<dyn Run>, [bool; 4], Option<usize>, Option<Log>);

macro_rules! fwd_fail {
    (mut $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&mut self, $($a: $t),*) -> $r { self.0.$f($($a),*) }
    };
    (ref $f:ident($($a:ident: $t:ty),*) -> $r:ty) => {
        fn $f(&self, $($a: $t),*) -> $r { self.0.$f($($a),*) }
    };
    (ret $f:ident($($a:ident: $t:ty),*) -> $r:ty = |$s:ident| $e:expr) => {
        fn $f(&mut self, $($a: $t),*) -> $r { let $s = self; $e }
    };
    (ref_ret $f:ident($($a:ident: $t:ty),*) -> $r:ty = |$s:ident| $e:expr) => {
        fn $f(&self, $($a: $t),*) -> $r { let $s = self; $e }
    };
}

impl Run for FailRun {
    fwd_fail!(ref base() -> &Base);
    fwd_fail!(mut base_mut() -> &mut Base);
    fwd_fail!(ref validate_plan(p: &Plan) -> Result<(), RunError>);
    fwd_fail!(mut replan(p: &Plan) -> Result<(), RunError>);
    fwd_fail!(mut repeat(s: usize, t: usize) -> Result<f64, RunError>);
    fwd_fail!(ref device() -> String);
    fwd_fail!(ref platform() -> tessera_gpukit::Platform);
    fwd_fail!(ref precision() -> tessera_lower::Precision);
    fn submit(&mut self, s: std::ops::Range<usize>) -> Result<(), RunError> {
        if self.1[0] {
            return Err(RunError::NoGrids);
        }
        self.0.submit(s)
    }
    fn read(&self, s: Slot) -> Result<Tensor, RunError> {
        if self.1[1] {
            return Err(RunError::NoGrids);
        }
        self.0.read(s)
    }
    fwd_fail!(ref_ret address(s: Slot) -> Option<u64> = |me| me.1[3].then(|| 0x1000 + u64::from(s.buffer) * 256));
    fwd_fail!(ref_ret can_sample_rows() -> bool = |_me| true);
    fwd_fail!(ret sample_rows(_s: Slot, _v: usize, r: &[SampleRow]) -> Opt<u32> = |_me| Ok(Some(vec![42; r.len()])));
    fwd_fail!(ret sample_rows_into(_s: Slot, _v: usize, _r: &[SampleRow], _d: u64, _p: (usize, usize)) -> Result<bool, RunError> = |_me| Ok(true));
    fwd_fail!(ret verify_rows(_s: Slot, _v: usize, r: &[VerifyRow]) -> Opt<Drawn> = |_me| Ok(Some(vec![Drawn::new(9, 1000, 250); r.len()])));
    fn settle_forward(&mut self, m: bool, r: bool, g: Option<&mut Grid>) -> Result<(), RunError> {
        if let Some(log) = &self.3 {
            if m && let Some(g) = g {
                g.pause()?;
            }
            log.lock().unwrap().push((m, r));
        }
        Ok(())
    }
}
type Grid = dyn Sum + 'static;
type StepRes = Result<Option<usize>, RunError>;
type Rng = Range<usize>;
type Opt<T> = Result<Option<Vec<T>>, RunError>;

impl RankRun for FailRun {
    fwd_fail!(ref_ret can_graph(_r: Rng) -> bool = |me| me.1[2]);
    fwd_fail!(ref_ret has_pager() -> bool = |me| me.3.is_some());
    fwd_fail!(ret refresh_with(_g: Option<&mut Grid>) -> Result<(), RunError> = |_me| Ok(()));
    fwd_fail!(ret replan_with(p: &Plan, _g: Option<&mut Grid>) -> Result<(), RunError> = |me| me.0.replan(p));
    fn run_with(&mut self, s: Rng, w: bool, c: bool, g: &mut Grid) -> StepRes {
        self.run_span_with(s, (w, w), c, Some(g))
    }
    fn run_span_with(&mut self, s: Rng, _: (bool, bool), _: bool, _: Option<&mut Grid>) -> StepRes {
        if self.1[0] {
            return Err(RunError::NoGrids);
        }
        self.2
            .take()
            .map_or_else(|| self.0.submit(s).map(|()| None), |at| Ok(Some(at)))
    }
    fn finish_device(&self) -> Result<(), RunError> {
        Ok(())
    }
    fn retain(&mut self) {}
}

struct DeclineGrid(bool, Option<(Arc<AtomicUsize>, Arc<AtomicBool>)>);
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
    fn pause(&mut self) -> Result<(), RunError> {
        if let Some((n, f)) = &self.1 {
            n.fetch_add(1, Relaxed);
            return (!f.load(Relaxed)).then_some(()).ok_or(RunError::NoGrids);
        }
        Ok(())
    }
    fn check(&mut self) -> Result<(), RunError> {
        if self.0 { self.pause() } else { Ok(()) }
    }
}

fn two_step_cross(rank: u32, in_n: usize, out_n: usize, cross: KernelRef) -> Plan {
    let mk = |k, r, w, c| Op {
        rule: "t",
        ..op(k, vec![Val(r)], Val(w), c)
    };
    let ops = vec![mk(map(), 0, 1, 1), mk(cross, 1, 2, 2)];
    ranked(rank, 2, 1, fed(in_n, &[in_n, out_n]), ops)
}

fn fail_rank(p: Plan, l: Pair, flags: [bool; 4], split_at: Option<usize>) -> Rank<Pair> {
    let run = tessera_run::open(p, &host()).unwrap();
    let fail = FailRun(run, flags, split_at, None);
    let r = Rank::with_runner(Box::new(fail), l).unwrap();
    let g = flags[3].then(|| Box::new(DeclineGrid(flags[2], None)) as Box<Grid>);
    r.with_grid(g).unwrap()
}

fn check_abort(steps: usize, r: &mut Rank<Pair>, want_order: bool) {
    let ran = r.submit(0..steps);
    if want_order {
        assert!(matches!(r.agree_prep(ran), Err(RunError::RankOrder)));
    } else {
        assert!(matches!(ran, Err(RunError::NoGrids)));
        assert!(matches!(r.agree_prep(ran), Err(RunError::NoGrids)));
    }
    r.agree_prep(Ok(())).unwrap();
}

#[test]
fn tp_precross_abort() {
    for prof in [false, true] {
        for fail in [true, false] {
            let (l0, l1, _) = pair();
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
    for g in [false, true] {
        let (l0, l1, _) = pair();
        let (p0, p1) = (
            two_step_cross(0, 4, 8, ag(8, 1)),
            two_step_cross(1, 4, 8, ag(8, 1)),
        );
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

/// One lane-1 crossing step on rank `rank` of two.
fn cross_plan(rank: u32, kernel: KernelRef, rule: &'static str, read: Slot, write: Slot) -> Plan {
    let step = Step {
        rule,
        covers: vec![NodeId(0)],
        lane: 1,
        ..base_step(kernel, vec![read], write)
    };
    Plan {
        id: Plan::fresh(),
        rank,
        ranks: 2,
        buffers: vec![read.bytes(), write.bytes()],
        zones: vec![0, 0],
        steps: vec![step],
        ..Plan::default()
    }
}

/// Opens `p`, fills its read if `fed`, then submits once.
fn submit_once<T: Transport>(p: Plan, link: T, fed: bool) -> (Rank<T>, Result<(), RunError>) {
    let mut r = Rank::open(p, &host(), link).unwrap();
    if fed {
        let read = r.plan().steps[0].reads[0];
        let ones = Tensor::f32(vec![read.len], vec![1.0; read.len]);
        r.write(read, ones.view()).unwrap();
    }
    let ran = r.submit(0..1);
    (r, ran)
}

#[test]
fn tp_rank_fit_u32() {
    let ag_plan = |rank, in_len, out_len| {
        let (read, write) = (Slot::floats(0, in_len), Slot::floats(1, out_len));
        cross_plan(rank, ag(out_len, 1), "all_gather", read, write)
    };
    // Non-float U32 AllReduce aborts cleanly.
    let u32_plan = |rank| {
        let kernel = all_reduce(4);
        let form = tessera_lower::form::U32_FORM;
        let read = Slot {
            form,
            ..Slot::floats(0, 4)
        };
        cross_plan(rank, kernel, "all_reduce", read, Slot::floats(1, 4))
    };
    let cases = [
        (ag_plan(0, 8, 12), ag_plan(1, 4, 12), 16, true),
        (u32_plan(0), u32_plan(1), usize::MAX, false),
    ];
    for (p0, p1, cap, fit) in cases {
        let (l0, l1, _) = pair();
        let h = std::thread::spawn(move || {
            let (mut r1, ran) = submit_once(p1, CapLink(l1, cap), fit);
            assert!(matches!(r1.agree_prep(ran), Err(RunError::RankOrder)));
            r1.agree_prep(Ok(())).unwrap();
        });
        let (mut r0, ran) = submit_once(p0, CapLink(l0, cap), fit);
        let got = r0.agree_prep(ran);
        if fit {
            assert!(matches!(got, Err(RunError::Comm(CommError::Fit(_)))));
        } else {
            assert!(matches!(got, Err(RunError::RankOrder)));
        }
        r0.agree_prep(Ok(())).unwrap();
        h.join().unwrap();
    }
}

#[test]
fn rank_pager_settles() {
    let (ps, fl): (Arc<AtomicUsize>, Arc<AtomicBool>) = Default::default();
    let mk = |cm, cg, sp, cap: Option<bool>| {
        let (mut p, log) = (two_step_cross(0, 8, 8, all_reduce(8)), Log::default());
        p.commits = cm;
        let run = tessera_run::open(p, &host()).unwrap();
        let spy = FailRun(run, [false, false, cg, true], sp, Some(Arc::clone(&log)));
        let g = cap.map(|c| Box::new(DeclineGrid(c, Some((ps.clone(), fl.clone())))) as Box<Grid>);
        let mut sc = Scripted::quiet(2);
        sc.packets[1].resize(32, 0);
        let rk = Rank::with_runner(Box::new(spy), sc).unwrap();
        (rk.with_grid(g).unwrap(), log)
    };
    let (mut r, log) = mk(0, false, None, Some(false));
    let ev = |l: &Log| l.lock().unwrap().clone();
    assert!(r.submit(0..2).is_ok() && ps.load(Relaxed) == 1 && ev(&log) == [(true, true)]);
    fl.store(true, Relaxed);
    let ng = |res: Result<(), RunError>| matches!(res, Err(RunError::NoGrids));
    assert!(ng(r.submit(0..2)) && ng(r.repeat(0, 1).map(|_| ())));
    assert!(ng(r.clocked(0..1).map(|_| ())) && ng(r.marks(0).map(|_| ())));
    (assert_eq!(ps.load(Relaxed), 5), fl.store(false, Relaxed));
    let (s, z) = (Slot::floats(0, 4), &[0; 16]);
    let _ = (r.repeat(0, 1), r.clocked(0..1), r.marks(0));
    let _ = r.upload_weight(0, s, z);
    let _ = r.upload_held_weight(0, None, s, 16, z);
    assert_eq!(ps.load(Relaxed), 10);
    let (mut r, log) = mk(0, true, Some(1), Some(true));
    assert!(r.submit(0..2).is_ok() && r.submit(0..2).is_ok() && r.queue(0..2).is_ok());
    assert!(*log.lock().unwrap() == [(true, true), (true, true), (false, true)]);
    let (mut r, log) = mk(0, false, None, None);
    assert!(r.queue(0..2).is_ok() && *log.lock().unwrap() == [(false, true)]);
    let (mut r, log) = mk(1, false, None, Some(false));
    assert!(r.submit(0..2).is_ok() && *log.lock().unwrap() == [(true, false)]);
    let (sr, b) = (SampleRow::new(0.6, 0.95, 0.05, 0.25, 20), ps.load(Relaxed));
    let (vr, d) = (VerifyRow::new(sr, 3, 0), Drawn::new(9, 1000, 250));
    assert!(
        r.can_sample_rows()
            && r.sample_rows(s, 4, &[sr]).unwrap() == Some(vec![42])
            && r.sample_rows_into(s, 4, &[sr], 0x2000, (0, 1)).unwrap()
    );
    assert!(r.verify_rows(s, 4, &[vr]).unwrap() == Some(vec![d]) && ps.load(Relaxed) == b + 3);
    let (mut r, _) = mk(0, true, None, Some(true));
    assert!(
        r.queue(0..2).is_ok()
            && r.sample_rows(s, 4, &[sr]).unwrap() == Some(vec![42])
            && ps.load(Relaxed) == b + 4
            && r.queue(0..2).is_ok()
    );
    fl.store(true, Relaxed);
    assert!(ng(r.verify_rows(s, 4, &[vr]).map(|_| ())) && ps.load(Relaxed) == b + 5);
}
