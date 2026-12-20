use crate::lanes::{LaneSync, Lending, Source as LaneSource};
use crate::paged_test::dl;
use crate::tiny_test::{kept_info, lock_ctx, step_of};
use tessera_gpukit::device::Device;
use tessera_graph::DType;
use tessera_lower::form::F32_FORM;
use tessera_lower::kernels::{AllReduce, Map, Stage};
use tessera_lower::{
    ByBackend, Home, Keeping, Kernel, KernelRef, Launch, Op, Selected, Slot, Source, Step, Val,
    Value, assign,
};
use tessera_steps::paging::TABLE;

fn dummy(lane: u8, reads: Vec<Slot>, write: Slot) -> Step {
    step_of(lane, KernelRef::new(Map::plain(vec![])), reads, write)
}
#[test]
fn ping_pong_events() {
    let [a0, a1, a2, b0, b1, b2] = [0, 1, 2, 3, 4, 5].map(|i| Slot::floats(i, 4));
    let steps = vec![
        dummy(0, vec![a0], a1),
        dummy(1, vec![a1], a2),
        dummy(0, vec![b0], b1),
        dummy(1, vec![b1], b2),
        dummy(0, vec![a2], a0),
    ];
    let s = LaneSync::plan(&steps, false);
    assert!(s.active && s.forks.is_empty() && s.waits[0].is_empty() && s.waits[2].is_empty());
    assert!(s.waits[1] == [s.records[0].unwrap()] && s.waits[3] == [s.records[2].unwrap()]);
    assert!(s.waits[4] == [s.records[1].unwrap()] && s.joins == [s.records[3].unwrap()]);
}
#[test]
fn leading_comm_forks() {
    let steps = [dummy(1, vec![Slot::floats(0, 4)], Slot::floats(1, 4))];
    let s = LaneSync::plan(&steps, false);
    assert!(s.active && s.forks.len() == 1 && s.forks[0].0 == 1);
    assert!(s.joins == [s.records[0].unwrap()]);
}
#[test]
fn collectives_serialize() {
    let ar = |lane, r, w| {
        let k = AllReduce {
            len: 4,
            wire: DType::F32,
            bf16: false,
        };
        step_of(lane, KernelRef::new(k), vec![r], w)
    };
    let (s0, s1, s2, s3) = (
        Slot::floats(0, 4),
        Slot::floats(1, 4),
        Slot::floats(2, 4),
        Slot::floats(3, 4),
    );
    let steps = vec![ar(1, s0, s1), ar(0, s2, s3)];
    let s = LaneSync::plan(&steps, false);
    assert!(s.waits[1] == [s.records[0].unwrap()] && s.joins.is_empty());
    let copy = Stage { bytes: 8, batch: 0 }.step(Slot::floats(9, 4), vec![]);
    let steps = vec![ar(1, s0, s1), copy];
    let w = |turns| LaneSync::plan(&steps, turns).waits[1].len();
    assert!((w(false), w(true)) == (0, 1));
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StubCommit {
    pub(crate) name: &'static str,
    pub(crate) keeping: Keeping,
    pub(crate) no_spare: bool,
}
impl Kernel for StubCommit {
    fn name(&self) -> &'static str {
        self.name
    }
    fn source(&self) -> Source {
        let (entry, text) = (self.name, ByBackend::default());
        Source::Fixed { entry, text }
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        vec![]
    }
    fn commit(&self) -> Option<KernelRef> {
        self.keeping.twin(|keeping| Self {
            name: self.name,
            keeping,
            no_spare: self.no_spare,
        })
    }
    fn no_spare(&self) -> bool {
        self.no_spare
    }
}
pub(crate) fn val(len: usize, home: Home) -> Value {
    Value {
        len,
        home,
        zone: 0,
        form: F32_FORM,
        share: None,
        dims: 1,
        shape: [len as u32, 0, 0, 0],
        bytes: None,
    }
}
fn kept(index: u32, len: usize) -> Value {
    let info = kept_info(1, 1, len as u32, 0);
    let h = Home::Kept {
        index,
        room: len,
        info,
    };
    val(len, h)
}
pub(crate) fn peek(name: &'static str, no_spare: bool, reads: Vec<Val>, write: Val) -> Op {
    let kernel = KernelRef::new(StubCommit {
        name,
        keeping: Keeping::Peeks,
        no_spare,
    });
    Op {
        kernel,
        rule: name,
        site: None,
        reads,
        write,
        also: vec![],
        counters: 0,
        covers: vec![],
        zone: 0,
    }
}
#[test]
fn commit_shared() {
    let check = |values, ops, out| {
        let sel = Selected {
            values,
            ops,
            inputs: vec![Val(0)],
            outputs: vec![(out, vec![16])],
            ..Selected::default()
        };
        let plan = assign(&sel, &[0, 1]);
        let c = &plan.steps[plan.commit()];
        assert!((c[0].lane, c[1].lane) == (0, 1));
        let s = LaneSync::plan(c, false);
        assert!(s.active && s.waits[1] == [s.records[0].unwrap()]);
        c.to_vec()
    };
    let (inp, tmp) = (val(16, Home::Input(0)), val(16, Home::Temp));
    let dc = |r, w| peek("delta_commit", true, r, w);
    let d_ops = vec![
        dc(vec![Val(0), Val(1)], Val(2)),
        dc(vec![Val(2), Val(1)], Val(3)),
    ];
    check(vec![inp, kept(0, 64), tmp, tmp], d_ops, Val(3));
    let gp = |r, w| peek("group_pool", false, r, w);
    let g_vs = vec![inp, kept(0, 64), kept(1, 32), kept(2, 32), tmp, tmp];
    let g_ops = vec![
        gp(vec![Val(0), Val(1), Val(2)], Val(4)),
        gp(vec![Val(0), Val(1), Val(3)], Val(5)),
    ];
    let g = check(g_vs, g_ops, Val(5));
    assert!(g[0].also == [g[0].reads[2], g[0].reads[1]]);
    assert!(g[1].also == [g[1].reads[2], g[1].reads[1]]);
}
#[test]
fn lending_edges() {
    let (_g, c) = lock_ctx();
    let (d, s) = (c.alloc(256).unwrap(), c.alloc(4096).unwrap());
    let (h, sl) = ([5; 256], [None; 4]);
    let src = |_| LaneSource {
        desc: d,
        table: TABLE,
        host: &h,
        mapped: 0x2000_0000,
        stride: 64,
        slots: &sl,
        pool: 0,
        weight: 0,
        loans: &[],
        loan_base: 0,
    };
    let mut l = Lending::default();
    assert!(l.fit(c, Some((s, 4096, 0)), src).unwrap().is_empty());
    l.fill(c, vec![(0, 1), (0, 0)], src).unwrap();
    assert!(l.loans()[0].expert == 1 && l.loans()[0].at == 4032);
    l.fill(c, vec![(0, 2)], src).unwrap();
    assert!(!c.state().events.iter().any(|e| e == "finish_ok"));
    for x in l.land() {
        Lending::point(c, &x, src(0), s + x.at as u64).unwrap();
    }
    assert!(dl(c, d, 0) == s + 3968 - d && dl(c, d, 2) == s + 3904 - d);
    assert!(l.end(c, &[(0, 0)], src).unwrap() == [(0, 0)] && dl(c, d, 0) == 0x2000_0000 - d);
    let e2 = l.fit(c, Some((s, 4096, 3969)), src).unwrap();
    assert!(e2 == [(0, 2)] && dl(c, d, 2) == 0x2000_0080 - d);
    l.fit(c, Some((s, 4096, 0)), src).unwrap();
    l.fill(c, vec![(0, 0)], src).unwrap();
    let ev = l.fit(c, Some((s, 3072, 0)), src).unwrap();
    assert!(ev == [(0, 1), (0, 0)] && dl(c, d, 1) == 0x2000_0040 - d && l.loans().is_empty());
}
