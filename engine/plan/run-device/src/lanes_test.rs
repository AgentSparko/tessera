use crate::lanes::LaneSync;
use tessera_graph::DType;
use tessera_lower::form::F32_FORM;
use tessera_lower::kernels::{AllReduce, Map, Stage};
use tessera_lower::{
    ByBackend, Home, Keeping, KeptInfo, Kernel, KernelRef, Launch, Op, Selected, Slot, Source,
    Step, Val, Value, assign,
};

fn dummy(lane: u8, reads: Vec<Slot>, write: Slot) -> Step {
    Step {
        kernel: KernelRef::new(Map::plain(Vec::new())),
        rule: "test",
        site: None,
        reads,
        write,
        also: Vec::new(),
        covers: Vec::new(),
        zone: 0,
        lane,
        table: None,
        index_table: None,
    }
}

#[test]
fn ping_pong_events() {
    let a_in = Slot::floats(0, 4);
    let a_mid = Slot::floats(1, 4);
    let a_out = Slot::floats(2, 4);
    let b_in = Slot::floats(3, 4);
    let b_mid = Slot::floats(4, 4);
    let b_out = Slot::floats(5, 4);
    let steps = vec![
        dummy(0, vec![a_in], a_mid),
        dummy(1, vec![a_mid], a_out),
        dummy(0, vec![b_in], b_mid),
        dummy(1, vec![b_mid], b_out),
        dummy(0, vec![a_out], a_in),
    ];
    let sync = LaneSync::plan(&steps, false);
    assert!(sync.active);
    assert!(sync.forks.is_empty());
    assert!(sync.waits[0].is_empty());
    assert_eq!(sync.waits[1], vec![sync.records[0].unwrap()]);
    assert!(sync.waits[2].is_empty());
    assert_eq!(sync.waits[3], vec![sync.records[2].unwrap()]);
    assert_eq!(sync.waits[4], vec![sync.records[1].unwrap()]);
    assert_eq!(sync.joins, vec![sync.records[3].unwrap()]);
}

#[test]
fn leading_comm_forks() {
    let steps = vec![dummy(1, vec![Slot::floats(0, 4)], Slot::floats(1, 4))];
    let sync = LaneSync::plan(&steps, false);
    assert!(sync.active);
    assert_eq!(sync.forks.len(), 1);
    assert_eq!(sync.forks[0].0, 1);
    assert_eq!(sync.joins, vec![sync.records[0].unwrap()]);
}

#[test]
fn collectives_serialize() {
    let ar = |lane, r, w| Step {
        kernel: KernelRef::new(AllReduce {
            len: 4,
            wire: DType::F32,
            bf16: false,
        }),
        ..dummy(lane, vec![r], w)
    };
    let steps = vec![
        ar(1, Slot::floats(0, 4), Slot::floats(1, 4)),
        ar(0, Slot::floats(2, 4), Slot::floats(3, 4)),
    ];
    let sync = LaneSync::plan(&steps, false);
    assert_eq!(sync.waits[1], vec![sync.records[0].unwrap()]);
    assert!(sync.joins.is_empty());
    // A copy waits for a sum only with turns.
    let copy = Stage { bytes: 8, batch: 0 }.step(Slot::floats(9, 4), Vec::new());
    let steps = vec![ar(1, Slot::floats(0, 4), Slot::floats(1, 4)), copy];
    let waits = |turns| LaneSync::plan(&steps, turns).waits[1].len();
    assert_eq!((waits(false), waits(true)), (0, 1));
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
        Source::Fixed {
            entry: self.name,
            text: ByBackend::default(),
        }
    }

    fn launches(&self, _step: &Step) -> Vec<Launch> {
        Vec::new()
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
    val(
        len,
        Home::Kept {
            index,
            room: len,
            info: KeptInfo {
                slots: 1,
                context: 1,
                width: len as u32,
                page_rows: 0,
                sparse: false,
                interleaved: false,
                replicated: false,
            },
        },
    )
}

pub(crate) fn peek(name: &'static str, no_spare: bool, reads: Vec<Val>, write: Val) -> Op {
    Op {
        kernel: KernelRef::new(StubCommit {
            name,
            keeping: Keeping::Peeks,
            no_spare,
        }),
        rule: name,
        site: None,
        reads,
        write,
        also: Vec::new(),
        counters: 0,
        covers: Vec::new(),
        zone: 0,
    }
}

#[test]
fn commit_shared() {
    let check = |values, ops, out| {
        let selected = Selected {
            values,
            ops,
            inputs: vec![Val(0)],
            outputs: vec![(out, vec![16])],
            ..Selected::default()
        };
        let plan = assign(&selected, &[0, 1]);
        let commits = &plan.steps[plan.commit()];
        assert_eq!((commits[0].lane, commits[1].lane), (0, 1));
        let sync = LaneSync::plan(commits, false);
        assert!(sync.active && sync.waits[1] == vec![sync.records[0].unwrap()]);
        commits.to_vec()
    };
    let (inp, tmp) = (val(16, Home::Input(0)), val(16, Home::Temp));
    check(
        vec![inp, kept(0, 64), tmp, tmp],
        vec![
            peek("delta_commit", true, vec![Val(0), Val(1)], Val(2)),
            peek("delta_commit", true, vec![Val(2), Val(1)], Val(3)),
        ],
        Val(3),
    );
    // Shared group cache orders across lanes.
    let grp = check(
        vec![inp, kept(0, 64), kept(1, 32), kept(2, 32), tmp, tmp],
        vec![
            peek("group_pool", false, vec![Val(0), Val(1), Val(2)], Val(4)),
            peek("group_pool", false, vec![Val(0), Val(1), Val(3)], Val(5)),
        ],
        Val(5),
    );
    assert_eq!(grp[0].also, vec![grp[0].reads[2], grp[0].reads[1]]);
    assert_eq!(grp[1].also, vec![grp[1].reads[2], grp[1].reads[1]]);
}
