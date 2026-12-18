//! Host settings and runners for tests.

use crate::slice::{SliceOut, SlicedPlan, next_slice, start_slice};
use crate::{Error, Run};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use tessera_codegen::Precision;
use tessera_engine_comm::{Error as CommError, Transport};
use tessera_engine_settings::Settings;
use tessera_lower::form::F32_FORM;
use tessera_lower::kernels::AllReduce;
use tessera_lower::{Home, KernelRef, Loaded, Op, Plan, Slot, Step, Val, Value};
use tessera_mem::Tensor;

/// Rank 0 of one rank per packet. Peers send `packets`.
pub struct Scripted {
    pub packets: Vec<Vec<u8>>,
}

impl Scripted {
    /// `ranks` ranks whose peers send nothing.
    pub fn quiet(ranks: usize) -> Self {
        let packets = vec![Vec::new(); ranks];
        Self { packets }
    }
}

impl Transport for Scripted {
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

/// One end of a two-rank link in one process.
pub struct Pair {
    rank: u32,
    send: Sender<Vec<u8>>,
    recv: Receiver<Vec<u8>>,
    calls: Arc<AtomicUsize>,
}

impl Transport for Pair {
    fn rank(&self) -> u32 {
        self.rank
    }
    fn ranks(&self) -> u32 {
        2
    }
    fn exchange(&mut self, part: &[u8]) -> Result<Vec<Vec<u8>>, CommError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let err = || CommError::Link("closed".into());
        self.send.send(part.to_vec()).map_err(|_| err())?;
        let peer = self.recv.recv().map_err(|_| err())?;
        let (a, b) = (part.to_vec(), peer);
        Ok(if self.rank == 0 {
            vec![a, b]
        } else {
            vec![b, a]
        })
    }
}

/// Both ends of a link and their exchange count.
pub fn pair() -> (Pair, Pair, Arc<AtomicUsize>) {
    let ((send0, recv1), (send1, recv0)) = (channel(), channel());
    let calls = Arc::new(AtomicUsize::new(0));
    let end = |rank, send, recv| Pair {
        rank,
        send,
        recv,
        calls: calls.clone(),
    };
    (end(0, send0, recv0), end(1, send1, recv1), calls)
}

/// A host runner that runs every tree in lockstep.
pub fn lockstep(plan: Plan, settings: &Settings) -> Result<Box<dyn Run>, Error> {
    let (lanes, memory) = (settings.host_lanes, settings.memory);
    let runner = crate::cpu::Runner::new(plan, lanes, Precision::EXACT, memory, false)?;
    Ok(Box::new(runner))
}

/// Settings for plans on the host.
pub fn host() -> Settings {
    Settings::default()
}

/// A zone-0 step of rule `test` on lane 0.
pub fn step(kernel: KernelRef, reads: Vec<Slot>, write: Slot) -> Step {
    Step {
        kernel,
        rule: "test",
        site: None,
        reads,
        write,
        also: Vec::new(),
        covers: Vec::new(),
        zone: 0,
        lane: 0,
        table: None,
        index_table: None,
    }
}

/// A zone-0 op of rule `test`.
pub fn op(kernel: KernelRef, reads: Vec<Val>, write: Val) -> Op {
    Op {
        kernel,
        rule: "test",
        site: None,
        reads,
        write,
        also: Vec::new(),
        counters: 0,
        covers: Vec::new(),
        zone: 0,
    }
}

/// Weight `weight` loaded whole into `slot`.
pub fn loaded(weight: u32, slot: Slot) -> Loaded {
    Loaded {
        weight,
        slot,
        share: None,
        part: None,
        bytes: None,
    }
}

/// An all-reduce of `len` floats over an F32 wire.
pub fn all_reduce(len: usize) -> KernelRef {
    let wire = tessera_mem::DType::F32;
    KernelRef::new(AllReduce {
        len,
        wire,
        bf16: false,
    })
}

/// A zone-0 F32 value of `len` floats.
pub fn value(len: usize, home: Home) -> Value {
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

/// Checks sliced `plan` runs against one run, with `other` between.
pub fn slice_parity(
    plan: &Plan,
    other: &Plan,
    (inp, alt): (&Tensor, &Tensor),
    slices: usize,
) -> (Box<dyn Run>, Box<SlicedPlan>, usize) {
    let settings = host();
    let mut base = lockstep(plan.clone(), &settings).unwrap();
    base.feed(&[inp.view()]).unwrap();
    base.submit(plan.forward()).unwrap();
    let want = base.read(plan.outputs[0].slot).unwrap();
    let mut runner = lockstep(plan.clone(), &settings).unwrap();
    runner.feed(&[inp.view()]).unwrap();
    let outs: Vec<Slot> = plan.outputs.iter().map(|o| o.slot).collect();
    let SliceOut::Pending(mut st) = start_slice(&mut *runner, Vec::new(), outs, slices).unwrap()
    else {
        panic!("expected pending slice");
    };
    let (mut done, mut inter) = (None, 0usize);
    while done.is_none() {
        runner.replan(other).unwrap();
        runner.feed(&[alt.view()]).unwrap();
        runner.submit(other.forward()).unwrap();
        inter += 1;
        runner.replan(st.plan()).unwrap();
        done = next_slice(&mut *runner, &mut st, false).unwrap();
    }
    let got = runner.read(done.unwrap()[0]).unwrap();
    assert_eq!(got.floats().unwrap(), want.floats().unwrap());
    (runner, st, inter)
}

/// Multi-layer map plan for sliced execution parity tests.
pub fn layered_plan(layers: usize, len: usize, scale: f32) -> Plan {
    use tessera_graph::Act;
    use tessera_lower::Output;
    use tessera_lower::kernels::{Map, MapStage};

    let bytes = len * 4;
    let mut plan = Plan {
        id: Plan::fresh(),
        buffers: vec![bytes, bytes * 2, bytes],
        zones: vec![0, 0, 0],
        inputs: vec![Slot::floats(0, len)],
        outputs: vec![Output {
            slot: Slot::floats(2, len),
            shape: vec![len],
        }],
        ..Plan::default()
    };
    let s_a = Slot::floats(1, len);
    let mut s_b = Slot::floats(1, len);
    s_b.offset = bytes;
    let mk = |site: &str, k: Map, reads: Vec<Slot>, write: Slot| Step {
        site: Some(site.to_owned()),
        ..step(KernelRef::new(k), reads, write)
    };
    for l in 0..layers {
        let inp = if l == 0 { Slot::floats(0, len) } else { s_a };
        let out = if l + 1 == layers {
            Slot::floats(2, len)
        } else {
            s_a
        };
        plan.steps.push(mk(
            &format!("layer.{l}.attention@n0"),
            Map::plain(vec![MapStage::Scale(scale), MapStage::Act(Act::Silu)]),
            vec![inp],
            s_b,
        ));
        plan.steps.push(mk(
            &format!("layer.{l}.moe@n1"),
            Map::plain(vec![MapStage::Add]),
            vec![s_b, Slot::floats(0, len)],
            out,
        ));
    }
    plan
}
