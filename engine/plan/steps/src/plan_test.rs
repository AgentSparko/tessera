//! Plan fingerprint tests.

use crate::{Kernel, KernelRef, Launch, Needs, Plan, Shape, Slot, Source, Step};
use crate::{define_prefix, prefixed};

#[derive(Debug)]
struct Stub {
    prefix: &'static str,
    threads: usize,
    shared: usize,
}

impl Kernel for Stub {
    fn name(&self) -> &'static str {
        "stub"
    }
    fn source(&self) -> Source {
        Source::cuda(prefixed(self.prefix, "extern \"C\" __global__ void k() {}\n"), "k")
    }
    fn launches(&self, step: &Step) -> Vec<Launch> {
        vec![Launch::plain(step, &[1], Shape::grid((4, 1), self.threads))]
    }
    fn needs(&self) -> Needs {
        Needs {
            dynamic_shared: self.shared,
            ..Needs::default()
        }
    }
}

#[test]
fn fingerprint_tracks_changes() {
    let fp = |id, prefix, threads, shared| {
        let stub = Stub {
            prefix,
            threads,
            shared,
        };
        let step = Step {
            kernel: KernelRef::new(stub),
            rule: "r",
            site: None,
            reads: Vec::new(),
            write: Slot::floats(0, 16),
            also: Vec::new(),
            covers: Vec::new(),
            zone: 0,
            lane: 0,
            table: None,
            index_table: None,
        };
        let plan = Plan {
            id,
            buffers: vec![64],
            steps: vec![step],
            ..Plan::default()
        };
        plan.fingerprint()
    };
    let base = fp(1, "", 128, 0);
    assert_eq!(fp(99, "", 128, 0), base);
    let mb = define_prefix([("MIN_BLOCKS", "4")]).unwrap();
    assert_ne!(fp(2, Box::leak(mb.into_boxed_str()), 128, 0), base);
    assert_ne!(fp(3, "", 256, 0), base);
    assert_ne!(fp(4, "", 128, 4096), base);
}
