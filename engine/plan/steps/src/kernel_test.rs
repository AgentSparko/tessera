//! Kernel reference caching tests.

use crate::{Kernel, KernelRef, Launch, Source, Step};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug)]
struct Counted(Arc<AtomicUsize>);

impl Kernel for Counted {
    fn name(&self) -> &'static str {
        "counted"
    }
    fn source(&self) -> Source {
        self.0.fetch_add(1, Ordering::Relaxed);
        Source::cuda("extern \"C\" __global__ void k() {}\n", "k")
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
}

/// Entry-only calls cache without computing identity hash.
#[test]
fn entry_caches_source() {
    let calls = Arc::new(AtomicUsize::new(0));
    let k = KernelRef::new(Counted(Arc::clone(&calls)));
    let first = k.entry();
    for _ in 0..100 {
        assert_eq!(k.entry(), first);
    }
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}
