use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, Entry, EntryKind, Graph, NodeId, Op, Output, Port, Role, Row, Stage,
    TensorType,
};
use tessera_lower::kernels::{Map, MapStage};
use tessera_lower::sites::Chain;
use tessera_lower::{
    ByBackend, Device, Kernel, KernelRef, Launch, Needs, Plan, Shape, Slot, Source, Step, Tree,
    Wants, define_prefix, kernel_identity, prefixed,
};
use tessera_testkit::graphs::push_node as push;

struct CountingAlloc;

thread_local! {
    static TRACK: Cell<bool> = const { Cell::new(false) };
    static LIVE: Cell<isize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && TRACK.with(Cell::get) {
            LIVE.with(|n| n.set(n.get() + layout.size() as isize));
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if TRACK.with(Cell::get) {
            LIVE.with(|n| n.set(n.get() - layout.size() as isize));
        }
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let next = unsafe { System.realloc(ptr, layout, new_size) };
        if !next.is_null() && TRACK.with(Cell::get) {
            LIVE.with(|n| n.set(n.get() + new_size as isize - layout.size() as isize));
        }
        next
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

fn f32_ty(dims: Vec<tessera_graph::DimExpr>) -> TensorType {
    TensorType::new(dims, DType::F32)
}

fn row(stage: Stage) -> Op {
    Op::Row(Row(vec![stage]))
}

/// A step entry with two `ty` token inputs.
fn step_entry(g: &mut Graph, ty: &TensorType, outs: &[NodeId]) {
    let port = || Port {
        role: Role::Tokens,
        ty: ty.clone(),
    };
    let output = |&node: &NodeId| Output {
        role: Role::Logits,
        node,
    };
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: vec![port(), port()],
        outputs: outs.iter().map(output).collect(),
    });
}

/// The chain site at `g`'s first output, and its tree.
fn chain_at(g: &Graph) -> (Chain, Tree<'_>) {
    let dev = Device::default();
    let parts = dev.division();
    let r = [(Rows, 1)];
    let tree = Tree::upto(g, 0, Wants::ALL, &r, &[], &dev.pins, dev.kept, &parts, 0).unwrap();
    (tree.site(tree.outputs[0].0).expect("chain matches"), tree)
}

#[test]
fn chain_stops_turn() {
    use tessera_testkit::graphs::{turned, with_stage};
    let g = turned(&[Dim::bounded(Rows, 8)]);
    let gate = g.entries[0].outputs[0].node;
    let up = Some(g.nodes[gate.0 as usize].ty.clone());
    let g = with_stage(with_stage(g, Stage::Act(Act::Silu), None), Stage::Mul, up);
    let (chain, tree) = chain_at(&g);
    // Chain stops at gate rather than svh.
    assert_eq!(chain.stages.len(), 2);
    assert_eq!(chain.reads[0], tree.of(gate).unwrap());
}

/// Equal name and Debug text. Entry, source and guess differ.
#[derive(Clone, Copy, Kernel)]
#[launch(
    name = "same_op",
    sizes = [8, 640],
    guess = self.2,
    source = same_source,
    launches = Vec::new(),
)]
struct Same(&'static str, Body, f64);

#[derive(Clone, Copy)]
enum Body {
    Text(&'static str),
    Made(MapStage),
}

impl std::fmt::Debug for Same {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("same")
    }
}

fn same_source(k: &Same) -> Source {
    let stage = match k.1 {
        Body::Text(text) => {
            let (text, entry) = (ByBackend::from_fn(|_| text), k.0);
            return Source::Fixed { text, entry };
        }
        Body::Made(stage) => stage,
    };
    let Source::Made(mut body) = Map::plain(vec![stage]).source() else {
        unreachable!();
    };
    body.entry = k.0.into();
    Source::Made(body)
}

fn step_of<K: Kernel + 'static>(k: K, len: usize) -> Step {
    Step {
        kernel: KernelRef::new(k),
        rule: "r",
        site: None,
        reads: Vec::new(),
        write: Slot::floats(0, len),
        also: Vec::new(),
        covers: Vec::new(),
        zone: 0,
        lane: 0,
        table: None,
        index_table: None,
    }
}

#[test]
fn source_identity() {
    use Body::{Made, Text};
    let (add, mul) = (Made(MapStage::Add), Made(MapStage::Mul));
    for [a, b, c] in [
        [
            ("entry_a", Text("v1")),
            ("entry_b", Text("v1")),
            ("entry_a", Text("v2")),
        ],
        [("made_a", add), ("made_b", add), ("made_a", mul)],
    ] {
        let dev = Device::default();
        let (a, b, c) = (
            Same(a.0, a.1, 1e-6),
            Same(b.0, b.1, 9e-6),
            Same(c.0, c.1, 5e-6),
        );
        let [ia, ib, ic] = [a, b, c].map(|k| kernel_identity(&k));
        assert_eq!((ia.0.as_ref(), ib.0.as_ref()), (a.0, b.0));
        assert!(ia != ib && ia != ic);
        let [sa, sb, sc] = [a, b, c].map(|k| dev.seconds(&k, 16));
        let far = |x: f64, y: f64| (x - y).abs() > 1e-5;
        assert!(far(sa, sb) && far(sa, sc) && far(sb, sc), "{sa} {sb} {sc}");
    }
}

#[test]
fn timings_prefer_source() {
    let mut dev = Device::default();
    let a = Same("made_a", Body::Made(MapStage::Add), 1e-6);
    let b = Same("made_b", Body::Made(MapStage::Mul), 1e-6);
    let c = Same("made_c", Body::Made(MapStage::Act(Act::Silu)), 1e-6);
    let (sa, sb) = (step_of(a, 16), step_of(b, 16));
    dev.fit([(&sa, 1e-3), (&sb, 10e-3)]);
    assert_eq!(dev.samples(), 2);
    assert!((dev.seconds(&a, 16) - 1e-3).abs() < 1e-9);
    assert!((dev.seconds(&b, 16) - 10e-3).abs() < 1e-9);
    let fallback = dev.seconds(&c, 16);
    assert!((fallback - 5.5e-3).abs() < 1e-6, "fallback {fallback}");
    dev.fit_cold([(&sa, 2e-3), (&sb, 40e-3)]);
    assert!((dev.seconds_in(0, &a, 16, true) - 2e-3).abs() < 1e-9);
    assert!((dev.seconds_in(0, &b, 16, true) - 40e-3).abs() < 1e-9);
}

struct CountingMade {
    calls: Arc<AtomicUsize>,
    loads: Option<Arc<AtomicUsize>>,
    key: Option<u64>,
    scale: bool,
}

fn counting(
    calls: &Arc<AtomicUsize>,
    loads: Option<&Arc<AtomicUsize>>,
    key: Option<u64>,
    scale: bool,
) -> CountingMade {
    let (calls, loads) = (Arc::clone(calls), loads.map(Arc::clone));
    CountingMade {
        calls,
        loads,
        key,
        scale,
    }
}

impl std::fmt::Debug for CountingMade {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "counting_made {} {}", self.scale, self.loads.is_some())
    }
}

impl Kernel for CountingMade {
    fn name(&self) -> &'static str {
        "counting_made"
    }
    fn source(&self) -> Source {
        self.calls.fetch_add(1, Ordering::Relaxed);
        scaled_map(self.scale).source()
    }
    fn load(&self, len: usize) -> Option<tessera_lower::Load> {
        let loads = self.loads.as_ref()?;
        loads.fetch_add(1, Ordering::Relaxed);
        scaled_map(self.scale).load(len)
    }
    fn load_key(&self) -> Option<u64> {
        self.key
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
}

#[test]
fn made_identity_no_leak() {
    let dev = Device::default();
    let map = Map::plain(vec![MapStage::Add]);
    let warm = dev.seconds(&map, 16);
    assert!(warm > 0.0);
    // Repeated warmed Map hits retain zero bytes.
    for _ in 0..2 {
        LIVE.with(|n| n.set(0));
        TRACK.with(|t| t.set(true));
        for _ in 0..10_000 {
            assert_eq!(dev.seconds(&map, 16), warm);
        }
        TRACK.with(|t| t.set(false));
        assert_eq!(LIVE.with(Cell::get), 0, "made identity leaked bytes");
    }
    // KernelRef caches entry and identity without re-rendering source.
    let calls = Arc::new(AtomicUsize::new(0));
    let step = step_of(counting(&calls, None, None, false), 16);
    let plan = Plan::default();
    let id = step.kernel.identity();
    for _ in 0..100 {
        assert_eq!(
            (step.kernel.identity(), step.kernel.entry()),
            (id.clone(), id.0.clone())
        );
        assert!(dev.step_seconds(&plan, &step).unwrap().0 > 0.0);
    }
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    // Entry-only calls cache without computing identity hash.
    let entry_calls = Arc::new(AtomicUsize::new(0));
    let k = KernelRef::new(counting(&entry_calls, None, None, false));
    let first = k.entry();
    for _ in 0..100 {
        assert_eq!(k.entry(), first);
    }
    assert_eq!(entry_calls.load(Ordering::Relaxed), 1);
}

#[test]
fn unmeasured_skips_source() {
    let mut dev = Device::default();
    let calls = Arc::new(AtomicUsize::new(0));
    let k = counting(&calls, None, None, false);
    let step = step_of(counting(&calls, None, None, false), 16);
    let plan = Plan::default();
    assert!(dev.seconds(&k, 16) > 0.0);
    assert!(dev.step_seconds(&plan, &step).unwrap().0 > 0.0);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    dev.fit([(&step, 2e-3)]);
    assert!((dev.seconds(&k, 16) - 2e-3).abs() < 1e-9 && calls.load(Ordering::Relaxed) > 0);
}

fn gb10_device() -> Device {
    Device::default().on(tessera_lower::Platform {
        name: "NVIDIA GB10".into(),
        backend: "cuda".into(),
        units: 48,
        bandwidth: 273e9,
        limits: tessera_lower::Limits::assumed(),
        ..tessera_lower::Platform::default()
    })
}

#[test]
fn unmeasured_caches_chip_model() {
    let dev = gb10_device();
    let calls = Arc::new(AtomicUsize::new(0));
    let loads = Arc::new(AtomicUsize::new(0));
    let k = counting(&calls, Some(&loads), Some(1), false);
    let first = dev.seconds(&k, 256);
    assert!(first > 0.0);
    for _ in 0..100 {
        assert_eq!(dev.seconds(&k, 256), first);
    }
    assert_eq!(
        (calls.load(Ordering::Relaxed), loads.load(Ordering::Relaxed)),
        (0, 1)
    );
    // Distinct load keys never alias on the same device.
    let other_loads = Arc::new(AtomicUsize::new(0));
    let other = counting(&calls, Some(&other_loads), Some(2), true);
    assert_eq!(
        dev.seconds(&other, 16_777_216),
        gb10_device().seconds(&other, 16_777_216)
    );
    assert_eq!(other_loads.load(Ordering::Relaxed), 2);
}

/// Debug builds catch a load_key missing a read field.
#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "load_key misses a field")]
fn unmeasured_key_misses_field() {
    let (dev, c, l) = (gb10_device(), Arc::default(), Arc::default());
    // Without the check, the scaled kernel gets the plain estimate.
    dev.seconds(&counting(&c, Some(&l), Some(3), false), 16_777_216);
    dev.seconds(&counting(&c, Some(&l), Some(3), true), 16_777_216);
}

#[test]
fn unmeasured_map_order_independent() {
    let len = 16_777_216;
    let add = Map::plain(vec![MapStage::Add]);
    let scale = Map::plain(vec![MapStage::Scale(1.5)]);
    assert_eq!(add.sizes(), scale.sizes());
    assert_eq!(add.work(len), scale.work(len));
    order_free(&add, &scale, len);
}

/// Fresh estimates differ and hold in either evaluation order.
fn order_free(a: &dyn Kernel, b: &dyn Kernel, len: usize) -> (f64, f64) {
    let (fa, fb) = (gb10_device().seconds(a, len), gb10_device().seconds(b, len));
    assert_ne!(fa, fb);
    let ab = gb10_device();
    assert_eq!((ab.seconds(a, len), ab.seconds(b, len)), (fa, fb));
    let ba = gb10_device();
    assert_eq!((ba.seconds(b, len), ba.seconds(a, len)), (fb, fa));
    (fa, fb)
}

thread_local! {
    static DERIVED_LOADS: Cell<usize> = const { Cell::new(0) };
}

#[derive(Debug, Kernel)]
#[launch(
    name = "derived_keyed",
    sizes = [16],
    source = Map::plain(vec![MapStage::Add]).source(),
    launches = Vec::new(),
    load = derived_keyed_load,
    load_key = tessera_lower::load_key(self.scale),
)]
struct DerivedKeyed {
    scale: bool,
}

fn derived_keyed_load(k: &DerivedKeyed, len: usize) -> Option<tessera_lower::Load> {
    DERIVED_LOADS.with(|n| n.set(n.get() + 1));
    scaled_map(k.scale).load(len)
}

fn scaled_map(scale: bool) -> Map {
    Map::plain(vec![if scale {
        MapStage::Scale(1.5)
    } else {
        MapStage::Add
    }])
}

struct LoadPolicy(bool);

impl std::fmt::Debug for LoadPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LoadPolicy")
    }
}

#[derive(Debug, Kernel)]
#[launch(
    name = "derived_policy",
    sizes = [16],
    source = self.map().source(),
    launches = Vec::new(),
    load = self.map().load(len),
)]
struct PolicyKernel(LoadPolicy);

impl PolicyKernel {
    fn map(&self) -> Map {
        scaled_map(!self.0.0)
    }
}

#[test]
fn derived_load_key_explicit() {
    let (len, a, b) = (
        16_777_216,
        DerivedKeyed { scale: false },
        DerivedKeyed { scale: true },
    );
    assert!(a.load_key().is_some() && b.load_key().is_some() && a.load_key() != b.load_key());
    let dev = gb10_device();
    DERIVED_LOADS.with(|n| n.set(0));
    let sa = dev.seconds(&a, len);
    for _ in 0..100 {
        assert_eq!(dev.seconds(&a, len), sa);
    }
    assert_eq!(DERIVED_LOADS.with(Cell::get), 1);
    let sb = dev.seconds(&b, len);
    assert_eq!(DERIVED_LOADS.with(Cell::get), 2);
    assert_eq!(order_free(&a, &b, len), (sa, sb));
    // Missing load_key stays uncached even with equal Debug text.
    let (pa, pb) = (
        PolicyKernel(LoadPolicy(true)),
        PolicyKernel(LoadPolicy(false)),
    );
    assert_eq!(
        (format!("{pa:?}"), pa.load_key(), pb.load_key()),
        (format!("{pb:?}"), None, None)
    );
    order_free(&pa, &pb, len);
}

#[test]
fn gpu_skips_lacked_rules() {
    use tessera_lower::{Backend, Draft, Propose, Rule, T, select};
    static PROBES: AtomicUsize = AtomicUsize::new(0);
    struct MetalOnly;
    impl Propose for MetalOnly {
        fn at(&self, _: &Tree, _: T) -> Option<Vec<Draft>> {
            PROBES.fetch_add(1, Ordering::Relaxed);
            None
        }
        fn lacks(&self) -> &'static [Backend] {
            &[Backend::Cuda]
        }
    }
    static RULE: Rule = Rule {
        name: "test_metal_only_lacks_cuda",
        propose: &MetalOnly,
        module: module_path!(),
    };
    let g = tessera_testkit::graphs::scale_add_chain(1);
    PROBES.store(0, Ordering::Relaxed);
    let _ = select(&g, 0, &[(Rows, 8)], &gb10_device().adding(&RULE));
    assert_eq!(PROBES.load(Ordering::Relaxed), 0);
    let metal = Device::default()
        .on(tessera_lower::Platform {
            name: "Apple M4".into(),
            backend: "metal".into(),
            limits: tessera_lower::Limits::assumed(),
            ..tessera_lower::Platform::default()
        })
        .adding(&RULE);
    let _ = select(&g, 0, &[(Rows, 8)], &metal);
    assert!(PROBES.load(Ordering::Relaxed) > 0);
}

/// `silu(min(x, 7)) * clamp(up, lo, 7)`. `shared` also outputs the clamp.
fn clamp_graph(min_first: bool, lo: f32, shared: bool) -> (Graph, [NodeId; 2]) {
    let mut graph = Graph::new(vec![Dim::bounded(Rows, 8)]);
    let x_ty = f32_ty(vec![Rows.into(), 128u64.into()]);
    let g = &mut graph;
    let x = push(g, Op::Input { entry: 0, port: 0 }, vec![], x_ty.clone());
    let up = push(g, Op::Input { entry: 0, port: 1 }, vec![], x_ty.clone());
    let capped = push(g, row(Stage::Min(7.0)), vec![x], x_ty.clone());
    let act = push(g, row(Stage::Act(Act::Silu)), vec![capped], x_ty.clone());
    let (a, b) = (Stage::Min(7.0), Stage::Max(lo));
    let (first, second) = if min_first { (a, b) } else { (b, a) };
    let hi = push(g, row(first), vec![up], x_ty.clone());
    let held = push(g, row(second), vec![hi], x_ty.clone());
    let out = push(g, row(Stage::Mul), vec![act, held], x_ty.clone());
    step_entry(g, &x_ty, &[out, held][..1 + usize::from(shared)]);
    (graph, [x, up])
}

fn clamp_chain(min_first: bool, lo: f32, shared: bool) -> (Chain, Vec<tessera_lower::T>) {
    let (g, ins) = clamp_graph(min_first, lo, shared);
    let (chain, tree) = chain_at(&g);
    (chain, ins.iter().map(|n| tree.of(*n).unwrap()).collect())
}

#[test]
fn chain_folds_clamp() {
    // Max-first, near-bound and shared clamps must not fold.
    let near = (-7.0f32).next_down();
    for (min_first, lo, shared, folds) in [
        (true, -7.0, false, true),
        (false, -7.0, false, false),
        (true, near, false, false),
        (true, -7.0, true, false),
    ] {
        let (chain, ins) = clamp_chain(min_first, lo, shared);
        assert_eq!(chain.stages.contains(&MapStage::MulClamp(7.0)), folds);
        if folds {
            let want = [
                MapStage::Min(7.0),
                MapStage::Act(Act::Silu),
                MapStage::MulClamp(7.0),
            ];
            assert_eq!((&chain.stages[..], chain.reads), (&want[..], ins));
        }
    }
}

#[test]
fn mul_clamp_bits() {
    use tessera_codegen::stage::{Row as RowCall, apply};
    let c = 10.0f32;
    let (nan, inf) = (f32::NAN, f32::INFINITY);
    let e = [nan, inf, -inf, c, -c, 0.0, -0.0, 9.5, -11.0, 1e30];
    let pairs = e.iter().flat_map(|g| e.iter().map(move |u| (*g, *u)));
    let (gate, up): (Vec<f32>, Vec<f32>) = pairs.unzip();
    let mut fused = gate.clone();
    apply(RowCall::MulClamp, &mut fused, &up, c);
    let mut held = up.clone();
    apply(RowCall::Min, &mut held, &[], c);
    apply(RowCall::Max, &mut held, &[], -c);
    let mut split = gate.clone();
    apply(RowCall::Mul, &mut split, &held, 0.0);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&fused), bits(&split));
}

#[derive(Debug, Kernel)]
#[launch(
    name = "stub",
    sizes = Vec::<usize>::new(),
    source = Source::cuda(prefixed(self.prefix, "extern \"C\" __global__ void k() {}\n"), "k"),
    launches = vec![Launch::plain(step, &[1], Shape::grid((4, 1), self.threads))],
    needs = Needs {
        dynamic_shared: self.shared,
        ..Needs::default()
    },
)]
struct Stub {
    prefix: &'static str,
    threads: usize,
    shared: usize,
}

#[test]
fn fingerprint_tracks_changes() {
    let fp = |id, prefix, threads, shared| {
        let stub = Stub {
            prefix,
            threads,
            shared,
        };
        let (buffers, steps) = (vec![64], vec![step_of(stub, 16)]);
        let plan = Plan {
            id,
            buffers,
            steps,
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
