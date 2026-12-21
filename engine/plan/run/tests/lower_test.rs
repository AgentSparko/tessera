//! Plans for small graphs, with lower's own kernels.

use tessera_graph::DimName::{self, Context, Hidden, Rows, Seqs};
use tessera_graph::{Act, Composite, DType, Dim, Graph, Stage, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Load, named};
use tessera_lower::kernels::{Map, MapStage, Widen};
use tessera_lower::sites;
use tessera_lower::{
    Arg, Buffer, Compute, Device, Dialect, Draft, Error, Fit, Kernel, KernelRef, Pins, Plan,
    Recipe, Site, Slot, Source, Step, T, Term, Tree, Wants,
};
use tessera_lower::{Home, Value, assign, lower, peak, rules, schedule, select};
use tessera_run::testing::{all_reduce, host, loaded, op as base_op, step as base_step, value};
use tessera_run::{Held, open};
use tessera_sim::Chip;
use tessera_testkit::graphs::floats;
use tessera_testkit::{Noise, fill, max_abs_diff, scratch};
use tessera_trace::{EntryKind, Model, Port, Role, Vector, Weights, declare};

// Lowering needs one rule from outside lower.
fn nothing(_: &Tree, _: T) -> Option<Vec<Draft>> {
    None
}

tessera_lower::rule!("nothing", nothing);

const SIZES: [(DimName, u64); 2] = [(Seqs, 2), (Rows, 3)];

#[derive(Weights)]
struct Gains {
    #[shape(Hidden)]
    a: Vector,
    #[shape(Hidden)]
    b: Vector,
}

fn ids<const N: usize>(shape: [DimName; N]) -> Port {
    let ty = TensorType::new(shape, DType::U32);
    let role = Role::Slots;
    Port { role, ty }
}

/// Maps over rows, where two values have two readers each.
fn ladder() -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 8),
        Dim::fixed(Hidden, 16),
    ]);
    let w: Gains = declare(&m);
    let port = || floats([Seqs, Rows, Hidden]);
    let [x, y] = m.entry(EntryKind::Forward, [port(), port()]);
    let h1 = x.add(&y);
    let h2 = h1.act(Act::Silu).mul(&y.mul_vector(&w.a)).mul(&x);
    let out = h1.add(&h2.mul_vector(&w.b).act(Act::Silu)).add(&h2);
    m.finish([(Role::Logits, &out)])
}

/// New rows into kept keys and values, summed.
fn appended() -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 16),
        Dim::bounded(Context, 16),
        Dim::fixed(Hidden, 16),
    ]);
    let w: Gains = declare(&m);
    let ports = [
        floats([Rows, Hidden]),
        floats([Rows, Hidden]),
        ids([Rows]),
        ids([Rows]),
    ];
    let [k, v, slots, positions] = m.entry(EntryKind::Step, ports);
    let kept = TensorType::new([Seqs, Context, Hidden], DType::F32);
    let (keys, values) = (m.kept(kept.clone()), m.kept(kept));
    let by = [&slots, &positions];
    let out = k.append(&keys, by).add(&v.append(&values, by));
    m.finish([(Role::Logits, &out.mul_vector(&w.a))])
}

fn count(plan: &Plan, kernel: &str) -> usize {
    let named = |s: &&tessera_lower::Step| s.kernel.name() == kernel;
    plan.steps.iter().filter(named).count()
}

fn names(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

/// Weights and entry-0 inputs of `g`, drawn from `Noise(seed)`.
fn filled(g: &Graph, sizes: &[(DimName, u64)], seed: u64) -> (Vec<Tensor>, Vec<Tensor>) {
    let mut noise = Noise(seed);
    let mut draw = |ty| fill(g, ty, sizes, &mut noise).unwrap();
    let weights = g.weights.iter().map(|w| draw(&w.ty)).collect();
    let inputs = g.entries[0].inputs.iter().map(|p| draw(&p.ty)).collect();
    (weights, inputs)
}

/// Output 0 of `plan` on the host, with `weights` loaded.
fn ran(plan: Plan, weights: &[Tensor], inputs: &[Tensor]) -> Tensor {
    let mut runner = open(plan, &host()).unwrap();
    for (at, w) in weights.iter().enumerate() {
        runner.load(at as u32, w.view()).unwrap();
    }
    let feeds: Vec<_> = inputs.iter().map(Tensor::view).collect();
    runner.run(&feeds).unwrap().remove(0)
}

fn gate() -> Map {
    Map::plain(vec![MapStage::Act(Act::Silu), MapStage::Mul])
}

#[test]
fn maps_match_cpu() {
    let g = ladder();
    let (weights, inputs) = filled(&g, &SIZES, 5);
    // Narrow weights, then narrow activations, run without casts.
    let cases = [
        (F32_FORM, F32_FORM, 1e-5),
        (BF16_FORM, F32_FORM, 1e-5),
        (named("f16").unwrap(), F32_FORM, 1e-5),
        (F32_FORM, BF16_FORM, 5e-2),
        (F32_FORM, FP8_FORM, 0.5),
    ];
    for (stored, acts, tol) in cases {
        // The reference sees the weights in the plan's stored form.
        let kept: Vec<Tensor> = (weights.iter())
            .map(|t| Tensor::f32(t.shape.clone(), stored.roundtrip(t.floats().unwrap())))
            .collect();
        let want = run(&g, &kept, 0, &inputs).unwrap();
        let pins = Pins::all(stored).activations(acts).outputs(acts);
        let plan = lower(&g, 0, &SIZES, &Device::guess(&host()).pinned(pins)).unwrap();
        assert!(names(&plan).contains(&"map"));
        assert_eq!((count(&plan, "widen"), count(&plan, "narrow")), (0, 0));
        assert_eq!(plan.outputs[0].slot.form, acts);
        assert_eq!(plan.outputs[0].slot.bytes(), acts.bytes(2 * 3 * 16));
        let got = ran(plan, &kept, &inputs);
        let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        let on = host().backend;
        assert!(
            off < tol,
            "{}/{} on {on:?}: off by {off:e}",
            stored.name(),
            acts.name()
        );
    }
}

#[test]
fn buffers_are_shared() {
    let g = ladder();
    let plan = lower(&g, 0, &SIZES, &Device::guess(&host())).unwrap();
    assert_eq!(plan.order(), tessera_graph::Order::Fixed);
    for s in &plan.steps {
        let same = |r: &Slot| r.buffer == s.write.buffer && r.offset == s.write.offset;
        let in_place = s.reads.iter().any(same);
        assert_eq!(in_place, s.kernel.overwrites());
    }
    let values = plan.weights.len() + plan.inputs.len() + plan.steps.len();
    assert!(
        plan.buffers.len() < values,
        "dead values free their buffers"
    );
    let unsized_rows = lower(&g, 0, &[(Seqs, 2)], &Device::guess(&host()));
    assert!(matches!(unsized_rows, Err(Error::Size(_))));
}

#[test]
fn sources_differ() {
    let hash = |stages: Vec<MapStage>| Map::plain(stages).source().hash();
    assert_eq!(hash(vec![MapStage::Add]), hash(vec![MapStage::Add]));
    assert_ne!(hash(vec![MapStage::Add]), hash(vec![MapStage::Mul]));
    let widen = Widen {
        len: 4,
        form: BF16_FORM,
    };
    assert_ne!(hash(Vec::new()), widen.source().hash());
}

#[test]
fn rule_names_differ() {
    // Rules sharing a name would share a cost curve.
    let names: Vec<&str> = rules().iter().map(|r| r.name).collect();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(names, sorted, "rule names are unique and ordered");
}

#[test]
fn order_saves_memory() {
    let g = ladder();
    let picked = select(&g, 0, &SIZES, &Device::guess(&host())).unwrap();
    let traced: Vec<usize> = (0..picked.ops.len()).collect();
    let order = schedule(&picked);
    let mut sorted = order.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, traced, "every op runs once");
    assert!(peak(&picked, &order) <= peak(&picked, &traced));
    assert!(assign(&picked, &order).scratch() <= assign(&picked, &traced).scratch());
}

#[test]
fn dialects_agree() {
    let Source::Made(body) = gate().source() else {
        panic!("maps are generated");
    };
    let (metal, cuda) = (
        body.text().render(Dialect::Metal),
        body.text().render(Dialect::Cuda),
    );
    // Buffers, then scalars, in one order for both.
    assert!(metal.contains("device const float *a0 [[buffer(1)]]"));
    assert!(metal.contains("constant u32 &len [[buffer(3)]]"));
    let order = "const float *x,\n    const float *a0,\n    float *out,\n    u32 len\n";
    assert!(cuda.contains(order), "{cuda}");
    assert!(cuda.contains(&format!("__global__ void {}(", body.entry)));
    for body in [&metal, &cuda] {
        assert!(body.contains("v = (v * a0[(u64)gid]);"), "{body}");
    }
}

/// A toy step plan: `rows` new, `all` kept afterwards.
fn step(seqs: u64, rows: u64, all: u64) -> Result<Plan, Error> {
    let sizes = [(Seqs, seqs), (Rows, rows), (Context, all)];
    lower(&appended(), 0, &sizes, &Device::guess(&host()))
}

#[test]
fn kept_rows_fit() {
    let plan = step(1, 2, 5).unwrap();
    assert_eq!(plan.kept.len(), 2, "keys and values");
    // Sixteen rows of sixteen, two kept tensors in one arena.
    for (i, (_, slot)) in plan.kept.iter().enumerate() {
        let got = (slot.len, slot.offset, plan.buffers[slot.buffer as usize]);
        assert_eq!(got, (80, i * 1024, 2048));
    }
    let appends = plan.steps.iter().filter(|s| s.kernel.name() == "scatter");
    for s in appends.clone() {
        assert!(plan.kept.iter().any(|(_, slot)| *slot == s.write));
        let [launch] = &s.launches()[..] else {
            panic!("one scatter");
        };
        // Two rows of sixteen, into slots of sixteen rows.
        assert_eq!(launch.args[4..], [2, 16, 16].map(Arg::count));
    }
    assert_eq!(appends.count(), 2);
    let scratch: usize = plan.buffers.iter().sum::<usize>() - 2 * 1024;
    assert!(plan.scratch() < scratch, "kept rows are not scratch");
    // Several slots fit, each holding the bound of rows.
    assert!(step(2, 2, 5).is_ok());
}

#[test]
fn replans_hold_buffers() {
    let (first, next) = (step(1, 3, 3).unwrap(), step(1, 1, 4).unwrap());
    let mut held = Held::default();
    let mut made = 0;
    let mut alloc = |zone: u32, bytes: usize, _| {
        made += 1;
        Ok(Buffer::host(zone, bytes))
    };
    held.bind(&first, &mut alloc).unwrap();
    let named = |p: &Plan| -> Vec<(u32, Slot)> {
        let weights = p.weights.iter().map(|l| (l.weight, l.slot));
        weights.chain(p.kept.iter().copied()).collect()
    };
    // The same memory, wherever the buffer list puts it.
    let at = |held: &Held, s: Slot| held.get(s).backing().mapped().unwrap().as_ptr();
    let before: Vec<_> = named(&first).iter().map(|(_, s)| at(&held, *s)).collect();
    held.bind(&next, &mut alloc).unwrap();
    let after: Vec<_> = named(&next).iter().map(|(_, s)| at(&held, *s)).collect();
    assert_eq!(named(&first).len(), named(&next).len());
    let owner = |p: &Plan| -> Vec<u32> { named(p).iter().map(|(index, _)| *index).collect() };
    assert_eq!(owner(&first), owner(&next));
    assert_eq!(before, after, "weights and kept rows stay put");
    assert!(made < first.buffers.len() + next.buffers.len());
    // Binding the same plan again allocates nothing.
    let so_far = made;
    held.bind(&next, |_, _, _| unreachable!("every buffer is held"))
        .unwrap();
    assert_eq!(made, so_far);
}

/// One map launch writing `len` elements.
fn mapped(len: usize) -> Step {
    let write = Slot::floats(0, len);
    Step {
        rule: "map",
        ..base_step(KernelRef::new(gate()), Vec::new(), write)
    }
}

/// Round constants for a made-up chip.
fn chip() -> Fit {
    Fit {
        floor: 2e-6,
        spawn: 1e-10,
        step: 10e-9,
        curve: 30e-9,
        rate: 1e12,
        wait: 300e-9,
        near: 40e-9,
        cache: 4e6,
        cached: 250e9,
        read: 100e9,
        scan: 80e9,
        write: 90e9,
        ..Fit::default()
    }
}

#[test]
fn models_fill_gaps() {
    let (step, fit) = (mapped(64), chip());
    let seconds = |d: &Device| d.seconds(&*step.kernel, 64);
    let device = Device::guess(&host()).fitted(fit);
    let load = step.kernel.load(64).unwrap();
    let modelled = fit.pool("fitted").estimate(&load).seconds;
    assert_eq!(seconds(&device), modelled);
    assert!(
        seconds(&Device::guess(&host())) != modelled,
        "a bare guess differs"
    );
    let bound = device.bound(&*step.kernel, 64).unwrap();
    assert!(bound <= modelled && Device::guess(&host()).bound(&*step.kernel, 64).is_none());
    // A sample of the kernel outranks the model.
    let mut timed = device.clone();
    timed.fit([(&step, 5e-3)]);
    assert_eq!(seconds(&timed), 5e-3);
    // The stored fit brings the model back.
    let file = scratch("tessera-lower-fit-test.json");
    device.save(&file).unwrap();
    let loaded = Device::load(&file).unwrap();
    std::fs::remove_file(&file).unwrap();
    assert!(loaded == device && seconds(&loaded) == modelled);
}

#[test]
fn trees_cut_shared() {
    let g = ladder();
    let tree = Tree::new(&g, 0, &SIZES, &Pins::default(), tessera_lower::kept::DENSE).unwrap();
    let chains = |want: &[MapStage]| -> Vec<(T, Vec<T>)> {
        let all = (0..tree.len() as u32).map(T);
        let chain = |t: T| match tree.site(t)? {
            sites::Chain { stages, reads, .. } if stages == want => Some((t, reads)),
            _ => None,
        };
        all.filter_map(chain).collect()
    };
    // The activation has one reader, so it joins the multiply.
    let gates = chains(&[MapStage::Act(Act::Silu), MapStage::Mul, MapStage::Mul]);
    assert_eq!(gates.len(), 1);
    for (gate, reads) in &gates {
        let act = tree.node(*gate).args[0];
        assert!(!tree.root(act) && reads.len() == 3);
        assert_eq!(tree.covered(*gate, reads).len(), 3);
    }
    // An add joins its second argument past a shared first.
    let tail = [MapStage::Mul, MapStage::Act(Act::Silu), MapStage::Add];
    let tails = chains(&[&tail[..], &[MapStage::Add]].concat());
    assert_eq!(tails.len(), 1);
    assert_eq!(tree.covered(tails[0].0, &tails[0].1).len(), 4);
    // The sum of x and y has two readers.
    let sums = chains(&[MapStage::Add]);
    assert_eq!(sums.len(), 1);
    for (sum, reads) in &sums {
        assert!(tree.covered(*sum, reads).len() == 1);
    }
    let (out, shape) = &tree.outputs[0];
    assert!(tree.root(*out) && *shape == [2, 3, 16]);
}

#[test]
fn pins_match_paths() {
    use tessera_graph::PathSeg::{Field, Index};
    let path = |s: &str| -> Vec<tessera_graph::PathSeg> {
        let seg = |p: &str| p.parse().map_or(Field(p.into()), Index);
        s.split('.').map(seg).collect()
    };
    let pins = Pins::all(BF16_FORM)
        .pin("embed", F32_FORM)
        .pin("layers.*.ln*", F32_FORM)
        .pin("layers.1.*", BF16_FORM);
    let form = |p: &str| pins.form(&path(p)).name();
    assert_eq!(form("embed"), "f32");
    assert_eq!(form("layers.0.ln1"), "f32");
    assert_eq!(form("layers.0.q"), "bf16");
    assert_eq!(form("layers.1.ln1"), "bf16", "the last pin wins");
    assert_eq!(form("norm"), "bf16");
    assert_eq!(Pins::default().form(&path("layers.0.q")).name(), "f32");
    // Pins round trip through their names.
    let text = serde_json::to_string(&pins).unwrap();
    assert_eq!(serde_json::from_str::<Pins>(&text).unwrap(), pins);
}

#[test]
fn pinned_weights_narrow() {
    let g = ladder();
    let pinned = |pins| lower(&g, 0, &SIZES, &Device::guess(&host()).pinned(pins)).unwrap();
    let plan = pinned(Pins::all(BF16_FORM).pin("a", F32_FORM));
    for l in &plan.weights {
        let kept = l.weight == 0;
        assert_eq!(l.slot.form == F32_FORM, kept, "weight {}", l.weight);
    }
    // Maps read plain narrow weights directly without widening.
    assert_eq!(count(&plan, "widen"), 0);
    // Block forms still widen once before maps.
    let block = named("nvfp4").unwrap();
    assert_eq!(
        count(&pinned(Pins::all(block).pin("a", F32_FORM)), "widen"),
        1
    );
    assert_eq!(count(&pinned(Pins::all(block)), "widen"), 2);
    let wide = lower(&g, 0, &SIZES, &Device::guess(&host())).unwrap();
    assert_eq!(count(&wide, "widen"), 0);
}

#[test]
fn pins_narrow_activations() {
    // Legacy pins without activation fields deserialize with f32 defaults.
    let legacy: Pins = serde_json::from_str(r#"{"weights":"bf16","named":[]}"#).unwrap();
    assert_eq!(legacy, Pins::all(BF16_FORM));
    let full = Pins::all(BF16_FORM)
        .activations(BF16_FORM)
        .kept(FP8_FORM)
        .outputs(F32_FORM)
        .site(Site::Norm, F32_FORM);
    let recipe = Recipe {
        pins: full.clone(),
        compute: Compute::Bf16,
        ..Recipe::default()
    };
    let rtext = serde_json::to_string(&recipe).unwrap();
    assert_eq!(serde_json::from_str::<Recipe>(&rtext).unwrap(), recipe);

    // Narrow kept rows shrink kept buffers and scatter natively.
    let g = appended();
    let sizes = [(Seqs, 4), (Rows, 2), (Context, 4)];
    for form in [BF16_FORM, FP8_FORM] {
        let pins = Pins::default().kept(form);
        let plan = lower(&g, 0, &sizes, &Device::guess(&host()).pinned(pins)).unwrap();
        assert_eq!(count(&plan, "narrow"), 0);
        assert!(plan.kept.iter().all(|k| k.1.form == form));
        let active = form.bytes(4 * 4 * 16);
        let full = form.bytes(4 * 16 * 16).next_multiple_of(256);
        for (_, slot) in &plan.kept {
            assert_eq!(slot.bytes(), active);
            assert_eq!(plan.buffers[slot.buffer as usize], plan.kept.len() * full);
        }
    }
}

#[test]
fn plans_are_cached() {
    let g = ladder();
    let mut cache = tessera_lower::Cache::default();
    let device = Device::guess(&host());
    let first = cache.lower(&g, 0, &SIZES, &device).unwrap();
    let again = cache.lower(&g, 0, &SIZES, &device).unwrap();
    assert!(first == again && cache.hits == 1 && cache.len() == 1);
    // Other sizes, or a device that changed, lower afresh.
    cache
        .lower(&g, 0, &[(Seqs, 1), (Rows, 3)], &device)
        .unwrap();
    let favored = device.clone().favoring("map");
    assert!(favored.generation() != device.generation());
    // Two devices changed alike are still two devices.
    let twice = device.clone().favoring("map");
    assert!(twice.generation() != favored.generation() && twice == favored);
    let narrow = device.clone().pinned(Pins::all(BF16_FORM));
    let widened = cache.lower(&g, 0, &SIZES, &narrow).unwrap();
    assert!(widened != first && cache.hits == 1 && cache.len() == 3);
    let mut fitted = device.clone();
    fitted.fit([(&widened.steps[0], 1e-3)]);
    assert!(fitted.generation() != device.generation());
    // Another graph at the same sizes is another plan.
    let kept = appended();
    let sizes = [(Seqs, 1), (Rows, 2), (Context, 5)];
    let stepped = cache.lower(&kept, 0, &sizes, &device).unwrap();
    let forward = cache.lower(&g, 0, &sizes, &device).unwrap();
    assert!(stepped != forward && cache.len() == 5);
}

#[test]
fn trips_are_counted() {
    let trip = |k: &dyn Kernel| k.load(64).unwrap().trip;
    // One thread per element reads a new line each time.
    let map = trip(&Map::plain(vec![MapStage::Add, MapStage::Act(Act::Silu)]));
    assert_eq!(
        (map.loads, map.stores, map.special, map.fresh),
        (2.0, 1.0, 1.0, 1.0)
    );
}

#[test]
fn uncovered_is_named() {
    use tessera_graph::DimName::Vocab;
    let m = Model::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 4),
        Dim::fixed(Vocab, 64),
    ]);
    let [x] = m.entry(EntryKind::Forward, [floats([Seqs, Rows, Vocab])]);
    // Every rule refuses a lone center, so the act fails.
    let g = m.finish([(Role::Logits, &x.center().act(Act::Silu))]);
    let Err(Error::Unsupported(what)) = lower(&g, 0, &SIZES, &Device::guess(&host())) else {
        panic!("a lone center lowered");
    };
    let what = what.to_string();
    assert!(what.starts_with("Stage(Center)"), "{what}");
}

#[test]
fn unlinked_rules_fail() {
    let all = rules();
    assert!(tessera_lower::linked(&all).is_ok());
    let own: Vec<_> = all
        .into_iter()
        .filter(|r| r.module.starts_with("tessera_lower::"))
        .collect();
    let Err(Error::Unsupported(what)) = tessera_lower::linked(&own) else {
        panic!("the linked rules were all this crate's");
    };
    assert!(what.to_string().contains("use rules as _;"), "{what}");
}

#[derive(Weights)]
struct Three {
    #[shape(Hidden)]
    a: Vector,
    #[shape(Hidden)]
    b: Vector,
    #[shape(Hidden)]
    c: Vector,
}

#[test]
fn mixed_weights_pack() {
    let q4 = tessera_lower::form::named("q4_0").unwrap();
    let m = Model::new(vec![
        Dim::bounded(Seqs, 2),
        Dim::bounded(Rows, 4),
        Dim::fixed(Hidden, 32),
    ]);
    let w: Three = declare(&m);
    let [x] = m.entry(EntryKind::Forward, [floats([Seqs, Rows, Hidden])]);
    let out = x.mul_vector(&w.a).mul_vector(&w.b).mul_vector(&w.c);
    let g = m.finish([(Role::Logits, &out)]);
    let sizes = [(Seqs, 1), (Rows, 2)];
    let (weights, inputs) = filled(&g, &sizes, 9);
    let forms = [F32_FORM, BF16_FORM, q4];
    let kept: Vec<Tensor> = weights
        .iter()
        .zip(forms)
        .map(|(t, f)| Tensor::f32(t.shape.clone(), f.roundtrip(t.floats().unwrap())))
        .collect();
    let want = run(&g, &kept, 0, &inputs).unwrap();
    let pins = Pins::all(F32_FORM).pin("b", BF16_FORM).pin("c", q4);
    let plan = lower(&g, 0, &sizes, &Device::guess(&host()).pinned(pins)).unwrap();
    let buf = plan.weights[0].slot.buffer;
    assert!(plan.weights.iter().all(|l| l.slot.buffer == buf));
    let offsets: Vec<usize> = plan.weights.iter().map(|l| l.slot.offset).collect();
    assert_eq!(offsets, [0, 256, 512]);
    let got = ran(plan, &weights, &inputs);
    let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
    assert!(off < 1e-4, "off by {off:e}");
}

#[test]
fn subset_weights_stay() {
    // Weights `(weight, offset)` in one zone-0 arena of `bytes`.
    let plan = |bytes, weights: &[(u32, usize)]| Plan {
        buffers: vec![bytes],
        zones: vec![0],
        weights: (weights.iter())
            .map(|&(w, offset)| {
                loaded(
                    w,
                    Slot {
                        offset,
                        ..Slot::floats(0, 4)
                    },
                )
            })
            .collect(),
        ..Plan::default()
    };
    let full = plan(768, &[(0, 0), (1, 256), (2, 512)]);
    let tail = plan(512, &[(0, 0), (1, 256)]);
    let middle = plan(512, &[(0, 0), (2, 256)]);
    let stored =
        |held: &Held, p: &Plan, i: usize| held.view(p.weights[i].slot).bytes().unwrap().to_vec();
    let mut held = Held::default();
    let allocs = std::cell::Cell::new(0usize);
    let mut alloc = |z, n, _| {
        allocs.set(allocs.get() + 1);
        Ok(Buffer::host(z, n))
    };
    held.bind(&full, &mut alloc).unwrap();
    for (i, l) in full.weights.iter().enumerate() {
        let bytes = [(i as u8 + 1); 16];
        held.upload(l.slot, &bytes).unwrap();
    }
    // Trailing subset reuses the same weight arena with zero allocs.
    held.bind(&tail, &mut alloc).unwrap();
    assert_eq!(allocs.get(), 1);
    assert_eq!(stored(&held, &tail, 1), [2; 16]);
    // Shifted subset copies preserved weight bytes.
    held.bind(&middle, &mut alloc).unwrap();
    assert_eq!(allocs.get(), 2);
    assert_eq!(stored(&held, &middle, 1), [3; 16]);
    // Switching back to full reuses the original arena intact.
    held.bind(&full, &mut alloc).unwrap();
    assert_eq!(allocs.get(), 2);
    assert_eq!(stored(&held, &full, 1), [2; 16]);
    assert_eq!(stored(&held, &full, 2), [3; 16]);
}

#[test]
fn arenas_pack_zones() {
    use tessera_lower::{Op, Selected, Val};
    let val = test_val;
    let op = |reads, write, zone| Op {
        rule: "map",
        zone,
        ..base_op(KernelRef::new(Map::plain(Vec::new())), reads, write)
    };
    let q4 = tessera_lower::form::named("q4_0").unwrap();
    let values = vec![
        val(32, Home::Weight(2), 0, q4),
        val(16, Home::Weight(0), 0, F32_FORM),
        val(16, Home::Weight(1), 0, BF16_FORM),
        val(64, kept(1, 256, 16, 16), 0, F32_FORM),
        val(64, kept(0, 256, 16, 16), 0, F32_FORM),
        val(64, Home::Input(0), 0, F32_FORM),
        // Two adjacent temps coalesce for a wider temp.
        val(64, Home::Temp, 0, F32_FORM),
        val(64, Home::Temp, 0, F32_FORM),
        val(64, Home::Temp, 0, F32_FORM),
        val(128, Home::Temp, 0, F32_FORM),
        // Second zone weight and scratch.
        val(16, Home::Weight(3), 1, F32_FORM),
        val(64, Home::Temp, 1, F32_FORM),
    ];
    let ops = vec![
        op(vec![Val(5), Val(1)], Val(6), 0),
        op(vec![Val(5), Val(2)], Val(7), 0),
        op(vec![Val(6), Val(7)], Val(8), 0),
        op(vec![Val(8)], Val(9), 0),
        op(vec![Val(10)], Val(11), 1),
    ];
    let picked = Selected {
        values,
        ops,
        inputs: vec![Val(5)],
        outputs: vec![(Val(9), vec![128]), (Val(11), vec![64])],
        table: 16,
        ..Selected::default()
    };
    let plan = assign(&picked, &[0, 1, 2, 3, 4]);
    let z0 = plan.zones.iter().filter(|&&z| z == 0).count();
    let z1 = plan.zones.iter().filter(|&&z| z == 1).count();
    assert!(z0 <= 5 && z1 <= 2, "zones: {z0}, {z1}");
    let w0: Vec<_> = plan
        .weights
        .iter()
        .filter(|l| plan.zone(l.slot.buffer) == 0)
        .collect();
    let placed: Vec<_> = w0.iter().map(|l| (l.weight, l.slot.offset)).collect();
    assert_eq!(placed, [(0, 0), (1, 256), (2, 512)]);
    assert!(w0.iter().all(|l| l.slot.buffer == w0[0].slot.buffer));
    let kept: Vec<_> = plan.kept.iter().map(|(i, s)| (*i, s.offset)).collect();
    assert_eq!(kept, [(0, 0), (1, 1024)]);
    assert_eq!(plan.kept[0].1.buffer, plan.kept[1].1.buffer);
    for step in &plan.steps {
        assert_eq!(step.write.offset % 256, 0);
        assert!(step.reads.iter().all(|r| r.offset % 256 == 0));
    }
    let s0 = plan.buffers[plan.inputs[0].buffer as usize];
    assert_eq!((s0, plan.outputs[0].slot.offset), (256, 0));
}

#[test]
fn router_pinned_adds() {
    // A pinned router form also holds the adds inside MoE.
    let m = Model::new(vec![Dim::bounded(Rows, 4), Dim::fixed(Hidden, 16)]);
    let port = || floats([Rows, Hidden]);
    let [x, y] = m.entry(EntryKind::Forward, [port(), port()]);
    let [z] = m.composite(Composite::Moe, || [x.add(&y).act(Act::Silu)]);
    let g = m.finish([(Role::Logits, &z)]);
    let pins = (Pins::all(BF16_FORM).activations(BF16_FORM)).site(Site::Router, F32_FORM);
    let dev = Device::guess(&host()).pinned(pins);
    let parts = dev.division();
    let tree = Tree::upto(
        &g,
        0,
        Wants::ALL,
        &[(Rows, 4)],
        &[],
        &dev.pins,
        dev.kept,
        &parts,
        0,
    );
    let tree = tree.unwrap();
    let add = (0..tree.len() as u32)
        .map(T)
        .find(|&t| tree.node(t).term == Term::Stage(Stage::Add));
    assert_eq!(tree.node(add.unwrap()).form, F32_FORM);
}

#[test]
fn comm_overlaps_compute() {
    use tessera_lower::{Selected, Val};

    let val = |home| value(16, home);
    let op = base_op;
    let map = || KernelRef::new(Map::plain(Vec::new()));
    let ar = || all_reduce(16);
    use Home::{Input, Temp};
    let kv = kept(0, 16, 1, 0);
    let values = [Input(0), Temp, Temp, Temp, Input(1), Temp, Temp, Temp, kv].map(val);
    let selected = Selected {
        values: values.to_vec(),
        ops: vec![
            op(map(), vec![Val(0)], Val(8)),
            op(map(), vec![Val(0), Val(8)], Val(1)),
            op(ar(), vec![Val(1)], Val(2)),
            op(map(), vec![Val(2)], Val(3)),
            op(map(), vec![Val(4)], Val(8)),
            op(map(), vec![Val(4), Val(8)], Val(5)),
            op(ar(), vec![Val(5)], Val(6)),
            op(map(), vec![Val(6)], Val(7)),
        ],
        inputs: vec![Val(0), Val(4)],
        outputs: vec![(Val(3), vec![16]), (Val(7), vec![16])],
        ranks: 2,
        ..Selected::default()
    };
    let order = schedule(&selected);
    let pos = |id| order.iter().position(|&x| x == id).unwrap();
    // Causal KV order: Append(A) -> Attend(A) -> Append(B) -> Attend(B).
    assert!(pos(0) < pos(1) && pos(1) < pos(4) && pos(4) < pos(5));
    // Ping-pong overlap: AR(A) || Attn(B), AR(B) || Tail(A).
    assert!(pos(2) < pos(5) && pos(5) < pos(3) && pos(6) < pos(3) && pos(3) < pos(7));
    // Comm input slot must stay live past concurrent compute.
    let plan = assign(&selected, &order);
    let (ar_a, comp_b) = (&plan.steps[pos(2)], &plan.steps[pos(5)]);
    assert_eq!((ar_a.lane, comp_b.lane), (1, 0));
    let (a_in, b_out) = (ar_a.reads[0], comp_b.write);
    let disjoint = a_in.buffer != b_out.buffer
        || a_in.offset >= b_out.offset + b_out.bytes()
        || b_out.offset >= a_in.offset + a_in.bytes();
    assert!(disjoint);
    // Repeated comm layers must free inputs at join.
    let (mut vals, mut ops) = (vec![val(Input(0))], Vec::new());
    for k in 0..8u32 {
        vals.extend([val(Temp), val(Temp)]);
        ops.push(op(map(), vec![Val(2 * k)], Val(2 * k + 1)));
        ops.push(op(ar(), vec![Val(2 * k + 1)], Val(2 * k + 2)));
    }
    vals.push(val(Temp));
    ops.push(op(map(), vec![Val(16)], Val(17)));
    let chain = Selected {
        values: vals,
        ops,
        inputs: vec![Val(0)],
        outputs: vec![(Val(17), vec![16])],
        ..selected
    };
    let cp = assign(&chain, &schedule(&chain));
    let b0 = cp.steps[0].write.buffer as usize;
    assert!(cp.steps.iter().all(|s| s.lane == 0) && cp.buffers[b0] <= 1024);
}

/// One slot of kept rows, 16 deep and `width` wide.
fn kept(index: u32, room: usize, width: u32, page_rows: u32) -> Home {
    let info = tessera_lower::KeptInfo {
        slots: 1,
        context: 16,
        width,
        page_rows,
        interleaved: false,
        sparse: false,
        replicated: false,
    };
    Home::Kept { index, room, info }
}

fn test_val(len: usize, home: Home, zone: u32, form: &'static dyn Load) -> Value {
    Value {
        zone,
        form,
        ..value(len, home)
    }
}

#[test]
fn reuse_split_weights() {
    let wt = |(w, b, o)| {
        let mut s = Slot::floats(b, 128);
        s.offset = o;
        loaded(w, s)
    };
    let mk = |buffers, ws: &[_]| Plan {
        buffers,
        zones: vec![0, 0],
        weights: ws.iter().copied().map(wt).collect(),
        ..Plan::default()
    };
    let ws = [(0, 0, 0), (1, 0, 512), (2, 1, 0), (3, 1, 512)];
    let a = mk(vec![1024, 1024], &ws);
    let b = mk(vec![1024, 512], &[(0, 0, 0), (2, 0, 512), (3, 1, 0)]);
    let (mut h, mut r) = (Held::default(), Vec::new());
    let alloc = |z, b, _| Ok(Buffer::new(z, tessera_mem::Host::new(b)));
    h.bind_sized(&a, |_, _| None, &mut r, alloc).unwrap();
    let reused = h.reuse_weights(&b, |_, _| None);
    h.bind_sized(&reused, |_, _| None, &mut r, alloc).unwrap();
    assert!(h.total() == 2048 && r.is_empty());
}

#[test]
fn router_side_lane_guards() {
    use tessera_lower::{ByBackend, Launch, Op, Selected, Val, assign_side};

    #[derive(Clone, Copy, Debug)]
    struct SideStub {
        name: &'static str,
        side_route: bool,
    }
    impl Kernel for SideStub {
        fn name(&self) -> &'static str {
            self.name
        }
        fn source(&self) -> Source {
            Source::Fixed {
                entry: self.name,
                text: ByBackend::default(),
            }
        }
        fn launches(&self, _: &Step) -> Vec<Launch> {
            Vec::new()
        }
        fn side_route(&self) -> bool {
            self.side_route
        }
    }

    let op = |name, side_route, r: &[u32], w, also: &[u32]| Op {
        also: also.iter().map(|&i| Val(i)).collect(),
        ..base_op(
            KernelRef::new(SideStub { name, side_route }),
            r.iter().map(|&i| Val(i)).collect(),
            Val(w),
        )
    };
    let sel = |n, ops, out: &[u32]| Selected {
        values: [
            vec![value(16, Home::Input(0))],
            vec![value(16, Home::Temp); n],
        ]
        .concat(),
        ops,
        inputs: vec![Val(0)],
        outputs: out.iter().map(|&o| (Val(o), vec![16])).collect(),
        ..Selected::default()
    };
    let lanes = |s: &Selected, order: &[usize]| -> Vec<u8> {
        assign_side(s, order, true)
            .steps
            .iter()
            .map(|st| st.lane)
            .collect()
    };

    // Non-side "cuda_moe_route" stays on lane 0.
    let plain = sel(
        9,
        vec![
            op("norm", false, &[0], 1, &[2]),
            op("router", false, &[2], 3, &[]),
            op("cuda_moe_route", false, &[3], 4, &[5]),
            op("shared", false, &[1], 6, &[]),
            op("align", false, &[5], 7, &[]),
            op("moe", false, &[1, 7, 4], 8, &[]),
            op("add", false, &[6, 8], 9, &[]),
        ],
        &[9],
    );
    assert_eq!(lanes(&plain, &[0, 1, 2, 3, 4, 5, 6]), [0; 7]);

    // COMM_LANE producer keeps route on lane 0.
    let comm = sel(
        5,
        vec![
            base_op(all_reduce(16), vec![Val(0)], Val(1)),
            op("sh1", false, &[0], 2, &[]),
            op("route", true, &[1], 3, &[]),
            op("sh2", false, &[0], 4, &[]),
            op("join", false, &[3], 5, &[]),
        ],
        &[2, 4, 5],
    );
    assert_eq!(lanes(&comm, &[0, 1, 2, 3, 4]), [1, 0, 0, 0, 0]);

    // Two pairs: sequential, with lane-0 work, and interleaved.
    let two = sel(
        7,
        [
            ("r1", false, 0, 1),
            ("rt1", true, 1, 2),
            ("r2", false, 0, 3),
            ("rt2", true, 3, 4),
            ("j1", false, 2, 5),
            ("j2", false, 4, 6),
            ("sh", false, 0, 7),
        ]
        .map(|(n, sr, r, w)| op(n, sr, &[r], w, &[]))
        .to_vec(),
        &[5, 6],
    );
    assert_eq!(lanes(&two, &[0, 1, 2, 3, 4, 5]), [3, 3, 0, 0, 0, 0]);
    assert_eq!(lanes(&two, &[0, 1, 2, 3, 6, 4, 5]), [3, 3, 3, 3, 0, 0, 0]);
    assert_eq!(lanes(&two, &[0, 2, 1, 3, 4, 5]), [3, 0, 3, 0, 0, 0]);
}
