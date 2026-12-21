//! Rules that cover a whole traced region.

use std::sync::Arc;
use tessera_graph::DimName::{self, Context, Hidden, Rows, Seqs};
use tessera_graph::{Act, Composite, Dim, Graph, NodeId};
use tessera_lower::form::{Load, Weight};
use tessera_lower::kernels::Map;
use tessera_lower::{Device, Draft, Kernel, Plan, Propose, Read, Rule, T, Tree, lower, sites};
use tessera_run::testing::{host, loaded};
use tessera_run::{Error, Run, open};

use tessera_testkit::graphs::{self, floats};
use tessera_trace::{EntryKind, Model, Role};

/// A launch whose cost its rule sets.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "block",
    sizes = [],
    source = Map::plain(Vec::new()).source(),
    launches = Vec::new(),
    work = self.len,
    guess = self.guess,
)]
struct Block {
    len: usize,
    guess: f64,
}

/// Two launches over a region: the first feeds the second.
struct Whole(f64);

impl Propose for Whole {
    fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        let r: sites::Region = tree.site(at)?;
        let (len, guess) = (r.len, self.0);
        let first = Draft::new(Block { len, guess }, r.reads(), len);
        let reads = [Read::Draft(0)].into_iter().chain(r.reads());
        Some(vec![first, Draft::new(Block { len, guess }, reads, len)])
    }

    fn regions(&self) -> bool {
        true
    }
}

const SIZES: [(DimName, u64); 1] = [(Rows, 3)];
const STEP: [(DimName, u64); 3] = [(Seqs, 1), (Rows, 2), (Context, 5)];
const BOUNDED: [Dim; 3] = [
    Dim::bounded(Seqs, 4),
    Dim::bounded(Rows, 16),
    Dim::bounded(Context, 16),
];

/// A region reads `a = x + y` twice. Then an add.
fn graph() -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 8), Dim::fixed(Hidden, 16)]);
    let port = || floats([Rows, Hidden]);
    let [x, y] = m.entry(EntryKind::Forward, [port(), port()]);
    let [inner] = m.composite(Composite::Mlp, || {
        let a = x.add(&y);
        [a.act(Act::Silu).mul(&a)]
    });
    m.finish([(Role::Logits, &inner.add(&x))])
}

fn plan(g: &Graph, sizes: &[(DimName, u64)], guess: f64) -> Plan {
    let rule = Rule::made("whole", module_path!(), Whole(guess));
    lower(g, 0, sizes, &Device::guess(&host()).adding(rule)).unwrap()
}

fn rules(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.rule).collect()
}

#[test]
fn region_rules_cover() {
    let g = graph();
    let region = &g.regions[0];
    let within = |n: &NodeId| region.start <= *n && *n < region.end;
    let cheap = plan(&g, &SIZES, 1e-15);
    assert_eq!(rules(&cheap), ["whole", "whole", "map"]);
    // The second launch reads the first. No other enters.
    assert_eq!(cheap.steps[1].reads[0], cheap.steps[0].write);
    assert!(cheap.steps[2].covers.iter().all(|n| !within(n)));
    let dear = plan(&g, &SIZES, 1.0);
    assert!(dear.steps.iter().all(|s| s.rule != "whole"));
}

#[test]
fn regions_write_kept() {
    let plan = plan(&graphs::appended(&BOUNDED, 16), &STEP, 1e-15);
    // The region writes K and V. No append runs.
    assert_eq!(rules(&plan), ["whole", "whole"]);
    assert_eq!(plan.kept.len(), 2);
    for (_, slot) in &plan.kept {
        assert!(plan.steps[0].reads.contains(slot));
    }
}

struct MemFile(Vec<u8>);

/// `bytes` as a filed weight of `form`.
fn filed(form: &'static dyn Load, bytes: &[u8]) -> Weight {
    Weight::Filed(form, Arc::new(MemFile(bytes.to_vec())))
}

/// Whether `r` is a size error on weight 0.
fn sized<T>(r: Result<T, Error>) -> bool {
    matches!(r, Err(Error::WeightSize { weight: 0, .. }))
}

/// Packed and filed loads of `bad` both fail on size.
fn rejects(runner: &mut Box<dyn Run>, form: &'static dyn Load, bad: &[u8]) {
    assert!(sized(
        runner.load_weight(0, &Weight::Packed(form, bad.to_vec()))
    ));
    assert!(sized(runner.load_weight(0, &filed(form, bad))));
}

impl tessera_lower::form::Filed for MemFile {
    fn bytes(&self) -> usize {
        self.0.len()
    }

    fn read(&self, into: &mut [u8], _: tessera_engine_settings::Reads) -> std::io::Result<()> {
        into.copy_from_slice(&self.0);
        Ok(())
    }
}

fn mix_plan(
    form: &'static dyn Load,
    shape: [usize; 3],
    slots: usize,
    share: Option<tessera_lower::Share>,
) -> Plan {
    let elems = shape[0] * shape[1] * shape[2];
    let bytes = form.bytes(elems);
    let packed = [shape[0] as u32, shape[1] as u32, shape[2] as u32, 0];
    let weights = (0..slots)
        .map(|i| {
            let (offset, len, dims, shape) = (i * bytes, elems, 3, packed);
            let slot = tessera_lower::Slot {
                buffer: 0,
                offset,
                len,
                form,
                dims,
                shape,
            };
            tessera_lower::Loaded {
                share,
                ..loaded(0, slot)
            }
        })
        .collect();
    Plan {
        id: Plan::fresh(),
        buffers: vec![bytes * slots],
        zones: vec![0],
        weights,
        ..Plan::default()
    }
}

#[test]
fn mixed_trellis_shards() {
    use tessera_lower::Share;
    use tessera_lower::form::{F32_FORM, named};
    use tessera_mem::trellis::alloc_mixed;

    let form = named("trellis_mix_pmcgx").expect("mixed form");
    let share = Share {
        axis: 0,
        first: 2,
        count: 2,
        whole: 4,
        inner: 128 * 128,
        outer_axis: None,
    };
    let (mut whole, offsets) = alloc_mixed(128, 128, 1, &[3, 2, 4, 2]);
    for (m, &off) in offsets.iter().enumerate() {
        whole[off..off + 32].fill(0x11 * (m as u8 + 1));
    }
    let expect = form
        .share(&whole, [1, 4, 128 * 128], [2, 2])
        .expect("direct slice");
    assert_eq!(share.of(form, &whole).as_deref(), Some(expect.as_slice()));

    // Valid 4x128x128 set shards through packed and filed loads.
    let plan = mix_plan(form, [2, 128, 128], 1, Some(share));
    let s0 = plan.weights[0].slot;
    let mut runner = open(plan, &host()).unwrap();
    runner
        .load_weight(0, &Weight::Packed(form, whole.clone()))
        .unwrap();
    let loaded = runner.held().bytes(s0).unwrap();
    assert_eq!(&loaded[..expect.len()], expect.as_slice());

    // Pre-cut rank-local mixed buffer also loads directly.
    runner
        .load_weight(0, &Weight::Packed(form, expect.clone()))
        .unwrap();
    runner.load_weight(0, &filed(form, &whole)).unwrap();
    let prev = runner.held().bytes(s0).unwrap();
    assert_eq!(&prev[..expect.len()], expect.as_slice());

    // Invalid and wrong-shape mixed sets return WeightSize.
    let mut trunc_whole = whole.clone();
    trunc_whole.truncate(whole.len() - 64);
    let (wrong_whole, _) = alloc_mixed(128, 256, 1, &[3, 2]);
    let (wrong_local, _) = alloc_mixed(128, 256, 1, &[3]);
    for bad in [&trunc_whole, &wrong_whole, &wrong_local] {
        rejects(&mut runner, form, bad);
        assert_eq!(runner.held().bytes(s0).unwrap(), prev);
    }

    // Widening sharded path rejects invalid input before unpack_all.
    let wide = mix_plan(F32_FORM, [2, 128, 128], 1, Some(share));
    let mut r_wide = open(wide, &host()).unwrap();
    assert!(sized(
        r_wide.load_weight(0, &Weight::Packed(form, trunc_whole))
    ));
}
