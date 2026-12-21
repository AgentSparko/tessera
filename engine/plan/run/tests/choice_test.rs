//! How selection picks among rules: cost, favor and limits.

use tessera_graph::DimName::{self, Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, Graph, NodeId, Numerics, Op, Stage, TensorType};
use tessera_lower::form::named;
use tessera_lower::kernels::Map;
use tessera_lower::{
    Device, Draft, Kernel, Launch, Limits, Needs, Plan, Platform, Propose, Rule, Shape, Step, T,
    Tree, explain, lower, select,
};
use tessera_lower::{Pins, Term, sites};
use tessera_run::testing::{host, step};
use tessera_testkit::graphs::{floats, push_node};
use tessera_trace::{EntryKind, Linear, Model, Port, Role, Vector, Weights, declare, each};

/// A map stand-in kernel with its own cost and rule.
macro_rules! stand_in {
    ($ty:ident, $rule:ident = $name:literal, $guess:tt $(, $($extra:tt)*)?) => {
        #[derive(Clone, Copy, Debug, Kernel)]
        #[launch(
            name = $name,
            sizes = [],
            source = Map::plain(Vec::new()).source(),
            launches = Vec::new(),
            work = self.len,
            guess = $guess,
            $($($extra)*)?
        )]
        struct $ty {
            len: usize,
        }

        fn $rule(tree: &Tree, at: T) -> Option<Vec<Draft>> {
            let sites::Chain { reads, len, .. } = tree.site(at)?;
            Some(vec![Draft::new($ty { len }, reads, len)])
        }

        tessera_lower::rule!($name, $rule);
    };
}

stand_in!(Cheap, cheap = "cheap", 1e-9);
stand_in!(Dear, dear = "dear", 1e-8);
// The cheapest, but only for 32 lanes.
stand_in!(Lanes, lanes = "lanes", 1e-12, needs = Needs::lanes(32));

/// A map stand-in whose cost its rule sets.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "priced",
    sizes = [],
    source = Map::plain(Vec::new()).source(),
    launches = Vec::new(),
    work = self.len,
    guess = self.guess,
)]
struct Priced {
    len: usize,
    guess: f64,
}

/// The cheapest, with a grid that grows with its length.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "tall",
    sizes = [],
    source = Map::plain(Vec::new()).source(),
    launches = tall_grid,
    work = self.len,
    guess = 1e-12,
)]
struct Tall {
    len: usize,
}

fn tall_grid(k: &Tall, step: &Step) -> Vec<Launch> {
    let (across, down) = (1, k.len * 400);
    let shape = Shape::Grid {
        across,
        down,
        threads: 256,
    };
    vec![Launch::plain(step, &[], shape)]
}

/// A fast rule for `Tall`.
struct Towers;

impl Propose for Towers {
    fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        let sites::Chain { reads, len, .. } = tree.site(at)?;
        Some(vec![Draft::new(Tall { len }, reads, len)])
    }

    fn fast(&self) -> bool {
        true
    }
}

/// A rule made at run time, its price as data.
struct Price(f64);

impl Propose for Price {
    fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        let sites::Chain { reads, len, .. } = tree.site(at)?;
        let guess = self.0;
        Some(vec![Draft::new(Priced { len, guess }, reads, len)])
    }
}

const SIZES: [(DimName, u64); 2] = [(Seqs, 2), (Rows, 3)];

/// One chain over rows.
fn chain() -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 8),
        Dim::fixed(Hidden, 16),
    ]);
    let port = || floats([Seqs, Rows, Hidden]);
    let [x, y] = m.entry(EntryKind::Forward, [port(), port()]);
    m.finish([(Role::Logits, &x.add(&y).act(Act::Silu))])
}

fn plan(device: &Device) -> Plan {
    lower(&chain(), 0, &SIZES, device).unwrap()
}

fn names(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

/// A device where only `cheap` and `dear` apply.
fn pair() -> Device {
    Device::guess(&host()).without("map").without("lanes")
}

#[test]
fn cost_picks_rule() {
    let picked = select(&chain(), 0, &SIZES, &pair()).unwrap();
    assert!(picked.contested.contains("cheap") && picked.contested.contains("dear"));
    assert_eq!(names(&plan(&pair())), ["cheap"]);
    // Samples outrank the guesses.
    let (slow, quick) = (plan(&pair()), plan(&pair().favoring("dear")));
    let mut measured = pair();
    measured.fit([(&slow.steps[0], 1e-3), (&quick.steps[0], 1e-6)]);
    let fitted = plan(&measured);
    assert_eq!(names(&fitted), ["dear"]);
    assert!(measured.cost(&fitted).seconds < measured.cost(&slow).seconds);
    // A favored rule wins whatever it costs.
    assert_eq!(names(&plan(&measured.favoring("cheap"))), ["cheap"]);
}

#[test]
fn limits_bar_kernels() {
    let device = Device::guess(&host()).without("map");
    assert_eq!(names(&plan(&device)), ["lanes"]);
    // A 64-lane device runs none of the 32-lane kernels.
    let wide = Limits {
        lanes: 64,
        ..Limits::assumed()
    };
    let wide = device.on(Platform::assumed(wide));
    assert_eq!(names(&plan(&wide)), ["cheap"]);
    // A grid taller than the platform allows bars `tall`.
    let cuda = Platform {
        backend: "cuda".into(),
        ..Platform::host(Limits::assumed())
    };
    let device = Device::default().without("map").without("lanes").on(cuda);
    let device = device.adding(Rule::made("tall", module_path!(), Towers));
    assert_eq!(names(&plan(&device)), ["tall"]);
    // 512 elements need a grid 204800 high.
    let big = [(Seqs, 4), (Rows, 8)];
    assert_eq!(
        names(&lower(&chain(), 0, &big, &device).unwrap()),
        ["cheap"]
    );
    let report = explain(&chain(), 0, &big, &device).unwrap().format(10);
    assert!(
        report.contains("grid height 204800 exceeds 65535"),
        "{report}"
    );
}

#[test]
fn made_rules_compete() {
    let made = |guess| Rule::made("priced", module_path!(), Price(guess));
    assert_eq!(names(&plan(&pair().adding(made(1e-12)))), ["priced"]);
    assert_eq!(names(&plan(&pair().adding(made(1e-6)))), ["cheap"]);
    let recipe = tessera_lower::Recipe {
        rules: vec![made(1e-6)],
        favor: Some("priced".into()),
        require_favored: true,
        ..Default::default()
    };
    assert_eq!(names(&plan(&pair().with(&recipe))), ["priced"]);
    // Requiring an unused favored rule fails lowering.
    let missing = pair().favoring("unused_rule").requiring_favored(true);
    let err = lower(&chain(), 0, &SIZES, &missing).unwrap_err();
    assert!(matches!(err, tessera_lower::Error::FavoredUnused(r) if r == "unused_rule"));
}

/// Matches one stage alone: priced if `.1`, else dear.
struct Alone(Stage, bool);

impl Propose for Alone {
    fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
        if tree.node(at).term != Term::Stage(self.0.clone()) {
            return None;
        }
        let len = tree.elements(at);
        let reads = tree.node(at).args.clone();
        Some(vec![match self.1 {
            true => Draft::new(Priced { len, guess: 1e-6 }, reads, len),
            false => Draft::new(Dear { len }, reads, len),
        }])
    }
}

#[test]
fn swallowed_fallback_works() {
    let inner = Rule::made("inner", module_path!(), Alone(Stage::Add, true));
    let only_fused = pair().adding(inner).favoring("inner");
    assert_eq!(names(&plan(&only_fused)), ["cheap"]);

    // When a non-swallowing cover exists, the favored rule still wins.
    let outer = Rule::made("outer", module_path!(), Alone(Stage::Act(Act::Silu), false));
    let split = pair().adding(inner).adding(outer).favoring("inner");
    assert_eq!(names(&plan(&split)), ["priced", "dear"]);
}

/// A kernel tagged by entry, with one shared Debug text.
struct TagKernel(&'static str, bool);

impl std::fmt::Debug for TagKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("tag_kernel")
    }
}

impl Kernel for TagKernel {
    fn name(&self) -> &'static str {
        "fast_mm"
    }
    fn sizes(&self) -> Vec<usize> {
        vec![8, 640]
    }
    fn source(&self) -> tessera_lower::Source {
        if !self.1 {
            let text = tessera_lower::ByBackend::from_fn(|_| "");
            return tessera_lower::Source::Fixed {
                text,
                entry: self.0,
            };
        }
        let tessera_lower::Source::Made(mut body) = Map::plain(Vec::new()).source() else {
            unreachable!();
        };
        body.entry = self.0.into();
        tessera_lower::Source::Made(body)
    }
    fn launches(&self, _: &Step) -> Vec<Launch> {
        Vec::new()
    }
}

/// A step of `TagKernel(entry, made)` under `rule` at `site`.
fn tagged(entry: &'static str, made: bool, rule: &'static str, site: &str) -> Step {
    use tessera_lower::{KernelRef, Slot};
    let kernel = KernelRef::new(TagKernel(entry, made));
    Step {
        rule,
        site: Some(site.into()),
        ..step(kernel, Vec::new(), Slot::floats(0, 8))
    }
}

#[test]
fn key_and_ranks_attrs() {
    use tessera_gpukit::device::KernelAttrs;
    use tessera_run::{Profile, Ranks, Spent};
    let mk = |entry, rule, site| tagged(entry, false, rule, site);
    let k0 = Profile::key(&mk("mm_r8", "fast", "matmul [8]"));
    let k1 = Profile::key(&mk("mm_r16", "fast", "matmul [8]"));
    let k2 = Profile::key(&mk("mm_r8", "alt", "matmul [8]"));
    let k3 = Profile::key(&mk("mm_r8", "fast", "matmul [16]"));
    assert_eq!(k0.split(' ').next(), Some("fast_mm"));
    assert!(k0 != k1 && k0 != k2 && k0 != k3);
    assert!(k0.contains("mm_r8 | fast | matmul [8]"), "{k0}");
    let mut r0 = Profile::default();
    let mut r1 = Profile::default();
    let spill = KernelAttrs {
        regs: 96,
        local_bytes: 32,
        shared_bytes: 4096,
        ctas_per_sm: 3,
    };
    let s = |sec, attrs| Spent {
        seconds: sec,
        count: 4,
        work: 4e8,
        bytes: 8e8,
        attrs,
    };
    r0.spent.insert(k0.clone(), s(0.2, None));
    r1.spent.insert(k0.clone(), s(0.2, Some(spill)));
    let text = Ranks {
        launches: 2,
        profiles: vec![Some(r0), Some(r1)],
    }
    .to_string();
    assert!(
        text.contains("count    us each      G/s     GB/s regs   smem   lmem cta"),
        "{text}"
    );
    assert!(
        text.contains("2.0    50000.0      2.0      4.0   96     4K    32B   3"),
        "{text}"
    );
    assert!(text.contains(&format!("  {k0}  SPILL")), "{text}");
}

#[derive(Weights)]
struct Mm {
    #[shape(Hidden, Hidden)]
    w: Linear,
}

#[test]
fn sites_separate_layers() {
    use tessera_graph::{Composite, DimName::Layers};
    use tessera_lower::kernel_identity;
    use tessera_run::Profile;

    struct MmRule;
    impl Propose for MmRule {
        fn at(&self, tree: &Tree, at: T) -> Option<Vec<Draft>> {
            let n = tree.node(at);
            matches!(n.term, Term::Op(Op::Matmul)).then(|| {
                vec![Draft::new(
                    TagKernel("mm_entry", false),
                    n.args.clone(),
                    tree.elements(at),
                )]
            })
        }
    }

    let m = Model::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(Hidden, 16),
        Dim::fixed(Layers, 2),
    ]);
    let layers: Vec<Mm> = each(&m, "layers", Layers, |_| Vec::new());
    let [mut x] = m.entry(EntryKind::Step, [floats([Rows, Hidden])]);
    for l in &layers {
        [x] = m.composite(Composite::Layer, || [x.matmul(&l.w)]);
    }
    let g = m.finish([(Role::Logits, &x)]);
    let ids = (0..g.nodes.len() as u32).map(NodeId);
    let mut mms = ids.filter(|n| matches!(g.nodes[n.0 as usize].op, Op::Matmul));
    let (mm0, mm1) = (mms.next().unwrap(), mms.next().unwrap());
    let rule = Rule::made("mm_rule", module_path!(), MmRule);
    let plan = lower(&g, 0, &[(Rows, 1)], &Device::default().adding(rule)).unwrap();
    let s0 = plan.steps.iter().find(|s| s.covers.contains(&mm0)).unwrap();
    let s1 = plan.steps.iter().find(|s| s.covers.contains(&mm1)).unwrap();
    assert_eq!(s0.kernel.name(), s1.kernel.name());
    assert_eq!(s0.kernel.sizes(), s1.kernel.sizes());
    assert_eq!(s0.rule, s1.rule);
    assert_eq!(kernel_identity(&*s0.kernel), kernel_identity(&*s1.kernel));
    let site0 = s0.site.as_deref().unwrap();
    let site1 = s1.site.as_deref().unwrap();
    assert!(site0.contains("layer.0"), "{site0}");
    assert!(site1.contains("layer.1"), "{site1}");
    assert_ne!(Profile::key(s0), Profile::key(s1));

    // Identical-Debug Source::Made kernels still separate by entry.
    let ka = Profile::key(&tagged("made_a", true, "r", "layer.0@n1"));
    let kb = Profile::key(&tagged("made_b", true, "r", "layer.0@n1"));
    assert_ne!(ka, kb);
    assert!(ka.contains("made_a") && kb.contains("made_b"));
}

#[derive(Weights)]
struct One {
    #[shape(Hidden)]
    w: Vector,
}

#[test]
fn host_widens_fitting_weights() {
    let m = Model::new(vec![Dim::fixed(Hidden, 16)]);
    let w: One = declare(&m);
    let [x] = m.entry(EntryKind::Forward, [floats([Hidden])]);
    let g = m.finish([(Role::Logits, &x.mul_vector(&w.w))]);
    let pins = Pins::all(named("trellis_k4").unwrap());
    let mut device = Device::guess(&host()).pinned(pins);
    let form = |d: &Device| d.stored_pins(&g, &[]).form(&g.weights[0].path).name();
    assert_eq!(form(&device), "bf16");
    device.platform.host_memory = 31; // 16 bf16 values need 32 bytes.
    assert_eq!(form(&device), "trellis_k4");
}

/// Makes `stage` over the graph's output the new output.
fn row_out(g: &mut Graph, stage: Stage, ty: TensorType, numerics: Option<Numerics>) {
    let out = g.entries[0].outputs[0].node;
    let row = Op::Row(tessera_graph::Row(vec![stage]));
    let at = push_node(g, row, vec![out], ty);
    g.nodes[at.0 as usize].numerics = numerics;
    g.entries[0].outputs[0].node = at;
}

/// `g` lowered for rank 0 of `ranks`, with BF16 activations.
fn bf16_rank(g: &Graph, ranks: usize) -> Plan {
    use tessera_lower::form::BF16_FORM;
    let pins = Pins::default().activations(BF16_FORM).outputs(BF16_FORM);
    let dev = Device::guess(&host())
        .pinned(pins)
        .ranked(vec![0; ranks])
        .as_rank(0);
    lower(g, 0, &[], &dev).unwrap()
}

/// The first step of `plan` running `kernel`.
fn named_step<'a>(plan: &'a Plan, kernel: &str) -> &'a Step {
    plan.steps
        .iter()
        .find(|s| s.kernel.name() == kernel)
        .unwrap()
}

#[test]
fn bf16_collectives_dispatch() {
    use tessera_graph::Placement;
    use tessera_lower::KernelRef;
    use tessera_lower::kernels::{AllGather, AllReduce};
    use tessera_run::rank::grid_cross;
    use tessera_run::{Error, SliceOp, Sum};

    let m = Model::new(vec![Dim::fixed(Rows, 4), Dim::fixed(Hidden, 16)]);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
    let mut g = m.finish([(Role::Logits, &x.act(Act::Silu))]);
    let mut ty_owned = ty.clone();
    ty_owned.placement = Placement::Owned { axis: 0 };
    let wire = Some(Numerics {
        wire: Some(DType::Fp8),
        ..Default::default()
    });
    row_out(&mut g, Stage::ReduceScatter, ty_owned, wire);
    row_out(&mut g, Stage::GatherRows, ty, wire);
    let plan = bf16_rank(&g, 2);

    // Both collectives stay native bf16 with zero casts.
    let cast = |s: &Step| matches!(s.kernel.name(), "widen" | "narrow");
    assert!(!plan.steps.iter().any(cast));
    let rs_step = named_step(&plan, "reduce_scatter");
    let gr_step = named_step(&plan, "gather_rows");
    for s in [rs_step, gr_step] {
        let forms = (s.reads[0].form.name(), s.write.form.name());
        assert_eq!(forms, ("bf16", "bf16"));
    }

    #[derive(Default)]
    struct Rec(usize, usize, usize, usize);
    impl Sum for Rec {
        fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), Error> {
            Ok(())
        }
        fn sum_bf16(&mut self, _: u64, _: u64, _: usize, w: DType) -> Result<bool, Error> {
            assert_eq!(w, DType::Fp8);
            self.2 += 1;
            Ok(true)
        }
        fn gather_bf16(
            &mut self,
            _: u64,
            _: u64,
            part: usize,
            total: usize,
            rows: usize,
        ) -> Result<bool, Error> {
            assert!(part * 2 == total && rows == 4);
            self.3 += 1;
            Ok(true)
        }
        fn reduce_scatter(&mut self, op: SliceOp) -> Result<bool, Error> {
            assert!(op.bf16 && op.wire == DType::Fp8);
            self.0 += 1;
            Ok(true)
        }
        fn gather_rows(&mut self, op: SliceOp) -> Result<bool, Error> {
            assert!(op.bf16 && op.wire == DType::Fp8);
            self.1 += 1;
            Ok(true)
        }
    }
    let mut rec = Rec::default();
    assert!(grid_cross(rs_step, 0x100, 0x200, &mut rec).unwrap());
    assert!(grid_cross(gr_step, 0x200, 0x300, &mut rec).unwrap());

    // Also verify BF16 all_reduce and all_gather dispatch.
    let mut ar_step = rs_step.clone();
    ar_step.kernel = KernelRef::new(AllReduce {
        len: 32,
        wire: DType::Fp8,
        bf16: true,
    });
    assert!(grid_cross(&ar_step, 0x100, 0x200, &mut rec).unwrap());
    let mut ag_step = gr_step.clone();
    ag_step.kernel = KernelRef::new(AllGather {
        len: 64,
        rows: 4,
        bf16: true,
        widths: Vec::new(),
    });
    (ag_step.reads[0].len, ag_step.write.len) = (32, 64);
    assert!(grid_cross(&ag_step, 0x200, 0x300, &mut rec).unwrap());
    assert_eq!((rec.0, rec.1, rec.2, rec.3), (1, 1, 1, 1));
}

#[test]
fn uneven_allgather_dispatches() {
    use tessera_graph::Placement;
    use tessera_run::rank::grid_cross;
    use tessera_run::{Error, GatherOp, Sum};

    let m = Model::new(vec![Dim::fixed(Rows, 4), Dim::fixed(Hidden, 163_840)]);
    let role = Role::Logits;
    let ty_out = TensorType::new([Rows, Hidden], DType::F32);
    let mut ty_split = ty_out.clone();
    ty_split.placement = Placement::Split {
        axis: 1,
        groups: 10_240,
    };
    let [x] = m.entry(EntryKind::Forward, [Port { role, ty: ty_split }]);
    let mut g = m.finish([(role, &x.act(Act::Silu))]);
    row_out(&mut g, Stage::AllGather, ty_out, Some(Numerics::default()));
    let plan = bf16_rank(&g, 6);
    let step = named_step(&plan, "all_gather");
    let want = [4, 27_296, 27_312, 27_312, 27_296, 27_312, 27_312];
    assert_eq!(step.kernel.sizes(), want);

    // Takes the parts unless `.3`. `.4` counts uniform gathers.
    struct Cap(Vec<usize>, usize, bool, bool, usize);
    impl Sum for Cap {
        fn sum(&mut self, _: u64, _: u64, _: usize, _: DType) -> Result<(), Error> {
            Ok(())
        }
        fn gather_parts(&mut self, op: GatherOp<'_>) -> Result<bool, Error> {
            assert_eq!((op.part, op.total), (4 * 27_296, 4 * 163_840));
            (self.0, self.1, self.2) = (op.widths.to_vec(), op.rows, op.bf16);
            Ok(!self.3)
        }
        fn gather_bf16(
            &mut self,
            _: u64,
            _: u64,
            _: usize,
            _: usize,
            _: usize,
        ) -> Result<bool, Error> {
            self.4 += 1;
            Ok(true)
        }
    }
    let mut cap = Cap(Vec::new(), 0, false, false, 0);
    assert!(grid_cross(step, 0x100, 0x200, &mut cap).unwrap());
    assert_eq!(cap.0, &want[1..]);
    assert_eq!((cap.1, cap.2), (4, true));

    // Declined uneven gathers must not call uniform `gather_bf16`.
    let mut dec = Cap(Vec::new(), 0, false, true, 0);
    assert!(!grid_cross(step, 0x100, 0x200, &mut dec).unwrap());
    assert_eq!(dec.4, 0);
}

/// Shared f32 gathers adapt per consumer form without round-trips.
#[test]
fn shared_gather_mixed_forms() {
    use tessera_graph::{Entry, Output, Placement, Row, verify};
    use tessera_lower::Site;
    use tessera_lower::form::{BF16_FORM as BF, F32_FORM as F3};

    let ty = |sh: &[u64], placement| TensorType {
        placement,
        ..TensorType::new(
            sh.iter().copied().map(Into::into).collect::<Vec<_>>(),
            DType::F32,
        )
    };
    let (rep, own) = (Placement::Replicated, Placement::Owned { axis: 0 });
    let (to, tr) = (ty(&[4, 128], own), ty(&[4, 128], rep));
    let pins = Pins::default()
        .activations(BF)
        .outputs(BF)
        .site(Site::Residual, F3)
        .site(Site::Logits, F3);
    let dev = Device::guess(&host())
        .favoring("map")
        .pinned(pins)
        .ranked(vec![0, 0])
        .as_rank(0);

    for (pin_first, want_reads) in [(false, ("f32", "bf16")), (true, ("bf16", "f32"))] {
        let mut g = Graph::new(Vec::new());
        let x = push_node(&mut g, Op::Input { entry: 0, port: 0 }, vec![], to.clone());
        let y = push_node(&mut g, Op::Input { entry: 0, port: 1 }, vec![], to.clone());
        let src = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Add])),
            vec![x, y],
            to.clone(),
        );
        let gather = |g: &mut Graph| {
            let id = push_node(
                g,
                Op::Row(Row(vec![Stage::GatherRows])),
                vec![src],
                tr.clone(),
            );
            g.nodes[id.0 as usize].numerics = Some(Numerics {
                wire: Some(DType::F32),
                ..Default::default()
            });
            id
        };
        let (g0, g1, g2) = (gather(&mut g), gather(&mut g), gather(&mut g));
        let add = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Add])),
            vec![g0, g1],
            tr.clone(),
        );
        let tapped = if pin_first { g0 } else { g1 };
        g.entries.push(Entry {
            kind: EntryKind::Forward,
            inputs: vec![
                Port {
                    role: Role::Tokens,
                    ty: to.clone(),
                },
                Port {
                    role: Role::Tokens,
                    ty: to.clone(),
                },
            ],
            outputs: vec![
                Output {
                    role: Role::Logits,
                    node: add,
                },
                Output {
                    role: Role::Taps,
                    node: tapped,
                },
                Output {
                    role: Role::Taps,
                    node: g2,
                },
            ],
        });
        verify(&g).unwrap();
        let plan = lower(&g, 0, &[], &dev).unwrap();
        let cnt = |k| plan.steps.iter().filter(|s| s.kernel.name() == k).count();
        assert_eq!(cnt("gather_rows"), 1, "pin_first={pin_first}");
        assert_eq!(cnt("narrow"), 1, "pin_first={pin_first}");
        assert_eq!(cnt("widen"), 0, "pin_first={pin_first}");
        for step in &plan.steps {
            for (i, r) in step.reads.iter().enumerate() {
                assert!(
                    step.kernel.accepts(i, r.form),
                    "pin_first={pin_first} step={} input={i} form={}",
                    step.kernel.name(),
                    r.form.name(),
                );
            }
        }
        let add_step = plan
            .steps
            .iter()
            .rfind(|s| s.kernel.name() == "map")
            .expect("add map step");
        assert_eq!(
            (add_step.reads[0].form.name(), add_step.reads[1].form.name()),
            want_reads,
            "pin_first={pin_first}",
        );
        assert_eq!(add_step.write.form, F3, "pin_first={pin_first}");
        assert_eq!(
            add_step.reads[usize::from(pin_first)],
            named_step(&plan, "gather_rows").write,
            "pin_first={pin_first}",
        );
        assert_eq!(
            add_step.reads[usize::from(!pin_first)],
            plan.outputs[1].slot,
            "pin_first={pin_first}",
        );
        assert_eq!(plan.outputs[1].slot.form, BF, "pin_first={pin_first}");
        assert_eq!(plan.outputs[2].slot.form, BF, "pin_first={pin_first}");
        assert_eq!(plan.outputs[1].slot, plan.outputs[2].slot);
    }
}
