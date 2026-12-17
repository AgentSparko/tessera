//! Verifies native Metal QSA block scores and top-k selection.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;
use tessera_rule_cases::testing::metal::{advance, apple, metal, rows};
use tessera_rule_cases::testing::names as kernels;

use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, PathSeg, Port, Qsa, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, Load};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Device, Pins, Settings, lower};
use tessera_run::Run;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, fill, max_abs_diff};
use tessera_trace::Model;

const INDEX_HEADS: DimName = DimName::named("IndexHeads");
const INDEX_DIM: DimName = DimName::named("IndexDim");
const INDEX_BLOCK_DIM: DimName = DimName::named("IndexBlockDim");

/// Two tokens a block, `budget / 2` blocks picked.
fn cfg(budget: u32) -> Qsa {
    Qsa {
        compress: 2,
        budget,
        rotary: 8,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope: None,
        block_cache: None,
    }
}

fn graph(cached: bool, budget: u32) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 2),
        Dim::bounded(Context, 1024),
        Dim::bounded(Rows, 1024),
        Dim::fixed(Heads, 4),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 64),
        Dim::fixed(INDEX_HEADS, 4),
        Dim::fixed(INDEX_DIM, 32),
        Dim::fixed(INDEX_BLOCK_DIM, 16),
    ]);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([INDEX_DIM], DType::F32),
    );
    let p = |role, shape: tessera_graph::Shape, dtype| Port {
        role,
        ty: TensorType::new(shape, dtype),
    };
    let [qi, kr, q, k, v, slots, pos] = m.entry(
        EntryKind::Step,
        [
            p(
                Role::Tokens,
                [Rows, INDEX_HEADS, INDEX_DIM].into(),
                DType::F32,
            ),
            p(Role::Tokens, [Rows, INDEX_DIM].into(), DType::F32),
            p(Role::Tokens, [Rows, Heads, HeadDim].into(), DType::F32),
            p(Role::Tokens, [Rows, KvHeads, HeadDim].into(), DType::F32),
            p(Role::Tokens, [Rows, KvHeads, HeadDim].into(), DType::F32),
            p(Role::Slots, [Rows].into(), DType::U32),
            p(Role::Positions, [Rows].into(), DType::U32),
        ],
    );
    let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let kr_kept = m.kept(TensorType::new([Seqs, Context, INDEX_DIM], DType::F32));
    let (k_kept, v_kept) = (m.kept(kv_ty.clone()), m.kept(kv_ty));
    let by = [&slots, &pos];
    let kr_all = kr.append(&kr_kept, by);
    let (k_all, v_all) = (k.append(&k_kept, by), v.append(&v_kept, by));
    let picked = if cached {
        let bk = m.kept(TensorType::new(
            [Seqs, Context, INDEX_BLOCK_DIM],
            DType::F32,
        ));
        m.qsa_rows_mrope_cached(cfg(budget), [&qi, &kr_all, &kn], by, None, &bk)
    } else {
        m.qsa_rows_mrope(cfg(budget), [&qi, &kr_all, &kn], by, None)
    };
    let out = m.attend_rows(Mask::Causal, 0.125, [&q, &k_all, &v_all], by, Some(&picked));
    m.finish([(Role::Logits, &out), (Role::Keys, &picked)])
}

#[test]
fn qsa_metal_selects() {
    let dev = Device::guess(&host()).on(apple("apple9", "Apple apple9", 20, 273e9));
    for cached in [false, true] {
        let g = graph(cached, 16);
        for rows in [2u64, 40] {
            let sizes = [(Seqs, 2), (Rows, rows), (Context, 128)];
            let names = kernels(&lower(&g, 0, &sizes, &dev).unwrap());
            assert!(names.contains(&"qsa_metal_score"), "{names:?}");
            assert!(names.contains(&"qsa_metal_select"), "{names:?}");
            assert!(!names.contains(&"qsa_top"), "{names:?}");
        }
        // Eight blocks fit the budget: the generic expansion stays.
        let sizes = [(Seqs, 2), (Rows, 2), (Context, 16)];
        let names = kernels(&lower(&g, 0, &sizes, &dev).unwrap());
        assert!(!names.contains(&"qsa_metal_select"), "{names:?}");
    }
}

/// One runner per device, kept rows carried across chunks.
struct Lane {
    device: Device,
    runner: Option<Box<dyn Run>>,
}

impl Lane {
    fn run(
        &mut self,
        g: &Graph,
        settings: &Settings,
        sizes: &[(DimName, u64)],
        w: &Tensor,
        feeds: &[Tensor],
    ) -> Vec<Tensor> {
        let plan = lower(g, 0, sizes, &self.device).unwrap();
        advance(&mut self.runner, plan, settings, Some(w), feeds)
    }
}

#[test]
fn qsa_metal_matches() {
    let Some(settings) = metal() else {
        return;
    };
    // Eight picked blocks, then 300: two gather tiles.
    check(
        &settings,
        16,
        128,
        &[
            &[(0, 0, 48), (1, 0, 33)],
            &[(0, 48, 1), (1, 33, 1)],
            &[(0, 49, 4), (1, 34, 3)],
        ],
    );
    check(
        &settings,
        600,
        1024,
        &[&[(0, 0, 700), (1, 0, 300)], &[(0, 700, 2), (1, 300, 311)]],
    );
}

/// Picked ids against the generic path and the interpreter.
fn check(settings: &Settings, budget: u32, ctx: u64, chunks: &[&[(u32, u32, u32)]]) {
    let paged = kept::named("paged").unwrap();
    let layouts: [&'static dyn Layout; 3] = [kept::DENSE, &kept::PAGED16, paged];
    let forms: [Option<&'static dyn Load>; 2] = [None, Some(BF16_FORM)];
    for cached in [false, true] {
        let g = graph(cached, budget);
        for kept_form in forms {
            for layout in layouts {
                let pins = kept_form.map_or_else(Pins::default, |f| Pins::default().kept(f));
                let mut device = Device::guess(settings).pinned(pins);
                device.kept = layout;
                let generic = device.clone().without("qsa_metal_score");
                let mut lanes = [device, generic].map(|device| Lane {
                    device,
                    runner: None,
                });
                let mut rng = Noise(41 + u64::from(cached));
                let sizes = [(Seqs, 2), (Rows, 1024), (Context, ctx)];
                let w = fill(&g, &g.weights[0].ty, &sizes, &mut rng).unwrap();
                let mut store = Store::default();
                for (ci, segs) in chunks.iter().enumerate() {
                    let (slots, positions) = rows(segs);
                    let n = slots.len();
                    let row_sizes = [(Seqs, 2), (Rows, n as u64), (Context, ctx)];
                    let plan = lower(&g, 0, &row_sizes, &lanes[0].device).unwrap();
                    assert!(
                        kernels(&plan).contains(&"qsa_metal_score"),
                        "{}",
                        layout.name()
                    );
                    let mut feeds: Vec<Tensor> = g.entries[0].inputs[..5]
                        .iter()
                        .map(|p| fill(&g, &p.ty, &row_sizes, &mut rng).unwrap())
                        .collect();
                    feeds.push(Tensor::u32(vec![n], slots));
                    feeds.push(Tensor::u32(vec![n], positions));
                    let want =
                        run_kept(&g, std::slice::from_ref(&w), &mut store, 0, &feeds).unwrap();
                    let [mine, base] = lanes
                        .each_mut()
                        .map(|l| l.run(&g, settings, &row_sizes, &w, &feeds));
                    let form = kept_form.map_or("f32", |f| f.name());
                    let tag = format!(
                        "budget={budget} cached={cached} {form} {} chunk={ci}",
                        layout.name()
                    );
                    let ids = mine[1].indices().unwrap();
                    assert_eq!(ids, base[1].indices().unwrap(), "{tag}: ids vs generic");
                    if kept_form.is_none() {
                        assert_eq!(ids, want[1].indices().unwrap(), "{tag}: ids vs interp");
                    }
                    let out = mine[0].floats().unwrap();
                    let off = max_abs_diff(out, base[0].floats().unwrap());
                    assert!(
                        out.iter().all(|x| x.is_finite()) && off < 1e-3,
                        "{tag}: off {off:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn qsa_plan_rows_scope() {
    let g = tessera_testkit::freeze_local_rows(graph(false, 16), 4);
    let base = Device::default().on(apple("apple9", "Apple M4", 20, 273e9));
    for (spec, want) in [
        ("qsa_metal:wide_rows=1,rows=16,chip=apple9", "qs_score_t"),
        ("qsa_metal:wide_rows=1,rows=4,chip=apple9", "qs_score_w"),
    ] {
        let mut dev = base.clone();
        dev.knobs.parse(spec).unwrap();
        let plan = lower(&g, 0, &[(Seqs, 2), (Rows, 16), (Context, 128)], &dev).unwrap();
        let s = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "qsa_metal_score")
            .unwrap();
        assert_eq!(s.kernel.source().entry(), want, "{spec}");
    }
}
