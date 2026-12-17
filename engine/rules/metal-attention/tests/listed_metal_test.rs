//! Verifies native Metal grouped-query attention over listed keys.

use tessera_attention as _;
use tessera_kernels as _;
use tessera_metal_attention as _;
use tessera_rule_cases::testing::metal::{advance, metal, rows};
use tessera_rule_cases::testing::{has_step as has, m4_pro};

use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, FP8_FORM, Load};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Device, Pins, lower};
use tessera_run::Run;
use tessera_testkit::{Noise, graphs, max_abs_diff};
use tessera_trace::Model;

const SKIP: u32 = u32::MAX;
// 2^122: a hundred such values pass f32::MAX.
const BIG: f32 = f32::from_bits(249 << 23);

fn graph(heads: u64, kv_heads: u64, width: u64, picks: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, 3),
        Dim::bounded(Context, 64),
        Dim::bounded(Rows, 64),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
        Dim::fixed(Picks, picks),
    ]);
    let at = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let [q, k, v, ids, slots, pos] = m.entry(
        EntryKind::Step,
        [
            graphs::floats([Rows, Heads, HeadDim]),
            graphs::floats([Rows, KvHeads, HeadDim]),
            graphs::floats([Rows, KvHeads, HeadDim]),
            graphs::ids([Rows, Picks]),
            at(Role::Slots),
            at(Role::Positions),
        ],
    );
    let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let by = [&slots, &pos];
    let qkv = [
        &q,
        &k.append(&m.kept(kv_ty.clone()), by),
        &v.append(&m.kept(kv_ty), by),
    ];
    m.finish([(
        Role::Tokens,
        &m.attend_rows(Mask::Causal, 0.125, qkv, by, Some(&ids)),
    )])
}

/// Each row's picks: none, or past, repeated and future keys.
fn pick_lists(positions: &[u32], picks: usize, keys: u32, d: &mut Noise) -> Vec<u32> {
    let mut ids = vec![SKIP; positions.len() * picks];
    for (r, &pos) in positions.iter().enumerate() {
        let live = (r * 7 + 3) % (picks + 1);
        for i in 0..live {
            let w = d.word();
            ids[r * picks + i] = match w % 9 {
                0 => (pos + 1 + w % 5).min(keys - 1),
                1 => pos,
                _ => w % (pos + 1),
            };
        }
    }
    ids
}

/// Noise in [-1, 1), or `s` times [1, 2) noise.
fn fill(shape: Vec<usize>, d: &mut Noise, big: Option<f32>) -> Tensor {
    let n = shape.iter().product();
    let one = |v: f32| big.map_or(v, |s| (v.abs() + 1.0) * s);
    Tensor::f32(shape, (0..n).map(|_| one(d.draw())).collect())
}

#[test]
fn listed_metal_matches() {
    let Some(settings) = metal() else { return };
    let mut draws = Noise(131);
    let layouts: [&'static dyn Layout; 2] = [&kept::Dense, &kept::PAGED16];
    let forms: [(Option<&'static dyn Load>, f32, bool); 3] = [
        (None, 2e-4, true),
        (Some(BF16_FORM), 3e-2, true),
        (Some(FP8_FORM), 0.25, false),
    ];
    let chunks: [&[(u32, u32, u32)]; 3] = [
        &[(0, 0, 21), (2, 0, 13)],
        &[(0, 21, 1), (2, 13, 1)],
        &[(0, 22, 5), (2, 14, 2)],
    ];
    let shapes = [
        (16, 2, 256),
        (24, 4, 256),
        (8, 1, 128),
        (4, 2, 64),
        (8, 2, 192),
        (20, 2, 64),
    ];
    for &(heads, kv_heads, width) in &shapes {
        let picks = 100u64;
        let g = graph(heads, kv_heads, width, picks);
        for ((kv_form, tol, wide), big) in forms.into_iter().flat_map(|f| [(f, false), (f, true)]) {
            if big && !wide {
                continue;
            }
            let pins = kv_form.map_or_else(Pins::default, |f| Pins::default().kept(f));
            let (q_big, v_big) = (big.then_some(0.0), big.then_some(BIG));
            for layout in layouts {
                for splits in [1u64, 3] {
                    let mut store = Store::default();
                    let mut device = Device::guess(&settings).pinned(pins.clone());
                    device.kept = layout;
                    device.knobs.set("listed_metal:splits", splits).unwrap();
                    let mut runner: Option<Box<dyn Run>> = None;
                    for segs in chunks {
                        let (slots, positions) = rows(segs);
                        let (n, ctx) = (slots.len(), positions.iter().max().unwrap() + 1);
                        let ids = pick_lists(&positions, picks as usize, ctx, &mut draws);
                        let (h, kh, w) = (heads as usize, kv_heads as usize, width as usize);
                        let inputs = [
                            fill(vec![n, h, w], &mut draws, q_big),
                            fill(vec![n, kh, w], &mut draws, None),
                            fill(vec![n, kh, w], &mut draws, v_big),
                            Tensor::u32(vec![n, picks as usize], ids),
                            Tensor::u32(vec![n], slots),
                            Tensor::u32(vec![n], positions),
                        ];
                        let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                        let sizes = [(Seqs, 3), (Rows, n as u64), (Context, u64::from(ctx))];
                        let plan = lower(&g, 0, &sizes, &device).unwrap();
                        let used = has(&plan, "listed_metal");
                        assert_eq!(used, device.platform.limits.msl_bfloat);
                        assert_eq!(has(&plan, "attn_metal_reduce"), used && splits > 1);
                        let got = advance(&mut runner, plan, &settings, None, &inputs).remove(0);
                        let got = got.floats().unwrap();
                        let scale = v_big.unwrap_or(1.0);
                        let unit = |xs: &[f32]| xs.iter().map(|x| x / scale).collect::<Vec<_>>();
                        let off = max_abs_diff(&unit(got), &unit(want[0].floats().unwrap()));
                        assert!(
                            got.iter().all(|x| x.is_finite()) && off < tol,
                            "off {off:e}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn listed_plan_rows_scope() {
    let g = tessera_testkit::freeze_local_rows(graph(16, 2, 64, 100), 4);
    let base = Device::default().on(m4_pro(true)).favoring("listed_metal");
    for (spec, reduced) in [
        ("listed_metal:splits=3,rows=16,chip=apple9", true),
        ("listed_metal:splits=3,rows=4,chip=apple9", false),
    ] {
        let mut dev = base.clone();
        dev.knobs.parse(spec).unwrap();
        let plan = lower(&g, 0, &[(Seqs, 3), (Rows, 16), (Context, 64)], &dev).unwrap();
        assert!(has(&plan, "listed_metal"), "{spec}");
        assert_eq!(has(&plan, "attn_metal_reduce"), reduced, "{spec}");
    }
}
