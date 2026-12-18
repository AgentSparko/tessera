//! Which launch takes picked trellis matmuls on each backend.

use tessera_codegen::trellis::{INPUT_SIDE, alloc_mixed, packed};
use tessera_gpukit::platform::Platform;
use tessera_graph::Act;
use tessera_graph::DimName::{Experts, Ffn, Hidden, Rows, TopK};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{Load, named};
use tessera_lower::{Backend, Device, Pins, Plan, Settings, Shape, Weight, lower};
use tessera_metal_trellis as _;
use tessera_rule_cases::testing::{
    any_gpu, asked, assert_cos, codes, gpu_runs, logits, m5_max, run_on, tuned,
};
use tessera_run_device::testing::host;
use tessera_testkit::Noise;
use tessera_trace::{
    DType, Dim, DimExpr, Embed, EntryKind, Graph, Linears, Model, Role, TensorType, Vector, Weights,
};

const RULE: &str = "picked_trellis_metal";
const MIXED: &str = "tm_pickmix_pmcgx_t";
const GENERAL: &str = "tm_picked_gen";
/// The tensor-op prefill launches.
const TENSOR: [&str; 3] = ["tm_pick_group", "tm_pick_turn_x", "tm_picktx_pmcgx_t"];
const INP: usize = 256;
const OUT: usize = 256;
const COUNT: usize = 4;

#[derive(Weights)]
struct Set {
    #[shape(Experts, Hidden, Ffn)]
    codes: Linears,
    #[shape(Experts, Hidden)]
    su: Embed,
    #[shape(Experts, Ffn)]
    sv: Embed,
    #[shape(Ffn)]
    signs: Vector,
}

const CAP: f32 = 3.5;

/// Picked experts graph. `post`: 0..=7.
fn picked_graph_experts(count: usize, rotated: bool, post: u32, repeat: usize) -> Graph {
    picked_graph_sized([INP, OUT], count, rotated, post, repeat)
}

/// Picked experts graph with `[inputs, outputs]` per expert.
fn picked_graph_sized(
    io: [usize; 2],
    count: usize,
    rotated: bool,
    post: u32,
    repeat: usize,
) -> Graph {
    let mut dims = vec![
        Dim::bounded(Rows, 256),
        Dim::fixed(Hidden, io[0] as u64),
        Dim::fixed(Ffn, io[1] as u64),
        Dim::fixed(Experts, count as u64),
    ];
    if repeat > 1 {
        dims.push(Dim::fixed(TopK, repeat as u64));
    }
    let m = Model::new(dims);
    let set: Set = tessera_trace::declare(&m);
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let id_ty = if repeat > 1 {
        TensorType::new([Rows, TopK], DType::U32)
    } else {
        TensorType::new([Rows], DType::U32)
    };
    let gate_ty = if repeat > 1 {
        TensorType::new([Rows, TopK, Ffn], DType::F32)
    } else {
        TensorType::new([Rows, Ffn], DType::F32)
    };
    let fwd = EntryKind::Forward;
    let (x, ids, extra) = if matches!(post, 2 | 4 | 7) {
        let [x, ids, g] = m.entry(fwd, [logits(x_ty), logits(id_ty), logits(gate_ty)]);
        (x, ids, Some(g))
    } else {
        let [x, ids] = m.entry(fwd, [logits(x_ty), logits(id_ty)]);
        (x, ids, None)
    };
    let x_in = if repeat > 1 {
        x.reshape(vec![Rows.into(), DimExpr::Const(1), Hidden.into()])
            .expand(1, TopK)
    } else {
        x
    };
    let codes = m.pick(&set.codes, &ids);
    let mut out = match rotated {
        true => {
            let turned = x_in.mul(&m.embed(&ids, &set.su)).hadamard(128);
            let product = turned.matmul_rows(&codes).hadamard(128);
            product.mul(&m.embed(&ids, &set.sv))
        }
        false => x_in.matmul_rows(&codes),
    };
    match post {
        1 => out = out.mul_vector(&set.signs),
        2 => out = out.act(Act::Silu).mul(extra.as_ref().unwrap()),
        3 => out = out.scale(CAP.recip()).act(Act::Tanh).scale(CAP),
        4 => {
            let half = out.scale(CAP.recip()).act(Act::Tanh).scale(CAP * 0.5);
            let swung = half.mul(&out.scale(0.5).act(Act::Tanh));
            out = half.add(&swung).mul(extra.as_ref().unwrap());
        }
        5 => {
            let r = out.act(Act::Relu);
            out = r.mul(&r);
        }
        6 => out = out.min(CAP).max(-CAP),
        7 => out = out.min(CAP).act(Act::Silu).mul(extra.as_ref().unwrap()),
        _ => {}
    }
    m.finish([(Role::Logits, &out)])
}

/// Rows on picked experts. `post` scales rotated rows by signs.
fn picked(rotated: bool, post: bool) -> Graph {
    picked_graph_experts(COUNT, rotated, u32::from(post), 1)
}

fn plan_rows(g: &Graph, form: &str, rows: u64, on: Platform) -> Plan {
    let pins = Pins::default().pin("codes", named(form).unwrap());
    let device = Device::guess(&host()).on(on).pinned(pins);
    lower(g, 0, &[(Rows, rows)], &device).unwrap()
}

fn plan(g: &Graph, form: &str, on: Platform) -> Plan {
    plan_rows(g, form, 8, on)
}

/// The entry of each launch the Metal rule took.
fn entries(plan: &Plan) -> Vec<&'static str> {
    tessera_rule_cases::testing::trellis::entries(plan, |r| r == RULE)
}

fn apple() -> Platform {
    asked("metal", "apple9")
}

#[test]
fn mixed_takes_fast_entry() {
    for post in [false, true] {
        let plan = plan(&picked(true, post), "trellis_mix_pmcgx", apple());
        assert_eq!(entries(&plan), [MIXED], "post {post}");
        // The signs ride in the same launch.
        assert_eq!(plan.steps.len(), 1, "post {post}");
        let args = plan.steps[0].kernel.launches(&plan.steps[0]).remove(0).args;
        assert_eq!(args[13].u32(), Some(0));
        assert_eq!(args[16].u32(), Some(u32::from(post)));
    }
}

#[test]
fn uniform_takes_general_entry() {
    for rotated in [false, true] {
        let plan = plan(&picked(rotated, false), "trellis_k3_pmcgx", apple());
        let want = if rotated { MIXED } else { GENERAL };
        assert_eq!(entries(&plan), [want], "rotated {rotated}");
        let args = plan.steps[0].kernel.launches(&plan.steps[0]).remove(0).args;
        assert_eq!(args[13].u32(), Some(6));
        assert_eq!(args[15].u32(), Some(u32::from(rotated)));
    }
    let plain = plan(&picked(false, false), "trellis_mix_pmcgx", apple());
    assert_eq!(entries(&plain), [GENERAL]);
    let p = plan(&picked(true, false), "trellis_mix_pmul1x_f16", apple());
    assert_eq!(entries(&p), ["tm_pickmix_pmul1xf16_t"]);
}

#[test]
fn prefill_takes_mma() {
    for (post, rows, want, bytes) in [
        (true, 64, PF16, 9536),
        (false, 80, PF32, 13952),
        (false, 256, PF64, 22784),
    ] {
        let p = plan_rows(&picked(true, post), "trellis_mix_pmcgx", rows, apple());
        assert_eq!(entries(&p), want, "rows={rows}");
        let needs = p.steps[2].kernel.needs();
        assert_eq!((needs.group_threads, needs.group_bytes), (256, bytes));
    }
    for post in [3u32, 4, 6, 7] {
        let g = picked_graph_experts(COUNT, true, post, 1);
        let p = plan_rows(&g, "trellis_mix_pmcgx", 64, apple());
        assert_eq!(entries(&p), PF16, "post={post}");
        assert!(p.steps.iter().all(|s| s.rule != "map"), "post={post}");
        let a = p.steps[2].kernel.launches(&p.steps[2]).remove(0).args;
        assert_eq!(
            (a[16].u32(), a[17].u32()),
            (Some(post), Some(CAP.to_bits()))
        );
    }
    let plain = plan_rows(&picked(false, false), "trellis_k3_pmcgx", 80, apple());
    assert_eq!(entries(&plain), PF32_GEN);
}

#[test]
fn prefill_takes_tensor_ops() {
    let form = named("trellis_mix_pmcgx").unwrap();
    let pins = Pins::default().pin("codes", form);
    let device = Device::guess(&host()).on(m5_max()).pinned(pins);
    let classic = device.clone().without(form.suffixed("picked_metal_pf_t"));
    let plan = lower(&picked(true, false), 0, &[(Rows, 256)], &classic).unwrap();
    assert_eq!(entries(&plan), TENSOR);
    let tx = plan.steps.iter().filter(|s| s.rule == RULE).nth(2).unwrap();
    let needs = tx.kernel.needs();
    assert!(needs.tensor_ops);
    // Unbarred, wide experts switch between 16 and 32 rows each.
    for (count, want) in [(8, &TENSOR[..]), (16, PF16)] {
        let wide = picked_graph_sized([2048, 2048], count, true, 0, 1);
        let plan = lower(&wide, 0, &[(Rows, 256)], &device).unwrap();
        assert_eq!(entries(&plan), want, "count={count}");
    }
}

#[test]
fn grouped_decode_select() {
    let mix = picked_graph_experts(128, true, 0, 8);
    for m in [2u64, 4, 8, 16] {
        let p = plan_rows(&mix, "trellis_mix_pmcgx", m, apple());
        assert_eq!(entries(&p), GRP, "m={m}");
        let grouped = p.steps.iter().filter(|s| s.rule == RULE).nth(1).unwrap();
        let launch = grouped.kernel.launches(grouped).remove(0);
        let want = Shape::grid(((m * 8) as usize, OUT / 128), 256);
        assert_eq!(launch.shape, want, "tight max_pick_tiles for m={m}");
    }
    let plain = picked_graph_experts(128, false, 0, 8);
    for (g, form, m, want) in [
        (&mix, "trellis_mix_pmcgx", 1, ONE_MIX),
        (&mix, "trellis_mix_pmcgx", 32, PF16),
        (&mix, "trellis_k3_pmcgx", 8, GRP),
        (&plain, "trellis_k3_pmcgx", 8, GRP_GEN),
        (&plain, "trellis_mix_pmcgx", 4, GRP_GEN),
    ] {
        let got = entries(&plan_rows(g, form, m, apple()));
        assert_eq!(got, want, "{form} m={m}");
    }
    // Capped grouped decode below prefill rows takes split-K.
    let pins = Pins::default().pin("codes", named("trellis_mix_pmcgx").unwrap());
    let dev = Device::guess(&host()).on(apple()).pinned(pins);
    let dev = tuned(&dev, &["picked_trellis_metal:dec_splits=2"]);
    let capped = picked_graph_experts(128, true, 7, 8);
    let p = lower(&capped, 0, &[(Rows, 4)], &dev).unwrap();
    assert_eq!(entries(&p), ["tm_pick_sk_pmcgx_t", "tm_pick_reduce"]);
    assert!(p.steps.iter().all(|s| s.rule != "map"));
    let red = p.steps.iter().filter(|s| s.rule == RULE).nth(1).unwrap();
    let a = red.kernel.launches(red).remove(0).args;
    assert_eq!((a[10].u32(), a[11].u32()), (Some(7), Some(CAP.to_bits())));
}

#[test]
fn other_backends_skip() {
    for (backend, arch) in [("cuda", "sm_121"), ("rocm", "gfx1151")] {
        for form in ["trellis_mix_pmcgx", "trellis_k3_pmcgx"] {
            let plan = plan(&picked(true, true), form, asked(backend, arch));
            assert!(entries(&plan).is_empty(), "{backend} {form}");
        }
    }
}

/// Packs `count` expert matrices, mixed or uniform.
fn pack_experts_book(
    count: usize,
    side: u32,
    mixed: bool,
    pmul1x: bool,
    draws: &mut Noise,
) -> (&'static str, Vec<u8>) {
    if mixed {
        let widths: Vec<u32> = (0..count).map(|i| [2u32, 3, 4][i % 3]).collect();
        let (mut bytes, at) = alloc_mixed(INP, OUT, side, &widths);
        for (k, pos) in widths.into_iter().zip(at) {
            let len = INP * OUT * k as usize / 8;
            bytes[pos..pos + len].copy_from_slice(&codes(len, draws));
        }
        let name = ["trellis_mix_pmcgx", "trellis_mix_pmul1x"][usize::from(pmul1x)];
        return (name, bytes);
    }
    let codes = codes(count * OUT * INP * 3 / 8, draws);
    let name = ["trellis_k3_pmcgx", "trellis_k3_pmul1x"][usize::from(pmul1x)];
    (name, packed(INP, OUT, side, &codes))
}

/// Inputs `x` and ids. The gate joins at `post` 2.
fn picked_inputs(
    x: Tensor,
    ids: Vec<u32>,
    [repeat, n]: [usize; 2],
    post: u32,
    draws: &mut Noise,
) -> Vec<Tensor> {
    let mut lead = vec![x.shape[0]];
    if repeat > 1 {
        lead.push(repeat);
    }
    let ids = Tensor::u32(lead.clone(), ids);
    lead.push(n);
    let gate = draws.tensor(lead);
    let mut ins = vec![x, ids];
    if matches!(post, 2 | 4 | 7) {
        ins.push(gate);
    }
    ins
}

/// Packed codes in a form, then `su`, `sv` and `signs`.
type Coded<'a> = (&'static dyn Load, &'a [u8], [&'a Tensor; 3]);

/// `plan` on `settings` matches the CPU on `g` and `ins`.
fn matches_cpu(settings: &Settings, plan: Plan, g: &Graph, c: Coded, ins: &[Tensor], case: &str) {
    let (form, bytes, scales) = c;
    let [su, sv, _] = scales;
    let (count, k, n) = (su.shape[0], su.shape[1], sv.shape[1]);
    let mut floats = vec![Tensor::f32(vec![count, n, k], form.unpack_all(bytes))];
    let mut weights = vec![Weight::Packed(form, bytes.to_vec())];
    for t in scales {
        floats.push(t.clone());
        weights.push(Weight::Floats(t.clone()));
    }
    let want = run(g, &floats, 0, ins).unwrap();
    let got = run_on(plan, settings, &weights, ins);
    let (got, want) = (got.floats().unwrap(), want[0].floats().unwrap());
    assert_cos(got, want, 0.99999, case); // A scaled output keeps its cosine.
    let err: f32 = got.iter().zip(want).map(|(a, b)| (a - b) * (a - b)).sum();
    let norm: f32 = want.iter().map(|b| b * b).sum();
    assert!(err <= 1e-4 * norm, "{case}: error {}", (err / norm).sqrt());
}

/// Each way's launches, by book.
const ONE_MIX: &[&str] = &[MIXED];
const ONE_GEN: &[&str] = &[GENERAL];
const ONE_P1X: &[&str] = &["tm_pickmix_pmul1x_t"];
const GRP: &[&str] = &["tm_pick_group", "tm_pickgrp_pmcgx_t"];
const GRP_GEN: &[&str] = &["tm_pick_group", "tm_pickgrp_gen"];
const PF16: &[&str] = &["tm_pick_group", "tm_pick_turn_x", "tm_pickmix_pf16_pmcgx_t"];
const PF32: &[&str] = &["tm_pick_group", "tm_pick_turn_x", "tm_pickmix_pf32_pmcgx_t"];
const PF64: &[&str] = &["tm_pick_group", "tm_pick_turn_x", "tm_pickmix_pf64_pmcgx_t"];
const PF32_GEN: &[&str] = &["tm_pick_group", "tm_pick_pf32_gen"];
const GRP_P1X: &[&str] = &["tm_pick_group", "tm_pickgrp_pmul1x_t"];
const PF16_P1X: &[&str] = &[
    "tm_pick_group",
    "tm_pick_turn_x",
    "tm_pickmix_pf16_pmul1x_t",
];
const PF32_P1X: &[&str] = &[
    "tm_pick_group",
    "tm_pick_turn_x",
    "tm_pickmix_pf32_pmul1x_t",
];

#[test]
fn metal_picked_matches_cpu() {
    let Some(settings) = any_gpu() else {
        return;
    };
    const GRP_COUNT: usize = 24;
    // Hits nr = 1, 2, 3, 4, 5, 7, and 10.
    const GRP_IDS: [u32; 32] = [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5,
        5, 6,
    ];
    let mut draws = Noise(53);
    let su_all = draws.tensor(vec![GRP_COUNT, INP]);
    let sv_all = draws.tensor(vec![GRP_COUNT, OUT]);
    let few =
        |t: &Tensor, w| Tensor::f32(vec![COUNT, w], t.floats().unwrap()[..COUNT * w].to_vec());
    let (su_few, sv_few) = (few(&su_all, INP), few(&sv_all, OUT));
    let signs = draws.tensor(vec![OUT]);
    for side in [1u32, INPUT_SIDE] {
        for (count, mixed, rotated, post, repeat, rows, skew, want_entries) in [
            (COUNT, true, true, 0, 1, 5usize, 0u8, ONE_MIX),
            (COUNT, true, true, 1, 1, 5, 0, ONE_MIX),
            (COUNT, true, true, 2, 2, 5, 0, ONE_MIX),
            (COUNT, true, false, 0, 1, 5, 0, ONE_GEN),
            (COUNT, false, true, 1, 2, 5, 0, ONE_MIX),
            (COUNT, false, false, 0, 1, 5, 0, ONE_GEN),
            (GRP_COUNT, true, true, 0, 1, 32, 2, GRP),
            (GRP_COUNT, true, true, 1, 1, 32, 2, GRP),
            (GRP_COUNT, true, true, 2, 4, 8, 2, GRP),
            (GRP_COUNT, true, false, 0, 1, 32, 2, GRP_GEN),
            (GRP_COUNT, false, true, 1, 4, 8, 2, GRP),
            (GRP_COUNT, false, false, 0, 1, 32, 2, GRP_GEN),
            (COUNT, true, true, 0, 1, 64, 0, PF16),
            // Skewed counts force short tail tiles.
            (COUNT, true, true, 0, 1, 64, 1, PF16),
            (COUNT, true, true, 1, 2, 40, 0, PF32),
            (COUNT, true, true, 2, 2, 40, 0, PF32),
            // Skewed counts hit all four pf32 TM sizes.
            (COUNT, true, true, 2, 2, 40, 1, PF32),
            // Uniform K3 codes take the same fast entry.
            (COUNT, false, true, 0, 2, 128, 0, PF64),
            // One expert spans multiple pf64/tensor-op tiles.
            (COUNT, true, true, 1, 2, 128, 1, PF64),
            (COUNT, true, true, 1, 2, 128, 0, PF64),
            (COUNT, false, false, 0, 1, 80, 0, PF32_GEN),
            (COUNT, true, true, 2, 2, 5, 0, ONE_P1X),
            (GRP_COUNT, true, true, 1, 1, 32, 2, GRP_P1X),
            (COUNT, true, true, 0, 1, 64, 0, PF16_P1X),
            (COUNT, true, true, 2, 2, 40, 1, PF32_P1X),
        ] {
            let pmul1x = want_entries.iter().any(|e| e.contains("pmul1x"));
            let (form_name, bytes) = pack_experts_book(count, side, mixed, pmul1x, &mut draws);
            let form = named(form_name).unwrap();
            let g = picked_graph_experts(count, rotated, post, repeat);
            let x = draws.tensor(vec![rows, INP]);
            let id_vals: Vec<u32> = if skew == 2 {
                GRP_IDS.to_vec()
            } else {
                (0..rows * repeat)
                    .map(|i| {
                        if skew == 1 {
                            match i {
                                0..35 => 0,
                                35..48 => 1,
                                48..61 => 2,
                                _ => 3,
                            }
                        } else {
                            ((i * 3 + 1) % count) as u32
                        }
                    })
                    .collect()
            };
            let ins = picked_inputs(x, id_vals, [repeat, OUT], post, &mut draws);
            let (su, sv) = if count == GRP_COUNT {
                (&su_all, &sv_all)
            } else {
                (&su_few, &sv_few)
            };
            let pins = Pins::default().pin("codes", form);
            let device = Device::guess(&settings).pinned(pins);
            // A second leg checks tensor-op prefill where available.
            let mut legs = vec![(
                device.clone().without(form.suffixed("picked_metal_tx_t")),
                want_entries.to_vec(),
            )];
            let fast_pf = want_entries.iter().any(|e| e.starts_with("tm_pickmix_pf"));
            if device.platform.limits.tensor_ops && fast_pf {
                let classic = device.without(form.suffixed("picked_metal_pf_t"));
                let tx = if pmul1x {
                    vec!["tm_pick_group", "tm_pick_turn_x", "tm_picktx_pmul1x_t"]
                } else {
                    TENSOR.to_vec()
                };
                legs.push((classic, tx));
            }
            for (device, want_entries) in legs {
                let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
                let case = format!(
                    "side={side} mixed={mixed} rot={rotated} post={post} rep={repeat} rows={rows}"
                );
                if device.platform.backend == "metal" {
                    assert_eq!(entries(&plan), want_entries, "{case}");
                }
                let coded = (form, &bytes[..], [su, sv, &signs]);
                matches_cpu(&settings, plan, &g, coded, &ins, &case);
            }
        }
    }
}

/// `[k, n]`, count, rows, repeat and post.
type Sizes = ([usize; 2], usize, usize, usize, u32);
/// Form, sizes, launches and tensor ops.
type Case<'a> = (&'a str, Sizes, &'a [&'a str], bool);

/// One rotated picked case, checked against the CPU.
fn check_case(settings: &Settings, c: Case<'_>, draws: &mut Noise) {
    let (form_name, ([k, n], count, rows, repeat, post), want, tensor) = c;
    let form = named(form_name).unwrap();
    let k2 = tessera_mem::trellis::parse_form_half(form_name).unwrap().0 as usize;
    let g = picked_graph_sized([k, n], count, true, post, repeat);
    let bytes = packed(k, n, INPUT_SIDE, &codes(count * n * k * k2 / 16, draws));
    let su = draws.tensor(vec![count, k]);
    let sv = draws.tensor(vec![count, n]);
    let signs = draws.tensor(vec![n]);
    let x = draws.tensor(vec![rows, k]);
    let ids = (0..rows * repeat).map(|i| ((i * 3 + 1) % count) as u32);
    let ins = picked_inputs(x, ids.collect(), [repeat, n], post, draws);
    let pins = Pins::default().pin("codes", form);
    let barred = ["picked_metal_tx_t", "picked_metal_pf_t"][usize::from(tensor)];
    let device = Device::guess(settings)
        .pinned(pins)
        .without(form.suffixed(barred));
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
    assert_eq!(entries(&plan), want);
    let coded = (form, &bytes[..], [&su, &sv, &signs]);
    matches_cpu(settings, plan, &g, coded, &ins, &format!("want={want:?}"));
}

/// Every picked way for `form`: decode, split-K, grouped and prefill.
fn check_ways(form: &str, book: &str, seed: u64) {
    let Some(settings) = gpu_runs(Backend::Metal) else {
        return;
    };
    let tensor_ops = Device::guess(&settings).platform.limits.tensor_ops;
    let mut draws = Noise(seed);
    let entry = |kind: &str| format!("tm_{kind}_{book}_t");
    let (direct, split) = (entry("pickmix"), entry("pick_sk"));
    let (grp, tx) = (entry("pickgrp"), entry("picktx"));
    let [pf16, pf32, pf64] = ["pf16", "pf32", "pf64"].map(|t| entry(&format!("pickmix_{t}")));
    let mut case = |io, count, rows, repeat, post, want: &[&str], tensor| {
        let c = (form, (io, count, rows, repeat, post), want, tensor);
        check_case(&settings, c, &mut draws);
    };
    let extra: &[u32] = if form == "trellis_k4_pmcgx" {
        &[3, 4, 6, 7]
    } else {
        &[]
    };
    // Direct and grouped decode, plain and ReLU^2.
    for post in [0, 5] {
        case([256, 256], 4, 2, 1, post, &[&direct], false);
        case([256, 256], 8, 4, 4, post, &["tm_pick_group", &grp], false);
    }
    // Split-K decode across all post modes, including prime-K uneven split.
    let sk = [&split[..], "tm_pick_reduce"];
    for &post in [0, 1, 2, 5].iter().chain(extra) {
        case([1408, 512], 8, 1, 8, post, &sk, false);
    }
    // Half-MMA and Metal 4 tensor-op prefill.
    fn turned(last: &str) -> [&str; 3] {
        ["tm_pick_group", "tm_pick_turn_x", last]
    }
    for &post in [2].iter().chain(extra) {
        case([256, 256], 4, 64, 1, post, &turned(&pf16), false);
    }
    for &post in [5].iter().chain(extra) {
        case([256, 256], 4, 80, 1, post, &turned(&pf32), false);
        case([256, 256], 4, 200, 1, post, &turned(&pf64), false);
        if tensor_ops {
            case([256, 256], 4, 64, 1, post, &turned(&tx), true);
        }
    }
}

#[test]
fn mcg_matches_cpu() {
    check_ways("trellis_k2", "mcg", 0x51a7_2000);
    check_ways("trellis_k3", "mcg", 0x51a7_3000);
    check_ways("trellis_k4", "mcg", 0x51a7_4000);
}

#[test]
fn mul1_split_matches_cpu() {
    check_ways("trellis_k3_mul1", "mul1", 0x51a7_3001);
    check_ways("trellis_k4_mul1", "mul1", 0x51a7_4001);
}

#[test]
fn pmul1x_f16_matches_cpu() {
    check_ways("trellis_k4_pmul1x_f16", "pmul1xf16", 0x9f16_0004);
    check_ways("trellis_k2_pmul1x_f16", "pmul1xf16", 0x9f16_0002);
    check_ways("trellis_k4p5_pmul1x_f16", "pmul1xf16", 0x9f16_0009);
    check_ways("trellis_k2p5_pmul1x_f16", "pmul1xf16", 0x9f16_0005);
    check_ways("trellis_k1p5_pmul1x_f16", "pmul1xf16", 0x9f16_0003);
    check_ways("trellis_k2p5_pmcgx", "pmcgx", 0x9f16_0105);
    check_ways("trellis_k4_pmcgx", "pmcgx", 0x9f16_0108);
    check_ways("trellis_k1p5_pmul1x", "pmul1x", 0x9f16_0203);
}
