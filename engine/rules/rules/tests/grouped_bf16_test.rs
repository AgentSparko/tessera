//! CUDA parity for grouped BF16 BM64 and BM128 kernels.
use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, named};
use tessera_lower::{Device, Pins, Plan, Platform, Source, Weight, lower};
use tessera_rule_cases::testing::cuda::{cuda_runner, cuda_sized};
use tessera_rule_cases::testing::{run_step, tuned};
use tessera_rules as _;
use tessera_run::open;
use tessera_testkit::graphs::picked_ffn;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
const EXPS: usize = 8;
const TOPK: usize = 4;
const HID: usize = 256;
const OUT: usize = 256;
type Forms = [&'static dyn Stored; 3];
fn moe_graph(fused: bool, out_n: usize, max_rows: u64) -> Graph {
    picked_ffn(
        max_rows,
        [EXPS, TOPK, HID, out_n].map(|d| d as u64),
        fused,
        false,
    )
}
fn picked_dev(platform: Platform, [w, a, o]: Forms, specs: &[&str]) -> Device {
    let d = Device::default()
        .on(platform)
        .pinned(Pins::all(w).activations(a).outputs(o));
    tuned(&d.favoring("picked_bf16"), specs)
}
/// Noise packed in `form`, with its widened reference.
fn packed_weight(
    form: &'static dyn Stored,
    shape: Vec<usize>,
    rng: &mut Noise,
) -> (Tensor, Weight) {
    let raw: Vec<f32> = (0..shape.iter().product())
        .map(|_| rng.draw() * 0.25)
        .collect();
    let bytes = form.pack(&raw);
    (
        Tensor::f32(shape, form.unpack_all(&bytes)),
        Weight::Packed(form, bytes),
    )
}
fn plan_entry(plan: &Plan) -> Option<&'static str> {
    plan.steps
        .iter()
        .rev()
        .find_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } if s.rule == "picked_bf16" => Some(entry),
            _ => None,
        })
}
/// Builds 300 picks with uneven counts across 64-row boundaries.
fn uneven_picks() -> Vec<u32> {
    let counts = [0usize, 1, 63, 64, 65, 107, 0, 0];
    let ids: Vec<u32> = counts
        .iter()
        .enumerate()
        .flat_map(|(e, &n)| std::iter::repeat_n(e as u32, n))
        .collect();
    let mut mixed = vec![0u32; ids.len()];
    for (i, &id) in ids.iter().enumerate() {
        mixed[(i * 73) % ids.len()] = id;
    }
    mixed
}
#[test]
fn rows_bounds_lowering() {
    let cuda = cuda_sized("sm_120", "", 170, 1792e9, Some(true));
    let g = moe_graph(false, OUT, 2048);
    let dev = picked_dev(cuda.clone(), [BF16_FORM; 3], &[]);
    let entry = |d: &Device, rows| plan_entry(&lower(&g, 0, &[(Rows, rows)], d).unwrap());
    assert_eq!(entry(&dev, 1), None);
    assert_eq!(entry(&dev, 2048), Some("pbf16_gemm_bf16_bf16"));
    let forms = [BF16_FORM, F32_FORM, F32_FORM];
    let bm64 = picked_dev(cuda, forms, &["picked_bf16:bm=64"]);
    assert_eq!(entry(&bm64, 2048), Some("pbf16_gemm_bm64_f32_f32"));
}
#[test]
fn bm64_gpu_parity() {
    let Some((settings, plat)) = cuda_runner() else {
        return;
    };
    let (rows, mut rng) = (75usize, Noise(0xB640_1478));
    let x_f32: Vec<f32> = (0..rows * HID).map(|_| rng.draw() * 0.5).collect();
    let x_ref = Tensor::f32(vec![rows, HID], BF16_FORM.roundtrip(&x_f32));
    let ids = Tensor::u32(vec![rows, TOPK], uneven_picks());
    let (wg_ref, wg) = packed_weight(BF16_FORM, vec![EXPS, OUT, HID], &mut rng);
    let (wu_ref, wu) = packed_weight(BF16_FORM, vec![EXPS, OUT, HID], &mut rng);
    let run_bm = |g: &Graph, fs: Forms, ws: &[&Weight], ins: &[Tensor], bm: u32, e: &str| {
        let dev = picked_dev(plat.clone(), fs, &[&format!("picked_bf16:bm={bm}")]);
        let plan = lower(g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan_entry(&plan), Some(e));
        let mut exe = open(plan, &settings).unwrap();
        for (i, w) in ws.iter().enumerate() {
            exe.load_weight(i as u32, w).unwrap();
        }
        run_step(exe.as_mut(), ins)
    };
    for fused in [false, true] {
        let g = moe_graph(fused, OUT, 80);
        let (ref_w, dev_w) = if fused {
            (vec![wg_ref.clone(), wu_ref.clone()], vec![&wg, &wu])
        } else {
            (vec![wg_ref.clone()], vec![&wg])
        };
        let want = run(&g, &ref_w, 0, &[x_ref.clone(), ids.clone()]).unwrap();
        let kind = if fused { "gu" } else { "gemm" };
        for act in [BF16_FORM, F32_FORM] {
            let x_in = if act.name() == "f32" {
                Tensor::f32(vec![rows, HID], x_f32.clone())
            } else {
                x_ref.clone()
            };
            let ins = [x_in, ids.clone()];
            for out in [BF16_FORM, F32_FORM] {
                let (an, on) = (act.name(), out.name());
                let e128 = format!("pbf16_{kind}_{an}_{on}");
                let e64 = format!("pbf16_{kind}_bm64_{an}_{on}");
                let y128 = run_bm(&g, [BF16_FORM, act, out], &dev_w, &ins, 128, &e128);
                let y64 = run_bm(&g, [BF16_FORM, act, out], &dev_w, &ins, 64, &e64);
                let (f128, f64) = (y128.floats().unwrap(), y64.floats().unwrap());
                let max_diff = max_abs_diff(f128, f64);
                let ulp = |(&a, &b): (&f32, &f32)| (a.to_bits() >> 16).abs_diff(b.to_bits() >> 16);
                let max_ulp = f128
                    .iter()
                    .zip(f64)
                    .filter(|(a, b)| (**a - **b).abs() >= 1e-4)
                    .map(ulp)
                    .max()
                    .unwrap_or(0);
                let ok = max_diff < 1e-4 || (on == "bf16" && plat.arch == "sm_70" && max_ulp <= 1);
                let cos_ref = cosine_f32(f64, want[0].floats().unwrap());
                assert!(ok && cosine_f32(f128, f64) > 0.99999 && cos_ref > 0.9999);
            }
        }
    }
    let mxfp8 = named("mxfp8").unwrap();
    for (out_n, wf) in [(64usize, BF16_FORM), (192, BF16_FORM), (192, mxfp8)] {
        let g = moe_graph(false, out_n, 80);
        let (wr, w) = packed_weight(wf, vec![EXPS, out_n, HID], &mut rng);
        let want = run(&g, &[wr], 0, &[x_ref.clone(), ids.clone()]).unwrap();
        for (bm, e) in [
            (64, "pbf16_gemm_bm64_bf16_f32"),
            (128, "pbf16_gemm_bf16_f32"),
        ] {
            let ins = [x_ref.clone(), ids.clone()];
            let got = run_bm(&g, [wf, BF16_FORM, F32_FORM], &[&w], &ins, bm, e);
            assert!(cosine_f32(got.floats().unwrap(), want[0].floats().unwrap()) > 0.999);
        }
    }
}
