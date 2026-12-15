//! Lowering selection and large-bucket parity tests for CUDA `picked_trellis` grouping.

use tessera_cuda_rocm_trellis as _;
use tessera_cuda_trellis_moe as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::{Compute, Device, Pins, Recipe, Source};
use tessera_mem::trellis;
use tessera_rule_cases::testing::trellis::{
    CancelFix, MoeSpec, PickedCase, cuda_runs, entries, low, moe_graph, pinned, probe_platform,
    sm120,
};
use tessera_run::open;
use tessera_testkit::graphs::{linear, picked_trellis};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

#[test]
fn picked_group_default() {
    let g = picked_trellis([512, 10, 256, 256], true, true, 0);
    let plat = sm120("NVIDIA sm_120", 188, 1792e9);
    let dev = pinned(&plat, Compute::Bf16, "trellis_k3_pmcgx");
    for (m, want) in [
        (1u64, vec!["ptr_k3_pmcgx_t"]),
        (3, vec!["ptr_k3_pmcgx_t"]),
        (4, vec!["ptr_group", "ptr_pf1_t"]),
        (8, vec!["ptr_group", "ptr_pf1_t"]),
        (24, vec!["ptr_group", "ptr_pf1_t"]),
    ] {
        let plan = low(&g, m, &dev);
        let got = entries(&plan, |rule| rule.starts_with("picked_trellis"));
        assert_eq!(got, want, "512-expert m={m}");
    }
}

#[test]
fn ptr_group_large_buckets() {
    let Some(settings) = cuda_runs() else {
        return;
    };
    let Some(platform) = probe_platform(&settings) else {
        return;
    };
    let mut rng = Noise(0x512E_A771);
    const TOP_K: usize = 4;
    const M: usize = 16;
    // Cover multi-chunk SMEM and global scratch bucket counts.
    for count in [256usize, 512, 1023, 1024] {
        let case = PickedCase::plain([count, TOP_K, 128, 128], "trellis_k3_pmcgx");
        let g = case.graph();
        let fix = case.fixture(&mut rng);
        // Spread ids across chunks, clustered experts, and boundary buckets.
        let mut ids = Vec::with_capacity(M * TOP_K);
        for i in 0..(M * TOP_K) {
            let e = match i % 5 {
                0 => 0u32,
                1 => 255.min(count - 1) as u32,
                2 => 256.min(count - 1) as u32,
                3 => (count - 1) as u32,
                _ => ((i * 73 + 17) % count) as u32,
            };
            ids.push(e);
        }
        let inputs = case.inputs(M, Some(ids), &mut rng);
        let want = fix.want(&g, &inputs);
        let dev = Device::default()
            .on(platform.clone())
            .with_compute(Compute::Exact)
            .pinned(Pins::default().pin("w", fix.form));
        let plan = low(&g, M as u64, &dev);
        assert!(
            entries(&plan, |_| true).contains(&"ptr_group"),
            "count={count} expected ptr_group"
        );
        let got = fix.run(plan, &settings, &inputs);
        let (cos, diff) = (cosine_f32(&got, &want), max_abs_diff(&got, &want));
        assert!(cos >= 0.9999, "count={count}: cos={cos} max_abs={diff}");
    }
}

#[test]
fn cuda_trellis_sw_parity() {
    use tessera_lower::{Kernel, KernelRef, Launch, Shape, Step};
    let Some(settings) = cuda_runs() else {
        return;
    };
    const SRC: &str = r#"#include <tessera/1/trellis>
extern "C" __global__ void check_sw(float* out) {
    unsigned int st = blockIdx.x * blockDim.x + threadIdx.x;
    if (st >= 65536u) return;
    using namespace tessera::trellis;
    unsigned int m_pair = decode_pair_f16x2<BOOK_MUL1>(st, st);
    unsigned int g_pair = decode_pair_f16x2<BOOK_MCG>(st, st);
    unsigned int z = st * MUL1;
    unsigned int s = (z & 255u) + ((z >> 8u) & 255u) + ((z >> 16u) & 255u) + (z >> 24u);
    float m_raw = float(1024u + s) * MUL1_SCALE + MUL1_OFFSET;
    unsigned int gx = ((st * MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    float g_raw = half_to_f32(gx & 0xFFFFu) + half_to_f32(gx >> 16u);
    unsigned int pm = st * 16u + (st & 15u);
    unsigned int px = ((pm * MCG) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    unsigned int py = ((pm * PMCG2) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    unsigned int p_pair = decode_pmcgx_f16x2(pm);
    float p_raw = half_to_f32(px & 0xFFFFu) + half_to_f32(py >> 16u);
    float* dst = out + st * 6u;
    dst[0] = f16_to_f32(narrow_f16x2_e4m3_sw(m_pair) & 0xFFFFu);
    dst[1] = narrow_f32_sw(m_raw);
    dst[2] = f16_to_f32(narrow_f16x2_e4m3_sw(g_pair) & 0xFFFFu);
    dst[3] = narrow_f32_sw(g_raw);
    dst[4] = f16_to_f32(narrow_f16x2_e4m3_sw(p_pair) & 0xFFFFu);
    dst[5] = narrow_f32_sw(p_raw);
}
"#;
    #[derive(Debug)]
    struct CheckSw;
    impl Kernel for CheckSw {
        fn name(&self) -> &'static str {
            "check_trellis_e4m3_sw"
        }
        fn source(&self) -> Source {
            Source::cuda(
                tessera_device::flatten_for(tessera_device::Backend::Cuda, "check_sw.cu", SRC),
                "check_sw",
            )
        }
        fn launches(&self, step: &Step) -> Vec<Launch> {
            vec![Launch::plain(step, &[], Shape::Line(65536))]
        }
    }
    let n = 65536usize;
    let g = linear(&[tessera_graph::Dim::bounded(Rows, n as u64)], 1, 6);
    let mut plan = low(&g, n as u64, &Device::guess(&settings));
    let mut step = plan.steps.pop().unwrap();
    step.kernel = KernelRef::new(CheckSw);
    step.reads.clear();
    plan.steps = vec![step];
    let mut runner = open(plan, &settings).unwrap();
    runner
        .load(0, Tensor::f32(vec![6, 1], vec![0.0; 6]).view())
        .unwrap();
    let out = runner
        .run(&[Tensor::f32(vec![n, 1], vec![0.0; n]).view()])
        .unwrap()
        .remove(0);
    let got = out.floats().unwrap();
    assert_eq!(trellis::Codebook::Mul1.weight_at(167, 0), -2.0);
    for st in 0..n as u32 {
        let (base, pm) = (st as usize * 6, st * 16 + (st & 15));
        let refs = [
            trellis::Codebook::Mul1.weight_at(st, 0),
            trellis::Codebook::Mcg.weight_at(st, 0),
            trellis::Codebook::Pmcgx.weight_at(pm, 0),
        ];
        for (k, &want) in refs.iter().enumerate() {
            let (packed, scalar) = (got[base + k * 2], got[base + k * 2 + 1]);
            assert_eq!((packed, scalar), (want, want), "sw book={k} st={st}");
        }
    }
}

#[test]
fn cuda_mix_bf16_cancel() {
    // Round BF16 expert outputs before Mix weighting.
    let Some(settings) = cuda_runs() else {
        return;
    };
    let base_dev = Device::guess(&settings);
    if base_dev
        .platform
        .row
        .as_ref()
        .is_none_or(|r| r.mxfp8_tile.is_none())
    {
        return;
    }
    let m = 24usize;
    let fix = CancelFix::new(0xBF16_CA4C);
    let wts = vec![0.5f32; m * 2];
    let cancel_graph = |bf16_w: bool, with_mix: bool| {
        let spec = MoeSpec {
            bf16_io: true,
            bf16_w,
            mix_axis: with_mix.then_some(1),
            ..MoeSpec::plain(2, 2)
        };
        moe_graph(spec, None)
    };
    let run_graph = |g: &Graph, out_bf16: bool, sv_down: &Tensor, with_wts: bool| -> Vec<f32> {
        let recipe = Recipe {
            pins: CancelFix::pins(out_bf16),
            compute: Compute::Bf16,
            favor: with_wts.then(|| "picked_trellis_prefill".into()),
            ..Recipe::default()
        };
        let dev = base_dev.clone().with(&recipe);
        let plan = low(g, m as u64, &dev);
        if with_wts {
            let got = entries(&plan, |_| true);
            assert!(got.iter().any(|e| e.ends_with("_mwb")), "{got:?}");
        }
        fix.run(plan, &settings, m, sv_down, with_wts.then_some(&wts[..]))
    };
    let g_down = cancel_graph(false, false);
    let raw = run_graph(&g_down, false, &fix.ones, false);
    let (sv_cancel, active) = CancelFix::cancel(&raw);
    let down_bf16 = run_graph(&g_down, true, &sv_cancel, false);
    CancelFix::assert_rounded(&down_bf16, &active);
    for bf_w in [false, true] {
        let got = run_graph(&cancel_graph(bf_w, true), true, &sv_cancel, true);
        let max_err = active.iter().map(|&j| got[j].abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "bf_w={bf_w}: max_err={max_err}");
    }
}
