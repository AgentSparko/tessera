//! Live ROCm parity for BF16 WMMA whole-sequence attention.

use tessera_attention as _;
use tessera_rocm_kernels as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Mask, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

fn draw(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    let raw: Vec<f32> = (0..n).map(|_| rng.draw() * 1.5).collect();
    Tensor::f32(shape, BF16_FORM.unpack_all(&BF16_FORM.pack(&raw)))
}

fn check(
    seqs: u64,
    [heads, kv_heads, width]: [u64; 3],
    [queries, keys]: [u64; 2],
    mask: Mask,
    bf16_out: bool,
    rng: &mut Noise,
) {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Rows, 1024),
        Dim::bounded(Context, 1024),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ]);
    let [q, k, v] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, Rows, Heads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32),
            },
            Port {
                role: Role::Tokens,
                ty: TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32),
            },
        ],
    );
    let [q, k, v] = [q, k, v].map(|t| t.scale(1.0));
    let scale = (width as f32).powf(-0.5);
    let g = m.finish([(Role::Logits, &m.attend(mask, scale, [&q, &k, &v], None))]);
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu().is_some())
        .expect("a ROCm run");
    let sizes = [(Rows, queries), (Context, keys)];
    let mut pins = Pins::all(BF16_FORM).activations(BF16_FORM);
    if bf16_out {
        pins = pins.outputs(BF16_FORM);
    }
    let probe = lower(&g, 0, &sizes, &Device::guess(&settings)).unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let dev = Device::guess(&settings)
        .on(platform)
        .with_compute(Compute::Bf16)
        .pinned(pins);
    let plan = lower(&g, 0, &sizes, &dev).unwrap();
    let want_name = match width {
        512 => "rocm_flash_mma512",
        256 => "rocm_flash_mma256",
        _ => "rocm_flash_mma",
    };
    let names: Vec<_> = plan.steps.iter().map(|st| st.kernel.name()).collect();
    assert!(
        names.contains(&want_name),
        "expected {want_name} in {names:?}"
    );
    let mut runner = open(plan, &settings).unwrap();
    let (s, h, kvh, w, qi, ki) = (
        seqs as usize,
        heads as usize,
        kv_heads as usize,
        width as usize,
        queries as usize,
        keys as usize,
    );
    let inputs = [
        draw(vec![s, qi, h, w], rng),
        draw(vec![s, ki, kvh, w], rng),
        draw(vec![s, ki, kvh, w], rng),
    ];
    let want = run(&g, &[], 0, &inputs).unwrap().remove(0);
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
    let (cos, diff) = (cosine_f32(got, want), max_abs_diff(got, want));
    assert!(
        cos > 0.9998 && diff < 8e-3,
        "{mask:?} q={qi} k={ki} h={h}/{kvh}x{w} bf16_y={bf16_out}: cos={cos} diff={diff}"
    );
}

#[test]
fn rocm_flash_mma_parity() {
    if picked() != Some(Backend::Rocm) {
        return;
    }
    let mut rng = Noise(1151);
    for (s, h, l, mask, y_bf16) in [
        (1, [4, 4, 128], [200, 200], Mask::Bidirectional, false),
        (1, [4, 2, 128], [137, 137], Mask::Causal, true),
        (2, [2, 2, 64], [90, 90], Mask::Within(24), false),
        (1, [2, 1, 128], [50, 90], Mask::Bidirectional, true),
        (1, [2, 2, 128], [110, 110], Mask::Back(40), true),
        (1, [4, 2, 256], [200, 200], Mask::Within(512), true),
        (2, [4, 2, 256], [90, 90], Mask::Within(24), false),
        (1, [2, 1, 256], [50, 90], Mask::Bidirectional, true),
        (1, [1, 1, 512], [137, 137], Mask::Bidirectional, true),
        (1, [2, 1, 512], [50, 80], Mask::Causal, false),
        (1, [1, 1, 512], [1, 1], Mask::Bidirectional, false),
    ] {
        check(s, h, l, mask, y_bf16, &mut rng);
    }
}
