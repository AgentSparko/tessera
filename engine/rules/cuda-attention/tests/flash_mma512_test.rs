//! Live CUDA parity for D=512 split-D whole-sequence attention.

use tessera_attention as _;
use tessera_cuda_attention as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, EntryKind, Graph, Mask, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Pins, lower};
use tessera_rule_cases::testing::cuda::{cuda_runs, find_step, step_entry};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

/// Sequences, head counts, lengths, mask, and bf16 output.
type Case = (u64, [u64; 2], [u64; 2], Mask, bool);

fn graph(&(seqs, [heads, kv_heads], _, mask, _): &Case) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Rows, 1024),
        Dim::bounded(Context, 1024),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, 512),
    ]);
    let port = |dims: [DimName; 4]| Port {
        role: Role::Tokens,
        ty: TensorType::new(dims, DType::F32),
    };
    let ports = [
        port([Seqs, Rows, Heads, HeadDim]),
        port([Seqs, Context, KvHeads, HeadDim]),
        port([Seqs, Context, KvHeads, HeadDim]),
    ];
    let [q, k, v] = m.entry(EntryKind::Forward, ports);
    let [q, k, v] = [q, k, v].map(|t| t.scale(1.0));
    let scale = 512.0f32.powf(-0.5);
    m.finish([(Role::Logits, &m.attend(mask, scale, [&q, &k, &v], None))])
}

/// BF16-exact random values.
fn draw(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    let raw: Vec<f32> = (0..n).map(|_| rng.draw() * 1.5).collect();
    Tensor::f32(shape, BF16_FORM.unpack_all(&BF16_FORM.pack(&raw)))
}

fn check(c: &Case, rng: &mut Noise) {
    let &(seqs, [heads, kv_heads], [queries, keys], mask, bf16_out) = c;
    let settings = cuda_runs().into_iter().next().expect("a CUDA run");
    let g = graph(c);
    let sizes = [(Rows, queries), (Context, keys)];
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM);
    let pins = if bf16_out {
        pins.outputs(BF16_FORM)
    } else {
        pins
    };
    let probe = lower(&g, 0, &sizes, &Device::guess(&settings)).unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let dev = Device::guess(&settings)
        .on(platform)
        .with_compute(Compute::Bf16)
        .pinned(pins);
    let plan = lower(&g, 0, &sizes, &dev).unwrap();
    assert_eq!(
        step_entry(find_step(&plan, "flash_mma512")),
        "tessera_flash_mma512"
    );
    let mut runner = open(plan, &settings).unwrap();
    let (s, h, kvh, q, k) = (
        seqs as usize,
        heads as usize,
        kv_heads as usize,
        queries as usize,
        keys as usize,
    );
    let inputs = [
        draw(vec![s, q, h, 512], rng),
        draw(vec![s, k, kvh, 512], rng),
        draw(vec![s, k, kvh, 512], rng),
    ];
    let want = run(&g, &[], 0, &inputs).unwrap().remove(0);
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
    let (cos, diff) = (cosine_f32(got, want), max_abs_diff(got, want));
    let label = format!("{mask:?} q={q} k={k} h={h}/{kvh} bf16_y={bf16_out}");
    assert!(
        cos > 0.9998 && diff < 8e-3,
        "{label}: cos={cos} diff={diff}"
    );
}

#[test]
fn flash_mma512_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let mut rng = Noise(512512);
    for c in [
        (1, [1, 1], [192, 192], Mask::Bidirectional, false),
        (1, [1, 1], [137, 137], Mask::Bidirectional, true),
        (2, [2, 2], [65, 65], Mask::Within(24), false),
        (1, [4, 2], [77, 77], Mask::Causal, true),
        (1, [2, 1], [50, 90], Mask::Bidirectional, true),
        (1, [2, 1], [50, 90], Mask::Causal, false),
        (1, [2, 2], [110, 110], Mask::Back(40), true),
        (1, [1, 1], [1, 1], Mask::Bidirectional, false),
    ] {
        check(&c, &mut rng);
    }
}
