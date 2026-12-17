//! Live CUDA parity for tensor-core whole-sequence attention.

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

/// Sequences, head layout, lengths, mask and bf16 output.
type Case = (u64, [u64; 3], [u64; 2], Mask, bool);

/// Step name, kernel entry, row bound and error bound.
struct Rule {
    step: &'static str,
    entry: &'static str,
    bound: u64,
    tol: f32,
}

const FLASH_MMA: Rule = Rule {
    step: "fast_flash_attend",
    entry: "tessera_flash_mma",
    bound: 4096,
    tol: 6e-3,
};

const FLASH_MMA256: Rule = Rule {
    step: "flash_mma256",
    entry: "tessera_flash_mma256",
    bound: 1024,
    tol: 8e-3,
};

const FLASH_MMA512: Rule = Rule {
    step: "flash_mma512",
    entry: "tessera_flash_mma512",
    bound: 1024,
    tol: 8e-3,
};

fn graph(&(seqs, [heads, kv_heads, width], _, mask, _): &Case, bound: u64) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Rows, bound),
        Dim::bounded(Context, bound),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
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
    // Scaling by one makes each input a bf16 projection.
    let [q, k, v] = [q, k, v].map(|t| t.scale(1.0));
    let scale = (width as f32).powf(-0.5);
    m.finish([(Role::Logits, &m.attend(mask, scale, [&q, &k, &v], None))])
}

/// Noise that bf16 holds exactly.
fn draw(shape: Vec<usize>, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    let raw: Vec<f32> = (0..n).map(|_| rng.draw() * 1.5).collect();
    Tensor::f32(shape, BF16_FORM.unpack_all(&BF16_FORM.pack(&raw)))
}

fn check(c: &Case, rule: &Rule, rng: &mut Noise) {
    let &(seqs, heads, lens, mask, bf16_out) = c;
    let settings = cuda_runs().into_iter().next().expect("a CUDA run");
    let g = graph(c, rule.bound);
    let [queries, keys] = lens;
    let sizes = [(Rows, queries), (Context, keys)];
    let pins = Pins::all(BF16_FORM).activations(BF16_FORM);
    let pins = if bf16_out {
        pins.outputs(BF16_FORM)
    } else {
        pins
    };
    // The chip is known once a plan opens.
    let probe = lower(&g, 0, &sizes, &Device::guess(&settings)).unwrap();
    let platform = open(probe, &settings).unwrap().platform();
    let dev = Device::guess(&settings)
        .on(platform)
        .with_compute(Compute::Bf16)
        .pinned(pins);
    let plan = lower(&g, 0, &sizes, &dev).unwrap();
    assert_eq!(step_entry(find_step(&plan, rule.step)), rule.entry);
    let mut runner = open(plan, &settings).unwrap();
    let [h, kvh, w] = heads.map(|v| v as usize);
    let [q, k] = lens.map(|v| v as usize);
    let s = seqs as usize;
    let inputs = [
        draw(vec![s, q, h, w], rng),
        draw(vec![s, k, kvh, w], rng),
        draw(vec![s, k, kvh, w], rng),
    ];
    let want = run(&g, &[], 0, &inputs).unwrap().remove(0);
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
    let (cos, diff) = (cosine_f32(got, want), max_abs_diff(got, want));
    let label = format!("{mask:?} q={q} k={k} h={h}/{kvh}x{w} bf16_y={bf16_out}");
    assert!(
        cos > 0.9998 && diff < rule.tol,
        "{label}: cos={cos} diff={diff}"
    );
}

#[test]
fn flash_mma_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    // Odd tails, grouped heads, windows and unequal lengths across D=64..512.
    let suites: [(u64, &Rule, &[Case]); 3] = [
        (
            4242,
            &FLASH_MMA,
            &[
                (2, [4, 4, 128], [1000, 1000], Mask::Bidirectional, false),
                (1, [8, 2, 128], [777, 777], Mask::Causal, true),
                (1, [2, 2, 64], [300, 300], Mask::Within(40), false),
                (1, [2, 2, 128], [300, 500], Mask::Bidirectional, true),
                (1, [2, 1, 128], [300, 500], Mask::Causal, false),
                (1, [2, 2, 128], [520, 520], Mask::Back(100), true),
                (1, [1, 1, 128], [1, 1], Mask::Bidirectional, false),
            ],
        ),
        (
            256256,
            &FLASH_MMA256,
            &[
                (1, [4, 2, 256], [512, 512], Mask::Within(512), true),
                (4, [4, 1, 256], [192, 192], Mask::Within(512), true),
                (2, [4, 2, 256], [137, 137], Mask::Within(40), false),
                (1, [4, 2, 256], [192, 192], Mask::Bidirectional, true),
                (1, [4, 1, 256], [77, 77], Mask::Causal, true),
                (1, [2, 1, 256], [50, 90], Mask::Bidirectional, false),
                (1, [2, 2, 256], [110, 110], Mask::Back(40), true),
                (1, [1, 1, 256], [1, 1], Mask::Within(512), true),
            ],
        ),
        (
            512512,
            &FLASH_MMA512,
            &[
                (1, [1, 1, 512], [192, 192], Mask::Bidirectional, false),
                (1, [1, 1, 512], [137, 137], Mask::Bidirectional, true),
                (2, [2, 2, 512], [65, 65], Mask::Within(24), false),
                (1, [4, 2, 512], [77, 77], Mask::Causal, true),
                (1, [2, 1, 512], [50, 90], Mask::Bidirectional, true),
                (1, [2, 1, 512], [50, 90], Mask::Causal, false),
                (1, [2, 2, 512], [110, 110], Mask::Back(40), true),
                (1, [1, 1, 512], [1, 1], Mask::Bidirectional, false),
            ],
        ),
    ];
    for (seed, rule, cases) in suites {
        let mut rng = Noise(seed);
        for c in cases {
            check(c, rule, &mut rng);
        }
    }
}
