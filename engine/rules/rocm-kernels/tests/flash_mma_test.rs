//! Live ROCm parity for BF16 WMMA whole-sequence attention.

use tessera_attention as _;
use tessera_rocm_kernels as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Picks, Rows, Seqs};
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
    listed: Option<(u64, Vec<u32>)>,
    rng: &mut Noise,
) {
    let picks = listed.as_ref().map(|(p, _)| *p);
    let mut dims = vec![
        Dim::fixed(Seqs, seqs),
        Dim::bounded(Rows, 1024),
        Dim::bounded(Context, 1024),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, width),
    ];
    if let Some(p) = picks {
        dims.push(Dim::fixed(Picks, p));
    }
    let m = Model::new(dims);
    let q_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Seqs, Rows, Heads, HeadDim], DType::F32),
    };
    let k_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32),
    };
    let v_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32),
    };
    let ([q, k, v], id_t) = if picks.is_some() {
        let [q, k, v, ids] = m.entry(
            EntryKind::Forward,
            [
                q_port,
                k_port,
                v_port,
                Port {
                    role: Role::Tokens,
                    ty: TensorType::new([Seqs, Rows, Picks], DType::U32),
                },
            ],
        );
        ([q, k, v], Some(ids))
    } else {
        (m.entry(EntryKind::Forward, [q_port, k_port, v_port]), None)
    };
    let [q, k, v] = [q, k, v].map(|t| t.scale(1.0));
    let scale = (width as f32).powf(-0.5);
    let g = m.finish([(
        Role::Logits,
        &m.attend(mask, scale, [&q, &k, &v], id_t.as_ref()),
    )]);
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
    let want_name = match (width, picks.is_some()) {
        (512, true) => "rocm_flash_mma512_listed",
        (256, true) => "rocm_flash_mma256_listed",
        (_, true) => "rocm_flash_mma_listed",
        (512, false) => "rocm_flash_mma512",
        (256, false) => "rocm_flash_mma256",
        (_, false) => "rocm_flash_mma",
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
    let mut inputs = vec![
        draw(vec![s, qi, h, w], rng),
        draw(vec![s, ki, kvh, w], rng),
        draw(vec![s, ki, kvh, w], rng),
    ];
    if let Some((p, data)) = listed {
        inputs.push(Tensor::u32(vec![s, qi, p as usize], data));
    }
    let want = run(&g, &[], 0, &inputs).unwrap().remove(0);
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap().remove(0);
    let (got, want) = (got.floats().unwrap(), want.floats().unwrap());
    let (cos, diff) = (cosine_f32(got, want), max_abs_diff(got, want));
    assert!(
        cos > 0.9998 && diff < 8e-3,
        "{mask:?} q={qi} k={ki} h={h}/{kvh}x{w} bf16_y={bf16_out} listed={picks:?}: cos={cos} diff={diff}"
    );
}

fn prefix_ids(lens: &[u32], queries: usize, picks: usize, sentinel: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(lens.len() * queries * picks);
    for &own in lens {
        let row: Vec<u32> = (0..picks as u32)
            .map(|j| if j < own { j } else { sentinel })
            .collect();
        for _ in 0..queries {
            out.extend_from_slice(&row);
        }
    }
    out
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
        check(s, h, l, mask, y_bf16, None, &mut rng);
    }
    // Contiguous-prefix listed fast path (including empty prefix and mixed lengths).
    for (lens, h, l, mask, y_bf16) in [
        (
            &[137u32, 37, 0][..],
            [4, 2, 256],
            [137, 137],
            Mask::Within(512),
            true,
        ),
        (
            &[80u32, 19][..],
            [2, 1, 512],
            [80, 80],
            Mask::Bidirectional,
            true,
        ),
        (&[90u32, 24][..], [2, 2, 128], [90, 90], Mask::Causal, false),
    ] {
        let ids = prefix_ids(lens, l[0] as usize, l[1] as usize, l[1] as u32);
        check(
            lens.len() as u64,
            h,
            l,
            mask,
            y_bf16,
            Some((l[1], ids)),
            &mut rng,
        );
    }
    // Non-contiguous per-row listed fallback path (out-of-order, duplicates, sparse).
    for (h, mask, y_bf16) in [
        ([4, 2, 256], Mask::Within(32), true),
        ([1, 1, 512], Mask::Bidirectional, false),
    ] {
        let (q, k, p) = (70usize, 70usize, 24usize);
        let mut ids = Vec::with_capacity(q * p);
        for r in 0..q {
            for j in 0..p {
                let v = if (r + j) % 7 == 0 {
                    k as u32
                } else {
                    ((r * 13 + j * 5) % k) as u32
                };
                ids.push(v);
            }
        }
        check(
            1,
            h,
            [q as u64, k as u64],
            mask,
            y_bf16,
            Some((p as u64, ids)),
            &mut rng,
        );
    }
}
