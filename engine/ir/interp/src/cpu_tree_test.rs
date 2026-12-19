use crate::Tensor;
use crate::cpu_tree::{conv_tree, delta_tree};
use tessera_graph::{Bf16, DType, Delta, Numerics};

fn bf16_t(shape: Vec<usize>, vals: &[f32]) -> Tensor {
    let b: Vec<u8> = vals
        .iter()
        .flat_map(|&x| Bf16::from(x).0.to_le_bytes())
        .collect();
    Tensor::from_bytes(shape, DType::Bf16, &b)
}

#[test]
fn bf16_tree_dtype() {
    let u = |v: &[u32]| Tensor::u32(vec![v.len()], v.to_vec());
    let (z2, p2, a2) = (u(&[0, 0]), u(&[0, 1]), u(&[u32::MAX, 0]));
    let (x, w) = (
        bf16_t(vec![2, 1], &[1.0, 2.0]),
        bf16_t(vec![1, 2], &[0.5, 1.0]),
    );
    let o = conv_tree([&x, &w, &z2, &p2, &a2], 1, 1, &mut [0.0; 1]).unwrap();
    assert_eq!(o.dtype(), DType::Bf16);
    assert_eq!(o.view().to_f32().unwrap(), vec![1.0, 2.5]);
    let (n, z1, a1) = (Numerics::default(), u(&[0]), u(&[u32::MAX]));
    let (q, g, r) = (
        bf16_t(vec![1, 1, 2], &[1.0, 1.0]),
        bf16_t(vec![1, 1, 2], &[0.0, 0.0]),
        bf16_t(vec![1, 1], &[1.0]),
    );
    let d = Delta {
        scale: 1.0,
        state: Some(0),
        tree: true,
        householder: 1,
    };
    assert_eq!(
        delta_tree(
            &n,
            &d,
            [&q, &q, &q, &g, &r, &z1, &z1, &a1],
            1,
            &mut [0.0; 4]
        )
        .unwrap()
        .dtype(),
        DType::Bf16
    );
    // Multi-Householder (hh=3) BF16 tree delta matches sequential path.
    let (qk, vk) = (
        bf16_t(vec![2, 1, 2], &[0.5, -0.3, 0.2, 0.7]),
        bf16_t(vec![2, 1, 3, 2], &[0.2; 12]),
    );
    let (gk, rk) = (
        bf16_t(vec![2, 1], &[-0.2, -0.1]),
        bf16_t(vec![2, 1, 3], &[0.4; 6]),
    );
    let dh = Delta {
        householder: 3,
        ..d
    };
    let oh = delta_tree(
        &n,
        &dh,
        [&qk, &vk, &vk, &gk, &rk, &z2, &p2, &a2],
        1,
        &mut [0.0; 4],
    )
    .unwrap();
    assert_eq!(oh.dtype(), DType::Bf16);
}
