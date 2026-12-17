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
    let u = |v: Vec<u32>| Tensor::u32(vec![v.len()], v);
    let x = bf16_t(vec![2, 1], &[1.0, 2.0]);
    let w = bf16_t(vec![1, 2], &[0.5, 1.0]);
    let mut st = vec![0.0f32; 1];
    let o = conv_tree(
        [
            &x,
            &w,
            &u(vec![0, 0]),
            &u(vec![0, 1]),
            &u(vec![u32::MAX, 0]),
        ],
        1,
        1,
        &mut st,
    )
    .unwrap();
    assert_eq!(o.dtype(), DType::Bf16);
    assert_eq!(o.view().to_f32().unwrap(), vec![1.0, 2.5]);
    let q = bf16_t(vec![1, 1, 2], &[1.0, 1.0]);
    let g = bf16_t(vec![1, 1, 2], &[0.0, 0.0]);
    let r = bf16_t(vec![1, 1], &[1.0]);
    let mut dst = vec![0.0f32; 4];
    let d = Delta {
        scale: 1.0,
        state: Some(0),
        tree: true,
        householder: 1,
    };
    let do_t = delta_tree(
        &Numerics::default(),
        &d,
        [
            &q,
            &q,
            &q,
            &g,
            &r,
            &u(vec![0]),
            &u(vec![0]),
            &u(vec![u32::MAX]),
        ],
        1,
        &mut dst,
    )
    .unwrap();
    assert_eq!(do_t.dtype(), DType::Bf16);
}
