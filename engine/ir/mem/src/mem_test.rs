use crate::{DType, Error, Layout, Tensor, copy};

#[test]
fn layouts_walk() {
    let l = Layout::contiguous(vec![2, 3]);
    assert_eq!((l.strides.clone(), l.len(), l.span()), (vec![3, 1], 6, 6));
    assert!(l.is_contiguous());
    let t = l.permute(&[1, 0]);
    assert_eq!(
        (t.shape.clone(), t.strides.clone()),
        (vec![3, 2], vec![1, 3])
    );
    assert!(!t.is_contiguous());
    assert_eq!(t.offsets().collect::<Vec<_>>(), [0, 3, 1, 4, 2, 5]);
    let (s, skip) = l.slice(1, 1, 2);
    assert_eq!((s.shape.clone(), skip, s.span()), (vec![2, 2], 1, 5));
}

#[test]
fn views_read() {
    let t = Tensor::f32(vec![2, 3], (0..6).map(|i| i as f32).collect());
    let v = t.view();
    assert_eq!(v.as_f32().unwrap(), [0., 1., 2., 3., 4., 5.]);
    let swapped = v.permute(&[1, 0]);
    assert!(swapped.as_f32().is_err(), "strided views are not in place");
    assert_eq!(swapped.to_f32().unwrap(), [0., 3., 1., 4., 2., 5.]);
    let sliced = v.slice(1, 1, 2);
    assert_eq!(sliced.to_f32().unwrap(), [1., 2., 4., 5.]);
    assert_eq!(sliced.to_tensor().unwrap().shape, [2, 2]);
    assert_eq!(v.reshape(vec![6]).unwrap().shape(), [6]);
    assert!(v.reshape(vec![5]).is_err());
    assert!(matches!(v.as_u32(), Err(Error::Mismatch(_))));
    let ids = Tensor::u32(vec![2], vec![7, 9]);
    assert_eq!(ids.indices().unwrap(), [7, 9]);
    assert_eq!(ids.cast(DType::F32).unwrap().floats().unwrap(), [7.0, 9.0]);
}

#[test]
fn copies_same_type() {
    let src = Tensor::f32(vec![3], vec![1.0, 2.0, 3.5]);
    let mut wide = Tensor::zeros(vec![3], DType::F32);
    copy(src.view(), &mut wide.view_mut()).unwrap();
    assert_eq!(wide.floats().unwrap(), [1.0, 2.0, 3.5]);
    let mut narrow = Tensor::zeros(vec![3], DType::Bf16);
    assert!(copy(src.view(), &mut narrow.view_mut()).is_err());
    let short = Tensor::zeros(vec![2], DType::F32);
    assert!(copy(short.view(), &mut wide.view_mut()).is_err());
    wide.view_mut().as_f32_mut().unwrap()[0] = 9.0;
    assert_eq!(wide.clone(), wide);
    assert_ne!(wide, src);
    assert!(format!("{wide:?}").contains("9.0"));
}

#[test]
fn cast_edges_zero_copy() {
    let f = Tensor::f32(vec![4], vec![-0.5, 0.0, 42.9, -2_147_483_648.0]);
    assert_eq!(
        f.cast(DType::I32).unwrap().view().as_i32().unwrap(),
        [0, 0, 42, i32::MIN]
    );
    let u = Tensor::f32(vec![3], vec![-0.9, 0.0, 4_294_967_040.0]);
    assert_eq!(
        u.cast(DType::U32).unwrap().view().as_u32().unwrap(),
        [0, 0, 4_294_967_040]
    );
    for bad in [f32::NAN, f32::INFINITY, 2_147_483_648.0] {
        assert!(Tensor::f32(vec![1], vec![bad]).cast(DType::I32).is_err());
    }
    for bad in [f32::NAN, -1.0, 4_294_967_296.0] {
        assert!(Tensor::f32(vec![1], vec![bad]).cast(DType::U32).is_err());
    }
    assert!(Tensor::i32(vec![1], vec![-1]).cast(DType::U32).is_err());
    assert!(
        Tensor::u32(vec![1], vec![u32::MAX])
            .cast(DType::I32)
            .is_err()
    );
    assert!(
        Tensor::zeros(vec![2], DType::Bf16)
            .cast(DType::F32)
            .is_err()
    );
    assert!(Tensor::f32(vec![1], vec![1.0]).cast(DType::Bf16).is_err());

    let raw = [1u8, 2, 3, 4, 5, 6];
    let bf16 = Tensor::from_bytes(vec![3], DType::Bf16, &raw);
    assert_eq!(bf16.bytes(), &raw);
    let picked = bf16.pick(vec![2], [2, 0].into_iter());
    assert_eq!(picked.bytes(), &[5, 6, 1, 2]);
    let picked_f = f.pick(vec![2], [2, 0].into_iter());
    assert_eq!(picked_f.floats().unwrap(), [42.9, -0.5]);
}

#[test]
fn forms_unpack() {
    use crate::form::{Bf16, F16, F32, Form};
    // Hashed bytes, aligned NaNs and infinities, every tail length.
    let mut base: Vec<u8> = (0..4096u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
        .collect();
    base.extend_from_slice(&f32::NAN.to_le_bytes());
    base.extend_from_slice(&f32::NEG_INFINITY.to_le_bytes());
    base.extend_from_slice(&[0x00, 0xfc, 0x00, 0xfc]);
    let forms: [&dyn Form; 3] = [&F32, &Bf16, &F16];
    for form in forms {
        for len in (0..8).chain(base.len() - 3..=base.len()) {
            let bytes = &base[..len];
            let n = len / form.dtype().bytes();
            let one: Vec<f32> = (0..n).map(|i| form.unpack(bytes, i)).collect();
            let all = form.unpack_all(bytes);
            assert_eq!(all.len(), n, "{} at {len} bytes", form.name());
            for (a, b) in all.iter().zip(&one) {
                let nan = form.name() == "f16" && a.is_nan() && b.is_nan();
                assert!(
                    a.to_bits() == b.to_bits() || nan,
                    "{} at {len} bytes",
                    form.name()
                );
            }
        }
    }
}

#[test]
fn e4m3_names_fp8() {
    use crate::form::{FORMS, named};
    assert_eq!(named("e4m3").unwrap().name(), "fp8");
    for form in FORMS.iter() {
        assert_eq!(form.keys[0], form.name());
    }
}

#[test]
fn only_fills_one_backend() {
    use crate::{Backend, ByBackend};
    for &backend in Backend::ALL {
        let text = ByBackend::only(backend, "text");
        for &other in Backend::ALL {
            assert_eq!(text[other] == "text", other == backend);
        }
    }
}
