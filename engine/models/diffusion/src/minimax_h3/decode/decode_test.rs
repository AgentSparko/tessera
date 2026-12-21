#[test]
fn decodes_short_latent() {
    let vae = super::Vae { ratio: [2, 4], clip: 16, drop: 1, tile: [[256, 256], [64, 64]], mean: vec![], std: vec![] };
    let v = vae.decode(&super::Cube::new([1, 1, 1, 1], vec![0.0]), &mut |c| Ok::<_, ()>(super::Cube::new([1, c.dims[1] * 4, 2, 2], vec![]))).unwrap();
    assert!(v.dims == [1, 0, 2, 2] && v.data.is_empty());
}
