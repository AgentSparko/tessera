use crate::DenseScorer;
use tessera_lower::Settings;

#[test]
fn dense_scorer_matmul() {
    let mut sc = DenseScorer::open(4, &Settings::default()).unwrap();
    sc.set(0, &[1.0, 0.0, 0.0, 0.0]);
    sc.set(1, &[0.0, 1.0, 0.0, 0.0]);
    sc.set(2, &[0.6, 0.8, 0.0, 0.0]);
    let queries = vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]];
    let want = [1.0f32, 0.0, 0.6, 0.0, 1.0, 0.8];
    for _ in 0..2 {
        let (got, n) = sc.score(&queries).unwrap();
        assert_eq!(n, 3);
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }
    sc.set(3, &[0.0, 0.0, 1.0, 0.0]);
    let (got, n) = sc.score(&[vec![0.0, 0.0, 1.0, 0.0]]).unwrap();
    assert_eq!(n, 4);
    assert!((got[3] - 1.0).abs() < 1e-5 && got[0].abs() < 1e-5);
}
