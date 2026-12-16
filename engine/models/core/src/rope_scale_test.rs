use super::rope_scale::{Base, Params, scale};

/// Picked pairs of each table, from the HF formulas.
#[test]
fn matches_hf_tables() {
    let yarn = |factor, beta_fast| Params {
        rope_type: Some("yarn".into()),
        factor: Some(factor),
        original_max_position_embeddings: Some(4096),
        mscale: Some(1.0),
        mscale_all_dim: Some(1.0),
        beta_fast: Some(beta_fast),
        beta_slow: Some(1.0),
        ..Params::default()
    };
    let llama3 = |factor| Params {
        rope_type: Some("llama3".into()),
        factor: Some(factor),
        low_freq_factor: Some(1.0),
        high_freq_factor: Some(4.0),
        original_max_position_embeddings: Some(8192),
        ..Params::default()
    };
    let cases = [
        // DeepSeek-V3
        (
            yarn(40.0, 32.0),
            10_000.0,
            64,
            [0.749_894_2, 0.1, 0.005_5, 3.333_803_5e-6],
        ),
        // Kimi-K2
        (
            yarn(32.0, 1.0),
            50_000.0,
            64,
            [0.713_111_1, 0.066_874_03, 0.004_472_136, 8.764_413e-7],
        ),
        // Llama-3.1-8B
        (
            llama3(8.0),
            500_000.0,
            128,
            [0.814_617_2, 0.037_606_03, 5.248_461e-4, 3.068_926e-7],
        ),
        // Llama-3.2-1B
        (
            llama3(32.0),
            500_000.0,
            64,
            [0.663_601_3, 0.037_606_03, 4.295_567e-4, 9.418_306e-8],
        ),
    ];
    for (p, theta, dim, want) in cases {
        let base = Base {
            theta,
            dim,
            max_positions: None,
        };
        let s = scale(&p, &base).unwrap();
        assert_eq!(s.attention, 1.0);
        let n = s.inv_freq.len();
        for (i, w) in [1, n / 4, n / 2, n - 1].into_iter().zip(want) {
            let got = s.inv_freq[i];
            assert!((got / w - 1.0).abs() < 1e-6, "{i}: {got} vs {w}");
        }
    }
    let unknown = Params {
        rope_type: Some("longrope".into()),
        ..Params::default()
    };
    let base = Base {
        theta: 1e4,
        dim: 64,
        max_positions: None,
    };
    assert!(scale(&unknown, &base).is_err());
}
