use tessera_models_diffusion::flux_host::{positions, positions_3, shifted, sigmas};

#[test]
fn diffusers_times() {
    let fitted = [1.0, 0.958_085, 0.883_982, 0.717_497, 0.0];
    let constant = [1.0, 0.954_107, 0.873_897, 0.697_885, 0.0];
    for (got, want) in [(sigmas(1024, 4), fitted), (shifted(6.93, 4), constant)] {
        for (got, want) in got.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{got} against {want}");
        }
    }
}

/// Text uses axis 3. Grids use row-major `(y, x)`.
#[test]
fn flux_positions() {
    let f2 = positions(2, [2, 3]);
    assert_eq!(f2[1], vec![0, 0, 0, 0, 0, 1, 1, 1]);
    assert_eq!(f2[3], vec![0, 1, 0, 0, 0, 0, 0, 0]);
    let grid = (0..6).map(|i| [0.0, (i / 3) as f32 / 2.0, (i % 3) as f32 / 2.0, 0.0]);
    let text = [[0.0; 4], [0.0, 0.0, 0.0, 1.0]];
    let want: Vec<[f32; 4]> = text.into_iter().chain(grid).collect();
    assert_eq!(positions_3(2, [2, 3]), want);
}
