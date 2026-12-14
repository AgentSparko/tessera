//! The host's times and positions against the published ones.

use tessera_models_core::keys::{Keys, Offered};
use tessera_models_diffusion::qwen_image::host::{Schedule, ids};

const SCHEDULER: &str = r#"{"_class_name": "FlowMatchEulerDiscreteScheduler",
  "base_image_seq_len": 256, "base_shift": 0.5, "invert_sigmas": false,
  "max_image_seq_len": 8192, "max_shift": 0.9, "num_train_timesteps": 1000, "shift": 1.0,
  "shift_terminal": 0.02, "stochastic_sampling": false, "time_shift_type": "exponential",
  "use_beta_sigmas": false, "use_dynamic_shifting": true, "use_exponential_sigmas": false,
  "use_karras_sigmas": false}"#;

fn schedule() -> Schedule {
    let offers = [Offered::parse("scheduler_config.json", SCHEDULER).unwrap()];
    let mut k = Keys::new(&offers);
    let s = Schedule::read(&mut k);
    k.finish().unwrap();
    s
}

#[test]
fn times_match_diffusers() {
    // Values from FlowMatchEulerDiscreteScheduler.set_timesteps in numpy.
    let cases = [
        (4096, 40, [1.0, 0.986_963_7, 0.656_666_3, 0.02, 0.0]),
        (1024, 8, [1.0, 0.906_134_3, 0.550_470_26, 0.02, 0.0]),
        (16384, 40, [1.0, 0.992_646, 0.772_437_6, 0.02, 0.0]),
    ];
    for (rows, steps, want) in cases {
        let t = schedule().times(rows, steps);
        assert_eq!(t.len(), steps + 1);
        let got = [t[0], t[1], t[steps / 2], t[steps - 1], t[steps]];
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() < 1e-6, "{rows} rows, {steps} steps: {got:?}");
        }
    }
}

/// The published index of each joint row.
fn published(text: usize, h: usize, w: usize) -> [Vec<i64>; 3] {
    let mut frame: Vec<i64> = (0..text as i64).collect();
    frame.extend(vec![text as i64; h * w]);
    let rows = (-((h - h / 2) as i64)..(h / 2) as i64).flat_map(|y| vec![y; w]);
    let cols = (0..h).flat_map(|_| -((w - w / 2) as i64)..(w / 2) as i64);
    let mut height: Vec<i64> = (0..text as i64).collect();
    let mut width = height.clone();
    height.extend(rows);
    width.extend(cols);
    [frame, height, width]
}

#[test]
fn positions_match() {
    for (text, h, w) in [(3, 2, 3), (5, 4, 4), (1, 3, 2), (7, 5, 6)] {
        let got = ids(text, [h, w]);
        let want = published(text, h, w);
        for (axis, (g, p)) in got.iter().zip(&want).enumerate() {
            let shift = i64::from(g[0]) - p[0];
            assert!(g.iter().zip(p).all(|(g, p)| i64::from(*g) - p == shift));
            assert_eq!(shift == 0, axis == 0, "{text} {h} {w}");
        }
    }
}
