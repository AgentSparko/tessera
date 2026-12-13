use serde_json::Value;
use tessera_engine::keys::{Keys, Offered};
use tessera_models::minimax_h3::decode::{Cube, Vae};

const CONFIG: &str = r#"{
  "spatial_downsample_factors": [2, 2, 2, 2, 1, 1],
  "temporal_downsample_factors": [1, 2, 2, 1, 1, 1],
  "clip_length": 17, "token_drop": 3, "latents_mean": [0.0], "latents_std": [1.0]
}"#;

/// A decoder that reads its whole tile.
fn decoder(z: &Cube) -> Result<Cube, String> {
    let [c, f, h, w] = z.dims;
    let mean = z.data.iter().sum::<f32>() / z.data.len() as f32;
    let voxels = f * h * w;
    let means: Vec<f32> = (0..voxels)
        .map(|v| (0..c).map(|k| z.data[k * voxels + v]).sum::<f32>() / c as f32)
        .collect();
    let mut data = Vec::new();
    for ch in 0..3 {
        for t in 0..f * 4 {
            for y in 0..h * 16 {
                for x in 0..w * 16 {
                    let base = means[((t / 4) * h + y / 16) * w + x / 16] * (1.0 + 0.1 * ch as f32);
                    data.push(
                        base + 0.01 * mean
                            + 0.001 * (t % 4) as f32
                            + 0.0001 * (y % 16 + x % 16) as f32,
                    );
                }
            }
        }
    }
    Ok(Cube::new([3, f * 4, h * 16, w * 16], data))
}

fn latents([f, h, w]: [usize; 3]) -> Cube {
    let mut data = Vec::new();
    for c in 0..24 {
        for t in 0..f {
            for y in 0..h {
                for x in 0..w {
                    data.push(
                        (0.37 * c as f32 + 0.91 * t as f32 + 0.53 * y as f32 + 0.29 * x as f32)
                            .sin(),
                    );
                }
            }
        }
    }
    Cube::new([24, f, h, w], data)
}

#[test]
fn decode_matches_diffusers() {
    let offered = Offered::parse("config.json", CONFIG).unwrap();
    let mut keys = Keys::new(std::slice::from_ref(&offered));
    let vae = Vae::read(&mut keys);
    let gold: Vec<Value> = serde_json::from_str(include_str!("decode.json")).unwrap();
    for case in gold {
        let dims: Vec<usize> = case["dims"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let video = vae
            .decode(&latents([dims[0], dims[1], dims[2]]), &mut decoder)
            .unwrap();
        let want: Vec<usize> = case["out"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(video.dims[1..].to_vec(), want[1..].to_vec(), "{dims:?}");
        let per = want[1] * want[2] * want[3];
        for (c, sum) in case["sums"].as_array().unwrap().iter().enumerate() {
            let got: f64 = video.data[c * per..(c + 1) * per]
                .iter()
                .map(|v| f64::from(*v))
                .sum();
            let want = sum.as_f64().unwrap();
            assert!(
                (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                "{dims:?} channel {c}: {got} vs {want}"
            );
        }
        let idx = case["idx"].as_array().unwrap();
        for (i, v) in idx.iter().zip(case["vals"].as_array().unwrap()) {
            let (got, want) = (
                video.data[i.as_u64().unwrap() as usize],
                v.as_f64().unwrap() as f32,
            );
            assert!(
                (got - want).abs() <= 1e-4,
                "{dims:?} at {i}: {got} vs {want}"
            );
        }
    }
}
