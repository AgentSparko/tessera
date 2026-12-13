use serde_json::Value;
use tessera_models::minimax_h3::plan::{
    Clip, canvas, patchify, positions, sigmas, sinusoids, step, unpatchify,
};

fn gold() -> Value {
    serde_json::from_str(include_str!("gold.json")).unwrap()
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn near(got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    assert!(worst <= tol, "{worst} past {tol}");
}

#[test]
fn canvas_and_clips() {
    let g = gold();
    for c in g["canvas"].as_array().unwrap() {
        let [w, h] = [0, 1].map(|i| c[i].as_f64().unwrap());
        let want: Vec<u64> = c[2]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        assert_eq!(
            canvas([w, h], 32, 768, 768 * 1344).unwrap().to_vec(),
            want,
            "{w}:{h}"
        );
    }
    for c in g["clips"].as_array().unwrap() {
        let n: Vec<usize> = c
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let clip = Clip::new(n[0], [17, 5], [768, 1344], 16);
        assert_eq!(
            (clip.frames, clip.latent[0], clip.audio),
            (n[1], n[2], n[3])
        );
    }
    assert!(canvas([5.0, 1.0], 32, 768, 768 * 1344).is_err());
}

#[test]
fn positions_match() {
    for c in gold()["positions"].as_array().unwrap() {
        let get = |k: &str| c[k].as_u64().unwrap() as usize;
        let audio = get("audio");
        let clip = Clip {
            frames: 0,
            latent: [get("frames"), get("lh"), get("lw")],
            audio,
        };
        let got = positions(get("text"), &clip, [1, 2, 2], 2);
        assert_eq!(got.len(), get("rows"));
        if let Some(full) = c["full"].as_array() {
            let want: Vec<f32> = full[0]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(floats)
                .collect();
            let flat: Vec<f32> = got.iter().flatten().copied().collect();
            near(&flat, &want, 0.0);
        }
        for s in c["samples"].as_array().unwrap() {
            let at = s[0].as_u64().unwrap() as usize;
            near(&got[at], &floats(&s[1]), 0.0);
        }
        for axis in 0..3 {
            let sum: f64 = got.iter().map(|p| f64::from(p[axis])).sum();
            let want = c["sums"][axis].as_f64().unwrap();
            assert!(
                (sum - want).abs() <= 1e-6 * want.abs().max(1.0),
                "axis {axis}: {sum} vs {want}"
            );
        }
    }
}

#[test]
fn schedules_match() {
    let g = gold();
    for (key, want) in g["sigmas"].as_object().unwrap() {
        let (steps, shift) = key.split_once(':').unwrap();
        let got = sigmas(steps.parse().unwrap(), shift.parse().unwrap());
        // Torch's linspace may fuse, so the last bit differs.
        near(&got, &floats(want), 1e-6);
    }
    for run in g["steps"].as_array().unwrap() {
        let (n, shift) = (
            run["steps"].as_u64().unwrap() as usize,
            run["shift"].as_f64().unwrap() as f32,
        );
        let grid = sigmas(n, shift);
        let mut x = floats(&run["xs"][0]);
        for i in 0..grid.len() - 1 {
            step(&mut x, &floats(&run["vs"][i]), grid[i], grid[i + 1]);
            near(&x, &floats(&run["xs"][i + 1]), 1e-5);
        }
    }
    for s in g["sinusoids"].as_array().unwrap() {
        near(
            &sinusoids(s[0].as_f64().unwrap() as f32, 256),
            &floats(&s[1]),
            2e-5,
        );
    }
}

#[test]
fn patches_match() {
    let p = &gold()["patchify"];
    let shape: Vec<usize> = p["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    let latents: Vec<f32> = (0..shape.iter().product::<usize>())
        .map(|i| i as f32)
        .collect();
    let rows = patchify(
        &latents,
        shape[0],
        [shape[1], shape[2], shape[3]],
        [1, 2, 2],
    );
    near(&rows, &floats(&p["rows"]), 0.0);
    let back = unpatchify(&rows, shape[0], [shape[1], shape[2], shape[3]], [1, 2, 2]);
    assert_eq!(back, latents);
}
