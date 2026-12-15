use crate::features::{Features, layout, window};
use tessera_checkpoint::File;
use tessera_engine::{Pick, Settings};

#[test]
fn matches_torch() {
    let Some(dir) = tessera_testkit::reference("qwen3-taps") else {
        return eprintln!("no qwen3-taps reference here; skipped");
    };
    let r = File::open(&dir.join("ref.safetensors")).unwrap();
    let s = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    // The layers FLUX.2 klein reads.
    let m = dir.join("model");
    let (c, l, p) = (Default::default(), Default::default(), Default::default());
    let mut f = Features::open([&m; 2], &s, &[9, 18, 27], [2, 64], (&c, &l), &p).unwrap();
    let got = f.encode(&["a yellow rubber duck", "a red potion on a table"]);
    let (got, want) = (got.unwrap().concat(), r.floats("embeds").unwrap());
    // Each row by its own largest value: outliers reach thousands.
    let row = want.len() / 128;
    for (g, w) in got.chunks(row).zip(want.chunks(row)) {
        let scale = w.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = (g.iter().zip(w)).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst < 1e-4 * scale, "off {worst} of {scale}");
    }
}

#[test]
fn pad_positions() {
    let [tokens, positions, lists] = layout(&[vec![7, 8, 9]], 5, (0, Some(1)));
    assert_eq!(tokens.indices().unwrap(), [7, 8, 9, 0, 0]);
    assert_eq!(positions.indices().unwrap(), [0, 1, 2, 1, 1]);
    // Pad rows read the prompt only.
    assert_eq!(lists.indices().unwrap()[4 * 5..], [0, 1, 2, 5, 5]);
    let [_, plain, _] = layout(&[vec![7, 8, 9]], 5, (0, None));
    assert_eq!(plain.indices().unwrap(), [0, 1, 2, 3, 4]);
    assert_eq!([0, 1, 81].map(|len| window(len, 80)), [80, 80, 160]);
}
