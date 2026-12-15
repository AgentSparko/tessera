use crate::flow::Lower;
use crate::pictures::Pictures;
use tessera_bundle::Overrides;
use tessera_checkpoint::File;
use tessera_engine::{Pick, Settings};

#[test]
fn matches_torch() {
    let Some(dir) = tessera_testkit::reference("flux2-klein") else {
        return eprintln!("no flux2-klein reference here; skipped");
    };
    let r = File::open(&dir.join("decode.safetensors")).unwrap();
    let s = Settings {
        backend: Pick::Cpu,
        ..Settings::default()
    };
    let mut p = Pictures::open(
        &dir.join("model"),
        &s,
        [8, 1],
        (&Overrides::default(), &Lower::default()),
        &Default::default(),
    )
    .unwrap();
    let got = p.decode(&r.floats("tokens").unwrap()).unwrap().remove(0);
    // Torch's planes `[3, H, W]` against our RGBA rows.
    let (want, px) = (r.floats("image").unwrap(), got.width * got.height);
    let byte = |v: f32| ((v / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round() as i32;
    let off = (0..px * 3)
        .map(|i| (got.rgba[i / 3 * 4 + i % 3] as i32 - byte(want[i % 3 * px + i / 3])).abs());
    assert!(
        off.max().unwrap() <= 1,
        "pixels differ by more than one level"
    );
}

#[test]
fn neighbours_and_rgba() {
    for side in [0usize, 1, 2, 3, 7] {
        let mut want = Vec::with_capacity(side * side * 9);
        for r in 0..side as isize {
            for c in 0..side as isize {
                for dr in -1..=1 {
                    for dc in -1..=1 {
                        let (rr, cc) = (r + dr, c + dc);
                        let ok =
                            (0..side as isize).contains(&rr) && (0..side as isize).contains(&cc);
                        want.push(if ok {
                            (rr * side as isize + cc) as u32
                        } else {
                            (side * side) as u32
                        });
                    }
                }
            }
        }
        assert_eq!(crate::pictures::neighbours(side), want, "side {side}");
    }
    let px = [
        -2.0f32, -1.0, 0.0, 1.0, 2.0, -0.5, 0.25, 0.75, -0.25, 0.1, -0.1, 0.9, 0.5, -0.75, 0.0,
    ];
    let byte = |v: f32| ((v / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
    let want: Vec<u8> = px
        .chunks(3)
        .flat_map(|p| [byte(p[0]), byte(p[1]), byte(p[2]), 255])
        .collect();
    assert_eq!(crate::pictures::rgb_to_rgba(&px), want);
}
