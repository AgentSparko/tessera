use crate::flow::Lower;
use crate::klein::{Klein, Pipeline, shifted, sigmas};
use crate::stages::{Source, Stages};
use std::cell::Cell;
use tessera_bundle::Overrides;
use tessera_engine::Settings;
use tessera_engine::progress::Progress;
use tessera_tasks::Error;
use tessera_tasks::api::Image;
use tessera_tasks::png::encode;

/// Diffusers' schedule for 512x512 in 4 steps.
#[test]
fn shifted_sigmas() {
    let want = [1.0, 0.958_085, 0.883_982, 0.717_497, 0.0];
    for (got, want) in sigmas(1024, 4).iter().zip(want) {
        assert!((got - want).abs() < 1e-6, "{got} against {want}");
    }
}

/// FLUX.3's constant shift of 6.93 in four steps.
#[test]
fn constant_shift() {
    let want = [1.0, 0.954_107, 0.873_897, 0.697_885, 0.0];
    for (got, want) in shifted(6.93, 4).iter().zip(want) {
        assert!((got - want).abs() < 1e-6, "{got} against {want}");
    }
}

#[test]
fn png_round_trip() {
    for (width, height) in [(1, 1), (7, 5), (128, 130)] {
        let rgba: Vec<u8> = (0..width * height * 4)
            .map(|i| if i % 4 == 3 { 255 } else { (i * 19 + 3) as u8 })
            .collect();
        let bytes = encode(&Image {
            width,
            height,
            rgba: rgba.clone(),
        });
        let dec = tessera_engine::codec::decode_image(&bytes).unwrap();
        assert_eq!((dec.width, dec.height), (width, height));
        assert_eq!(
            dec.pixels,
            rgba.as_chunks::<4>()
                .0
                .iter()
                .flat_map(|c| &c[..3])
                .copied()
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn zero_image_size() {
    let dir = tessera_testkit::Scratch::new("klein-zero");
    let pair = (Overrides::default(), Lower::default());
    let err = Klein::open(
        dir.to_path_buf(),
        Settings::default(),
        0,
        pair,
        vec![],
        &Default::default(),
    )
    .err()
    .unwrap()
    .to_string();
    assert!(err.contains("--image-size"), "{err}");
}

#[test]
fn pipeline_zero_rows() {
    for key in ["text_rows", "steps"] {
        let mut config = Overrides::default();
        config.set("transformer/config.json", "_class_name", "Flux2".into());
        config.set("pipeline", key, 0.into());
        assert!(Pipeline::read("".as_ref(), &config).is_err(), "{key}");
    }
}

/// Counts the opens of each stage.
struct Counts(Cell<[usize; 3]>);

impl Counts {
    fn bump(&self, stage: usize) -> Result<(), Error> {
        let mut n = self.0.get();
        n[stage] += 1;
        self.0.set(n);
        Ok(())
    }
}

impl Source for Counts {
    type Text = ();
    type Flow = ();
    type Pictures = [usize; 2];

    fn text(&self, _: &Progress) -> Result<(), Error> {
        self.bump(0)
    }

    fn flow(&self, _: &Progress) -> Result<(), Error> {
        self.bump(1)
    }

    fn pictures(&self, grid: [usize; 2], _: &Progress) -> Result<[usize; 2], Error> {
        self.bump(2)?;
        Ok(grid)
    }
}

#[test]
fn offload_reopens_stages() {
    for (offload, opens) in [(false, [1, 1, 2]), (true, [3, 3, 3])] {
        let source = Counts(Cell::new([0; 3]));
        let mut stages = Stages::open(source, offload, 4, &Progress::default()).unwrap();
        for grid in [[1, 1], [1, 1], [2, 1]] {
            stages.text(|_| Ok(())).unwrap();
            stages.flow(|_| Ok(())).unwrap();
            assert_eq!(stages.pictures(grid, |p| Ok(*p)).unwrap(), grid);
        }
        assert_eq!(stages.source.0.get(), opens);
    }
}
