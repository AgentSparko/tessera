use super::{Ds41, num_image_tokens, pack_batch, pad_rgb, plan_image_grid, prepare_rgb};
use tessera_codec::{Error, MakeInputs, Params, Tower, VisionCodec, synthetic_rgb};

struct StubTower(Params, usize);
impl Tower for StubTower {
    fn run(&self, inputs: MakeInputs) -> Result<Vec<f32>, Error> {
        let m = inputs()[3].shape[0];
        Ok((0..m * self.1)
            .map(|i| (i / self.1) as f32 + 10.0)
            .collect())
    }
    fn params(&self) -> &Params {
        &self.0
    }
}

#[test]
fn codec_grid_encode() {
    for (w, h, bh, bw, lh, lw, sp) in [
        (100, 100, 546, 546, 13, 13, 184),
        (544, 544, 546, 546, 13, 13, 184),
        (1024, 1024, 1036, 1036, 25, 25, 652),
        (2048, 2048, 1302, 1302, 31, 31, 994),
        (1920, 1080, 966, 1708, 23, 41, 968),
        (1080, 1920, 1708, 966, 41, 23, 986),
        (50_000, 10, 42, 42_882, 1, 1021, 1024),
        (10, 50_000, 21_462, 42, 511, 1, 1024),
    ] {
        let p = plan_image_grid(w, h, 295_936, 1024).unwrap();
        assert_eq!((p.best_h, p.best_w, p.llm_h, p.llm_w), (bh, bw, lh, lw));
        assert_eq!(num_image_tokens(p.llm_h, p.llm_w), sp);
    }
    let im = synthetic_rgb(60, 20, 1);
    assert_eq!(&pad_rgb(&im.pixels, 60, 20, 56, 56).unwrap()[..3], [127; 3]);
    let ts = pack_batch(&[prepare_rgb(&im.pixels, 60, 20, 64, 64).unwrap()]);
    assert_eq!((ts[0].shape[1], ts[3].shape[1]), (588, 9));
    assert!(ts[4].floats().unwrap().contains(&0.0));
    let mut png = Vec::new();
    let img = image::RgbImage::from_raw(60, 20, im.pixels).unwrap();
    img.write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
        .unwrap();
    let p = Params {
        pos_embed: Some(vec![1.0, 1.0, 2.0, 2.0]),
        newline: Some(vec![3.0, 3.0]),
        max_hw: [0, 0],
        pos_grid: 0,
        min_pixels: 64,
        max_pixels: 0,
        max_merged: 64,
    };
    let (e, hid, sp) = Ds41.encode(&StubTower(p, 2), &[png]).unwrap();
    let (len, off, gh, gw, st) = sp[0];
    assert_eq!((hid, off, st), (2, 0, gw + 1));
    assert_eq!(len as usize, num_image_tokens(gh as usize, gw as usize));
    assert_eq!((&e[..2], &e[e.len() - 2..]), (&[1.0; 2][..], &[2.0; 2][..]));
    assert_eq!(&e[(1 + gw as usize) * 2..(2 + gw as usize) * 2], &[3.0; 2]);
}
