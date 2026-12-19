use super::*;

#[test]
fn lanczos_and_row_breaks() {
    // Uniform image remains uniform under Lanczos resampling.
    let out = resize_lanczos(&vec![123u8; 64 * 48 * 3], 64, 48, 32, 32);
    assert!(out.len() == 32 * 32 * 3 && out.iter().all(|&b| b == 123));

    // Row-break interleaving.
    let (mut emb, mut spans) = (Vec::new(), Vec::new());
    let raw = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    append_chunk_embeds(&[(2, 2)], &raw, 2, Some(&[9.0, 9.0]), &mut emb, &mut spans);
    assert_eq!(
        emb,
        [1.0, 2.0, 3.0, 4.0, 9.0, 9.0, 5.0, 6.0, 7.0, 8.0, 9.0, 9.0]
    );
    assert_eq!(spans, [(6, 0, 2, 2, 3)]);
}

#[test]
fn png_round_trip() {
    for (width, height) in [(1, 1), (7, 5), (128, 130)] {
        let rgba: Vec<u8> = (0..width * height * 4)
            .map(|i| if i % 4 == 3 { 255 } else { (i * 19 + 3) as u8 })
            .collect();
        let dec = decode_image(&encode_png(width, height, &rgba).unwrap()).unwrap();
        assert_eq!((dec.width, dec.height), (width, height));
        let rgb: Vec<u8> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|c| &c[..3])
            .copied()
            .collect();
        assert_eq!(dec.pixels, rgb);
    }
    assert!(encode_png(2, 2, &[0; 4]).is_err());
}
