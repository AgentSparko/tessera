use super::format::NF4_LUT;
use crate::{PleConfig, PleRowFormat, PleShard, PleStore};
use tessera_graph::Bf16;
use tessera_testkit::Scratch;

#[test]
fn nf4_row_scale() {
    let dir = Scratch::new("ple-nf4");
    let (path, odd) = (dir.join("nf4.bin"), dir.join("odd.bin"));
    let (dim, stride, scale) = (16usize, 12usize, Bf16::from(0.75f32));
    let mut raw = vec![0xEEu8; stride * 2];
    for i in 0..8usize {
        raw[i] = ((2 * i) as u8) | (((2 * i + 1) as u8) << 4);
        raw[stride + i] = (((15 - 2 * i) as u8) & 0x0F) | (((14 - 2 * i) as u8) << 4);
    }
    raw[8..10].copy_from_slice(&scale.0.to_le_bytes());
    raw[stride + 8..stride + 10].copy_from_slice(&Bf16::from(0.25f32).0.to_le_bytes());
    std::fs::write(&path, &raw).unwrap();
    let mk = |s, d| {
        PleConfig::direct(
            path.clone(),
            0,
            PleRowFormat::Nf4RowScale { stride: s },
            2,
            d,
            4,
        )
    };
    let out = PleStore::open(mk(stride, dim))
        .unwrap()
        .fill_tokens(&[0, 1], 2)
        .unwrap();
    let want: Vec<f32> = (0..16)
        .map(|i| NF4_LUT[i] * f32::from(scale))
        .chain((0..16).map(|i| NF4_LUT[15 - i] * 0.25f32))
        .collect();
    assert_eq!(out.floats().unwrap(), want);
    assert!(PleStore::open(mk(8, 3)).is_err() && PleStore::open(mk(9, dim)).is_err());
    std::fs::write(&odd, [0u8; 5]).unwrap();
    assert!(PleShard::from_file(odd, 0, 4).is_err());
    let mut eraw = vec![0u8; 132];
    for i in 0..64 {
        eraw[i] = tessera_graph::E4M3::from(((i % 7) as f32 - 3.0) * 0.5).0;
        eraw[64 + i] = tessera_graph::E4M3::from(((i % 5) as f32 - 2.0) * 0.25).0;
    }
    eraw[128..].copy_from_slice(&[127, 128, 126, 0]);
    let e8_path = dir.join("engram.bin");
    std::fs::write(&e8_path, &eraw).unwrap();
    let mut ecfg = PleConfig::direct(e8_path.clone(), 0, PleRowFormat::Fp8E8m0Group32, 2, 64, 4);
    ecfg.tables[0].shards[0] = PleShard::new(e8_path, 0, 2).with_scale_offset(128);
    let mut estore = PleStore::open(ecfg).unwrap();
    estore.check_extent().unwrap();
    let et = estore.fill_tokens(&[0, 1, 0], 3).unwrap();
    let eo = et.floats().unwrap();
    let ex = |i, sc| f32::from(Bf16::from(f32::from(tessera_graph::E4M3(eraw[i])) * sc));
    let w0: Vec<f32> = (0..32)
        .map(|i| ex(i, 1.0))
        .chain((32..64).map(|i| ex(i, 2.0)))
        .collect();
    assert_eq!((&eo[0..64], &eo[128..192], eo[96]), (&w0[..], &w0[..], 0.0));
}

#[test]
fn fp8_e8m0_exact() {
    let codes: Vec<u8> = (0u8..=255).collect();
    let mut got = vec![0.0f32; 256];
    for sb in 0u8..=255 {
        let scales = [sb; 8];
        super::format::decode_fp8_e8m0(&codes, &scales, &mut got);
        let scale = match sb {
            255 => f32::NAN,
            0 => f32::from_bits(0x0040_0000),
            b => f32::from_bits((b as u32) << 23),
        };
        for (c, &g) in got.iter().enumerate() {
            let ref_v = f32::from(Bf16::from(f32::from(tessera_graph::E4M3(c as u8)) * scale));
            if ref_v.is_nan() {
                assert!(g.is_nan(), "sb={sb} c={c:#x} expected NaN, got {g}");
            } else {
                assert_eq!(
                    g.to_bits(),
                    ref_v.to_bits(),
                    "sb={sb} c={c:#x} mismatch: {g} vs {ref_v}"
                );
            }
        }
    }
}

#[test]
fn fp8_e8m0_par_parity() {
    let dir = Scratch::new("ple-par");
    let path = dir.join("par.bin");
    let (rows, dim) = (3072usize, 256usize);
    let mut raw = vec![0u8; rows * (dim + dim / 32)];
    for r in 0..rows {
        for c in 0..dim {
            raw[r * dim + c] = ((r * 37 + c * 13) & 0x7E) as u8;
        }
        let sb_off = rows * dim + r * (dim / 32);
        for g in 0..(dim / 32) {
            raw[sb_off + g] = 115 + ((r + g) % 25) as u8;
        }
    }
    std::fs::write(&path, &raw).unwrap();
    let mut cfg = PleConfig::direct(
        path.clone(),
        0,
        PleRowFormat::Fp8E8m0Group32,
        rows,
        dim,
        4096,
    );
    cfg.tables[0].shards[0] =
        PleShard::new(path, 0, rows as u64).with_scale_offset((rows * dim) as u64);
    let mut store = PleStore::open(cfg).unwrap();
    let toks: Vec<u32> = (0..rows as u32).rev().collect();
    let cold = store.fill_tokens(&toks, rows).unwrap();
    let warm = store.fill_tokens(&toks, rows).unwrap();
    let cf = cold.floats().unwrap();
    let wf = warm.floats().unwrap();
    assert_eq!(cf, wf);
    let mut want = vec![0.0f32; dim];
    for &(idx, r) in &[(0usize, rows - 1), (1024, rows - 1025), (rows - 1, 0)] {
        let codes = &raw[r * dim..(r + 1) * dim];
        let sb_off = rows * dim + r * (dim / 32);
        let scales = &raw[sb_off..sb_off + dim / 32];
        super::format::decode_fp8_e8m0(codes, scales, &mut want);
        assert_eq!(&cf[idx * dim..(idx + 1) * dim], &want[..]);
    }
}
