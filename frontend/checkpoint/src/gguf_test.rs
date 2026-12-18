use crate::{Error, Gguf, GgufTensor, GgufType, Meta, Offer, Stored, write_gguf};

const IDS: [u32; 11] = [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12];

fn scalars() -> [Meta; 11] {
    [
        Meta::U8(255),
        Meta::I8(-2),
        Meta::U16(9),
        Meta::I16(-10),
        Meta::U32(11),
        Meta::I32(-12),
        Meta::F32(1.5),
        Meta::Bool(true),
        Meta::U64(13),
        Meta::I64(-14),
        Meta::F64(2.5),
    ]
}

fn nested() -> Meta {
    let inner = [vec![Meta::U16(7), Meta::U16(9)], vec![Meta::U16(11)]];
    Meta::Array(inner.map(Meta::Array).to_vec())
}

fn sample(alignment: u64) -> Vec<u8> {
    let mut meta: Vec<(String, Meta)> = IDS
        .iter()
        .zip(scalars())
        .map(|(ty, v)| (format!("t{ty}"), v))
        .collect();
    let hello = Meta::Str("hello".into());
    let ints = Meta::Array(vec![Meta::I32(1), Meta::I32(2)]);
    let align = match alignment {
        32 => Meta::U32(32),
        n => Meta::U64(n),
    };
    meta.extend([
        ("t8".into(), hello.clone()),
        ("strings".into(), Meta::Array(vec![hello])),
        ("integers".into(), ints),
        ("positive".into(), Meta::I64(3)),
        ("general.alignment".into(), align),
        ("empty".into(), Meta::Array(vec![])),
        ("nested".into(), nested()),
    ]);
    let floats = [1.25f32, -2.5].iter().flat_map(|f| f.to_le_bytes());
    let tensor = |name: &str, ty, count, bytes: Vec<u8>| GgufTensor {
        name: name.into(),
        ty,
        dims: vec![count],
        bytes,
    };
    let bf16 = crate::exlr8_fixture::bf16_bytes(&[1.5, -2.25]);
    let tensors = [
        tensor("f", GgufType::F32, 2, floats.collect()),
        tensor("h", GgufType::F16, 2, vec![0, 0x3c, 0, 0xc0]),
        tensor("b", GgufType::BF16, 2, bf16),
        tensor("q8", GgufType::Q8_0, 32, vec![23; 34]),
        tensor("q4", GgufType::Q4_0, 32, vec![45; 18]),
        tensor("rfp4", GgufType::Q4_0RocmFp4, 32, vec![12; 18]),
        tensor("rfp4f", GgufType::Q4_0RocmFp4Fast, 32, vec![34; 17]),
        tensor("rfp2", GgufType::Q2_0RocmFpX, 32, vec![56; 10]),
    ];
    write_gguf(&meta, &tensors)
}

fn open(bytes: &[u8]) -> Result<Gguf, Error> {
    let path = tessera_testkit::stage("checkpoint.gguf", bytes);
    let result = Gguf::open(&path);
    std::fs::remove_file(path).unwrap();
    result
}

fn metadata(g: &Gguf) {
    for (ty, expected) in IDS.into_iter().zip(scalars()) {
        assert_eq!(g.meta(&format!("t{ty}")), Some(&expected));
    }
    assert_eq!(g.str("t8"), Some("hello"));
    assert_eq!(g.strs("strings").unwrap(), ["hello"]);
    assert_eq!(g.u32s("integers").unwrap(), [1, 2]);
    assert_eq!(g.u64("positive"), Some(3));
    assert_eq!(g.u64("t5"), None);
    assert_eq!(g.u64("t4"), Some(11));
    assert_eq!(g.u64("t10"), Some(13));
    assert_eq!(g.f32("t12"), Some(2.5));
    assert_eq!(g.f32("t6"), Some(1.5));
    assert_eq!(g.meta("empty"), Some(&Meta::Array(vec![])));
    assert_eq!(g.meta("nested"), Some(&nested()));
}

fn rejected(bytes: &[u8]) {
    assert!(matches!(open(bytes), Err(Error::Format(_))));
}

fn table_at(bytes: &[u8]) -> usize {
    bytes
        .windows(9)
        .position(|w| w == [1, 0, 0, 0, 0, 0, 0, 0, b'f'])
        .unwrap()
}

#[test]
fn reads_gguf() {
    for alignment in [1, 32, 64] {
        let bytes = sample(alignment);
        let g = open(&bytes).unwrap();
        metadata(&g);
        assert_eq!(g.floats("f").unwrap(), [1.25, -2.5]);
        assert_eq!(g.floats("h").unwrap(), [1., -2.]);
        assert_eq!(g.floats("b").unwrap(), [1.5, -2.25]);
        assert_eq!(g.bytes("q8").unwrap(), (GgufType::Q8_0, 32, vec![23; 34]));
        assert_eq!(g.bytes("q4").unwrap(), (GgufType::Q4_0, 32, vec![45; 18]));
        assert_eq!(
            g.bytes("rfp4").unwrap(),
            (GgufType::Q4_0RocmFp4, 32, vec![12; 18])
        );
        assert_eq!(
            g.bytes("rfp4f").unwrap(),
            (GgufType::Q4_0RocmFp4Fast, 32, vec![34; 17])
        );
        assert_eq!(
            g.bytes("rfp2").unwrap(),
            (GgufType::Q2_0RocmFpX, 32, vec![56; 10])
        );
        assert_eq!(g.dims("q8").unwrap(), [32]);
        assert!(matches!(g.floats("q4"), Err(Error::DType(_))));
        assert!(matches!(g.elements("absent"), Err(Error::Missing(_))));
        assert!(g.has("q8") && !g.has("absent"));
        let slices = g.slices();
        let names: Vec<&str> = slices.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["b", "f", "h", "q4", "q8", "rfp2", "rfp4", "rfp4f"]);
        assert_eq!((slices[0].elements(), slices[0].stored), (2, Stored::BF16));
        let q8 = &slices[4];
        assert_eq!(
            (q8.elements(), q8.stored),
            (32, Stored::Form(&tessera_engine::block::Q8_0))
        );
        assert_eq!(
            slices[5].stored,
            Stored::Form(&tessera_engine::rocmfpx::ROCMFP2)
        );
        assert_eq!(
            slices[6].stored,
            Stored::Form(&tessera_engine::rocmfpx::ROCMFP4)
        );
        assert_eq!(
            slices[7].stored,
            Stored::Form(&tessera_engine::rocmfpx::ROCMFP4_FAST)
        );
        assert_eq!(Offer::packed(&g, "b").unwrap().len(), 4);
        assert_eq!(Offer::packed(&g, "q8").unwrap(), vec![23; 34]);
        assert!(matches!(Offer::packed(&g, "f"), Err(Error::DType(_))));
        let mut v2 = bytes.clone();
        v2[4] = 2;
        assert!(open(&v2).is_ok());
    }
}

#[test]
fn rejects_damage() {
    let good = sample(64);
    for end in 0..good.len() {
        rejected(&good[..end]);
    }
    let at = table_at(&good);
    for (i, value) in [(0, 0), (4, 4), (8, 255), (24, 255), (at + 8, 255)] {
        let mut bad = good.clone();
        bad[i] = value;
        rejected(&bad);
    }
    for alignment in [0, 3] {
        rejected(&sample(alignment));
    }
    for (lo, hi) in [(9, 13), (13, 21), (25, 33)] {
        let mut bad = good.clone();
        bad[at + lo..at + hi].copy_from_slice(&u64::MAX.to_le_bytes()[..hi - lo]);
        rejected(&bad);
    }
    let mut bad = good.clone();
    bad[at + 21..at + 25].copy_from_slice(&99u32.to_le_bytes());
    assert!(matches!(open(&bad), Err(Error::DType(s)) if s.contains("f") && s.contains("99")));
    bad[at + 21..at + 25].copy_from_slice(&107u32.to_le_bytes());
    assert!(matches!(open(&bad), Err(Error::DType(s)) if s.contains("107") && s.contains("111")));
    // Trailing payload, zero-padded end, and non-zero padding.
    let mut tail = good.clone();
    tail.extend_from_slice(b"powershell -w hidden");
    rejected(&tail);
    let mut padded = good.clone();
    padded.resize(good.len().next_multiple_of(64), 0);
    assert!(open(&padded).is_ok());
    padded.push(0);
    rejected(&padded);
    let mut dirty = good.clone();
    dirty[good.len() - 19] = 1;
    rejected(&dirty);
}
