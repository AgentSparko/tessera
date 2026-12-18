//! Unit tests for Qwen4 host PLE loading.

use super::ple::{PleCache, check_ple_opts, ple_table, split_ngram_parts};
use serde_json::{Value, json};
use std::path::Path;
use tessera_bundle_core::testing::St;
use tessera_engine::qwen4_exp::Ple;
use tessera_engine::{PleConfig, PleRowFormat, PleShard, PleStore, PleTable};
use tessera_exlr8::manifest_ple;

const BASE: &str = "model.language_model.layers.1.ple.ple_embedding";
const BASES: [&str; 2] = [BASE, "model.layers.1.ple.ple_embedding"];

fn cfg(dim: u64) -> Ple {
    Ple {
        layers: vec![1],
        dim,
        window: 4,
        dilation: 3,
        heads: 2,
        seed: 42,
        ngram_vocab_size_base: 7,
    }
}

fn sname(i: usize) -> String {
    format!("{BASE}.ngram_embedding.shard_{i}.weight")
}

type Out = Result<(Vec<PleShard>, PleRowFormat, usize), Box<dyn std::error::Error + Send + Sync>>;

fn load(dir: &Path, opts: &[String], c: &Ple, parts: Option<usize>) -> Out {
    ple_table(dir, &mut PleCache::default(), opts, 1, c, BASES, parts)
}

fn write_u8(path: &Path, (f, d): (&str, &str), name: &str, stride: usize, rows: &[(u8, u16)]) {
    let m = [("ple_row_format", f), ("ple_row_dim", d)]
        .into_iter()
        .filter(|(_, v)| !v.is_empty())
        .map(|(k, v)| (k.into(), json!(v)))
        .collect();
    let mut st = St::default();
    st.meta(Value::Object(m));
    if rows.is_empty() {
        st.zeros(name, "U8", &[2, stride]);
    } else {
        let raw: Vec<u8> = rows
            .iter()
            .flat_map(|&(b, sc)| std::iter::repeat_n(b, stride - 2).chain(sc.to_le_bytes()))
            .collect();
        st.raw(name, "U8", &[rows.len(), stride], &raw);
    }
    st.write(path);
}

fn decode_all(shards: Vec<PleShard>, format: PleRowFormat, dim: usize) -> Vec<f32> {
    let rows = shards.iter().map(|s| s.rows as i64).sum();
    let tbl = PleTable {
        shards,
        format,
        multipliers: Vec::new(),
        offsets: vec![0],
        vocab_sizes: vec![rows],
        token_map: None,
        row_dim: None,
        cache_rows: None,
        trellis: None,
    };
    let mut st = PleStore::open(PleConfig::single(tbl, 0, dim, 16)).unwrap();
    st.check_extent().unwrap();
    let toks: Vec<u32> = (0..rows as u32).collect();
    st.fill_tokens(&toks, toks.len())
        .unwrap()
        .floats()
        .unwrap()
        .to_vec()
}

#[test]
fn sharded_ple_tables() {
    use PleRowFormat::{Bf16, Fp8, Fp8RowScale as F8r, Nf4RowScale as Nf4};
    let c = cfg(8);
    let parts = [
        (r#"{"text_config":{"split_ngram_parts":3}}"#, Some(3)),
        (r#"{"split_ngram_parts":2}"#, Some(2)),
        (r#"{}"#, None),
    ];
    for (j, w) in parts {
        assert_eq!(split_ngram_parts(j).unwrap(), w);
    }
    assert!(split_ngram_parts(r#"{"split_ngram_parts":0}"#).is_err());

    let dir = tessera_testkit::Scratch::new("qwen4-ple");
    let (pa, pb) = (dir.join("a.safetensors"), dir.join("b.safetensors"));
    let (s0, s1, s2) = (sname(0), sname(1), sname(2));
    St::default().zeros(&s2, "BF16", &[3, 4]).write(&pa);
    St::default()
        .zeros(&s1, "BF16", &[2, 4])
        .zeros(&s0, "BF16", &[4, 4])
        .write(&pb);
    let mut cache = PleCache::default();
    let (sh, fmt, dim) = ple_table(&dir, &mut cache, &[], 1, &c, BASES, Some(3)).unwrap();
    assert_eq!(
        (fmt, dim, sh.len(), sh[0].rows, sh[1].rows, sh[2].rows),
        (Bf16, 4, 3, 4, 2, 3)
    );
    assert_eq!((&sh[0].path, &sh[1].path, &sh[2].path), (&pb, &pb, &pa));
    assert!(ple_table(&dir, &mut cache, &[], 1, &c, BASES, Some(4)).is_err());
    let _ = std::fs::remove_file(&pb);

    let psc = format!("{BASE}.ngram_embedding.weight_scale");
    St::default()
        .zeros(&s1, "F8_E4M3", &[2, 4])
        .zeros(&s0, "F8_E4M3", &[3, 4])
        .f32(&psc, &[1], &[0.5])
        .write(&pa);
    let (sh, fmt, _) = load(&dir, &[], &c, Some(2)).unwrap();
    assert_eq!(
        (fmt, sh[0].fp8_scale, sh[1].fp8_scale),
        (Fp8(0.5), None, None)
    );

    let sc0 = format!("{BASE}.ngram_embedding.shard_0.weight_scale");
    let sc1 = format!("{BASE}.ngram_embedding.shard_1.weight_scale_inv");
    St::default()
        .zeros(&s0, "F8_E4M3", &[2, 4])
        .zeros(&s1, "F8_E4M3", &[2, 4])
        .f32(&sc0, &[1], &[0.25])
        .f32(&sc1, &[], &[0.75])
        .write(&pa);
    let (sh, fmt, _) = load(&dir, &[], &c, Some(2)).unwrap();
    assert_eq!(
        (fmt, sh[0].fp8_scale, sh[1].fp8_scale),
        (Fp8(0.25), Some(0.25), Some(0.75))
    );

    St::default()
        .zeros(&s0, "BF16", &[2, 4])
        .zeros(&s2, "BF16", &[2, 4])
        .write(&pa);
    assert!(load(&dir, &[], &c, None).is_err());

    let p = dir.join("ple");
    std::fs::create_dir_all(&p).unwrap();
    let (b, m) = (p.join("exlr8-ple-L001.bin"), p.join("exlr8-ple-L001.json"));
    let run = |n, js: &str| {
        std::fs::write(&b, vec![0u8; n]).unwrap();
        let _ = if js.is_empty() {
            std::fs::remove_file(&m)
        } else {
            std::fs::write(&m, js)
        };
        load(&dir, &[], &c, None)
    };
    let pad = r#"{"dim":4,"dtype":"nf4_row","row_bytes":6}"#;
    for (n, js, wf, wr) in [
        (16, "", Bf16, 2),
        (16, r#"{"dim":4}"#, Bf16, 2),
        (12, r#"{"dim":4,"dtype":"nf4_row"}"#, Nf4 { stride: 4 }, 3),
        (12, pad, Nf4 { stride: 6 }, 2),
        (12, r#"{"dim":4,"dtype":"fp8","scale":0.25}"#, Fp8(0.25), 3),
        (12, r#"{"dim":4,"dtype":"fp8_row"}"#, F8r { stride: 6 }, 2),
    ] {
        let (sh, fmt, dim) = run(n, js).unwrap();
        assert_eq!((fmt, dim, sh[0].rows), (wf, 4, wr));
    }
    for (n, js) in [
        (12, r#"{"dim":4,"dtype":"bogus"}"#),
        (12, r#"{"dim":3,"dtype":"nf4_row"}"#),
        (12, r#"{"dim":4,"dtype":"nf4_row","row_bytes":3}"#),
        (12, r#"{"dim":4,"dtype":"fp8"}"#),
        (12, r#"{"dim":4,"dtype":"fp8","scale":0.0}"#),
        (12, r#"{"dim":4,"dtype":"bf16","row_bytes":10}"#),
        (5, r#"{"dim":4,"dtype":"nf4_row"}"#),
    ] {
        assert!(run(n, js).is_err(), "{js}");
    }
}

fn check_bad_u8(dir: &Path, c: &Ple) {
    let (s0, s1, s2) = (sname(0), sname(1), sname(2));
    let (fm, nm) = (("fp8_row", "128"), ("nf4_row", "128"));
    let bad = tessera_testkit::Scratch::new("qwen4-ple-bad");
    let (ba, bb) = (bad.join("a.safetensors"), bad.join("b.safetensors"));
    let max_dim = usize::MAX.to_string();
    for (meta, stride) in [
        (fm, 128),
        (fm, 132),
        (nm, 64),
        (nm, 68),
        (("", "128"), 130),
        (("int4", "128"), 130),
        (("fp8_row", ""), 130),
        (("fp8_row", "0"), 2),
        (("fp8_row", max_dim.as_str()), 1),
        (("nf4_row", "127"), 66),
    ] {
        write_u8(&ba, meta, &s0, stride, &[]);
        assert!(load(&bad, &[], c, None).is_err());
    }
    write_u8(&ba, fm, &s0, 130, &[]);
    write_u8(&bb, nm, &s1, 66, &[]);
    assert!(load(&bad, &[], c, None).is_err());
    write_u8(&bb, fm, &s2, 130, &[]);
    assert!(load(&bad, &[], c, None).is_err());
    assert!(check_ple_opts(dir, &["missing".into()]).is_err());
    std::fs::create_dir_all(dir.join("ple/empty")).unwrap();
    std::fs::write(dir.join("ple/empty/note.json"), "{}").unwrap();
    assert!(check_ple_opts(dir, &["empty".into()]).is_err());
}

#[test]
fn u8_sharded_ple() {
    use PleRowFormat::{Fp8RowScale as F8r, Nf4RowScale as Nf4};
    let (c, (s0, s1)) = (cfg(256), (sname(0), sname(1)));
    let dir = tessera_testkit::Scratch::new("qwen4-ple-u8");
    St::default()
        .zeros(&s0, "BF16", &[2, 128])
        .write(&dir.join("root.safetensors"));
    let (fm, nm) = (("fp8_row", "128"), ("nf4_row", "128"));
    let (r0, r1) = (
        [(0x38, 0x4000), (0x40, 0x3F00)],
        [(0xB8, 0x4000), (0x40, 0x4000)],
    );
    let (q0, q1) = (
        [(0xF0, 0x4000), (0x7F, 0x3F00)],
        [(0x0F, 0x4000), (0xFF, 0x3F00)],
    );
    write_u8(&dir.join("ple/p0.safetensors"), fm, &s0, 130, &r0);
    write_u8(&dir.join("ple/p1.safetensors"), fm, &s1, 130, &r1);
    write_u8(&dir.join("ple/small/s0.safetensors"), nm, &s0, 66, &q0);
    write_u8(&dir.join("ple/small/s1.safetensors"), nm, &s1, 66, &q1);

    let (sh, fmt, dim) = load(&dir, &[], &c, Some(2)).unwrap();
    assert_eq!((fmt, dim, sh.len()), (F8r { stride: 130 }, 128, 2));
    let w: Vec<f32> = [2.0, 1.0, -2.0, 4.0]
        .into_iter()
        .flat_map(|v| std::iter::repeat_n(v, 128))
        .collect();
    assert_eq!(decode_all(sh, fmt, dim), w);

    std::fs::create_dir_all(dir.join("manifests")).unwrap();
    std::fs::write(
        dir.join("manifests/exlr8-manifest-s.json"),
        r#"{"ple":"small"}"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("manifests/exlr8-manifest-a.json"),
        r#"{"ple":["small"]}"#,
    )
    .unwrap();
    let opts = manifest_ple(&dir, Some("s")).unwrap();
    assert_eq!(opts, ["small"]);
    assert_eq!(manifest_ple(&dir, Some("a")).unwrap(), opts);
    check_ple_opts(&dir, &opts).unwrap();
    let (sh, fmt, dim) = load(&dir, &opts, &c, Some(2)).unwrap();
    assert_eq!((fmt, dim, sh.len()), (Nf4 { stride: 66 }, 128, 2));
    let w: Vec<f32> = [(-2.0, 2.0), (0.5, 0.0), (2.0, -2.0), (0.5, 0.5)]
        .into_iter()
        .flat_map(|p| std::iter::repeat_n(p, 64))
        .flat_map(|(a, b)| [a, b])
        .collect();
    assert_eq!(decode_all(sh, fmt, dim), w);
    check_bad_u8(&dir, &c);
}
