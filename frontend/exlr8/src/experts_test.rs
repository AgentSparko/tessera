use crate::Release;
use crate::testing::{
    Entry, Tensor, f16t, f32t, flip_tensor_byte, floats, halves, i64s, opened, ramp, record, refs,
    u64s, write, write_manifest, write_meta, xxh64,
};
use std::path::Path;
use tessera_checkpoint::{File, Offer, Stored};
use tessera_engine::storage::Form;
use tessera_engine::trellis;

const ENDS: [&str; 6] = [
    "gate.su_block",
    "up.su_block",
    "down.sv_block",
    "gate.svh",
    "up.svh",
    "down.suh",
];

fn put(dir: &Path, rel: &str, tensors: &[Tensor]) {
    write(&dir.join(rel), tensors);
}
fn put_vocab(dir: &Path) {
    let t = [f32t("norm.weight", &[1.0])];
    put(dir, "dense/exlr8-vocab.safetensors", &t);
}
fn put_l1(dir: &Path, tag: &str, entries: &[Entry]) {
    let p = format!("experts/exlr8-layer-001.{tag}.safetensors");
    put(dir, &p, &refs(entries));
}
fn write_layer(dir: &Path, layer: usize, widths: &[u32], suffix: &str) {
    write_layer_projs(dir, layer, widths, suffix, true);
}

pub(crate) fn write_layer_projs(dir: &Path, layer: usize, ks: &[u32], suffix: &str, gated: bool) {
    let projs = &["gate", "up", "down"][usize::from(!gated)..];
    let ends: Vec<&str> = ENDS
        .into_iter()
        .filter(|e| gated || !e.starts_with("gate"))
        .collect();
    let np = projs.len();
    let signs: Vec<u8> = (0..128)
        .map(|i| if i % 3 == 0 { 0xFF } else { 1 })
        .collect();
    let mut owned: Vec<Entry> = Vec::new();
    for &k in ks {
        let n = 128 * 128 * k as usize / 8;
        let (set, one) = (ramp(2 * n, 3 + k as usize), ramp(n, 7 + k as usize));
        let mut names = Vec::new();
        for &p in projs {
            names.push(codes(format!("trellis.{p}{suffix}"), &set));
            if k >= 3 {
                names.push(codes(format!("shared.trellis.{p}{suffix}"), &one));
            }
        }
        let path = dir.join(format!("experts/exlr8-layer-{layer:03}.k{k}.safetensors"));
        write(&path, &refs(&names));
        let code_file = File::open(&path).unwrap();
        let (mut vecs, mut svecs) = (Vec::with_capacity(2 * np), Vec::with_capacity(2 * np));
        for (i, end) in ends.iter().enumerate() {
            let width = if i < np { 1 } else { 128 };
            let bytes = halves(&vec![k as f32 + 0.5 * (i + 1) as f32; 2 * width]);
            owned.push((format!("k{k}.{end}"), "F16", vec![2, width], bytes.clone()));
            vecs.push(bytes);
            if k >= 3 {
                let sk = format!("shared.k{k}.{end}");
                let sb = halves(&vec![k as f32 * 2.0; width]);
                owned.push((sk, "F16", vec![1, width], sb.clone()));
                svecs.push(sb);
            }
        }
        let (mut r_idx, mut r_ck) = (Vec::new(), Vec::new());
        for j in 0..2 {
            for (p_idx, p) in projs.iter().enumerate() {
                let key = format!("trellis.{p}{suffix}");
                let (a, _) = code_file.data_range(&key).unwrap();
                r_idx.extend([(a + (j * n) as u64) as i64, n as i64]);
                let raw = &set[j * n..(j + 1) * n];
                let chan = &vecs[np + p_idx][j * 256..(j + 1) * 256];
                r_ck.push(xxh64(&[raw, chan, &vecs[p_idx][j * 2..(j + 1) * 2]]));
            }
        }
        let idx = format!("k{k}.index");
        owned.push((idx, "I64", vec![2, np, 1, 2], i64s(&r_idx)));
        owned.push((format!("k{k}.checksum"), "U64", vec![2, np, 1], u64s(&r_ck)));
        if k >= 3 {
            let (mut s_idx, mut s_ck) = (Vec::new(), Vec::new());
            for (p_idx, p) in projs.iter().enumerate() {
                let key = format!("shared.trellis.{p}{suffix}");
                let (a, _) = code_file.data_range(&key).unwrap();
                s_idx.extend([a as i64, n as i64]);
                s_ck.push(xxh64(&[&one, &svecs[np + p_idx], &svecs[p_idx]]));
            }
            let idx = format!("shared.k{k}.index");
            let sum = format!("shared.k{k}.checksum");
            owned.push((idx, "I64", vec![1, np, 1, 2], i64s(&s_idx)));
            owned.push((sum, "U64", vec![1, np, 1], u64s(&s_ck)));
        }
    }
    let mut index: Vec<Tensor> = vec![
        ("signs.in", "I8", vec![128], signs.clone()),
        ("signs.out", "I8", vec![128], signs),
    ];
    index.extend(refs(&owned));
    let path = format!("experts/exlr8-layer-{layer:03}.index.safetensors");
    put(dir, &path, &index);
}

pub(crate) fn write_dense_stubs(dir: &Path, layers: usize) {
    let norm = || ("norm.weight", "F32", vec![1], floats(&[1.0]));
    put(dir, "dense/exlr8-vocab.safetensors", &[norm()]);
    for l in 0..layers {
        let path = format!("dense/exlr8-dense-{l:03}.safetensors");
        put(dir, &path, &[norm()]);
    }
}

/// Flat U8 trellis codes.
fn codes(name: String, bytes: &[u8]) -> Entry {
    (name, "U8", vec![bytes.len()], bytes.to_vec())
}

pub(crate) fn form_name(release: &Release, name: &str) -> &'static str {
    let slices = release.slices();
    match slices.iter().find(|s| s.name == name).map(|s| s.stored) {
        Some(Stored::Form(f)) => f.name(),
        other => panic!("{name}: expected form, got {other:?}"),
    }
}

fn check_single_width(dir: &Path) {
    write_dense_stubs(dir, 2);
    write_layer(dir, 1, &[3], "");
    let release = opened(dir).width(3);
    let at = "model.layers.1.mlp.";
    let gate = format!("{at}experts.gate.weight");
    let offered = release.slices().into_iter().find(|s| s.name == gate);
    assert_eq!(offered.unwrap().shape, [2, 128, 128]);
    let read = |name: &str| release.floats(&format!("{at}{name}")).unwrap();
    let su = read("experts.gate.su");
    assert_eq!((su.len(), su[0], su[128]), (256, 3.5, 3.5));
    assert_eq!(read("experts.down.sv")[200], 4.5);
    // The shared expert's input scales carry the signs.
    let shared = read("shared_experts.gate_proj.suh");
    assert_eq!((shared[0], shared[1]), (-6.0, 6.0));
    let shared_gate = format!("{at}shared_experts.gate_proj.weight");
    let file = release.packed(&shared_gate, None).unwrap();
    let parts = trellis::TRELLIS_K3_ROT.split(&file).unwrap();
    assert_eq!(parts[1][..8], floats(&[-6.0, 6.0]));
    let set = ramp(2 * 128 * 128 * 3 / 8, 6);
    let name = format!("{at}experts.down.weight");
    let down = release.packed(&name, None).unwrap();
    assert_eq!(down, trellis::packed(128, 128, trellis::INPUT_SIDE, &set));
    let second = release.packed_share(&name, (1, 1)).unwrap();
    let k3 = trellis::form_for(3, trellis::Codebook::Mcg).unwrap();
    assert_eq!(Some(second), k3.share(&down, [1, 2, 128 * 128], [1, 1]));
    // The shared expert is not a set: it reads whole.
    assert_eq!(release.packed_share(&shared_gate, (0, 64)).unwrap(), file);
    // A `.mul1` suffix selects mul1 forms for the same bytes.
    write_layer(dir, 1, &[3], ".mul1");
    let release = opened(dir).width(3);
    assert_eq!(form_name(&release, &name), "trellis_k3_mul1");
    assert_eq!(release.packed(&name, None).unwrap(), down);
}

fn check_axis_slicing(dir: &Path) {
    let big = dir.join("ffn");
    write(&big.join("dense/exlr8-vocab.safetensors"), &[]);
    let idx = vec![
        ("signs.in", "I8", vec![128], vec![1u8; 128]),
        f16t("k3.gate.svh", &[2, 256], &[1.0; 512]),
    ];
    write(&big.join("experts/exlr8-layer-001.index.safetensors"), &idx);
    let big_set = ramp(2 * 128 * 256 * 3 / 8, 13);
    let k3_path = big.join("experts/exlr8-layer-001.k3.safetensors");
    let both = [
        codes("trellis.gate".into(), &big_set),
        codes("trellis.down".into(), &big_set),
    ];
    write(&k3_path, &refs(&both));
    let brel = opened(&big).width(3);
    let bg = "model.layers.1.mlp.experts.gate.weight";
    let bd = "model.layers.1.mlp.experts.down.weight";
    let gw = brel.packed(bg, None).unwrap();
    let dw = brel.packed(bd, None).unwrap();
    let k3 = trellis::form_for(3, trellis::Codebook::Mcg).unwrap();
    let ax = |n, a| Some(brel.packed_axis(n, a, (128, 128)).unwrap());
    let axes = |n, a| Some(brel.packed_axes(n, (1, 1), (a, 128, 128)).unwrap());
    assert_eq!(ax(bg, 1), k3.share(&gw, [2, 256, 128], [128, 128]));
    assert_eq!(ax(bd, 2), k3.share(&dw, [2 * 128, 256, 1], [128, 128]));
    let gw_e1 = k3.share(&gw, [1, 2, 256 * 128], [1, 1]).unwrap();
    let dw_e1 = k3.share(&dw, [1, 2, 128 * 256], [1, 1]).unwrap();
    assert_eq!(axes(bg, 1), k3.share(&gw_e1, [1, 256, 128], [128, 128]));
    assert_eq!(axes(bd, 2), k3.share(&dw_e1, [128, 256, 1], [128, 128]));
    // Sparse zero-filled experts fail closed under TP slicing.
    let mut sparse = big_set;
    let half = sparse.len() / 2;
    sparse[half..].fill(0);
    write(&k3_path, &refs(&[codes("trellis.gate".into(), &sparse)]));
    let srel = opened(&big).width(3);
    assert!(srel.packed_axis(bg, 1, (0, 128)).is_err());
}
fn check_manifest_widths(dir: &Path) {
    write_dense_stubs(dir, 3);
    write_layer(dir, 1, &[2, 3, 4], ".mul1");
    write_layer(dir, 2, &[3], ".mul1");
    let bit200 = r#"{"format":"exlr8-v2-manifest","layers":{"1":{"gate":[[2,2],[2,2]],"up":[[2,2],[2,2]],"down":[2,2],"shared":{"gate":[4,4],"up":[4,4],"down":4}},"2":{"gate":[[3,3],[3,3]],"up":[[3,3],[3,3]],"down":[3,3],"shared":{"gate":[3,3],"up":[3,3],"down":3}}}}"#;
    write_manifest(dir, "bit200", bit200);
    // Calling `.width(3)` after `.manifest()` must not clobber manifest widths.
    let r = opened(dir).manifest("bit200").unwrap().width(3);
    let l1 = "model.layers.1.mlp.";
    let forms = |r: &Release, want: &[(u8, &str, &str)]| {
        for &(l, s, f) in want {
            let name = format!("model.layers.{l}.mlp.{s}.weight");
            assert_eq!(form_name(r, &name), f, "{name}");
        }
    };
    let r_want = [
        (1, "experts.gate", "trellis_k2_mul1"),
        (1, "experts.down", "trellis_k2_mul1"),
        (1, "shared_experts.gate_proj", "trellis_k4_mul1_rot"),
        (2, "experts.gate", "trellis_k3_mul1"),
        (2, "shared_experts.down_proj", "trellis_k3_mul1_rot"),
    ];
    forms(&r, &r_want);
    assert_eq!(r.floats(&format!("{l1}experts.gate.su")).unwrap()[0], 2.5);
    let suh = r.floats(&format!("{l1}shared_experts.gate_proj.suh"));
    assert_eq!(suh.unwrap()[0], -8.0);
    let k2_set = ramp(2 * 128 * 128 * 2 / 8, 5);
    let got_g = r.packed(&format!("{l1}experts.gate.weight"), None).unwrap();
    assert_eq!(got_g, trellis::packed(128, 128, 1, &k2_set));
    // Mixed projection widths on one layer, shared omitted.
    let mixed = r#"{"layers": {"1": {"gate": [[2, 2]], "up": [[2, 2]], "down": [3, 3]}}}"#;
    write_manifest(dir, "mixed", mixed);
    let m = opened(dir).manifest("mixed").unwrap();
    let m_want = [
        (1, "experts.gate", "trellis_k2_mul1"),
        (1, "experts.down", "trellis_k3_mul1"),
        (1, "shared_experts.gate_proj", "trellis_k3_mul1_rot"),
    ];
    forms(&m, &m_want);
    assert_eq!(m.floats(&format!("{l1}experts.gate.su")).unwrap()[0], 2.5);
    assert_eq!(m.floats(&format!("{l1}experts.down.sv")).unwrap()[0], 4.5);
    // Fallback without manifest uses `.width(k)` and `k.max(3)` for shared.
    let fb = opened(dir).width(2);
    let fb_want = [
        (1, "experts.gate", "trellis_k2_mul1"),
        (1, "shared_experts.gate_proj", "trellis_k3_mul1_rot"),
    ];
    forms(&fb, &fb_want);
    // Mixed widths inside one tensor fail closed with an error.
    write_manifest(dir, "bad", r#"{"layers": {"1": {"gate": [[2, 3]]}}}"#);
    let err = opened(dir).manifest("bad").err().unwrap();
    assert!(err.to_string().contains("mixed widths"));
}

fn write_latent_index(dir: &Path, tags: &[(&str, f32)], shared_tag: &str, shared_ffn: usize) {
    let mk = |n, m| (0..n).map(|i| if i % m == 0 { 0xFF } else { 1 }).collect();
    let (rs, ss): (Vec<u8>, Vec<u8>) = (mk(128, 2), mk(256, 3));
    let mut index: Vec<Tensor> = vec![
        ("signs.in", "I8", vec![128], rs.clone()),
        ("signs.out", "I8", vec![128], rs),
        ("shared.signs.in", "I8", vec![256], ss.clone()),
        ("shared.signs.out", "I8", vec![256], ss),
    ];
    let mut owned: Vec<Entry> = Vec::new();
    for (i, end) in ENDS.iter().enumerate() {
        let (rw, sw) = if i < 3 { (1, 2) } else { (128, shared_ffn) };
        for &(rtag, rval) in tags {
            let bytes = halves(&vec![rval; 2 * rw]);
            owned.push((format!("{rtag}.{end}"), "F16", vec![2, rw], bytes));
        }
        let (name, bytes) = (format!("shared.{shared_tag}.{end}"), halves(&vec![2.5; sw]));
        owned.push((name, "F16", vec![1, sw], bytes));
    }
    index.extend(refs(&owned));
    put(dir, "experts/exlr8-layer-001.index.safetensors", &index);
}
fn check_latent_moe(dir: &Path) {
    let lm = "model.layers.";
    put_vocab(dir);
    let (n0, n1) = (format!("{lm}0.norm.weight"), format!("{lm}1.norm.weight"));
    let ns = [f32t(&n0, &[1.0]), f32t(&n1, &[2.0])];
    put(dir, "dense/exlr8-dense.safetensors", &ns);
    write_latent_index(dir, &[("k4", 1.5)], "k4", 128);
    let (rset, sone) = (ramp(2 * 8192, 5), ramp(16384, 9));
    let mut names = Vec::new();
    for proj in ["gate", "up", "down"] {
        names.push(codes(format!("trellis.{proj}"), &rset));
        names.push(codes(format!("shared.trellis.{proj}"), &sone));
    }
    put(dir, "experts/exlr8-layer-001.k4.safetensors", &refs(&names));
    let rel = opened(dir).width(4);
    let slices = rel.slices();
    let shape = |n: &str| slices.iter().find(|s| s.name == n).unwrap().shape.clone();
    let at = "model.layers.1.mlp.";
    assert_eq!(shape(&format!("{at}experts.gate.weight")), [2, 128, 128]);
    let sg = format!("{at}shared_experts.gate_proj.weight");
    assert_eq!(shape(&sg), [128, 256]);
    for s in ["gate_proj.suh", "down_proj.svh"] {
        let name = format!("{at}shared_experts.{s}");
        assert_eq!(shape(&name), [256]);
        let v = rel.floats(&name).unwrap();
        assert_eq!((v.len(), v[0], v[1]), (256, -2.5, 2.5), "{s}");
    }
}
/// One whole-tensor file, and a width for each expert.
fn check_mixed_widths(dir: &Path) {
    let scale = "model.layers.0.attn.q_proj.scale";
    put(dir, "model-nonexperts.safetensors", &[f32t(scale, &[7.0])]);
    write_layer(dir, 0, &[2, 3, 4], "");
    assert!(crate::is_release(dir));
    let mix =
        r#"{"layers": {"0": {"gate": [[3, 3], [2, 2]], "up": [[4, 4], [4, 4]], "down": [3, 2]}}}"#;
    write_manifest(dir, "mix", mix);
    let r = opened(dir).manifest("mix").unwrap();
    assert_eq!(r.floats(scale).unwrap(), [7.0]);
    let at = "model.layers.0.mlp.experts.";
    assert_eq!(form_name(&r, &format!("{at}up.weight")), "trellis_k4");
    let su = r.floats(&format!("{at}gate.su")).unwrap();
    assert_eq!((su[0], su[128]), (3.5, 2.5));
    let sv = r.floats(&format!("{at}down.sv")).unwrap();
    assert_eq!((sv[0], sv[128]), (4.5, 3.5));
    let mix = trellis::mixed_for(trellis::Codebook::Mcg).unwrap();
    for (p, shape, axis, e1_shape) in [
        ("gate", [2, 128, 128], 1, [1, 128, 128]),
        ("down", [2 * 128, 128, 1], 2, [128, 128, 1]),
    ] {
        let name = format!("{at}{p}.weight");
        assert_eq!(form_name(&r, &name), "trellis_mix");
        let set = r.packed(&name, None).unwrap();
        let mut want = Vec::new();
        for (e, k) in [3, 2].into_iter().enumerate() {
            let one = opened(dir).width(k).packed(&name, None).unwrap();
            let form = trellis::form_for(k, trellis::Codebook::Mcg).unwrap();
            let n = 128 * 128;
            want.extend_from_slice(&form.unpack_all(&one)[e * n..(e + 1) * n]);
        }
        assert_eq!(mix.unpack_all(&set), want, "{p}");
        let second = r.packed_share(&name, (1, 1)).unwrap();
        assert_eq!(Some(second), mix.share(&set, [1, 2, 128 * 128], [1, 1]));
        let inner = r.packed_axis(&name, axis, (0, 128)).unwrap();
        assert_eq!(Some(inner), mix.share(&set, shape, [0, 128]), "{p}");
        let grid = r.packed_axes(&name, (1, 1), (axis, 0, 128)).unwrap();
        let e1 = mix.share(&set, [1, 2, 128 * 128], [1, 1]).unwrap();
        assert_eq!(Some(grid), mix.share(&e1, e1_shape, [0, 128]), "{p}");
    }
    write_manifest(dir, "short", r#"{"layers": {"0": {"down": [3, 2, 4]}}}"#);
    let short = opened(dir).manifest("short").unwrap();
    assert!(short.packed(&format!("{at}down.weight"), None).is_err());
}
/// Reports missing codes files when an expert index exists alone.
fn check_missing_codes(dir: &Path) {
    write_dense_stubs(dir, 1);
    let idx = vec![
        ("signs.in", "I8", vec![128], vec![1u8; 128]),
        f16t("k3.gate.svh", &[2, 128], &[1.0; 256]),
    ];
    put(dir, "experts/exlr8-layer-078.index.safetensors", &idx);
    let rel = opened(dir).width(3);
    assert_eq!(rel.origin().as_deref(), Some(dir.to_str().unwrap()));
    assert!(rel.slices().iter().all(|s| !s.name.contains("layers.78.")));
    let want = "layer 78: experts/exlr8-layer-078.index.safetensors has no experts/exlr8-layer-078.k3.safetensors";
    assert_eq!(rel.notes(), [want]);
}
/// Overlay overrides apply to routed, mixed and shared experts.
fn check_overlay_experts(dir: &Path) {
    write_dense_stubs(dir, 2);
    write_layer(dir, 1, &[2, 3, 4], ".mul1");
    let mjson = r#"{"format": "exlr8-v4-manifest", "name": "ov", "layers": {"1": {"gate": [[3, 3], [2, 2]], "up": [[4, 4], [4, 4]], "down": [3, 2], "shared": {"gate": [4, 4], "up": [4, 4], "down": 4}}}}"#;
    let meta = [("format", "exlr8-v4-manifest"), ("manifest", mjson)];
    let path = |n: &str| dir.join(format!("manifests/exlr8-manifest-{n}.safetensors"));
    let ovs = [
        f16t("experts.L001.k3.gate.su_block", &[2, 1], &[9.0, 9.0]),
        f16t("experts.L001.k2.gate.su_block", &[2, 1], &[7.0, 7.0]),
        f16t("experts.L001.k4.up.svh", &[2, 128], &[11.0; 256]),
        f16t("experts.L001.k3.down.suh", &[2, 128], &[13.0; 256]),
        f16t("experts.L001.k2.down.sv_block", &[2, 1], &[15.0, 15.0]),
        f16t("experts.L001.shared.k4.gate.su_block", &[1, 1], &[17.0]),
        f16t("experts.L001.shared.k4.gate.svh", &[1, 128], &[19.0; 128]),
    ];
    write_meta(&path("ov"), &meta, &ovs);
    let r = opened(dir).manifest("ov").unwrap();
    let at = "model.layers.1.mlp.";
    let read = |s: &str| r.floats(&format!("{at}{s}")).unwrap();
    let checks = [
        ("experts.gate.su", 9.0, 7.0),
        ("experts.up.sv", 11.0, 11.0),
        ("experts.down.su", 13.0, 5.0),
        ("experts.down.sv", 4.5, 15.0),
    ];
    for (k, a, b) in checks {
        let v = read(k);
        assert_eq!((v[0], v[128]), (a, b), "{k}");
    }
    let s_suh = read("shared_experts.gate_proj.suh");
    assert_eq!((s_suh[0], s_suh[1]), (-17.0, 17.0));
    assert_eq!(read("shared_experts.gate_proj.svh")[0], 19.0);
    // Shared rotated packed bytes carry the overridden suh and svh.
    let s_gate = format!("{at}shared_experts.gate_proj.weight");
    let packed = r.packed(&s_gate, None).unwrap();
    let form = trellis::turned_for(4, trellis::Codebook::Mul1).unwrap();
    let parts = form.split(&packed).unwrap();
    assert_eq!(parts[1][..8], floats(&[-17.0, 17.0]));
    assert_eq!(parts[2][..8], floats(&[19.0, 19.0]));
    let ne = "not an eligible expert side vector";
    let g = "experts.L001.k4.gate.svh";
    let h256 = halves(&[1.0; 256]);
    let nan = [0x00, 0x7E].repeat(256);
    let bad = [
        ("experts.L001.signs.in", "I8", vec![128], vec![1; 128], ne),
        ("experts.L001.k4.checksum", "U64", vec![1], vec![0; 8], ne),
        ("experts.L001.k4.gate.bad", "F16", vec![2, 128], h256, ne),
        (g, "F16", vec![2, 64], halves(&[1.0; 128]), "expected"),
        (g, "F32", vec![2, 128], floats(&[1.0; 256]), "expected"),
        (g, "F16", vec![2, 128], nan, "non-finite"),
    ];
    for (i, (k, dt, sh, b, want)) in bad.iter().enumerate() {
        let name = format!("bad{i}");
        write_meta(&path(&name), &meta, &[(k, dt, sh.clone(), b.clone())]);
        let err = opened(dir).manifest(&name).err().expect(k);
        assert!(err.to_string().contains(want), "{k}: {err}");
    }
    // Corrupting unselected expert 1 in k3 leaves mixed gate valid.
    let k3_path = dir.join("experts/exlr8-layer-001.k3.safetensors");
    let k3f = File::open(&k3_path).unwrap();
    let (k3_a, k3_b) = k3f.data_range("trellis.gate.mul1").unwrap();
    let mut k3_bytes = std::fs::read(&k3_path).unwrap();
    k3_bytes[((k3_a + k3_b) / 2) as usize] ^= 0x01;
    std::fs::write(&k3_path, &k3_bytes).unwrap();
    let su = format!("{at}experts.gate.su");
    let gate = format!("{at}experts.gate.weight");
    let ok_mixed = opened(dir).manifest("ov").unwrap();
    assert!(ok_mixed.floats(&su).is_ok() && ok_mixed.packed(&gate, None).is_ok());
    // Corrupted selected base codes fail before serving overridden vectors.
    let has_ck =
        |e: tessera_checkpoint::Error| assert!(e.to_string().contains("base checksum"), "{e}");
    flip_tensor_byte(&k3_path, "trellis.gate.mul1");
    let bad_routed = opened(dir).manifest("ov").unwrap();
    has_ck(bad_routed.floats(&su).unwrap_err());
    has_ck(bad_routed.packed(&gate, None).unwrap_err());
    let k4_path = dir.join("experts/exlr8-layer-001.k4.safetensors");
    flip_tensor_byte(&k4_path, "shared.trellis.gate.mul1");
    let bad_shared = opened(dir).manifest("ov").unwrap();
    let s_suh = format!("{at}shared_experts.gate_proj.suh");
    has_ck(bad_shared.floats(&s_suh).unwrap_err());
    has_ck(bad_shared.packed(&s_gate, None).unwrap_err());
}
#[test]
fn experts_and_manifests() {
    let dir = tessera_testkit::scratch(&format!("{}-exlr8-experts", std::process::id()));
    check_single_width(&dir.join("single"));
    check_axis_slicing(&dir.join("axis"));
    check_manifest_widths(&dir.join("manifest"));
    check_latent_moe(&dir.join("latent"));
    check_mixed_widths(&dir.join("mixed"));
    check_missing_codes(&dir.join("missing"));
    check_overlay_experts(&dir.join("overlay"));
    crate::release_test::check_shared_layout_diagnostics(&dir.join("diag"));
    std::fs::remove_dir_all(dir).unwrap();
}
/// A lone dense file's common layer stem names the experts.
#[test]
fn single_file_prefix() {
    let dir = tessera_testkit::scratch(&format!("{}-exlr8-single", std::process::id()));
    let lm = "model.language_model.layers.";
    let (norm0, norm1) = (format!("{lm}0.norm.weight"), format!("{lm}1.norm.weight"));
    let mults = format!("{lm}1.ple.ple_embedding.layer_multipliers");
    let ints: Vec<u8> = [3i64, -5, 7].iter().flat_map(|v| v.to_le_bytes()).collect();
    let dense = [
        f32t(&norm0, &[1.0]),
        f32t(&norm1, &[2.0]),
        (&mults, "I64", vec![3], ints),
        f32t("mtp.layers.0.norm.weight", &[3.0]),
    ];
    put(&dir, "dense/exlr8-dense.safetensors", &dense);
    put_vocab(&dir);
    write_layer(&dir, 0, &[3], "");
    let release = opened(&dir).width(3);
    let names: Vec<String> = release.slices().into_iter().map(|s| s.name).collect();
    let gate = format!("{lm}0.mlp.experts.gate.weight");
    assert!(names.contains(&gate), "{names:?}");
    assert_eq!(release.i64s(&mults).unwrap(), [3, -5, 7]);
    assert_eq!(release.floats("mtp.layers.0.norm.weight").unwrap(), [3.0]);
    std::fs::remove_dir_all(dir).unwrap();
}
/// Half-integer routed width (`k1p5`) with distinct shared FFN at `k2`.
#[test]
fn half_width_shared_ffn() {
    for book in ["pmul1x-f16", "pmul1x"] {
        half_width_book(book);
    }
}
/// `half_width_shared_ffn` with codes in `book`.
fn half_width_book(book: &str) {
    let form = |k: &str| format!("trellis_{k}_{}", book.replace('-', "_"));
    let dir = tessera_testkit::scratch(&format!("{}-exlr8-kimi-{book}", std::process::id()));
    let lm = "language_model.model.layers.";
    put_vocab(&dir);
    let ln = format!("{lm}1.input_layernorm.weight");
    put(&dir, "dense/exlr8-dense.safetensors", &[f32t(&ln, &[1.0])]);
    write_latent_index(&dir, &[("k1p5", 1.25), ("k2p5", 1.75)], "k2", 256);
    let write_codes = |tag: &str, pre: &str, bytes: &[u8]| {
        let mut names = Vec::new();
        for p in ["gate", "up", "down"] {
            names.push(codes(format!("{pre}trellis.{p}.{book}"), bytes));
        }
        put_l1(&dir, tag, &names);
    };
    let r1p5 = ramp(2 * 128 * 128 * 3 / 16, 7);
    let r2p5 = ramp(2 * 128 * 128 * 5 / 16, 13);
    let sone = ramp(256 * 256 * 4 / 16, 11);
    write_codes("k1p5", "", &r1p5);
    write_codes("k2p5", "", &r2p5);
    write_codes("k2", "shared.", &sone);
    for (tag, w) in [("k1p5", "1.5"), ("k2p5", "2.5")] {
        let sh = r#""shared":{"gate":2,"up":2,"down":2}"#;
        let json = format!(
            r#"{{"requires":{{"trellis":["{tag} {book}","k2 {book}"]}},"layers":{{"1":{{"gate":{w},"up":{w},"down":{w},{sh}}}}}}}"#
        );
        write_manifest(&dir, tag, &json);
    }
    let bad = format!(r#"{{"requires":{{"trellis":["k9 {book}"]}},"layers":{{}}}}"#);
    write_manifest(&dir, "bad-req", &bad);
    let err = opened(&dir).manifest("bad-req").err().unwrap();
    let need = format!("needs trellis k9 {book}");
    assert!(err.to_string().contains(&need));
    let r = opened(&dir).manifest("k1p5").unwrap();
    let l1 = format!("{lm}1.mlp.");
    let gate = format!("{l1}experts.gate.weight");
    let s_gate = format!("{l1}shared_experts.gate_proj.weight");
    let s_down = format!("{l1}shared_experts.down_proj.weight");
    let slices = r.slices();
    let shape_of = |n: &str| slices.iter().find(|s| s.name == n).expect(n).shape.clone();
    assert_eq!(shape_of(&gate), vec![2, 128, 128]);
    assert_eq!(shape_of(&s_gate), vec![256, 256]);
    assert_eq!(shape_of(&s_down), vec![256, 256]);
    assert_eq!(form_name(&r, &gate), form("k1p5"));
    assert_eq!(form_name(&r, &s_gate), form("k2") + "_rot");
    let w15 = trellis::packed(128, 128, 1, &r1p5);
    assert_eq!(r.packed(&gate, None).unwrap(), w15);
    // Shared payload: header + 16384 codes + suh + svh.
    let sp = r.packed(&s_gate, None).unwrap();
    assert_eq!(sp.len(), trellis::HEAD + sone.len() + 256 * 4);
    assert_eq!(&sp[trellis::HEAD..trellis::HEAD + sone.len()], &sone);
    assert_eq!(r.floats(&format!("{l1}experts.gate.su")).unwrap()[0], 1.25);
    let svh_k = format!("{l1}shared_experts.gate_proj.svh");
    assert_eq!(r.floats(&svh_k).unwrap().len(), 256);
    let r2 = opened(&dir).manifest("k2p5").unwrap();
    assert_eq!(form_name(&r2, &gate), form("k2p5"));
    let w25 = trellis::packed(128, 128, 1, &r2p5);
    assert_eq!(r2.packed(&gate, None).unwrap(), w25);
    // Codes padded to whole bits fail instead of decoding wrong.
    write_codes("k2p5", "", &ramp(2 * 128 * 128 * 8 / 16, 13));
    let padded = opened(&dir).manifest("k2p5").unwrap();
    let err = padded.packed(&gate, None).unwrap_err();
    assert!(err.to_string().contains("natural k2p5 width"), "{err}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn non_gated_experts() {
    let dir = tessera_testkit::scratch(&format!("{}-exlr8-2proj", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let put = |p: &Path, sub: &str, ns: &str| {
        let ts: Vec<_> = ns.split_whitespace().map(|n| f32t(n, &[1.0; 2])).collect();
        write(&p.join(format!("dense/{sub}.safetensors")), &ts);
    };
    let vocab = "tok_embeddings.weight norm.weight output.weight";
    put(&dir, "exlr8-vocab", vocab);
    put(&dir, "exlr8-dense-000", "layers.0.norm.weight");
    write_layer_projs(&dir, 1, &[2, 3, 4], ".mul1", false);
    let mjson = r#"{"format":"exlr8-v4-manifest","layers":{"1":{"up":[[3,3],[2,2]],"down":[3,2],"shared":{"up":[4,4],"down":4}}}}"#;
    let ov = [
        f16t("experts.L001.k3.up.su_block", &[2, 1], &[9.0, 9.0]),
        f16t("experts.L001.shared.k4.down.sv_block", &[1, 1], &[7.0]),
    ];
    let hdr = [("format", "exlr8-v4-manifest"), ("manifest", mjson)];
    let mpath = dir.join("manifests/exlr8-manifest-ng.safetensors");
    write_meta(&mpath, &hdr, &ov);
    let r = opened(&dir).manifest("ng").unwrap();
    let names: Vec<String> = r.slices().into_iter().map(|s| s.name).collect();
    assert!(!names.iter().any(|n| n.contains(".gate")));
    let at = "layers.1.mlp.";
    for k in vocab.split_whitespace() {
        assert!(names.iter().any(|n| n == k), "missing {k}");
    }
    let exp = "experts.up.weight experts.down.weight shared_experts.up_proj.weight shared_experts.down_proj.weight";
    for k in exp.split_whitespace() {
        assert!(names.contains(&format!("{at}{k}")), "missing {k}");
    }
    assert_eq!(r.floats(&format!("{at}experts.up.su")).unwrap()[0], 9.0);
    assert!(r.packed(&format!("{at}experts.up.weight"), None).is_ok());
    let sdown = format!("{at}shared_experts.down_proj.weight");
    assert!(r.packed(&sdown, None).is_ok());
    let k3 = dir.join("experts/exlr8-layer-001.k3.safetensors");
    flip_tensor_byte(&k3, "trellis.up.mul1");
    let bad = opened(&dir).manifest("ng").unwrap();
    assert!(bad.floats(&format!("{at}experts.up.su")).is_err());
    let llm = dir.join("llm");
    let v = "llm.model.embed_tokens.weight llm.model.norm.weight llm.lm_head.weight";
    let d = "llm.model.layers.0.norm.weight llm.model.layers.1.norm.weight";
    put(&llm, "exlr8-vocab", v);
    put(&llm, "exlr8-dense", d);
    put(&llm, "exlr8-extra-perception", "perception.proj.weight");
    write_layer_projs(&llm, 1, &[4], ".mul1", false);
    let km = r#"{"format":"exlr8-v4-manifest","layers":{"1":{"up":[[4],[4]],"down":[4,4],"shared":{"up":[4],"down":4}}}}"#;
    write_manifest(&llm, "k4", km);
    let lr = opened(&llm).manifest("k4").unwrap();
    assert!(lr.notes().is_empty(), "{:?}", lr.notes());
    for k in format!("{v} perception.proj.weight").split_whitespace() {
        assert_eq!(lr.floats(k).unwrap()[0], 1.0, "{k}");
    }
    let up = "llm.model.layers.1.mlp.experts.up.weight";
    assert!(lr.packed(up, None).is_ok());
    std::fs::remove_dir_all(dir).unwrap();
}
/// Dense and routed/shared q7x weights load at each width.
#[test]
fn q7x_widths() {
    let widths = [
        ("k0p75", -103i64, 3u32, "0.75"),
        ("k1", -104, 4, "1"),
        ("k1p25", -105, 5, "1.25"),
    ];
    let dir = tessera_testkit::scratch(&format!("{}-exlr8-q7x", std::process::id()));
    let (ddir, edir, side) = (dir.join("dense"), dir.join("exp"), halves(&[0.5; 128]));
    let mut owned = Vec::new();
    for (i, &(tag, width, k4, _)) in widths.iter().enumerate() {
        let mut rec = record(1, 128, 128, 1);
        rec[24..32].copy_from_slice(&width.to_le_bytes());
        let b = ramp(128 * 128 * k4 as usize / 32, 3 + 2 * i);
        owned.extend([
            (format!("{tag}.record"), "I64", vec![8], rec),
            (format!("{tag}.trellis.q7x"), "U8", vec![1, b.len()], b),
            (format!("{tag}.suh"), "F16", vec![128], side.clone()),
            (format!("{tag}.svh"), "F16", vec![128], side.clone()),
        ]);
    }
    put(&ddir, "dense/exlr8-dense-000.safetensors", &refs(&owned));
    put_vocab(&ddir);
    let rel = opened(&ddir);
    for (i, &(tag, _, k4, _)) in widths.iter().enumerate() {
        let name = format!("model.layers.0.{tag}.weight");
        assert_eq!(form_name(&rel, &name), format!("trellis_{tag}_q7x_rot"));
        let b = ramp(128 * 128 * k4 as usize / 32, 3 + 2 * i);
        let p = trellis::packed(128, 128, 1, &b);
        let whole = [p, side.clone(), side.clone()].concat();
        assert_eq!(rel.packed(&name, None).unwrap(), whole, "{tag}");
    }
    let lm = "language_model.model.layers.";
    put_vocab(&edir);
    let ln = format!("{lm}1.input_layernorm.weight");
    put(&edir, "dense/exlr8-dense.safetensors", &[f32t(&ln, &[1.0])]);
    let idx = [("k0p75", 1.25), ("k1", 1.5), ("k1p25", 1.75)];
    write_latent_index(&edir, &idx, "k1", 256);
    let set = |k4: u32| ramp(2 * 128 * 128 * k4 as usize / 32, 5 + k4 as usize);
    let sh = ramp(256 * 256 * 4 / 32, 11);
    for &(tag, _, k4, w) in &widths {
        let mut names = Vec::new();
        for p in ["gate", "up", "down"] {
            names.push(codes(format!("trellis.{p}.q7x"), &set(k4)));
            if k4 == 4 {
                names.push(codes(format!("shared.trellis.{p}.q7x"), &sh));
            }
        }
        put_l1(&edir, tag, &names);
        let shj = r#""shared":{"gate":1,"up":1,"down":1}"#;
        let j = format!(
            r#"{{"requires":{{"trellis":["{tag} q7x","k1 q7x"]}},"layers":{{"1":{{"gate":{w},"up":{w},"down":{w},{shj}}}}}}}"#
        );
        write_manifest(&edir, tag, &j);
    }
    let gate = format!("{lm}1.mlp.experts.gate.weight");
    let s_gate = format!("{lm}1.mlp.shared_experts.gate_proj.weight");
    for &(tag, _, k4, _) in &widths {
        let r = opened(&edir).manifest(tag).unwrap();
        assert_eq!(form_name(&r, &gate), format!("trellis_{tag}_q7x"));
        assert_eq!(form_name(&r, &s_gate), "trellis_k1_q7x_rot");
        let want = trellis::packed(128, 128, 1, &set(k4));
        assert_eq!(r.packed(&gate, None).unwrap(), want, "{tag}");
        let sp = r.packed(&s_gate, None).unwrap();
        assert_eq!(&sp[trellis::HEAD..trellis::HEAD + sh.len()], &sh);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn routed_compact_scales() {
    use tessera_engine::storage::{Block128F16, F16, named};
    assert_eq!(named("b128_f16").map(Form::name), Some("b128_f16"));
    assert!((Block128F16.narrow(), Block128F16.packs()) == (true, false) && Block128F16.offset(3 * 3584) == 168);
    assert!(Block128F16.share(&[0u8; 8], [2, 256, 1], [64, 64]).is_none());
    let dir = tessera_testkit::scratch(&format!("{}-exlr8-cs", std::process::id()));
    write_dense_stubs(&dir, 2);
    let hi = 1.0f32 + 1.0 / 4096.0;
    let mut owned: Vec<Entry> = Vec::new();
    for (i, k) in ["gate.su_block", "up.su_block", "down.sv_block"].iter().enumerate() {
        owned.push((format!("k3.{k}"), "F16", vec![2, 2], halves(&[1.0 + i as f32, -2.5, 0.5, 3.75])));
    }
    for (i, k) in ["gate.svh", "up.svh", "down.suh"].iter().enumerate() {
        let v: Vec<_> = (0..512).map(|j| 1.0 + i as f32 + (j % 17) as f32 * 0.0625).collect();
        owned.push((format!("k3.{k}"), "F16", vec![2, 256], halves(&v)));
    }
    owned.push(("k2.gate.su_block".into(), "F32", vec![2, 2], floats(&[hi; 4])));
    owned.push(("k2.gate.svh".into(), "F32", vec![2, 256], floats(&[hi; 512])));
    let mut index: Vec<Tensor> = vec![
        ("signs.in", "I8", vec![256], vec![1u8; 256]),
        ("signs.out", "I8", vec![256], vec![1u8; 256]),
    ];
    index.extend(refs(&owned));
    put(&dir, "experts/exlr8-layer-001.index.safetensors", &index);
    let n = 2 * 256 * 256 * 3 / 8;
    let cs: Vec<_> = ["gate", "up", "down"].iter().enumerate().map(|(i, p)| codes(format!("trellis.{p}"), &ramp(n, 3 + i))).collect();
    put_l1(&dir, "k3", &cs);
    put_l1(&dir, "k2", &[codes("trellis.gate".into(), &ramp(2 * 256 * 256 * 2 / 8, 9))]);
    let rel = Release::open(&dir).unwrap().width(3);
    for (idx, leaf) in ["gate.su", "up.su", "down.sv", "gate.sv", "up.sv", "down.su"].into_iter().enumerate() {
        let (f, wf, wb): (&dyn Form, _, _) = if idx < 3 { (&Block128F16, "b128_f16", 8) } else { (&F16, "f16", 1024) };
        let nm = format!("model.layers.1.mlp.experts.{leaf}");
        let raw = rel.packed(&nm, None).unwrap();
        assert_eq!((form_name(&rel, &nm), raw.len()), (wf, wb), "{leaf}");
        let (w, u) = (f.unpack_all(&raw), rel.floats(&nm).unwrap());
        assert!(w.len() == u.len() && w.iter().zip(&u).all(|(a, b)| a.to_bits() == b.to_bits()));
        let e1 = f.share(&raw, [1, 2, 256], [1, 1]).unwrap();
        let (tp1, g1) = (rel.packed_axis(&nm, 1, (128, 128)).unwrap(), rel.packed_axes(&nm, (1, 1), (1, 128, 128)).unwrap());
        assert_eq!(rel.packed_share(&nm, (1, 1)).unwrap(), e1);
        assert_eq!(Some(&tp1), f.share(&raw, [2, 256, 1], [128, 128]).as_ref());
        assert_eq!(Some(&g1), f.share(&e1, [1, 256, 1], [128, 128]).as_ref());
        assert!(tp1 != rel.packed_axis(&nm, 1, (0, 128)).unwrap() && g1 != rel.packed_axes(&nm, (1, 1), (1, 0, 128)).unwrap());
    }
    let f32_rel = Release::open(&dir).unwrap().width(2);
    for leaf in ["gate.su", "gate.sv"] {
        let nm = format!("model.layers.1.mlp.experts.{leaf}");
        assert!(matches!(f32_rel.packed(&nm, None), Err(tessera_checkpoint::Error::DType(_))));
        assert_eq!(f32_rel.floats(&nm).unwrap()[0], hi);
    }
    std::fs::remove_dir_all(dir).unwrap();
    let gib = |ep: usize, tp: usize| (92 * 3 * (896 / ep) * (3584 * 4 - 56 + (3072 / tp) * 2)) as f64 / 1024.0_f64.powi(3);
    assert!((gib(2, 2) - 1.998).abs() < 0.002 && (gib(1, 4) - 3.643).abs() < 0.002 && (gib(1, 6) - 3.525).abs() < 0.002);
}
