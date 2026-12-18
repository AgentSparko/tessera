//! Safetensors fixtures for the exlr8 tests.

use std::path::{Path, PathBuf};
use std::thread::JoinHandle;
pub(crate) use tessera_checkpoint::testing::{
    Entry, Tensor, bf16_bytes, floats, refs, write, write_meta,
};
use tessera_engine::{E4M3, F16};

/// The release at `dir`.
pub(crate) fn opened(dir: &Path) -> crate::Release {
    crate::Release::open(dir).unwrap()
}

/// A record: format, out, in, K, side, then zeros.
pub(crate) fn record(format: i64, out: usize, inp: usize, side: i64) -> Vec<u8> {
    let fields = [format, out as i64, inp as i64, 0, side, 0, 0, 0];
    fields.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// `n` bytes below 0x7F, the E4M3 NaN.
pub(crate) fn ramp(n: usize, step: usize) -> Vec<u8> {
    (0..n).map(|i| (i * step % 120) as u8).collect()
}

pub(crate) fn halves(values: &[f32]) -> Vec<u8> {
    let half = |v: &f32| F16::from(*v).0.to_le_bytes();
    values.iter().flat_map(half).collect()
}

pub(crate) fn u64s(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub(crate) fn i64s(values: &[i64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub(crate) fn xxh64(parts: &[&[u8]]) -> u64 {
    let mut h = crate::format::Xxh64::new();
    for p in parts {
        h.update(p);
    }
    h.finish()
}

pub(crate) fn sum_u64(parts: &[&[u8]]) -> Vec<u8> {
    u64s(&[xxh64(parts)])
}

pub(crate) fn write_overlay(dir: &Path, name: &str, meta: &[(&str, &str)], tensors: &[Tensor]) {
    write_meta(
        &dir.join(format!("manifests/exlr8-manifest-{name}.safetensors")),
        meta,
        tensors,
    );
}

/// An F32 tensor of shape `[v.len()]`.
pub(crate) fn f32t<'a>(name: &'a str, v: &[f32]) -> Tensor<'a> {
    (name, "F32", vec![v.len()], floats(v))
}

/// A BF16 tensor of shape `[v.len()]`.
pub(crate) fn bf16t<'a>(name: &'a str, v: &[f32]) -> Tensor<'a> {
    (name, "BF16", vec![v.len()], bf16_bytes(v))
}

pub(crate) fn f16t<'a>(name: &'a str, shape: &[usize], v: &[f32]) -> Tensor<'a> {
    (name, "F16", shape.to_vec(), halves(v))
}

/// One xxh64 checksum over `parts`.
pub(crate) fn sum_t<'a>(name: &'a str, parts: &[&[u8]]) -> Tensor<'a> {
    (name, "U64", vec![1], sum_u64(parts))
}

/// Flips the low bit of the first byte of `tensor`.
pub(crate) fn flip_tensor_byte(path: &Path, tensor: &str) {
    let off = tessera_checkpoint::File::open(path)
        .unwrap()
        .data_range(tensor)
        .unwrap()
        .0 as usize;
    let mut bytes = std::fs::read(path).unwrap();
    bytes[off] ^= 0x01;
    std::fs::write(path, bytes).unwrap();
}

pub(crate) fn write_manifest(dir: &Path, name: &str, json: &str) {
    let path = dir.join(format!("manifests/exlr8-manifest-{name}.json"));
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, json).unwrap();
}

/// Synthetic multi-format release with `bit225` and `ov225` manifests.
pub(crate) fn make_overlay_release(dir: &Path) {
    let fp8 = ramp(2 * 128, 7);
    let side = halves(&[0.5; 128]);
    let (tr_codes, tr_svh) = (ramp(4096, 3), halves(&[2.0; 128]));
    let (q2_codes, q3_codes) = (ramp(4096, 5), ramp(6144, 9));
    let (i4_q, i4_s) = (ramp(64, 11), halves(&[0.5, 1.0, 2.0, 4.0]));
    let i4i_s = halves(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let i4i_q = ramp(128, 13);
    let (mx_fp8, mx_e8) = (fp8[..128].to_vec(), vec![126u8, 128, 127, 129]);
    let blk_s = floats(&[0.5]);
    let (row_fp8, row_s) = (ramp(8, 5), floats(&[1.0, 2.0]));
    let (b32_fp8, b32_e8) = (ramp(64, 3), vec![127u8]);
    let (emb_fp8, emb_s) = (ramp(8, 3), floats(&[1.0, 2.0]));
    write(
        &dir.join("dense/exlr8-dense-000.safetensors"),
        &[
            bf16t("norm.weight", &[1.0; 4]),
            ("tr.record", "I64", vec![8], trellis_record(2)),
            sum_t("tr.checksum", &[&tr_codes, &tr_svh, &side]),
            ("tr.trellis", "U8", vec![1, 4096], tr_codes),
            ("tr.suh", "F16", vec![128], side.clone()),
            ("tr.svh", "F16", vec![128], tr_svh),
            ("q.k2.record", "I64", vec![8], trellis_record(2)),
            sum_t("q.k2.checksum", &[&q2_codes, &side, &side]),
            ("q.k2.trellis.pmcgx", "U8", vec![1, 4096], q2_codes),
            ("q.k2.suh", "F16", vec![128], side.clone()),
            ("q.k2.svh", "F16", vec![128], side.clone()),
            ("q.k3.record", "I64", vec![8], trellis_record(3)),
            sum_t("q.k3.checksum", &[&q3_codes, &side, &side]),
            ("q.k3.trellis.pmcgx", "U8", vec![1, 6144], q3_codes),
            ("q.k3.suh", "F16", vec![128], side.clone()),
            ("q.k3.svh", "F16", vec![128], side),
            ("i4.record", "I64", vec![8], record(2, 2, 64, 1)),
            sum_t("i4.checksum", &[&i4_q, &i4_s]),
            ("i4.q4", "U8", vec![2, 32], i4_q),
            ("i4.s4", "F16", vec![2, 2], i4_s),
            ("i4i.record", "I64", vec![8], record(2, 2, 128, 2)),
            sum_t("i4i.checksum", &[&i4i_q, &i4i_s]),
            ("i4i.q4", "U8", vec![1, 2, 64], i4i_q),
            ("i4i.s4", "F16", vec![1, 2, 4], i4i_s),
            ("mx.record", "I64", vec![8], record(3, 2, 64, 0)),
            sum_t("mx.checksum", &[&mx_fp8, &mx_e8]),
            ("mx.fp8", "U8", vec![2, 64], mx_fp8),
            ("mx.e8m0", "U8", vec![2, 2], mx_e8),
            ("blk.record", "I64", vec![8], record(4, 2, 128, 0)),
            sum_t("blk.checksum", &[&fp8, &blk_s]),
            ("blk.fp8", "U8", vec![2, 128], fp8),
            ("blk.scale", "F32", vec![1, 1], blk_s),
            ("row.record", "I64", vec![8], record(5, 2, 4, 1)),
            sum_t("row.checksum", &[&row_fp8, &row_s]),
            ("row.fp8", "U8", vec![2, 4], row_fp8),
            ("row.scale", "F32", vec![2], row_s),
            ("raw.record", "I64", vec![8], record(6, 2, 2, 0)),
            ("raw.bf16", "BF16", vec![2, 2], bf16_bytes(&[1.0; 4])),
            ("raw32.record", "I64", vec![8], record(7, 2, 2, 0)),
            ("raw32.fp32", "F32", vec![2, 2], floats(&[1.0; 4])),
            ("b32.record", "I64", vec![8], record(8, 2, 32, 0)),
            sum_t("b32.checksum", &[&b32_fp8, &b32_e8]),
            ("b32.fp8", "U8", vec![2, 32], b32_fp8),
            ("b32.e8m0", "U8", vec![1, 1], b32_e8),
        ],
    );
    write(
        &dir.join("dense/exlr8-vocab.safetensors"),
        &[
            ("embed_tokens.record", "I64", vec![8], record(5, 2, 4, 1)),
            sum_t("embed_tokens.checksum", &[&emb_fp8, &emb_s]),
            ("embed_tokens.fp8", "U8", vec![2, 4], emb_fp8),
            ("embed_tokens.scale", "F32", vec![2], emb_s),
            bf16t("norm.weight", &[1.0; 4]),
        ],
    );
    let aux = [f32t("aux.norm.weight", &[1.0, 2.0])];
    write(&dir.join("dense/exlr8-extra-aux.safetensors"), &aux);
    let base_json = r#"{"format":"exlr8-v4-manifest","name":"bit225","dense":{"0":{"q":3}}}"#;
    write_manifest(dir, "bit225", base_json);
    let ov_json = r#"{"format":"exlr8-v4-manifest","name":"ov225","set_id":"s1","requires":{"trellis":["k3 pmcgx"]},"dense":{"0":{"q":3}}}"#;
    let i4i_ov: Vec<f32> = (1..=8).map(|i| i as f32 * 2.0).collect();
    let mx_ov = vec![127u8, 129, 128, 130];
    write_overlay(
        dir,
        "ov225",
        &[
            ("format", "exlr8-v4-manifest"),
            ("manifest", ov_json),
            ("name", "ov225"),
            ("set_id", "s1"),
            ("slices", "{}"),
        ],
        &[
            bf16t("dense.L000.norm.weight", &[2.0; 4]),
            f16t("dense.L000.tr.suh", &[128], &[1.0; 128]),
            f16t("dense.L000.tr.svh", &[128], &[4.0; 128]),
            f16t("dense.L000.q.k3.svh", &[128], &[1.5; 128]),
            f16t("dense.L000.i4.s4", &[2, 2], &[1.0, 2.0, 4.0, 8.0]),
            f16t("dense.L000.i4i.s4", &[1, 2, 4], &i4i_ov),
            ("dense.L000.mx.e8m0", "U8", vec![2, 2], mx_ov),
            ("dense.L000.blk.scale", "F32", vec![1, 1], floats(&[1.5])),
            f32t("dense.L000.row.scale", &[2.0, 4.0]),
            ("dense.L000.b32.e8m0", "U8", vec![1, 1], vec![128]),
            bf16t("vocab.norm.weight", &[3.0; 4]),
            f32t("vocab.embed_tokens.scale", &[2.0, 4.0]),
            f32t("extra.aux.aux.norm.weight", &[9.0, 10.0]),
            f16t("slices.tp2.k4.rank0.L000.chan", &[4], &[1.0; 4]),
        ],
    );
}

pub(crate) fn e4m3(b: u8) -> f32 {
    f32::from(E4M3(b))
}

/// A trellis record at width `k`.
pub(crate) fn trellis_record(k: i64) -> Vec<u8> {
    let mut r = record(1, 128, 128, 1);
    r[24..32].copy_from_slice(&k.to_le_bytes());
    r
}

/// Serves files under `root` until `/stop`.
pub(crate) fn serve(root: PathBuf) -> (String, JoinHandle<()>) {
    serve_with(root, |_, _, _| {})
}

/// Serves files under `root`, passing each reply through `hook`.
pub(crate) fn serve_with<F>(root: PathBuf, hook: F) -> (String, JoinHandle<()>)
where
    F: Fn(&str, Option<(usize, usize)>, &mut tessera_testkit::HttpReply) + Send + 'static,
{
    tessera_testkit::http_serve(move |path, range| {
        let full = root.join(path.trim_start_matches('/'));
        let Ok(bytes) = std::fs::read(&full) else {
            return tessera_testkit::HttpReply {
                status: "404 Not Found",
                headers: Vec::new(),
                body: Vec::new(),
            };
        };
        let span = range.map(|r| {
            let (a, b) = r.split_once('-').unwrap();
            let end = b.parse::<usize>().unwrap().min(bytes.len() - 1);
            (a.parse::<usize>().unwrap(), end)
        });
        let mut reply = tessera_testkit::HttpReply {
            status: "200 OK",
            headers: Vec::new(),
            body: bytes,
        };
        if let Some((start, end)) = span {
            let total = reply.body.len();
            reply.status = "206 Partial Content";
            reply.headers = vec![format!("Content-Range: bytes {start}-{end}/{total}")];
            reply.body = reply.body[start..=end].to_vec();
        }
        hook(path, span, &mut reply);
        reply
    })
}
