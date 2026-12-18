//! Safetensors fixtures that checkpoint format tests share.

use std::path::Path;
use tessera_engine::Bf16;

/// One tensor: name, safetensors dtype, shape, bytes.
pub type Tensor<'a> = (&'a str, &'a str, Vec<usize>, Vec<u8>);

/// `tensors` as one safetensors file at `path`.
pub fn write(path: &Path, tensors: &[Tensor]) {
    write_meta(path, &[], tensors);
}

/// `tensors` and `meta` strings as one safetensors file at `path`.
pub fn write_meta(path: &Path, meta: &[(&str, &str)], tensors: &[Tensor]) {
    let map: std::collections::BTreeMap<String, String> = meta
        .iter()
        .map(|(k, v)| ((*k).into(), (*v).into()))
        .collect();
    let st: Vec<_> = tensors
        .iter()
        .map(|(n, d, s, b)| crate::st_write::StTensor::new(n, d, s.clone(), b))
        .collect();
    crate::st_write::write_file(path, &map, &st).unwrap();
}

pub fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn bf16_bytes(xs: &[f32]) -> Vec<u8> {
    xs.iter()
        .flat_map(|x| Bf16::from(*x).0.to_le_bytes())
        .collect()
}

/// One tensor with an owned name.
pub type Entry = (String, &'static str, Vec<usize>, Vec<u8>);

pub fn refs(items: &[Entry]) -> Vec<Tensor<'_>> {
    let mut out = Vec::with_capacity(items.len());
    for (n, d, s, b) in items {
        out.push((n.as_str(), *d, s.clone(), b.clone()));
    }
    out
}
