//! Dense ModelOpt NVFP4 tensor checks.

use crate::{Error, Offer, Shards};
use serde_json::Value;
use std::collections::HashMap;

fn scalar(s: &Shards, key: &str) -> Result<f32, Error> {
    if s.dtype(key) == Some("F32")
        && matches!(s.shape(key), Some([] | [1]))
        && let [v] = s.floats(key)?.as_slice()
        && v.is_finite()
        && *v > 0.0
    {
        return Ok(*v);
    }
    Err(Error::Format(format!(
        "{key}: expected positive finite F32 scalar"
    )))
}

fn check(
    s: &Shards,
    stem: &str,
    cfg: &Value,
    inputs: &mut HashMap<String, f32>,
) -> Result<(), Error> {
    let Some(algo) = cfg["quant_algo"].as_str() else {
        return Ok(());
    };
    let calibrated = algo.eq_ignore_ascii_case("NVFP4");
    if !calibrated && !algo.eq_ignore_ascii_case("W4A16_NVFP4") {
        return Ok(());
    }
    let w = format!("{stem}.weight");
    if cfg
        .get("group_size")
        .is_some_and(|g| g.as_u64() != Some(16))
    {
        return Err(Error::Format(format!("{w}: NVFP4 requires groups of 16")));
    }
    let Some(&[n, k2]) = s.shape(&w) else {
        return Err(Error::Format(format!("{w}: expected NVFP4 matrix")));
    };
    if n == 0 || k2 == 0 || !k2.is_multiple_of(8) || s.dtype(&w) != Some("U8") {
        return Err(Error::Format(format!("{w}: expected U8 codes [N,K/2]")));
    }
    let scales = format!("{stem}.weight_scale");
    if s.dtype(&scales) != Some("F8_E4M3") || s.shape(&scales) != Some(&[n, k2 / 8]) {
        return Err(Error::Format(format!(
            "{scales}: expected F8_E4M3 blocks [N,K/16]"
        )));
    }
    scalar(s, &format!("{stem}.weight_scale_2"))?;
    if calibrated {
        inputs.insert(w, scalar(s, &format!("{stem}.input_scale"))?);
    }
    Ok(())
}

pub(super) fn inputs(
    s: &Shards,
    cfg: &Value,
    partial: bool,
) -> Result<HashMap<String, f32>, Error> {
    let mut inputs = HashMap::new();
    if let Some(layers) = cfg["quantized_layers"].as_object() {
        for (stem, layer) in layers {
            if partial && s.dtype(&format!("{stem}.weight")).is_none() {
                continue;
            }
            check(s, stem, layer, &mut inputs)?;
        }
    } else if cfg["quant_algo"]
        .as_str()
        .is_some_and(|a| a.eq_ignore_ascii_case("W4A16_NVFP4") || a.eq_ignore_ascii_case("NVFP4"))
    {
        for slice in s.slices() {
            if let Some(stem) = slice.name.strip_suffix(".weight")
                && slice.shape.len() == 2
                && s.dtype(&slice.name) == Some("U8")
            {
                check(s, stem, cfg, &mut inputs)?;
            }
        }
    }
    Ok(inputs)
}
