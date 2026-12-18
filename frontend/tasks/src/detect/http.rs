//! HTTP request decoding and JSON rendering for `POST /v1/detect`.

use crate::api::{DetectRequest, Model};
use crate::vision::decode_uri;
use serde_json::{Value, json};
use std::time::Instant;
use tessera_engine::metrics::enter_request;
use tessera_http::form::multipart_parts;
use tessera_http::pct_bytes;

tessera_engine::metric!(
    DETECT_SECONDS = "tessera:detect_request_seconds",
    "Object detection request duration in seconds.",
    1_000_000,
    [
        5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 5_000_000
    ]
);

/// HTTP error returned by `handle_detect`.
#[derive(Debug)]
pub struct DetectError {
    pub status: u16,
    pub message: String,
    pub field: Option<&'static str>,
}

fn bad(message: impl Into<String>, field: &'static str) -> DetectError {
    DetectError {
        status: 400,
        message: message.into(),
        field: Some(field),
    }
}

fn refuse(status: u16, message: impl Into<String>) -> DetectError {
    DetectError {
        status,
        message: message.into(),
        field: None,
    }
}

fn query_param(query: &str, key: &str) -> Option<String> {
    query.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=')?;
        (k == key).then(|| String::from_utf8_lossy(&pct_bytes(v, true)).into_owned())
    })
}

fn check_unit(val: f32, field: &'static str) -> Result<f32, DetectError> {
    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
        return Err(bad(format!("{field} must be in [0, 1]"), field));
    }
    Ok(val)
}

fn parse_unit(raw: &str, field: &'static str) -> Result<f32, DetectError> {
    let val: f32 = raw
        .trim()
        .parse()
        .map_err(|_| bad(format!("{field} must be a number in [0, 1]"), field))?;
    check_unit(val, field)
}

fn parse_pos(raw: &str, field: &'static str) -> Result<usize, DetectError> {
    let n: usize = raw
        .trim()
        .parse()
        .map_err(|_| bad(format!("{field} must be a positive integer"), field))?;
    if n == 0 {
        return Err(bad(format!("{field} must be a positive integer"), field));
    }
    Ok(n)
}

fn check_imgsz(n: usize) -> Result<usize, DetectError> {
    if n == 0 || !n.is_multiple_of(32) || n as u64 > super::MAX_IMGSZ {
        return Err(bad(
            format!(
                "imgsz must be a multiple of 32 between 32 and {}",
                super::MAX_IMGSZ
            ),
            "imgsz",
        ));
    }
    Ok(n)
}

fn split_csv(raw: &str) -> Option<Vec<String>> {
    let list: Vec<String> = raw
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    (!list.is_empty()).then_some(list)
}

fn apply_query(query: &str, out: &mut DetectRequest) -> Result<(), DetectError> {
    if let Some(v) = query_param(query, "conf") {
        out.conf = parse_unit(&v, "conf")?;
    }
    if let Some(v) = query_param(query, "iou") {
        out.iou = parse_unit(&v, "iou")?;
    }
    if let Some(v) = query_param(query, "max_det") {
        out.max_det = parse_pos(&v, "max_det")?;
    }
    if let Some(v) = query_param(query, "imgsz").or_else(|| query_param(query, "image_size")) {
        out.imgsz = Some(check_imgsz(parse_pos(&v, "imgsz")?)?);
    }
    if let Some(v) = query_param(query, "classes") {
        out.classes = split_csv(&v);
    }
    Ok(())
}

fn parse_multipart(ct: &str, query: &str, body: &[u8]) -> Result<DetectRequest, DetectError> {
    let parts = multipart_parts(ct, body).map_err(|e| bad(e, "file"))?;
    let mut out = DetectRequest::new(Vec::new());
    apply_query(query, &mut out)?;
    for part in parts {
        let text = || String::from_utf8_lossy(part.data).into_owned();
        match part.name {
            "file" | "image" => out.image = part.data.to_vec(),
            "conf" => {
                let s = text();
                if !s.trim().is_empty() {
                    out.conf = parse_unit(&s, "conf")?;
                }
            }
            "iou" => {
                let s = text();
                if !s.trim().is_empty() {
                    out.iou = parse_unit(&s, "iou")?;
                }
            }
            "max_det" => {
                let s = text();
                if !s.trim().is_empty() {
                    out.max_det = parse_pos(&s, "max_det")?;
                }
            }
            "imgsz" | "image_size" => {
                let s = text();
                if !s.trim().is_empty() {
                    out.imgsz = Some(check_imgsz(parse_pos(&s, "imgsz")?)?);
                }
            }
            "classes" => {
                if let Some(list) = split_csv(&text()) {
                    out.classes = Some(list);
                }
            }
            _ => {}
        }
    }
    if out.image.is_empty() {
        return Err(bad("missing image in multipart `file` field", "file"));
    }
    Ok(out)
}

fn parse_json(query: &str, body: &[u8]) -> Result<DetectRequest, DetectError> {
    let obj = serde_json::from_slice::<Value>(body)
        .map_err(|e| bad(e.to_string(), "body"))?
        .as_object()
        .cloned()
        .ok_or_else(|| bad("expected JSON object", "body"))?;
    let raw = obj
        .get("image")
        .and_then(Value::as_str)
        .ok_or_else(|| bad("missing `image` field", "image"))?;
    let bytes = decode_uri(raw).map_err(|e| bad(e.to_string(), "image"))?;
    if bytes.is_empty() {
        return Err(bad("decoded image is empty", "image"));
    }
    let mut out = DetectRequest::new(bytes);
    apply_query(query, &mut out)?;
    if let Some(v) = obj.get("conf").filter(|v| !v.is_null()) {
        let f = v
            .as_f64()
            .ok_or_else(|| bad("conf must be a number in [0, 1]", "conf"))?;
        out.conf = check_unit(f as f32, "conf")?;
    }
    if let Some(v) = obj.get("iou").filter(|v| !v.is_null()) {
        let f = v
            .as_f64()
            .ok_or_else(|| bad("iou must be a number in [0, 1]", "iou"))?;
        out.iou = check_unit(f as f32, "iou")?;
    }
    if let Some(v) = obj.get("max_det").filter(|v| !v.is_null()) {
        let n = v
            .as_u64()
            .filter(|&n| n > 0)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| bad("max_det must be a positive integer", "max_det"))?;
        out.max_det = n;
    }
    if let Some(v) = obj
        .get("imgsz")
        .filter(|v| !v.is_null())
        .or_else(|| obj.get("image_size").filter(|v| !v.is_null()))
    {
        let n = v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| bad("imgsz must be a positive integer", "imgsz"))?;
        out.imgsz = Some(check_imgsz(n)?);
    }
    if let Some(v) = obj.get("classes") {
        out.classes = match v {
            Value::String(s) => split_csv(s),
            Value::Array(items) => {
                let mut list = Vec::with_capacity(items.len());
                for item in items {
                    if let Some(s) = item.as_str() {
                        let s = s.trim();
                        if !s.is_empty() {
                            list.push(s.to_string());
                        }
                    } else if let Some(n) = item.as_u64() {
                        list.push(n.to_string());
                    } else {
                        return Err(bad("classes must be strings or integers", "classes"));
                    }
                }
                (!list.is_empty()).then_some(list)
            }
            Value::Null => None,
            _ => return Err(bad("classes must be string or array", "classes")),
        };
    }
    Ok(out)
}

fn parse_request(
    content_type: Option<&str>,
    query: &str,
    body: &[u8],
) -> Result<DetectRequest, DetectError> {
    let ct = content_type.unwrap_or_default();
    let lower = ct.to_ascii_lowercase();
    if lower.starts_with("multipart/form-data") {
        return parse_multipart(ct, query, body);
    }
    if lower.starts_with("application/json") || (lower.is_empty() && body.first() == Some(&b'{')) {
        return parse_json(query, body);
    }
    if body.is_empty() {
        return Err(bad("empty image request body", "image"));
    }
    let mut out = DetectRequest::new(body.to_vec());
    apply_query(query, &mut out)?;
    Ok(out)
}

/// Parses and executes one `POST /v1/detect` request, returning JSON bytes.
pub fn handle_detect(
    model: &Model,
    content_type: Option<&str>,
    query: &str,
    body: &[u8],
) -> Result<Vec<u8>, DetectError> {
    let detect = model
        .detect
        .as_ref()
        .ok_or_else(|| refuse(404, "the model does not run object detection"))?;
    let req = parse_request(content_type, query, body)?;
    let started = Instant::now();
    let _running = enter_request(0, true);
    let res = detect.detect(&req).map_err(|e| {
        let msg = e.to_string();
        if msg.contains("unknown class")
            || msg.contains("too many classes")
            || msg.contains("at least one class")
        {
            bad(msg, "classes")
        } else if msg.contains("decode image") || msg.contains("zero dimension") {
            bad(msg, "image")
        } else if msg.contains("imgsz") {
            bad(msg, "imgsz")
        } else {
            refuse(500, msg)
        }
    })?;
    drop(_running);
    DETECT_SECONDS.observe(started.elapsed().as_micros() as u64);
    let payload = json!({
        "model": model.info.name,
        "image": {
            "width": res.width,
            "height": res.height,
        },
        "detections": res.detections,
        "timing_ms": res.timing_ms,
    });
    serde_json::to_vec(&payload).map_err(|e| refuse(500, format!("encode detect: {e}")))
}
