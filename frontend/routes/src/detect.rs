//! HTTP request decoding and JSON rendering for `POST /v1/detect`.

use crate::wire::{Refusal, bad, refuse};
use serde_json::{Value, json};
use std::time::Instant;
use tessera_engine::metrics::enter_request;
use tessera_http::form::multipart_parts;
use tessera_http::pct_bytes;
use tessera_tasks::api::{DetectRequest, Model, Refused};
use tessera_tasks::vision::decode_uri;

tessera_engine::metric!(
    DETECT_SECONDS = "tessera:detect_request_seconds",
    "Object detection request duration in seconds.",
    1_000_000,
    [
        5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 5_000_000
    ]
);

fn query_param(query: &str, key: &str) -> Option<String> {
    query.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=')?;
        (k == key).then(|| String::from_utf8_lossy(&pct_bytes(v, true)).into_owned())
    })
}

fn parse_unit(raw: &str, field: &'static str) -> Result<f32, Refusal> {
    let val: f32 = raw
        .trim()
        .parse()
        .map_err(|_| bad(format!("{field} must be a number in [0, 1]"), field))?;
    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
        return Err(bad(format!("{field} must be in [0, 1]"), field));
    }
    Ok(val)
}

fn parse_pos(raw: &str, field: &'static str) -> Result<usize, Refusal> {
    let n: usize = raw
        .trim()
        .parse()
        .map_err(|_| bad(format!("{field} must be a positive integer"), field))?;
    if n == 0 {
        return Err(bad(format!("{field} must be a positive integer"), field));
    }
    Ok(n)
}

fn check_imgsz(n: usize) -> Result<usize, Refusal> {
    match tessera_tasks::detect::check_imgsz(n as u64) {
        Ok(_) => Ok(n),
        Err(why) => Err(bad(why.0, why.1)),
    }
}

fn split_csv(raw: &str) -> Option<Vec<String>> {
    let list: Vec<String> = raw
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    (!list.is_empty()).then_some(list)
}

/// The number fields, each with its other name.
const NUMBERS: [(&str, &str); 4] = [
    ("conf", "conf"),
    ("iou", "iou"),
    ("max_det", "max_det"),
    ("imgsz", "image_size"),
];

/// Sets `field` from its text. Other names do nothing.
fn set(out: &mut DetectRequest, field: &str, raw: &str) -> Result<(), Refusal> {
    match field {
        "conf" => out.conf = parse_unit(raw, "conf")?,
        "iou" => out.iou = parse_unit(raw, "iou")?,
        "max_det" => out.max_det = parse_pos(raw, "max_det")?,
        "imgsz" | "image_size" => out.imgsz = Some(check_imgsz(parse_pos(raw, "imgsz")?)?),
        "classes" => out.classes = split_csv(raw).or(out.classes.take()),
        _ => {}
    }
    Ok(())
}

fn apply_query(query: &str, out: &mut DetectRequest) -> Result<(), Refusal> {
    for (field, other) in NUMBERS.into_iter().chain([("classes", "classes")]) {
        if let Some(v) = query_param(query, field).or_else(|| query_param(query, other)) {
            set(out, field, &v)?;
        }
    }
    Ok(())
}

fn parse_multipart(ct: &str, query: &str, body: &[u8]) -> Result<DetectRequest, Refusal> {
    let parts = multipart_parts(ct, body).map_err(|e| bad(e, "file"))?;
    let mut out = DetectRequest::new(Vec::new());
    apply_query(query, &mut out)?;
    for part in parts {
        if matches!(part.name, "file" | "image") {
            out.image = part.data.to_vec();
            continue;
        }
        let text = String::from_utf8_lossy(part.data);
        if !text.trim().is_empty() {
            set(&mut out, part.name, &text)?;
        }
    }
    if out.image.is_empty() {
        return Err(bad("missing image in multipart `file` field", "file"));
    }
    Ok(out)
}

fn parse_json(query: &str, body: &[u8]) -> Result<DetectRequest, Refusal> {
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
    let given = |name: &str| obj.get(name).filter(|v| !v.is_null());
    for (field, other) in NUMBERS {
        let Some(v) = given(field).or_else(|| given(other)) else {
            continue;
        };
        let Value::Number(n) = v else {
            let want = match field {
                "conf" | "iou" => "a number in [0, 1]",
                _ => "a positive integer",
            };
            return Err(bad(format!("{field} must be {want}"), field));
        };
        set(&mut out, field, &n.to_string())?;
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
) -> Result<DetectRequest, Refusal> {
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
pub(crate) fn handle_detect(
    model: &Model,
    content_type: Option<&str>,
    query: &str,
    body: &[u8],
) -> Result<Vec<u8>, Refusal> {
    let detect = model
        .detect
        .as_ref()
        .ok_or_else(|| refuse(404, "the model does not run object detection", None))?;
    let req = parse_request(content_type, query, body)?;
    let started = Instant::now();
    let _running = enter_request(0, true);
    let res = detect.detect(&req).map_err(|e| {
        if let Some(why) = e.downcast_ref::<Refused>() {
            return bad(why.0.clone(), why.1);
        }
        let msg = e.to_string();
        if msg.contains("unknown class")
            || msg.contains("too many classes")
            || msg.contains("at least one class")
        {
            bad(msg, "classes")
        } else if msg.contains("decode image") || msg.contains("zero dimension") {
            bad(msg, "image")
        } else {
            refuse(500, msg, None)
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
    serde_json::to_vec(&payload).map_err(|e| refuse(500, format!("encode detect: {e}"), None))
}
