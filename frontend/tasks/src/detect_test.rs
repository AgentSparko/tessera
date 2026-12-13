use crate::api::{
    BoundingBox, Detect, DetectInfo, DetectRequest, DetectResult, DetectTiming, Detection, Image,
    Info, Model, SamplingDefaults, Tokens,
};
use crate::detect::codec::{
    LetterboxScratch, decode_end2end, default_labels, letterbox_rgb, letterbox_rgb_into,
    resolve_classes, scale_box,
};
use crate::detect::{PixelPool, evict_pixels, handle_detect, return_pixels, take_pixels};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

struct MockDetect;

impl Detect for MockDetect {
    fn info(&self) -> DetectInfo {
        DetectInfo {
            task: "detect",
            image_size: 640,
            classes: vec!["person".into(), "bus".into()],
        }
    }

    fn detect(&self, req: &DetectRequest) -> Result<DetectResult, crate::Error> {
        let img = tessera_engine::codec::decode_image(&req.image)?;
        Ok(DetectResult {
            width: img.width,
            height: img.height,
            detections: vec![Detection {
                label: "person".into(),
                class_id: 0,
                confidence: req.conf,
                bbox: BoundingBox {
                    x1: 1.0,
                    y1: 2.0,
                    x2: 3.0,
                    y2: 4.0,
                },
                keypoints: None,
            }],
            timing_ms: DetectTiming::default(),
        })
    }
}

impl Tokens for MockDetect {
    fn encode(&self, _: &str) -> Result<Vec<u32>, crate::Error> {
        Err("no tokenizer".into())
    }
    fn decode(&self, _: &[u32]) -> String {
        String::new()
    }
}

fn mock_model(with_detect: bool) -> Model {
    let d = Arc::new(MockDetect);
    Model {
        info: Info {
            name: "yolo26n".into(),
            context: 0,
        },
        tokens: d.clone(),
        chat: None,
        default_effort: None,
        default_thinking_budget: None,
        default_sampling: SamplingDefaults::default(),
        generator: None,
        embed: None,
        image: None,
        score: None,
        diarize: None,
        speech: None,
        stream_asr: None,
        detect: with_detect.then_some(d),
        strict: false,
        asks: None,
        tune: None,
    }
}

fn encode_b64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if c.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if c.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

#[test]
fn letterbox_pads() {
    let rgb = vec![255u8; 8 * 4 * 3];
    let (out, meta) = letterbox_rgb(&rgb, 8, 4, 8, 8);
    assert_eq!(
        (meta.new_w, meta.new_h, meta.pad_x, meta.pad_y),
        (8, 4, 0, 2)
    );
    assert_eq!(out.len(), 8 * 8 * 3);
    let pad = 114.0f32 / 255.0;
    assert!((out[0] - pad).abs() < 1e-6);
    assert!((out[2 * 8 * 3] - 1.0).abs() < 1e-6);
    assert!((out[6 * 8 * 3] - pad).abs() < 1e-6);

    // Reuse one buffer across aspect ratios.
    let mut reused = out;
    let mut scratch = LetterboxScratch::default();
    let tall = vec![51u8; 6 * 12 * 3];
    let m2 = letterbox_rgb_into(&tall, 6, 12, 8, 8, &mut reused, &mut scratch);
    assert_eq!((m2.new_w, m2.new_h, m2.pad_x, m2.pad_y), (4, 8, 2, 0));
    assert!((reused[0] - pad).abs() < 1e-6);
    assert!((reused[2 * 3] - 51.0 / 255.0).abs() < 1e-6);
    assert!((reused[6 * 3] - pad).abs() < 1e-6);

    // Non-uniform gradient hits both 4-row and tail paths.
    let (ow, oh, tw, th) = (11, 9, 7, 7);
    let mut grad = vec![0u8; ow * oh * 3];
    for y in 0..oh {
        for x in 0..ow {
            let at = (y * ow + x) * 3;
            grad[at] = (x * 23 + y * 5) as u8;
            grad[at + 1] = (y * 27 + x * 3) as u8;
            grad[at + 2] = (250 - x * 17 - y * 7) as u8;
        }
    }
    let (gout, gm) = letterbox_rgb(&grad, ow, oh, tw, th);
    assert_eq!((gm.new_w, gm.new_h, gm.pad_x, gm.pad_y), (7, 6, 0, 0));
    let (sx, sy) = (ow as f64 / gm.new_w as f64, oh as f64 / gm.new_h as f64);
    for dy in 0..gm.new_h {
        let fy = ((dy as f64 + 0.5) * sy - 0.5).clamp(0.0, (oh - 1) as f64);
        let (y0, y1) = (fy.floor() as usize, (fy.floor() as usize + 1).min(oh - 1));
        let wy = fy - fy.floor();
        for dx in 0..gm.new_w {
            let fx = ((dx as f64 + 0.5) * sx - 0.5).clamp(0.0, (ow - 1) as f64);
            let (x0, x1) = (fx.floor() as usize, (fx.floor() as usize + 1).min(ow - 1));
            let wx = fx - fx.floor();
            for c in 0..3 {
                let p = |y, x| f64::from(grad[(y * ow + x) * 3 + c]);
                let top = p(y0, x0) * (1.0 - wx) + p(y0, x1) * wx;
                let bot = p(y1, x0) * (1.0 - wx) + p(y1, x1) * wx;
                let want = (top * (1.0 - wy) + bot * wy).round() as f32 / 255.0;
                let got = gout[(dy * tw + dx) * 3 + c];
                assert!((got - want).abs() <= 1.0 / 255.0 + 1e-6);
            }
        }
    }
    assert!((gout[6 * tw * 3] - pad).abs() < 1e-6);

    // PixelPool bounds buffers per size and clears evicted sizes.
    let pool: PixelPool = Arc::new(Mutex::new(HashMap::new()));
    for _ in 0..6 {
        let b = take_pixels(&pool, 32);
        return_pixels(&pool, 32, b);
    }
    assert_eq!(pool.lock().unwrap().get(&32).map(Vec::len), Some(1));
    let bufs: Vec<_> = (0..6).map(|_| take_pixels(&pool, 32)).collect();
    for b in bufs {
        return_pixels(&pool, 32, b);
    }
    assert_eq!(pool.lock().unwrap().get(&32).map(Vec::len), Some(4));
    evict_pixels(&pool, 32);
    assert!(!pool.lock().unwrap().contains_key(&32));
}

#[test]
fn end2end_topk() {
    let labels = default_labels(80);
    assert_eq!(
        (labels.len(), labels[0].as_str(), labels[5].as_str()),
        (80, "person", "bus")
    );
    let (_, meta) = letterbox_rgb(&vec![0u8; 810 * 1080 * 3], 810, 1080, 640, 640);
    assert_eq!(
        (meta.new_w, meta.new_h, meta.pad_x, meta.pad_y),
        (480, 640, 80, 0)
    );

    let anchors = 80 * 80 + 40 * 40 + 20 * 20;
    let mut boxes = vec![0.0f32; anchors * 4];
    let mut scores = vec![0.0f32; anchors * 80];
    let a = 10 * 80 + 20;
    boxes[a * 4..a * 4 + 4].copy_from_slice(&[2.0, 1.0, 2.0, 1.0]);
    scores[a * 80 + 5] = 0.92;
    scores[a * 80] = 0.70;

    let dets = decode_end2end(&boxes, &scores, 80, &meta, 0.25, 10, &labels, None);
    assert_eq!(dets.len(), 2);
    assert_eq!((dets[0].label.as_str(), dets[0].class_id), ("bus", 5));
    assert!((dets[0].confidence - 0.92).abs() < 1e-6);
    assert_eq!(dets[0].bbox, scale_box([148.0, 76.0, 180.0, 92.0], &meta));

    let filter = resolve_classes(Some(&["person".into(), "5".into()]), &labels)
        .unwrap()
        .unwrap();
    assert_eq!(filter, [0, 5]);
    assert!(resolve_classes(Some(&["not_a_class".into()]), &labels).is_err());

    let only_person = decode_end2end(&boxes, &scores, 80, &meta, 0.25, 10, &labels, Some(&[0]));
    assert_eq!(
        (only_person.len(), only_person[0].label.as_str()),
        (1, "person")
    );
}

#[test]
fn detect_http() {
    let m = mock_model(true);
    let png = crate::png::encode(&Image {
        width: 4,
        height: 4,
        rgba: vec![128u8; 4 * 4 * 4],
    });

    // Raw bytes + query params.
    let raw = handle_detect(&m, Some("image/png"), "conf=0.4&image_size=640", &png).unwrap();
    let got: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(
        (
            got["image"]["width"].as_u64(),
            got["image"]["height"].as_u64()
        ),
        (Some(4), Some(4))
    );
    assert_eq!(got["detections"][0]["label"], "person");

    // JSON data URI payload with classes and null optionals.
    let jbody = serde_json::to_vec(&json!({
        "image": format!("data:image/png;base64,{}", encode_b64(&png)),
        "conf": null,
        "iou": null,
        "max_det": null,
        "imgsz": null,
        "image_size": 640,
        "classes": ["person", 5],
    }))
    .unwrap();
    let raw = handle_detect(&m, Some("application/json"), "", &jbody).unwrap();
    let got: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(got["model"].as_str(), Some("yolo26n"));

    // Multipart form payload.
    let mut mp = Vec::new();
    mp.extend_from_slice(
        b"--bnd\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\n\r\n",
    );
    mp.extend_from_slice(&png);
    mp.extend_from_slice(
        b"\r\n--bnd\r\nContent-Disposition: form-data; name=\"conf\"\r\n\r\n0.5\r\n--bnd--\r\n",
    );
    let raw = handle_detect(&m, Some("multipart/form-data; boundary=bnd"), "", &mp).unwrap();
    let got: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(got["detections"].as_array().unwrap().len(), 1);

    // Reject invalid params with 400 and missing detector with 404.
    assert_eq!(
        handle_detect(&m, Some("image/png"), "conf=2.0", &png)
            .unwrap_err()
            .status,
        400
    );
    assert_eq!(
        handle_detect(&m, Some("image/png"), "imgsz=4096", &png)
            .unwrap_err()
            .status,
        400
    );
    let no_det = mock_model(false);
    assert_eq!(
        handle_detect(&no_det, Some("image/png"), "", &png)
            .unwrap_err()
            .status,
        404
    );
}
