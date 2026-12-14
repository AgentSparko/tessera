use crate::api::{
    BoundingBox, Detect, DetectInfo, DetectRequest, DetectResult, DetectTiming, Detection, Image,
    Info, Model, SamplingDefaults, Tokens,
};
use crate::detect::codec::{
    EmbedCache, ExtraKpts, LetterboxScratch, decode_full, decode_keypoints, default_labels,
    letterbox_rgb, letterbox_rgb_into, resolve_classes, scale_box,
};
use crate::detect::{
    PixelPool, YoloOptions, YoloRunner, evict_pixels, handle_detect, return_pixels, take_pixels,
};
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
        video: None,
        score: None,
        decide: None,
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
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let g = |i| u32::from(*c.get(i).unwrap_or(&0));
        let n = (g(0) << 16) | (g(1) << 8) | g(2);
        let ch = |i, s: u32| if c.len() > i { T[((n >> s) & 63) as usize] } else { b'=' } as char;
        out.extend([ch(0, 18), ch(0, 12), ch(1, 6), ch(2, 0)]);
    }
    out
}

#[test]
fn letterbox_pads() {
    let (out, m) = letterbox_rgb(&[255u8; 8 * 4 * 3], 8, 4, 8, 8);
    assert_eq!(
        (m.new_w, m.new_h, m.pad_x, m.pad_y, out.len()),
        (8, 4, 0, 2, 192)
    );
    let pad = 114.0f32 / 255.0;
    assert!(
        (out[0] - pad).abs() < 1e-6
            && (out[48] - 1.0).abs() < 1e-6
            && (out[144] - pad).abs() < 1e-6
    );

    // Reuse one buffer across aspect ratios.
    let (mut reused, mut scratch) = (out, LetterboxScratch::default());
    let tall = vec![51u8; 6 * 12 * 3];
    let m2 = letterbox_rgb_into(&tall, 6, 12, 8, 8, &mut reused, &mut scratch);
    assert_eq!((m2.new_w, m2.new_h, m2.pad_x, m2.pad_y), (4, 8, 2, 0));
    let ok = (reused[0] - pad).abs() < 1e-6 && (reused[6] - 0.2).abs() < 1e-6;
    assert!(ok && (reused[18] - pad).abs() < 1e-6);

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
    (0..6).for_each(|_| {
        let b = take_pixels(&pool, 32);
        return_pixels(&pool, 32, b);
    });
    assert_eq!(pool.lock().unwrap().get(&32).map(Vec::len), Some(1));
    let bufs: Vec<_> = (0..10).map(|_| take_pixels(&pool, 32)).collect();
    bufs.into_iter().for_each(|b| return_pixels(&pool, 32, b));
    assert_eq!(pool.lock().unwrap().get(&32).map(Vec::len), Some(8));
    evict_pixels(&pool, 32);
    assert!(!pool.lock().unwrap().contains_key(&32));
}

#[test]
fn end2end_topk() {
    let labels = default_labels(80);
    assert_eq!(
        (labels.len(), &*labels[0], &*labels[5]),
        (80, "person", "bus")
    );
    let (_, meta) = letterbox_rgb(&vec![0u8; 810 * 1080 * 3], 810, 1080, 640, 640);
    assert_eq!(
        (meta.new_w, meta.new_h, meta.pad_x, meta.pad_y),
        (480, 640, 80, 0)
    );

    let anchors = 80 * 80 + 40 * 40 + 20 * 20;
    let (mut boxes, mut scores) = (vec![0.0f32; anchors * 4], vec![0.0f32; anchors * 80]);
    let a = 10 * 80 + 20;
    boxes[a * 4..a * 4 + 4].copy_from_slice(&[2.0, 1.0, 2.0, 1.0]);
    (scores[a * 80 + 5], scores[a * 80]) = (0.92, 0.70);

    let dec = |f, ag, ek| decode_full(&boxes, &scores, 80, &meta, 0.25, 10, &labels, f, ag, ek);
    let dets = dec(None, false, None);
    assert_eq!(
        (dets.len(), &*dets[0].label, dets[0].class_id),
        (2, "bus", 5)
    );
    assert!((dets[0].confidence - 0.92).abs() < 1e-6);
    assert_eq!(dets[0].bbox, scale_box([148.0, 76.0, 180.0, 92.0], &meta));

    let mk = |xs: &[&str]| xs.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    let rc = |xs: &[&str]| resolve_classes(Some(&mk(xs)), &labels);
    assert_eq!(rc(&["person", "5"]), Ok(Some(vec![0, 5])));
    assert_eq!(rc(&["   ", " , "]), Ok(None));
    assert_eq!(rc(&["0, 5"]), Ok(Some(vec![0, 5])));
    assert_eq!(rc(&["person, bus"]), Ok(Some(vec![0, 5])));
    assert!(rc(&["not_a_class"]).is_err() && rc(&["99, 100"]).is_err());

    let (mut cache, mut encoded) = (EmbedCache::new(3), Vec::<String>::new());
    let mut enc = |refs: &[&str]| {
        encoded.extend(refs.iter().map(|s| (*s).to_string()));
        Ok(refs.iter().map(|s| vec![s.as_bytes()[0] as f32]).collect())
    };
    cache
        .get_or_encode(&mk(&["a", "b", "c"]), &mut enc)
        .unwrap();
    let got = cache.get_or_encode(&mk(&["a", "d"]), &mut enc).unwrap();
    assert_eq!(got, vec![vec![b'a' as f32], vec![b'd' as f32]]);
    cache.get_or_encode(&mk(&["a", "b"]), &mut enc).unwrap();
    assert_eq!(encoded, mk(&["a", "b", "c", "d", "b"]));
    assert!(cache.get_or_encode(&mk(&["e"]), |_| Ok(vec![])).is_err());

    let p = dec(Some(&[0]), false, None);
    assert_eq!((p.len(), &*p[0].label), (1, "person"));

    let kp = decode_keypoints(a, &[0.5, -0.5, 0.0], 1, 3, &meta);
    assert!((kp[0][0] - (168.0 - 80.0) / (480.0 / 810.0)).abs() < 1e-3);
    assert!((kp[0][1] - 80.0 / (640.0 / 1080.0)).abs() < 1e-3 && (kp[0][2] - 0.5).abs() < 1e-6);
    let mut kpts = vec![0.0f32; anchors * 3];
    kpts[a * 3..a * 3 + 3].copy_from_slice(&[0.5, -0.5, 2.0]);
    let ek = ExtraKpts {
        raw: &kpts,
        kpts: 1,
        kpt_dim: 3,
    };
    let ag = dec(None, true, Some(ek));
    assert_eq!((ag.len(), ag[0].class_id), (1, 5));
    assert!(ag[0].keypoints.as_ref().unwrap()[0][2] > 0.88);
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
        "conf": null, "iou": null, "max_det": null, "imgsz": null,
        "image_size": 640, "classes": ["person", 5],
    }))
    .unwrap();
    let raw = handle_detect(&m, Some("application/json"), "", &jbody).unwrap();
    let got: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(got["model"].as_str(), Some("yolo26n"));

    // Multipart form payload.
    let mut mp =
        b"--bnd\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.png\"\r\n\r\n"
            .to_vec();
    mp.extend_from_slice(&png);
    mp.extend_from_slice(
        b"\r\n--bnd\r\nContent-Disposition: form-data; name=\"conf\"\r\n\r\n0.5\r\n--bnd--\r\n",
    );
    let raw = handle_detect(&m, Some("multipart/form-data; boundary=bnd"), "", &mp).unwrap();
    let got: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(got["detections"].as_array().unwrap().len(), 1);

    let nbody = format!(
        r#"{{"image":"{}","conf":null,"iou":null,"max_det":null,"imgsz":null,"image_size":640,"classes":null}}"#,
        encode_b64(&png)
    );
    assert!(handle_detect(&m, Some("application/json"), "", nbody.as_bytes()).is_ok());
    let st = |md, q| {
        handle_detect(md, Some("image/png"), q, &png)
            .unwrap_err()
            .status
    };
    assert_eq!(
        (
            st(&m, "conf=2.0"),
            st(&m, "imgsz=4096"),
            st(&mock_model(false), "")
        ),
        (400, 400, 404)
    );
}

const HOME: &str = "person,car,truck,bicycle,motorcycle,dog,cat,bird,package,paper bag,wheelie bin,backpack,ball,toy";

fn ref_json(root: &std::path::Path, f: &str) -> Vec<Value> {
    serde_json::from_str(&std::fs::read_to_string(root.join(f)).unwrap()).unwrap()
}

#[test]
#[allow(clippy::disallowed_methods)]
fn pose_e2e() {
    let Ok(dir) = std::env::var("TESSERA_YOLOE_REF") else {
        return;
    };
    let root = std::path::Path::new(&dir);
    let bus = std::fs::read("/tmp/yolo26_cache/bus.jpg").unwrap();
    let (s, r, p) = (Default::default(), Default::default(), Default::default());
    let pt = root.join("yolo26s-pose.pt");
    let mut pose = YoloRunner::open(&pt, 640, Some("f32"), &r, &s, &p).unwrap();
    assert_eq!((pose.task(), pose.labels().len()), ("pose", 1));
    let got = pose.detect_bytes(&DetectRequest::new(bus)).unwrap();
    let want = ref_json(root, "pose26s_sq640_dets.json");
    assert_eq!(got.detections.len(), want.len());
    for (g, rf) in got.detections.iter().zip(&want) {
        assert!((g.confidence - rf["confidence"].as_f64().unwrap() as f32).abs() < 2e-2);
        let gk = g.keypoints.as_ref().unwrap();
        for (gp, rp) in gk.iter().zip(rf["keypoints"].as_array().unwrap()) {
            let d = |i: usize| (gp[i] - rp[i].as_f64().unwrap() as f32).abs();
            assert!(d(0) < 3.0 && d(1) < 3.0 && d(2) < 5e-2);
        }
    }
}

#[test]
#[allow(clippy::disallowed_methods)]
fn yoloe_e2e() {
    let Ok(dir) = std::env::var("TESSERA_YOLOE_REF") else {
        return;
    };
    let root = std::path::Path::new(&dir);
    let bus = std::fs::read("/tmp/yolo26_cache/bus.jpg").unwrap();
    let (s, r, p) = (Default::default(), Default::default(), Default::default());
    let opts = YoloOptions {
        weight_dtype: Some("f32".into()),
        clip_path: Some(root.join("mobileclip2_b.ts")),
        classes: vec![HOME.into()],
    };
    let pt = root.join("yoloe-26l-seg.pt");
    let mut ye = YoloRunner::open_with(&pt, 640, &opts, &r, &s, &p).unwrap();
    assert_eq!((ye.task(), ye.labels().len()), ("open_vocab", 14));
    let cs = |t: &str| Some(t.split(',').map(Into::into).collect());
    let ref_14 = ref_json(root, "yoloe26l_14_sq640_dets.json");
    let got_14 = ye.detect_bytes(&DetectRequest::new(bus.clone())).unwrap();
    assert_eq!(got_14.detections.len(), ref_14.len());
    let mut sub = DetectRequest::new(bus.clone());
    sub.classes = cs("person");
    let got_s = ye.detect_bytes(&sub).unwrap();
    assert_eq!(got_s.detections.len(), ref_14.len());
    let mut adhoc = DetectRequest::new(bus);
    adhoc.classes = cs("bus,person,glasses,backpack");
    let got_a = ye.detect_bytes(&adhoc).unwrap();
    let ref_a = ref_json(root, "yoloe26l_adhoc_sq640_dets.json");
    assert_eq!(got_a.detections.len(), ref_a.len());
    for (g, rf) in got_a.detections.iter().zip(&ref_a) {
        assert_eq!(g.label.as_str(), rf["label"].as_str().unwrap());
        assert!((g.confidence - rf["confidence"].as_f64().unwrap() as f32).abs() < 2e-2);
    }
}

#[test]
fn detect_into_f32() {
    let raw = vec![1.25f32, -2.5, 3.75, 4.0];
    let ptr = raw.as_ptr();
    let t = tessera_engine::Tensor::f32(vec![2, 2], raw);
    let back = t.into_f32().unwrap();
    assert_eq!(back.as_ptr(), ptr, "expected zero-copy move");
    assert_eq!(back, vec![1.25, -2.5, 3.75, 4.0]);

    let z = tessera_engine::Tensor::zeros(vec![4], tessera_engine::DType::F32);
    assert_eq!(z.into_f32().unwrap(), vec![0.0; 4]);
}

#[test]
#[allow(clippy::disallowed_methods)]
fn detector_concurrent_batch_e2e() {
    let Ok(dir) = std::env::var("TESSERA_YOLO26_REF") else {
        return;
    };
    let root = std::path::Path::new(&dir);
    let bus = std::fs::read(root.join("bus.jpg")).unwrap();
    let pt = root.join("yolo26n.pt");
    let opts = YoloOptions {
        weight_dtype: Some("f16".into()),
        ..Default::default()
    };
    let (s, r, p) = (Default::default(), Default::default(), Default::default());
    let det = Arc::new(crate::detect::Detector::open_with(&pt, 640, opts, &r, &s, &p).unwrap());
    let want = det.detect(&DetectRequest::new(bus.clone())).unwrap();
    assert_eq!(want.detections.len(), 5);
    let results: Vec<_> = std::thread::scope(|sc| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let d = det.clone();
                let b = bus.clone();
                sc.spawn(move || d.detect(&DetectRequest::new(b)).unwrap())
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for got in results {
        assert_eq!(got.detections.len(), want.detections.len());
        for (g, w) in got.detections.iter().zip(&want.detections) {
            assert_eq!(g.label, w.label);
            assert!((g.confidence - w.confidence).abs() < 2e-3);
        }
    }
}

#[test]
#[allow(clippy::disallowed_methods)]
fn detect_sizer_counts() {
    use tessera_engine::{PathSeg, Pick, Settings, sizer, yolo26};
    let g = yolo26::program(&yolo26::Config::preset(yolo26::Scale::N, 32));
    let (mut hdr, mut off) = (serde_json::Map::new(), 0usize);
    for w in &g.weights {
        let dim = |e: &tessera_engine::DimExpr| e.value(&g.dims, &|_| None).unwrap() as usize;
        let sh: Vec<usize> = w.ty.shape.0.iter().map(dim).collect();
        let n = sh.iter().product::<usize>() * 4;
        let meta = json!({"dtype": "F32", "shape": sh, "data_offsets": [off, off + n]});
        hdr.insert(PathSeg::dotted(&w.path), meta);
        off += n;
    }
    let h = serde_json::to_vec(&Value::Object(hdr)).unwrap();
    let mut buf = (h.len() as u64).to_le_bytes().to_vec();
    buf.extend_from_slice(&h);
    buf.resize(buf.len() + off, 0);
    let tag = format!("tessera_detect_sizer_{}.safetensors", std::process::id());
    let path = std::env::temp_dir().join(tag);
    std::fs::write(&path, buf).unwrap();
    let s = Settings {
        backend: Pick::Cpu,
        ..Default::default()
    };
    let (o, r, p) = Default::default();
    let guard = sizer::sizing();
    drop(crate::detect::Detector::open_with(&path, 32, o, &r, &s, &p).unwrap());
    let sized = guard.sized();
    let _ = std::fs::remove_file(&path);
    let ok = sized.weights > 0 && sized.scratch > 0 && sized.largest > 0;
    assert!(ok, "{sized:?}");
}
