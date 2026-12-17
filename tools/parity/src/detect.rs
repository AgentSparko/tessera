//! YOLO26 image bytes to detections through `tessera_tasks`, against Ultralytics.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tessera_tasks::api::{Detect, DetectRequest};
use tessera_tasks::detect::{Detector, YoloOptions};

const HOME: &str = "person,car,truck,bicycle,motorcycle,dog,cat,bird,package,paper bag,wheelie bin,backpack,ball,toy";

/// The folder `var` names, or a skip message.
#[allow(clippy::disallowed_methods)]
fn root(var: &str) -> Option<PathBuf> {
    let dir = std::env::var(var).ok().map(PathBuf::from);
    if dir.is_none() {
        eprintln!("{var} is not set: skipped");
    }
    dir
}

fn ref_json(root: &Path, f: &str) -> Vec<Value> {
    serde_json::from_str(&std::fs::read_to_string(root.join(f)).unwrap()).unwrap()
}

fn open(pt: &Path, opts: YoloOptions) -> Detector {
    let (s, r, p) = (Default::default(), Default::default(), Default::default());
    Detector::open_with(pt, 640, opts, &r, &s, &p).unwrap()
}

fn f32_weights() -> YoloOptions {
    YoloOptions {
        weight_dtype: Some("f32".into()),
        ..Default::default()
    }
}

/// Pose26 detections of the bus image.
pub fn pose_e2e() {
    let Some(root) = root("TESSERA_YOLOE_REF") else {
        return;
    };
    let bus = std::fs::read("/tmp/yolo26_cache/bus.jpg").unwrap();
    let pose = open(&root.join("yolo26s-pose.pt"), f32_weights());
    assert_eq!((pose.info().task, pose.info().classes.len()), ("pose", 1));
    let got = pose.detect(&DetectRequest::new(bus)).unwrap();
    let want = ref_json(&root, "pose26s_sq640_dets.json");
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

/// YOLOE-26 detections: 14 classes, one class, ad hoc prompts.
pub fn yoloe_e2e() {
    let Some(root) = root("TESSERA_YOLOE_REF") else {
        return;
    };
    let bus = std::fs::read("/tmp/yolo26_cache/bus.jpg").unwrap();
    let opts = YoloOptions {
        clip_path: Some(root.join("mobileclip2_b.ts")),
        classes: vec![HOME.into()],
        ..f32_weights()
    };
    let ye = open(&root.join("yoloe-26l-seg.pt"), opts);
    assert_eq!(
        (ye.info().task, ye.info().classes.len()),
        ("open_vocab", 14)
    );
    let cs = |t: &str| Some(t.split(',').map(Into::into).collect());
    let ref_14 = ref_json(&root, "yoloe26l_14_sq640_dets.json");
    let got_14 = ye.detect(&DetectRequest::new(bus.clone())).unwrap();
    assert_eq!(got_14.detections.len(), ref_14.len());
    let mut sub = DetectRequest::new(bus.clone());
    sub.classes = cs("person");
    let got_s = ye.detect(&sub).unwrap();
    let persons = ref_14.iter().filter(|d| d["label"] == "person").count();
    assert_eq!(got_s.detections.len(), persons);
    let mut adhoc = DetectRequest::new(bus);
    adhoc.classes = cs("bus,person,glasses,backpack");
    let got_a = ye.detect(&adhoc).unwrap();
    let ref_a = ref_json(&root, "yoloe26l_adhoc_sq640_dets.json");
    assert_eq!(got_a.detections.len(), ref_a.len());
    for (g, rf) in got_a.detections.iter().zip(&ref_a) {
        assert_eq!(g.label.as_str(), rf["label"].as_str().unwrap());
        assert!((g.confidence - rf["confidence"].as_f64().unwrap() as f32).abs() < 2e-2);
    }
}

/// Four parallel requests match one request alone.
pub fn concurrent_batch_e2e() {
    let Some(root) = root("TESSERA_YOLO26_REF") else {
        return;
    };
    let bus = std::fs::read(root.join("bus.jpg")).unwrap();
    let opts = YoloOptions {
        weight_dtype: Some("f16".into()),
        ..Default::default()
    };
    let det = Arc::new(open(&root.join("yolo26n.pt"), opts));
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
