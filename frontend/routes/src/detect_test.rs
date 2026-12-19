use crate::detect::handle_detect;
use crate::mocks::{MockGenerator, loaded_as};
use serde_json::{Value, json};
use std::sync::Arc;
use tessera_http::base64;
use tessera_tasks::api::{Image, Model};

/// The mock model, with or without the detector.
fn mock_model(with_detect: bool) -> Model {
    let slot = loaded_as(&Arc::new(MockGenerator::default()), |m| {
        m.detect = m.detect.take().filter(|_| with_detect);
    });
    Arc::into_inner(slot).unwrap().into_inner().unwrap()
}

#[test]
fn detect_http() {
    let m = mock_model(true);
    let image = Image {
        width: 4,
        height: 4,
        rgba: vec![128u8; 4 * 4 * 4],
    };
    let png = image.png().unwrap();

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
        "image": format!("data:image/png;base64,{}", base64(&png)),
        "conf": null, "iou": null, "max_det": null, "imgsz": null,
        "image_size": 640, "classes": ["person", 5],
    }))
    .unwrap();
    let raw = handle_detect(&m, Some("application/json"), "", &jbody).unwrap();
    let got: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(got["model"].as_str(), Some("m"));

    // Multipart form payload.
    let part = |head: &str| format!("--B\r\nContent-Disposition: form-data; {head}\r\n\r\n");
    let mut mp = part("name=\"file\"; filename=\"a.png\"").into_bytes();
    mp.extend(&png);
    mp.extend(format!("\r\n{}0.5\r\n--B--\r\n", part("name=\"conf\"")).as_bytes());
    let kind = "multipart/form-data; boundary=B";
    let raw = handle_detect(&m, Some(kind), "", &mp).unwrap();
    let got: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(got["detections"].as_array().unwrap().len(), 1);

    let nbody = format!(
        r#"{{"image":"{}","conf":null,"iou":null,"max_det":null,"imgsz":null,"image_size":640,"classes":null}}"#,
        base64(&png)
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
