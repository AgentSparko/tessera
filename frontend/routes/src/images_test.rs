use crate::mocks::{MockGenerator, json, loaded, loaded_as, refused};
use serde_json::json;
use std::sync::Arc;
use tessera_tasks::Error;
use tessera_tasks::api::{GenerateImage, Image, Refused, Sizes};
struct Refusing;
impl GenerateImage for Refusing {
    fn sizes(&self) -> Sizes {
        Sizes {
            step: 4,
            largest: 4,
            default: 4,
            rectangular: false,
        }
    }
    fn generate(&self, _: &str, _: usize, _: u32, _: [usize; 2]) -> Result<Vec<Image>, Error> {
        Err(Box::new(Refused("too long".into(), "prompt")))
    }
}
#[test]
fn pictures() {
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    for size in ["4x4", "8x4", "4x8", "16x4"] {
        let body = json!({"prompt": "a duck", "n": 2, "size": size, "seed": 7});
        let (status, got) = json(&slot, "/v1/images/generations", Some(body));
        assert_eq!((status, got["data"].as_array().unwrap().len()), (200, 2));
        // The PNG signature, in base64.
        let b64 = got["data"][1]["b64_json"].as_str().unwrap();
        assert!(b64.starts_with("iVBORw0KGgo"));
    }
    for (k, v) in [
        ("size", json!("5x4")),
        ("size", json!("10x8")),
        ("size", json!("18x2")),
        ("size", json!("wide")),
        ("n", json!(11)),
        ("response_format", json!("url")),
    ] {
        refused(
            &slot,
            "/v1/images/generations",
            json!({"prompt": "a", k: v}),
            k,
        );
    }
    let bad = loaded_as(&Arc::new(MockGenerator::default()), |m| {
        m.image = Some(Arc::new(Refusing));
        m.strict = false;
    });
    refused(
        &bad,
        "/v1/images/generations",
        json!({"prompt": "x", "size": "4x2"}),
        "size",
    );
    refused(
        &bad,
        "/v1/images/generations",
        json!({"prompt": "x"}),
        "prompt",
    );
}
#[test]
fn chat_image_url_parts() {
    let b64 = crate::base64(b"pngdata");
    let raw = json!([
        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64}")}},
        {"type": "text", "text": "describe"},
    ]);
    let parts: Vec<crate::images::ChatPart> = serde_json::from_value(raw).unwrap();
    let (c, mp, imgs) = crate::images::decode_chat_parts(parts).unwrap();
    assert!(c.is_none() && mp.unwrap().len() == 2 && imgs == vec![b"pngdata".to_vec()]);
}
