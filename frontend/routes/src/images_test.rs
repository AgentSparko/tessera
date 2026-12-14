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
        }
    }
    fn generate(&self, _: &str, _: usize, _: u32, _: usize) -> Result<Vec<Image>, Error> {
        Err(Box::new(Refused("too long".into(), "prompt")))
    }
}
#[test]
fn pictures() {
    let slot = loaded(&Arc::new(MockGenerator::default()), false);
    let body = json!({"prompt": "a duck", "n": 2, "size": "4x4", "seed": 7});
    let (status, got) = json(&slot, "/v1/images/generations", Some(body));
    assert_eq!((status, got["data"].as_array().unwrap().len()), (200, 2));
    // The PNG signature, in base64.
    assert!(
        got["data"][1]["b64_json"]
            .as_str()
            .unwrap()
            .starts_with("iVBORw0KGgo")
    );
    for (field, value) in [
        ("size", json!("4x2")),
        ("n", json!(11)),
        ("response_format", json!("url")),
    ] {
        let body = json!({"prompt": "a", field: value});
        refused(&slot, "/v1/images/generations", body, field);
    }
    let bad = loaded_as(&Arc::new(MockGenerator::default()), |m| {
        m.image = Some(Arc::new(Refusing));
        m.strict = false;
    });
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
    let raw = serde_json::json!([
        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64}")}},
        {"type": "text", "text": "describe"},
    ]);
    let parts: Vec<crate::images::ChatPart> = serde_json::from_value(raw).unwrap();
    let (content, mp, imgs) = crate::images::decode_chat_parts(parts).unwrap();
    assert!(content.is_none());
    assert_eq!(mp.unwrap().len(), 2);
    assert_eq!(imgs, vec![b"pngdata".to_vec()]);
}
