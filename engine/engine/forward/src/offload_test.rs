use crate::offload::{diffusers_bytes, needs_offload};

#[test]
fn diffusers_offload_sizes() {
    let dir = tessera_testkit::Scratch::new("diffusers-bytes");
    for d in ["transformer/dense", "text_encoder/experts", "vae"] {
        std::fs::create_dir_all(dir.join(d)).unwrap();
    }
    std::fs::write(dir.join("transformer/dense/a.safetensors"), [0u8; 100]).unwrap();
    std::fs::write(dir.join("text_encoder/experts/b.bin"), [0u8; 250]).unwrap();
    std::fs::write(dir.join("vae/c.safetensors"), [0u8; 50]).unwrap();
    std::fs::write(dir.join("transformer/config.json"), [0u8; 999]).unwrap();
    assert_eq!(diffusers_bytes(&dir), 400);
    let g = 1u64 << 30;
    assert!(needs_offload(19 * g, 24 * g, false) && !needs_offload(11 * g, 24 * g, false));
    assert!(needs_offload(19 * g, 32 * g, true) && !needs_offload(0, 24 * g, false));
}
