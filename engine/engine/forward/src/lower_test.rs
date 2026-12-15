use crate::Lower;
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Compute, Dtype, Pins, Site};

#[test]
fn lower_stage_merges() {
    let p = |s: &str| Dtype::parse(s).unwrap();
    let mut lo = Lower::default();
    lo.recipe.shape.set("tiled:band", 64).unwrap();
    lo.recipe.dtype = vec![p(":operand=bf16")];
    let s = lo.stage(Pins::default().pin("w", BF16_FORM));
    assert!(s.pins.is_native() && s.compute == Compute::Bf16);
    assert_eq!(s.pins.named[0].1.name(), "bf16");
    assert_eq!(s.shape.get("tiled", "band"), Some(64));
    let mut site = Lower::default();
    site.recipe.pins = Pins::default().site(Site::Norm, F32_FORM);
    for l in [Lower::default(), site] {
        let v = l.stage_bf16(Pins::default());
        assert!(v.pins.activations.name() == "bf16" && v.compute == Compute::Bf16);
    }
    let (a, b) = ("@activation=f32", ":operand=f32");
    for flags in [vec![a], vec![a, b], vec![b, a]] {
        let mut l = Lower::default();
        l.recipe.dtype = flags.into_iter().map(p).collect();
        let g = l.stage_bf16(Pins::default());
        assert!(g.pins.activations.name() == "f32" && g.compute == Compute::Exact);
        assert!(!l.stage(Pins::default()).pins.is_native());
    }
    let dir = tessera_testkit::Scratch::new("lower-manifest");
    std::fs::create_dir_all(dir.join("transformer/manifests")).unwrap();
    lo.manifest = Some("k4".into());
    assert_eq!(lo.diffusers_manifest(&dir, true), Some("k4"));
    assert_eq!(lo.diffusers_manifest(&dir, false), None);
}
