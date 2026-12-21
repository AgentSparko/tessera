use crate::recipe::keep_bf16_kept;
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM};
use tessera_lower::{Dtype, Pins, Recipe};
use tessera_rules as _;

#[test]
fn keep_bf16_kept_guards() {
    let mut recipe = Recipe {
        pins: Pins::default().kept(BF16_FORM),
        dtype: vec![
            Dtype::parse("@kept=fp8").unwrap(),
            Dtype::parse("*@kept=int4").unwrap(),
        ],
        ..Recipe::default()
    };
    recipe.settle();
    assert_eq!(recipe.pins.kept.name(), FP8_FORM.name());
    keep_bf16_kept(&mut recipe);
    assert_eq!(recipe.pins.kept.name(), BF16_FORM.name());
    let bf16 = |f: &dyn tessera_lower::form::Load| f.name() == BF16_FORM.name();
    assert!(recipe.pins.spots.iter().all(|s| s.kept.is_none_or(bf16)));
    let mut f32_recipe = Recipe {
        pins: Pins::default().kept(BF16_FORM),
        dtype: vec![Dtype::parse("@kept=f32").unwrap()],
        ..Recipe::default()
    };
    f32_recipe.settle();
    keep_bf16_kept(&mut f32_recipe);
    assert_eq!(f32_recipe.pins.kept.name(), F32_FORM.name());
}
