//! An expert-split mixed set is sized from its own experts.

use crate::form::Pins;
use tessera_steps::Share;
use tessera_steps::form::named;

#[test]
fn expert_split_sizes() {
    let (out, inp) = (128usize, 256usize);
    let mut pins = Pins::default().pin("w", named("trellis_mix").unwrap());
    pins.mixed.insert("w".into(), vec![2, 2, 3, 4]);
    let size = |first| {
        let share = Share {
            axis: 0,
            first,
            count: 2,
            whole: 4,
            inner: out * inp,
            outer_axis: None,
        };
        pins.mixed_bytes("w", Some(share), &[2, out, inp]).unwrap()
    };
    // Widths 3 + 4 against 2 + 2: three more bits.
    assert_eq!(size(2) - size(0), out * inp / 8 * 3);
}

#[test]
fn act_dtypes_parse_overlay() {
    use crate::form::{ActDtype, ActDtypes};
    let all = ActDtypes::parse("fp4").unwrap();
    assert_eq!((all.dense, all.moe), (ActDtype::Fp4, ActDtype::Fp4));
    assert_eq!(all.format_spec(), "fp4");
    let scoped = ActDtypes::parse("moe=fp4,dense=int8").unwrap();
    assert_eq!((scoped.dense, scoped.moe), (ActDtype::Int8, ActDtype::Fp4));
    assert_eq!(scoped.format_spec(), "dense=int8,moe=fp4");
    let overlaid = ActDtypes::parse("fp8")
        .unwrap()
        .overlay(ActDtypes::parse("moe=fp4").unwrap());
    assert_eq!(
        (overlaid.dense, overlaid.moe),
        (ActDtype::Fp8, ActDtype::Fp4)
    );
    assert!(ActDtypes::parse("other=fp4").is_err());
    assert!(ActDtypes::parse("bogus").is_err());
}
