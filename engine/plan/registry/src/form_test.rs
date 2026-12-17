//! An expert-split mixed set is sized from its own experts.

use crate::form::Pins;
use tessera_codegen::form::named;
use tessera_steps::Share;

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
