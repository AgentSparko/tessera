//! Verifies 64-bit element offset widening in `Join`.

use tessera_codegen::Dialect;
use tessera_kernel_registry::join::Join;
use tessera_steps::form::F32_FORM;
use tessera_steps::{Extent, Kernel, Source};

fn make_join(left: usize, right: usize, rows: usize) -> Join {
    Join {
        left,
        right,
        rows: Extent::Fixed(rows),
        a_form: F32_FORM,
        b_form: F32_FORM,
        out_form: F32_FORM,
    }
}

#[test]
fn offsets_widen() {
    // Cases 1 and 3 overflow u32 offsets or widths.
    let cases: [([usize; 3], &[&str], &[&str]); 3] = [
        (
            [65_536, 65_536, 32_769],
            &[
                "(u64)gid * (u64)4",
                "(u64)row * (u64)left",
                "(u64)row * (u64)right",
            ],
            &["(u64)(gid * 4)", "(row * left)"],
        ),
        (
            [65_535, 65_535, 32_768],
            &[
                "(u64)left + (u64)right",
                "row * (u64)left",
                "row * (u64)right",
            ],
            &["(row * left)", "(row * right)"],
        ),
        (
            [2_147_483_648, 2_147_483_648, 1],
            &["left4 + (right / 4)"],
            &["(left + right)"],
        ),
    ];
    for ([left, right, rows], has, lacks) in cases {
        let Source::Made(body) = make_join(left, right, rows).source() else {
            panic!("join is generated");
        };
        let text = body.text().render(Dialect::Metal);
        for want in has {
            assert!(text.contains(want), "expected {want}:\n{text}");
        }
        for bad in lacks {
            assert!(!text.contains(bad), "found u32 wrap {bad}:\n{text}");
        }
    }
}

#[test]
fn bounds_check() {
    assert!(make_join(0, 0, 2).fits());
    assert!(make_join(65_536, 65_536, 32_769).fits());
    assert!(make_join(2_147_483_648, 2_147_483_648, 1).fits());
    assert!(make_join(65_535, 65_535, 32_768).fits());
    assert!(!make_join(65_535, 65_535, 32_769).fits());
    assert!(!make_join(4_294_967_296, 4_294_967_296, 1).fits());
    assert!(!make_join(65_536, 65_536, 131_072).fits());
}
