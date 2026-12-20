use super::split::{can_rs_norm, can_split_sum, can_two_norm, norm_flags, one_norm_grid};
use crate::arx::{SINGLE_CTA_BYTES, TWO_SHOT_BYTES, default_two_shot, resolve_knobs};
use tessera_lower::Knobs;
use tessera_mem::DType;
use tessera_run::AddNorm;

#[test]
fn split_phase_eligibility() {
    let mut off = Knobs::default();
    off.parse("arx_sum:split_phase=0").unwrap();
    let mut chip_off = Knobs::default();
    chip_off.parse("arx_sum:split_phase=0,chip=sm_121").unwrap();
    assert!(resolve_knobs(&Knobs::default(), "sm_121a", 48, 6, 2).split_phase);
    assert!(!resolve_knobs(&off, "sm_121a", 48, 6, 2).split_phase);
    assert!(resolve_knobs(&chip_off, "sm_121a", 48, 6, 2).split_phase);
    let ok = |sp, br, m, nr, ts, n| can_split_sum(sp, br, m, nr, ts, n, DType::Bf16);
    let ts6 = default_two_shot(6);
    assert!(ok(true, false, true, 6, ts6, 4 * 3584));
    assert!(!ok(true, false, true, 6, ts6, 1024 * 3584));
    assert!(!ok(false, false, true, 6, ts6, 4 * 3584));
    assert!(!ok(true, true, true, 6, ts6, 4 * 3584));
    assert!(ok(true, false, false, 4, TWO_SHOT_BYTES, 4 * 3584));
    assert!(!ok(true, false, false, 4, TWO_SHOT_BYTES, 1024 * 3584));
    assert!(can_two_norm(2048, 6144, DType::Fp8, 4));
    assert!(can_two_norm(64, 6144, DType::Fp8, 4));
    assert!(!can_two_norm(2040, 6144, DType::Fp8, 4));
    assert!(!can_two_norm(2048, 6160, DType::Fp8, 4));
    assert!(!can_two_norm(2048, 8208, DType::Bf16, 4));
    assert!(can_rs_norm(512, 6144, DType::Fp8, 4));
    assert!(can_rs_norm(16, 6144, DType::Bf16, 4));
    assert!(!can_rs_norm(510, 6144, DType::Fp8, 4));
    assert!(!can_rs_norm(512, 6160, DType::Fp8, 4));
    assert!(!can_rs_norm(512, 8208, DType::Bf16, 4));
    assert!(!can_rs_norm(2048, 6144, DType::Bf16, 2));
    assert!(!can_rs_norm(512, 9216, DType::Bf16, 2));
    assert!(!can_rs_norm(16, 6144, DType::F16, 2));
    let a = AddNorm {
        from: 0,
        resid: 0,
        weight: 0,
        out: 0,
        save: Some(0),
        rows: 2048,
        width: 6144,
        eps: 1e-5,
        wire: DType::Fp8,
        w_bf16: true,
        io_bf16: true,
        resid_bf16: false,
        out_bf16: true,
        save_bf16: false,
        ar_round_bf16: false,
        plus_one: false,
    };
    let f = |p, r| {
        let mut x = a;
        (x.plus_one, x.ar_round_bf16) = (p, r);
        norm_flags(&x)
    };
    assert_eq!(f(false, false), 0b10101);
    assert_eq!(f(false, true), 0b110101);
    assert_eq!(f(true, false), 0b1010101);
    assert_eq!(f(true, true), 0b1110101);
    // 3-row 4096 BF16 (24 KiB) collapses add_norm to 1 CTA.
    assert_eq!(one_norm_grid(3 * 4096 * 2, SINGLE_CTA_BYTES, 3, 48), 1);
    assert_eq!(one_norm_grid(4 * 4096 * 2, SINGLE_CTA_BYTES, 4, 48), 1);
    assert_eq!(one_norm_grid(8 * 4096 * 2, SINGLE_CTA_BYTES, 8, 48), 8);
}
