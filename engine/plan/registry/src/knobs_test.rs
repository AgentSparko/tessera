use crate::{Knob, Knobs, find_knob, register_knob};
use tessera_steps::{define_prefix, prefixed};

#[test]
fn knobs_and_prefixes() {
    assert_eq!(Knobs::split_flag("k:n=42").unwrap(), ("k", "n", 42));
    assert!(Knobs::split_flag("bad_spec").is_err());

    register_knob(Knob {
        kernel: "guest_test_k",
        name: "tile",
        least: 8,
        most: 64,
        default: Some(16),
        legacy_env: None,
    });
    assert!(find_knob("guest_test_k", "tile").is_some());
    let mut k = Knobs::default();
    k.parse("guest_test_k:tile=16").unwrap();
    assert_eq!(k.get("guest_test_k", "tile"), Some(16));
    assert!(k.parse("guest_test_k:tile=128").is_err());

    let mut explicit = Knobs::default();
    explicit.parse("ranks:own_rows=12").unwrap();
    let merged = explicit.with_legacy(&[
        ("ranks:own_rows".into(), 16),
        ("ranks:split_rows".into(), 32),
    ]);
    assert_eq!(merged.rank_thresholds(), (12, 32));

    let def = define_prefix([("BLK_N", "16"), ("USE_X", "1")]).unwrap();
    assert!(def.contains("#define BLK_N 16\n#define USE_X 1\n#line 1\n"));
    assert!(define_prefix([("1bad", "2")]).is_err());
    let base: &'static str = "void f() {}";
    assert!(std::ptr::eq(prefixed("", base), base));
    assert_ne!(prefixed(&def, base), base);
}

#[test]
fn scoped_plain_knobs() {
    for name in ["k", "only"] {
        register_knob(Knob {
            kernel: "scope_test",
            name,
            least: 1,
            most: 64,
            default: None,
            legacy_env: None,
        });
    }
    let mut knobs = Knobs::default();
    for spec in [
        "scope_test:k=4",
        "scope_test:k=8,rows=1..4",
        "scope_test:k=16,chip=sm_121",
        "scope_test:k=32,rows=1..4,chip=sm_121",
        "scope_test:k=2,chip=applegpu_g15s",
        "scope_test:only=12,rows=0..8",
        "scope_test:only=24,chip=sm_121",
    ] {
        knobs.parse(spec).unwrap();
    }
    assert_eq!(
        (
            knobs.get("scope_test", "k"),
            knobs.get("scope_test", "only")
        ),
        (Some(4), None)
    );
    assert_eq!(knobs.resolved(), vec![("scope_test:k".into(), 4)]);
    for (rows, chip, want_k, want_only) in [
        (Some(2), "sm_120", Some(8), Some(12)),
        (Some(16), "sm_120", Some(4), None),
        (Some(2), "sm_121", Some(32), Some(24)),
        (Some(16), "sm_121", Some(16), Some(24)),
        (Some(2), "applegpu_g15s", Some(2), Some(12)),
        (None, "sm_120", Some(4), None),
        (None, "sm_121", Some(16), Some(24)),
    ] {
        let s = knobs.for_plan(rows, chip);
        assert_eq!(
            (s.get("scope_test", "k"), s.get("scope_test", "only")),
            (want_k, want_only),
            "{rows:?} {chip}"
        );
    }
    let scoped = knobs.for_plan(Some(2), "sm_121");
    assert_eq!(
        scoped.resolved(),
        vec![("scope_test:k".into(), 32), ("scope_test:only".into(), 24)]
    );
    assert_eq!(
        knobs.for_plan(Some(16), "sm_120").resolved(),
        vec![("scope_test:k".into(), 4)]
    );
    assert_eq!(knobs, scoped);
    let raw = serde_json::to_value(&scoped).unwrap();
    assert_eq!(raw, serde_json::to_value(&knobs).unwrap());
    assert_eq!(serde_json::from_value::<Knobs>(raw).unwrap(), knobs);
    let mut later = Knobs::default();
    later.parse("scope_test:k=6").unwrap();
    assert_eq!(
        knobs
            .then(&later)
            .for_plan(Some(2), "sm_121")
            .get("scope_test", "k"),
        Some(6)
    );
    assert_eq!(
        Knobs::split_flag("k:n=42,rows=1..4,chip=sm_121").unwrap(),
        ("k", "n", 42)
    );
    assert!(Knobs::split_flag("k:n=42,cols=3").is_err());
}

#[test]
fn lossy_knobs() {
    for name in [
        "fp8_q",
        "mla_mx8",
        "gqa_mx8",
        "fast_exp2",
        "qt_mx8",
        "fast_tanh",
        "mxint8_bf16_x",
        "mx8_tc",
        "mx8_tc_min_rpe",
        "mx8_dual_ob",
    ] {
        assert!(crate::is_lossy_knob(name), "expected {name} to be lossy");
    }
    for name in ["tile", "min_rows_per_expert", "router", "two_shot_bytes"] {
        assert!(!crate::is_lossy_knob(name), "expected {name} lossless");
    }
}
