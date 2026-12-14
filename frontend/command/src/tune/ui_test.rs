use super::ui::{Dashboard, visible_len};
use serde_json::json;
use std::time::Duration;
use tessera_tern::tune_state::{StageState, friendly_change, friendly_regime, friendly_stage};

#[test]
fn friendly_labels() {
    assert_eq!(friendly_stage("rules"), "Kernel Selection");
    assert_eq!(friendly_stage("launch"), "GPU Scheduling");
    assert_eq!(friendly_stage("shape"), "Kernel Shapes");
    assert_eq!(friendly_regime("decode", 1, 128), "Single-User Reply (C1)");
    assert_eq!(
        friendly_regime("decode", 4, 128),
        "Multi-User Throughput (C4)"
    );
    assert_eq!(friendly_regime("prefill", 1, 2048), "Prompt Speed (2K)");
    assert_eq!(
        friendly_change("launch.pdl", "false"),
        (
            "Disabled GPU kernel launch overlap".into(),
            "launch.pdl=false".into()
        )
    );
    assert_eq!(
        friendly_change("lane_norm:warps,rows=1..1", "6"),
        (
            "Tuned GPU warp count on lane_norm".into(),
            "lane_norm:warps=6".into()
        )
    );
    assert_eq!(
        friendly_change("barred", "mxfp8_decode").0,
        "Bypassed slower kernel mxfp8_decode"
    );
}

#[test]
fn live_and_summary() {
    let mut ui = Dashboard::new(false, true, 88);
    let mut log = Vec::new();
    let events = [
        (
            "init",
            json!({
                "model": "Qwen4-35B-A3B", "device": "NVIDIA RTX 5090", "ranked": false,
                "regimes": [
                    { "label": "128x32x1:decode", "target": "decode", "streams": 1, "prompt_tokens": 128 },
                    { "label": "128x32x4:decode", "target": "decode", "streams": 4, "prompt_tokens": 128 },
                    { "label": "2048x1x1:prefill", "target": "prefill", "streams": 1, "prompt_tokens": 2048 }
                ],
                "stages": ["rules", "launch", "shape", "engine"], "max_trials": 60, "output": "tuned/recipe.toml"
            }),
        ),
        (
            "baseline",
            json!({"drafted": false, "regimes": [{"score": 138.2, "spills": 0}, {"score": 105.5, "spills": 0}, {"score": 9880.0, "spills": 0}]}),
        ),
        ("parity", json!({"enabled": true})),
        ("stage_start", json!({"stage": "rules", "regime_index": 0})),
        (
            "trial",
            json!({"stage": "rules", "regime_index": 0, "knob": "barred", "value": "mxfp8_decode", "status": "accepted", "gain_pct": 4.8, "scores": [144.8, 108.1, 10020.0]}),
        ),
        (
            "stage_done",
            json!({"stage": "rules", "kept": 1, "evaluated": 6, "skipped": 2}),
        ),
        ("stage_start", json!({"stage": "launch", "regime_index": 0})),
        (
            "trial",
            json!({"stage": "launch", "regime_index": 0, "knob": "launch.pdl", "value": false, "status": "accepted", "gain_pct": 2.6, "scores": [148.6, 111.0, 10240.0]}),
        ),
        (
            "trial",
            json!({"stage": "launch", "regime_index": 0, "knob": "compute", "value": "bf16", "status": "quality", "gain_pct": 1.9}),
        ),
        (
            "stage_done",
            json!({"stage": "launch", "kept": 1, "evaluated": 5, "skipped": 1}),
        ),
        ("stage_start", json!({"stage": "shape", "regime_index": 1})),
        (
            "trial",
            json!({"stage": "shape", "regime_index": 0, "knob": "lane_norm:warps,rows=1..1", "value": 6, "status": "accepted", "gain_pct": 2.0, "scores": [151.6, 111.0, 10240.0]}),
        ),
        (
            "trial",
            json!({"stage": "shape", "regime_index": 1, "knob": "cuda_decode_sunk:splits,rows=2..4", "value": 24, "status": "accepted", "gain_pct": 2.5, "scores": [151.6, 113.8, 10240.0]}),
        ),
        (
            "trial",
            json!({"stage": "shape", "regime_index": 2, "knob": "picked_trellis_moe_prefill:bm,rows=5..2048", "value": 128, "status": "accepted", "gain_pct": 3.7, "scores": [151.6, 113.8, 10615.0]}),
        ),
        (
            "trial",
            json!({"stage": "shape", "regime_index": 1, "knob": "picked_trellis_decode:fc1_split_k", "value": 8, "status": "spill"}),
        ),
        (
            "trial",
            json!({"stage": "shape", "regime_index": 1, "knob": "k:w", "value": 8, "status": "noop"}),
        ),
        (
            "trying",
            json!({"stage": "shape", "regime_index": 1, "knob": "cuda_decode_sunk:splits,rows=2..4", "value": 32, "evaluated": 38, "skipped": 14}),
        ),
    ];
    for (k, v) in &events {
        if let Some(line) = ui.apply_event(k, v) {
            log.push(line);
        }
    }
    let plain = ui.render_frame(88, false, Duration::from_secs(258));
    let color = ui.render_frame(88, true, Duration::from_secs(258));
    assert!(plain.contains("TESSERA AUTOTUNE") && plain.contains("138.2 ->   151.6 tok/s"));
    assert!(plain.contains("2 blocked (1 spill, 1 parity, 0 guard)"));
    assert!(color.contains("\x1b[36m") && ui.state.stages[0].state == StageState::Done);
    for w in [42, 46, 72, 80, 88] {
        let frame = ui.render_frame(w, true, Duration::from_secs(258));
        assert!(
            frame.lines().all(|l| visible_len(l) <= w),
            "overflow at {w}"
        );
    }
    for (w, h) in [(80, 24), (42, 16), (88, 20)] {
        let bounded =
            super::ui::render_live_bounded(&ui.state, w, h, true, Duration::from_secs(258));
        assert!(
            bounded.lines().count() <= h - 2,
            "height overflow at {w}x{h}: {}",
            bounded.lines().count()
        );
        assert!(
            bounded.lines().all(|l| visible_len(l) <= w),
            "width overflow at {w}x{h}"
        );
    }

    let done = ui
        .apply_event(
            "done",
            &json!({
                "scorecard": [
                    {"before": 138.2, "after": 151.6, "spills_after": 0, "unit": "step/s"},
                    {"before": 105.5, "after": 113.8, "spills_after": 0, "unit": "step/s"},
                    {"before": 9880.0, "after": 10615.0, "spills_after": 0, "unit": "tok/s"}
                ],
                "evaluated": 54, "skipped": 21, "saved": "tuned/recipe.toml"
            }),
        )
        .unwrap();
    assert!(done.contains("EXECUTIVE SCORECARD") && done.contains("NEEDS QUALITY GATE (1)"));
    assert!(done.contains("step/s") && done.contains("Saved finished recipe to tuned/recipe.toml"));
    for w in [42, 46, 72, 80, 88] {
        let fin = ui.render_summary_at(w, true, Duration::from_secs(402));
        assert!(
            fin.lines().all(|l| visible_len(l) <= w),
            "done overflow at {w}"
        );
    }
}
