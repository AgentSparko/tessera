use crate::state::State;
use serde_json::json;
use std::time::Duration;

#[test]
fn tune_block_lifecycle() {
    let mut state = State::default();
    let t0 = Duration::from_secs(1);
    state.tune(
        &json!({
            "kind": "init", "model": "Qwen4-35B-A3B", "device": "RTX 5090",
            "regimes": [{"target": "decode", "streams": 1, "prompt_tokens": 128}],
            "stages": ["rules", "launch"], "max_trials": 20, "output": "tuned.toml"
        }),
        t0,
    );
    state.tune(
        &json!({"kind": "baseline", "regimes": [{"score": 100.0, "spills": 0}]}),
        t0,
    );
    state.tune(&json!({"kind": "parity", "enabled": true}), t0);
    state.tune(
        &json!({"kind": "trial", "regime_index": 0, "knob": "launch.pdl", "value": false, "status": "accepted", "gain_pct": 3.5, "scores": [103.5]}),
        t0,
    );
    state.tune(
        &json!({"kind": "trial", "regime_index": 0, "knob": "compute", "value": "bf16", "status": "quality", "gain_pct": 1.4}),
        t0,
    );
    let live = format!("{:?}", state.view(Duration::from_secs(15)));
    assert!(live.contains("Tessera Autotune"));
    assert!(live.contains("Exact Output Parity"));
    assert!(live.contains("Disabled GPU kernel launch overlap"));

    state.tune(
        &json!({"kind": "done", "scorecard": [{"before": 100.0, "after": 103.5, "spills_after": 0}], "evaluated": 12, "skipped": 2, "saved": "tuned.toml"}),
        Duration::from_secs(30),
    );
    let done = format!("{:?}", state.view(Duration::from_secs(30)));
    assert!(done.contains("Complete"));
    assert!(done.contains("Needs Quality Gate (1)"));
    assert!(done.contains("tuned.toml"));

    let mut cancelled = crate::tune_state::TuneState::default();
    let msg = cancelled
        .apply_event("cancelled", &json!({"evaluated": 4, "skipped": 2}))
        .expect("cancelled log line");
    assert!(cancelled.finished && cancelled.evaluated == 4 && cancelled.skipped == 2);
    assert!(msg.contains("cancelled"));
}
