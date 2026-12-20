use crate::surface::json;
use tessera_recipe::{REMOTE_ALLOW, REMOTE_CHECKED, REMOTE_EXTRA};
use tessera_routes::ROUTES;

#[test]
fn cli_json_current() {
    let want = format!("{:#}\n", json());
    let got = include_str!("../../cli/cli.json");
    let fix = "run `cargo run -p tessera-cli -- --cli-json > frontend/cli/cli.json`";
    assert!(got == want, "frontend/cli/cli.json is stale: {fix}");
    for r in ROUTES.iter() {
        assert!(
            !((r.path.starts_with("/v1/") || r.generation) && r.workload.is_none()),
            "{}",
            r.path
        );
        if let Some(w) = r.workload {
            let b = w.as_bytes();
            assert!(
                (1..=32).contains(&b.len())
                    && b[0].is_ascii_lowercase()
                    && b[1..].iter().all(|c| c.is_ascii_lowercase()
                        || c.is_ascii_digit()
                        || matches!(c, b'_' | b'-')),
                "bad workload `{w}` on {}",
                r.path
            );
        }
    }
    for list in [REMOTE_ALLOW, REMOTE_CHECKED, REMOTE_EXTRA] {
        assert!(list.windows(2).all(|w| w[0] < w[1]));
    }
}

#[test]
fn compact_surface() {
    let s = json();
    let fl = s["commands"]["compact-memory"]["flags"].as_array().unwrap();
    assert_eq!(fl.len(), 5);
    assert!(
        fl.iter()
            .any(|f| f["flag"] == "--headroom-mib" && f["takes"] == true)
    );
    for e in crate::task::entries() {
        let ok = e.group != crate::task::TASK
            || e.name == "tag"
            || crate::source::task_default(e.name).is_some();
        assert!(ok, "task `{}` missing default model", e.name);
    }
    let (top, env) = (s["flags"].as_array().unwrap(), s["env"].as_array().unwrap());
    for fl in ["--no-p2p", "--p2p-seed"] {
        assert!(top.iter().any(|f| f["flag"] == fl && f["takes"] == false));
    }
    for var in ["TESSERA_NO_P2P", "TESSERA_P2P", "TESSERA_P2P_SEED"] {
        assert!(env.iter().any(|e| e == var));
    }
}
