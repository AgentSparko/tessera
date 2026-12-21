//! Clef-2 joint schema head graph parity specification.

mod golden_test;

use tessera_models::clef_head::{Config, program};
use tessera_parity::{Spec, suite};
use tessera_trace::Graph;

fn release() -> Graph {
    program(&Config::clef2([16_384, 64, 512]))
}

const SPEC: Spec = Spec {
    name: "clef_head",
    release,
    parameters: 109_175_812,
    regions: &[],
    stepper: None,
    small: None,
    files: &[],
    golden: None,
};

suite!("clef_head", SPEC);
