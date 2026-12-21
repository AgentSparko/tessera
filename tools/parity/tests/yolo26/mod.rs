//! Ultralytics YOLO26 graph, interpreter, CPU, and GPU parity suite.

mod parity_test;

use tessera_models::yolo26::{Config, Scale, program};
use tessera_parity::{Spec, suite};
use tessera_trace::{Composite, Graph};

fn release() -> Graph {
    program(&Config::preset(Scale::N, 640))
}

const SPEC: Spec = Spec {
    name: "yolo26",
    release,
    parameters: 2_408_932,
    regions: &[(Composite::Layer, 2)],
    small: None,
    stepper: None,
    files: &[],
    golden: None,
};

suite!("yolo26", SPEC);
