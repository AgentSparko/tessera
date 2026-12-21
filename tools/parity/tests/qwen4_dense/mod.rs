//! Qwen4 dense with hyper-connections, GDN, and QSA.

use tessera_models::qwen4_exp::{Config, DenseMlp, program, stepper};
use tessera_parity::{DRIFT, Spec, Stepper, suite};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Named};
use tessera_trace::Graph;

fn small() -> Graph {
    program::<DenseMlp>(&Config::dense_tiny())
}

fn release() -> Graph {
    program::<DenseMlp>(&Config::qwen4_27b(1, 1024))
}

const STEPPER: Stepper = Stepper {
    small: || stepper::<DenseMlp>(&Config::dense_tiny()),
    release: || stepper::<DenseMlp>(&Config::qwen4_27b(1, 1024)),
    drift: DRIFT,
};

const SPEC: Spec = Spec {
    name: "qwen4_dense",
    release,
    parameters: 30_342_556_160,
    regions: &[
        (Attention, 64),
        (Layer, 64),
        (Mlp, 64),
        (Model, 1),
        (Named, 305),
    ],
    small: Some(small),
    stepper: Some(STEPPER),
    files: &[],
    golden: None,
};

suite!("qwen4_dense", SPEC);
