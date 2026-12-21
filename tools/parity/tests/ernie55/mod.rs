//! ERNIE 5.5 Flash parity suite.

mod golden_test;

use tessera_interp::Tensor as HostTensor;
use tessera_models::Stack;
use tessera_models::ernie55::{Config, Mixing, Moe, RotatedMoe, hca_rope_tables, program, stepper};
use tessera_models::kimi_k31::Index;
use tessera_parity::{Spec, Stepper, interpreted, suite};
use tessera_testkit::{cosine_f32, max_abs_diff};
use tessera_trace::Composite::{Attention, Layer, Mlp, Model, Moe as MoeRegion, Named};
use tessera_trace::{Graph, PathSeg};

fn small() -> Graph {
    program::<RotatedMoe>(&Config::ernie55_small())
}

pub fn release() -> Graph {
    program::<RotatedMoe>(&Config::ernie55_flash(2, 256))
}

const STEPPER: Stepper = Stepper {
    small: || stepper::<RotatedMoe>(&Config::ernie55_small()),
    release: || stepper::<RotatedMoe>(&Config::ernie55_flash(1, 256)),
    drift: tessera_parity::MLA_DRIFT,
};

const SPEC: Spec = Spec {
    name: "ernie55",
    release,
    parameters: 279_855_957_471,
    regions: &[
        (Attention, 43),
        (Mlp, 1),
        (MoeRegion, 42),
        (Layer, 43),
        (Model, 1),
        (Named, 43),
    ],
    stepper: Some(STEPPER),
    small: Some(small),
    files: &[],
    golden: None,
};

suite!("ernie55", SPEC);

/// Baidu vLLM-ERNIE reference logits on `tiny_cfg`.
const BAIDU_GOLDEN: [f32; 96] = [
    0.145744, -0.199048, 0.241818, -0.217191, 0.183303, -0.103602, -0.001955, 0.107264, -0.176106,
    0.232947, -0.225640, 0.209677, -0.138101, 0.047246, 0.061407, -0.147441, -0.066845, -0.028219,
    0.116506, -0.170119, 0.211557, -0.196949, 0.171921, -0.105523, 0.015123, 0.079306, -0.147872,
    0.200959, -0.201895, 0.192752, -0.134477, 0.057918, -0.025772, 0.132686, -0.198127, 0.252826,
    -0.235947, 0.211011, -0.129825, 0.026875, 0.088238, -0.170247, 0.238641, -0.240646, 0.234941,
    -0.164203, 0.078549, 0.036968, 0.064084, -0.172731, 0.265147, -0.280943, 0.291567, -0.215939,
    0.130279, 0.001612, -0.129268, 0.232398, -0.270893, 0.303431, -0.245399, 0.179468, -0.060918,
    -0.077212, -0.135060, 0.140377, -0.116426, 0.075094, -0.016505, -0.044975, 0.098579, -0.127935,
    0.142869, -0.127593, 0.097797, -0.043977, -0.017544, 0.075993, -0.116908, 0.140556, -0.102472,
    0.188889, -0.227296, 0.257021, -0.213642, 0.160603, -0.062811, -0.052732, 0.153132, -0.209614,
    0.256152, -0.229903, 0.195161, -0.110063, -0.000467, 0.112087,
];

fn tiny_cfg() -> Config {
    let mut c = Config::ernie55_small();
    c.stack = Stack::sized([16, 16, 2, 2, 16, 16], 1, 6);
    (c.dense_ffn, c.shared_ffn, c.routed_hidden, c.experts) = (16, 16, 16, 4);
    (c.top_k, c.hca_nope, c.rope, c.q_latent) = (2, 8, 8, 8);
    (
        c.o_groups,
        c.o_rank,
        c.vha_rank,
        c.compress_ratio,
        c.sliding_window,
    ) = (2, 8, 2, 2, 2);
    (c.mla_heads, c.mla_q_latent, c.mla_latent) = (2, 8, 8);
    (c.mla_nope, c.mla_v_dim, c.hc_mult, c.hc_eps, c.eps) = (8, 8, 2, 0.01, 0.1);
    c.index = Some(Index {
        heads: 2,
        dim: 16,
        keep: 2,
    });
    c.layers = vec![Mixing::Hca, Mixing::Mla];
    c
}

fn check_baidu_golden() -> (f32, f32) {
    let cfg = tiny_cfg();
    let g = program::<Moe>(&cfg);
    let [cos, sin] = hca_rope_tables(&cfg);
    let weights: Vec<HostTensor> = g
        .weights
        .iter()
        .enumerate()
        .map(|(idx, w)| {
            let shape: Vec<usize> =
                w.ty.shape
                    .0
                    .iter()
                    .map(|d| d.poly(&g.dims).unwrap().eval(&|_| None).unwrap() as usize)
                    .collect();
            let key: String = w
                .path
                .iter()
                .map(|s| match s {
                    PathSeg::Field(f) => f.to_string(),
                    PathSeg::Index(i) => i.to_string(),
                })
                .collect::<Vec<_>>()
                .join(".");
            let data = match key.as_str() {
                "hca_cos" => cos.clone(),
                "hca_sin" => sin.clone(),
                "multimax.ranges" => vec![-0.1, 0.1, -0.15, 0.15],
                "multimax.ts" => vec![0.2, -0.1, 0.05, -0.05],
                _ => (0..shape.iter().product())
                    .map(|i| (0.25 * ((idx + 1) as f64 * 1.37 + i as f64 * 0.17).sin()) as f32)
                    .collect(),
            };
            HostTensor::f32(shape, data)
        })
        .collect();
    let got = interpreted(&g, &weights, 1, &[1, 5, 11, 3, 7, 2]);
    (
        cosine_f32(&got, &BAIDU_GOLDEN),
        max_abs_diff(&got, &BAIDU_GOLDEN),
    )
}
