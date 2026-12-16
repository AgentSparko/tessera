//! Gate 0 unit tests for bounded KV graph rewrites.

use crate::bounded_compact::BoundedState;
use crate::bounded_io::{decode_row, encode_row};
use crate::bounded_kv::{
    BoundedKvConfig, BoundedKvMode, BoundedKvPlan, FRAME_CONTEXT, RopeSpec, apply_bounded_kv,
};
use tessera_graph::{DType, E4M3, Op, Pairs, Role};
use tessera_models::decoder::{self, Scales};
use tessera_models::gemma4;
use tessera_models::qwen4_exp::{self, DenseMlp, Index, RotatedMoe};
use tessera_models::qwen35::Mixing::{Full, Linear};
use tessera_models::shared::{Stack, Swiglu};
use tessera_testkit::max_abs_diff;

fn tiny_cfg() -> BoundedKvConfig {
    BoundedKvConfig {
        mode: BoundedKvMode::Merge,
        sinks: 64,
        merged: 64,
        window: 64,
        slack: 64,
        ..BoundedKvConfig::default()
    }
}

/// Gate 0(a): RoPE round-trip and shift across three families.
#[test]
fn rope_roundtrip_families() {
    let mk = |width, turned, theta, mrope| RopeSpec {
        offset: 0,
        width,
        turned,
        theta,
        pairs: Pairs::Halves,
        mrope,
    };
    let specs = [
        ("full", 128, mk(128, 64, 5e5, None)),
        ("gemma4", 512, mk(512, 64, 1e6, None)),
        ("qwen4", 256, mk(64, 32, 1e7, Some(([11, 11, 10], true)))),
    ];
    for (name, dim, spec) in specs {
        let orig: Vec<f32> = (0..dim)
            .map(|i| ((i * 17 % 31) as f32 - 15.0) * 0.13)
            .collect();
        for pos in [1i64, 64, 576, 2111, 131_072] {
            let mut v = orig.clone();
            spec.rotate(&mut v, pos);
            if name == "gemma4" {
                assert_eq!(&v[64..256], &orig[64..256]);
                assert_eq!(&v[320..512], &orig[320..512]);
            }
            if name == "qwen4" {
                assert_eq!(&v[64..256], &orig[64..256]);
            }
            spec.rotate(&mut v, -pos);
            assert!(max_abs_diff(&v, &orig) < 1e-5, "{name} pos={pos}");
        }
        let (mut shifted, mut direct) = (orig.clone(), orig.clone());
        spec.rotate(&mut shifted, 1024);
        spec.rotate(&mut shifted, -512);
        spec.rotate(&mut direct, 512);
        assert!(max_abs_diff(&shifted, &direct) < 1e-5, "{name} shift");
    }
}

/// Gate 0: Rewrite discovers global layers, RoPE, and QSA bypass.
#[test]
fn rewrite_three_families() {
    let cfg = tiny_cfg();
    let mut stack = Stack::small(256, 64, 256);
    (stack.max_seqs, stack.max_context, stack.layers, stack.heads) = (1, 1024, 2, 4);
    let dcfg = decoder::Config {
        stack,
        kv_heads: 2,
        rope_theta: 1e4,
        rope_scale: None,
        eps: 1e-6,
        experts: 0,
        top_k: 0,
        scales: Scales::default(),
        tied: false,
    };
    let mut dg = decoder::stepper::<(), Swiglu<tessera_trace::Linear>>(&dcfg);
    let dp = apply_bounded_kv(&mut dg, &cfg).unwrap();
    assert_eq!(
        (dp.layers.len(), dp.total_bias_heads, dp.qsa_bypassed),
        (2, 4, 0)
    );
    assert!(dg.dims.iter().any(|d| d.name == FRAME_CONTEXT));
    for l in &dp.layers {
        let r = l.rope.expect("dense rope");
        assert_eq!((r.offset, r.width, r.turned), (0, 64, 32));
    }

    let mut gcfg = gemma4::small();
    (gcfg.stack.max_seqs, gcfg.stack.max_context, gcfg.per_layer) = (1, 2560, 0);
    let mut gg = gemma4::stepper::<tessera_trace::Linear>(&gcfg);
    let gp = apply_bounded_kv(&mut gg, &cfg).unwrap();
    assert_eq!((gp.layers.len(), gp.layers[0].readers), (1, 2));
    let gr = gp.layers[0].rope.expect("gemma4 rope");
    assert_eq!(
        (gr.offset, gr.width, gr.turned, gr.theta),
        (0, 256, 32, 1e6)
    );
    let has = |role| gg.entries[0].inputs.iter().any(|p| p.role == role);
    assert!(has(Role::Positions) && has(Role::FramePositions) && has(Role::SlotBias));
    assert_eq!(
        gg.kept
            .iter()
            .filter(|k| format!("{}", k.shape.0[1]) == "Context")
            .count(),
        2
    );

    let mut qcfg = qwen4_exp::Config::dense_tiny();
    (
        qcfg.stack.max_seqs,
        qcfg.stack.max_context,
        qcfg.stack.layers,
    ) = (1, 1024, 4);
    qcfg.layers = vec![Linear, Linear, Linear, Full];
    qcfg.qsa = Some(Index {
        heads: 2,
        head_dim: 8,
        budget: 256,
        compress: 4,
    });
    let mut qg = qwen4_exp::stepper::<DenseMlp>(&qcfg);
    let kept_before = qg.kept.len();
    let qp = apply_bounded_kv(&mut qg, &cfg).unwrap();
    assert_eq!((qp.layers.len(), qp.qsa_bypassed), (1, 1));
    assert!(!qg.nodes.iter().any(|n| matches!(n.op, Op::Qsa(_))) && qg.kept.len() < kept_before);

    // Real Qwen4-35B-A3B 4-layer geometry at default C_max = 2,112.
    let mut q35 = qwen4_exp::Config::qwen4_35b_a3b(1, 65_536);
    (q35.stack.layers, q35.layers) = (4, vec![Linear, Linear, Linear, Full]);
    let mut q35g = qwen4_exp::stepper_host_embed::<RotatedMoe>(&q35);
    let q35p = apply_bounded_kv(&mut q35g, &BoundedKvConfig::default()).unwrap();
    assert_eq!((q35p.layers.len(), q35p.qsa_bypassed), (1, 1));
    assert!(!q35g.nodes.iter().any(|n| matches!(n.op, Op::Qsa(_))));
    let q35r = q35p.layers[0].rope.expect("qwen4-35b rope");
    assert_eq!(
        (q35r.offset, q35r.width, q35r.turned, q35r.theta),
        (0, 64, 32, 1e7)
    );
}

#[test]
fn fp8_roundtrip() {
    let raw: Vec<u8> = (0u8..=255).filter(|b| (b & 0x7f) != 0x7f).collect();
    let (mut floats, mut back) = (vec![0.0f32; raw.len()], vec![0u8; raw.len()]);
    decode_row(&raw, DType::Fp8, &mut floats);
    encode_row(&floats, DType::Fp8, &mut back);
    for ((&orig, &f), &got) in raw.iter().zip(&floats).zip(&back) {
        assert_eq!(f.to_bits(), E4M3(orig).to_f32().to_bits());
        assert_eq!(E4M3(orig).to_f32(), E4M3(got).to_f32());
    }
    let edges = [448.0f32, 1000.0, -1000.0, 0.0, 1.0 / 512.0, -0.375];
    let (mut eb, mut ef) = (vec![0u8; 6], vec![0.0f32; 6]);
    encode_row(&edges, DType::Fp8, &mut eb);
    decode_row(&eb, DType::Fp8, &mut ef);
    assert_eq!(
        (ef[0], ef[1], ef[2], ef[3], ef[5]),
        (448.0, 448.0, -448.0, 0.0, -0.375)
    );
    assert!((ef[4] - 1.0 / 512.0).abs() < 1e-6);
}

#[test]
fn chunk_cap_alignment() {
    let trace = |cfg: BoundedKvConfig, total: usize, chunk: usize| -> Vec<usize> {
        let plan = BoundedKvPlan {
            config: cfg,
            layers: Vec::new(),
            total_bias_heads: 0,
            qsa_bypassed: 0,
            uses_mrope: false,
        };
        let mut st = BoundedState::new(plan, 1);
        let (c_max, c_keep) = (cfg.c_max(), cfg.c_keep());
        let (mut off, mut steps) = (0usize, Vec::new());
        while off < total {
            let cap = st.chunk_cap(0).unwrap();
            let take = chunk.min(cap).min(total - off);
            steps.push(take);
            let s = &mut st.slots[0];
            if s.t_frame >= c_max {
                s.t_frame = c_keep;
            }
            s.t_frame += take;
            assert!(s.t_frame <= c_max);
            off += take;
        }
        steps
    };
    let base = BoundedKvConfig::default();
    assert_eq!(
        trace(base, 4096, 512),
        vec![512, 512, 512, 512, 64, 512, 512, 512, 448]
    );
    assert_eq!(trace(base, 131_072, 512).len(), 257);
    assert_eq!(
        trace(base, 4096, 1024),
        vec![1024, 1024, 64, 512, 512, 512, 448]
    );
}
