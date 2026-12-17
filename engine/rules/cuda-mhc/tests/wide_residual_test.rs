//! Fused multi-stream wide-residual lowering and CUDA parity tests.

use tessera_cuda_mhc as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::{Act, DType, Dim, DimName, EntryKind, Graph, Role, Shape, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::{Device, Pins, Settings, form::BF16_FORM, form::F32_FORM, lower};
use tessera_rule_cases::testing::cuda::cuda_settings;
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Model, Norm, Port, Tensor as TrTensor, Vector, Weights};

use DimName::{Hidden, Rows};
const STREAMS: DimName = DimName::named("Streams");
const K_READ: &str = "cuda_wide_read";
const K_READ_NORM: &str = "cuda_wide_read_norm";
const K_WRITE: &str = "cuda_wide_write";
const K_FUSED: &str = "cuda_wide_write_read_norm";

#[derive(Weights)]
struct WideW {
    #[shape(STREAMS)]
    read_logit: Vector,
    #[shape(STREAMS)]
    write_logit: Vector,
    #[shape(STREAMS)]
    retention_logit: Vector,
    #[shape(Hidden)]
    gain: Norm,
}

fn port(s: Shape) -> Port {
    Port {
        role: Role::Logits,
        ty: TensorType::new(s, DType::F32),
    }
}

fn wide_read(streams: &TrTensor, logit: &Vector) -> TrTensor {
    let w = logit
        .stored()
        .act(Act::Sigmoid)
        .reshape(vec![1u64.into(), STREAMS.into()])
        .expand(0, Rows);
    streams.mix(1, &w)
}

fn wide_write(
    streams: &TrTensor,
    upd: &TrTensor,
    w_logit: &Vector,
    r_logit: &Vector,
    max_forget: f32,
) -> TrTensor {
    let w = w_logit
        .stored()
        .act(Act::Sigmoid)
        .scale(2.0)
        .reshape(vec![1u64.into(), STREAMS.into(), 1u64.into()])
        .expand(0, Rows)
        .expand(2, Hidden);
    let ret = r_logit
        .stored()
        .scale(-1.0)
        .act(Act::Sigmoid)
        .scale(-max_forget)
        .shift(1.0)
        .reshape(vec![1u64.into(), STREAMS.into(), 1u64.into()])
        .expand(0, Rows)
        .expand(2, Hidden);
    let u = upd
        .reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
        .expand(1, STREAMS);
    streams.mul(&ret).add(&u.mul(&w))
}

#[derive(Clone, Copy)]
enum Mode {
    Read,
    ReadNorm,
    Write,
    FusedSingle,
    FusedMulti,
}

fn wide_graph(rows: u64, streams: u64, dim: u64, mode: Mode) -> Graph {
    let dims = [(Rows, rows), (STREAMS, streams), (Hidden, dim)]
        .into_iter()
        .map(|(n, v)| Dim::fixed(n, v))
        .collect();
    let m = Model::new(dims);
    let w: WideW = tessera_trace::declare(&m);
    let p_s = port([Rows, STREAMS, Hidden].into());
    let p_u = port([Rows, Hidden].into());
    match mode {
        Mode::Read => {
            let [s] = m.entry(EntryKind::Forward, [p_s]);
            let y = wide_read(&s.scale(1.0), &w.read_logit);
            m.finish([(Role::Logits, &y)])
        }
        Mode::ReadNorm => {
            let [s] = m.entry(EntryKind::Forward, [p_s]);
            let y = wide_read(&s.scale(1.0), &w.read_logit).rms_norm(&w.gain, 1e-5);
            m.finish([(Role::Logits, &y)])
        }
        Mode::Write => {
            let [s, u] = m.entry(EntryKind::Forward, [p_s, p_u]);
            let next = wide_write(
                &s.scale(1.0),
                &u.scale(1.0),
                &w.write_logit,
                &w.retention_logit,
                0.1,
            );
            m.finish([(Role::Logits, &next)])
        }
        Mode::FusedSingle => {
            let [s, u] = m.entry(EntryKind::Forward, [p_s, p_u]);
            let next = wide_write(
                &s.scale(1.0),
                &u.scale(1.0),
                &w.write_logit,
                &w.retention_logit,
                0.1,
            );
            let y = wide_read(&next, &w.read_logit).rms_norm(&w.gain, 1e-5);
            m.finish([(Role::Logits, &y)])
        }
        Mode::FusedMulti => {
            let [s, u] = m.entry(EntryKind::Forward, [p_s, p_u]);
            let next = wide_write(
                &s.scale(1.0),
                &u.scale(1.0),
                &w.write_logit,
                &w.retention_logit,
                0.1,
            );
            let y = wide_read(&next, &w.read_logit).rms_norm(&w.gain, 1e-5);
            m.finish([(Role::Logits, &y), (Role::Logits, &next.scale(1.0))])
        }
    }
}

fn draw(r: &mut Noise, sh: &[usize], sc: f32) -> Tensor {
    let n: usize = sh.iter().product();
    Tensor::f32(sh.to_vec(), (0..n).map(|_| r.draw() * sc).collect())
}

fn wide_weights(r: &mut Noise, streams: usize, dim: usize) -> Vec<Tensor> {
    vec![
        draw(r, &[streams], 0.8),
        draw(r, &[streams], 0.8),
        draw(r, &[streams], 0.8),
        draw(r, &[dim], 0.5),
    ]
}

fn planned_kernels(g: &Graph, dev: &Device) -> Vec<&'static str> {
    let plan = lower(g, 0, &[], dev).expect("lower wide_residual");
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

#[test]
fn wide_residual_plans() {
    let dev = Device::guess(&Settings::default())
        .on(Platform::preset("cuda", "sm_121").expect("sm_121"))
        .pinned(Pins::all(BF16_FORM));
    for (mode, dim, want) in [
        (Mode::Read, 3072, K_READ),
        (Mode::ReadNorm, 3072, K_READ_NORM),
        (Mode::Write, 3072, K_WRITE),
        (Mode::FusedSingle, 3072, K_FUSED),
        (Mode::FusedMulti, 3072, K_FUSED),
        (Mode::FusedMulti, 5632, K_FUSED),
        (Mode::FusedMulti, 8192, K_FUSED),
    ] {
        let g = wide_graph(4, 3, dim, mode);
        let ks = planned_kernels(&g, &dev);
        assert!(ks.contains(&want), "dim={dim} want={want} got={ks:?}");
    }
}

fn check_gpu(
    g: &Graph,
    dev: &Device,
    s: &Settings,
    weights: &[Tensor],
    inputs: &[Tensor],
    max_diff: f32,
    min_cos: f32,
) -> Vec<&'static str> {
    let plan = lower(g, 0, &[], dev).expect("lower");
    let names = plan.steps.iter().map(|st| st.kernel.name()).collect();
    let mut sess = open(plan, s).expect("open");
    for (idx, wt) in weights.iter().enumerate() {
        sess.load(idx as u32, wt.view()).expect("load weight");
    }
    let refs: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let actual = sess.run(&refs).expect("run gpu");
    let expected = run(g, weights, 0, inputs).expect("run interp");
    assert_eq!(actual.len(), expected.len());
    for (got, want) in actual.iter().zip(expected) {
        let gv = got.view().to_f32().expect("gpu f32");
        let wv = want.floats().expect("ref f32");
        let diff = max_abs_diff(&gv, wv);
        let cos = cosine_f32(&gv, wv);
        assert!(
            gv.iter().all(|v| v.is_finite()) && diff <= max_diff && cos >= min_cos,
            "diff={diff} cos={cos}"
        );
    }
    names
}

#[test]
fn wide_residual_parity() {
    let Some(s) = cuda_settings() else { return };
    let mut rng = Noise(0x51A0_0777);
    for (form, max_diff, min_cos) in [(F32_FORM, 5e-5, 0.999999), (BF16_FORM, 3e-2, 0.9998)] {
        let dev = Device::guess(&s).pinned(Pins::all(form));
        for (mode, rows, dim, want) in [
            (Mode::Read, 1usize, 128usize, K_READ),
            (Mode::ReadNorm, 4, 3072, K_READ_NORM),
            (Mode::Write, 4, 3072, K_WRITE),
            (Mode::FusedSingle, 1, 3072, K_FUSED),
            (Mode::FusedMulti, 4, 3072, K_FUSED),
            (Mode::FusedMulti, 2, 5632, K_FUSED),
            (Mode::FusedMulti, 2, 8192, K_FUSED),
        ] {
            let w = wide_weights(&mut rng, 3, dim);
            let s_in = draw(&mut rng, &[rows, 3, dim], 0.5);
            let xs: Vec<Tensor> = match mode {
                Mode::Read | Mode::ReadNorm => vec![s_in],
                Mode::Write | Mode::FusedSingle | Mode::FusedMulti => {
                    vec![s_in, draw(&mut rng, &[rows, dim], 0.5)]
                }
            };
            let g = wide_graph(rows as u64, 3, dim as u64, mode);
            let ks = check_gpu(&g, &dev, &s, &w, &xs, max_diff, min_cos);
            assert!(ks.contains(&want), "dim={dim} want={want} got={ks:?}");
        }
    }
}
