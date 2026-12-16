//! Reusable graph and fixture builders for trellis CUDA/ROCm tests.

use super::trellis::{live_cuda, push_weight};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, F16, Graph, NodeId, Op, PathSeg, Port, Role, Row, Stage, TensorType, View,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Device, Pins, Site, Weight, lower};
use tessera_mem::trellis;
use tessera_run::open;
use tessera_testkit::graphs::{linear, picked_trellis, push_node, with_bf16_x};
use tessera_testkit::{Noise, cosine_f32, x_pair};

/// Prep-fuse case tuple: kind, dims, rows, expected prep, and flags.
pub type FuseCase = (u8, usize, usize, u64, &'static str, bool, bool, bool);

fn push_mm(g: &mut Graph, x: NodeId, w: NodeId, out_ty: TensorType) -> NodeId {
    push_node(g, Op::Matmul, vec![x, w], out_ty)
}

fn push_row(g: &mut Graph, stage: Stage, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    push_node(g, Op::Row(Row(vec![stage])), args, ty)
}

/// Packs a random rotated `trellis_k4_rot` weight and reference tensor.
fn make_tr_weight(k: usize, n: usize, side: u32, rng: &mut Noise) -> (Vec<u8>, Tensor) {
    let tr_form = named("trellis_k4_rot").unwrap();
    let entries: Vec<u8> = (0..n * k / 2).map(|_| (rng.word() & 0xFF) as u8).collect();
    let mut bytes = trellis::packed(k, n, side, &entries);
    let scales = (0..k + n).flat_map(|i| F16::from(0.75 + (i % 7) as f32 / 8.0).0.to_le_bytes());
    bytes.extend(scales);
    let w = Tensor::f32(vec![n, k], tr_form.unpack_all(&bytes));
    (bytes, w)
}

/// Builds a norm + multi-projection graph for trellis prep-fusion tests.
pub fn fuse_test_graph(kind: u8, k: u64, h: u64) -> Graph {
    let rows = [Dim::bounded(Rows, 2048)];
    let mut g = linear(&rows, k, h);
    let x = g.nodes[g.entries[0].outputs[0].node.0 as usize].args[0];
    let x_ty = g.nodes[x.0 as usize].ty.clone();
    let k_dim = x_ty.shape.0[1].clone();
    let h_ty = g.nodes[g.entries[0].outputs[0].node.0 as usize].ty.clone();
    let h_dim = h_ty.shape.0[1].clone();
    let w_kh = TensorType::new(vec![h_dim.clone(), k_dim.clone()], DType::F32);
    let w_hk = TensorType::new(vec![k_dim.clone(), h_dim.clone()], DType::F32);
    let vec_k = TensorType::new(vec![k_dim.clone()], DType::F32);
    let vec_h = TensorType::new(vec![h_dim.clone()], DType::F32);
    g.weights.clear();
    g.nodes.clear();
    let x = push_node(
        &mut g,
        Op::Input { entry: 0, port: 0 },
        Vec::new(),
        x_ty.clone(),
    );
    let nw = push_weight(&mut g, "nw", vec_k.clone());
    let rms =
        |g: &mut Graph, src| push_row(g, Stage::RmsNorm { eps: 1e-6 }, vec![src, nw], x_ty.clone());
    let ln = |g: &mut Graph, nb| {
        let c = push_row(g, Stage::Center, vec![x], x_ty.clone());
        let n = rms(g, c);
        push_row(g, Stage::Add, vec![n, nb], x_ty.clone())
    };
    let out = match kind {
        0 => {
            let norm = rms(&mut g, x);
            let w_up = push_weight(&mut g, "up", w_kh.clone());
            let w_gt = push_weight(&mut g, "gate", w_kh);
            let w_dn = push_weight(&mut g, "down", w_hk);
            let up = push_mm(&mut g, norm, w_up, h_ty.clone());
            let gt = push_mm(&mut g, norm, w_gt, h_ty.clone());
            let act = push_row(&mut g, Stage::Act(Act::Silu), vec![gt], h_ty.clone());
            let inner = push_row(&mut g, Stage::Mul, vec![act, up], h_ty);
            let dn = push_mm(&mut g, inner, w_dn, x_ty.clone());
            push_row(&mut g, Stage::Add, vec![x, dn], x_ty.clone())
        }
        1 => {
            let nb = push_weight(&mut g, "nb", vec_k.clone());
            let ln = ln(&mut g, nb);
            let w1 = push_weight(&mut g, "fc1", w_kh);
            let b1 = push_weight(&mut g, "b1", vec_h);
            let w2 = push_weight(&mut g, "fc2", w_hk);
            let b2 = push_weight(&mut g, "b2", vec_k);
            let y1 = push_mm(&mut g, ln, w1, h_ty.clone());
            let y1b = push_row(&mut g, Stage::Add, vec![y1, b1], h_ty.clone());
            let act = push_row(&mut g, Stage::Act(Act::GeluTanh), vec![y1b], h_ty);
            let y2 = push_mm(&mut g, act, w2, x_ty.clone());
            let y2b = push_row(&mut g, Stage::Add, vec![y2, b2], x_ty.clone());
            push_row(&mut g, Stage::Add, vec![x, y2b], x_ty.clone())
        }
        2 => {
            let norm = rms(&mut g, x);
            let wq = push_weight(&mut g, "q", w_kh.clone());
            let wk = push_weight(&mut g, "k", w_kh.clone());
            let wv = push_weight(&mut g, "v", w_kh);
            let q = push_mm(&mut g, norm, wq, h_ty.clone());
            let k_out = push_mm(&mut g, norm, wk, h_ty.clone());
            let v = push_mm(&mut g, norm, wv, h_ty.clone());
            let qk = push_row(&mut g, Stage::Add, vec![q, k_out], h_ty.clone());
            push_row(&mut g, Stage::Add, vec![qk, v], h_ty)
        }
        4 => {
            let norm = rms(&mut g, x);
            let w_rt = push_weight(&mut g, "rt", w_kh.clone());
            let w_up = push_weight(&mut g, "up", w_kh.clone());
            let w_gt = push_weight(&mut g, "gate", w_kh);
            let rt = push_mm(&mut g, norm, w_rt, h_ty.clone());
            let up = push_mm(&mut g, norm, w_up, h_ty.clone());
            let gt = push_mm(&mut g, norm, w_gt, h_ty.clone());
            let ug = push_row(&mut g, Stage::Add, vec![up, gt], h_ty.clone());
            push_row(&mut g, Stage::Add, vec![ug, rt], h_ty)
        }
        5 => {
            let norm = rms(&mut g, x);
            let wq = push_weight(&mut g, "q", w_kh.clone());
            let wk = push_weight(&mut g, "k", w_kh.clone());
            let wv = push_weight(&mut g, "v", w_kh.clone());
            let wf = push_weight(&mut g, "ff", w_kh);
            let q = push_mm(&mut g, norm, wq, h_ty.clone());
            let k_out = push_mm(&mut g, norm, wk, h_ty.clone());
            let v = push_mm(&mut g, norm, wv, h_ty.clone());
            let f = push_mm(&mut g, norm, wf, h_ty.clone());
            let qk = push_row(&mut g, Stage::Add, vec![q, k_out], h_ty.clone());
            let vf = push_row(&mut g, Stage::Add, vec![v, f], h_ty.clone());
            push_row(&mut g, Stage::Add, vec![qk, vf], h_ty)
        }
        6 => {
            let slice = |g: &mut Graph, start: u64| {
                push_node(
                    g,
                    Op::View(View::Slice {
                        axis: 1,
                        start: start.into(),
                        len: h.into(),
                    }),
                    vec![x],
                    h_ty.clone(),
                )
            };
            let gs = slice(&mut g, 0);
            let vs = slice(&mut g, h);
            let act = push_row(&mut g, Stage::Act(Act::Silu), vec![gs], h_ty.clone());
            let glu = push_row(&mut g, Stage::Mul, vec![act, vs], h_ty);
            let w_dn = push_weight(&mut g, "down", w_hk);
            push_mm(&mut g, glu, w_dn, x_ty)
        }
        _ => {
            let nb = push_weight(&mut g, "nb", vec_k);
            let ln = ln(&mut g, nb);
            let w1 = push_weight(&mut g, "qkv", w_kh);
            let b1 = push_weight(&mut g, "b1", vec_h);
            let y = push_mm(&mut g, ln, w1, h_ty.clone());
            push_row(&mut g, Stage::Add, vec![y, b1], h_ty)
        }
    };
    g.entries[0].outputs[0].node = out;
    g
}

/// Lowers and runs live CUDA parity checks for `cases`.
pub fn check_prep_fuse(cases: &[FuseCase], min_cos: f32) {
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let tr_form = named("trellis_k4_rot").unwrap();
    let mut rng = Noise(0xF05E_2B8B);
    for &(kind, k, h, m, expect_prep, absorbs_norm, x_bf16, y_bf16) in cases {
        let base_g = fuse_test_graph(kind, k as u64, h as u64);
        let g = if x_bf16 {
            with_bf16_x(base_g.clone())
        } else {
            base_g.clone()
        };
        let mut pins = Pins::all(tr_form)
            .pin("nw", BF16_FORM)
            .pin("nb", BF16_FORM)
            .pin("b1", BF16_FORM)
            .pin("b2", BF16_FORM)
            .pin("rt", BF16_FORM);
        if y_bf16 {
            pins = pins.site(Site::Matmul, BF16_FORM).outputs(BF16_FORM);
        }
        let dev = Device::default().on(platform.clone()).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        let prep_count = names.iter().filter(|&&n| n == expect_prep).count();
        assert_eq!(
            prep_count, 1,
            "kind={kind} m={m}: expected 1 {expect_prep} in {names:?}"
        );
        let preps = ["trellis_prep_f16", "trellis_prep", "rocm_trellis_prep"];
        let unfused =
            |n: &&str| n.contains("block_norm") || n.contains("block_layer") || preps.contains(n);
        assert!(
            !(absorbs_norm && names.iter().any(unfused)),
            "kind={kind} m={m}: unfused norm or prep in {names:?}"
        );
        assert!(
            !(kind == 6 && names.contains(&"split_silu")),
            "kind=6 m={m}: unfused split_silu in {names:?}"
        );
        let (mut ws, mut packed) = (Vec::new(), Vec::new());
        for (i, w) in g.weights.iter().enumerate() {
            let name = match &w.path[0] {
                PathSeg::Field(s) => s.as_str(),
                _ => "",
            };
            if matches!(name, "nw" | "nb" | "b1" | "b2") {
                let len = if name == "b1" { h } else { k };
                let raw: Vec<f32> = (0..len).map(|_| rng.draw() * 0.4 + 0.5).collect();
                let rt = BF16_FORM.roundtrip(&raw);
                ws.push(Tensor::f32(vec![len], rt.clone()));
                packed.push((i, Weight::Packed(BF16_FORM, BF16_FORM.pack(&rt))));
            } else if name == "rt" {
                let raw: Vec<f32> = (0..h * k).map(|_| rng.draw() * 0.05).collect();
                let rt = BF16_FORM.roundtrip(&raw);
                ws.push(Tensor::f32(vec![h, k], rt.clone()));
                packed.push((i, Weight::Packed(BF16_FORM, BF16_FORM.pack(&rt))));
            } else {
                let (in_d, out_d) = if matches!(name, "down" | "fc2") {
                    (h, k)
                } else {
                    (k, h)
                };
                let (bytes, tw) = make_tr_weight(in_d, out_d, (i as u32 & 1) * 2, &mut rng);
                ws.push(tw);
                packed.push((i, Weight::Packed(tr_form, bytes)));
            }
        }
        let (x_ref, x_gpu) = x_pair(m as usize, k, x_bf16, &mut rng);
        let want = run(&base_g, &ws, 0, std::slice::from_ref(&x_ref)).unwrap();
        let mut runner = open(plan, &settings).unwrap();
        for (i, pw) in &packed {
            runner.load_weight(*i as u32, pw).unwrap();
        }
        let got = runner.run(&[x_gpu.view()]).unwrap().remove(0);
        let want_v = if y_bf16 {
            BF16_FORM.roundtrip(want[0].floats().unwrap())
        } else {
            want[0].floats().unwrap().to_vec()
        };
        let cos = cosine_f32(got.floats().unwrap(), &want_v);
        assert!(
            cos >= min_cos,
            "kind={kind} m={m} x_bf16={x_bf16} y_bf16={y_bf16}: cos={cos} < {min_cos}"
        );
    }
}

/// Builds a picked trellis graph with softcap or squared-ReLU post-op.
pub fn picked_softcap_graph(dims: [u64; 4], repeat: bool, post: u32, cap: f32) -> Graph {
    let mut g = picked_trellis(dims, true, repeat, 0);
    let cur = g.entries[0].outputs[0].node;
    let ty = g.nodes[cur.0 as usize].ty.clone();
    let row = |g: &mut Graph, st: Stage, args: Vec<NodeId>| push_row(g, st, args, ty.clone());
    let out = if post == 5 {
        let r = row(&mut g, Stage::Act(Act::Relu), vec![cur]);
        row(&mut g, Stage::Mul, vec![r, r])
    } else {
        let s1 = row(&mut g, Stage::Scale(cap.recip()), vec![cur]);
        let th = row(&mut g, Stage::Act(Act::Tanh), vec![s1]);
        let capped = row(&mut g, Stage::Scale(cap), vec![th]);
        if post == 3 {
            capped
        } else {
            g.entries[0].inputs.push(Port {
                role: Role::Logits,
                ty: ty.clone(),
            });
            let extra = push_node(
                &mut g,
                Op::Input { entry: 0, port: 2 },
                Vec::new(),
                ty.clone(),
            );
            let half = row(&mut g, Stage::Scale(0.5), vec![capped]);
            let g_half = row(&mut g, Stage::Scale(0.5), vec![cur]);
            let g_th = row(&mut g, Stage::Act(Act::Tanh), vec![g_half]);
            let swung = row(&mut g, Stage::Mul, vec![half, g_th]);
            let lhs = row(&mut g, Stage::Add, vec![half, swung]);
            row(&mut g, Stage::Mul, vec![lhs, extra])
        }
    };
    g.entries[0].outputs[0].node = out;
    g
}
