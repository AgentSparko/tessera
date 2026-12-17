use crate::cpu_test::{close, eval, port as typed};
use crate::*;
use tessera_trace::DimName::*;
use tessera_trace::{DType, Dim, EntryKind, Graph, Mask, Model, Port, Role, TensorType};

fn model() -> Model {
    Model::new(vec![
        Dim::bounded(Seqs, 2),
        Dim::bounded(Rows, 4),
        Dim::bounded(Context, 4),
        Dim::fixed(Heads, 2),
        Dim::fixed(HeadDim, 3),
    ])
}

fn port(shape: impl Into<tessera_trace::Shape>) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(shape, DType::F32),
    }
}

fn ramp(shape: Vec<usize>) -> Tensor {
    let n = shape.iter().product::<usize>();
    Tensor::f32(shape, (0..n).map(|i| i as f32).collect())
}

fn views() -> Graph {
    let m = model();
    let [x] = m.entry(EntryKind::Forward, [port([Context, Heads, HeadDim])]);
    let sliced = x.slice(2, 1, 2);
    let swapped = x.permute(&[2, 0, 1]);
    let flat = x.reshape(vec![Context * Heads * HeadDim]);
    m.finish([
        (Role::Logits, &sliced),
        (Role::Logits, &swapped),
        (Role::Logits, &flat),
    ])
}

#[test]
fn views_move_data() {
    let out = run(&views(), &[], 0, &[ramp(vec![2, 2, 3])]).unwrap();
    assert_eq!(out[0].floats().unwrap(), [1., 2., 4., 5., 7., 8., 10., 11.]);
    assert_eq!(out[1].shape, [3, 2, 2]);
    assert_eq!(out[1].floats().unwrap()[..4], [0., 3., 6., 9.]);
    assert_eq!(out[2].shape, [12]);
}

#[test]
fn launch_sizes_checked() {
    let g = views();
    let too_long = run(&g, &[], 0, &[ramp(vec![5, 2, 3])]);
    assert!(matches!(too_long, Err(Error::Mismatch(_))));
    let wrong_heads = run(&g, &[], 0, &[ramp(vec![2, 3, 3])]);
    assert!(matches!(wrong_heads, Err(Error::Mismatch(_))));
}

fn attention(mask: Mask) -> Graph {
    let m = model();
    let shape = [Seqs, Context, Heads, HeadDim];
    let [q, k, v] = m.entry(EntryKind::Forward, [port(shape), port(shape), port(shape)]);
    let out = m.attend(mask, 0.5, [&q, &k, &v], None);
    m.finish([(Role::Logits, &out)])
}

fn qkv() -> [Tensor; 3] {
    let wave = |seed: f32| {
        let v = (0..48).map(|i| (i as f32 * seed).sin()).collect();
        Tensor::f32(vec![2, 4, 2, 3], v)
    };
    [wave(0.3), wave(0.7), wave(1.1)]
}

#[test]
fn causal_first_row() {
    let ins = qkv();
    let out = run(&attention(Mask::Causal), &[], 0, &ins).unwrap();
    let (o, v) = (out[0].floats().unwrap(), ins[2].floats().unwrap());
    assert_eq!(o[..6], v[..6]);
    assert_eq!(o[24..30], v[24..30]);
    let both = run(&attention(Mask::Bidirectional), &[], 0, &ins).unwrap();
    assert_ne!(both[0].floats().unwrap()[..6], v[..6]);
}

#[test]
fn delta_rule_replaces_values() {
    let (keys, rows) = ([Seqs, Context, KvHeads, HeadDim], [Seqs, Context, Heads]);
    let ports = [
        typed(keys, DType::F32),
        typed(keys, DType::F32),
        typed([Seqs, Context, Heads, HeadDim], DType::F32),
        typed(rows, DType::F32),
        typed(rows, DType::F32),
    ];
    let half = 0.5f32.ln();
    let inputs = [
        Tensor::f32(vec![1, 3, 1, 2], vec![1., 0., 1., 0., 1., 0.]),
        Tensor::f32(vec![1, 3, 1, 2], vec![1., 0., 0., 1., 1., 0.]),
        Tensor::f32(
            vec![1, 3, 2, 2],
            vec![1., 2., 1., 2., 3., 4., 3., 4., 5., 6., 5., 6.],
        ),
        Tensor::f32(vec![1, 3, 2], vec![0., half, 0., half, 0., half]),
        Tensor::f32(vec![1, 3, 2], vec![1., 0.5, 1., 0.5, 1., 0.5]),
    ];
    let out = eval(ports, &inputs, None, |m, [q, k, v, g, b]| {
        [m.delta(2.0, [&q, &k, &v], [&g, &b])]
    });
    // Head 0 overwrites key one. Head 1 decays and half-writes.
    let want = [2., 4., 1., 2., 2., 4., 0.5, 1., 10., 12., 5.125, 6.25];
    close(&out.unwrap()[0], &want);
}

#[test]
fn delta_rule_vector_decay() {
    let keys = [Seqs, Context, KvHeads, HeadDim];
    let vec_decay = [Seqs, Context, Heads, HeadDim];
    let rates = [Seqs, Context, Heads];
    let ports = [
        typed(keys, DType::F32),
        typed(keys, DType::F32),
        typed([Seqs, Context, Heads, HeadDim], DType::F32),
        typed(vec_decay, DType::F32),
        typed(rates, DType::F32),
    ];
    let half = 0.5f32.ln();
    let quarter = 0.25f32.ln();
    // Each key channel decays independently per head.
    let inputs = [
        Tensor::f32(vec![1, 3, 1, 2], vec![1., 0., 0., 1., 1., 1.]),
        Tensor::f32(vec![1, 3, 1, 2], vec![1., 0., 0., 1., 0., 0.]),
        Tensor::f32(
            vec![1, 3, 2, 2],
            vec![2., 4., 2., 4., 0., 8., 0., 8., 0., 0., 0., 0.],
        ),
        Tensor::f32(
            vec![1, 3, 2, 2],
            vec![
                0., 0., 0., 0., // t=0: h0, h1
                half, quarter, quarter, half, // t=1: h0, h1
                quarter, half, half, quarter, // t=2: h0, h1
            ],
        ),
        Tensor::f32(vec![1, 3, 2], vec![1., 1., 1., 1., 0., 0.]),
    ];
    let out = eval(ports, &inputs, None, |m, [q, k, v, g, b]| {
        [m.delta(1.0, [&q, &k, &v], [&g, &b])]
    });
    let want = [2., 4., 2., 4., 0., 8., 0., 8., 0.25, 4.5, 0.25, 2.5];
    close(&out.unwrap()[0], &want);
}

#[test]
fn delta_householder_matches_expanded() {
    let (seqs, ctx, heads, hh, dk, dv) = (1usize, 3usize, 2usize, 3usize, 4usize, 2usize);
    let q_data: Vec<f32> = (0..seqs * ctx * heads * dk)
        .map(|i| ((i as f32) * 0.13).sin() * 0.4)
        .collect();
    let k_data: Vec<f32> = (0..seqs * ctx * heads * hh * dk)
        .map(|i| ((i as f32) * 0.19).cos() * 0.35)
        .collect();
    let v_data: Vec<f32> = (0..seqs * ctx * heads * hh * dv)
        .map(|i| ((i as f32) * 0.23).sin() * 0.5)
        .collect();
    let g_data: Vec<f32> = (0..seqs * ctx * heads)
        .map(|i| -0.05 * ((i + 1) as f32))
        .collect();
    let b_data: Vec<f32> = (0..seqs * ctx * heads * hh)
        .map(|i| 0.2 + 0.1 * ((i % 5) as f32))
        .collect();
    let scale = (dk as f32).sqrt().recip();

    // Expand to 3*ctx single-Householder steps matching Mistral GDP reference.
    let mut eq = vec![0.0f32; seqs * ctx * hh * heads * dk];
    let mut ek = vec![0.0f32; seqs * ctx * hh * heads * dk];
    let mut ev = vec![0.0f32; seqs * ctx * hh * heads * dv];
    let mut eg = vec![0.0f32; seqs * ctx * hh * heads];
    let mut eb = vec![0.0f32; seqs * ctx * hh * heads];
    for t in 0..ctx {
        for h in 0..heads {
            eg[(t * hh) * heads + h] = g_data[t * heads + h];
            let q_src = (t * heads + h) * dk;
            let q_dst = ((t * hh + hh - 1) * heads + h) * dk;
            eq[q_dst..q_dst + dk].copy_from_slice(&q_data[q_src..q_src + dk]);
            for m in 0..hh {
                eb[(t * hh + m) * heads + h] = b_data[(t * heads + h) * hh + m];
                let k_src = ((t * heads + h) * hh + m) * dk;
                let k_dst = ((t * hh + m) * heads + h) * dk;
                ek[k_dst..k_dst + dk].copy_from_slice(&k_data[k_src..k_src + dk]);
                let v_src = ((t * heads + h) * hh + m) * dv;
                let v_dst = ((t * hh + m) * heads + h) * dv;
                ev[v_dst..v_dst + dv].copy_from_slice(&v_data[v_src..v_src + dv]);
            }
        }
    }
    let make_model = || {
        Model::new(vec![
            Dim::bounded(Seqs, seqs as u64),
            Dim::bounded(Context, (ctx * hh) as u64),
            Dim::fixed(Heads, heads as u64),
            Dim::fixed(KvHeads, heads as u64),
            Dim::fixed(HeadDim, dk as u64),
            Dim::fixed(Rows, dv as u64),
        ])
    };
    let exp_ports = [
        typed([Seqs, Context, KvHeads, HeadDim], DType::F32),
        typed([Seqs, Context, KvHeads, HeadDim], DType::F32),
        typed([Seqs, Context, Heads, Rows], DType::F32),
        typed([Seqs, Context, Heads], DType::F32),
        typed([Seqs, Context, Heads], DType::F32),
    ];
    let exp_in = [
        Tensor::f32(vec![seqs, ctx * hh, heads, dk], eq),
        Tensor::f32(vec![seqs, ctx * hh, heads, dk], ek),
        Tensor::f32(vec![seqs, ctx * hh, heads, dv], ev),
        Tensor::f32(vec![seqs, ctx * hh, heads], eg),
        Tensor::f32(vec![seqs, ctx * hh, heads], eb),
    ];
    let em = make_model();
    let [q, k, v, g, b] = em.entry(EntryKind::Forward, exp_ports);
    let eout = em.delta(scale, [&q, &k, &v], [&g, &b]);
    let egraph = em.finish([(Role::Logits, &eout)]);
    let exp_out = run(&egraph, &[], 0, &exp_in).unwrap();
    let exp_vals = exp_out[0].floats().unwrap();
    let mut want = Vec::with_capacity(ctx * heads * dv);
    for t in 0..ctx {
        let base = (t * hh + hh - 1) * heads * dv;
        want.extend_from_slice(&exp_vals[base..base + heads * dv]);
    }

    // Whole-sequence multi-Householder delta.
    let hh_d = tessera_graph::DimExpr::Const(hh as u64);
    let fport = |dims: Vec<tessera_graph::DimExpr>| Port {
        role: Role::Tokens,
        ty: TensorType::new(tessera_graph::Shape(dims), DType::F32),
    };
    let m = make_model();
    let ports = [
        typed([Seqs, Context, KvHeads, HeadDim], DType::F32),
        fport(vec![
            Seqs.into(),
            Context.into(),
            KvHeads.into(),
            hh_d.clone(),
            HeadDim.into(),
        ]),
        fport(vec![
            Seqs.into(),
            Context.into(),
            Heads.into(),
            hh_d.clone(),
            Rows.into(),
        ]),
        typed([Seqs, Context, Heads], DType::F32),
        fport(vec![
            Seqs.into(),
            Context.into(),
            Heads.into(),
            hh_d.clone(),
        ]),
    ];
    let [q, k, v, g, b] = m.entry(EntryKind::Forward, ports);
    let out = m.delta_householder(scale, hh as u32, [&q, &k, &v], [&g, &b]);
    let graph = m.finish([(Role::Logits, &out)]);
    let ins = [
        Tensor::f32(vec![seqs, ctx, heads, dk], q_data.clone()),
        Tensor::f32(vec![seqs, ctx, heads, hh, dk], k_data.clone()),
        Tensor::f32(vec![seqs, ctx, heads, hh, dv], v_data.clone()),
        Tensor::f32(vec![seqs, ctx, heads], g_data.clone()),
        Tensor::f32(vec![seqs, ctx, heads, hh], b_data.clone()),
    ];
    let got = run(&graph, &[], 0, &ins).unwrap();
    close(&got[0], &want);

    // Ragged multi-Householder delta across slots.
    let m = make_model();
    let st = m.kept(TensorType::new(
        tessera_graph::Shape(vec![Seqs.into(), Heads.into(), HeadDim.into(), Rows.into()]),
        DType::F32,
    ));
    let rports = [
        typed([Context, KvHeads, HeadDim], DType::F32),
        fport(vec![
            Context.into(),
            KvHeads.into(),
            hh_d.clone(),
            HeadDim.into(),
        ]),
        fport(vec![
            Context.into(),
            Heads.into(),
            hh_d.clone(),
            Rows.into(),
        ]),
        typed([Context, Heads], DType::F32),
        fport(vec![Context.into(), Heads.into(), hh_d]),
        typed([Context], DType::U32),
        typed([Context], DType::U32),
    ];
    let [q, k, v, g, b, sl, po] = m.entry(EntryKind::Step, rports);
    let out = m.delta_householder_rows(scale, hh as u32, &st, [&q, &k, &v], [&g, &b], [&sl, &po]);
    let graph = m.finish([(Role::Logits, &out)]);
    let mut store = Store::default();
    let ins_r = [
        Tensor::f32(vec![ctx, heads, dk], q_data),
        Tensor::f32(vec![ctx, heads, hh, dk], k_data),
        Tensor::f32(vec![ctx, heads, hh, dv], v_data),
        Tensor::f32(vec![ctx, heads], g_data),
        Tensor::f32(vec![ctx, heads, hh], b_data),
        Tensor::u32(vec![ctx], vec![0, 0, 0]),
        Tensor::u32(vec![ctx], vec![0, 1, 2]),
    ];
    let got_r = run_kept(&graph, &[], &mut store, 0, &ins_r).unwrap();
    close(&got_r[0], &want);
}

#[test]
fn narrow_values() {
    let m = model();
    let shape = [Seqs, Context, Heads, HeadDim];
    let ports = [port(shape), port(shape), port([Seqs, Context, Heads, Rows])];
    let [q, k, v] = m.entry(EntryKind::Forward, ports);
    let out = m.attend(Mask::Causal, 0.5, [&q, &k, &v], None);
    let g = m.finish([(Role::Logits, &out)]);
    let [q, k, _] = qkv();
    let v = ramp(vec![2, 4, 2, 1]);
    let out = run(&g, &[], 0, &[q, k, v.clone()]).unwrap();
    assert_eq!(out[0].shape, [2, 4, 2, 1]);
    // The first query of each sequence sees one value.
    let (o, v) = (out[0].floats().unwrap(), v.floats().unwrap());
    assert_eq!(o[..2], v[..2]);
    assert_eq!(o[8..10], v[8..10]);
}

#[test]
fn bind_checks_weights() {
    let m = model();
    let w = m.weight(
        &[tessera_trace::PathSeg::Index(0)],
        TensorType::new([Heads], DType::F32),
    );
    let [] = m.entry(EntryKind::Forward, []);
    let g = m.finish([(Role::Logits, &w)]);
    assert!(bind(&g, |_| None).is_err());
    assert!(bind(&g, |_| Some(Tensor::f32(vec![3], vec![1.0; 3]))).is_err());
    let ok = bind(&g, |_| Some(Tensor::f32(vec![2], vec![1.0; 2]))).unwrap();
    assert_eq!(ok[0].shape, [2]);
}

fn decode(mask: Mask) -> Graph {
    let m = model();
    let keys = [Seqs, Context, Heads, HeadDim];
    let ports = [port([Seqs, Rows, Heads, HeadDim]), port(keys), port(keys)];
    let [q, k, v] = m.entry(EntryKind::Forward, ports);
    let out = m.attend(mask, 0.5, [&q, &k, &v], None);
    m.finish([(Role::Logits, &out)])
}

fn decode_inputs(rows: usize) -> [Tensor; 3] {
    let [q, k, v] = qkv();
    let q = Tensor::f32(
        vec![2, rows, 2, 3],
        q.floats().unwrap()[..12 * rows].to_vec(),
    );
    [q, k, v]
}

#[test]
fn decode_sees_past_keys() {
    let ins = decode_inputs(1);
    let causal = run(&decode(Mask::Causal), &[], 0, &ins).unwrap();
    let both = run(&decode(Mask::Bidirectional), &[], 0, &ins).unwrap();
    assert_eq!(causal, both);
    let short = Tensor::f32(vec![2, 4, 2, 3], vec![0.0; 47]);
    let [q, _, v] = qkv();
    assert!(run(&attention(Mask::Causal), &[], 0, &[q, short, v]).is_err());
}

#[test]
fn entries_run_alone() {
    let m = model();
    let [a] = m.entry(EntryKind::Forward, [port([Heads])]);
    let first = m.finish([(Role::Logits, &a.scale(2.0))]);
    let [b] = m.entry(EntryKind::Forward, [port([Heads])]);
    let g = m.finish([(Role::Logits, &b.scale(3.0))]);
    assert_eq!(first.entries.len(), 1);
    let x = Tensor::f32(vec![2], vec![1.0, 2.0]);
    let out = run(&g, &[], 0, std::slice::from_ref(&x)).unwrap();
    assert_eq!(out[0].floats().unwrap(), [2.0, 4.0]);
    let out = run(&g, &[], 1, &[x]).unwrap();
    assert_eq!(out[0].floats().unwrap(), [3.0, 6.0]);
}

#[derive(tessera_trace::Weights)]
struct Proj {
    #[shape(HeadDim, Heads)]
    w: tessera_trace::Linear,
}

/// A matmul summing in `acc`, the form a pass derives.
fn summing(acc: DType) -> Graph {
    let m = model();
    let p: Proj = tessera_trace::declare(&m);
    let [x] = m.entry(EntryKind::Forward, [port([Rows, HeadDim])]);
    let mut g = m.finish([(Role::Logits, &x.matmul(&p.w))]);
    let n = g.nodes.last_mut().unwrap().numerics.as_mut().unwrap();
    n.accumulate = acc;
    tessera_graph::verify(&g).unwrap();
    g
}

#[test]
fn accumulators_follow_numerics() {
    let ones = bind(&summing(DType::F32), |_| {
        Some(Tensor::f32(vec![6], vec![1.0; 6]))
    })
    .unwrap();
    let x = Tensor::f32(vec![1, 3], vec![2048.0, 1.0, 1.0]);
    let sums = |acc| {
        let g = summing(acc);
        let out = run(&g, &ones, 0, std::slice::from_ref(&x)).unwrap();
        out[0].floats().unwrap().to_vec()
    };
    assert_eq!(sums(DType::F32), [2050.0, 2050.0]);
    assert_eq!(sums(DType::F16), [2048.0, 2048.0]);
    assert_eq!(sums(DType::Bf16), [2048.0, 2048.0]);
}

/// Concat, center and unit sum over `[Context, Heads, HeadDim]` rows.
fn row_ops() -> Graph {
    let m = model();
    let [x] = m.entry(EntryKind::Forward, [port([Context, Heads, HeadDim])]);
    let outs = [x.concat(&x), x.center(), x.unit_sum()];
    m.finish([
        (Role::Logits, &outs[0]),
        (Role::Logits, &outs[1]),
        (Role::Logits, &outs[2]),
    ])
}

#[test]
fn join_center_sum() {
    let out = run(&row_ops(), &[], 0, &[ramp(vec![1, 2, 3])]).unwrap();
    assert_eq!(
        out[0].floats().unwrap(),
        [0., 1., 2., 0., 1., 2., 3., 4., 5., 3., 4., 5.]
    );
    assert_eq!(out[1].floats().unwrap(), [-1., 0., 1., -1., 0., 1.]);
    assert_eq!(
        out[2].floats().unwrap(),
        [0., 1. / 3., 2. / 3., 0.25, 1. / 3., 5. / 12.]
    );
}

/// Keys and values `[Seqs, Context, heads, HeadDim]`, as one port.
fn kv_port(heads: tessera_trace::DimName) -> Port {
    typed([Seqs, Context, heads, HeadDim], DType::F32)
}

/// Zero queries average the keys they see in `v`.
fn window(rows: usize, v: &[f32]) -> Tensor {
    let q = Tensor::f32(vec![1, rows, 1, 2], vec![0.0; rows * 2]);
    let kv = Tensor::f32(vec![1, v.len() / 2, 1, 2], v.to_vec());
    let q_port = typed([Seqs, Rows, KvHeads, HeadDim], DType::F32);
    let ports = [q_port, kv_port(KvHeads), kv_port(KvHeads)];
    let out = eval(ports, &[q, kv.clone(), kv], None, |m, [q, k, v]| {
        [m.attend(Mask::Within(1), 1.0, [&q, &k, &v], None)]
    });
    out.unwrap().remove(0)
}

/// Two rows, 4 query heads over 2 key heads.
fn rows_over(positions: Vec<u32>) -> Result<Vec<Tensor>, Error> {
    let ln3 = 3f32.ln();
    let mut k = vec![0., ln3, 0., 0., ln3, 0., 0., 0., 99., 99., 99., 99.];
    k.extend([9.; 12]);
    let mut v = vec![4., -8., 0., 2., 8., 4., 4., 0., 99., 99., 99., 99.];
    v.extend([-1., 2., 3., -3., 50., 50., 50., 50., 60., 60., 60., 60.]);
    let ids = |v| Tensor::u32(vec![2], v);
    let inputs = [
        Tensor::f32(vec![2, 4, 2], [1., 0., 0., 1.].repeat(4)),
        Tensor::f32(vec![2, 3, 2, 2], k),
        Tensor::f32(vec![2, 3, 2, 2], v),
        ids(vec![1, 0]),
        ids(positions),
    ];
    let idx = || typed([Rows], DType::U32);
    let q = typed([Rows, Hidden, HeadDim], DType::F32);
    let ports = [q, kv_port(Heads), kv_port(Heads), idx(), idx()];
    eval(ports, &inputs, None, |m, [q, k, v, s, p]| {
        [m.attend_rows(Mask::Causal, 1.0, [&q, &k, &v], [&s, &p], None)]
    })
}

#[test]
fn window_edges() {
    let v: Vec<f32> = (0..4).flat_map(|t| [(1 << t) as f32, -t as f32]).collect();
    // One key either side, cut at both ends.
    let want = [1.5, -0.5, 7. / 3., -1., 14. / 3., -2., 6., -2.5];
    close(&window(4, &v), &want);
    // A lone query sits at the last position.
    close(&window(1, &v), &want[6..]);
}

#[test]
fn rows_read_slots() {
    let out = rows_over(vec![0, 1]).unwrap();
    // Row 0 sees one key. Row 1 weighs two.
    let want = [
        -1., 2., -1., 2., 3., -3., 3., -3., 7., 1., 5., -5., 2., 1., 2., 1.,
    ];
    close(&out[0], &want);
    assert!(matches!(rows_over(vec![0, 3]), Err(Error::Mismatch(_))));
}

/// Merging duplicate keys with `ln(2)` matches 2-copy attention.
#[test]
fn slot_bias_invariance() {
    let (seqs, heads, kvh, dim, ctx, dup) = (2, 4, 2, 4, 5, 1);
    let make_kv = |n: usize, copy: Option<usize>, off: f32| {
        let mut out = Vec::with_capacity(seqs * n * kvh * dim);
        for s in 0..seqs {
            for t in 0..n {
                let src = if copy.is_some_and(|c| t > c) {
                    t - 1
                } else {
                    t
                };
                for h in 0..kvh {
                    for d in 0..dim {
                        out.push(
                            (((s * 31 + src * 17 + h * 7 + d * 3) % 19) as f32 - 9.0) * 0.1 + off,
                        );
                    }
                }
            }
        }
        Tensor::f32(vec![seqs, n, kvh, dim], out)
    };
    let (k_u, v_u) = (
        make_kv(ctx + 1, Some(dup), 0.1),
        make_kv(ctx + 1, Some(dup), -0.05),
    );
    let (k_m, v_m) = (make_kv(ctx, None, 0.1), make_kv(ctx, None, -0.05));
    let mut sb = vec![0.0f32; seqs * ctx * kvh];
    for s in 0..seqs {
        for h in 0..kvh {
            sb[(s * ctx + dup) * kvh + h] = 2.0f32.ln();
        }
    }
    let sb_t = Tensor::f32(vec![seqs, ctx, kvh], sb);
    let run_case = |ragged: bool, n: usize, biased: bool, ins: &[Tensor]| {
        let m = Model::new(vec![
            Dim::fixed(Seqs, seqs as u64),
            Dim::fixed(Rows, 2),
            Dim::fixed(Context, n as u64),
            Dim::fixed(Heads, heads as u64),
            Dim::fixed(KvHeads, kvh as u64),
            Dim::fixed(HeadDim, dim as u64),
        ]);
        let q_p = if ragged {
            port([Rows, Heads, HeadDim])
        } else {
            port([Seqs, Rows, Heads, HeadDim])
        };
        let kv_p = port([Seqs, Context, KvHeads, HeadDim]);
        let mut ps = vec![q_p, kv_p.clone(), kv_p];
        if ragged {
            ps.extend([typed([Rows], DType::U32), typed([Rows], DType::U32)]);
        }
        if biased {
            ps.push(port([Seqs, Context, KvHeads]));
        }
        let a = m.entry_many(EntryKind::Forward, &ps);
        let by = ragged.then(|| [&a[3], &a[4]]);
        let out = if biased {
            m.attend_slot_bias(
                Mask::Causal,
                0.5,
                [&a[0], &a[1], &a[2]],
                by,
                a.last().unwrap(),
            )
        } else if let Some(by) = by {
            m.attend_rows(Mask::Causal, 0.5, [&a[0], &a[1], &a[2]], by, None)
        } else {
            m.attend(Mask::Causal, 0.5, [&a[0], &a[1], &a[2]], None)
        };
        run(&m.finish([(Role::Logits, &out)]), &[], 0, ins)
            .unwrap()
            .remove(0)
    };
    let qr = Tensor::f32(
        vec![2, heads, dim],
        (0..2 * heads * dim)
            .map(|i| ((i * 13 % 17) as f32 - 8.0) * 0.12)
            .collect(),
    );
    let sl = Tensor::u32(vec![2], vec![0, 1]);
    let r_u = run_case(
        true,
        ctx + 1,
        false,
        &[
            qr.clone(),
            k_u.clone(),
            v_u.clone(),
            sl.clone(),
            Tensor::u32(vec![2], vec![4, 5]),
        ],
    );
    let r_m = run_case(
        true,
        ctx,
        true,
        &[
            qr,
            k_m.clone(),
            v_m.clone(),
            sl,
            Tensor::u32(vec![2], vec![3, 4]),
            sb_t.clone(),
        ],
    );
    close(&r_m, r_u.floats().unwrap());
    let qw = Tensor::f32(
        vec![seqs, 2, heads, dim],
        (0..seqs * 2 * heads * dim)
            .map(|i| ((i * 11 % 19) as f32 - 9.0) * 0.1)
            .collect(),
    );
    let w_u = run_case(false, ctx + 1, false, &[qw.clone(), k_u, v_u]);
    let w_m = run_case(false, ctx, true, &[qw, k_m, v_m, sb_t]);
    close(&w_m, w_u.floats().unwrap());
}
