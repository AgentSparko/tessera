//! Multi-rank interpreter parity for sharded `Stage::Allow` heads.

use tessera_graph::DimName::*;
use tessera_graph::{
    DType, Dim, EntryKind, Op, Parts, PathSeg, Placement, Port, Role, Row, Stage, TensorType,
};
use tessera_graph_passes::shard;
use tessera_interp::{Tensor, run, run_parts};
use tessera_trace::{Linear, Model, Weights, mask_port, pick};

#[test]
fn guided_head_parity() {
    let cases = [
        (64usize, Parts::even(1), false),
        (64, Parts::even(2), false),
        (128, Parts::even(4), false),
        (100, Parts::even(4), true),
        (70, Parts::even(2), true),
        (68, Parts::even(4), false),
        (96, Parts(vec![1, 3]), true),
    ];
    for (vocab, parts, with_edits) in cases {
        let words = vocab.div_ceil(32);
        let k = if with_edits { 2usize } else { 0 };
        let m = Model::new(vec![
            Dim::bounded(Rows, 8),
            Dim::fixed(Hidden, 4),
            Dim::fixed(Vocab, vocab as u64),
            Dim::fixed(VocabWords, words as u64),
            Dim::fixed(EditWords, (3 * k) as u64),
        ]);
        let in_port = Port {
            role: Role::Logits,
            ty: TensorType::new([Rows, Hidden], DType::F32),
        };
        let [x, bits] = m.entry(EntryKind::Step, [in_port, mask_port()]);
        let mut p = vec![PathSeg::Field("head".into())];
        let head = Linear::declare(&m, &mut p, &[Hidden.into(), Vocab.into()]);
        let g = pick(&m, &x.matmul(&head), Some(&bits), None);
        let sh = shard(&g, &parts).unwrap();
        if parts.ranks() > 1 {
            assert!(sh.whole.is_empty(), "v={vocab} p={parts:?}: {:?}", sh.whole);
            assert!(matches!(
                sh.graph.weights[0].ty.placement,
                Placement::Split { axis: 0, .. }
            ));
        }
        if parts.ranks() > 1 && parts.is_even() {
            let tok = sh.graph.entries[0].outputs[0].node;
            let ag = Op::Row(Row(vec![Stage::AllGather]));
            let mut stack = vec![tok];
            let mut seen = vec![false; sh.graph.nodes.len()];
            let mut full_ag = 0usize;
            while let Some(id) = stack.pop() {
                if !std::mem::replace(&mut seen[id.0 as usize], true) {
                    let n = sh.graph.node(id);
                    if n.op == ag && n.ty.rank() == 2 {
                        full_ag += 1;
                    }
                    stack.extend(n.args.iter().copied());
                }
            }
            assert_eq!(full_ag, 0, "v={vocab} p={parts:?} kept full AllGather");
        }
        // Negative weights expose missing -inf padding on empty shards.
        let mut w = vec![0.0f32; vocab * 4];
        for v in 0..vocab {
            w[v * 4] = -1.0 - (v as f32) * 0.05;
            w[v * 4 + 1] = ((v % 7) as f32 - 3.0) * 0.4;
        }
        let rows = 5usize;
        let mut xv = vec![0.0f32; rows * 4];
        for r in 0..rows {
            xv[r * 4] = 1.0;
            xv[r * 4 + 1] = if r == 4 { 0.0 } else { 0.5 };
        }
        let last_tok = vocab - 1;
        // Force an exact cross-rank tie on row 4.
        w[last_tok * 4] = w[4];
        let stride = words + 3 * k;
        let mut mv = vec![0u32; rows * stride];
        for w_i in 0..words {
            mv[w_i] = u32::MAX;
            mv[stride + w_i] = 0xA5A5_5A5A;
        }
        mv[2 * stride] = 1 << 2;
        mv[3 * stride + last_tok / 32] = 1 << (last_tok % 32);
        mv[4 * stride] = 1 << 1;
        mv[4 * stride + last_tok / 32] |= 1 << (last_tok % 32);
        if with_edits {
            for r in 0..rows {
                let b = r * stride + words;
                let boost = if r == 1 { 20.0f32 } else { 0.0 };
                mv[b] = 1;
                mv[b + 1] = (last_tok - 1) as u32;
                mv[b + 2] = (-0.5f32).to_bits();
                mv[b + 3] = boost.to_bits();
                mv[b + 4] = 1.25f32.to_bits();
                mv[b + 5] = 0.8f32.to_bits();
            }
        }
        let ws = [Tensor::f32(vec![vocab, 4], w)];
        let ins = [
            Tensor::f32(vec![rows, 4], xv),
            Tensor::u32(vec![rows, stride], mv),
        ];
        let want = run(&g, &ws, 0, &ins).unwrap();
        let got = run_parts(&sh.graph, &ws, 0, &ins, &parts).unwrap();
        assert_eq!(got[0], want[0], "tokens v={vocab} p={parts:?}");
        let (gl, wl) = (got[1].floats().unwrap(), want[1].floats().unwrap());
        assert_eq!(gl.len(), wl.len());
        for (i, (&a, &b)) in gl.iter().zip(wl).enumerate() {
            if b.is_infinite() {
                assert_eq!(a, b, "v={vocab} p={parts:?} [{i}]");
            } else {
                assert!(
                    (a - b).abs() < 1e-5,
                    "v={vocab} p={parts:?} [{i}] {a} != {b}"
                );
            }
        }
    }
}
