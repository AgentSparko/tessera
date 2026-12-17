//! Parity and narrow-form lowering checks for `allow`, `mask` and `causal`.

use tessera_kernels as _;

use tessera_graph::DimName::{Context, Heads, Rows, Vocab};
use tessera_graph::{DType, Dim, DimExpr, Graph, Mask, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Device, Pins, lower};
use tessera_rule_cases::testing::names;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Model, Port, Role};

/// A forward entry of tokens then positions.
fn tokens_and_positions(
    m: &Model,
    tokens: TensorType,
    positions: TensorType,
) -> [tessera_trace::Tensor; 2] {
    let port = |role, ty| Port { role, ty };
    let ports = [port(Role::Tokens, tokens), port(Role::Positions, positions)];
    m.entry(EntryKind::Forward, ports)
}

fn allow_graph(vocab: u64, words: u64, edit_words: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16), Dim::fixed(Vocab, vocab)]);
    let bits_dim = if edit_words == 0 {
        DimExpr::Const(words)
    } else {
        DimExpr::Const(words) + DimExpr::Const(edit_words)
    };
    let [x, bits] = tokens_and_positions(
        &m,
        TensorType::new([Rows, Vocab], DType::F32),
        TensorType::new(vec![Rows.into(), bits_dim], DType::U32),
    );
    let out = x.scale(1.0).allow(&bits);
    m.finish([(Role::Logits, &out)])
}

/// Each form picks `kernel` and matches. GPU plans skip `widen`.
fn check_forms(g: &Graph, rows: u64, kernel: &str, inputs: &[Tensor], label: &str) {
    let want = run(g, &[], 0, inputs).unwrap();
    let want = want[0].floats().unwrap();
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let forms: [(&'static dyn Stored, f32); 2] = [(F32_FORM, 1e-5), (BF16_FORM, 2e-2)];
    for settings in runs() {
        for (form, tol) in forms {
            let dev = Device::guess(&settings).pinned(Pins::default().activations(form));
            let plan = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
            let names = names(&plan);
            assert!(names.contains(&kernel), "{names:?}");
            if settings.gpu().is_some() {
                assert!(!names.contains(&"widen"), "{form:?}: {names:?}");
            }
            let mut runner = open(plan, &settings).unwrap();
            let got = runner.run(&views).unwrap();
            let got = got[0].floats().unwrap();
            assert_eq!(got.len(), want.len());
            let label = format!("{label} {} {:?}", form.name(), settings.backend);
            for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
                if w.is_infinite() {
                    assert_eq!(g, w, "{label} [{i}]: got={g} want={w}");
                } else {
                    assert!((g - w).abs() < tol, "{label} [{i}]: got={g} want={w}");
                }
            }
        }
    }
}

#[test]
fn allow_mask_parity() {
    let mut noise = Noise(149);
    for &(vocab, with_edits) in &[(64u64, false), (67u64, false), (64u64, true)] {
        let words = (vocab as usize).div_ceil(32);
        let edit_words = if with_edits { 6 } else { 0 };
        let stride = words + edit_words;
        let g = allow_graph(vocab, words as u64, edit_words as u64);
        let rows = 3usize;
        let x = noise.tensor(vec![rows, vocab as usize]);
        let mut mask = vec![0u32; rows * stride];
        let pats = [0x0000_0001u32, 0xFFFF_FFFFu32, 0xA5A5_5A5Au32];
        for r in 0..rows {
            for w in 0..words {
                mask[r * stride + w] = pats[(r + w) % pats.len()];
            }
            if with_edits {
                let base = r * stride + words;
                mask[base] = 0;
                mask[base + 1] = 17;
                mask[base + 2] = 0.5f32.to_bits();
                mask[base + 3] = (-0.25f32).to_bits();
                mask[base + 4] = 1.2f32.to_bits();
                mask[base + 5] = 0.8f32.to_bits();
            }
        }
        let bits = Tensor::u32(vec![rows, stride], mask);
        let label = format!("v={vocab} ed={with_edits}");
        check_forms(&g, rows as u64, "allow", &[x, bits], &label);
    }
}

fn mask_graph(heads: u64, queries: u64, keys: u64, kind: Mask) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Heads, heads),
        Dim::bounded(Rows, queries),
        Dim::fixed(Context, keys),
    ]);
    let (role, ty) = (
        Role::Tokens,
        TensorType::new([Heads, Rows, Context], DType::F32),
    );
    let [x] = m.entry(EntryKind::Forward, [Port { role, ty }]);
    let masked = x.scale(1.0).mask(kind);
    m.finish([(Role::Logits, &masked)])
}

fn causal_graph(heads: u64, rows: u64, width: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, rows),
        Dim::fixed(Heads, heads),
        Dim::fixed(Context, width),
    ]);
    let [x, pos] = tokens_and_positions(
        &m,
        TensorType::new([Rows, Heads, Context], DType::F32),
        TensorType::new([Rows], DType::U32),
    );
    let out = x.scale(1.0).causal(&pos);
    m.finish([(Role::Logits, &out)])
}

#[test]
fn mask_wide_narrow_parity() {
    let mut noise = Noise(91);
    for &keys in &[16u64, 19u64] {
        for kind in [Mask::Causal, Mask::Back(5), Mask::Within(3)] {
            let g = mask_graph(2, 6, keys, kind);
            let x = noise.tensor(vec![2, 6, keys as usize]);
            check_forms(&g, 6, "mask", &[x], &format!("mask keys={keys} {kind:?}"));
        }
    }
}

#[test]
fn causal_wide_narrow_parity() {
    let mut noise = Noise(103);
    for &width in &[24u64, 21u64] {
        let g = causal_graph(3, 5, width);
        let x = noise.tensor(vec![5, 3, width as usize]);
        let pos = Tensor::u32(vec![5], vec![0, 3, 7, 15, width as u32]);
        check_forms(&g, 5, "causal", &[x, pos], &format!("causal width={width}"));
    }
}
