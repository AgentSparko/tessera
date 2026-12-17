//! Softplus, signed-sqrt scaling and zero-sum unit-sum parity.

use tessera_rules as _;

use tessera_graph::DimName::{Rows, Vocab};
use tessera_graph::{Dim, EntryKind, Role};
use tessera_interp::{Tensor, run};
use tessera_lower::{Device, lower};
use tessera_rule_cases::testing::gap;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::floats;
use tessera_trace::Act::{SignedSqrt, Softplus};
use tessera_trace::Model;

#[test]
fn softplus_zero_sum() {
    let m = Model::new(vec![Dim::bounded(Rows, 16), Dim::fixed(Vocab, 8)]);
    let [x] = m.entry(EntryKind::Step, [floats([Rows, Vocab])]);
    let sp = x.act(Softplus);
    let rt = sp.scale(f32::from_bits(227 << 23)).act(SignedSqrt);
    let rt = rt.scale(f32::from_bits(77 << 23));
    let g = m.finish([(Role::Logits, &sp), (Role::Logits, &rt)]);
    let zm = Model::new(vec![Dim::bounded(Rows, 16), Dim::fixed(Vocab, 8)]);
    let [zx] = zm.entry(EntryKind::Step, [floats([Rows, Vocab])]);
    let zu = zx.unit_sum();
    let zg = zm.finish([(Role::Logits, &zu)]);
    let vals = [-80.0f32, -40.0, -20.0, -16.7, -15.0, -4.0, 0.0, 12.0];
    let inp = [Tensor::f32(vec![1, 8], vals.to_vec())];
    let z = [Tensor::f32(vec![2, 8], vec![0.0; 16])];
    let want = run(&g, &[], 0, &inp).unwrap();
    let zw = run(&zg, &[], 0, &z).unwrap();
    for (&x0, &r) in vals.iter().zip(want[1].floats().unwrap()) {
        let ex = (x0.max(0.0) + (-x0.abs()).exp().ln_1p()).sqrt();
        assert!((r - ex).abs() <= ex * 1e-5 + 1e-30);
    }
    assert!(zw[0].floats().unwrap().iter().all(|&v| v == 0.0));
    for s in runs() {
        let d = Device::guess(&s);
        let p = lower(&g, 0, &[(Rows, 1)], &d).unwrap();
        assert!(gap(p, &s, &[], &inp, &want) < 1e-4);
        let zp = lower(&zg, 0, &[(Rows, 2)], &d).unwrap();
        assert_eq!(gap(zp, &s, &[], &z, &zw), 0.0);
    }
}
