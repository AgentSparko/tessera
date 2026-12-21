//! Mistral 5 MTP graph parity, unembed entry, and TP/EP sharding.

use tessera_graph::{
    DType, DimName, MoeShard, Numerics, Op, Parts, PathSeg, Placement, Role, Row, Stage,
    shard_mode, shard_with, verify,
};
use tessera_interp::{Store, Tensor as T, run, run_kept, run_parts};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Cluster, Device, Pins, Platform, Settings, lower};
use tessera_models_moe::mistral5::{
    Config, Moe, RotatedMoe, mtp_config, mtp_stepper, mtp_stepper_host_embed, mtp_tap_layer,
    stepper,
};
use tessera_models_moe::mtp;
use tessera_rules as _;
use tessera_testkit::{Noise, max_abs_diff, weights};

#[test]
fn mtp_parity_and_sharding() {
    let mut base = Config::mistral5_small();
    base.stack.ffn = 512;
    base.stack.taps = vec![mtp_tap_layer(&base)];
    let target = stepper::<Moe>(&base);
    verify(&target).unwrap();
    assert_eq!(target.entries.len(), 2);
    assert!(
        target
            .dims
            .iter()
            .any(|d| d.name == DimName::named("DraftVocab") && d.size.max() == base.stack.vocab)
    );
    let u_outs = &target.entries[1].outputs;
    for role in [Role::Tokens, Role::Logits, Role::Candidates, Role::Picks] {
        assert!(u_outs.iter().any(|o| o.role == role), "missing {role:?}");
    }
    let tws = weights(&target, &mut Noise(23));
    let hid = base.stack.hidden as usize;
    let h_in = T::f32(
        vec![2, hid],
        (0..2 * hid)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect(),
    );
    let unembed = run(&target, &tws, 1, std::slice::from_ref(&h_in)).unwrap();
    let parts2 = Parts::even(2);
    let sh_t = shard_mode(&target, &parts2, &|_, _, _, _| true, MoeShard::Ep).unwrap();
    verify(&sh_t.graph).unwrap();
    let got_u = run_parts(&sh_t.graph, &tws, 1, std::slice::from_ref(&h_in), &parts2).unwrap();
    let u_diff = max_abs_diff(got_u[1].floats().unwrap(), unembed[1].floats().unwrap());
    assert!(u_diff < 1e-4, "unembed tp2 diff={u_diff:.3e}");

    let sh_k = shard_with(&target, &parts2, &|_, _, _, _| true, MoeShard::Ep, 1).unwrap();
    verify(&sh_k.graph).unwrap();
    let hw = sh_k
        .graph
        .weights
        .iter()
        .find(|w| PathSeg::dotted(&w.path) == "head");
    assert_eq!(hw.unwrap().ty.placement, Placement::split(1));
    let got_k = run_parts(&sh_k.graph, &tws, 1, std::slice::from_ref(&h_in), &parts2).unwrap();
    assert!(max_abs_diff(got_k[1].floats().unwrap(), unembed[1].floats().unwrap()) < 1e-4);
    let i4 = named("int4_g32").unwrap();
    let pins = Pins::default().activations(BF16_FORM).pin("head", i4);
    let dev = Device::guess(&Settings::default())
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .zoned(Cluster::two("gpu0", "gpu1"))
        .ranked(vec![0, 1])
        .as_rank(1)
        .pinned(pins);
    let wired = sh_k.graph.wired(DType::Fp8);
    let ar_f32 = |n: &tessera_graph::Node| {
        n.op == Op::Row(Row(vec![Stage::AllReduce]))
            && n.numerics == Some(Numerics::pinned(DType::F32))
    };
    assert_eq!(wired.nodes.iter().filter(|n| ar_f32(n)).count(), 2);
    let draft = DimName::named("DraftVocab");
    use DimName::{Context, Rows, Seqs};
    let d0 = [(Rows, 3), (Context, 4), (Seqs, 1), (draft, 16)];
    let p0 = lower(&wired, 0, &d0, &dev).unwrap();
    let p1 = lower(&wired, 1, &[(Rows, 1), (draft, 16)], &dev).unwrap();
    let has_head = |p: &tessera_lower::Plan| {
        p.steps.iter().any(|s| {
            s.kernel.name().contains("int4") && s.kernel.sizes().last() == Some(&(hid / 2))
        }) && p.steps.iter().any(|s| {
            s.kernel.name() == "all_reduce" && s.covers.iter().any(|&id| ar_f32(wired.node(id)))
        })
    };
    assert!(has_head(&p0) && has_head(&p1));

    let u = |v: &[u32]| T::u32(vec![v.len()], v.to_vec());
    for shortcut_moe in [true, false] {
        let mut mc = mtp_config(&base);
        mc.shortcut_moe = shortcut_moe;
        let d = mtp_stepper::<Moe>(&mc);
        let h = mtp_stepper_host_embed::<Moe>(&mc);
        verify(&d).unwrap();
        verify(&h).unwrap();
        assert_eq!(h.weights.len() + 1, d.weights.len());
        verify(&mtp_stepper::<RotatedMoe>(&mc)).unwrap();
        verify(&mtp_stepper_host_embed::<RotatedMoe>(&mc)).unwrap();
        let ws = weights(&d, &mut Noise(31 + u64::from(shortcut_moe)));
        let emb_w = ws[0].floats().unwrap();
        let (mut st0, mut st1, mut st2) = (Store::default(), Store::default(), Store::default());
        let (toks, pos, slots) = ([3u32, 17, 5], [0u32, 1, 2], [0u32, 0, 0]);
        let tap = T::f32(
            vec![3, hid],
            (0..3 * hid)
                .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
                .collect(),
        );
        let sc0 = T::f32(vec![3, 1], vec![0.0, 1.0, 1.0]);
        let sc1 = T::f32(vec![3, 1], vec![1.0, 1.0, 1.0]);
        let ple_vals: Vec<f32> = toks
            .iter()
            .flat_map(|&i| &emb_w[i as usize * hid..][..hid])
            .copied()
            .collect();
        let ple = T::f32(vec![3, hid], ple_vals);
        let ins0 = [u(&toks), u(&pos), u(&slots), tap.clone(), sc0.clone()];
        let ins1 = [u(&toks), u(&pos), u(&slots), tap.clone(), sc1];
        let ins_h = [u(&toks), u(&pos), u(&slots), tap, sc0, ple];
        let o0 = run_kept(&d, &ws, &mut st0, 0, &ins0).unwrap();
        let o1 = run_kept(&d, &ws, &mut st1, 0, &ins1).unwrap();
        let oh = run_kept(&h, &ws[1..], &mut st2, 0, &ins_h).unwrap();
        assert_eq!(o0[0].bytes(), o1[0].bytes(), "scale must not mask pos=0");
        assert_eq!(o0[0].bytes(), oh[0].bytes(), "host embed must match");

        for ranks in [2usize, 4] {
            let parts = Parts::even(ranks);
            for mode in [MoeShard::Ep, MoeShard::Tp] {
                let sh = mtp::shard(&d, &parts, &|_, _, _, _| true, mode).unwrap();
                verify(&sh.graph).unwrap();
                let place = |p: &str| {
                    sh.graph
                        .weights
                        .iter()
                        .find(|w| PathSeg::dotted(&w.path) == p)
                        .unwrap()
                        .ty
                        .placement
                };
                assert_eq!(place("eh_proj"), Placement::split(0));
                assert_eq!(place("mqa.wq"), Placement::split(0));
                assert_eq!(place("mqa.wk"), Placement::Replicated);
                assert_eq!(place("mqa.wo"), Placement::split(1));
                let got = run_parts(&sh.graph, &ws, 0, &ins0, &parts).unwrap();
                let diff = got[0]
                    .floats()
                    .unwrap()
                    .iter()
                    .zip(o0[0].floats().unwrap())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    diff < 1e-4,
                    "shortcut={shortcut_moe} ranks={ranks} mode={mode:?} diff={diff:.3e}"
                );
            }
        }
    }
}
