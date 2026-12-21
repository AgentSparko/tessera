//! Lowering and CUDA parity tests for DeepSeek-V4.1 Engram gating.

use tessera_cuda_ds41 as _;
use tessera_hca as _;
use tessera_kernels as _;

use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, Node, NodeId, Op, Output, Port, Role, Row,
    Stage, TensorType, View,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::{Device, lower};
use tessera_rule_cases::testing::cuda::{find_step, gb10_dev};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, x_pair_of};

fn add_node(g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty,
        numerics: None,
    });
    id
}

fn engram_graph(
    hc: u64,
    hid: u64,
    dt: DType,
    w_dt: DType,
    mask: bool,
    msl: Option<(u64, u64)>,
) -> Graph {
    let (c, r) = (DimExpr::Const, DimExpr::from(Rows));
    let (ft, wt) = (|ds| TensorType::new(ds, dt), |ds| TensorType::new(ds, w_dt));
    let (mut g, mut ins) = (Graph::new(vec![Dim::bounded(Rows, 6144)]), Vec::new());
    let mut input = |ty: TensorType| {
        let port = ins.len() as u32;
        ins.push(Port {
            role: Role::Tokens,
            ty: ty.clone(),
        });
        add_node(&mut g, Op::Input { entry: 0, port }, vec![], ty)
    };
    let hch = vec![r.clone(), c(hc), c(hid)];
    let h = input(ft(hch.clone()));
    let kv = input(ft(vec![r.clone(), c((hc + 1) * hid)]));
    let (qw, kw) = (
        input(wt(vec![c(hc), c(hid)])),
        input(wt(vec![c(hc), c(hid)])),
    );
    let mk = mask.then(|| input(wt(vec![msl.map_or_else(|| r.clone(), |(w, _)| c(w)), c(1)])));
    let mut op = |o, a, s| add_node(&mut g, o, a, ft(s));
    let sl = |axis, start, len| Op::View(View::Slice { axis, start, len });
    let rsh = |s: &[DimExpr]| Op::View(View::Reshape(s.to_vec().into()));
    let exp = |axis, to| Op::View(View::Expand { axis, to: c(to) });
    let rw = |s| Op::Row(Row(s));
    let ksl = op(
        sl(1, c(0), c(hc * hid)),
        vec![kv],
        vec![r.clone(), c(hc * hid)],
    );
    let keys = op(rsh(&hch), vec![ksl], hch.clone());
    let vsl = op(
        sl(1, c(hc * hid), c(hid)),
        vec![kv],
        vec![r.clone(), c(hid)],
    );
    let vr = op(
        rsh(&[r.clone(), c(1), c(hid)]),
        vec![vsl],
        vec![r.clone(), c(1), c(hid)],
    );
    let val = op(exp(1, hc), vec![vr], hch.clone());
    let rms = rw(vec![Stage::Rms { eps: 1e-20 }]);
    let (hr, kr) = (
        op(rms.clone(), vec![h], hch.clone()),
        op(rms, vec![keys], hch.clone()),
    );
    let qn = op(rw(vec![Stage::Mul]), vec![hr, qw], hch.clone());
    let kn = op(rw(vec![Stage::Mul]), vec![kr, kw], hch.clone());
    let prod = op(rw(vec![Stage::Mul]), vec![qn, kn], hch.clone());
    let mn = op(Op::Mean(2), vec![prod], vec![r.clone(), c(hc)]);
    let sc = op(
        rw(vec![
            Stage::Scale((hid as f32).sqrt()),
            Stage::Act(Act::SignedSqrt),
            Stage::Act(Act::Sigmoid),
        ]),
        vec![mn],
        vec![r.clone(), c(hc)],
    );
    let ghc = match mk {
        Some(m) => {
            let lead = msl.map_or_else(|| r.clone(), |(w, _)| c(w));
            let mut me = op(exp(1, hc), vec![m], vec![lead, c(hc)]);
            if let Some((_, st)) = msl {
                me = op(sl(0, c(st), r.clone()), vec![me], vec![r.clone(), c(hc)]);
            }
            op(rw(vec![Stage::Mul]), vec![sc, me], vec![r.clone(), c(hc)])
        }
        None => sc,
    };
    let gr = op(
        rsh(&[r.clone(), c(hc), c(1)]),
        vec![ghc],
        vec![r, c(hc), c(1)],
    );
    let gate = op(exp(2, hid), vec![gr], hch.clone());
    let vg = op(rw(vec![Stage::Mul]), vec![val, gate], hch.clone());
    let out = op(rw(vec![Stage::Add]), vec![h, vg], hch);
    let outputs = vec![Output {
        role: Role::Logits,
        node: out,
    }];
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs,
    });
    g
}

#[test]
fn ds41_engram_parity() {
    let mut pins = Pins::all(BF16_FORM);
    (pins.activations, pins.outputs) = (BF16_FORM, BF16_FORM);
    let dev = gb10_dev(BF16_FORM).pinned(pins);
    for (mask, msl) in [(false, None), (true, Some((24576u64, 6144u64)))] {
        let g = engram_graph(4, 5120, DType::Bf16, DType::F32, mask, msl);
        let p = lower(&g, 0, &[(Rows, 6144)], &dev).unwrap();
        let st = find_step(&p, "cuda_ds41_engram");
        assert_eq!(
            (p.steps.len(), st.kernel.source().entry()),
            (1, "tessera_ds41_engram_bf16_s2")
        );
    }
    let g_gen = engram_graph(4, 130, DType::Bf16, DType::F32, false, None);
    let p_gen = lower(&g_gen, 0, &[(Rows, 8)], &dev).unwrap();
    assert_eq!(
        find_step(&p_gen, "cuda_ds41_engram")
            .kernel
            .source()
            .entry(),
        "tessera_ds41_engram_generic"
    );
    let mut off = dev.clone();
    off.knobs.parse("cuda_ds41_engram:enabled=0").unwrap();
    let g_bf = engram_graph(4, 5120, DType::Bf16, DType::F32, false, None);
    let p_off = lower(&g_bf, 0, &[(Rows, 6144)], &off).unwrap();
    assert!(
        p_off
            .steps
            .iter()
            .all(|s| s.kernel.name() != "cuda_ds41_engram")
    );

    for s in runs() {
        let base = Device::guess(&s);
        if base.platform.backend != "cuda" {
            continue;
        }
        for (rows, hid, bf16, w_bf16, mask, msl) in [
            (7usize, 5120usize, true, false, false, None),
            (64, 5120, true, false, true, None),
            (72, 5120, true, false, true, None),
            (6, 5120, true, false, true, Some((24u64, 6u64))),
            (5, 256, true, true, true, None),
            (5, 130, true, false, false, None),
            (6, 5120, false, false, true, None),
        ] {
            let (dt, w_dt) = (
                if bf16 { DType::Bf16 } else { DType::F32 },
                if w_bf16 { DType::Bf16 } else { DType::F32 },
            );
            let g = engram_graph(4, hid as u64, dt, w_dt, mask, msl);
            let g_ref = engram_graph(4, hid as u64, DType::F32, DType::F32, mask, msl);
            let form = if bf16 { BF16_FORM } else { F32_FORM };
            let mut ps = Pins::all(form);
            (ps.activations, ps.outputs) = (form, form);
            let pl = lower(&g, 0, &[(Rows, rows as u64)], &base.clone().pinned(ps)).unwrap();
            let st = find_step(&pl, "cuda_ds41_engram");
            let want_entry = if bf16 && hid.is_multiple_of(8) && hid <= 5120 {
                "tessera_ds41_engram_bf16_s2"
            } else {
                "tessera_ds41_engram_generic"
            };
            assert_eq!(st.kernel.source().entry(), want_entry);
            let mut rng = Noise(0xE19A_0001 ^ (rows as u64) ^ ((hid as u64) << 8));
            let mut mk = |sh: Vec<usize>, sc: f32, b: bool| {
                let v: Vec<f32> = (0..sh.iter().product()).map(|_| rng.draw() * sc).collect();
                x_pair_of(sh, v, b)
            };
            let ((hr, hd), (kr, kd)) = (
                mk(vec![rows, 4, hid], 0.5, bf16),
                mk(vec![rows, 5 * hid], 0.4, bf16),
            );
            let ((qr, qd), (wr, wd)) =
                (mk(vec![4, hid], 0.6, w_bf16), mk(vec![4, hid], 0.6, w_bf16));
            let (mut ref_in, mut dev_in) = (vec![hr, kr, qr, wr], vec![hd, kd, qd, wd]);
            if mask {
                let ml = msl.map_or(rows, |(w, _)| w as usize);
                let mv: Vec<f32> = (0..ml)
                    .map(|i| f32::from(!((i % 3 == 0) ^ (6..10).contains(&i))))
                    .collect();
                let (mr, md) = x_pair_of(vec![ml, 1], mv, w_bf16);
                ref_in.push(mr);
                dev_in.push(md);
            }
            let want = run(&g_ref, &[], 0, &ref_in).unwrap()[0]
                .view()
                .to_f32()
                .unwrap();
            let mut rt = open(pl, &s).unwrap();
            let vs: Vec<_> = dev_in.iter().map(Tensor::view).collect();
            let got = rt.run(&vs).unwrap()[0].view().to_f32().unwrap();
            let cos = cosine_f32(&want, &got);
            let max_d = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                cos >= 0.9998 && max_d <= 0.03,
                "r={rows} d={hid} bf={bf16}: {cos},{max_d}"
            );
        }
    }
}
