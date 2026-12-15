//! Lane kernels against the CPU interpreter.

// The other matmul rules come from here.
use tessera_kernels as _;
use tessera_linear as _;

use tessera_graph::DimName::Rows;
use tessera_interp::run;

mod common;
use common::{Finish, finished, linear, noise};
use tessera_interp::Tensor;
use tessera_lower::Pins;
use tessera_lower::form::named;
use tessera_lower::{Cache, Device, Settings, lower};
use tessera_run::open;
use tessera_run_device::testing::{emulations as runs, host, lockstep};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::Act;

/// Rows picking single weights read them back exactly.
#[test]
fn lanes_read_back() {
    let mut draws = Noise(23);
    // Widths that lanes do not divide, and one they do.
    for (k, n) in [(52usize, 7usize), (4, 3), (1024, 96)] {
        let g = linear(k as u64, n as u64);
        let w = noise(vec![n, k], &mut draws);
        let forms = common::forms(k).into_iter();
        for ((m, settings), form) in [1usize, 5]
            .into_iter()
            .cycle()
            .zip(runs().iter().cycle())
            .zip(forms)
        {
            let ws = form.roundtrip(w.floats().unwrap());
            let device = Device::guess(settings)
                .favoring("lanes")
                .pinned(Pins::all(form));
            let plan = lower(&g, 0, &[(Rows, m as u64)], &device).unwrap();
            let mut runner = open(plan, settings).unwrap();
            runner
                .load(0, Tensor::f32(vec![n, k], ws.clone()).view())
                .unwrap();
            let pick = |r: usize| 13 * r % k;
            let basis = Vec::from_iter((0..m * k).map(|i| f32::from(i % k == pick(i / k))));
            let x = Tensor::f32(vec![m, k], basis);
            let picked = runner.run(&[x.view()]).unwrap();
            let label = format!("{m}x{k}->{n} as {} on {}", form.name(), runner.device());
            for (r, out) in picked[0].floats().unwrap().chunks(n).enumerate() {
                let want: Vec<f32> = (0..n).map(|c| ws[c * k + pick(r)]).collect();
                assert_eq!(out, &want[..], "{label}: row {r}");
            }
        }
    }
}

/// `thin` and `lanes` past their row limit, at 64 lanes.
#[test]
fn split_matches_cpu() {
    let mut draws = Noise(29);
    let residual: Finish = |x, product| x.add(&product);
    let gate: Finish = |x, product| product.act(Act::Silu).mul(x);
    // Several chunks, the last one short.
    let (k, n, m) = (64usize, 64usize, 70usize);
    // Three columns leave a short set at `n`.
    let cases = [
        (residual, "f32", "thin", ""),
        (gate, "bf16", "thin", ""),
        (gate, "f32", "lanes", ""),
        (residual, "bf16", "lanes", "lanes:cols=3"),
    ];
    for (finish, form, rule, knob) in cases {
        let form = named(form).unwrap();
        let g = finished(k as u64, n as u64, finish);
        let w = noise(vec![n, k], &mut draws);
        let rounded = form.roundtrip(w.floats().unwrap());
        let weights = [Tensor::f32(w.shape.clone(), rounded)];
        let x = noise(vec![m, k], &mut draws);
        let want = run(&g, &weights, 0, std::slice::from_ref(&x)).unwrap();
        for settings in runs() {
            let settings = Settings {
                host_lanes: 64,
                ..settings
            };
            let mut device = Device::guess(&settings)
                .favoring(rule)
                .pinned(Pins::all(form));
            device.knobs.parse(&format!("{rule}:split=1")).unwrap();
            if !knob.is_empty() {
                device.knobs.parse(knob).unwrap();
            }
            let plan = lower(&g, 0, &[(Rows, m as u64)], &device).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            let split: &'static str = format!("{rule}_split").leak();
            assert_eq!(names, [form.suffixed(split)]);
            // A GPU plan has the GPU's lanes, not the host's.
            let on_host = settings.backend == host().backend;
            let opens = [open, lockstep];
            for open in &opens[..1 + usize::from(on_host)] {
                let mut runner = open(plan.clone(), &settings).unwrap();
                runner.load(0, weights[0].view()).unwrap();
                let got = runner.run(&[x.view()]).unwrap().remove(0);
                let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                let label = format!("{rule} as {} on {}", form.name(), runner.device());
                assert!(off <= 1e-3, "{label}: off by {off:e}");
            }
        }
    }
}

use tessera_graph::{DType, Dim, DimExpr, DimName, EntryKind, Graph, Node, NodeId, Op, PathSeg};
use tessera_graph::{Placement, Port, Role, Select, TensorType};

fn bal_node(g: &Graph, experts: u32, extra: u32) -> Node {
    let mut ty = g.nodes[0].ty.clone();
    ty.placement = Placement::Routed;
    let op = Op::Select(Select::Balance {
        experts,
        extra,
        tp: 0,
    });
    Node {
        op,
        args: vec![NodeId(0)],
        ty,
        numerics: None,
    }
}

fn bal_graph(e: u64, ex: u32) -> (Graph, Graph) {
    use DimName::{Experts, Hidden, TopK};
    use tessera_testkit::graphs::{floats, ids};
    let mut ds = vec![Dim::bounded(Rows, 80), Dim::fixed(Experts, e)];
    ds.extend([Dim::fixed(TopK, 4), Dim::fixed(Hidden, 4)]);
    let m = tessera_trace::Model::new(ds);
    let ps = [ids([Rows, TopK]), floats([Rows, TopK])];
    let [ix, w] = m.entry(EntryKind::Forward, ps);
    let wt = TensorType::new([Experts, Hidden], DType::F32);
    let t = m.weight(&[PathSeg::Index(0)], wt);
    let orig = m.finish([(Role::Logits, &t.gather(&ix).mix(1, &w))]);
    let (mut g, ov) = (orig.clone(), Placement::Overlap { extra: ex });
    (g.weights[0].ty.placement, g.nodes[2].ty.placement) = (ov, ov);
    g.nodes.insert(3, bal_node(&orig, e as u32, ex));
    (g.nodes[4].args[1], g.nodes[4].ty.placement) = (NodeId(3), Placement::Routed);
    (g.nodes[5].args[0], g.nodes[5].ty.placement) = (NodeId(4), Placement::Partial);
    g.entries[0].outputs[0].node = NodeId(5);
    let mut id_out = g.entries[0].outputs[0].clone();
    id_out.node = NodeId(3);
    g.entries[0].outputs.push(id_out);
    (orig, g)
}

/// Overlapping-EP balance kernels match CPU on ragged windows.
#[test]
fn balance_matches_cpu() {
    let u32_at = |b: &[u8], i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
    for (experts, ranks, extra) in [(16u64, 4u32, 2u32), (20, 6, 1)] {
        let ((orig, g), e) = (bal_graph(experts, extra), experts as usize);
        let tv = (0..e * 4).map(|i| (i + 1) as f32 * 0.05).collect();
        let tbl = Tensor::f32(vec![e, 4], tv);
        let p = tessera_graph::Parts::even(ranks as usize);
        let ws: Vec<_> = (0..ranks as usize)
            .map(|r| p.overlap_part(e, extra, r).unwrap())
            .collect();
        let mut cpu_ids: Vec<(usize, Vec<Vec<u8>>)> = Vec::new();
        for s in runs() {
            for rows in [3usize, 80] {
                let iv = (0..rows * 4)
                    .map(|i| match i {
                        5 => e as u32,
                        _ if rows == 80 && i % 5 < 3 => ((i % 3) + 2) as u32,
                        _ => ((i * 3) % e) as u32,
                    })
                    .collect();
                let wv = (0..rows * 4).map(|i| 0.25 + (i % 4) as f32 * 0.1).collect();
                let ins = [
                    Tensor::u32(vec![rows, 4], iv),
                    Tensor::f32(vec![rows, 4], wv),
                ];
                let want = run(&orig, std::slice::from_ref(&tbl), 0, &ins)
                    .unwrap()
                    .remove(0);
                for rule in ["balance_ids", "balance_ids_wide"] {
                    let (mut sum, mut rids) = (vec![0.0f32; rows * 4], Vec::new());
                    for rk in 0..ranks {
                        let mut dev = Device::guess(&s).ranked((0..ranks).collect()).as_rank(rk);
                        if rule == "balance_ids_wide" {
                            dev = dev.favoring(rule);
                        }
                        let pl = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
                        assert!(pl.steps.iter().any(|st| st.rule == rule));
                        let f = [open, lockstep][usize::from(s.gpu().is_none() && rk == 0)];
                        let mut rr = f(pl, &s).unwrap();
                        rr.load(0, tbl.view()).unwrap();
                        let outs = rr.run(&[ins[0].view(), ins[1].view()]).unwrap();
                        rids.push(outs[1].bytes().to_vec());
                        for (a, b) in sum.iter_mut().zip(outs[0].floats().unwrap()) {
                            *a += b;
                        }
                    }
                    for pos in 0..rows * 4 {
                        let (oe, mut n) = (u32_at(ins[0].bytes(), pos), 0usize);
                        for (r, bs) in rids.iter().enumerate() {
                            let ge = u32_at(bs, pos);
                            if ge != u32::MAX {
                                let rng = ws[r].0..ws[r].0 + ws[r].1;
                                assert!(ge == oe && rng.contains(&(ge as usize)));
                                n += 1;
                            }
                        }
                        assert_eq!(n, usize::from((oe as usize) < e));
                    }
                    if let Some((_, w)) = cpu_ids.iter().find(|(r, _)| *r == rows) {
                        assert_eq!(&rids, w);
                    } else {
                        cpu_ids.push((rows, rids));
                    }
                    assert!(max_abs_diff(&sum, want.floats().unwrap()) < 1e-4);
                }
            }
        }
    }
}

/// Multi-axis dynamic plans, overflow clamping, and 33-axis chunked wide balance.
#[test]
fn balance_dynamic_wide() {
    use DimName::{Context, Heads, Seqs, TopK};
    let (s, mut cache) = (host(), Cache::default());
    let mk_dev = |st: &Settings, lim: Option<usize>| {
        let mut d = Device::guess(st).ranked((0..4).collect()).as_rank(0);
        if let Some(b) = lim {
            d.platform.limits.group_bytes = b;
            d.platform.limits.dynamic_group_bytes = 0;
        }
        d
    };
    let mk_only = |bs: &[(DimName, u64)]| {
        let mut ds: Vec<_> = bs.iter().map(|&(n, m)| Dim::bounded(n, m)).collect();
        ds.push(Dim::fixed(TopK, 4));
        let mut ax: Vec<_> = bs.iter().map(|&(n, _)| DimExpr::Dim(n)).collect();
        ax.push(DimExpr::Dim(TopK));
        let m = tessera_trace::Model::new(ds);
        let p = Port {
            ty: TensorType::new(ax, DType::U32),
            role: Role::Tokens,
        };
        let [ids] = m.entry(EntryKind::Forward, [p]);
        let mut g = m.finish([(Role::Logits, &ids)]);
        g.nodes.push(bal_node(&g, 16, 1));
        g.entries[0].outputs[0].node = NodeId(1);
        g
    };
    let run_b = |r: &mut dyn tessera_run::Run, sl, bs: &[(DimName, u32)], f: &Tensor| {
        for &(ax, v) in bs {
            r.bind(ax, v);
        }
        r.feed(&[f.view()]).unwrap();
        r.submit(0..r.plan().steps.len()).unwrap();
        r.read(sl).unwrap().bytes().to_vec()
    };
    let ax4 = [Rows, Seqs, Context, Heads];
    let b4 = [(Rows, 2), (Seqs, 2), (Context, 2), (Heads, 2)];
    let (g4, iv4) = (mk_only(&b4), (0..64).map(|i| (i % 16) as u32).collect());
    let f4 = Tensor::u32(vec![2, 2, 2, 2, 4], iv4);
    let p4 = lower(&g4, 0, &b4, &mk_dev(&s, None)).unwrap();
    let w4 = open(p4, &s).unwrap().run(&[f4.view()]).unwrap().remove(0);
    for (lim, rule) in [(None, "balance_ids"), (Some(64), "balance_ids_wide")] {
        let (pl, _) = cache.upto(&g4, 0, &b4, &ax4, &mk_dev(&s, lim)).unwrap();
        assert!(pl.steps.iter().any(|st| st.rule == rule));
        let (mut r, sl) = (open(pl.clone(), &s).unwrap(), pl.outputs[0].slot);
        for (vs, live) in [([1u32, 1, 1, 1], 4), ([100_000, 100_000, 100_000, 2], 64)] {
            let bs: Vec<_> = ax4.into_iter().zip(vs).collect();
            let raw = run_b(&mut *r, sl, &bs, &f4);
            let ok = raw[live * 4..].iter().all(|&x| x == 0xFF);
            assert!(ok && (live != 64 || raw == w4.bytes()));
        }
    }
    let ns: Vec<_> = (0..33)
        .map(|i| DimName::named(format!("ax{i}").leak()))
        .collect();
    let b33: Vec<_> = ns
        .iter()
        .enumerate()
        .map(|(i, &n)| (n, 1 + u64::from(i == 20)))
        .collect();
    let (g33, mut sh) = (mk_only(&b33), vec![1usize; 34]);
    (sh[20], sh[33]) = (2, 4);
    let f33 = Tensor::u32(sh, vec![0, 1, 2, 3, 4, 5, 0, 1]);
    let fb: Vec<_> = b33.iter().map(|&(n, m)| (n, m as u32)).collect();
    for s2 in runs() {
        let dev = mk_dev(&s2, None);
        let p33 = lower(&g33, 0, &b33, &dev).unwrap();
        let mut r0 = open(p33, &s2).unwrap();
        let w = r0.run(&[f33.view()]).unwrap().remove(0);
        let (pl, _) = cache.upto(&g33, 0, &b33, &ns, &dev).unwrap();
        assert!(pl.steps.iter().any(|st| st.rule == "balance_ids_wide"));
        let (mut r, sl) = (open(pl.clone(), &s2).unwrap(), pl.outputs[0].slot);
        assert_eq!(run_b(&mut *r, sl, &fb, &f33), w.bytes());
        let h = run_b(&mut *r, sl, &[(ns[20], 1)], &f33);
        let z = run_b(&mut *r, sl, &[(ns[32], 0)], &f33);
        assert!(h[16..].iter().all(|&x| x == 0xFF) && z.iter().all(|&x| x == 0xFF));
    }
}

/// 2D GridBal lowers `balance_ids` with identical TP-pair masks.
#[test]
fn grid_bal_lanes() {
    use DimName::{Experts, Hidden, TopK};
    use tessera_graph::{EpPart, Parts};
    use tessera_testkit::graphs::{floats, ids};
    let (e, extra, tp, ranks) = (512u64, 64u32, 2u32, 4u32);
    let m = tessera_trace::Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Experts, e),
        Dim::fixed(TopK, 8),
        Dim::fixed(Hidden, 4),
    ]);
    let [ix, w] = m.entry(
        EntryKind::Forward,
        [ids([Rows, TopK]), floats([Rows, TopK])],
    );
    let t = m.weight(
        &[PathSeg::Index(0)],
        TensorType::new([Experts, Hidden], DType::F32),
    );
    let mut g = m.finish([(Role::Logits, &t.gather(&ix).mix(1, &w))]);
    let ov = Placement::GroupEp {
        tp,
        kind: EpPart::Overlap { extra },
    };
    (g.weights[0].ty.placement, g.nodes[2].ty.placement) = (ov, ov);
    let mut bty = g.nodes[0].ty.clone();
    bty.placement = Placement::GroupEp {
        tp,
        kind: EpPart::Routed,
    };
    let bal = Node {
        op: Op::Select(Select::Balance {
            experts: e as u32,
            extra,
            tp,
        }),
        args: vec![NodeId(0)],
        ty: bty,
        numerics: None,
    };
    g.nodes.insert(3, bal);
    (g.nodes[4].args[1], g.nodes[4].ty.placement) = (
        NodeId(3),
        Placement::GroupEp {
            tp,
            kind: EpPart::Routed,
        },
    );
    (g.nodes[5].args[0], g.nodes[5].ty.placement) = (NodeId(4), Placement::Partial);
    g.entries[0].outputs[0].node = NodeId(3);
    let s = host();
    let iv: Vec<u32> = (0..24).map(|i| (180 + i * 2) as u32).collect();
    let ins = [
        Tensor::u32(vec![3, 8], iv),
        Tensor::f32(vec![3, 8], vec![0.125; 24]),
    ];
    let tbl = Tensor::f32(vec![e as usize, 4], vec![1.0; e as usize * 4]);
    let mut rids = Vec::new();
    for rk in 0..ranks {
        let dev = Device::guess(&s).ranked((0..ranks).collect()).as_rank(rk);
        let pl = lower(&g, 0, &[(Rows, 3)], &dev).unwrap();
        assert!(pl.steps.iter().any(|st| st.rule == "balance_ids"));
        let mut rr = open(pl, &s).unwrap();
        rr.load(0, tbl.view()).unwrap();
        rids.push(
            rr.run(&[ins[0].view(), ins[1].view()]).unwrap()[0]
                .bytes()
                .to_vec(),
        );
    }
    assert_eq!(rids[0], rids[1]);
    assert_eq!(rids[2], rids[3]);
    assert_eq!(Parts::even(4).group_overlap(512, 2, 64, 0), Some((0, 320)));
    assert_eq!(
        Parts::even(4).group_overlap(512, 2, 64, 2),
        Some((192, 320))
    );
}
