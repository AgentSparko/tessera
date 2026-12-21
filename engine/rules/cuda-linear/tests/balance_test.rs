//! CUDA tier selection and parity checks for `cuda_balance_ids`.

use tessera_cuda_linear as _;
use tessera_gpukit::platform::Platform;
use tessera_graph::{Dim, DimName, EntryKind, Graph, Node, NodeId, Op, Placement, Role, Select};
use tessera_interp::Tensor;
use tessera_linear as _;
use tessera_lower::{Device, lower};
use tessera_rule_cases::testing::cuda::cuda_runner;
use tessera_run::open;
use tessera_testkit::Noise;

fn bal_graph(experts: u64, k: u64, extra: u32, max_rows: u64) -> Graph {
    use DimName::{Rows, TopK};
    use tessera_testkit::graphs::ids;
    let m = tessera_trace::Model::new(vec![Dim::bounded(Rows, max_rows), Dim::fixed(TopK, k)]);
    let [ix] = m.entry(EntryKind::Forward, [ids([Rows, TopK])]);
    let mut g = m.finish([(Role::Logits, &ix)]);
    let mut ty = g.nodes[0].ty.clone();
    ty.placement = Placement::Routed;
    g.nodes.push(Node {
        op: Op::Select(Select::Balance {
            experts: experts as u32,
            extra,
            tp: 1,
        }),
        args: vec![NodeId(0)],
        ty,
        numerics: None,
    });
    g.entries[0].outputs[0].node = NodeId(1);
    g
}

#[test]
fn balance_picks_cuda_tiers() {
    let g = bal_graph(896, 16, 8, 512);
    let dev = Device::default()
        .on(Platform::preset("cuda", "sm_121").unwrap())
        .ranked(vec![0, 1, 2, 3])
        .as_rank(1);
    for (rows, want) in [
        (7u64, "cuda_balance_warp"),
        (48, "cuda_balance_bits"),
        (512, "cuda_balance_hist"),
    ] {
        let p = lower(&g, 0, &[(DimName::Rows, rows)], &dev).unwrap();
        assert!(p.steps.iter().any(|s| s.rule == "cuda_balance_ids"));
        assert!(p.steps.iter().any(|s| s.kernel.name() == want));
    }
}

#[test]
fn balance_cuda_matches_baseline() {
    let Some((set, plat)) = cuda_runner() else {
        return;
    };
    let mut rng = Noise(0x7e55_0b01);
    for &(experts, k, extra, ranks, rows) in &[
        (896usize, 16usize, 8u32, 4u32, 7usize),
        (896, 16, 56, 4, 48),
        (896, 16, 56, 4, 128),
        (1152, 8, 16, 4, 7),
    ] {
        let g = bal_graph(experts as u64, k as u64, extra, rows.max(128) as u64);
        let iv: Vec<u32> = (0..rows * k)
            .map(|i| {
                if i % 29 == 3 {
                    experts as u32
                } else {
                    ((rng.draw().abs() * 1e5) as usize % experts) as u32
                }
            })
            .collect();
        let x = Tensor::u32(vec![rows, k], iv);
        for rank in 0..ranks {
            let base = Device::default()
                .on(plat.clone())
                .ranked((0..ranks).collect())
                .as_rank(rank);
            let pa = lower(
                &g,
                0,
                &[(DimName::Rows, rows as u64)],
                &base.clone().favoring("balance_ids"),
            )
            .unwrap();
            let pb = lower(&g, 0, &[(DimName::Rows, rows as u64)], &base).unwrap();
            assert!(pb.steps.iter().any(|s| s.rule == "cuda_balance_ids"));
            let oa = open(pa, &set).unwrap().run(&[x.view()]).unwrap()[0]
                .bytes()
                .to_vec();
            let ob = open(pb, &set).unwrap().run(&[x.view()]).unwrap()[0]
                .bytes()
                .to_vec();
            assert_eq!(oa, ob, "e={experts} ex={extra} r={rows} rank={rank}");
        }
    }
}
