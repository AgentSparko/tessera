//! Plain-MoE, preset, and release-config lowering tests.

use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{
    DType, Graph, MoeShard, NodeId, Op, Parts, PathSeg, Placement, Row, Stage, own_rows,
    shard_mode, trim, verify,
};
use tessera_interp::{Tensor, run, run_ranks};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Cluster, Compute, Device, Limits, Pins, Platform, ZoneKind, lower};
use tessera_models::kimi_k31::{Config, Mixing, Moe, RotatedMoe, program, stepper};
use tessera_rules as _;
use tessera_run_device::testing::host;
use tessera_testkit::{Noise, weights_with};

fn cuda_sm120() -> Device {
    let mut cuda = Platform::host(Limits::assumed());
    (cuda.limits.group_bytes, cuda.limits.dynamic_group_bytes) = (48 * 1024, 99 * 1024);
    (cuda.backend, cuda.arch) = ("cuda".into(), "sm_120".into());
    Device::default().on(cuda).with_compute(Compute::Bf16)
}

fn used_all_reduce(gr: &Graph) -> usize {
    let ar = Op::Row(Row(vec![Stage::AllReduce]));
    let used = |i| gr.nodes.iter().any(|n| n.args.contains(&NodeId(i as u32)));
    (0..gr.nodes.len())
        .filter(|&i| gr.nodes[i].op == ar && used(i))
        .count()
}

fn up_placements(gr: &Graph) -> Vec<Placement> {
    let up = PathSeg::Field("up_proj".into());
    gr.weights
        .iter()
        .filter_map(|w| (w.path.last() == Some(&up)).then_some(w.ty.placement))
        .collect()
}

#[test]
fn plain_moe() {
    let small = Config::kimi_k31_small();
    assert!(small.nope + small.rope > small.stack.head_dim);
    assert!(tessera_models::preset::named("kimi_k31").is_ok());
    let g = program::<Moe>(&small);
    let ws = weights_with(&g, &mut Noise(0x4B31), |_| (0.0, 0.08));
    let u = |v| Tensor::u32(vec![1, 4], v);
    let inp = [u(vec![3, 17, 5, 42]), u(vec![0, 1, 2, 3])];
    let out = run(&g, &ws, 0, &inp).unwrap();
    let fr = out[0].floats().unwrap();
    assert!(fr.iter().all(|v| v.is_finite()));
    let c = Config::kimi_k31(1, 4096);
    assert_eq!((c.layers.len(), c.layers[92]), (93, Mixing::Mla));
    assert_eq!(c.layers.iter().filter(|&&k| k == Mixing::Kda).count(), 69);
    let w = [(Seqs, 1), (Context, 8)];
    let d = [(Seqs, 1), (Rows, 1), (Context, 8)];
    for dev in [Device::guess(&host()), cuda_sm120()] {
        for g in [program::<Moe>(&c), program::<RotatedMoe>(&c)] {
            lower(&g, 0, &w, &dev).unwrap();
        }
        for g in [stepper::<Moe>(&c), stepper::<RotatedMoe>(&c)] {
            lower(&g, 0, &d, &dev).unwrap();
        }
    }
    let p6 = Parts::even(6);
    let sh = shard_mode(&g, &p6, &|_, _, _, _| true, MoeShard::Ep).unwrap();
    let sh = sh.graph.wired(DType::F32);
    verify(&sh).unwrap();
    assert_eq!(used_all_reduce(&sh), 7);
    let split = |groups| Placement::Split { axis: 1, groups };
    assert_eq!(up_placements(&sh), vec![split(128); 3]);
    let o6 = run_ranks(&sh, &ws, 0, &inp, 6).unwrap();
    let f6 = o6[0].floats().unwrap();
    assert!(f6.iter().zip(fr).all(|(a, b)| (a - b).abs() < 1e-4));
}

fn release_ep_rows(rows: u64) {
    let c = Config::kimi_k31(1, 4096);
    let p6 = Parts::even(6);
    let step = stepper::<Moe>(&c);
    let ks = "*embed* *head* *router* *norm* *bias* *a_log* *conv* *res.proj*";
    let mx = named("mxfp8").unwrap();
    let pins = ks
        .split_whitespace()
        .fold(Pins::all(mx), |p, k| p.pin(k, BF16_FORM));
    let rel = shard_mode(&step, &p6, &pins.shares(&step), MoeShard::Ep).unwrap();
    let rel = rel.graph.wired(DType::Fp8);
    if rows == 1 {
        verify(&rel).unwrap();
        let split = |groups| Placement::Split { axis: 1, groups };
        assert_eq!(
            (used_all_reduce(&rel), up_placements(&rel)),
            (278, vec![split(112); 92])
        );
        let exp = Some(vec![576, 608, 608, 576, 608, 608]);
        assert_eq!(p6.split_counts(3584, 112), exp);
        own_rows(&trim(&rel, 0).unwrap()).unwrap();
    }
    let d6 = cuda_sm120()
        .pinned(pins)
        .zoned(Cluster::mesh(6, ZoneKind::Gpu))
        .ranked((0..6).collect());
    let ds = [(Seqs, 1), (Rows, rows), (Context, 32)];
    // Ranks 0 and 5 cover both split widths.
    for r in [0, 5] {
        let p = lower(&rel, 0, &ds, &d6.clone().as_rank(r)).unwrap();
        let n = |k| p.steps.iter().filter(|s| s.kernel.name() == k).count();
        let (a, b) = (usize::from(rows <= 8), usize::from(rows == 1));
        let kar = if rows <= 8 {
            "kimi_attn_res_split_norm_cuda"
        } else {
            "kimi_attn_res_norm_cuda"
        };
        let ks = [
            "shared_situ_cuda_mxfp8",
            "shared_down_add_cuda_mxfp8",
            "cuda_kda_bfa",
            "cuda_kda_decay",
            kar,
            "join",
        ];
        assert_eq!(ks.map(n), [a * 93, b * 92, a * 69, 69, 186, 147]);
    }
}

#[test]
fn release_ep_m1() {
    release_ep_rows(1);
}

#[test]
fn release_ep_m8() {
    release_ep_rows(8);
}

#[test]
fn release_ep_m32() {
    release_ep_rows(32);
}

/// Wide `attn_res` picks 16x2/16x4 defines and clears sm_100 n3 bounds.
#[test]
fn attn_res_wide() {
    use tessera_lower::{Site, Source, form::F32_FORM};
    use tessera_testkit::graphs::{AttnRes, attn_res};
    let p = Pins::default().pin("q", BF16_FORM);
    let p = p.site(Site::Router, F32_FORM);
    for (arch, width, queries, knob, (w, t, n3)) in [
        ("sm_100", 2304, 3, "", (9, 2, 3)),
        ("sm_100", 3072, 3, "", (16, 2, 0)),
        ("sm_100", 7168, 1, "", (16, 4, 0)),
        ("sm_100", 12288, 1, "", (16, 2, 0)),
        ("sm_121", 7168, 1, "attn_res:warps=9", (9, 2, 3)),
        ("sm_121", 7168, 1, "attn_res:reg_cache=8", (9, 2, 3)),
        ("sm_121", 7168, 1, "attn_res:min_groups=4", (9, 2, 3)),
        ("sm_100", 7168, 3, "attn_res:min_groups_n3=3", (9, 2, 3)),
        ("sm_121", 7168, 1, "attn_res:wide_warps=14", (14, 4, 0)),
    ] {
        let plat = Platform::preset("cuda", arch).unwrap();
        let mut dev = Device::default().on(plat).pinned(p.clone());
        let _ = (!knob.is_empty()).then(|| dev.knobs.parse(knob).unwrap());
        let g = attn_res(&AttnRes {
            prev: 4,
            width,
            queries,
            rms_last: true,
            max_rows: 16,
        });
        let steps = lower(&g, 0, &[(Rows, 1)], &dev).unwrap().steps;
        let s = steps.iter().find(|s| s.rule == "attn_res_cuda").unwrap();
        let src = match s.kernel.source() {
            Source::Fixed { text, .. } => format!("{text:?}"),
            _ => String::new(),
        };
        let ok = |k, v| src.contains(&format!("#define AR_{k} {v}\\n"));
        assert!(ok("WARPS", w) && ok("TRIPS", t) && ok("MIN_GROUPS_N3", n3));
    }
}
