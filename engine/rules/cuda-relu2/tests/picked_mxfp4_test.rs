//! Lowering, CUDA parity, EP OOB, and microbench tests for `cuda_picked_mxfp4`.

use tessera_cuda_relu2 as _;
use tessera_device_linear as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, NodeId, Op, Output, Role};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Compute, Device, Pins, Platform, Shape, lower};
use tessera_rule_cases::testing::cuda::{
    cuda_settings, cuda_sized, ref_out, step_entry, step_text,
};
use tessera_rule_cases::testing::picked::{
    PickSpec, act_in, picked_graph, picked_reference, picked_relu2_moe, run_cuda_picked,
};
use tessera_rule_cases::testing::{close, mx4::io_pins, rounded, run_floats, to_f32};
use tessera_run::{Run, open};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

const WIDE: &str = "cuda_picked_mxfp4_dec_wide";
const NAR4: &str = "cuda_picked_mxfp4_dec_nar4";
const NAR8: &str = "cuda_picked_mxfp4_dec_nar8";
const GROUP: &str = "cuda_picked_mxfp4_group";
const GRP4: &str = "cuda_picked_mxfp4_grp4";
const GRP4_K768: &str = "cuda_picked_mxfp4_grp4_k768";

/// MXFP4 weights with BF16 or F32 activations.
fn mx4_pins(bf16: bool) -> Pins {
    io_pins(named("mxfp4").expect("mxfp4 form"), bf16)
}

fn mxfp4_dev(plat: &Platform, bf16: bool, compute: Compute) -> Device {
    Device::default()
        .on(plat.clone())
        .pinned(mx4_pins(bf16))
        .with_compute(compute)
}

#[test]
fn picked_mxfp4_lowers() {
    let plats = [
        cuda_sized("sm_121a", "NVIDIA GB10", 48, 273e9, None),
        cuda_sized("sm_120a", "NVIDIA RTX 5090", 170, 1792e9, None),
        cuda_sized("sm_75", "NVIDIA T4", 40, 300e9, None),
    ];
    for plat in &plats {
        for compute in [Compute::Bf16, Compute::Exact] {
            for bf16 in [false, true] {
                let dev = mxfp4_dev(plat, bf16, compute);
                // C=1 Ergo decode: wide direct kernel.
                for (n, k, rep) in [(4096u64, 8192u64, true), (8192, 4096, false)] {
                    let m = u8::from(bf16) | if rep { 0 } else { 8 };
                    let g = picked_graph(PickSpec::new(256, 8, n, k).fl(m), None);
                    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lowers");
                    assert_eq!(plan.steps.len(), 1);
                    assert_eq!(plan.steps[0].rule, "cuda_picked_mxfp4");
                    assert_eq!(step_entry(&plan.steps[0]), WIDE);
                    assert_eq!(
                        plan.steps[0].kernel.shape(),
                        Some(Shape::grid(((n as usize).div_ceil(4), 8), 128))
                    );
                }
                // Narrow-N direct decode: nar4 and nar8.
                for (k, want_entry, want_threads) in [(2048u64, NAR4, 128usize), (4096, NAR8, 256)]
                {
                    let g = picked_graph(PickSpec::new(64, 8, 128, k).fl(u8::from(bf16)), None);
                    let plan = lower(&g, 0, &[(Rows, 1)], &dev).expect("lowers");
                    assert_eq!(plan.steps.len(), 1);
                    assert_eq!(step_entry(&plan.steps[0]), want_entry);
                    assert_eq!(
                        plan.steps[0].kernel.shape(),
                        Some(Shape::grid((128, 8), want_threads))
                    );
                }
                // Batched / prefill: grouped kernel.
                for (tok, n, k, rep) in [
                    (16u64, 4096u64, 8192u64, true),
                    (64, 4096, 8192, true),
                    (64, 8192, 4096, false),
                ] {
                    let m = u8::from(bf16) | if rep { 0 } else { 8 };
                    let g = picked_graph(PickSpec::new(256, 8, n, k).fl(m), None);
                    let plan = lower(&g, 0, &[(Rows, tok)], &dev).expect("lowers");
                    assert_eq!(plan.steps.len(), 2);
                    assert_eq!(step_entry(&plan.steps[0]), GROUP);
                    assert_eq!(step_entry(&plan.steps[1]), GRP4);
                }
            }
        }
    }
    // Knobs control group_min_rows, narrow_max_n, and clamped min_blocks.
    let plat = cuda_sized("sm_121a", "NVIDIA GB10", 48, 273e9, None);
    let dev_sfx = |sfx: &str| {
        let mut d = mxfp4_dev(&plat, true, Compute::Bf16);
        let tail = if sfx.is_empty() {
            String::new()
        } else {
            format!(",{sfx}")
        };
        for k in ["group_min_rows=32", "narrow_max_n=0", "min_blocks=6"] {
            d.knobs
                .parse(&format!("cuda_picked_mxfp4:{k}{tail}"))
                .unwrap();
        }
        d
    };
    let mut dev = dev_sfx("");
    assert!(dev.knobs.parse("cuda_picked_mxfp4:min_blocks=9").is_err());
    let small_spec = PickSpec::new(64, 8, 128, 4096).fl(1);
    let g_small = picked_graph(small_spec, None);
    let p = lower(&g_small, 0, &[(Rows, 2)], &dev).expect("lowers");
    assert_eq!(step_entry(&p.steps[0]), WIDE);
    assert!(step_text(&p.steps[0]).contains("#define MX4_WIDE_BLK 6"));
    let pg = lower(&g_small, 0, &[(Rows, 4)], &dev).expect("lowers");
    assert_eq!(step_entry(&pg.steps[1]), GRP4);
    assert!(step_text(&pg.steps[1]).contains("#define MX4_GRP_BLK 4"));
    dev.knobs
        .parse("cuda_picked_mxfp4:narrow_max_n=256")
        .unwrap();
    let pn = lower(&g_small, 0, &[(Rows, 1)], &dev).expect("lowers");
    assert_eq!(step_entry(&pn.steps[0]), NAR8);
    assert!(step_text(&pn.steps[0]).contains("#define MX4_NAR8_BLK 3"));
    // Plan Rows=2 matches `rows=2..2` despite `site.m=16`, and respects `chip=`.
    let base_dev = mxfp4_dev(&plat, true, Compute::Bf16);
    let base_grp = lower(&g_small, 0, &[(Rows, 2)], &base_dev).unwrap().steps[1]
        .kernel
        .load_key();
    let scoped = dev_sfx("rows=2..2,chip=sm_121a");
    let mut g_fixed = picked_graph(small_spec, Some(2));
    for (gc, dims) in [(&g_small, &[(Rows, 2)][..]), (&g_fixed, &[][..])] {
        let p = lower(gc, 0, dims, &scoped).expect("scoped");
        assert_eq!(step_entry(&p.steps[0]), WIDE);
        assert!(step_text(&p.steps[0]).contains("#define MX4_WIDE_BLK 6"));
    }
    g_fixed.dims.push(Dim::bounded(Rows, 64));
    let div_dev = dev_sfx("rows=9..9,chip=sm_121a");
    let p_div = lower(&g_fixed, 0, &[(Rows, 9)], &div_dev).unwrap();
    assert_eq!(step_entry(&p_div.steps[0]), WIDE);
    assert!(step_text(&p_div.steps[0]).contains("#define MX4_WIDE_BLK 6"));
    let p_div_miss = lower(&g_fixed, 0, &[(Rows, 9)], &scoped).unwrap();
    assert_eq!(step_entry(&p_div_miss.steps[1]), GRP4);
    assert_eq!(p_div_miss.steps[1].kernel.load_key(), base_grp);
    for sfx in ["rows=16..16", "chip=sm_89"] {
        let pm = lower(&g_small, 0, &[(Rows, 2)], &dev_sfx(sfx)).unwrap();
        assert_eq!(step_entry(&pm.steps[1]), GRP4);
        assert_eq!(pm.steps[1].kernel.load_key(), base_grp);
    }
    // sm_121 defaults: evict=2 and bf16 narrow up to N=1024.
    let gb10 = cuda_sized("sm_121", "NVIDIA GB10", 48, 273e9, None);
    for (bf16, want) in [(true, NAR8), (false, WIDE)] {
        let g512 = picked_graph(PickSpec::new(16, 8, 512, 4096).fl(u8::from(bf16)), None);
        let d512 = mxfp4_dev(&gb10, bf16, Compute::Bf16);
        let p512 = lower(&g512, 0, &[(Rows, 1)], &d512).unwrap();
        assert_eq!(step_entry(&p512.steps[0]), want);
        assert!(step_text(&p512.steps[0]).contains("#define MX4_EVICT 2"));
    }
    let mut ov = mxfp4_dev(&gb10, true, Compute::Bf16);
    ov.knobs.parse("cuda_picked_mxfp4:narrow_max_n=0").unwrap();
    let g512 = picked_graph(PickSpec::new(16, 8, 512, 4096).fl(1), None);
    let pov = lower(&g512, 0, &[(Rows, 1)], &ov).unwrap();
    assert_eq!(step_entry(&pov.steps[0]), WIDE);
}

#[test]
fn picked_mxfp4_ergo_moe() {
    let plat = cuda_sized("sm_121a", "NVIDIA GB10", 48, 273e9, None);
    for bf16 in [false, true] {
        for ep in [false, true] {
            let g = picked_relu2_moe(256, 8, 8192, 4096, bf16, ep);
            let mut dev = mxfp4_dev(&plat, bf16, Compute::Exact);
            if ep {
                dev = dev.ranked(vec![0; 8]).as_rank(2);
            }
            // C=1 decode: fused up + plain down.
            let p1 = lower(&g, 0, &[(Rows, 1)], &dev).expect("lowers");
            let e1: Vec<_> = p1.steps.iter().map(step_entry).collect();
            assert_eq!(e1, [WIDE, WIDE], "bf16={bf16} ep={ep}");
            // C=16 and C=64: shared grouper emitted once.
            for tok in [16u64, 64] {
                let p = lower(&g, 0, &[(Rows, tok)], &dev).expect("lowers");
                let e: Vec<_> = p.steps.iter().map(step_entry).collect();
                assert_eq!(e, [GROUP, GRP4, GRP4], "bf16={bf16} ep={ep} tok={tok}");
            }
        }
    }
}

#[test]
fn picked_mxfp4_declines() {
    let gb10 = cuda_sized("sm_121a", "NVIDIA GB10", 48, 273e9, None);
    let g = picked_graph(PickSpec::new(16, 4, 128, 256), None);
    // Non-MXFP4 form declines cuda_picked_mxfp4.
    let mx8 = named("mxfp8").expect("mxfp8");
    let dev_mx8 = Device::default()
        .on(gb10.clone())
        .pinned(Pins::default().pin("w", mx8));
    let p_mx8 = lower(&g, 0, &[(Rows, 1)], &dev_mx8).expect("lowers");
    assert!(p_mx8.steps.iter().all(|s| s.rule != "cuda_picked_mxfp4"));
    // ROCm backend declines cuda_picked_mxfp4.
    let mut rocm = gb10.clone();
    rocm.backend = "rocm".into();
    let dev_rocm = mxfp4_dev(&rocm, false, Compute::Bf16);
    let p_rocm = lower(&g, 0, &[(Rows, 1)], &dev_rocm).expect("lowers");
    assert!(p_rocm.steps.iter().all(|s| s.rule != "cuda_picked_mxfp4"));
    // Unaligned k rejected by mxfp4 alignment.
    let dev_mx4 = mxfp4_dev(&gb10, false, Compute::Bf16);
    let g_bad_k = picked_graph(PickSpec::new(8, 2, 64, 48), None);
    assert!(lower(&g_bad_k, 0, &[(Rows, 1)], &dev_mx4).is_err());
    // Shared matmul must not fuse ReLU^2 away.
    let mut g_shared = picked_graph(PickSpec::new(8, 2, 64, 128).fl(2), None);
    let mm_idx = g_shared
        .nodes
        .iter()
        .position(|n| n.op == Op::Matmul)
        .unwrap() as u32;
    g_shared.entries[0].outputs.push(Output {
        role: Role::Logits,
        node: NodeId(mm_idx),
    });
    let p_sh = lower(&g_shared, 0, &[(Rows, 1)], &dev_mx4).expect("lowers");
    assert!(p_sh.steps.len() > 1, "shared matmul must stay unfused");
    assert!(p_sh.steps.iter().any(|s| s.rule == "cuda_picked_mxfp4"));
}

#[test]
fn picked_mxfp4_cuda_parity() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let mx4 = named("mxfp4").expect("mxfp4 form");
    let p = PickSpec::new;
    let e4 = |r| Some((4usize, r));
    // Bitmask for .fl(): 1=bf16, 2=relu2, 4=ep, 8=no-repeat.
    let cases = [
        (p(8, 4, 67, 32).sl(80, 7), 2, None, 0, WIDE),
        (p(7, 4, 67, 576).fl(9), 2, None, 0, WIDE),
        (p(5, 4, 65, 992).fl(1), 2, None, 0, WIDE),
        (p(8, 4, 131, 1056).sl(140, 5).fl(3), 2, None, 0, WIDE),
        (p(16, 4, 300, 1536).fl(8), 2, None, 0, WIDE),
        (p(32, 4, 1028, 2048).fl(7), 2, e4(2), 2, WIDE),
        (p(32, 4, 512, 2048).fl(14), 2, e4(1), 1, WIDE),
        (p(32, 4, 64, 2080).sl(72, 4).fl(6), 2, e4(2), 1, NAR4),
        (p(8, 4, 64, 4096).fl(1), 2, None, 0, NAR8),
        (p(12, 4, 131, 576).fl(9), 12, None, 0, GRP4),
        (p(12, 4, 131, 992).fl(1), 8, None, 0, GRP4),
        (p(12, 4, 131, 1536).sl(144, 5).fl(2), 16, None, 0, GRP4),
        (p(16, 4, 256, 1056).fl(9), 12, None, 0, GRP4),
        (p(64, 4, 260, 2048).fl(7), 16, e4(1), 1, GRP4),
        (p(64, 4, 256, 2048).fl(12), 8, e4(3), 2, GRP4),
        (p(1100, 4, 32, 64), 8, None, 0, GRP4),
    ];
    for (ci, &(s, tok_rows, ep, oob_mode, want_entry)) in cases.iter().enumerate() {
        let name = format!("{want_entry} {s:?} tok={tok_rows} ep={ep:?} oob={oob_mode}");
        let rows = tok_rows * s.top_k as usize;
        let x_rows = if s.repeat { tok_rows } else { rows };
        let (first, local_count) = ep.map_or((0, s.experts as usize), |(ranks, r)| {
            let per = s.experts as usize / ranks;
            (r as usize * per, per)
        });
        let mut rng = Noise(1647 + ci as u64 * 97);
        let w_raw: Vec<f32> = (0..local_count * s.stride as usize * s.k as usize)
            .map(|_| rng.draw() * 0.35)
            .collect();
        let w_rt = mx4.roundtrip(&w_raw);
        let w_packed = mx4.pack(&w_rt);
        let act = if s.bf16 { BF16_FORM } else { F32_FORM };
        let x_raw: Vec<f32> = (0..x_rows * s.k as usize)
            .map(|_| rng.draw() * 0.5)
            .collect();
        let x_rt = act.roundtrip(&x_raw);
        let ids: Vec<u32> = (0..rows)
            .map(|r| match oob_mode {
                0 => ((r * 7 + (r / 3)) % local_count) as u32,
                1 => match r % 5 {
                    0 => first.saturating_sub(1 + (r % 3)) as u32,
                    1 => (first + local_count + (r % 5)) as u32,
                    _ => (first + ((r / 2) % local_count)) as u32,
                },
                _ if r % 2 == 0 => first.saturating_sub(1) as u32,
                _ => (first + local_count + (r % 4)) as u32,
            })
            .collect();
        let expected = picked_reference(&w_rt, &x_rt, &ids, s, tok_rows, (first, local_count));
        let got = run_cuda_picked(
            &settings,
            s,
            (tok_rows, ep),
            &w_packed,
            &x_rt,
            &ids,
            want_entry,
        );
        assert_eq!(got.len(), expected.len(), "{name}");
        assert!(got.iter().all(|v| v.is_finite()), "non-finite in {name}");
        for row in 0..rows {
            let raw = ids[row] as usize;
            if raw < first || (raw - first) >= local_count {
                let slice = &got[row * s.n as usize..(row + 1) * s.n as usize];
                assert!(slice.iter().all(|&v| v == 0.0), "{name} row={row} OOB!=0");
            }
        }
        let diff = max_abs_diff(&expected, &got);
        if oob_mode == 2 {
            assert_eq!(diff, 0.0, "{name} all-OOB must be 0.0");
        } else {
            let cos = cosine_f32(&expected, &got);
            let tol = match (s.bf16, s.relu2) {
                (true, true) => 1.5,
                (true, false) => 0.25,
                (false, true) => 2e-2,
                (false, false) => 2e-3,
            };
            assert!(
                cos > 0.9999 && diff <= tol,
                "{name}: cos={cos:.6} diff={diff:e}"
            );
        }
    }
    // Verify Ergo up+relu2+down against tessera_interp.
    for (tok_rows, bf16) in [(1usize, false), (1, true), (8, false), (8, true)] {
        let g_ref = picked_relu2_moe(16, 4, 512, 256, false, false);
        let g_dev = picked_relu2_moe(16, 4, 512, 256, bf16, false);
        let mut rng = Noise(777 + tok_rows as u64 + bf16 as u64);
        let w_up = rounded(mx4, &rng.scaled(&[16, 256, 512], false, 0.25));
        let w_dn = rounded(mx4, &rng.scaled(&[16, 512, 256], false, 0.25));
        let act = if bf16 { BF16_FORM } else { F32_FORM };
        let x_raw: Vec<f32> = (0..tok_rows * 512).map(|_| rng.draw() * 0.5).collect();
        let x_rt = act.roundtrip(&x_raw);
        let ids: Vec<u32> = (0..tok_rows * 4).map(|i| ((i * 3) % 16) as u32).collect();
        let x_ref = Tensor::f32(vec![tok_rows, 512], x_rt.clone());
        let ids_t = Tensor::u32(vec![tok_rows, 4], ids);
        let expected = ref_out(
            &g_ref,
            &[w_up.clone(), w_dn.clone()],
            &[x_ref, ids_t.clone()],
        );
        let dev = Device::guess(&settings).pinned(mx4_pins(bf16));
        let plan = lower(&g_dev, 0, &[(Rows, tok_rows as u64)], &dev).expect("lower");
        let x_in = act_in(vec![tok_rows, 512], &x_rt, bf16);
        let got = to_f32(&run_floats(plan, &settings, &[w_up, w_dn], &[x_in, ids_t]));
        let tol = if bf16 { 0.75 } else { 5e-3 };
        close(
            &got,
            &expected,
            tol,
            0.999,
            &format!("ergo tok={tok_rows} bf16={bf16}"),
        );
    }
}

#[test]
fn picked_mxfp4_k768_cancellation() {
    let plat = cuda_sized("sm_121a", "NVIDIA GB10", 48, 273e9, None);
    let gpu = cuda_settings()
        .filter(|s| tessera_run::sizer::platform(s).backend == tessera_lower::Backend::Cuda.name());
    // Tail columns isolate the last activation.
    let mut w = vec![0u8; 4 * 34 * 408];
    for (i, row) in w.as_chunks_mut::<408>().0.iter_mut().enumerate() {
        if i % 34 < 32 {
            for blk in [0usize, 8, 16] {
                row[blk * 17] = 127;
                row[blk * 17 + 1..blk * 17 + 17].fill(0x22);
            }
        } else {
            row[391] = 127;
            row[407] = 0x20;
        }
    }
    let mut ids_sm = vec![0u32; 20];
    ids_sm[14..17].fill(1);
    ids_sm[17..19].fill(2);
    ids_sm[19] = 3;
    for (rows, entry) in [(1, WIDE), (5, GRP4_K768)] {
        let mut ids = vec![0; rows * 4];
        ids[rows * 4 - 1] = 1;
        for bf16 in [false, true] {
            let spec = PickSpec::new(4, 4, 34, 768).fl(u8::from(bf16));
            let dev = mxfp4_dev(&plat, bf16, Compute::Exact);
            let plan = lower(&picked_graph(spec, None), 0, &[(Rows, rows as u64)], &dev).unwrap();
            let step = plan.steps.last().unwrap();
            assert_eq!(step_entry(step), entry);
            assert!(step_text(step).contains("#define MX4_K768 1"));
            if entry == GRP4_K768 {
                assert_eq!(
                    step.kernel.needs().group_bytes,
                    if bf16 { 12736 } else { 18880 }
                );
                let mut mb_dev = mxfp4_dev(&plat, bf16, Compute::Exact);
                mb_dev
                    .knobs
                    .parse("cuda_picked_mxfp4:min_blocks=8")
                    .unwrap();
                let mb_p = lower(&picked_graph(spec, None), 0, &[(Rows, 5)], &mb_dev).unwrap();
                let want_blk = if bf16 { 8 } else { 4 };
                assert!(
                    step_text(mb_p.steps.last().unwrap())
                        .contains(&format!("#define MX4_GRP_BLK {want_blk}"))
                );
            }
            let Some(settings) = &gpu else { continue };
            let big = 2.0f32.powi(127);
            for (a, b) in [(big, big), (1.0, 2.0f32.powi(26))] {
                let mut x = vec![0.0; rows * 768];
                for r in x.as_chunks_mut::<768>().0 {
                    r[0] = -a;
                    r[8..11].copy_from_slice(&[a, b, -b]);
                    r[767] = 2.0;
                }
                let got = run_cuda_picked(settings, spec, (rows, None), &w, &x, &ids, entry);
                assert_eq!(got.len(), ids.len() * 34);
                for row in got.as_chunks::<34>().0 {
                    assert_eq!(&row[..32], &[0.0; 32]);
                    assert_eq!(&row[32..], &[2.0; 2]);
                }
            }
            if entry == GRP4_K768 {
                let s_sm = PickSpec::new(4, 4, 34, 768).fl(u8::from(bf16) | 8);
                let mut x = vec![0.0; 20 * 768];
                for (p, r) in x.as_chunks_mut::<768>().0.iter_mut().enumerate() {
                    r[0] = 2.0f32.powi(26);
                    r[259] = -2.0f32.powi(26);
                    r[258] = (p + 1) as f32;
                    r[512] = 1.0;
                    r[767] = 2.0 + p as f32;
                }
                let got = run_cuda_picked(settings, s_sm, (5, None), &w, &x, &ids_sm, GRP4_K768);
                for (p, r) in got.as_chunks::<34>().0.iter().enumerate() {
                    assert_eq!(&r[..32], &[(p + 2) as f32; 32], "pick {p}");
                    assert_eq!(&r[32..], &[2.0 + p as f32; 2], "pick {p} tail");
                }
            }
        }
    }
    // Versioned K=768 grouped entry covers all 64 columns.
    let dev = mxfp4_dev(&plat, true, Compute::Bf16);
    let spec64 = PickSpec::new(4, 4, 64, 768).fl(1);
    let plan64 = lower(&picked_graph(spec64, None), 0, &[(Rows, 5)], &dev).unwrap();
    let step64 = plan64.steps.last().unwrap();
    assert_eq!(step_entry(step64), GRP4_K768);
    assert_ne!(step_entry(step64), GRP4);
    assert!(matches!(
        step64.kernel.shape(),
        Some(Shape::Grid {
            across: 1,
            threads: 128,
            ..
        })
    ));
    let spec_gen = PickSpec::new(4, 4, 64, 576).fl(1);
    let plan_gen = lower(&picked_graph(spec_gen, None), 0, &[(Rows, 5)], &dev).unwrap();
    assert_eq!(step_entry(plan_gen.steps.last().unwrap()), GRP4);
    // TP=2 (N=2048) and TP=1 (N=4096) K=768 lowering.
    for n in [2048u64, 4096] {
        for bf16 in [false, true] {
            let d = mxfp4_dev(&plat, bf16, Compute::Bf16);
            let g = picked_graph(PickSpec::new(512, 10, n, 768).fl(u8::from(bf16) | 2), None);
            for (rows, want, cols) in [(1u64, WIDE, 32usize), (4, GRP4_K768, 64)] {
                let st = lower(&g, 0, &[(Rows, rows)], &d).unwrap().steps;
                let s = st.last().unwrap();
                assert_eq!(step_entry(s), want, "n={n} bf16={bf16} rows={rows}");
                assert!(step_text(s).contains("#define MX4_K768 1"));
                assert!(matches!(
                    s.kernel.shape(),
                    Some(Shape::Grid { across, threads: 128, .. }) if across == (n as usize) / cols
                ));
            }
        }
    }
    if let Some(settings) = &gpu {
        let mut w64 = vec![0u8; 4 * 64 * 408];
        for (i, row) in w64.as_chunks_mut::<408>().0.iter_mut().enumerate() {
            row[0] = 127;
            row[1] = if (i % 64) < 32 { 0x02 } else { 0x04 };
        }
        let mut x64 = vec![0.0f32; 5 * 768];
        for r in x64.as_chunks_mut::<768>().0 {
            r[0] = 1.0;
        }
        let mut ids64 = vec![0u32; 20];
        ids64[19] = 9;
        let got = run_cuda_picked(settings, spec64, (5, None), &w64, &x64, &ids64, GRP4_K768);
        for (r, row) in got.as_chunks::<64>().0.iter().enumerate() {
            if r == 19 {
                assert_eq!(row, &[0.0; 64]);
            } else {
                assert_eq!(&row[..32], &[1.0; 32]);
                assert_eq!(&row[32..], &[2.0; 32]);
            }
        }
    }
}

#[test]
fn picked_mxfp4_codes_scale() {
    let Some(settings) = cuda_settings()
        .filter(|s| tessera_run::sizer::platform(s).backend == tessera_lower::Backend::Cuda.name())
    else {
        return;
    };
    let mx4 = named("mxfp4").expect("mxfp4 form");
    // All 16 E2M1 codes plus extreme finite E8M0 scale.
    let e2m1_vals: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let (w_tiny, x_huge, want_ext) = (2.0f32.powi(-96), 2.0f32.powi(125), 2.0f32.powi(29));
    assert_eq!(mx4.roundtrip(&[w_tiny; 32])[0], w_tiny);
    let configs = [
        (1usize, 4u64, 300u64, 128u64, WIDE),
        (1, 4, 300, 576, WIDE),
        (1, 4, 1028, 2048, WIDE),
        (1, 4, 64, 2048, NAR4),
        (1, 4, 64, 4096, NAR8),
        (6, 4, 300, 576, GRP4),
        (6, 4, 300, 2048, GRP4),
        (1, 4, 34, 768, WIDE),
        (6, 4, 34, 768, GRP4_K768),
    ];
    let blk = |eb: u8, nibs: u8| {
        let mut b = [nibs; 17];
        b[0] = eb;
        b
    };
    let (b_zero, b_inf, b_nan) = (blk(0x00, 0x66), blk(0xFF, 0x66), blk(0xFF, 0x00));
    assert!(mx4.unpack_all(&b_zero).iter().all(|&v| v == 0.0));
    assert!(
        mx4.unpack_all(&b_inf)
            .iter()
            .all(|&v| v.is_infinite() && v > 0.0)
    );
    assert!(mx4.unpack_all(&b_nan).iter().all(|&v| v.is_nan()));
    for bf16 in [false, true] {
        for (tok_rows, top_k, n, k, want_entry) in configs {
            let s = PickSpec::new(4, top_k, n, k).fl(u8::from(bf16));
            let mut w_raw = vec![0.0f32; 4 * n as usize * k as usize];
            w_raw[..16].copy_from_slice(&e2m1_vals);
            w_raw[16..32].copy_from_slice(&e2m1_vals);
            w_raw[k as usize + 32] = w_tiny;
            let mut w_packed = mx4.pack(&w_raw);
            let row_b = (k as usize / 32) * 17;
            // Raw E8M0 edge bytes: 0x00, 0xFF, and pre-scale overflow probe.
            w_packed[2 * row_b + 17..2 * row_b + 34].copy_from_slice(&b_zero);
            w_packed[3 * row_b + 34..3 * row_b + 51].copy_from_slice(&b_inf);
            w_packed[4 * row_b + 34..4 * row_b + 51].copy_from_slice(&b_nan);
            w_packed[5 * row_b + 51] = 125;
            w_packed[5 * row_b + 52] = 0x06;
            let mut x_raw = vec![0.0f32; tok_rows * k as usize];
            for r in 0..tok_rows {
                let b = r * k as usize;
                (0..16).for_each(|i| x_raw[b + i] = (i as f32) + 1.0);
                x_raw[b + 32] = x_huge;
                x_raw[b + 64..b + 96].fill(1.0);
                x_raw[b + 96] = 2.0f32.powi(126);
            }
            let ids = vec![0u32; tok_rows * top_k as usize];
            let got = run_cuda_picked(
                &settings,
                s,
                (tok_rows, None),
                &w_packed,
                &x_raw,
                &ids,
                want_entry,
            );
            let want_codes: f32 = e2m1_vals
                .iter()
                .enumerate()
                .map(|(i, &v)| v * (i + 1) as f32)
                .sum();
            let want_rt = if bf16 {
                BF16_FORM.roundtrip(&[want_codes])[0]
            } else {
                want_codes
            };
            for row in 0..(tok_rows * top_k as usize) {
                let b = row * n as usize;
                assert_eq!(got[b], want_rt, "{want_entry} k={k} bf16={bf16}");
                assert_eq!(got[b + 1], want_ext, "{want_entry} k={k} bf16={bf16}");
                assert_eq!(got[b + 2], 0.0, "{want_entry} k={k} bf16={bf16} raw0");
                assert!(got[b + 3].is_infinite() && got[b + 3] > 0.0, "raw255 inf");
                assert!(got[b + 4].is_nan(), "{want_entry} k={k} bf16={bf16} nan");
                assert_eq!(
                    got[b + 5],
                    2.0f32.powi(126),
                    "{want_entry} k={k} bf16={bf16} prescale"
                );
            }
        }
    }
}

#[test]
#[ignore = "RTX 5090 summed isolated-step Run::repeat paired ABBA vs scalar picked_mxfp4"]
fn picked_mxfp4_bench_rtx5090() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let up_tp = PickSpec::new(32, 8, 4096, 8192).fl(3);
    let dn_tp = PickSpec::new(32, 8, 8192, 4096).fl(9);
    let up_ep = PickSpec::new(256, 8, 4096, 8192).fl(7);
    let dn_ep = PickSpec::new(256, 8, 8192, 4096).fl(13);
    let e8 = Some((8usize, 2u32));
    let cases = [
        ("C1_up_TP_8x4096x8192", up_tp, 1, None, 8, 30),
        ("C1_dn_TP_8x8192x4096", dn_tp, 1, None, 8, 30),
        ("C1_up_EP8_0act", up_ep, 1, e8, 0, 30),
        ("C1_up_EP8_1act", up_ep, 1, e8, 1, 30),
        ("C1_up_EP8_2act", up_ep, 1, e8, 2, 30),
        ("C16_up_EP8_128x4096x8192", up_ep, 16, e8, 16, 20),
        ("C64_up_EP8_512x4096x8192", up_ep, 64, e8, 64, 15),
        ("C64_dn_EP8_512x8192x4096", dn_ep, 64, e8, 64, 15),
        ("C64_up_dense_512x4096x8192", up_tp, 64, None, 512, 10),
    ];
    // Reusable 32-expert MXFP4 packed buffer (570 MB).
    let local_ex = 32usize;
    let mut w_bytes = vec![0u8; ((local_ex * 4096 * 8192) / 32) * 17];
    for (bi, blk) in w_bytes.as_chunks_mut::<17>().0.iter_mut().enumerate() {
        blk[0] = 125;
        let pat = ((bi as u8).wrapping_mul(37)) | 0x11;
        blk[1..].fill(pat);
    }
    let time_rt = |rt: &mut dyn Run, x_in: &Tensor, ids_in: &Tensor, iters: usize| -> f64 {
        rt.feed(&[x_in.view(), ids_in.view()]).expect("feed");
        let nsteps = rt.plan().steps.len();
        for i in 0..nsteps {
            let _ = rt.repeat(i, 2).expect("warmup");
        }
        (0..nsteps)
            .map(|i| rt.repeat(i, iters).expect("repeat") * 1e6)
            .sum()
    };
    eprintln!(
        "Note: summed isolated-step Run::repeat means; uniq_w_GB/s = unique active expert weight bytes / cuda_step_us (not measured DRAM traffic)."
    );
    eprintln!(
        "{:<36} | {:>14} | {:>12} | {:>8} | {:>11}",
        "case", "scalar_step_us", "cuda_step_us", "speedup", "uniq_w_GB/s"
    );
    for &(label, s, tok_rows, ep, active_rows, iters) in &cases {
        let rows = tok_rows * s.top_k as usize;
        let x_rows = if s.repeat { tok_rows } else { rows };
        let first = ep.map_or(0, |(ranks, r)| (s.experts as usize / ranks) * r as usize);
        let x_shape = if s.repeat {
            vec![tok_rows, s.k as usize]
        } else {
            vec![tok_rows, s.top_k as usize, s.k as usize]
        };
        let x_raw: Vec<f32> = (0..x_rows * s.k as usize)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();
        let x_in = Tensor::from_bytes(x_shape, DType::Bf16, &BF16_FORM.pack(&x_raw));
        let ids: Vec<u32> = (0..rows)
            .map(|r| {
                if r < active_rows {
                    (first + (r % local_ex)) as u32
                } else if first > 0 {
                    0
                } else {
                    (local_ex + 1) as u32
                }
            })
            .collect();
        let ids_in = Tensor::u32(vec![tok_rows, s.top_k as usize], ids);
        let g = picked_graph(s, None);
        let mk_dev = |use_cuda: bool| {
            let mut dev = Device::guess(&settings).pinned(mx4_pins(true));
            if !use_cuda {
                dev = dev
                    .without("cuda_picked_mxfp4")
                    .without("cuda_picked_mxfp4_grp")
                    .without("cuda_picked_mxfp4_group");
            }
            if let Some((ranks, r)) = ep {
                dev = dev.ranked(vec![0; ranks]).as_rank(r);
            }
            dev
        };
        let p_scalar = lower(&g, 0, &[(Rows, tok_rows as u64)], &mk_dev(false)).unwrap();
        let p_cuda = lower(&g, 0, &[(Rows, tok_rows as u64)], &mk_dev(true)).unwrap();
        assert!(
            p_scalar
                .steps
                .iter()
                .all(|st| st.rule != "cuda_picked_mxfp4")
        );
        assert!(p_cuda.steps.iter().any(|st| st.rule == "cuda_picked_mxfp4"));
        let mut rt_scalar = open(p_scalar, &settings).unwrap();
        let mut rt_cuda = open(p_cuda, &settings).unwrap();
        rt_scalar.load_packed(0, &w_bytes).unwrap();
        rt_cuda.load_packed(0, &w_bytes).unwrap();
        let s1 = time_rt(&mut *rt_scalar, &x_in, &ids_in, iters.min(5));
        let c1 = time_rt(&mut *rt_cuda, &x_in, &ids_in, iters);
        let c2 = time_rt(&mut *rt_cuda, &x_in, &ids_in, iters);
        let s2 = time_rt(&mut *rt_scalar, &x_in, &ids_in, iters.min(5));
        let (scalar_us, cuda_us) = (0.5 * (s1 + s2), 0.5 * (c1 + c2));
        let unique_ex = active_rows.min(local_ex);
        let eff_bytes = (unique_ex as f64) * (s.n as f64) * (s.k as f64) * (17.0 / 32.0);
        eprintln!(
            "{:<36} | {:>14.1} | {:>12.1} | {:>7.1}x | {:>11.1}",
            label,
            scalar_us,
            cuda_us,
            scalar_us / cuda_us,
            eff_bytes / (cuda_us * 1e3)
        );
    }
}
