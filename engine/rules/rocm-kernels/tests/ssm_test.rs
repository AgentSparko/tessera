//! Selection and live ROCm parity checks for Mamba-2 SSM kernels.

use tessera_attention as _;
use tessera_rocm_kernels as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, DimExpr, EntryKind, Graph, PathSeg, Port, Role, TensorType};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{COMMIT, Device, Knobs, PEEK, Pins, Source, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::ssm_step;
use tessera_trace::{Model, Vector};

fn entry_of(plan: &tessera_lower::Plan) -> &str {
    let Source::Fixed { entry, .. } = plan.steps[0].kernel.source() else {
        panic!("expected fixed source");
    };
    entry
}

fn rocm_dev(arch: &str, specs: &[&str]) -> Device {
    let mut knobs = Knobs::default();
    for s in specs {
        knobs.parse(s).unwrap();
    }
    let mut dev = Device::default().on(Platform::preset("rocm", arch).unwrap());
    dev.knobs = knobs;
    dev
}

fn lcg_vec(n: usize, seed: &mut u64, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((*seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * scale + bias
        })
        .collect()
}

fn make_inputs(
    [h, g, dk, dv]: [usize; 4],
    sl: Vec<u32>,
    pos: Vec<u32>,
    mut seed: u64,
) -> [Tensor; 7] {
    let r = sl.len();
    [
        Tensor::f32(vec![r, h, dv], lcg_vec(r * h * dv, &mut seed, 0.4, 0.0)),
        Tensor::f32(vec![r, g, dk], lcg_vec(r * g * dk, &mut seed, 0.2, 0.0)),
        Tensor::f32(vec![r, g, dk], lcg_vec(r * g * dk, &mut seed, 0.2, 0.0)),
        Tensor::f32(vec![r, h], lcg_vec(r * h, &mut seed, 0.3, -0.25)),
        Tensor::f32(vec![r, h], lcg_vec(r * h, &mut seed, 0.2, 0.15)),
        Tensor::u32(vec![r], sl),
        Tensor::u32(vec![r], pos),
    ]
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs()))
}

#[test]
fn rocm_ssm_selection() {
    assert!(tessera_lower::knob_faults().is_empty());
    let dev = rocm_dev("gfx1151", &[]);
    let g128 = ssm_step(4, 256, [64, 8, 128, 64]);
    let g1 = ssm_step(1, 256, [64, 8, 128, 64]);
    let g8 = ssm_step(8, 256, [64, 8, 128, 64]);
    for arch in ["gfx1151", "gfx1100", "gfx1200", "gfx1201"] {
        let d = rocm_dev(arch, &[]);
        for (rows, name, want) in [
            (1u64, "rocm_ssm_rows", "rocm_ssm_one128"),
            (4, "rocm_ssm_rows", "rocm_ssm_dec128"),
            (20, "rocm_ssm_rows", "rocm_ssm_128"),
            (32, "rocm_ssm_ssd", "rocm_ssm_ssd_128"),
            (64, "rocm_ssm_ssd", "rocm_ssm_ssd_128"),
            (256, "rocm_ssm_ssd", "rocm_ssm_ssd_128"),
        ] {
            let plan = lower(&g128, 0, &[(Rows, rows)], &d).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), name, "{arch} rows={rows}");
            assert_eq!(entry_of(&plan), want, "{arch} rows={rows}");
            let peek = lower(&g128, 0, &[(Rows, rows), (PEEK, 1)], &d).unwrap();
            assert!(peek.steps[0].kernel.commit().is_some());
        }
        assert_eq!(
            entry_of(&lower(&g1, 0, &[(Rows, 1)], &d).unwrap()),
            "rocm_ssm_one128"
        );
        assert_eq!(
            entry_of(&lower(&g8, 0, &[(Rows, 8)], &d).unwrap()),
            "rocm_ssm_dec128"
        );
    }
    let cdna = rocm_dev("gfx942", &[]);
    for rows in [1u64, 64] {
        assert_eq!(
            lower(&g128, 0, &[(Rows, rows)], &cdna).unwrap().steps[0]
                .kernel
                .name(),
            "ssm_rows"
        );
    }
    let g64 = ssm_step(2, 64, [8, 2, 64, 64]);
    for rows in [1u64, 8, 64] {
        assert_eq!(
            entry_of(&lower(&g64, 0, &[(Rows, rows)], &dev).unwrap()),
            "rocm_ssm_64"
        );
    }
    for hd in [48u64, 80] {
        let g = ssm_step(2, 64, [8, 2, 128, hd]);
        assert_eq!(
            entry_of(&lower(&g, 0, &[(Rows, 32)], &dev).unwrap()),
            "rocm_ssm_ssd_128"
        );
    }
    let narrow = ssm_step(2, 64, [4, 2, 128, 8]);
    assert_eq!(
        entry_of(&lower(&narrow, 0, &[(Rows, 1)], &dev).unwrap()),
        "rocm_ssm_128"
    );
    for (spec, rows, want) in [
        ("rocm_ssm_rows:one_row=0", 1u64, "rocm_ssm_dec128"),
        ("rocm_ssm_rows:dec_max_rows=2", 4, "rocm_ssm_128"),
        ("rocm_ssm_ssd:min_rows=65536", 64, "rocm_ssm_128"),
        ("rocm_ssm_ssd:min_rows=17", 20, "rocm_ssm_ssd_128"),
    ] {
        let kd = rocm_dev("gfx1151", &[spec]);
        assert_eq!(
            entry_of(&lower(&g128, 0, &[(Rows, rows)], &kd).unwrap()),
            want
        );
    }
    let sh3 = rocm_dev("gfx1151", &["ssm:one_shift=3"]);
    assert_eq!(
        entry_of(&lower(&g1, 0, &[(Rows, 1)], &sh3).unwrap()),
        "rocm_ssm_one128"
    );
    let bf16 = dev
        .clone()
        .pinned(Pins::default().activations(BF16_FORM).outputs(BF16_FORM));
    for rows in [1u64, 64] {
        assert!(
            lower(&g128, 0, &[(Rows, rows)], &bf16)
                .unwrap()
                .steps
                .iter()
                .all(|s| !s.kernel.name().starts_with("rocm_ssm_"))
        );
    }
    let bad_dk = ssm_step(2, 64, [8, 2, 16, 64]);
    assert_eq!(
        lower(&bad_dk, 0, &[(Rows, 1)], &dev).unwrap().steps[0]
            .kernel
            .name(),
        "ssm_rows"
    );
    let bad_dv = ssm_step(2, 64, [8, 2, 128, 12]);
    assert_eq!(
        lower(&bad_dv, 0, &[(Rows, 1)], &dev).unwrap().steps[0]
            .kernel
            .name(),
        "ssm_rows"
    );
}

fn live_rocm(g: &Graph, rows: u64) -> Option<(tessera_lower::Settings, Device)> {
    let settings = (picked() == Some(Backend::Rocm))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)))
        .flatten()?;
    let probe = lower(g, 0, &[(Rows, rows)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();
    let dev = Device::default()
        .on(plat)
        .pinned(Pins::default().kept(F32_FORM));
    Some((settings, dev))
}

#[test]
fn rocm_ssm_parity() {
    let dims = [64usize, 8, 128, 64];
    let g = ssm_step(4, 256, [64, 8, 128, 64]);
    let Some((settings, dev)) = live_rocm(&g, 1) else {
        return;
    };

    // Multi-slot prefill -> decode -> single-row replan parity.
    let mut store = Store::default();
    let p_pf = lower(&g, 0, &[(Rows, 20)], &dev).unwrap();
    let p_dec = lower(&g, 0, &[(Rows, 4)], &dev).unwrap();
    let p_one = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(entry_of(&p_pf), "rocm_ssm_128");
    assert_eq!(entry_of(&p_dec), "rocm_ssm_dec128");
    assert_eq!(entry_of(&p_one), "rocm_ssm_one128");
    let mut runner: Box<dyn Run> = open(p_pf, &settings).unwrap();
    let steps = [
        (
            vec![0, 0, 1, 1, 2, 0, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1],
            vec![0, 1, 0, 1, 0, 2, 2, 2, 1, 0, 0, 3, 2, 1, 1, 4, 3, 2, 2, 5],
            None,
        ),
        (vec![0, 1, 2, 3], vec![3, 6, 4, 3], Some(&p_dec)),
        (vec![2], vec![5], Some(&p_one)),
        (vec![0], vec![0], None),
    ];
    for (idx, (sl, pos, next)) in steps.into_iter().enumerate() {
        if let Some(p) = next {
            runner.replan(p).unwrap();
        }
        let ins = make_inputs(dims, sl, pos, 100 + idx as u64);
        let want = run_kept(&g, &[], &mut store, 0, &ins).unwrap().remove(0);
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let diff = max_diff(got.floats().unwrap(), want.floats().unwrap());
        assert!(diff < 1e-4, "step {idx}: max_abs={diff:.3e}");
    }

    // Check one128 shift=3 bit-exact and default shift=2 parity.
    let mut no_one = dev.clone();
    no_one.knobs.parse("rocm_ssm_rows:one_row=0").unwrap();
    let mut sh3 = dev.clone();
    sh3.knobs.parse("ssm:one_shift=3").unwrap();
    let p_a = lower(&g, 0, &[(Rows, 1)], &sh3).unwrap();
    let p_b = lower(&g, 0, &[(Rows, 1)], &no_one).unwrap();
    let p_c = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    let mut ra = open(p_a, &settings).unwrap();
    let mut rb = open(p_b, &settings).unwrap();
    let mut rc = open(p_c, &settings).unwrap();
    for (i, &(sl, pos)) in [(0, 0), (0, 1), (2, 0), (0, 2), (2, 1), (0, 0)]
        .iter()
        .enumerate()
    {
        let ins = make_inputs(dims, vec![sl], vec![pos], 300 + i as u64);
        let views: Vec<_> = ins.iter().map(Tensor::view).collect();
        let ga = ra.run(&views).unwrap().remove(0);
        let gb = rb.run(&views).unwrap().remove(0);
        let gc = rc.run(&views).unwrap().remove(0);
        let eq = ga
            .floats()
            .unwrap()
            .iter()
            .zip(gb.floats().unwrap())
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(eq, "one128 shift=3 vs dec128 bit diff at step {i}");
        let diff = max_diff(gc.floats().unwrap(), gb.floats().unwrap());
        assert!(diff < 1e-6, "one128 shift=2 vs dec128 diff={diff:.3e}");
    }

    // Check non-multiple-of-32 head_dim, PEEK non-mutation, and commit.
    let g48 = ssm_step(2, 64, [8, 2, 128, 48]);
    assert_peek_commit(
        &g48,
        [8, 2, 128, 48],
        1,
        "rocm_ssm_one128",
        &dev,
        &settings,
        1e-4,
        450,
    );

    // State dim 64 parity.
    let g64 = ssm_step(2, 64, [8, 2, 64, 64]);
    let p64 = lower(&g64, 0, &[(Rows, 8)], &dev).unwrap();
    assert_eq!(entry_of(&p64), "rocm_ssm_64");
    let ins64 = make_inputs(
        [8, 2, 64, 64],
        vec![0, 0, 1, 1, 0, 1, 0, 1],
        vec![0, 1, 0, 1, 2, 2, 2, 3],
        500,
    );
    let want64 = run_kept(&g64, &[], &mut Store::default(), 0, &ins64)
        .unwrap()
        .remove(0);
    let views64: Vec<_> = ins64.iter().map(Tensor::view).collect();
    let got64 = open(p64, &settings)
        .unwrap()
        .run(&views64)
        .unwrap()
        .remove(0);
    let diff64 = max_diff(got64.floats().unwrap(), want64.floats().unwrap());
    assert!(diff64 < 1e-4, "ssm64 max_abs={diff64:.3e}");
}

fn check_rel(got: &[f32], want: &[f32], tol: f32, tag: &str) {
    let diff = max_diff(got, want);
    let peak = want.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    assert!(
        diff <= tol * (1.0 + peak),
        "{tag}: diff={diff:.3e} peak={peak:.3e}"
    );
}

#[allow(clippy::too_many_arguments)]
fn assert_peek_commit(
    g: &Graph,
    dims: [usize; 4],
    rows: u32,
    want_entry: &str,
    dev: &Device,
    settings: &tessera_lower::Settings,
    tol: f32,
    seed: u64,
) {
    let r64 = rows as u64;
    let plan = lower(g, 0, &[(Rows, r64)], dev).unwrap();
    let peek = lower(g, 0, &[(Rows, r64), (PEEK, 1)], dev).unwrap();
    assert_eq!(entry_of(&plan), want_entry);
    let ins_a = make_inputs(dims, vec![1; rows as usize], (0..rows).collect(), seed);
    let ins_b = make_inputs(
        dims,
        vec![1; rows as usize],
        (rows..2 * rows).collect(),
        seed + 1,
    );
    let ins_c = make_inputs(
        dims,
        vec![1; rows as usize],
        (2 * rows..3 * rows).collect(),
        seed + 2,
    );
    let mut st = Store::default();
    let wa = run_kept(g, &[], &mut st, 0, &ins_a).unwrap().remove(0);
    let wb = run_kept(g, &[], &mut st, 0, &ins_b).unwrap().remove(0);
    let wc = run_kept(g, &[], &mut st, 0, &ins_c).unwrap().remove(0);
    let va: Vec<_> = ins_a.iter().map(Tensor::view).collect();
    let vb: Vec<_> = ins_b.iter().map(Tensor::view).collect();
    let vc: Vec<_> = ins_c.iter().map(Tensor::view).collect();
    let mut runner = open(plan, settings).unwrap();
    let ga = runner.run(&va).unwrap().remove(0);
    check_rel(ga.floats().unwrap(), wa.floats().unwrap(), tol, want_entry);
    runner.replan(&peek).unwrap();
    let (fwd, commit) = (peek.forward(), peek.commit());
    assert!(!commit.is_empty(), "expected commit step for no_spare PEEK");
    let slot = peek.outputs[0].slot;
    runner.feed(&vb).unwrap();
    runner.submit(fwd.clone()).unwrap();
    let gp1 = runner.read(slot).unwrap();
    runner.bind(COMMIT, 0);
    runner.submit(commit.clone()).unwrap();
    runner.feed(&vb).unwrap();
    runner.submit(fwd.clone()).unwrap();
    let gp2 = runner.read(slot).unwrap();
    check_rel(gp1.floats().unwrap(), wb.floats().unwrap(), tol, "peek");
    assert_eq!(
        gp1.floats()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        gp2.floats()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "PEEK or COMMIT=0 mutated kept state"
    );
    runner.bind(COMMIT, 1);
    runner.submit(commit).unwrap();
    runner.feed(&vc).unwrap();
    runner.submit(fwd).unwrap();
    let gc = runner.read(slot).unwrap();
    check_rel(gc.floats().unwrap(), wc.floats().unwrap(), tol, "commit");
}

#[test]
fn rocm_ssm_ssd_parity() {
    let dims = [64usize, 8, 128, 64];
    let g = ssm_step(4, 256, [64, 8, 128, 64]);
    let Some((settings, dev)) = live_rocm(&g, 32) else {
        return;
    };

    // Multi-chunk prefill (137 rows) -> decode replan carry-over parity.
    let p_pf = lower(&g, 0, &[(Rows, 137)], &dev).unwrap();
    let p_dec = lower(&g, 0, &[(Rows, 4)], &dev).unwrap();
    let p_one = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    assert_eq!(entry_of(&p_pf), "rocm_ssm_ssd_128");
    let mut store = Store::default();
    let mut runner = open(p_pf, &settings).unwrap();
    let seq_steps = [
        (vec![0u32; 137], (0u32..137).collect::<Vec<_>>(), None),
        (vec![0, 1, 2, 3], vec![137, 0, 0, 0], Some(&p_dec)),
        (vec![0], vec![138], Some(&p_one)),
    ];
    for (i, (sl, pos, next)) in seq_steps.into_iter().enumerate() {
        if let Some(p) = next {
            runner.replan(p).unwrap();
        }
        let ins = make_inputs(dims, sl, pos, 700 + i as u64);
        let want = run_kept(&g, &[], &mut store, 0, &ins).unwrap().remove(0);
        let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&vs).unwrap().remove(0);
        check_rel(
            got.floats().unwrap(),
            want.floats().unwrap(),
            2e-2,
            "ssd_seq",
        );
    }

    // Ragged multi-slot, pos==0 reset, duplicate pos, and short slot tail.
    let mut sl = Vec::with_capacity(96);
    let mut pos = Vec::with_capacity(96);
    let mut cur = [0u32; 4];
    for i in 0..96usize {
        let s = if i < 2 { 3 } else { i % 3 };
        let p = if s == 0 && i == 42 {
            cur[0] = 0;
            0
        } else if s == 1 && i == 25 {
            cur[1].saturating_sub(1)
        } else {
            let v = cur[s];
            cur[s] += 1;
            v
        };
        sl.push(s as u32);
        pos.push(p);
    }
    let p_rag = lower(&g, 0, &[(Rows, 96)], &dev).unwrap();
    assert_eq!(entry_of(&p_rag), "rocm_ssm_ssd_128");
    let ins_rag = make_inputs(dims, sl, pos, 810);
    let want_rag = run_kept(&g, &[], &mut Store::default(), 0, &ins_rag)
        .unwrap()
        .remove(0);
    let vr: Vec<_> = ins_rag.iter().map(Tensor::view).collect();
    let got_rag = open(p_rag, &settings).unwrap().run(&vr).unwrap().remove(0);
    check_rel(
        got_rag.floats().unwrap(),
        want_rag.floats().unwrap(),
        2e-2,
        "ssd_ragged",
    );

    // Extreme negative decay clamp and positive decay exact F32 fallback.
    let p_ext = lower(&g, 0, &[(Rows, 40)], &dev).unwrap();
    for (dec_val, tol, tag) in [(-120.0f32, 2e-2, "deep_neg"), (0.05f32, 1e-4, "pos_seq")] {
        let mut ins = make_inputs(dims, vec![0; 40], (0..40).collect(), 860);
        ins[3] = Tensor::f32(vec![40, dims[0]], vec![dec_val; 40 * dims[0]]);
        let want = run_kept(&g, &[], &mut Store::default(), 0, &ins)
            .unwrap()
            .remove(0);
        let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = open(p_ext.clone(), &settings)
            .unwrap()
            .run(&vs)
            .unwrap()
            .remove(0);
        check_rel(got.floats().unwrap(), want.floats().unwrap(), tol, tag);
    }

    // Multi-V-tile head_dim=80 and PEEK / COMMIT=0 non-mutation.
    let g80 = ssm_step(2, 64, [8, 2, 128, 80]);
    assert_peek_commit(
        &g80,
        [8, 2, 128, 80],
        40,
        "rocm_ssm_ssd_128",
        &dev,
        &settings,
        2e-2,
        900,
    );
}

fn gate_norm_graph(
    max_rows: u64,
    [heads, head_dim, groups]: [u64; 3],
    has_d: bool,
    silu: bool,
) -> Graph {
    let dim = heads * head_dim;
    let width = dim / groups;
    let m = Model::new(vec![Dim::bounded(Rows, max_rows)]);
    let wt = |name: &str, n: u64| {
        Vector::of(m.weight(
            &[PathSeg::Field(name.into())],
            TensorType::new(vec![DimExpr::from(n)], DType::F32),
        ))
    };
    let port = |rest: &[u64]| Port {
        role: Role::Tokens,
        ty: TensorType::new(
            std::iter::once(DimExpr::from(Rows))
                .chain(rest.iter().copied().map(DimExpr::from))
                .collect::<Vec<_>>(),
            DType::F32,
        ),
    };
    let norm = wt("norm", dim);
    let act = if silu { Act::Silu } else { Act::Sigmoid };
    let out = if has_d {
        let d = wt("d", heads);
        let [scan, x, gate] = m.entry(
            EntryKind::Step,
            [
                port(&[heads, head_dim]),
                port(&[heads, head_dim]),
                port(&[dim]),
            ],
        );
        let d_exp = d
            .stored()
            .reshape(vec![heads.into(), 1u64.into()])
            .expand(1, head_dim);
        scan.add(&x.mul(&d_exp))
            .reshape(vec![Rows.into(), dim.into()])
            .mul(&gate.act(act))
            .reshape(vec![Rows.into(), groups.into(), width.into()])
            .rms(1e-5)
            .reshape(vec![Rows.into(), dim.into()])
            .mul_vector(&norm)
    } else {
        let [scan, gate] = m.entry(EntryKind::Step, [port(&[dim]), port(&[dim])]);
        scan.mul(&gate.act(act))
            .reshape(vec![Rows.into(), groups.into(), width.into()])
            .rms(1e-5)
            .reshape(vec![Rows.into(), dim.into()])
            .mul_vector(&norm)
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn rocm_gate_norm_selection() {
    assert!(tessera_lower::knob_faults().is_empty());
    let g_skip = gate_norm_graph(256, [64, 64, 8], true, true);
    let g_plain = gate_norm_graph(256, [16, 64, 4], false, false);
    for arch in ["gfx1151", "gfx1100", "gfx1201"] {
        let mut dev = rocm_dev(arch, &[]);
        dev = dev.pinned(Pins::default().pin("norm", BF16_FORM).pin("d", BF16_FORM));
        for (rows, want) in [
            (1u64, "rocm_ssm_gn_w1"),
            (4, "rocm_ssm_gn_w1"),
            (64, "rocm_ssm_gn_w4"),
        ] {
            let plan = lower(&g_skip, 0, &[(Rows, rows)], &dev).unwrap();
            assert_eq!(plan.steps.len(), 1, "{arch} rows={rows}");
            assert_eq!(plan.steps[0].kernel.name(), "rocm_ssm_gate_norm");
            assert_eq!(entry_of(&plan), want, "{arch} rows={rows}");
        }
        let dev_f32 = rocm_dev(arch, &[]).pinned(Pins::default().pin("norm", F32_FORM));
        let p = lower(&g_plain, 0, &[(Rows, 8)], &dev_f32).unwrap();
        assert_eq!(p.steps.len(), 1);
        assert_eq!(p.steps[0].kernel.name(), "rocm_ssm_gate_norm");
        assert_eq!(entry_of(&p), "rocm_ssm_gn_w1");
    }
}

#[test]
fn rocm_gate_norm_parity() {
    let Some(settings) = (picked() == Some(Backend::Rocm))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)))
        .flatten()
    else {
        return;
    };
    let probe_g = gate_norm_graph(16, [8, 16, 2], false, true);
    let probe = lower(&probe_g, 0, &[(Rows, 1)], &Device::guess(&settings)).unwrap();
    let plat = open(probe, &settings).unwrap().platform();

    let mut seed = 0x55AA_3311u64;
    for (rows, cfg, has_d, silu, bf16, scale, want_entry) in [
        (
            1usize,
            [64u64, 64, 8],
            true,
            true,
            true,
            1.0f32,
            "rocm_ssm_gn_w1",
        ),
        (4, [64, 64, 8], true, true, true, 1.0, "rocm_ssm_gn_w1"),
        (40, [64, 64, 8], true, true, false, 1.0, "rocm_ssm_gn_w4"),
        (3, [16, 64, 4], false, false, true, 1.0, "rocm_ssm_gn_w1"),
        (2, [32, 64, 2], true, true, false, 1.0, "rocm_ssm_gn_w1"),
        (2, [16, 32, 4], true, true, false, 1e15, "rocm_ssm_gn_w1"),
        (2, [16, 32, 4], true, true, false, 1e-15, "rocm_ssm_gn_w1"),
    ] {
        let [heads, hd, _groups] = cfg;
        let dim = (heads * hd) as usize;
        let g = gate_norm_graph(rows as u64, cfg, has_d, silu);
        let form = if bf16 { BF16_FORM } else { F32_FORM };
        let pins = Pins::default().pin("norm", form).pin("d", form);
        let dev = Device::default().on(plat.clone()).pinned(pins);
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(entry_of(&plan), want_entry);

        let w_raw = lcg_vec(dim, &mut seed, 1.0, 0.5);
        let w_q = Tensor::f32(vec![dim], form.unpack_all(&form.pack(&w_raw)));
        let mut weights = vec![w_q];
        let mut ins = Vec::new();
        if has_d {
            let d_raw = lcg_vec(heads as usize, &mut seed, 1.0, 0.2);
            weights.push(Tensor::f32(
                vec![heads as usize],
                form.unpack_all(&form.pack(&d_raw)),
            ));
            ins.push(Tensor::f32(
                vec![rows, heads as usize, hd as usize],
                lcg_vec(rows * dim, &mut seed, 1.2 * scale, 0.0),
            ));
            ins.push(Tensor::f32(
                vec![rows, heads as usize, hd as usize],
                lcg_vec(rows * dim, &mut seed, 0.8 * scale, 0.0),
            ));
            ins.push(Tensor::f32(
                vec![rows, dim],
                lcg_vec(rows * dim, &mut seed, 2.0, 0.0),
            ));
        } else {
            ins.push(Tensor::f32(
                vec![rows, dim],
                lcg_vec(rows * dim, &mut seed, 1.2 * scale, 0.0),
            ));
            ins.push(Tensor::f32(
                vec![rows, dim],
                lcg_vec(rows * dim, &mut seed, 2.0, 0.0),
            ));
        }
        let want = run(&g, &weights, 0, &ins).unwrap().remove(0);
        let mut runner = open(plan, &settings).unwrap();
        for (idx, w) in weights.iter().enumerate() {
            runner.load(idx as u32, w.view()).unwrap();
        }
        let iv: Vec<_> = ins.iter().map(Tensor::view).collect();
        let got = runner.run(&iv).unwrap().remove(0);
        let diff = max_diff(got.floats().unwrap(), want.floats().unwrap());
        let peak = want
            .floats()
            .unwrap()
            .iter()
            .fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(
            diff <= 5e-4 * (1.0 + peak),
            "gn rows={rows} cfg={cfg:?} has_d={has_d} scale={scale:.0e} diff={diff:.3e} peak={peak:.3e}"
        );
    }
}
