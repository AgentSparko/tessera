//! Knob and Spark selection checks for the CUDA ragged conv.

use tessera_attention as _;
use tessera_cuda_delta as _;
use tessera_kernels as _;

use tessera_graph::DimName::{self, Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Arg, Backend, Device, Limits, PEEK, Pins, Platform, Shape, Source, lower};
use tessera_rule_cases::testing::gpu_runs;
use tessera_run::open;
use tessera_run_device::testing::host;
use tessera_testkit::graphs::{ConvPost, ConvRows, conv_rows};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Port, Role};

fn spark_dev() -> Device {
    let base = Platform::assumed(Limits::assumed());
    Device::guess(&host()).on(Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        units: 48,
        bandwidth: 273e9,
        ..base
    })
}

fn dynamic_conv_graph(width: u64, max_rows: u64, taps: u64) -> Graph {
    conv_rows(&ConvRows {
        max_rows,
        width,
        taps,
        dilation: 1,
        dynamic: true,
        weight: false,
        post: ConvPost::Residual,
    })
}

fn noise(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| draws.draw()).collect();
    Tensor::f32(shape, data)
}

fn port(role: Role, shape: Vec<DimExpr>, dtype: DType) -> Port {
    Port {
        role,
        ty: TensorType::new(shape, dtype),
    }
}

fn sizes(rows: usize) -> [(DimName, u64); 2] {
    [(Seqs, 4), (Rows, rows as u64)]
}

fn run_of(slot: u32, first: u32, count: u32) -> Vec<(u32, u32)> {
    (first..first + count).map(|p| (slot, p)).collect()
}

fn cuda_src(src: Source) -> (&'static str, &'static str) {
    let Source::Fixed { entry, text, .. } = src else {
        panic!("expected fixed cuda source")
    };
    (entry, text[Backend::Cuda])
}

#[test]
fn conv_knobs_lower() {
    let base = spark_dev();
    let gs = dynamic_conv_graph(1024, 2048, 4);
    let gsh = dynamic_conv_graph(1024, 32, 4);
    let step = |g: &Graph, rows: u64, specs: &[&str], nm: &str| {
        let mut d = base.clone();
        for s in specs {
            d.knobs.parse(s).unwrap();
        }
        lower(g, 0, &[(Seqs, 4), (Rows, rows)], &d)
            .unwrap()
            .steps
            .into_iter()
            .find(|s| s.kernel.name() == nm)
    };
    let src = |g, r, sp, nm| cuda_src(step(g, r, sp, nm).unwrap().kernel.source());
    let b = step(&gs, 2048, &[], "conv_span_cuda").unwrap();
    let (be, bt) = cuda_src(b.kernel.source());
    assert!(be == "cc_span64_f32_d" && !bt.lines().take(5).any(|l| l.starts_with("#define CC_")));

    let t = step(
        &gs,
        2048,
        &[
            "conv_span_cuda:warps=4",
            "conv_span_cuda:rtile=32",
            "conv_span_cuda:min_blocks=4",
        ],
        "conv_span_cuda",
    )
    .unwrap();
    let (te, tt) = cuda_src(t.kernel.source());
    assert_ne!(b.kernel.load_key(), t.kernel.load_key());
    assert_eq!(te, "cc_span64_f32_d_w4_r32");
    for d in [
        "#define CC_SPAN_CUSTOM 1",
        "#define CC_SPAN_WARPS 4",
        "#define CC_SPAN_RTILE 32",
        "#define CC_SPAN_BLK 4",
    ] {
        assert!(tt.contains(d));
    }
    let launches = t.kernel.launches(&t);
    assert_eq!(launches.len(), 2);
    assert!(matches!(
        launches[0].shape,
        Shape::Grid { threads: 128, .. }
    ));

    // Custom rtile isolates entry. High warps cap blocks. Impossible declines.
    let (re, _) = src(&gs, 2048, &["conv_span_cuda:rtile=32"], "conv_span_cuda");
    assert_eq!(re, "cc_span64_f32_d_w2_r32");
    let (we, wt) = src(&gs, 2048, &["conv_span_cuda:warps=16"], "conv_span_cuda");
    assert_eq!(we, "cc_span64_f32_d_w16_r16");
    assert!(wt.contains("#define CC_SPAN_BLK 2"));
    let bad = &["conv_span_cuda:warps=16", "conv_span_cuda:min_blocks=16"];
    assert!(step(&gs, 2048, bad, "conv_span_cuda").is_none());

    // Short batches respect span_rows and conv_rows_cuda:min_blocks.
    assert!(step(&gsh, 28, &[], "conv_span_cuda").is_some());
    assert!(step(&gsh, 24, &[], "conv_span_cuda").is_none());
    let (_, rwt) = src(&gsh, 24, &["conv_rows_cuda:min_blocks=4"], "conv_rows_cuda");
    assert!(rwt.contains("#define CC_ROWS_BLK 4"));
    assert!(step(&gsh, 24, &["conv_span_cuda:span_rows=16"], "conv_span_cuda").is_some());

    // Scoped knobs honor plan Rows and chip, ignoring mismatches.
    let s1 = "conv_span_cuda:span_rows=16,rows=24..24,chip=sm_121";
    let s2 = "conv_span_cuda:span_rows=16,rows=24..24,chip=sm_120";
    assert!(step(&gsh, 24, &[s1], "conv_span_cuda").is_some());
    assert!(step(&gsh, 16, &[s1], "conv_span_cuda").is_none());
    assert!(step(&gsh, 24, &[s2], "conv_span_cuda").is_none());
    let has = |g, r, sp, nm, def| {
        cuda_src(step(g, r, &[sp], nm).unwrap().kernel.source())
            .1
            .contains(def)
    };
    let m1 = "conv_span_cuda:min_blocks=4,rows=2048..2048,chip=sm_121";
    let m2 = "conv_span_cuda:min_blocks=4,rows=2048..2048,chip=sm_120";
    assert!(has(
        &gs,
        2048,
        m1,
        "conv_span_cuda",
        "#define CC_SPAN_BLK 4"
    ));
    assert!(!has(
        &gs,
        2048,
        m2,
        "conv_span_cuda",
        "#define CC_SPAN_BLK 4"
    ));
    let r1 = "conv_rows_cuda:min_blocks=4,rows=24..24,chip=sm_121";
    let r2 = "conv_rows_cuda:min_blocks=4,rows=16..16,chip=sm_121";
    assert!(has(&gsh, 24, r1, "conv_rows_cuda", "#define CC_ROWS_BLK 4"));
    assert!(!has(
        &gsh,
        24,
        r2,
        "conv_rows_cuda",
        "#define CC_ROWS_BLK 4"
    ));
}

fn static_conv_graph(width: u64, taps: u64, dil: u32, mode: u8) -> Graph {
    if mode == 0 {
        return conv_rows(&ConvRows {
            max_rows: 512,
            width,
            taps,
            dilation: dil,
            dynamic: false,
            weight: false,
            post: ConvPost::Plain,
        });
    }
    let m = Model::new(vec![
        Dim::bounded(Seqs, 4),
        Dim::bounded(Rows, 512),
        Dim::fixed(Hidden, width),
    ]);
    let rows: DimExpr = Rows.into();
    let hist = (taps - 1) * u64::from(dil);
    let st = TensorType::new(vec![Seqs.into(), hist.into(), Hidden.into()], DType::F32);
    let r2 = vec![rows.clone(), Hidden.into()];
    let w2 = vec![Hidden.into(), taps.into()];
    let r1 = vec![rows.clone()];
    let r3 = if mode >= 3 {
        vec![rows, 2u64.into(), (width / 2).into()]
    } else {
        vec![rows, 4u64.into(), (width / 4).into()]
    };
    let [x, w, s, p, res, id] = m.entry(
        EntryKind::Step,
        [
            port(Role::Tokens, r2, DType::F32),
            port(Role::Tokens, w2, DType::F32),
            port(Role::Slots, r1.clone(), DType::U32),
            port(Role::Positions, r1.clone(), DType::U32),
            port(Role::Tokens, r3.clone(), DType::F32),
            port(Role::Tokens, r1, DType::U32),
        ],
    );
    let y = x
        .scale(1.0)
        .conv_rows_dynamic(&w, dil, &m.kept(st), [&s, &p])
        .act(Act::Silu);
    // Identity gather keeps output BF16 without fusing Row ops.
    let out = match mode {
        2 => res.scale(1.0).add(&y.reshape(r3)).gather(&id),
        3 => y.reshape(r3).rms(1e-6 / (width / 2) as f32).gather(&id),
        4 => y
            .reshape(r3)
            .rms(1e-6 / (width / 2) as f32)
            .scale(((width / 2) as f32).sqrt().recip())
            .gather(&id),
        _ => y.gather(&id),
    };
    m.finish([(Role::Logits, &out)])
}

fn feeds(at: &[(u32, u32)], width: usize, taps: usize, mode: u8, d: &mut Noise) -> Vec<Tensor> {
    let n = at.len();
    let mut v = vec![
        noise(vec![n, width], d),
        noise(vec![width, taps], d),
        Tensor::u32(vec![n], at.iter().map(|&(s, _)| s).collect()),
        Tensor::u32(vec![n], at.iter().map(|&(_, p)| p).collect()),
    ];
    if mode > 0 {
        let (h, hd) = if mode >= 3 {
            (2, width / 2)
        } else {
            (4, width / 4)
        };
        v.push(noise(vec![n, h, hd], d));
        v.push(Tensor::u32(vec![n], (0..n as u32).collect()));
    }
    v
}

fn interleaved(n: usize) -> Vec<(u32, u32)> {
    (0..n).map(|i| ((i % 2) as u32, (i / 2) as u32)).collect()
}

#[test]
fn conv_knobs_bf16_parity() {
    let f32_dev = spark_dev();
    let bf16_dev = f32_dev
        .clone()
        .pinned(Pins::default().activations(BF16_FORM));
    // BF16 IO and post>=3 use _io entries for override isolation.
    for (mode, rows, dev, want) in [
        (1, 80u64, &f32_dev, "cc_span64_f32_s_io"),
        (2, 80, &bf16_dev, "cc_span64_f32_s_io"),
        (3, 80, &f32_dev, "cc_span64_f32_s_rms_io"),
        (4, 80, &bf16_dev, "cc_span64_f32_s_rms_io"),
        (1, 16, &bf16_dev, "cc_rows32_f32_s_io"),
        (2, 16, &f32_dev, "cc_rows32_f32_s_io"),
    ] {
        let plan = lower(
            &static_conv_graph(256, 4, 1, mode),
            0,
            &[(Seqs, 4), (Rows, rows)],
            dev,
        )
        .unwrap();
        let st = plan
            .steps
            .iter()
            .find(|s| s.kernel.name().starts_with("conv_"))
            .unwrap();
        let (e, t) = cuda_src(st.kernel.source());
        assert_eq!(e, want);
        assert!(t.contains("#define CC_IO_ABI 1"));
        if mode >= 3 {
            assert!(t.contains("#define CC_POST_RMS 1"));
            assert!(!plan.steps.iter().any(|s| s.kernel.name() == "lane_norm"));
        }
    }
    // Commit twin uses cc_commit32_io for BF16 x. Row-1 compacts grid.
    let g_silu = static_conv_graph(256, 4, 1, 1);
    for (dev, rows, want, across) in [
        (&f32_dev, 16u64, "cc_commit32", 8usize),
        (&bf16_dev, 16, "cc_commit32_io", 8),
        (&bf16_dev, 1, "cc_commit32_io", 2),
    ] {
        let plan = lower(&g_silu, 0, &[(Seqs, 4), (Rows, rows), (PEEK, 1)], dev).unwrap();
        assert_eq!(plan.promotes, 0);
        let st = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "conv_rows_cuda")
            .unwrap();
        assert!(st.kernel.no_spare());
        let cs = &plan.steps[plan.commit().start];
        assert_eq!(cuda_src(cs.kernel.source()).0, want);
        assert_eq!(st.kernel.load(0).unwrap().threads, across * 32);
        let st_l = st.kernel.launches(st);
        assert_eq!(st_l[0].args.last(), Some(&Arg::count(1)));
        for s in [st, cs] {
            assert!(
                matches!(s.kernel.launches(s)[0].shape, Shape::Grid { across: a, .. } if a == across)
            );
        }
    }
    // Span PEEK runs output only in place.
    let pk_sp = lower(&g_silu, 0, &[(Seqs, 4), (Rows, 80), (PEEK, 1)], &f32_dev).unwrap();
    assert_eq!(pk_sp.promotes, 0);
    let sp_st = pk_sp
        .steps
        .iter()
        .find(|s| s.kernel.name() == "conv_span_cuda")
        .unwrap();
    let sp_cs = &pk_sp.steps[pk_sp.commit().start];
    assert!(sp_st.kernel.no_spare());
    assert_eq!(sp_st.kernel.launches(sp_st).len(), 1);
    assert_eq!(sp_cs.kernel.launches(sp_cs).len(), 1);
    assert_eq!(
        sp_st.kernel.launches(sp_st)[0].args.last(),
        Some(&Arg::count(0))
    );
    assert_eq!(
        sp_cs.kernel.launches(sp_cs)[0].args.last(),
        Some(&Arg::count(1))
    );

    let Some(settings) = gpu_runs(Backend::Cuda) else {
        return;
    };
    let s0 = [
        "conv_span_cuda:warps=1",
        "conv_span_cuda:rtile=64",
        "conv_span_cuda:min_blocks=4",
    ];
    let s1 = [
        "conv_span_cuda:warps=4",
        "conv_span_cuda:rtile=32",
        "conv_span_cuda:min_blocks=4",
    ];
    let s2 = ["conv_span_cuda:span_rows=16", "conv_rows_cuda:min_blocks=4"];
    let multi = |a: u32| {
        (0..4u32)
            .flat_map(move |s| (0..32u32).map(move |p| (s, a + p)))
            .collect()
    };
    let dup = (0..80u32)
        .map(|i| (0, if i < 16 { i } else { i - 1 }))
        .collect();
    let wrap = std::iter::once((0, u32::MAX))
        .chain((0..79u32).map(|i| (0, i)))
        .collect();
    let cases = [
        (
            &s0[..],
            1u32,
            0u8,
            false,
            interleaved(80),
            run_of(0, 40, 80),
        ),
        (&s1[..], 1, 0, false, interleaved(96), run_of(1, 48, 80)),
        (&s2[..], 1, 0, false, run_of(0, 0, 24), run_of(0, 24, 12)),
        (&[][..], 1, 1, false, interleaved(80), run_of(0, 40, 80)),
        (&[][..], 1, 1, true, interleaved(80), run_of(0, 40, 80)),
        (&[][..], 1, 2, true, interleaved(80), run_of(1, 40, 80)),
        (&[][..], 1, 2, true, run_of(0, 0, 16), run_of(0, 16, 16)),
        (&[][..], 1, 1, true, vec![(2, 0)], vec![(2, 1)]),
        (&[][..], 3, 0, true, vec![(2, 0)], vec![(2, 1)]),
        (&[][..], 1, 1, true, multi(0), multi(32)),
        (&[][..], 1, 1, true, dup, wrap),
        (&[][..], 3, 0, true, run_of(0, 0, 80), run_of(0, 80, 80)),
        (&[][..], 1, 3, false, interleaved(80), run_of(0, 40, 80)),
        (&[][..], 1, 4, false, interleaved(80), run_of(0, 40, 80)),
        (&[][..], 1, 3, true, interleaved(80), run_of(0, 40, 80)),
        (&[][..], 1, 4, true, run_of(0, 0, 96), run_of(1, 0, 80)),
    ];
    for (specs, dil, mode, bf16, s1, s2) in &cases {
        let g = static_conv_graph(256, 4, *dil, *mode);
        let mut dev = Device::guess(&settings);
        if *bf16 {
            dev = dev.pinned(Pins::default().activations(BF16_FORM));
        }
        for spec in *specs {
            dev.knobs.parse(spec).unwrap();
        }
        let tol = if *bf16 { 5e-2 } else { 1e-4 };
        let mut d = Noise(0xC047_A00B ^ u64::from(*mode));
        let mut store = Store::default();
        let (in1, in2) = (
            feeds(s1, 256, 4, *mode, &mut d),
            feeds(s2, 256, 4, *mode, &mut d),
        );
        let mut runner = open(lower(&g, 0, &sizes(s1.len()), &dev).unwrap(), &settings).unwrap();
        for (i, (s, inp)) in [(s1, &in1), (s2, &in2)].into_iter().enumerate() {
            if i == 1 {
                if s1.len() == 1 {
                    let bad = feeds(&[(9, 0)], 256, 4, *mode, &mut d);
                    let bv: Vec<_> = bad.iter().map(Tensor::view).collect();
                    runner.run(&bv).unwrap();
                }
                runner
                    .replan(&lower(&g, 0, &sizes(s.len()), &dev).unwrap())
                    .unwrap();
            }
            let want = run_kept(&g, &[], &mut store, 0, inp).unwrap();
            let views: Vec<_> = inp.iter().map(Tensor::view).collect();
            let off = max_abs_diff(
                runner.run(&views).unwrap()[0].floats().unwrap(),
                want[0].floats().unwrap(),
            );
            assert!(
                off < tol,
                "mode={mode} dil={dil} bf16={bf16} step={i} off={off:e}"
            );
        }
    }
}

#[test]
fn conv_bf16_intermediate_cancel() {
    let Some(settings) = gpu_runs(Backend::Cuda) else {
        return;
    };
    let dev = Device::guess(&settings).pinned(Pins::default().activations(BF16_FORM));
    let silu1 = BF16_FORM.roundtrip(&[1.0 / (1.0 + (-1.0f32).exp())])[0];
    assert_eq!(silu1, 0.73046875);
    let sc = BF16_FORM.roundtrip(&[5f32.sqrt().recip()])[0];
    let run_zero = |g: &Graph, rows: usize, inp: &[Tensor]| {
        let plan = lower(g, 0, &sizes(rows), &dev).unwrap();
        assert!(
            plan.steps
                .iter()
                .any(|s| s.kernel.name().starts_with("conv_"))
        );
        let mut r = open(plan, &settings).unwrap();
        let views: Vec<_> = inp.iter().map(Tensor::view).collect();
        let out = r.run(&views).unwrap().remove(0);
        assert_eq!(
            max_abs_diff(out.floats().unwrap(), &vec![0.0; rows * 16]),
            0.0
        );
    };
    for rows in [8usize, 80] {
        let slots = Tensor::u32(vec![rows], vec![0; rows]);
        let pos = Tensor::u32(vec![rows], (0..rows as u32).collect());
        let tap = |n: usize, v: f32| {
            (0..n * 4)
                .map(|i| if i % 4 == 3 { v } else { 0.0 })
                .collect()
        };
        // post == 3: bf16(silu(1.0))=0.73046875 + (-0.73046875) == 0.0
        run_zero(
            &static_conv_graph(16, 4, 1, 2),
            rows,
            &[
                Tensor::f32(vec![rows, 16], vec![1.0; rows * 16]),
                Tensor::f32(vec![16, 4], tap(16, 1.0)),
                slots.clone(),
                pos.clone(),
                Tensor::f32(vec![rows, 4, 4], vec![-silu1; rows * 16]),
                Tensor::u32(vec![rows], (0..rows as u32).collect()),
            ],
        );
        // post == 2: bf16(x+2^-9)=1.0 -> bf16(*scale)=sc -> +(-sc)==0.0
        run_zero(
            &dynamic_conv_graph(16, 128, 4),
            rows,
            &[
                Tensor::f32(vec![rows, 16], vec![1.0; rows * 16]),
                Tensor::f32(vec![rows, 16, 4], tap(rows * 16, 1.0 / 512.0)),
                slots,
                pos,
                Tensor::f32(vec![rows, 16], vec![-sc; rows * 16]),
            ],
        );
    }
}
