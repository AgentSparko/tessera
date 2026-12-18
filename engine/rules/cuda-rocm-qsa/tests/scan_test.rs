//! Selection and parity tests for the ROCm ragged recurrence kernels.

use tessera_cuda_rocm_attention as _;
use tessera_cuda_rocm_qsa as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_rocm_linear as _;

use tessera_graph::DimName::{self, Hidden, Rows, Seqs};
use tessera_graph::{Act, DType, Dim, DimExpr, Graph, Role};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Device, PEEK, Pins, Plan, Settings, Shape, Weight, explain, lower};
use tessera_rule_cases::cases;
use tessera_rule_cases::testing::rocm::{
    dev_on, draw_f32, draw_vec, fixed_rocm, guess_on, load_all, packed_ref, rdna3_platform,
    rdna4_platform, rocm_gpu_setup, run_close,
};
use tessera_rule_cases::testing::trellis::low;
use tessera_rule_cases::testing::{assert_bad_knobs, tuned};
use tessera_run::{Run, open};
use tessera_testkit::graphs::ragged_delta;
use tessera_testkit::{Noise, unit_keys};
use tessera_trace::{EntryKind, Model, Norm, PathSeg, Port, TensorType, Vector, Weights};

fn pack_specs(
    specs: &[(Vec<usize>, f32, f32)],
    form: &'static dyn Stored,
    rng: &mut Noise,
) -> (Vec<Tensor>, Vec<Option<Weight>>) {
    let one = |(sh, sc, bi): &(Vec<usize>, f32, f32)| {
        let v = draw_vec(sh.iter().product(), *sc, *bi, rng);
        packed_ref(form, sh.clone(), &v)
    };
    specs.iter().map(one).unzip()
}

fn delta_inputs(rows: usize, [heads, kv, dk, dv]: [usize; 4], rng: &mut Noise) -> Vec<Tensor> {
    vec![
        unit_keys(vec![rows, kv, dk], dk, rng),
        unit_keys(vec![rows, kv, dk], dk, rng),
        draw_f32(vec![rows, heads, dv], 0.3, 0.0, rng),
        draw_f32(vec![rows, heads], 0.2, -0.3, rng),
        draw_f32(vec![rows, heads], 0.2, 0.3, rng),
    ]
}

struct KeptRun<'a> {
    run: Box<dyn Run>,
    st: Store,
    g: &'a Graph,
    ws: &'a [Tensor],
}

impl<'a> KeptRun<'a> {
    fn new(
        plan: Plan,
        s: &Settings,
        g: &'a Graph,
        ws: &'a [Tensor],
        pk: &[Option<Weight>],
    ) -> Self {
        let mut run = open(plan, s).unwrap();
        load_all(&mut *run, ws, pk);
        Self {
            run,
            st: Store::default(),
            g,
            ws,
        }
    }

    fn step(&mut self, ins: &[Tensor], tol: [f32; 2], tag: &str) {
        let want = run_kept(self.g, self.ws, &mut self.st, 0, ins).unwrap();
        run_close(&mut *self.run, ins, &want[0], tol, tag);
    }
}

fn has_peek(g: &Graph, rows: u64, dev: &Device) -> bool {
    let p = lower(g, 0, &[(Rows, rows), (PEEK, 1)], dev).unwrap();
    p.steps[0].kernel.commit().is_some()
}

fn assert_single(plan: &Plan, name: &str) {
    assert_eq!((plan.steps.len(), plan.steps[0].kernel.name()), (1, name));
}

fn assert_no_knob(g: &Graph, dev: &Device, kernel: &str, name: &str, val: usize) {
    let rep = explain(g, 0, &[], dev).unwrap();
    let hit = rep
        .knobs
        .iter()
        .any(|k| k.kernel == kernel && k.name == name && k.chosen && k.value == Some(val));
    assert!(!hit);
}

enum DeltaMode {
    VecDecay,
    Static(u64, bool, bool),
    Ng(Act, bool),
}

#[test]
fn rocm_delta_selection() {
    let dev = guess_on(rdna3_platform(), Pins::default());
    for (dk, rows, want) in cases![
        (128u64, 8u64, "rocm_delta_dec_128"); (128, 24, "rocm_delta_128");
        (128, 64, "rocm_delta_wy128"); (64, 1, "rocm_delta_64")
    ] {
        let g = ragged_delta(8, [48, 16, dk, 128], 2048);
        let plan = low(&g, rows, &dev);
        assert_eq!(plan.steps[0].kernel.name(), "rocm_delta_rows");
        assert_eq!(fixed_rocm(plan.steps[0].kernel.source()).0, want);
        assert!(has_peek(&g, rows, &dev));
        let kda = build_delta([8, 2048, 48, 16, dk], DeltaMode::VecDecay);
        assert_eq!(low(&kda, rows, &dev).steps[0].kernel.name(), "delta_rows");
    }

    // Chunkwise WY honors wy_min_rows on RDNA 3/3.5 and 4.
    let g128 = ragged_delta(8, [48, 16, 128, 128], 2048);
    for plat in [rdna3_platform(), rdna4_platform()] {
        let dev_wy = guess_on(plat, Pins::default());
        for (rows, want) in cases![
            (16u64, "rocm_delta_dec_128"); (24, "rocm_delta_128");
            (64, "rocm_delta_wy128"); (2048, "rocm_delta_wy128")
        ] {
            assert_eq!(first_fixed(&g128, &[(Rows, rows)], &dev_wy).0, want);
        }
        let dev_tuned = tuned(&dev_wy, &["rocm_delta_rows:wy_min_rows=128"]);
        assert_eq!(
            first_fixed(&g128, &[(Rows, 64)], &dev_tuned).0,
            "rocm_delta_128"
        );
    }
}

fn delta_ab(
    m: &Model,
    g: &tessera_trace::Tensor,
    b: &tessera_trace::Tensor,
    heads: u64,
    fuse: bool,
) -> (tessera_trace::Tensor, tessera_trace::Tensor) {
    if !fuse {
        return (g.clone(), b.clone());
    }
    let decl = |n: &str| Vector::declare(m, &mut vec![PathSeg::Field(n.into())], &[heads.into()]);
    let (bias, alog) = (decl("dt_bias"), decl("a_log"));
    let exp = alog.stored().act(Act::Exp);
    let d = g.add_vector(&bias).act(Act::Softplus).mul(&exp).scale(-1.0);
    (d, b.act(Act::Sigmoid))
}

fn build_delta([seqs, max_rows, heads, kv, dk]: [u64; 5], mode: DeltaMode) -> Graph {
    let (vec_decay, static_rows, extra_rows, tail_silu, ng) = match mode {
        DeltaMode::VecDecay => (true, None, false, false, None),
        DeltaMode::Static(sr, ex, tail) => (false, Some(sr), ex, tail, None),
        DeltaMode::Ng(act, ab) => (false, None, false, false, Some((act, ab))),
    };
    let mut dims = vec![Dim::fixed(Seqs, seqs)];
    if static_rows.is_none() || extra_rows {
        dims.push(Dim::bounded(Rows, max_rows));
    }
    let m = Model::new(dims);
    let r = static_rows.map_or_else(|| DimExpr::from(Rows), DimExpr::Const);
    let g_dims: &[u64] = if vec_decay { &[heads, dk] } else { &[heads] };
    let k_ty = TensorType::new(
        vec![Seqs.into(), heads.into(), dk.into(), 128u64.into()],
        DType::F32,
    );
    let kept = m.kept(k_ty);
    let mut ports = vec![
        tok(&r, &[kv, dk]),
        tok(&r, &[kv, dk]),
        tok(&r, &[heads, 128]),
        tok(&r, g_dims),
        tok(&r, &[heads]),
    ];
    if ng.is_some() {
        ports.push(tok(&r, &[heads, 128]));
    }
    ports.extend(slot_ports(&r));
    let e = m.entry_many(EntryKind::Step, &ports);
    let (args, by) = (
        [&e[0], &e[1], &e[2]],
        [&e[ports.len() - 2], &e[ports.len() - 1]],
    );
    let out = if let Some((act, fuse_ab)) = ng {
        let w = Norm::declare(
            &m,
            &mut vec![PathSeg::Field("norm".into())],
            &[128u64.into()],
        );
        let (decay, rate) = delta_ab(&m, &e[3], &e[4], heads, fuse_ab);
        let d = m.delta_rows(0.125, &kept, args, [&decay, &rate], by);
        d.rms_norm(&w, 1e-6).mul(&e[5].act(act))
    } else {
        let d = m.delta_rows(0.125, &kept, args, [&e[3], &e[4]], by);
        if tail_silu {
            d.reshape(vec![24576u64.into()]).act(Act::Silu)
        } else {
            d
        }
    };
    m.finish([(Role::Logits, &out)])
}

/// An f32 token port of `[r, s..]`.
fn tok(r: &DimExpr, s: &[u64]) -> Port {
    let mut d = vec![r.clone()];
    d.extend(s.iter().copied().map(DimExpr::Const));
    Port {
        role: Role::Tokens,
        ty: TensorType::new(d, DType::F32),
    }
}

/// Slot and position ports over `r` rows.
fn slot_ports(r: &DimExpr) -> [Port; 2] {
    let ids = TensorType::new(vec![r.clone()], DType::U32);
    [Role::Slots, Role::Positions].map(|role| Port {
        role,
        ty: ids.clone(),
    })
}

#[test]
fn rocm_delta_parity() {
    let Some((settings, _)) = rocm_gpu_setup() else {
        return;
    };
    let dev = Device::guess(&settings).without("conv_silu_rocm");
    let mut rng = Noise(0xDE17_A128);
    for (seqs, dk, rows, wy) in cases![
        (2usize, 64usize, 1usize, false); (2, 64, 8, false); (2, 64, 64, false); (2, 128, 1, false);
        (2, 128, 8, false); (2, 128, 24, false); (1, 128, 128, true); (1, 128, 45, true);
        (2, 128, 256, true)
    ] {
        let dims = [8usize, 4, dk, 128];
        let g = ragged_delta(seqs as u64, dims.map(|d| d as u64), 512);
        let plan = low(&g, rows as u64, &dev);
        assert_eq!(plan.steps[0].kernel.name(), "rocm_delta_rows");
        if wy {
            let e = fixed_rocm(plan.steps[0].kernel.source()).0;
            assert!(matches!(e, "rocm_delta_wy64" | "rocm_delta_wy128"));
        }
        let mut kr = KeptRun::new(plan, &settings, &g, &[], &[]);
        for step in 0..3u32 {
            let per = (rows / seqs).max(1) as u32;
            let (slots, pos) = (0..rows)
                .map(|r| {
                    let lead = (r / seqs) as u32;
                    let dup = seqs == 2 && r == 4 && (rows == 8 || rows >= 32);
                    let p = match (step, r < seqs, dup) {
                        (0, true, _) => 0,
                        (_, _, true) => step * per + lead - 1,
                        _ => step * per + lead,
                    };
                    ((r % seqs) as u32, p)
                })
                .unzip();
            let mut ins = delta_inputs(rows, dims, &mut rng);
            ins.extend([Tensor::u32(vec![rows], slots), Tensor::u32(vec![rows], pos)]);
            kr.step(
                &ins,
                [0.99999, 2e-4],
                &format!("s={seqs} r={rows} dk={dk} t={step}"),
            );
        }
    }
}

/// A 4-tap ragged conv, weights as input, then `post`.
fn conv_graph_rows(
    seqs: u64,
    width: u64,
    dil: u32,
    post: &str,
    static_rows: Option<u64>,
    extra_rows: bool,
) -> Graph {
    let mut dims = vec![Dim::fixed(Seqs, seqs), Dim::fixed(Hidden, width)];
    if static_rows.is_none() || extra_rows {
        dims.push(Dim::bounded(Rows, 2048));
    }
    let m = Model::new(dims);
    let r = static_rows.map_or_else(|| DimExpr::from(Rows), DimExpr::Const);
    let tp = |sh| Port {
        role: Role::Tokens,
        ty: TensorType::new(sh, DType::F32),
    };
    let (x_p, w_p) = (
        tp(vec![r.clone(), Hidden.into()]),
        tp(vec![Hidden.into(), 4u64.into()]),
    );
    let [sp, pp] = slot_ports(&r);
    let st_sh = vec![Seqs.into(), (3 * u64::from(dil)).into(), Hidden.into()];
    let state = m.kept(TensorType::new(st_sh, DType::F32));
    let out = if post == "sconv_res" {
        let [x, w, slots, pos, res] = m.entry(EntryKind::Step, [x_p.clone(), w_p, sp, pp, x_p]);
        res.add(
            &x.add(&x.conv_rows_dynamic(&w, dil, &state, [&slots, &pos]))
                .scale(0.5),
        )
    } else {
        let [x, w, slots, pos] = m.entry(EntryKind::Step, [x_p, w_p, sp, pp]);
        let w_in = if post == "w_silu" {
            w.act(Act::Silu)
        } else {
            w
        };
        let conv = x.conv_rows_dynamic(&w_in, dil, &state, [&slots, &pos]);
        match post {
            "silu" => conv.act(Act::Silu),
            "bias_silu" => {
                let b =
                    Vector::declare(&m, &mut vec![PathSeg::Field("b".into())], &[Hidden.into()]);
                conv.add_vector(&b).act(Act::Silu)
            }
            _ => conv,
        }
    };
    m.finish([(Role::Logits, &out)])
}

fn conv_graph(seqs: u64, width: u64, dilation: u32, post: &str) -> Graph {
    conv_graph_rows(seqs, width, dilation, post, None, false)
}

#[test]
fn rocm_conv_selection() {
    for plat in [rdna3_platform(), rdna4_platform()] {
        let dev = guess_on(plat, Pins::default()).without("conv_silu_rocm");
        for (seqs, width, dil, rows, post, want) in cases![
            (8u64, 8192u64, 1u32, 1u64, "silu", "rocm_conv_t4_d1");
            (8, 8192, 1, 2048, "silu", "rocm_conv_t4_d1");
            (8, 8192, 1, 2048, "bias_silu", "rocm_conv_t4_d1");
            (2, 64, 1, 8, "bias_silu", "rocm_conv_t4_d1");
            (8, 8192, 3, 8, "plain", "rocm_conv_t4_d3");
            (8, 8192, 1, 8, "sconv_res", "rocm_conv_t4_d1");
            (2, 64, 1, 8, "silu", "rocm_conv_t4_d1"); (2, 64, 3, 64, "plain", "rocm_conv_t4_d3")
        ] {
            let plan = low(&conv_graph(seqs, width, dil, post), rows, &dev);
            assert_single(&plan, "rocm_conv_rows");
            assert_eq!(fixed_rocm(plan.steps[0].kernel.source()).0, want, "{post}");
        }
    }
}

#[test]
fn rocm_conv_parity() {
    let Some((settings, _)) = rocm_gpu_setup() else {
        return;
    };
    let dev = Device::guess(&settings).without("conv_silu_rocm");
    let (mut rng, seqs, width) = (Noise(0xC047_1D35), 2usize, 64usize);
    for (dil, rows, post, b_form) in cases![
        (1u32, 8usize, "silu", None); (3, 64, "plain", None); (1, 8, "sconv_res", None);
        (1, 64, "bias_silu", Some(F32_FORM)); (1, 64, "bias_silu", Some(BF16_FORM));
        (1, 8, "bias_silu", Some(BF16_FORM))
    ] {
        let g = conv_graph(seqs as u64, width as u64, dil, post);
        let d = b_form.map_or_else(
            || dev.clone(),
            |f| dev.clone().pinned(Pins::default().pin("b", f)),
        );
        let plan = low(&g, rows as u64, &d);
        assert_eq!(plan.steps[0].kernel.name(), "rocm_conv_rows");
        let (w_refs, packed) = b_form.map_or_else(Default::default, |bf| {
            pack_specs(&[(vec![width], 0.5, -0.1)], bf, &mut rng)
        });
        let mut kr = KeptRun::new(plan, &settings, &g, &w_refs, &packed);
        let w = draw_f32(vec![width, 4], 0.4, 0.0, &mut rng);
        for step in 0..3u32 {
            let per = (rows / seqs).max(1) as u32;
            let slots = (0..rows).map(|r| (r % seqs) as u32).collect();
            let pos = (0..rows)
                .map(|r| {
                    if step == 0 && r < seqs {
                        0
                    } else {
                        step * per + (r / seqs) as u32
                    }
                })
                .collect();
            let x = draw_f32(vec![rows, width], 0.4, 0.0, &mut rng);
            let mut ins = vec![
                x,
                w.clone(),
                Tensor::u32(vec![rows], slots),
                Tensor::u32(vec![rows], pos),
            ];
            if post == "sconv_res" {
                ins.push(draw_f32(vec![rows, width], 0.4, 0.0, &mut rng));
            }
            kr.step(
                &ins,
                [0.99999, 2e-4],
                &format!("d={dil} r={rows} {post} t={step}"),
            );
        }
    }
}

fn dev_knobs(plat: tessera_gpukit::platform::Platform, specs: &[&str]) -> Device {
    tuned(&guess_on(plat, Pins::default()), specs)
}

/// Entry and text of the first step's fixed ROCm source.
fn first_fixed(g: &Graph, sizes: &[(DimName, u64)], dev: &Device) -> (&'static str, &'static str) {
    fixed_rocm(lower(g, 0, sizes, dev).unwrap().steps[0].kernel.source())
}

/// The `ROCM_DELTA_WAVES` define that leads `text`, if any.
fn waves(text: &str) -> Option<&str> {
    text.strip_prefix("#define ROCM_DELTA_WAVES ")?
        .split_once('\n')
        .map(|(v, _)| v)
}

#[test]
fn rocm_delta_knobs() {
    assert_bad_knobs(
        &Device::default(),
        &[
            "rocm_delta_rows:dec_max_rows=17",
            "rocm_delta_rows:waves_per_eu=0",
            "rocm_delta_rows:waves_per_eu=8",
        ],
    );
    let (r3, r4) = (rdna3_platform(), rdna4_platform());
    let dk = |s: &[&str]| dev_knobs(r3.clone(), s);
    let g = ragged_delta(8, [48, 16, 128, 128], 2048);
    let (r8, r9) = (&[(Rows, 8)][..], &[(Rows, 9)][..]);
    let (base_ent, base_txt) = first_fixed(&g, r8, &dk(&[]));
    assert_eq!((base_ent, waves(base_txt)), ("rocm_delta_dec_128", None));

    let dev_dec = dk(&["rocm_delta_rows:dec_max_rows=4"]);
    assert_eq!(first_fixed(&g, r8, &dev_dec).0, "rocm_delta_128");
    assert_eq!(
        first_fixed(&g, &[(Rows, 4)], &dev_dec).0,
        "rocm_delta_dec_128"
    );

    // waves_per_eu scoping, chip clamping and Rows precedence.
    let dev_r3 = dk(&["rocm_delta_rows:waves_per_eu=7,rows=1..8,chip=gfx1151"]);
    let p_r3 = lower(&g, 0, &[(Rows, 8), (PEEK, 1)], &dev_r3).unwrap();
    let c_r3 = p_r3.steps[0].kernel.commit().unwrap();
    assert_eq!(
        waves(fixed_rocm(p_r3.steps[0].kernel.source()).1),
        Some("7")
    );
    assert_eq!(waves(fixed_rocm(c_r3.source()).1), Some("7"));
    assert_eq!(waves(first_fixed(&g, &[(Rows, 16)], &dev_r3).1), None);

    let dims = [8, 2048, 48, 16, 128];
    let g_abs = build_delta(dims, DeltaMode::Static(4, false, false));
    let g_div = build_delta(dims, DeltaMode::Static(4, true, false));
    for (gr, sz, plat, spec, want) in cases![
        (&g, r8, &r4, "rocm_delta_rows:waves_per_eu=7,rows=1..8,chip=gfx1201", Some("5"));
        (&g, r8, &r4, "rocm_delta_rows:waves_per_eu=4,chip=gfx1151", None);
        (&g_abs, &[][..], &r3, "rocm_delta_rows:waves_per_eu=6,rows=4..4,chip=gfx1151", Some("6"));
        (&g_div, r9, &r3, "rocm_delta_rows:waves_per_eu=6,rows=9..9,chip=gfx1151", Some("6"));
        (&g_div, r9, &r3, "rocm_delta_rows:waves_per_eu=6,rows=4..4,chip=gfx1151", None)
    ] {
        let d = dev_knobs(plat.clone(), &[spec]);
        assert_eq!(waves(first_fixed(gr, sz, &d).1), want);
    }

    // Unrelated trailing nodes must not pollute explain knob traces.
    let g_tail = build_delta(dims, DeltaMode::Static(4, false, true));
    let dev_tail = dk(&["rocm_delta_rows:waves_per_eu=7,rows=24576..24576,chip=gfx1151"]);
    let p_tail = lower(&g_tail, 0, &[], &dev_tail).unwrap();
    let d_step = p_tail
        .steps
        .iter()
        .find(|s| s.kernel.name() == "rocm_delta_rows")
        .unwrap();
    assert_eq!(waves(fixed_rocm(d_step.kernel.source()).1), None);
    assert_no_knob(&g_tail, &dev_tail, "rocm_delta_rows", "waves_per_eu", 7);
}

#[test]
fn rocm_conv_knobs() {
    assert_bad_knobs(
        &Device::default(),
        &[
            "rocm_conv_rows:decode_max_rows=65",
            "rocm_conv_rows:warps=0",
            "rocm_conv_rows:warps=9",
        ],
    );
    let (r3, r8, r24, r9) = (
        rdna3_platform(),
        &[(Rows, 8)][..],
        &[(Rows, 24)][..],
        &[(Rows, 9)][..],
    );
    let dk = |s: &[&str]| dev_knobs(r3.clone(), s);
    let check =
        |g: &Graph, sz: &[(DimName, u64)], dev: &Device, n: usize, [a, d, t]: [usize; 3]| {
            let plan = lower(g, 0, sz, dev).unwrap();
            let ls = plan.steps[0].kernel.launches(&plan.steps[0]);
            assert_eq!(plan.steps[0].kernel.name(), "rocm_conv_rows");
            assert_eq!((ls.len(), ls[0].shape), (n, Shape::grid((a, d), t)));
            plan
        };
    let key = |p: &Plan| p.steps[0].kernel.load_key();
    let (g, base_dev) = (conv_graph(8, 1024, 1, "silu"), dk(&[]));
    let base_key = key(&check(&g, r8, &base_dev, 1, [4, 8, 64]));
    let d_w = dk(&["rocm_conv_rows:warps=4,rows=8..8,chip=gfx1151"]);
    let p_w = check(&g, r8, &d_w, 1, [2, 8, 128]);
    assert!(key(&p_w) != base_key && p_w.steps[0].kernel.load(8 * 1024).unwrap().group == 128);
    let d_chip = dk(&["rocm_conv_rows:warps=4,chip=gfx1201"]);
    assert_eq!(key(&low(&g, 8, &d_chip)), base_key);

    let base_24 = check(&g, r24, &base_dev, 2, [1, 2, 256]);
    let dev_d32 = dk(&["rocm_conv_rows:decode_max_rows=32,rows=24..24,chip=gfx1151"]);
    assert_ne!(key(&check(&g, r24, &dev_d32, 1, [4, 8, 64])), key(&base_24));
    let dev_d0 = dk(&["rocm_conv_rows:decode_max_rows=0"]).favoring("rocm_conv1d");
    assert_ne!(key(&check(&g, r8, &dev_d0, 2, [1, 1, 256])), base_key);

    // Plan Rows=9 overrides static rows.
    let g_abs = conv_graph_rows(8, 1024, 1, "silu", Some(4), false);
    let g_div = conv_graph_rows(8, 1024, 1, "silu", Some(4), true);
    for (gr, sz, spec, grid) in cases![
        (&g_abs, &[][..], "rocm_conv_rows:warps=4,rows=4..4,chip=gfx1151", [2, 8, 128]);
        (&g_div, r9, "rocm_conv_rows:warps=4,rows=9..9,chip=gfx1151", [2, 8, 128]);
        (&g_div, r9, "rocm_conv_rows:warps=4,rows=4..4,chip=gfx1151", [4, 8, 64])
    ] {
        check(gr, sz, &dk(&[spec]), 1, grid);
    }
    let g_ws = conv_graph_rows(8, 1024, 1, "w_silu", Some(4), false);
    let dev_ws = dk(&["rocm_conv_rows:warps=8,rows=1024..1024,chip=gfx1151"]);
    let p_ws = lower(&g_ws, 0, &[], &dev_ws).unwrap();
    let st = p_ws
        .steps
        .iter()
        .find(|s| s.kernel.name() == "rocm_conv_rows")
        .unwrap();
    assert_eq!(st.kernel.needs().group_threads, 64);
    assert_no_knob(&g_ws, &dev_ws, "rocm_conv_rows", "warps", 8);
}

#[test]
fn rocm_delta_ng_parity() {
    let (rdna, gpu, mut rng) = (rdna3_platform(), rocm_gpu_setup(), Noise(77));
    for (act, w_form, fuse_ab) in cases![
        (Act::Silu, BF16_FORM, false); (Act::Sigmoid, F32_FORM, false);
        (Act::Silu, BF16_FORM, true); (Act::Sigmoid, F32_FORM, true)
    ] {
        let g = build_delta([4, 64, 8, 4, 128], DeltaMode::Ng(act, fuse_ab));
        let mut pins = Pins::default().pin("norm", w_form);
        if fuse_ab {
            pins = pins.pin("dt_bias", w_form).pin("a_log", w_form);
        }
        let dev = guess_on(rdna.clone(), pins.clone());
        let want_rule = if fuse_ab {
            "rocm_delta_ab"
        } else {
            "rocm_delta_ng"
        };
        for (rows, entry) in [(1, "rocm_delta_ng128"), (45, "rocm_delta_wyng128")] {
            let plan = low(&g, rows, &dev);
            assert_single(&plan, "rocm_delta_ng");
            assert_eq!(plan.steps[0].rule, want_rule);
            assert_eq!(fixed_rocm(plan.steps[0].kernel.source()).0, entry);
            assert!(has_peek(&g, rows, &dev));
        }
        let wy_off =
            dev_knobs(rdna.clone(), &["rocm_delta_rows:wy_ng_fuse=0"]).pinned(pins.clone());
        assert_ne!(low(&g, 45, &wy_off).steps[0].kernel.name(), "rocm_delta_ng");
        let wdev =
            dev_knobs(rdna.clone(), &["rocm_delta_rows:waves_per_eu=2"]).pinned(pins.clone());
        assert_eq!(waves(first_fixed(&g, &[(Rows, 1)], &wdev).1), Some("2"));
        let Some((settings, platform)) = gpu.as_ref() else {
            continue;
        };
        let live_dev = dev_on(platform, pins);
        let specs = [
            (vec![128], 0.2, 0.5),
            (vec![8], 0.5, -0.2),
            (vec![8], 0.4, -1.5),
        ];
        let (w_refs, packed) = pack_specs(&specs[..if fuse_ab { 3 } else { 1 }], w_form, &mut rng);
        for rows in [4usize, 45] {
            let live_plan = low(&g, rows as u64, &live_dev);
            assert_eq!(live_plan.steps.len(), 1);
            let mut kr = KeptRun::new(live_plan, settings, &g, &w_refs, &packed);
            for step in 0..2u32 {
                let mut ins = delta_inputs(rows, [8, 4, 128, 128], &mut rng);
                ins.push(draw_f32(vec![rows, 8, 128], 0.5, 0.0, &mut rng));
                let (slots, pos) = if rows == 4 {
                    (vec![0, 1, 0, 2], vec![step * 2, step, step * 2 + 1, step])
                } else {
                    let s = (0..rows).map(|r| u32::from(r >= 40)).collect();
                    let p = (0..rows)
                        .map(|r| {
                            if r >= 40 {
                                step * 5 + (r - 40) as u32
                            } else {
                                step * 40 + if r == 34 { 33 } else { r as u32 }
                            }
                        })
                        .collect();
                    (s, p)
                };
                ins.extend([Tensor::u32(vec![rows], slots), Tensor::u32(vec![rows], pos)]);
                let tol = [0.9999, if rows == 4 { 1e-3 } else { 2e-3 }];
                kr.step(&ins, tol, &format!("r={rows} ab={fuse_ab} t={step}"));
            }
        }
    }
}

fn build_delta_conv(act: Act, fuse_ab: bool) -> Graph {
    let (seqs, heads, kv, d) = (2u64, 4u64, 2u64, 128u64);
    let m = Model::new(vec![Dim::fixed(Seqs, seqs), Dim::bounded(Rows, 8)]);
    let (r, [sp, pp]) = (DimExpr::from(Rows), slot_ports(&DimExpr::from(Rows)));
    let ports = [
        tok(&r, &[kv * d]),
        tok(&r, &[kv * d]),
        tok(&r, &[heads * d]),
        tok(&r, &[heads]),
        tok(&r, &[heads]),
        tok(&r, &[heads, d]),
        sp,
        pp,
    ];
    let [qx, kx, vx, g, b, z, slots, pos] = m.entry(EntryKind::Step, ports);
    let arm = |name: &str, x: &tessera_trace::Tensor, ch: u64, h: u64, rms: bool| {
        let w_ty = TensorType::new(vec![ch.into(), 4u64.into()], DType::F32);
        let w = m.weight(&[PathSeg::Field(name.into())], w_ty);
        let st_ty = TensorType::new(vec![Seqs.into(), 3u64.into(), ch.into()], DType::F32);
        let st = m.kept(st_ty);
        let y = x
            .conv_rows_dynamic(&w, 1, &st, [&slots, &pos])
            .act(Act::Silu);
        let y = y.reshape(vec![r.clone(), h.into(), d.into()]);
        if rms {
            y.rms(1e-6 / d as f32).scale(128f32.sqrt().recip())
        } else {
            y
        }
    };
    let q = arm("wq", &qx, kv * d, kv, true);
    let k = arm("wk", &kx, kv * d, kv, true);
    let v = arm("wv", &vx, heads * d, heads, false);
    let k_ty = TensorType::new(
        vec![Seqs.into(), heads.into(), d.into(), d.into()],
        DType::F32,
    );
    let kept = m.kept(k_ty);
    let w = Norm::declare(&m, &mut vec![PathSeg::Field("norm".into())], &[d.into()]);
    let (decay, rate) = delta_ab(&m, &g, &b, heads, fuse_ab);
    let d_out = m.delta_rows(0.125, &kept, [&q, &k, &v], [&decay, &rate], [&slots, &pos]);
    let out = d_out.rms_norm(&w, 1e-6).mul(&z.act(act));
    m.finish([(Role::Logits, &out)])
}

#[test]
fn rocm_delta_conv_parity() {
    let (rdna, gpu, mut rng) = (rdna3_platform(), rocm_gpu_setup(), Noise(91));
    let has_dc = |p: &Plan| p.steps.iter().any(|s| s.kernel.name() == "rocm_delta_conv");
    for (act, w_form, fuse_ab) in [
        (Act::Silu, BF16_FORM, true),
        (Act::Sigmoid, F32_FORM, false),
    ] {
        let (g, pins) = (build_delta_conv(act, fuse_ab), Pins::all(w_form));
        let dev = guess_on(rdna.clone(), pins.clone());
        assert_single(&low(&g, 1, &dev), "rocm_delta_conv");
        let off = dev_knobs(rdna.clone(), &["rocm_delta_rows:conv_fuse=0"]).pinned(pins.clone());
        assert!(!has_dc(&low(&g, 1, &off)) && has_dc(&low(&g, 4, &dev)));
        for extra in [vec![(Rows, 17)], vec![(Rows, 1), (PEEK, 1)]] {
            assert!(!has_dc(&lower(&g, 0, &extra, &dev).unwrap()));
        }
        let Some((settings, platform)) = gpu.as_ref() else {
            continue;
        };
        let live_dev = dev_on(platform, pins);
        let specs = [
            (vec![256, 4], 0.3, 0.0),
            (vec![256, 4], 0.3, 0.0),
            (vec![512, 4], 0.3, 0.0),
            (vec![128], 0.2, 0.5),
            (vec![4], 0.5, -0.2),
            (vec![4], 0.4, -1.5),
        ];
        let (w_refs, packed) = pack_specs(&specs[..if fuse_ab { 6 } else { 4 }], w_form, &mut rng);
        let b1: &[(&[u32], &[u32])] = &[(&[0], &[0]), (&[0], &[1]), (&[1], &[0])];
        let b4: &[(&[u32], &[u32])] = &[
            (&[0, 1, 0, 1], &[0, 0, 1, 1]),
            (&[1, 0, 0, 1], &[2, 2, 2, 3]),
        ];
        for (m, batches) in [(1u64, b1), (4, b4)] {
            let live_plan = low(&g, m, &live_dev);
            assert_single(&live_plan, "rocm_delta_conv");
            let mut kr = KeptRun::new(live_plan, settings, &g, &w_refs, &packed);
            let ms = m as usize;
            for &(slots, pos) in batches {
                let ins = vec![
                    draw_f32(vec![ms, 256], 0.4, 0.0, &mut rng),
                    draw_f32(vec![ms, 256], 0.4, 0.0, &mut rng),
                    draw_f32(vec![ms, 512], 0.3, 0.0, &mut rng),
                    draw_f32(vec![ms, 4], 0.2, -0.3, &mut rng),
                    draw_f32(vec![ms, 4], 0.2, 0.3, &mut rng),
                    draw_f32(vec![ms, 4, 128], 0.5, 0.0, &mut rng),
                    Tensor::u32(vec![ms], slots.to_vec()),
                    Tensor::u32(vec![ms], pos.to_vec()),
                ];
                kr.step(&ins, [0.9999, 1e-3], &format!("ab={fuse_ab} m={m}"));
            }
        }
    }
}
