//! Verifies fused per-head norm, RoPE, and kept-cache scatter.

use tessera_fused as _;
use tessera_rule_cases::testing::scope;
use tessera_rules as _;

use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{DType, Dim, DimExpr, Graph, Pairs, Role, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM, Load as Stored, NVFP4_FORM};
use tessera_lower::{Compute, Device, Limits, Pins, Platform, View, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Mask, Model, Norm, Port, Qsa, Vector};

#[derive(Clone, Copy)]
enum Mode {
    L2Clip,
    BareRms,
    TurnedRms(u32),
    WeightedRms(Option<Pairs>),
    QkvWeighted(Option<Pairs>),
    ZeroCenteredPartial { rotary: u64 },
    QkvZeroCenteredPartial { rotary: u64, strided_q: bool },
    QkvMropePartial { rotary: u64, sections: [u32; 3] },
    QkvScaledBareRms(Option<Pairs>, f32),
}

impl Mode {
    /// Norm weight inputs.
    fn weights(self) -> usize {
        match self {
            Mode::QkvWeighted(_)
            | Mode::QkvZeroCenteredPartial { .. }
            | Mode::QkvMropePartial { .. } => 2,
            Mode::WeightedRms(_) | Mode::TurnedRms(_) | Mode::ZeroCenteredPartial { .. } => 1,
            Mode::L2Clip | Mode::BareRms | Mode::QkvScaledBareRms(..) => 0,
        }
    }

    /// Q rows hold two head widths.
    fn wide_q(self) -> bool {
        matches!(
            self,
            Mode::QkvZeroCenteredPartial {
                strided_q: true,
                ..
            } | Mode::QkvMropePartial { .. }
        )
    }
}

fn zc_norm(
    x: &tessera_trace::Tensor,
    gain: tessera_trace::Tensor,
    eps: f32,
) -> tessera_trace::Tensor {
    let r = x.rms(eps);
    r.add(&r.mul_vector(&Vector::of(gain)))
}

fn partial_rope(
    x: tessera_trace::Tensor,
    pos: &tessera_trace::Tensor,
    dim: u64,
    rotary: u64,
    mrope: Option<[u32; 3]>,
) -> tessera_trace::Tensor {
    let turn = |t: tessera_trace::Tensor| match mrope {
        Some(sec) => t.mrope_pairs(pos, 1_000_000.0, sec, true, Pairs::Halves),
        None => t.rope(pos, 1_000_000.0, Pairs::Halves),
    };
    if rotary == dim {
        return turn(x);
    }
    let axis = x.ty().rank() as u32 - 1;
    let front = x.slice(axis, 0u64, rotary);
    let back = x.slice(axis, rotary, dim - rotary);
    turn(front).concat(&back)
}

fn scatter_graph(q_heads: u64, heads: u64, dim: u64, window: Option<u64>, mode: Mode) -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, 32),
        Dim::fixed(Heads, q_heads),
        Dim::fixed(KvHeads, heads),
        Dim::fixed(HeadDim, dim),
        Dim::bounded(Rows, 32),
    ]);
    let q_dim_expr = match mode.wide_q() {
        true => DimExpr::from(HeadDim) * 2u64,
        false => DimExpr::from(HeadDim),
    };
    let q_tok = Port {
        role: Role::Tokens,
        ty: TensorType::new(vec![Rows.into(), Heads.into(), q_dim_expr], DType::F32),
    };
    let tok = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, KvHeads, HeadDim], DType::F32),
    };
    let id = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (keys, vals) = (m.kept(kept.clone()), m.kept(kept));
    let w_port = Port {
        role: Role::Tokens,
        ty: TensorType::new([HeadDim], DType::F32),
    };
    let mut ports = vec![q_tok, tok.clone(), tok];
    let w_n = mode.weights();
    for _ in 0..w_n {
        ports.push(w_port.clone());
    }
    ports.push(id(Role::Slots));
    ports.push(id(Role::Positions));
    if matches!(mode, Mode::QkvMropePartial { .. }) {
        ports.push(Port {
            role: Role::Positions,
            ty: TensorType::new(vec![Rows.into(), DimExpr::from(3u64)], DType::U32),
        });
    }
    let ins = m.entry_many(EntryKind::Step, &ports);
    let (q_in, k_in, v_in) = (ins[0].clone(), ins[1].clone(), ins[2].clone());
    let (slots, pos) = (ins[3 + w_n].clone(), ins[4 + w_n].clone());
    let (q, k_ready, v_ready) = match mode {
        Mode::TurnedRms(turned) => {
            let normed = k_in.rms_norm(&Norm::of(ins[3].clone()), 1e-6);
            (
                q_in,
                normed.rope_part(&pos, 1_000_000.0, Pairs::Halves, turned),
                v_in,
            )
        }
        Mode::WeightedRms(pairs) => {
            let normed = k_in.rms_norm(&Norm::of(ins[3].clone()), 1e-6);
            let k_ready = match pairs {
                Some(p) => normed.rope(&pos, 1_000_000.0, p),
                None => normed,
            };
            (q_in, k_ready, v_in)
        }
        Mode::QkvWeighted(pairs) => {
            let qn = q_in.rms_norm(&Norm::of(ins[3].clone()), 1e-6);
            let kn = k_in.rms_norm(&Norm::of(ins[4].clone()), 1e-6);
            let (q_ready, k_ready) = match pairs {
                Some(p) => (qn.rope(&pos, 1_000_000.0, p), kn.rope(&pos, 1_000_000.0, p)),
                None => (qn, kn),
            };
            (q_ready, k_ready, v_in)
        }
        Mode::ZeroCenteredPartial { rotary } => {
            let kn = zc_norm(&k_in, ins[3].clone(), 1e-6);
            (q_in, partial_rope(kn, &pos, dim, rotary, None), v_in)
        }
        Mode::QkvZeroCenteredPartial { rotary, strided_q } => {
            let q_src = if strided_q {
                q_in.slice(2, 0u64, HeadDim)
            } else {
                q_in
            };
            let qn = zc_norm(&q_src, ins[3].clone(), 1e-6);
            let kn = zc_norm(&k_in, ins[4].clone(), 1e-6);
            (
                partial_rope(qn, &pos, dim, rotary, None),
                partial_rope(kn, &pos, dim, rotary, None),
                v_in,
            )
        }
        Mode::QkvMropePartial { rotary, sections } => {
            let qn = zc_norm(&q_in.slice(2, 0u64, HeadDim), ins[3].clone(), 1e-6);
            let kn = zc_norm(&k_in, ins[4].clone(), 1e-6);
            let mr = &ins[5 + w_n];
            (
                partial_rope(qn, mr, dim, rotary, Some(sections)),
                partial_rope(kn, mr, dim, rotary, Some(sections)),
                v_in,
            )
        }
        Mode::QkvScaledBareRms(pairs, q_scale) => {
            let qn = q_in.rms(1e-6).scale(q_scale);
            let kn = k_in.rms(1e-6);
            let (q_ready, k_ready) = match pairs {
                Some(p) => (qn.rope(&pos, 1_000_000.0, p), kn.rope(&pos, 1_000_000.0, p)),
                None => (qn, kn),
            };
            (q_ready, k_ready, v_in)
        }
        Mode::L2Clip | Mode::BareRms => {
            let k_ready = match mode {
                Mode::L2Clip => k_in.l2_clip(4.0, 1e-6),
                Mode::BareRms => k_in.rms(1e-6),
                _ => unreachable!(),
            };
            (q_in, k_ready, v_in.rms(1e-6))
        }
    };
    let by = [&slots, &pos];
    let (k_app, v_app) = (k_ready.append(&keys, by), v_ready.append(&vals, by));
    let mask = window.map_or(Mask::Causal, Mask::Back);
    let out = m.attend_rows(mask, 0.125, [&q, &k_app, &v_app], by, None);
    m.finish([(Role::Logits, &out)])
}

/// A mock GPU platform on assumed limits.
fn gpu(backend: &str, arch: &str, units: usize, bandwidth: f64) -> Platform {
    let mut p = Platform::assumed(Limits::assumed());
    (p.backend, p.arch, p.units, p.bandwidth) = (backend.into(), arch.into(), units, bandwidth);
    p
}

fn sm_120() -> Platform {
    gpu("cuda", "sm_120", 170, 1792e9)
}

type Forms<'a> = &'a [(&'static dyn Stored, &'static dyn Stored, f32)];

fn verify_case(
    spec: ([usize; 3], Option<u64>, bool),
    mode: Mode,
    expect: &str,
    batches: &[(Vec<u32>, Vec<u32>)],
    forms: Forms<'_>,
    draws: &mut Noise,
) {
    let ([q_heads, heads, dim], window, vec_one) = spec;
    let g = scatter_graph(q_heads as u64, heads as u64, dim as u64, window, mode);
    let q_dim = if mode.wide_q() { dim * 2 } else { dim };
    let weights: Vec<Tensor> = (0..mode.weights())
        .map(|_| {
            Tensor::f32(
                vec![dim],
                (0..dim).map(|_| 0.5 + draws.draw() * 0.2).collect(),
            )
        })
        .collect();
    let (q_elems, elems) = (q_heads * q_dim, heads * dim);
    for settings in runs() {
        for &(x_f, kv_f, tol) in forms {
            let mut store = Store::default();
            let mut runner: Option<Box<dyn Run>> = None;
            for (slots, pos) in batches {
                let n = slots.len();
                let mut inputs = vec![
                    Tensor::f32(
                        vec![n, q_heads, q_dim],
                        (0..n * q_elems).map(|_| draws.draw()).collect(),
                    ),
                    Tensor::f32(
                        vec![n, heads, dim],
                        (0..n * elems).map(|_| draws.draw()).collect(),
                    ),
                    Tensor::f32(
                        vec![n, heads, dim],
                        (0..n * elems).map(|_| draws.draw()).collect(),
                    ),
                ];
                inputs.extend(weights.iter().cloned());
                inputs.push(Tensor::u32(vec![n], slots.clone()));
                inputs.push(Tensor::u32(vec![n], pos.clone()));
                if matches!(mode, Mode::QkvMropePartial { .. }) {
                    let coords: Vec<u32> =
                        pos.iter().flat_map(|&p| [p, p + 3, p * 2 + 1]).collect();
                    inputs.push(Tensor::u32(vec![n, 3], coords));
                }
                let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
                let mut dev = Device::guess(&settings)
                    .with_compute(Compute::Exact)
                    .pinned(Pins::all(x_f).kept(kv_f))
                    .favoring("kv_norm_scatter");
                if vec_one {
                    dev.knobs.parse("kv_norm_scatter:vec=1").unwrap();
                }
                let plan = lower(&g, 0, &[(Context, 32), (Rows, n as u64)], &dev).unwrap();
                if settings.gpu().is_some() {
                    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                    assert!(names.contains(&expect), "expected {expect} in {names:?}");
                }
                if let Some(r) = runner.as_mut() {
                    r.replan(&plan).unwrap();
                } else {
                    runner = Some(open(plan, &settings).unwrap());
                }
                let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
                let got = runner.as_mut().unwrap().run(&views).unwrap().remove(0);
                let off = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                assert!(off < tol, "expect={expect} n={n}: off {off:e}");
            }
        }
    }
}

#[test]
fn kv_norm_scatter_matches() {
    let mut draws = Noise(73);
    let bs = [
        (vec![0; 10], (0..10).collect()),
        (vec![0, 0, 0, 1, 1, 1, 1], vec![10, 11, 12, 0, 1, 2, 3]),
        // The last of repeated rows keeps the row.
        (vec![0, 0, 0, 0], vec![13, 14, 14, 14]),
    ];
    let fs: Forms<'_> = &[(F32_FORM, F32_FORM, 1e-3)];
    for (win, mode, expect) in [
        (None, Mode::L2Clip, "l2_clip_scatter"),
        (Some(12), Mode::L2Clip, "l2_clip_scatter"),
        (Some(12), Mode::BareRms, "rms_scatter"),
    ] {
        verify_case(
            ([4, 4, 64], win, win.is_some()),
            mode,
            expect,
            &bs,
            fs,
            &mut draws,
        );
    }
    let n = "kv_norm_scatter";
    let mut d = Device::default().favoring(n);
    d.platform.limits.lanes = 32;
    let g = scatter_graph(4, 4, 128, Some(12), Mode::BareRms);
    let ds = [(Context, 32), (Rows, 16)];
    let [h, m] = scope::pair(g, 2, &ds, &d, "kv_norm_scatter:vec=1");
    let tr = |p| scope::step(p, n).kernel.load(0).unwrap().trips;
    assert_eq!((tr(&h), tr(&m)), (4.0, 1.0));
}

#[test]
fn kv_rope_scatter_matches() {
    use Mode::{QkvWeighted as Qkv, WeightedRms as Rms};
    use Pairs::{Adjacent as Adj, Halves as Hlv};
    let mut draws = Noise(91);
    let bs = [(vec![0; 6], (0..6).collect()), (vec![0, 1], vec![6, 0])];
    let fs: Forms<'_> = &[(F32_FORM, F32_FORM, 5e-3), (BF16_FORM, FP8_FORM, 8e-2)];
    for (qh, win, mode, expect) in [
        (2, None, Rms(None), "rms_scatter"),
        (2, Some(12), Rms(Some(Adj)), "rms_rope_scatter"),
        (2, None, Rms(Some(Hlv)), "rms_rope_scatter"),
        (8, None, Qkv(None), "qkv_norm_scatter"),
        (8, Some(12), Qkv(Some(Adj)), "qkv_rope_scatter"),
        (8, None, Qkv(Some(Hlv)), "qkv_rope_scatter"),
    ] {
        verify_case(
            ([qh, 2, 128], win, false),
            mode,
            expect,
            &bs,
            fs,
            &mut draws,
        );
    }
}

#[test]
fn kv_scaled_q_matches() {
    use Mode::QkvScaledBareRms as Qsb;
    use Pairs::Halves as Hlv;
    let mut draws = Noise(113);
    let bs = [(vec![0; 6], (0..6).collect()), (vec![0, 1], vec![6, 0])];
    let fs: Forms<'_> = &[(F32_FORM, F32_FORM, 1e-4), (BF16_FORM, BF16_FORM, 2e-2)];
    for (win, mode, expect) in [
        (Some(12), Qsb(Some(Hlv), 3.87), "qkv_rope_scatter"),
        (None, Qsb(None, 3.87), "qkv_norm_scatter"),
        (Some(12), Qsb(Some(Hlv), -2.5), "qkv_rope_scatter"),
        (None, Qsb(None, -2.5), "qkv_norm_scatter"),
    ] {
        verify_case(([8, 2, 128], win, false), mode, expect, &bs, fs, &mut draws);
    }
    // Shared Q norm is a root and must not fuse.
    let m = Model::new(vec![
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, 32),
        Dim::fixed(Heads, 8),
        Dim::fixed(KvHeads, 2),
        Dim::fixed(HeadDim, 128),
        Dim::bounded(Rows, 32),
    ]);
    let kept = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (keys, vals) = (m.kept(kept.clone()), m.kept(kept.clone()));
    let (keys1, vals1) = (m.kept(kept.clone()), m.kept(kept));
    let tp = |h| Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, h, HeadDim], DType::F32),
    };
    let up = |role| Port {
        role,
        ty: TensorType::new([Rows], DType::U32),
    };
    let ins = m.entry_many(
        EntryKind::Step,
        &[
            tp(Heads),
            tp(KvHeads),
            tp(KvHeads),
            up(Role::Slots),
            up(Role::Positions),
        ],
    );
    let (q_in, k_in, v_in, slots, pos) = (&ins[0], &ins[1], &ins[2], &ins[3], &ins[4]);
    let shared = q_in.rms(1e-6);
    let q = shared.scale(3.87).rope(pos, 1_000_000.0, Hlv);
    let k_ready = k_in.rms(1e-6).rope(pos, 1_000_000.0, Hlv);
    let by = [slots, pos];
    let (k_app, v_app) = (k_ready.append(&keys, by), v_in.append(&vals, by));
    let out = m.attend_rows(Mask::Back(11), 0.125, [&q, &k_app, &v_app], by, None);
    let echo = shared.add(&shared);
    let qr = q_in
        .rms(1e-6)
        .scale(3.87)
        .reshape(vec![Rows.into(), 16u64.into(), 64u64.into()])
        .rope(pos, 1e6, Hlv)
        .reshape(vec![Rows.into(), 8u64.into(), 128u64.into()]);
    let kr = k_in.rms(1e-6).rope(pos, 1e6, Hlv);
    let (ka, va) = (kr.append(&keys1, by), v_in.append(&vals1, by));
    let o1 = m.attend_rows(Mask::Back(11), 0.125, [&qr, &ka, &va], by, None);
    let g = m.finish([
        (Role::Logits, &out),
        (Role::Logits, &echo),
        (Role::Logits, &o1),
    ]);
    let dev = Device::default()
        .on(sm_120())
        .pinned(Pins::all(F32_FORM))
        .favoring("kv_norm_scatter");
    let plan = lower(&g, 0, &[(Context, 32), (Rows, 4)], &dev).unwrap();
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(
        !names.contains(&"qkv_rope_scatter"),
        "shared norm fused: {names:?}"
    );
    for (win, mode, expect) in [
        (Some(12), Qsb(Some(Hlv), 1e36), "qkv_rope_scatter"),
        (None, Qsb(None, 1e36), "qkv_norm_scatter"),
    ] {
        let g2 = scatter_graph(8, 2, 128, win, mode);
        let dev = Device::guess(&host()).favoring("kv_norm_scatter");
        let pl2 = lower(&g2, 0, &[(Context, 32), (Rows, 4)], &dev).unwrap();
        let n2: Vec<_> = pl2.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(n2.contains(&expect), "M2: {n2:?}");
        assert!(pl2.steps.iter().any(|s| s.kernel.entry().ends_with("_v2")));
        let inputs = [
            Tensor::f32(vec![4, 8, 128], vec![1e-4; 4 * 8 * 128]),
            Tensor::f32(vec![4, 2, 128], vec![0.5; 4 * 2 * 128]),
            Tensor::f32(vec![4, 2, 128], vec![0.25; 4 * 2 * 128]),
            Tensor::u32(vec![4], vec![0; 4]),
            Tensor::u32(vec![4], vec![0, 1, 2, 3]),
        ];
        let mut store = Store::default();
        let want = run_kept(&g2, &[], &mut store, 0, &inputs).unwrap();
        let mut runner = open(pl2, &host()).unwrap();
        let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        assert!(got.floats().unwrap().iter().all(|v| v.is_finite()));
        assert!(max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap()) < 1e-4);
    }
}

#[test]
fn kv_partial_rope_matches() {
    use Mode::{QkvMropePartial as Qmr, QkvZeroCenteredPartial as Qzp, ZeroCenteredPartial as Zp};
    let mut draws = Noise(107);
    let bs = [(vec![0; 4], (0..4).collect()), (vec![0, 1], vec![4, 0])];
    let fs: Forms<'_> = &[
        (F32_FORM, F32_FORM, 5e-3),
        (BF16_FORM, BF16_FORM, 2e-2),
        (BF16_FORM, FP8_FORM, 2e-1),
    ];
    for (qh, dim, mode, expect) in [
        (4, 256, Zp { rotary: 64 }, "rms_rope_scatter"),
        (
            8,
            256,
            Qzp {
                rotary: 64,
                strided_q: true,
            },
            "qkv_rope_scatter",
        ),
        (
            4,
            256,
            Qzp {
                rotary: 256,
                strided_q: false,
            },
            "qkv_rope_scatter",
        ),
        (
            8,
            256,
            Qmr {
                rotary: 64,
                sections: [11, 11, 10],
            },
            "qkv_rope_scatter",
        ),
    ] {
        verify_case(
            ([qh, 2, dim], None, false),
            mode,
            expect,
            &bs,
            fs,
            &mut draws,
        );
    }
    // Verify default lowering picks qkv_rope_scatter on CUDA and ROCm int4/nvfp4.
    let mode = Qmr {
        rotary: 64,
        sections: [11, 11, 10],
    };
    let g = scatter_graph(16, 2, 256, None, mode);
    let (cuda, rocm) = (sm_120(), gpu("rocm", "gfx1151", 40, 256e9));
    for (p, kv, want_f) in [
        (&cuda, BF16_FORM, "bf16"),
        (&cuda, NVFP4_FORM, "nvfp4_g16"),
        (&rocm, INT4_FORM, "int4_g32"),
        (&rocm, NVFP4_FORM, "nvfp4_g16"),
    ] {
        let dev = Device::default()
            .on(p.clone())
            .pinned(Pins::all(BF16_FORM).activations(F32_FORM).kept(kv));
        let plan = lower(&g, 0, &[(Context, 32), (Rows, 1)], &dev).unwrap();
        let scatter = plan
            .steps
            .iter()
            .find(|s| s.kernel.name() == "qkv_rope_scatter" && s.write.form.name() == want_f)
            .unwrap_or_else(|| panic!("missing qkv_rope_scatter for {}/{want_f}", p.backend));
        let has_wht = matches!(
            scatter.kernel.source(),
            tessera_lower::Source::Made(body) if body.entry.contains("_wht_")
        );
        assert_eq!(
            has_wht,
            want_f == "int4_g32",
            "{}/{want_f} _wht mismatch",
            p.backend
        );
        assert_eq!(
            plan.steps.iter().any(|s| s.kernel.name() == "hadamard"),
            want_f == "int4_g32",
            "{}/{want_f} output hadamard mismatch",
            p.backend
        );
    }
    if let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) {
        for kv in [INT4_FORM, NVFP4_FORM] {
            if kv.name() == "int4" && settings.gpu() != Some(tessera_gpukit::backend::Backend::Rocm)
            {
                continue;
            }
            let fdev = Device::guess(&settings)
                .with_compute(Compute::Exact)
                .pinned(Pins::all(F32_FORM).kept(kv))
                .favoring("kv_norm_scatter");
            let fplan = lower(&g, 0, &[(Context, 32), (Rows, 4)], &fdev).unwrap();
            let uplan = lower(
                &g,
                0,
                &[(Context, 32), (Rows, 4)],
                &fdev.without("kv_norm_scatter"),
            )
            .unwrap();
            let (mut fr, mut ur) = (
                open(fplan, &settings).unwrap(),
                open(uplan, &settings).unwrap(),
            );
            let mut mk = |s: &[usize], k: f32| {
                Tensor::f32(
                    s.to_vec(),
                    (0..s.iter().product()).map(|_| k * draws.draw()).collect(),
                )
            };
            let ins = [
                mk(&[4, 16, 512], 1.0),
                mk(&[4, 2, 256], 1.0),
                mk(&[4, 2, 256], 1.0),
                mk(&[256], 0.1),
                mk(&[256], 0.1),
                Tensor::u32(vec![4], vec![0, 0, 1, 1]),
                Tensor::u32(vec![4], vec![0, 1, 0, 1]),
                Tensor::u32(vec![4, 3], vec![0, 3, 1, 1, 4, 3, 0, 3, 1, 1, 4, 3]),
            ];
            let views: Vec<View> = ins.iter().map(Tensor::view).collect();
            let off = max_abs_diff(
                fr.run(&views).unwrap().remove(0).floats().unwrap(),
                ur.run(&views).unwrap().remove(0).floats().unwrap(),
            );
            assert!(off < 1e-4, "{} fused vs unfused off={off:e}", kv.name());
        }
    }
}

fn qsa_indexer_graph() -> Graph {
    let m = Model::new(vec![
        Dim::fixed(Seqs, 4),
        Dim::bounded(Context, 32),
        Dim::bounded(Rows, 8),
    ]);
    let idx_kept = m.kept(TensorType::new(
        vec![DimExpr::from(Seqs), Context.into(), 128u64.into()],
        DType::F32,
    ));
    let tp = |d: Vec<DimExpr>| Port {
        role: Role::Tokens,
        ty: TensorType::new(d, DType::F32),
    };
    let ins = m.entry_many(
        EntryKind::Step,
        &[
            tp(vec![Rows.into(), 640u64.into()]),
            tp(vec![128u64.into()]),
            tp(vec![128u64.into()]),
            Port {
                role: Role::Slots,
                ty: TensorType::new([Rows], DType::U32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new([Rows], DType::U32),
            },
            Port {
                role: Role::Positions,
                ty: TensorType::new(vec![Rows.into(), 3u64.into()], DType::U32),
            },
        ],
    );
    let (qk, q_w, k_w, slots, pos, mrope) = (&ins[0], &ins[1], &ins[2], &ins[3], &ins[4], &ins[5]);
    let q_raw =
        qk.slice(1, 0u64, 512u64)
            .reshape(vec![DimExpr::from(Rows), 4u64.into(), 128u64.into()]);
    let qr = q_raw.rms(1e-6);
    let qn = qr.add(&qr.mul(q_w));
    let q_rot = qn
        .slice(2, 0u64, 64u64)
        .mrope(mrope, 10_000.0, [11, 11, 10], true);
    let q_nope = qn.slice(2, 64u64, 64u64);
    let q_idx = q_rot.concat(&q_nope);
    let k_app = qk.slice(1, 512u64, 128u64).append(&idx_kept, [slots, pos]);
    let op = Qsa {
        compress: 4,
        budget: 4,
        rotary: 64,
        theta: 10_000.0,
        eps: 1e-6,
        ragged: false,
        mrope: None,
        block_cache: None,
    };
    let picks = m.qsa_rows_mrope(op, [&q_idx, &k_app, k_w], [slots, pos], None);
    let q_echo = q_idx.add(&q_idx);
    m.finish([(Role::Logits, &q_echo), (Role::Picks, &picks)])
}

#[test]
fn qsa_qk_scatter_matches() {
    let g = qsa_indexer_graph();
    let dev = Device::default()
        .on(sm_120())
        .pinned(Pins::all(BF16_FORM).activations(F32_FORM).kept(BF16_FORM));
    let has_qk = |p: &tessera_lower::Plan| {
        p.steps
            .iter()
            .any(|s| s.kernel.entry().starts_with("plan_qk_rope_half_scatter"))
    };
    assert!(has_qk(
        &lower(&g, 0, &[(Context, 32), (Rows, 1)], &dev).unwrap()
    ));

    let mut draws = Noise(0x05A9_4128);
    let mut mk_w = || {
        Tensor::f32(
            vec![128],
            (0..128).map(|_| 0.4 + draws.draw() * 0.2).collect(),
        )
    };
    let (q_w, k_w) = (mk_w(), mk_w());
    let batches = [
        (vec![0u32, 0, 0], vec![0u32, 1, 2]),
        (vec![0u32], vec![3u32]),
        (vec![1u32, 0], vec![0u32, 4]),
    ];
    for settings in runs() {
        let mut store = Store::default();
        let mut runner: Option<Box<dyn Run>> = None;
        for (slots, pos) in &batches {
            let n = slots.len();
            let qk = Tensor::f32(vec![n, 640], (0..n * 640).map(|_| draws.draw()).collect());
            let coords: Vec<u32> = pos.iter().flat_map(|&p| [p, p + 2, 1]).collect();
            let inputs = vec![
                qk,
                q_w.clone(),
                k_w.clone(),
                Tensor::u32(vec![n], slots.clone()),
                Tensor::u32(vec![n], pos.clone()),
                Tensor::u32(vec![n, 3], coords),
            ];
            let want = run_kept(&g, &[], &mut store, 0, &inputs).unwrap();
            let dev = Device::guess(&settings)
                .with_compute(Compute::Exact)
                .pinned(Pins::all(F32_FORM).kept(F32_FORM));
            let plan = lower(&g, 0, &[(Context, 32), (Rows, n as u64)], &dev).unwrap();
            assert!(settings.gpu().is_none() || has_qk(&plan));
            if let Some(r) = runner.as_mut() {
                r.replan(&plan).unwrap();
            } else {
                runner = Some(open(plan, &settings).unwrap());
            }
            let views: Vec<View> = inputs.iter().map(Tensor::view).collect();
            let got = runner.as_mut().unwrap().run(&views).unwrap();
            let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
            assert!(diff < 1e-4, "q_idx mismatch n={n}: diff={diff:e}");
            assert_eq!(got[1].indices().unwrap(), want[1].indices().unwrap());
        }
    }
}

#[test]
fn kv_d512_matches() {
    let (cuda, bf, fp, f3, n4) = (sm_120(), BF16_FORM, FP8_FORM, F32_FORM, NVFP4_FORM);
    let (mut draws, bs) = (Noise(0x512c_4a11), [(vec![0, 0, 1, 1], vec![0, 1, 0, 1])]);
    let (rp, qk) = ("rms_rope_scatter", "qkv_rope_scatter");
    let mut run = |mode, kv, expect, rkv, tol| {
        let g = scatter_graph(8, 2, 512, None, mode);
        let d = Device::default()
            .on(cuda.clone())
            .pinned(Pins::all(bf).activations(f3).kept(kv));
        let p = lower(&g, 0, &[(Context, 32), (Rows, 4)], &d).unwrap();
        let st = p.steps.iter().find(|s| s.kernel.name() == expect).unwrap();
        assert!(st.kernel.entry().contains("_c4"), "{}", st.kernel.entry());
        verify_case(
            ([8, 2, 512], None, false),
            mode,
            expect,
            &bs,
            &[(f3, rkv, tol)],
            &mut draws,
        );
    };
    run(Mode::TurnedRms(64), bf, rp, f3, 1e-4);
    run(Mode::WeightedRms(Some(Pairs::Halves)), fp, rp, bf, 2e-2);
    run(Mode::WeightedRms(Some(Pairs::Adjacent)), bf, rp, f3, 1e-4);
    run(Mode::ZeroCenteredPartial { rotary: 256 }, bf, rp, f3, 1e-4);
    run(Mode::QkvWeighted(Some(Pairs::Halves)), bf, qk, f3, 1e-4);
    run(Mode::BareRms, n4, "rms_scatter", f3, 1e-4);
}
