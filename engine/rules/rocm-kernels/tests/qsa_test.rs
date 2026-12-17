//! Selection and GPU parity tests for native ROCm QSA kernels.

use tessera_rocm_kernels as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::{self, Context, Rows, Seqs};
use tessera_graph::{
    DType, Dim, EntryKind, Graph, Pairs, PathSeg, Port, Qsa, QsaMrope, Role, TensorType,
};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Device, Knobs, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_trace::{Model, Norm};

fn build_rocm_qsa(mrope: Option<QsaMrope>) -> Graph {
    let (h, d, bd) = (
        DimName::named("H"),
        DimName::named("D"),
        DimName::named("B"),
    );
    let m = Model::new(vec![
        Dim::fixed(Seqs, 2),
        Dim::bounded(Context, 96),
        Dim::bounded(Rows, 16),
        Dim::fixed(h, 4),
        Dim::fixed(d, 128),
        Dim::fixed(bd, 32),
    ]);
    let mut spec = vec![
        (Role::Tokens, TensorType::new([Rows, h, d], DType::F32)),
        (Role::Tokens, TensorType::new([Rows, d], DType::F32)),
        (Role::Slots, TensorType::new([Rows], DType::U32)),
        (Role::Positions, TensorType::new([Rows], DType::U32)),
    ];
    if mrope.is_some() {
        spec.push((
            Role::Positions,
            TensorType::new(vec![Rows.into(), 3u64.into()], DType::U32),
        ));
    }
    let ports: Vec<Port> = spec
        .into_iter()
        .map(|(role, ty)| Port { role, ty })
        .collect();
    let e = m.entry_many(EntryKind::Step, &ports);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([d], DType::F32),
    );
    let route = [&e[2], &e[3]];
    let k_kept = e[1].append(
        &m.kept(TensorType::new([Seqs, Context, d], DType::F32)),
        route,
    );
    let mr_kept = e.get(4).map(|mr| {
        let ty = TensorType::new(vec![Seqs.into(), Context.into(), 3u64.into()], DType::U32);
        mr.append(&m.kept(ty), route)
    });
    let bk = m.kept(TensorType::new([Seqs, Context, bd], DType::F32));
    let op = Qsa {
        compress: 4,
        budget: 16,
        rotary: 64,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope,
        block_cache: None,
    };
    let ids = m.qsa_rows_mrope_cached(op, [&e[0], &k_kept, &kn], route, mr_kept.as_ref(), &bk);
    m.finish([(Role::Keys, &ids)])
}

fn lcg_f32(shape: Vec<usize>, state: &mut u64) -> Tensor {
    let mut out = Vec::with_capacity(shape.iter().product());
    for _ in 0..out.capacity() {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        out.push((((*state >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.8);
    }
    Tensor::f32(shape, out)
}

#[test]
fn rocm_qsa_parity() {
    let Some(settings) = (picked() == Some(Backend::Rocm))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)))
        .flatten()
    else {
        return;
    };
    let inter = Some(QsaMrope {
        sections: [12, 10, 10],
        interleaved: true,
    });
    for (mrope, rows) in [(None, 4usize), (inter, 4), (inter, 12)] {
        let g = build_rocm_qsa(mrope);
        let dims = [(Context, 48), (Rows, rows as u64)];
        let probe = lower(&g, 0, &dims, &Device::guess(&settings)).unwrap();
        let plat = open(probe, &settings).unwrap().platform();
        let dev = Device::default()
            .on(plat)
            .pinned(Pins::default().kept(F32_FORM));
        let plan = lower(&g, 0, &dims, &dev).unwrap();
        assert!(plan.steps.iter().any(|s| s.rule == "rocm_qsa"));

        let mut seed = 0x95A0_1234u64;
        let kn_t = lcg_f32(vec![128], &mut seed);
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, kn_t.view()).unwrap();
        let mut store = Store::default();

        let steps = if rows == 4 { 16usize } else { 6usize };
        for step in 0..steps {
            let slots: Vec<u32> = (0..rows).map(|r| (r % 2) as u32).collect();
            let pos: Vec<u32> = (0..rows)
                .map(|r| (step * (rows / 2) + r / 2) as u32)
                .collect();
            let mut inputs = vec![
                lcg_f32(vec![rows, 4, 128], &mut seed),
                lcg_f32(vec![rows, 128], &mut seed),
                Tensor::u32(vec![rows], slots),
                Tensor::u32(vec![rows], pos.clone()),
            ];
            if mrope.is_some() {
                let mr: Vec<u32> = pos.iter().flat_map(|&p| [p, p + 1, p + 2]).collect();
                inputs.push(Tensor::u32(vec![rows, 3], mr));
            }
            let want = run_kept(&g, std::slice::from_ref(&kn_t), &mut store, 0, &inputs).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            assert_eq!(
                got.indices().unwrap(),
                want[0].indices().unwrap(),
                "rocm_qsa mismatch mrope={} rows={rows} step={step}",
                mrope.is_some()
            );
        }
    }
}

struct NrCase {
    positions: usize,
    heads: usize,
    width: usize,
    bf16: bool,
    weighted: bool,
    inplace: bool,
    pairs: Pairs,
    turned: Option<u32>,
    theta: f32,
}

fn build_norm_rope(c: &NrCase) -> Graph {
    let h = DimName::named("H");
    let d = DimName::named("D");
    let m = Model::new(vec![
        Dim::bounded(Rows, c.positions as u64),
        Dim::fixed(h, c.heads as u64),
        Dim::fixed(d, c.width as u64),
    ]);
    let ports = [
        Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows, h, d], DType::F32),
        },
        Port {
            role: Role::Positions,
            ty: TensorType::new([Rows], DType::U32),
        },
    ];
    let e = m.entry_many(EntryKind::Step, &ports);
    let x = if c.inplace {
        e[0].scale(1.0)
    } else {
        e[0].clone()
    };
    let normed = if c.weighted {
        let w = m.weight(
            &[PathSeg::Field("norm".into())],
            TensorType::new([d], DType::F32),
        );
        x.rms_norm(&Norm::of(w), 1e-6)
    } else {
        x.rms(1e-6)
    };
    let out = match c.turned {
        Some(t) => normed.rope_part(&e[1], c.theta, c.pairs, t),
        None => normed.rope(&e[1], c.theta, c.pairs),
    };
    m.finish([(Role::Logits, &out)])
}

#[test]
fn rocm_norm_rope_parity() {
    let Some(settings) = (picked() == Some(Backend::Rocm))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Rocm)))
        .flatten()
    else {
        return;
    };
    let cases = [
        (96, 4, 256, true, true, true, Pairs::Halves, None, 1e4),
        (96, 4, 512, true, true, true, Pairs::Halves, None, 1e6),
        (16, 2, 256, true, true, false, Pairs::Halves, Some(64), 1e4),
        (12, 4, 128, false, false, true, Pairs::Halves, None, 1e4),
        (8, 2, 192, true, true, false, Pairs::Adjacent, Some(48), 1e4),
    ];
    let mut seed = 0x524F_5045u64;
    for (idx, &(positions, heads, width, bf16, weighted, inplace, pairs, turned, theta)) in
        cases.iter().enumerate()
    {
        let c = &NrCase {
            positions,
            heads,
            width,
            bf16,
            weighted,
            inplace,
            pairs,
            turned,
            theta,
        };
        let g = build_norm_rope(c);
        let dims = [(Rows, c.positions as u64)];
        let probe = lower(&g, 0, &dims, &Device::guess(&settings)).unwrap();
        let plat = open(probe, &settings).unwrap().platform();
        let form = if c.bf16 { BF16_FORM } else { F32_FORM };
        let mut dev = Device::default().on(plat.clone()).pinned(
            Pins::default()
                .activations(form)
                .outputs(form)
                .pin("norm", form),
        );
        if idx == 1 {
            let mut otf = Knobs::default();
            otf.parse("rocm_norm_rope:otf_min_pos=64").unwrap();
            dev.set_knobs(&otf);
        }
        let plan = lower(&g, 0, &dims, &dev).unwrap();
        assert!(
            plan.steps.iter().any(|s| s.rule == "rocm_norm_rope"),
            "case {idx} did not select rocm_norm_rope"
        );
        if idx == 0 {
            let mut off = Knobs::default();
            off.parse("rocm_norm_rope:enable=0").unwrap();
            let mut dev_off = dev.clone();
            dev_off.set_knobs(&off);
            let plan_off = lower(&g, 0, &dims, &dev_off).unwrap();
            assert!(
                !plan_off.steps.iter().any(|s| s.rule == "rocm_norm_rope"),
                "enable=0 did not disable rocm_norm_rope"
            );
        }

        let x_t = lcg_f32(vec![c.positions, c.heads, c.width], &mut seed);
        let pos: Vec<u32> = (0..c.positions)
            .map(|i| {
                if i == c.positions - 1 {
                    4095
                } else {
                    (i * 17) as u32
                }
            })
            .collect();
        let pos_t = Tensor::u32(vec![c.positions], pos);
        let mut weights = Vec::new();
        let mut runner = open(plan, &settings).unwrap();
        if c.weighted {
            let w_t = lcg_f32(vec![c.width], &mut seed);
            runner.load(0, w_t.view()).unwrap();
            weights.push(w_t);
        }
        let inputs = [x_t, pos_t];
        let want = run(&g, &weights, 0, &inputs).unwrap().remove(0);
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let a = got.into_f32().unwrap();
        let b = want.into_f32().unwrap();
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_abs = 0.0f32;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
            max_abs = max_abs.max((x - y).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        let min_cos = if c.bf16 { 0.9999 } else { 0.999999 };
        let tol = if c.bf16 { 0.05 } else { 5e-4 };
        assert!(
            cos >= min_cos && max_abs <= tol,
            "case {idx} parity failed: cos={cos:.7} max_abs={max_abs:.6}"
        );
    }
}
