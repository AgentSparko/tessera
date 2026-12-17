use tessera_graph::{
    DType, Dim, DimExpr, DualAttend, EntryKind, Graph, PoolKv, Port, Role, Size, SparseIndex,
    TensorType,
};
use tessera_hca as _;
use tessera_interp::Tensor;
use tessera_lower::form::F32_FORM;
use tessera_lower::{Device, Pins, lower};
use tessera_run::{Run, open};
use tessera_run_device::testing::runs;
use tessera_trace::DimName::{self, Context, HeadDim, Heads, Rows, Seqs};
use tessera_trace::{Model, PathSeg};

const IH: DimName = DimName::named("Ih");
const ID: DimName = DimName::named("Id");
const POOL_R: DimName = DimName::named("PoolR");
const CD: DimName = DimName::named("Cd");
const KD: DimName = DimName::named("Kd");

fn fill(n: usize, m: usize, o: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * m + 11) % 31) as f32 - 15.0) * 0.07 + o)
        .collect()
}

fn p(d: impl Into<tessera_graph::Shape>, dt: DType) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(d, dt),
    }
}

fn build(ragged: bool, ratio: usize) -> (Graph, Vec<Tensor>) {
    let (seqs, ctx, heads, hd, ih, id) = (2usize, 12usize, 4usize, 16usize, 4usize, 8usize);
    let ws = vec![
        Tensor::f32(vec![hd], fill(hd, 13, 1.0)),
        Tensor::f32(vec![heads], fill(heads, 7, 0.0)),
    ];
    let mut dims = vec![
        Dim {
            name: Seqs,
            size: Size::Fixed(seqs as u64),
        },
        Dim {
            name: Context,
            size: if ragged {
                Size::Bounded(ctx as u64)
            } else {
                Size::Fixed(ctx as u64)
            },
        },
        Dim {
            name: Heads,
            size: Size::Fixed(heads as u64),
        },
        Dim {
            name: HeadDim,
            size: Size::Fixed(hd as u64),
        },
        Dim {
            name: IH,
            size: Size::Fixed(ih as u64),
        },
        Dim {
            name: ID,
            size: Size::Fixed(id as u64),
        },
        Dim {
            name: POOL_R,
            size: Size::Fixed((2 * ratio) as u64),
        },
        Dim {
            name: CD,
            size: Size::Fixed((hd / ratio) as u64),
        },
        Dim {
            name: KD,
            size: Size::Fixed((id / ratio) as u64),
        },
    ];
    if ragged {
        dims.push(Dim {
            name: Rows,
            size: Size::Bounded((seqs * ctx) as u64),
        });
    }
    let m = Model::new(dims);
    let norm = m.weight(
        &[PathSeg::Field("norm".into())],
        TensorType::new([HeadDim], DType::F32),
    );
    let sinks = m.weight(
        &[PathSeg::Field("sinks".into())],
        TensorType::new([Heads], DType::F32),
    );
    let pcfg = PoolKv {
        ratio: ratio as u32,
        eps: 1e-6,
        state: None,
    };
    let scfg1 = SparseIndex {
        ratio: ratio as u32,
        topk: 3,
        cand_topk: 0,
        block_size: 2,
        cand_off: 0,
        has_cand: false,
        ragged,
    };
    let dcfg = DualAttend {
        window: 4,
        ratio: ratio as u32,
        scale: 0.25,
        topk: 3,
        ragged,
    };
    let out = if !ragged {
        let f = |s: Vec<DimExpr>| p(s, DType::F32);
        let ins = [
            f(vec![
                Seqs.into(),
                Context.into(),
                Heads.into(),
                HeadDim.into(),
            ]),
            f(vec![
                Seqs.into(),
                Context.into(),
                1u64.into(),
                HeadDim.into(),
            ]),
            f(vec![Seqs.into(), Context.into(), HeadDim.into()]),
            f(vec![Seqs.into(), Context.into(), HeadDim.into()]),
            f(vec![Seqs.into(), Context.into(), IH.into(), ID.into()]),
            f(vec![Seqs.into(), Context.into(), IH.into()]),
            f(vec![Seqs.into(), Context.into(), ID.into()]),
        ];
        let [q, swa, rkv, rgt, iq, iw, ik] = m.entry(EntryKind::Forward, ins);
        let pooled = if ratio > 1 {
            m.pool_kv(pcfg, [&rkv, &rgt, &norm])
        } else {
            rkv
        };
        let ids = m.sparse_index(scfg1, [&iq, &iw, &ik], None, None);
        m.dual_attend(dcfg, [&q, &swa, &pooled, &ids, &sinks], None)
    } else {
        let f = |s: Vec<DimExpr>| p(s, DType::F32);
        let u = || p([Rows], DType::U32);
        let ins = [
            f(vec![Rows.into(), Heads.into(), HeadDim.into()]),
            f(vec![Rows.into(), 1u64.into(), HeadDim.into()]),
            f(vec![Rows.into(), HeadDim.into()]),
            f(vec![Rows.into(), HeadDim.into()]),
            f(vec![Rows.into(), IH.into(), ID.into()]),
            f(vec![Rows.into(), IH.into()]),
            f(vec![Rows.into(), ID.into()]),
            u(),
            u(),
        ];
        let [q, swa, rkv, rgt, iq, iw, ik_row, sl, ps] = m.entry(EntryKind::Step, ins);
        let swa_k = m.kept(TensorType::new(
            vec![Seqs.into(), Context.into(), 1u64.into(), HeadDim.into()],
            DType::F32,
        ));
        let swa_all = swa.append(&swa_k, [&sl, &ps]);
        let pooled = if ratio > 1 {
            let pst = m.kept(TensorType::new([Seqs, POOL_R, HeadDim], DType::F32));
            m.pool_kv_rows(pcfg, [&rkv, &rgt, &norm], [&sl, &ps], &pst)
        } else {
            rkv
        };
        let comp_k = m.kept(TensorType::new([Seqs, Context, CD], DType::F32));
        let idx_k = m.kept(TensorType::new([Seqs, Context, KD], DType::F32));
        let (comp_all, ik_all) = if ratio > 1 {
            (
                m.cache_comp(&comp_k, ratio as u32, &pooled, [&sl, &ps]),
                m.cache_comp(&idx_k, ratio as u32, &ik_row, [&sl, &ps]),
            )
        } else {
            (
                pooled.append(&comp_k, [&sl, &ps]),
                ik_row.append(&idx_k, [&sl, &ps]),
            )
        };
        let ids = m.sparse_index(scfg1, [&iq, &iw, &ik_all], None, Some([&sl, &ps]));
        m.dual_attend(
            dcfg,
            [&q, &swa_all, &comp_all, &ids, &sinks],
            Some([&sl, &ps]),
        )
    };
    (m.finish([(Role::Tokens, &out)]), ws)
}

#[test]
fn ds41_ops_parity() {
    let (seqs, ctx, heads, hd, ih, id) = (2usize, 12usize, 4usize, 16usize, 4usize, 8usize);
    let qd = fill(seqs * ctx * heads * hd, 37, 0.0);
    let sd = fill(seqs * ctx * hd, 23, 0.04);
    let rkd = fill(seqs * ctx * hd, 29, -0.03);
    let rgd = fill(seqs * ctx * hd, 19, 0.02);
    let iqd = fill(seqs * ctx * ih * id, 41, 0.05);
    let iwd = fill(seqs * ctx * ih, 17, 0.15);
    let ikd = fill(seqs * ctx * id, 23, -0.02);
    let win = [
        Tensor::f32(vec![seqs, ctx, heads, hd], qd.clone()),
        Tensor::f32(vec![seqs, ctx, 1, hd], sd.clone()),
        Tensor::f32(vec![seqs, ctx, hd], rkd.clone()),
        Tensor::f32(vec![seqs, ctx, hd], rgd.clone()),
        Tensor::f32(vec![seqs, ctx, ih, id], iqd.clone()),
        Tensor::f32(vec![seqs, ctx, ih], iwd.clone()),
        Tensor::f32(vec![seqs, ctx, id], ikd.clone()),
    ];
    let wv: Vec<_> = win.iter().map(Tensor::view).collect();
    for ratio in [1usize, 2] {
        let ((gw, ws), (gs, _)) = (build(false, ratio), build(true, ratio));
        let want = tessera_interp::run(&gw, &ws, 0, &win).unwrap()[0]
            .floats()
            .unwrap()
            .to_vec();
        for s in runs() {
            let dev = Device::guess(&s).pinned(Pins::all(F32_FORM));
            let load = |mut r: Box<dyn Run>| {
                ws.iter()
                    .enumerate()
                    .for_each(|(i, t)| r.load(i as u32, t.view()).unwrap());
                r
            };
            let mut rf = load(open(lower(&gw, 0, &[], &dev).unwrap(), &s).unwrap());
            let got = rf.run(&wv).unwrap()[0].floats().unwrap().to_vec();
            let err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-4, "ratio={ratio} forward err={err}");
            // Multi-chunk prefill (5 + 4) + single-token decode (1 + 1 + 1).
            let mut sr: Option<Box<dyn Run>> = None;
            let mut cur = 0usize;
            for len in [5usize, 4, 1, 1, 1] {
                let rows = seqs * len;
                let sp =
                    lower(&gs, 0, &[(Context, ctx as u64), (Rows, rows as u64)], &dev).unwrap();
                let r = match sr.as_mut() {
                    Some(prev) => {
                        prev.replan(&sp).unwrap();
                        prev
                    }
                    None => sr.insert(load(open(sp, &s).unwrap())),
                };
                let cut = |src: &[f32], w: usize| -> Vec<f32> {
                    let mut v = Vec::with_capacity(rows * w);
                    for sq in 0..seqs {
                        for p in cur..cur + len {
                            let o = (sq * ctx + p) * w;
                            v.extend_from_slice(&src[o..o + w]);
                        }
                    }
                    v
                };
                let (mut sls, mut pss) = (Vec::with_capacity(rows), Vec::with_capacity(rows));
                for sq in 0..seqs {
                    for p in cur..cur + len {
                        sls.push(sq as u32);
                        pss.push(p as u32);
                    }
                }
                let step_in = [
                    Tensor::f32(vec![rows, heads, hd], cut(&qd, heads * hd)),
                    Tensor::f32(vec![rows, 1, hd], cut(&sd, hd)),
                    Tensor::f32(vec![rows, hd], cut(&rkd, hd)),
                    Tensor::f32(vec![rows, hd], cut(&rgd, hd)),
                    Tensor::f32(vec![rows, ih, id], cut(&iqd, ih * id)),
                    Tensor::f32(vec![rows, ih], cut(&iwd, ih)),
                    Tensor::f32(vec![rows, id], cut(&ikd, id)),
                    Tensor::u32(vec![rows], sls),
                    Tensor::u32(vec![rows], pss),
                ];
                let sv: Vec<_> = step_in.iter().map(Tensor::view).collect();
                let out = r.run(&sv).unwrap()[0].floats().unwrap().to_vec();
                let exp = cut(&want, heads * hd);
                let e = out
                    .iter()
                    .zip(&exp)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(e < 1e-4, "ratio={ratio} chunk cur={cur} len={len} err={e}");
                cur += len;
            }
        }
    }
}
