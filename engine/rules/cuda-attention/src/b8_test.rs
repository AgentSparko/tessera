use super::attend_test::*;
use super::indexer_topk::check_indexer_topk;
use super::*;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{Attend, DType, Dim, DimExpr, Graph, Mask, Op, Role, Select, TensorType, View};
use tessera_lower::form::{BF16_FORM, FP8_FORM, INT4_FORM};
use tessera_lower::{Device, Pins, Tree, Wants};

fn t3(b: DimExpr, w: DimExpr, dt: DType) -> TensorType {
    TensorType::new(vec![Rows.into(), b, w], dt)
}

fn kept_ty(dt: DType) -> TensorType {
    TensorType::new(
        vec![Seqs.into(), Context.into(), KvHeads.into(), HeadDim.into()],
        dt,
    )
}

fn sl2(start: u64, len: u64) -> Op {
    Op::View(View::Slice {
        axis: 2,
        start: start.into(),
        len: len.into(),
    })
}

fn indexer_topk_graph(rows_max: u64, ctx: u64, k: u64) -> Graph {
    let mut g = indexer_graph();
    (g.dims[1], g.dims[2]) = (Dim::bounded(Rows, rows_max), Dim::bounded(Context, ctx));
    let causal = g.entries[0].outputs[0].node;
    let out_ty = TensorType::new(vec![Rows.into(), k.into()], DType::U32);
    let op = Op::Select(Select::TopK { k: k.into() });
    g.entries[0].outputs[0].node = push(&mut g, op, vec![causal], out_ty);
    g
}

#[test]
fn indexer_dynamic_swap_streaming() {
    let (g_idx, mut g_big) = (indexer_graph(), indexer_graph());
    g_big.dims[1] = Dim::bounded(Rows, 64);
    let dev = kept_dev(FP8_FORM);
    // Direct output keeps tail, row_blocks >= 4 swaps grid.
    let txt_big = draft_cuda_text(&draft_out(&ring_tree(&g_big, &dev, 64), check_indexer)[0]);
    assert!(txt_big.contains("#define IDX_SWAP_GRID 1"));
    assert!(!txt_big.contains("#define IDX_SKIP_TAIL 1"));
    let d_sm = draft_out(&ring_tree(&g_idx, &dev, 4), check_indexer);
    assert!(!draft_cuda_text(&d_sm[0]).contains("#define IDX_SWAP_GRID 1"));

    // Runtime Context enables IDX_SKIP_TAIL and streaming topk.
    let g_tk = indexer_topk_graph(64, 4096, 2048);
    let mut sm121 = kept_dev(FP8_FORM);
    sm121.platform.arch = "sm_121".into();
    let rt_tree = |r: u64| {
        let dims = [(Rows, r), (Seqs, 2), (Context, 4096)];
        let (p, k, d) = (&sm121.pins, sm121.kept, sm121.division());
        let mut t = Tree::upto(&g_tk, 0, Wants::ALL, &dims, &[Context], p, k, &d, 0).unwrap();
        t.knobs = sm121.knobs.clone();
        t.chip.clone_from(&sm121.platform.arch);
        t
    };
    let t_tk4 = rt_tree(4);
    let causal_t = t_tk4.node(t_tk4.outputs[0].0).args[0];
    let d_idx4 = check_indexer(&t_tk4, causal_t).unwrap().unwrap();
    assert!(draft_cuda_text(&d_idx4[0]).contains("#define IDX_SKIP_TAIL 1"));
    assert!(check_indexer_topk(&t_tk4, t_tk4.outputs[0].0).is_none());

    let t_tk32 = rt_tree(32);
    let out32 = t_tk32.outputs[0].0;
    let d_st = check_indexer_topk(&t_tk32, out32).unwrap().unwrap();
    assert_eq!(d_st.len(), 1);
    assert_eq!(d_st[0].kernel.source().entry(), "tessera_indexer_topk_mx8");
    assert!(d_st[0].kernel.needs().mxfp8_tile);
    assert_eq!(d_st[0].scratch, 32 * 4 * 2048);

    // fast_indexer:fp8_q=0 disables MXFP8 Q requant in streaming topk.
    let mut t_no_fp8 = rt_tree(32);
    t_no_fp8.knobs.parse("fast_indexer:fp8_q=0").unwrap();
    assert!(check_indexer_topk(&t_no_fp8, t_no_fp8.outputs[0].0).is_none());
    let c32 = t_no_fp8.node(t_no_fp8.outputs[0].0).args[0];
    let d_bf = check_indexer(&t_no_fp8, c32).unwrap().unwrap();
    assert_eq!(d_bf[0].kernel.source().entry(), "tessera_indexer_qt_fp8");
}

fn idxtk_key(v: f32) -> u32 {
    let (b, mag) = (v.to_bits(), v.to_bits() & 0x7fff_ffff);
    match (mag > 0x7f80_0000 || b == 0xff80_0000, mag == 0, b >> 31) {
        (true, _, _) => 0,
        (_, true, _) => 0x8000_0000,
        (_, _, 1) => !b,
        _ => b ^ 0x8000_0000,
    }
}

fn idxtk_pack(ord: u32, idx: u32) -> u64 {
    ((ord as u64) << 32) | ((!idx) as u64)
}

fn idxtk_ref(scores: &[f32], my_to: usize, k: usize, whole: u32) -> Vec<u32> {
    let mut all: Vec<u64> = scores[..my_to]
        .iter()
        .enumerate()
        .filter_map(|(i, &s)| match idxtk_key(s) {
            0 => None,
            o => Some(idxtk_pack(o, i as u32)),
        })
        .collect();
    all.sort_unstable_by(|a, b| b.cmp(a));
    (0..k)
        .map(|i| all.get(i).map_or(whole, |&v| !(v as u32)))
        .collect()
}

#[test]
fn indexer_topk_stream_parity() {
    // Verify reverse-order harmonic merge-path topk against brute-force reference.
    fn flush(stg: &mut Vec<u64>, top: &mut Vec<u64>, k: usize) -> u64 {
        if stg.is_empty() {
            return if top.len() == k { top[k - 1] } else { 0 };
        }
        stg.sort_unstable_by(|a, b| b.cmp(a));
        let (na, nb, nt) = (top.len(), stg.len(), (top.len() + stg.len()).min(k));
        let mut out = vec![0u64; nt];
        if na == 0 {
            out.copy_from_slice(&stg[..nt]);
        } else {
            // Exact 32-lane merge-path partition mirroring idxtk_flush_stage.
            for lane in 0..32usize {
                let (d0, d1) = ((nt * lane) >> 5, (nt * (lane + 1)) >> 5);
                let (mut lo, mut hi) = (d0.saturating_sub(na), d0.min(nb));
                while lo < hi {
                    let mid = (lo + hi) >> 1;
                    let pick = stg[mid] > top[d0 - mid - 1];
                    (lo, hi) = if pick { (mid + 1, hi) } else { (lo, mid) };
                }
                let (mut ib, mut ia) = (lo, d0 - lo);
                for slot in &mut out[d0..d1] {
                    let va = top.get(ia).copied().unwrap_or(0);
                    let vb = stg.get(ib).copied().unwrap_or(0);
                    (*slot, ia, ib) = if va >= vb {
                        (va, ia + 1, ib)
                    } else {
                        (vb, ia, ib + 1)
                    };
                }
            }
        }
        *top = out;
        stg.clear();
        if top.len() == k { top[k - 1] } else { 0 }
    }
    fn run_stream(scores: &[f32], my_to: usize, k: usize, whole: u32) -> Vec<u32> {
        let (mut stg, mut top, mut thresh) = (Vec::with_capacity(256), Vec::with_capacity(k), 0u64);
        let n_chunks = my_to.div_ceil(64);
        for step in 0..n_chunks {
            let j0 = (n_chunks - 1 - step) * 64;
            for jb in [j0 + 32, j0] {
                if jb >= my_to {
                    continue;
                }
                for (off, &sc) in scores[jb..(jb + 32).min(my_to)].iter().enumerate() {
                    let ord = idxtk_key(sc);
                    if ord != 0 && idxtk_pack(ord, (jb + off) as u32) > thresh {
                        stg.push(idxtk_pack(ord, (jb + off) as u32));
                    }
                }
                if stg.len() >= 224 {
                    thresh = flush(&mut stg, &mut top, k);
                }
            }
        }
        flush(&mut stg, &mut top, k);
        (0..k)
            .map(|i| top.get(i).map_or(whole, |&v| !(v as u32)))
            .collect()
    }
    let mut rng = tessera_testkit::Noise(2026);
    let (n, k, whole) = (8192usize, 2048usize, 16_384u32);
    let sp = [f32::NEG_INFINITY, f32::NAN, -0.0, 0.0];
    let nan_inf: Vec<f32> = (0..n)
        .map(|i| sp.get(i % 11).copied().unwrap_or_else(|| rng.draw()))
        .collect();
    let dec: Vec<f32> = (0..n).map(|i| (n - i) as f32 * 0.01).collect();
    let cases = [
        ("random_full", (0..n).map(|_| rng.draw()).collect(), n),
        ("mono_inc", (0..n).map(|i| i as f32 * 0.01).collect(), n),
        ("mono_dec", dec, n),
        ("heavy_ties", (0..n).map(|i| (i % 7) as f32).collect(), n),
        ("all_equal", vec![1.5f32; n], n),
        ("short_row", (0..n).map(|_| rng.draw()).collect(), 513),
        ("empty_row", vec![0.0; n], 0),
        ("nans_and_infs", nan_inf, 4097),
    ];
    for (name, scores, my_to) in cases {
        let got = run_stream(&scores, my_to, k, whole);
        assert_eq!(got, idxtk_ref(&scores, my_to, k, whole), "{name}");
    }
    // Pairwise (a+b)+(c+d) matches indexer.cu idx_relu_accum on near-ties.
    let pair = |a: f32, b: f32, c: f32, d: f32| (a + b) + (c + d);
    let left = |a: f32, b: f32, c: f32, d: f32| ((a + b) + c) + d;
    let (a, b, c, d) = (1.0f32, 2e-7, 2e-7, 2e-7);
    let fused_s = [pair(a, b, c, d), pair(a, 0.0, 2e-7, 2e-7)];
    assert_ne!(fused_s[0], left(a, b, c, d));
    assert_eq!(
        run_stream(&fused_s, 2, 1, whole),
        idxtk_ref(&fused_s, 2, 1, whole)
    );
}

fn mla_att() -> Attend {
    Attend {
        mask: Mask::Back(511),
        scale: 0.125,
        picked: false,
        ragged: true,
        sinks: false,
        rel_bias: false,
        tree: false,
        slot_bias: false,
    }
}

#[test]
fn mla_int4_split_slice() {
    // TP=4 Kimi 24h int4 picks 512-thread lossless kernel.
    let mut g24 = ring_graph(24, 1, MLA_WIDTH as u64, true);
    slice_latent(&mut g24);
    let d24 = draft_out(&ring_tree(&g24, &kept_dev(INT4_FORM), 1), check_mla);
    let k24 = &d24[0].kernel;
    assert_eq!(k24.source().entry(), "tessera_mla_attend_32_512_int4");
    let n = k24.needs();
    assert_eq!(
        (n.group_threads, n.group_bytes, n.mxfp8_tile),
        (512, 48_144, false)
    );

    // Unwrap aligned q_pe slice and retain unaligned start or width.
    let check_slice = |pw: u64, start: u64, expect_peel: bool| {
        let mut g = base_graph(4, 24, 1, MLA_WIDTH as u64);
        let (bf, h) = (DType::Bf16, DimExpr::from(Heads));
        let (q_cat_ty, kv_ty) = (
            t3(h.clone(), HeadDim.into(), bf),
            t3(KvHeads.into(), HeadDim.into(), bf),
        );
        let kty = kept_ty(bf);
        let ids = TensorType::new([Rows], DType::U32);
        let ins = add_inputs(
            &mut g,
            &[
                (Role::Tokens, t3(h.clone(), 512u64.into(), bf)),
                (Role::Tokens, t3(h.clone(), pw.into(), bf)),
                (Role::Tokens, kv_ty),
                (Role::Slots, ids.clone()),
                (Role::Positions, ids),
            ],
        );
        let q_pe = push(
            &mut g,
            sl2(start, 64),
            vec![ins[1]],
            t3(h, 64u64.into(), bf),
        );
        let q_cat = push(
            &mut g,
            Op::View(View::Concat),
            vec![ins[0], q_pe],
            q_cat_ty.clone(),
        );
        g.kept.push(kty.clone());
        let k = push(&mut g, Op::Append(0), vec![ins[2], ins[3], ins[4]], kty);
        let att_in = vec![q_cat, k, k, ins[3], ins[4]];
        let out = push(&mut g, Op::Attend(mla_att()), att_in, q_cat_ty);
        set_out(&mut g, out);
        slice_latent(&mut g);
        let p = Pins::default()
            .kept(INT4_FORM)
            .activations(BF16_FORM)
            .outputs(BF16_FORM);
        let d = draft_out(&ring_tree(&g, &Device::default().pinned(p), 4), check_mla);
        let want_n = if expect_peel { ins[1] } else { q_pe };
        assert_eq!(d[0].reads.last(), Some(&Read::Node(T(want_n.0))));
        let args = &gqa_step(&d[0]).launches()[0].args;
        let (rw, roff) = if expect_peel {
            (pw as usize, start as usize)
        } else {
            (64, 0)
        };
        let want = [24 * 512, 512, 24 * rw, rw, roff].map(Arg::count);
        // [q_nope_rs, q_nope_hs, q_rope_rs, q_rope_hs, q_rope_off]
        assert_eq!(&args[args.len() - 5..], &want);
    };
    let cases = [
        (192, 128, true),
        (192, 1, false),
        (192, 2, false),
        (193, 0, false),
    ];
    for (pw, start, peel) in cases {
        check_slice(pw, start, peel);
    }
}

#[test]
fn int4_prmt_unpack_parity() {
    // Verify prmt+bf16x2 center and f32 scale multiply match exactly.
    let to_bf16 = |v: f32| tessera_graph::Bf16::from(v).0;
    let from_bf16 = |b: u16| f32::from(tessera_graph::Bf16(b));
    for h in 0u16..=u16::MAX {
        let sc: f32 = tessera_graph::F16(h).into();
        if !sc.is_finite() {
            continue;
        }
        for nib in 0u16..16u16 {
            let centered = from_bf16(to_bf16(from_bf16(0x4300u16 + nib) - from_bf16(0x4308u16)));
            assert_eq!(centered, (nib as i32 - 8) as f32);
            let want = to_bf16((nib as i32 - 8) as f32 * sc);
            assert_eq!(to_bf16(centered * sc), want, "h={h:#06x} nib={nib}");
        }
    }
    // Regression check: scale 0x2403, nibble 11 must stay 0x3d41.
    let sc: f32 = tessera_graph::F16(0x2403).into();
    let got11 = to_bf16(from_bf16(to_bf16(from_bf16(0x430b) - from_bf16(0x4308))) * sc);
    assert_eq!((got11, from_bf16(got11)), (0x3d41u16, 3088.0f32 / 65536.0));
}

#[test]
fn indexer_topk_cuda_parity() {
    use tessera_gpukit::backend::picked;
    use tessera_interp::{Store, Tensor, run_kept};
    use tessera_lower::lower;
    use tessera_run::open;
    use tessera_run_device::testing::runs;
    let Some(set) = (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
    else {
        return;
    };
    let (rows, ctx, k) = (32usize, 512usize, 64usize);
    let g = indexer_topk_graph(64, ctx as u64, k as u64);
    let mut gi = indexer_graph();
    (gi.dims[1], gi.dims[2]) = (Dim::bounded(Rows, 64), Dim::bounded(Context, ctx as u64));
    let sz = [(Rows, rows as u64), (Seqs, 2), (Context, ctx as u64)];
    let p0 = lower(&gi, 0, &sz, &Device::guess(&set)).unwrap();
    let plat = open(p0, &set).unwrap().platform();
    if plat.row.as_ref().and_then(|r| r.mxfp8_tile).is_none() {
        return;
    }
    let dev = Device::default()
        .on(plat.clone())
        .pinned(Pins::default().kept(FP8_FORM));
    let (fp, up) = (
        lower(&g, 0, &sz, &dev).unwrap(),
        lower(&gi, 0, &sz, &dev).unwrap(),
    );
    assert!(fp.steps.iter().any(|s| s.rule == "fast_indexer_topk"));
    assert!(up.steps.iter().any(|s| s.rule == "fast_indexer"));
    let mut rng = tessera_testkit::Noise(0xB8_1D70);
    let mut mk = |sh: Vec<usize>, pos: bool| {
        let mut draw = || {
            if pos {
                rng.draw().abs() + 0.1
            } else {
                rng.draw() * 0.5
            }
        };
        let data = (0..sh.iter().product()).map(|_| draw()).collect();
        Tensor::f32(sh, data)
    };
    let q = mk(vec![rows, 32, 128], false);
    let kv = mk(vec![rows, 128], false);
    let w = mk(vec![rows, 1, 32], true);
    let (mut fe, mut ue) = (open(fp, &set).unwrap(), open(up, &set).unwrap());
    // Ten 32-row steps exercise stage flushes past 256.
    for step in 0..10u32 {
        let sl = Tensor::u32(vec![rows], vec![0u32; rows]);
        let pos_v: Vec<u32> = (0..rows).map(|r| step * 32 + r as u32).collect();
        let ps = Tensor::u32(vec![rows], pos_v);
        let vs = [q.view(), kv.view(), w.view(), sl.view(), ps.view()];
        let (fg, ug) = (fe.run(&vs).unwrap(), ue.run(&vs).unwrap());
        let (got, scores) = (fg[0].indices().unwrap(), ug[0].floats().unwrap());
        let want: Vec<usize> = (0..rows)
            .flat_map(|r| idxtk_ref(&scores[r * ctx..(r + 1) * ctx], ctx, k, ctx as u32))
            .map(|v| v as usize)
            .collect();
        assert_eq!(got, want, "step={step}");
    }
    // Live GB10 parity for 32-head INT4 MLA (tessera_mla_attend_32_512_int4).
    let mut g24 = base_graph(2, 24, 1, MLA_WIDTH as u64);
    let f = DType::F32;
    let q_ty = t3(Heads.into(), HeadDim.into(), f);
    let kv_ty = t3(KvHeads.into(), HeadDim.into(), f);
    let kty = kept_ty(f);
    let ids = TensorType::new([Rows], DType::U32);
    let ports = [
        (Role::Tokens, q_ty.clone()),
        (Role::Tokens, kv_ty.clone()),
        (Role::Slots, ids.clone()),
        (Role::Positions, ids),
    ];
    let ins = add_inputs(&mut g24, &ports);
    let wt_ty = TensorType::new(vec![512u64.into()], f);
    g24.weights.push(tessera_graph::Weight {
        path: vec![],
        ty: wt_ty.clone(),
    });
    let nw_node = push(&mut g24, Op::Weight(0), vec![], wt_ty);
    let kn_ty = t3(KvHeads.into(), 512u64.into(), f);
    let kn = push(&mut g24, sl2(0, 512), vec![ins[1]], kn_ty.clone());
    let rms = Op::Row(tessera_graph::Row(vec![tessera_graph::Stage::RmsNorm {
        eps: 1e-6,
    }]));
    let kn = push(&mut g24, rms, vec![kn, nw_node], kn_ty);
    let kr = push(
        &mut g24,
        sl2(512, 64),
        vec![ins[1]],
        t3(KvHeads.into(), 64u64.into(), f),
    );
    let kc = push(&mut g24, Op::View(View::Concat), vec![kn, kr], kv_ty);
    g24.kept.push(kty.clone());
    let k_app = push(&mut g24, Op::Append(0), vec![kc, ins[2], ins[3]], kty);
    let att_in = vec![ins[0], k_app, k_app, ins[2], ins[3]];
    let out = push(&mut g24, Op::Attend(mla_att()), att_in, q_ty);
    set_out(&mut g24, out);
    slice_latent(&mut g24);
    let mdev = Device::default()
        .on(plat)
        .pinned(Pins::default().kept(INT4_FORM));
    let mp = lower(&g24, 0, &[(Rows, 1u64), (Seqs, 2), (Context, 512)], &mdev).unwrap();
    let has32 = mp
        .steps
        .iter()
        .any(|s| s.kernel.source().entry() == "tessera_mla_attend_32_512_int4");
    assert!(has32);
    let (mut me, wt, mut store) = (
        open(mp, &set).unwrap(),
        Tensor::f32(vec![512], vec![1.0; 512]),
        Store::default(),
    );
    me.load_weight(0, &tessera_lower::Weight::Floats(wt.clone()))
        .unwrap();
    for pos in 0..48u32 {
        let (mq, mkv) = (
            mk(vec![1, 24, MLA_WIDTH], false),
            mk(vec![1, 1, MLA_WIDTH], false),
        );
        let (sl, ps) = (
            Tensor::u32(vec![1], vec![0]),
            Tensor::u32(vec![1], vec![pos]),
        );
        let mg = me
            .run(&[mq.view(), mkv.view(), sl.view(), ps.view()])
            .unwrap();
        let mw = run_kept(
            &g24,
            std::slice::from_ref(&wt),
            &mut store,
            0,
            &[mq, mkv, sl, ps],
        )
        .unwrap();
        if pos == 47 {
            let (gv, wv) = (mg[0].floats().unwrap(), mw[0].floats().unwrap());
            let mut acc = (0.0f64, 0.0f64, 0.0f64);
            for (&a, &b) in gv.iter().zip(wv) {
                let (af, bf) = (a as f64, b as f64);
                acc = (acc.0 + af * bf, acc.1 + af * af, acc.2 + bf * bf);
            }
            let cos = acc.0 / (acc.1.sqrt() * acc.2.sqrt());
            assert!(
                gv.iter().all(|v| v.is_finite()) && cos > 0.99,
                "mla32 int4 cos={cos}"
            );
        }
    }
}
