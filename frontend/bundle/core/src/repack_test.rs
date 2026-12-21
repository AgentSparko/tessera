use crate::repack::{self, MatrixDims, repack_bundle, repack_weights};
use crate::{Bundle, Stream, Weights};
use std::sync::Barrier;
use tessera_engine::decoder::{Config, stepper};
use tessera_engine::form::{BF16_FORM, Load, named};
use tessera_engine::shared::Swiglu;
use tessera_engine::{
    Bf16, MoeShard, Norm, Parts, PathSeg, Pins, Placement, Stack, Tensor, Weight, WeightShare,
    shard_mode,
};
use tessera_testkit::{Noise, cosine_f32, weights};
use tessera_tokenize::hf::Hf;

fn pack_bytes(w: Weight, d: MatrixDims, s: Option<WeightShare>, to: &'static dyn Load) -> Vec<u8> {
    let Weight::Packed(_, b) = repack::repack_weight(w, Some(d), s, to).unwrap() else {
        panic!("expected packed weight");
    };
    b
}

fn col_slice(src: &[f32], rows: usize, cols: usize, start: usize, len: usize) -> Vec<f32> {
    (0..rows)
        .flat_map(|r| &src[r * cols + start..][..len])
        .copied()
        .collect()
}

fn check_slices(wf: impl Fn() -> Weight, [r, c]: [usize; 2], v: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let [mx, i4] = ["mxfp8", "int4_g32"].map(|n| named(n).unwrap());
    let (sh, r0, rn, c0, cn) = ((None, [r, c]), r / 4, r / 2, c / 4, c / 2);
    let rows = &v[r0 * c..(r0 + rn) * c];
    let ax = |a, f, n| Some(WeightShare::axis(a, f, n));
    let (full, r_mx) = (
        pack_bytes(wf(), sh, None, mx),
        pack_bytes(wf(), sh, ax(0, r0, rn), mx),
    );
    assert_eq!((&full, &r_mx), (&mx.pack(v), &mx.pack(rows)));
    assert_eq!(
        pack_bytes(wf(), sh, ax(1, c0, cn), mx),
        mx.pack(&col_slice(v, r, c, c0, cn))
    );
    assert_eq!(pack_bytes(wf(), sh, None, i4), i4.pack(v));
    assert_eq!(pack_bytes(wf(), sh, ax(0, r0, rn), i4), i4.pack(rows));
    if c.is_multiple_of(512) {
        let ec = named("ec_mxfp8").unwrap();
        let efull = pack_bytes(wf(), sh, None, ec);
        assert_eq!(ec.unpack_all(&efull), mx.unpack_all(&full));
        assert_eq!(
            pack_bytes(Weight::Packed(mx, full.clone()), sh, None, ec),
            efull
        );
        assert_eq!(
            pack_bytes(Weight::Packed(mx, full.clone()), sh, ax(0, r0, rn), ec),
            pack_bytes(wf(), sh, ax(0, r0, rn), ec)
        );
    }
    (full, r_mx)
}

fn bundle_of(graph: tessera_engine::Graph, weights: Weights) -> Bundle {
    let tok = r#"{"model":{"type":"WordLevel","unk_token":"a","vocab":{"a":0}}}"#;
    Bundle {
        graph,
        weights,
        pins: Some(Pins::all(BF16_FORM)),
        tokenizer: Hf::from_json(tok.as_bytes()).unwrap(),
        chat: None,
        stop: Vec::new(),
        config: None,
        ple: None,
        vision: None,
        audio: None,
    }
}

fn toy_sized(vocab: u64, hidden: u64, heads: u64, ffn: u64) -> Bundle {
    let mut cfg = Config::toy(1, 32);
    cfg.stack = Stack::sized([vocab, hidden, 1, heads, hidden / heads, ffn], 1, 32);
    cfg.kv_heads = heads;
    cfg.tied = false;
    let graph = stepper::<Norm, Swiglu>(&cfg);
    let held = weights(&graph, &mut Noise(1))
        .into_iter()
        .map(|t| Weight::Packed(BF16_FORM, BF16_FORM.pack(t.floats().unwrap())))
        .collect();
    bundle_of(graph, Weights::Held(held))
}

fn forms<'a, const N: usize>(b: &'a Bundle, paths: [&[PathSeg]; N]) -> [&'a str; N] {
    let pins = b.pins.as_ref().unwrap();
    paths.map(|p| pins.form(p).name())
}

fn assert_sharded(b: &Bundle, parts: &Parts, moe: MoeShard, paths: &[&[PathSeg]]) {
    let base = shard_mode(&b.graph, parts, &Pins::all(BF16_FORM).shares(&b.graph), moe).unwrap();
    let pins = b.pins.as_ref().unwrap();
    let sh = shard_mode(&b.graph, parts, &pins.shares(&b.graph), moe).unwrap();
    let kind = |p: Placement| match p {
        Placement::Split { axis, .. } => (1, axis, 0),
        Placement::Group { axis, tp, .. } => (2, axis, tp),
        Placement::Overlap { extra } => (3, extra, 0),
        _ => (0, 0, 0),
    };
    for path in paths {
        let bw = base.graph.weights.iter().find(|w| w.path == *path).unwrap();
        let w = sh.graph.weights.iter().find(|w| w.path == *path).unwrap();
        assert_ne!(w.ty.placement, Placement::Replicated, "path={path:?}");
        if let MoeShard::EpBal(extra) = moe {
            let ov = Placement::Overlap { extra };
            assert_eq!((bw.ty.placement, w.ty.placement), (ov, ov), "{path:?}");
        }
        assert_eq!(kind(w.ty.placement), kind(bw.ty.placement), "path={path:?}");
    }
}

#[test]
fn repacks_forms() {
    let mxfp8 = named("mxfp8").unwrap();
    let dims @ [rows, cols] = [32, 512];
    let f32s: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let s = if i % 2 == 0 { 1.0 } else { -1.0 };
            f32::from(Bf16::from(s * (((i * 37) % 1000) as f32 / 250.0)))
        })
        .collect();
    let bytes = BF16_FORM.pack(&f32s);
    let wb = || Weight::Packed(BF16_FORM, bytes.clone());
    let (full, r_slice) = check_slices(wb, dims, &f32s);
    let round = mxfp8.unpack_all(&full);
    let max_rel = f32s
        .iter()
        .zip(&round)
        .filter(|(x, _)| x.abs() > 1e-3)
        .map(|(x, y)| (x - y).abs() / x.abs())
        .fold(0.0f32, f32::max);
    assert!(cosine_f32(&f32s, &round) > 0.999 && max_rel < 0.08);
    let rs = Some(WeightShare::axis(0, 8, 16));
    let wf = Weight::Floats(Tensor::f32(vec![rows, cols], f32s.clone()));
    assert_eq!(pack_bytes(wf, (None, dims), rs, mxfp8), r_slice);
    // 3D `[experts, rows, cols]` MXFP8 repacking across EP/TP shares.
    let e3 = (Some(4), [8, cols]);
    let s3 = |axis, first, count| {
        let outer = Some((1, 2));
        Some(WeightShare {
            axis,
            first,
            count,
            outer,
        })
    };
    let tp1: Vec<f32> = (1..3)
        .flat_map(|e| &f32s[(e * 8 + 2) * cols..(e * 8 + 6) * cols])
        .copied()
        .collect();
    assert_eq!(pack_bytes(wb(), e3, None, mxfp8), full);
    assert_eq!(
        pack_bytes(wb(), e3, Some(WeightShare::axis(0, 1, 2)), mxfp8),
        r_slice
    );
    assert_eq!(pack_bytes(wb(), e3, s3(1, 2, 4), mxfp8), mxfp8.pack(&tp1));
    let sub = col_slice(&f32s[8 * cols..24 * cols], 16, cols, 256, 256);
    assert_eq!(
        pack_bytes(wb(), e3, s3(2, 256, 256), mxfp8),
        mxfp8.pack(&sub)
    );
}

#[test]
fn repacks_mxfp8_edges() {
    let (mxfp8, f16) = (named("mxfp8").unwrap(), named("f16").unwrap());
    let dims @ [rows, cols] = [16, 256];
    let vals: Vec<f32> = (0..rows * cols)
        .map(|i| (if i % 2 == 0 { 1.0 } else { -1.0 }) * (((i * 29) % 1000) as f32 / 128.0))
        .collect();
    for src in [f16, named("fp8_g128").unwrap()] {
        let bytes = src.pack(&vals);
        let unpacked = src.unpack_all(&bytes);
        check_slices(|| Weight::Packed(src, bytes.clone()), dims, &unpacked);
        if src.name() == "fp8_g128" {
            let cross = Some(WeightShare::axis(1, 64, 128));
            assert_eq!(
                pack_bytes(Weight::Packed(src, bytes), (None, dims), cross, mxfp8),
                mxfp8.pack(&col_slice(&unpacked, rows, cols, 64, 128))
            );
        }
    }
    // Edge values through the whole `Floats` path.
    let mut edge = [448.0, -0.0, f32::NAN, 1.5 / 512.0].repeat(8);
    for v in [-3.0e38, 0.0, f32::INFINITY, f32::NAN, f32::MAX] {
        edge.extend(std::iter::repeat_n(v, 32));
    }
    let wf = Weight::Floats(Tensor::f32(vec![6, 32], edge.clone()));
    assert_eq!(
        pack_bytes(wf, (None, [6, 32]), None, mxfp8),
        mxfp8.pack(&edge)
    );
}

#[test]
fn repacks_head_and_body() {
    let f = |s: &str| PathSeg::Field(s.into());
    let (head, ep, p1) = ([f("head")], MoeShard::Ep, Parts::even(1));
    let toy = || toy_sized(32, 512, 4, 512);
    for want in ["int4_g32", "bf16", "f16", "ec_mxfp8", "mxfp8p"] {
        let out = repack_weights(toy(), Some("mxfp8"), Some(want), &p1, ep).unwrap();
        let pins = out.pins.as_ref().unwrap();
        assert_eq!(pins.form(&head).name(), want);
        let Weights::Held(ws) = &out.weights else {
            panic!()
        };
        let (mut sh, mut sm) = (false, false);
        for (d, w) in out.graph.weights.iter().zip(ws) {
            let Weight::Packed(form, _) = w else { continue };
            if d.path == head {
                assert_eq!(form.name(), want);
                sh = true;
            } else if pins.form(&d.path).name() == "mxfp8" {
                assert_eq!(form.name(), "mxfp8");
                sm = true;
            }
        }
        assert!(sh && sm, "want={want}");
    }
    let body = repack_weights(toy(), Some("mxfp8"), None, &p1, ep).unwrap();
    assert_eq!(body.pins.as_ref().unwrap().form(&head).name(), "mxfp8");
    let planar = repack_weights(toy_sized(32, 512, 4, 640), Some("mxfp8p"), None, &p1, ep).unwrap();
    let q = [f("layers"), PathSeg::Index(0), f("q")];
    let dn = [f("layers"), PathSeg::Index(0), f("mlp"), f("down")];
    assert_eq!(forms(&planar, [&q, &dn]), ["mxfp8p", "mxfp8"]);
    let q = [f("layers"), PathSeg::Index(0), f("q")];
    let o = [f("layers"), PathSeg::Index(0), f("o")];
    let dn = [f("layers"), PathSeg::Index(0), f("mlp"), f("down")];
    for (h, heads, ffn, r, wq, wo, wd) in [
        (320, 4, 640, 1, "mxfp8", "mxfp8", "mxfp8"),
        (320, 4, 640, 2, "mxfp8", "mxfp8", "mxfp8"),
        (320, 4, 640, 4, "mxfp8", "bf16", "mxfp8"),
        (320, 4, 640, 8, "mxfp8", "mxfp8", "bf16"),
        (320, 8, 640, 8, "bf16", "bf16", "bf16"),
        (128, 4, 128, 1, "bf16", "bf16", "bf16"),
    ] {
        let b = toy_sized(32, h, heads, ffn);
        let out = repack_weights(b, Some("mxfp8"), None, &Parts::even(r), ep).unwrap();
        assert_eq!(forms(&out, [&q, &o, &dn]), [wq, wo, wd], "h={h} r={r}");
    }
    let p6 = Parts::even(6);
    let up = [f("layers"), PathSeg::Index(0), f("mlp"), f("up")];
    for (h, heads, wh) in [(192, 6, "bf16"), (384, 6, "mxfp8"), (512, 4, "mxfp8")] {
        let b = toy_sized(1600, h, heads, 384);
        let out = repack_weights(b, Some("mxfp8"), Some("mxfp8"), &p6, ep).unwrap();
        let wu = if h >= 256 { "mxfp8" } else { "bf16" };
        assert_eq!(forms(&out, [&head, &up, &dn]), [wh, wu, "mxfp8"]);
        assert_sharded(&out, &p6, ep, &[&head, &up, &dn]);
    }
    let uneven = Parts(vec![1, 2]);
    for (form, want) in [("mxfp8", "mxfp8"), ("int4_g32", "bf16")] {
        let b = toy_sized(32, 512, 4, 384);
        let out = repack_weights(b, Some(form), None, &uneven, ep).unwrap();
        assert_eq!(out.pins.as_ref().unwrap().form(&dn).name(), want);
    }
    let fp8 = named("fp8_g128").unwrap();
    for want in ["mxfp8", "int4_g32"] {
        let mut b = toy();
        let hi = b.graph.weights.iter().position(|w| w.path == head).unwrap();
        if let Weights::Held(ws) = &mut b.weights
            && let Weight::Packed(_, raw) = &ws[hi]
        {
            ws[hi] = Weight::Packed(fp8, fp8.pack(&BF16_FORM.unpack_all(raw)));
        }
        b.pins.as_mut().unwrap().named.push(("head".into(), fp8));
        let p = repack_weights(b, None, Some(want), &p1, ep).unwrap().pins;
        assert_eq!(p.unwrap().form(&head).name(), want);
    }
    let nat = repack_weights(toy(), Some("mxfp8"), Some("native"), &p1, ep).unwrap();
    assert_eq!(forms(&nat, [&head, &q, &dn]), ["bf16", "mxfp8", "mxfp8"]);
    for wf in ["q8_0", "rocmfp4", "rocmfp4_fast", "rocmfp2"] {
        let r = repack_weights(toy(), Some(wf), Some("native"), &p1, ep).unwrap();
        assert_eq!(forms(&r, [&head, &q, &dn]), ["bf16", wf, wf]);
    }
    let g = toy().graph;
    let tags = g.weights.iter().map(|w| w.path == dn).collect();
    let fp8 = bundle_of(g, Weights::Streamed(Box::new(NoStream(tags))));
    let out = repack_weights(fp8, Some("mxfp8"), None, &p1, ep).unwrap();
    assert_eq!(forms(&out, [&head, &q, &dn]), ["bf16", "bf16", "mxfp8"]);
}

struct NoStream(Vec<bool>);
impl Stream for NoStream {
    fn stream(
        &self,
        _: &dyn Fn(u32) -> Option<WeightShare>,
        _: &mut dyn FnMut(u32, Weight) -> Result<(), crate::Failure>,
    ) -> Result<(), crate::Failure> {
        Ok(())
    }
    fn decoded_float(&self) -> Vec<bool> {
        self.0.clone()
    }
}

#[test]
fn repacks_moe_modes() {
    use tessera_engine::kimi_k31::{Config as KCfg, Mixing, Moe, stepper as kstep};
    let f = |s: &str| PathSeg::Field(s.into());
    let (gate, down, dp) = (
        [f("layers"), PathSeg::Index(1), f("moe"), f("gate")],
        [f("layers"), PathSeg::Index(1), f("moe"), f("down")],
        [f("layers"), PathSeg::Index(1), f("moe"), f("down_proj")],
    );
    for (wf, ffn, exp, r, moe, wg, wd) in [
        ("mxfp8", 512, 4, 4, MoeShard::Ep, "mxfp8", "mxfp8"),
        ("rocmfp4", 512, 4, 4, MoeShard::Ep, "rocmfp4", "rocmfp4"),
        ("rocmfp2", 512, 4, 4, MoeShard::Ep, "rocmfp2", "rocmfp2"),
        ("mxfp8", 512, 14, 6, MoeShard::EpBal(1), "mxfp8", "mxfp8"),
        ("mxfp8", 512, 4, 4, MoeShard::Grid(2), "mxfp8", "mxfp8"),
        ("mxfp8", 1088, 4, 4, MoeShard::Tp, "mxfp8", "bf16"),
        ("mxfp8", 1600, 4, 6, MoeShard::Tp, "mxfp8", "mxfp8"),
        ("mxfp8", 1632, 12, 6, MoeShard::Tp, "mxfp8", "bf16"),
    ] {
        let mut cfg = KCfg::kimi_k31_small();
        cfg.stack = Stack::sized([64, 512, 2, 4, 128, ffn], 1, 16);
        (cfg.routed_hidden, cfg.experts) = (512, exp);
        cfg.layers = vec![Mixing::Kda, Mixing::Kda];
        let b = bundle_of(
            kstep::<Moe>(&cfg),
            Weights::Streamed(Box::new(NoStream(Vec::new()))),
        );
        let parts = Parts::even(r);
        let out = repack_weights(b, Some(wf), None, &parts, moe).unwrap();
        assert_eq!(forms(&out, [&gate, &down, &dp]), [wg, wd, wf]);
        assert_sharded(&out, &parts, moe, &[&gate, &down]);
    }
    let mut cfg = KCfg::kimi_k31_small();
    cfg.stack = Stack::sized([64, 512, 2, 4, 128, 512], 1, 16);
    (cfg.routed_hidden, cfg.experts, cfg.layers) = (512, 4, vec![Mixing::Kda; 2]);
    let (p1, ep) = (Parts::even(1), MoeShard::Ep);
    let mk = || {
        bundle_of(
            kstep::<Moe>(&cfg),
            Weights::Streamed(Box::new(NoStream(vec![]))),
        )
    };
    let res = [f("layers"), PathSeg::Index(1), f("attn_res")];
    let o = [f("layers"), PathSeg::Index(1), f("kda"), f("o")];
    // Dual weight-dtype repacks mxfp4p experts and mxfp8p dense.
    let (mx4, mx8) = (named("mxfp4").unwrap(), named("mxfp8").unwrap());
    let mut cfg2 = KCfg::kimi_k31_small();
    cfg2.stack = Stack::sized([64, 1024, 2, 4, 192, 576], 1, 16);
    (cfg2.routed_hidden, cfg2.experts, cfg2.layers) = (1024, 4, vec![Mixing::Kda; 2]);
    let mut b2 = bundle_of(
        kstep::<Moe>(&cfg2),
        Weights::Streamed(Box::new(NoStream(Vec::new()))),
    );
    let mut p2 = Pins::all(mx8);
    p2.named
        .extend(["gate", "up", "down"].map(|s| (format!("layers.1.moe.{s}"), mx4)));
    b2.pins = Some(p2);
    let dual = repack_weights(
        b2,
        Some("mxfp4p,mxfp8p"),
        Some("native"),
        &Parts::even(1),
        MoeShard::Tp,
    )
    .unwrap();
    assert_eq!(
        forms(&dual, [&gate, &down, &o]),
        ["mxfp4p", "mxfp4p", "mxfp8p"]
    );
    // Dual repack keeps native bf16 and upgrades stacked wo_a.
    let mut dcfg = tessera_engine::ds41::Config::ds41_small();
    dcfg.stack = Stack::sized([64, 512, 2, 8, 64, 512], 1, 16);
    (dcfg.shared_ffn, dcfg.q_latent, dcfg.o_groups, dcfg.o_rank) = (512, 256, 2, 128);
    (dcfg.compress_ratios, dcfg.kv_sources, dcfg.index_sources) = (vec![0, 1], vec![1], vec![1]);
    dcfg.index.candidate_source = None;
    let dg = tessera_engine::ds41::stepper::<tessera_engine::ds41::Moe>(&dcfg);
    let mut db = bundle_of(dg, Weights::Streamed(Box::new(NoStream(Vec::new()))));
    let mut dp = Pins::all(mx8);
    let w_bf16 = [f("layers"), PathSeg::Index(1), f("attn"), f("wq_a")];
    let w_wo_a = [f("layers"), PathSeg::Index(1), f("attn"), f("wo_a")];
    let w_wo_b = [f("layers"), PathSeg::Index(1), f("attn"), f("wo_b")];
    dp.named.push((PathSeg::dotted(&w_bf16), BF16_FORM));
    db.pins = Some(dp);
    let dout = repack_weights(
        db,
        Some("mxfp4p,mxfp8p"),
        Some("native"),
        &Parts::even(1),
        MoeShard::Tp,
    )
    .unwrap();
    assert_eq!(
        forms(&dout, [&w_bf16, &w_wo_a, &w_wo_b]),
        ["bf16", "mxfp8p", "mxfp8p"]
    );
    let rtr = [f("layers"), PathSeg::Index(1), f("moe"), f("router")];
    let ec = repack_weights(mk(), Some("ec_mxfp8"), None, &p1, ep).unwrap();
    assert_eq!(forms(&ec, [&res, &o, &rtr]), ["bf16", "ec_mxfp8", "bf16"]);
    for (rf, want) in [
        (None, "bf16"),
        (Some("mxint8"), "mxint8"),
        (Some("mxfp8"), "mxfp8"),
        (Some("mxint8_soa"), "mxint8_soa"),
        (Some("q8_0"), "q8_0"),
    ] {
        let out = repack_bundle(mk(), (Some("mxint8_soa"), None, rf), &p1, ep).unwrap();
        assert_eq!(forms(&out, [&res, &o, &rtr]), ["bf16", "mxint8_soa", want]);
    }
    let (mx, soa, d) = (
        named("mxint8").unwrap(),
        named("mxint8_soa").unwrap(),
        [16, 320],
    );
    let data: Vec<f32> = (0..5120).map(|i| (i as f32 - 2500.0) / 512.0).collect();
    let (raw, t) = (mx.pack(&data), Tensor::f32(d.into(), data));
    let a = pack_bytes(Weight::Floats(t), (None, d), None, soa);
    let b = pack_bytes(Weight::Packed(mx, raw.clone()), (None, d), None, soa);
    assert_eq!((&a, soa.unpack_all(&b)), (&b, mx.unpack_all(&raw)));
}

#[test]
fn repacks_in_parallel() {
    let gate = Barrier::new(2);
    let mut out = vec![0u8; 8];
    repack::run_chunks(
        &mut out,
        1,
        2,
        || false,
        |hit, ci, dst| {
            if !std::mem::replace(hit, true) {
                gate.wait();
            }
            dst[0] = ci as u8 + 1;
        },
    );
    assert_eq!(out, (1..=8u8).collect::<Vec<_>>());
}
