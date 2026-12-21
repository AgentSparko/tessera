use crate::mm::{
    bf16_source, int4_source, linear_source, mx8_source, propose_mm, propose_mm_bf128,
    propose_mm_multi_mx8, propose_mm_mx8, propose_mm_mxfp8_wide, propose_mm_r64_fallback,
    propose_r64_mx8,
};
use tessera_cuda_rocm_trellis as _;
use tessera_gpukit as _;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, Graph, Op, PathSeg, Port, Role, Row, Stage, TensorType};
use tessera_interp as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::module::bare_bounds;
use tessera_lower::{
    Backend, Compute, Device, Draft, Kernel, Knobs, Limits, Pins, Platform, Shape, Site, Source,
    Tree, Wants, explain, lower,
};
use tessera_run as _;
use tessera_run_device as _;
use tessera_testkit::graphs::{linear, push_node, turned, with_bf16_x, with_epi, with_stage};
/// Case tuples, several to a line.
macro_rules! cases {
    ($(($($x:expr),* $(,)?));* $(;)?) => { [$(($($x),*)),*] };
}
fn with_knobs(specs: &[&str]) -> Knobs {
    specs.iter().fold(Knobs::default(), |mut k, s| {
        k.parse(s).unwrap();
        k
    })
}
fn fixed_src(k: &dyn Kernel) -> (&'static str, &'static str) {
    let Source::Fixed { text, entry, .. } = k.source() else {
        panic!("expected fixed source");
    };
    (entry, text[Backend::Cuda])
}
fn step_names(g: &Graph, m: u64, d: &Device) -> Vec<&'static str> {
    let plan = lower(g, 0, &[(Rows, m)], d).unwrap();
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}
type Entry = (&'static str, &'static str, usize);
/// The first `propose_mm` draft's kernel, entry and read count.
fn mm_entry(g: &Graph, rows: u64, form: &str, specs: &[&str]) -> Option<Entry> {
    mm_draft(g, rows, form, with_knobs(specs), false).map(|(n, e, r, _)| (n, e, r))
}
fn pinned_tree<'a>(g: &'a Graph, rows: u64, pins: Pins, knobs: Knobs) -> Tree<'a> {
    let dev = Device::default().pinned(pins);
    let parts = dev.division();
    let r = [(Rows, rows)];
    let mut tree = Tree::upto(g, 0, Wants::ALL, &r, &[], &dev.pins, dev.kept, &parts, 0).unwrap();
    tree.knobs = knobs;
    tree
}
fn mm_tree<'a>(g: &'a Graph, rows: u64, form: &str, knobs: Knobs) -> Tree<'a> {
    pinned_tree(g, rows, Pins::all(named(form).expect("known form")), knobs)
}
type DraftInfo = (&'static str, &'static str, usize, tessera_lower::Load);
fn mm_draft(g: &Graph, rows: u64, form: &str, knobs: Knobs, mx8: bool) -> Option<DraftInfo> {
    let tree = mm_tree(g, rows, form, knobs);
    let root = tree.outputs[0].0;
    let drafts = if mx8 {
        propose_mm_mx8(&tree, root)?
    } else {
        propose_mm(&tree, root)?
    };
    let d = &drafts[usize::from(mx8)];
    Some((
        d.kernel.name(),
        fixed_src(&*d.kernel).0,
        d.reads.len(),
        d.kernel.load(0)?,
    ))
}
/// `count` sibling projections of one input.
fn sib_graph(rows: &[Dim], k: u64, n: u64, count: usize) -> Graph {
    let mut g = linear(rows, k, n);
    let y1 = g.entries[0].outputs[0].node;
    let y1 = &g.nodes[y1.0 as usize];
    let (x, ty) = (y1.args[0], y1.ty.clone());
    for i in 1..count {
        let mut w = g.weights[0].clone();
        w.path.push(PathSeg::Field(format!("p{i}")));
        let (wid, wty) = (g.weights.len() as u32, w.ty.clone());
        let wn = push_node(&mut g, Op::Weight(wid), Vec::new(), wty);
        g.weights.push(w);
        let mut out = g.entries[0].outputs[0].clone();
        out.node = push_node(&mut g, Op::Matmul, vec![x, wn], ty.clone());
        g.entries[0].outputs.push(out);
    }
    g
}
#[test]
fn linear_mm_entries() {
    let has = |src: &str, xs: &str| {
        for e in xs.split_whitespace() {
            assert!(src.contains(e), "missing {e}");
        }
    };
    let lin = "tessera_mm_bf16( tessera_mm_bf16_ks2( tessera_mm_bf16_sk( \
         FG_MX_R_DEF(FG_MX_NAME(r8), FG_MX_FSK_DEF(FG_MX_NAME(r8_sk), \
         FG_MX_FSK_DEF(FG_MX_NAME(r16_sk), tessera_mm_reduce( \
         FG_MX_R_DEF(FG_MX_NAME(r16), FG_MX_DEF(FG_MX_NAME(r64), \
         FG_MX_SK_DEF(FG_MX_NAME(r64_sk), FG_MX_DBUF_DEF(FG_MX_NAME(r64_dbuf), \
         FG_MX_DBUF_SK_DEF(FG_MX_NAME(r64_dbuf_sk),";
    let bf = "tessera_mm_bf64( tessera_mm_bf64_sk( tessera_mm_bf128( tessera_mm_bf128x128(";
    let mx = "tessera_mm_mxfp8_prep( tessera_mm_mxfp8_mx8( tessera_mm_mxfp8_mx8_sk(";
    has(linear_source(), lin);
    has(bf16_source(), bf);
    has(mx8_source(), mx);
    let i4 = "I4_PAIR(g32_r8, I4_PAIR(g32_r16, I4_PAIR(r8, I4_PAIR(r16, I4_PAIR(r64,";
    has(int4_source(), i4);
}
#[test]
fn fast_mm_selection() {
    let rows = [Dim::bounded(Rows, 1024)];
    let (bf, mx, ms) = ("fast_mm_bf16", "fast_mm_mxfp8", "fast_mm_mxfp8_sk");
    let sh = |k, n, m, f, sp: &[&str]| mm_entry(&linear(&rows, k, n), m, f, sp);
    let b64 = (bf, "tessera_mm_bf64", 2);
    let b64_sk = ("fast_mm_bf16_sk", "tessera_mm_bf64_sk", 2);
    assert_eq!(sh(4304, 1152, 16, "bf16", &[]), Some(b64_sk));
    assert_eq!(sh(4096, 12288, 64, "bf16", &[]), Some(b64));
    let (dsk, db) = ("tessera_mm_mxfp8_r64_dbuf_sk", "tessera_mm_mxfp8_r64_dbuf");
    let ks2 = Some((bf, "tessera_mm_bf16_ks2", 2));
    let sk1 = sh(36864, 1536, 8, "bf16", &["fast_mm_bf16_sk:splits=1"]);
    assert_eq!(sk1, ks2);
    for (splits, rows_n, kind, entry) in [(2, 256, ms, dsk), (1, 40, mx, db)] {
        let s = format!("fast_mm_mxfp8_sk:splits={splits}");
        let got = sh(12288, 6144, rows_n, "mxfp8", &[&s]);
        assert_eq!(got, Some((kind, entry, 2)));
    }
    assert_eq!(sh(6144, 576, 1, "mxfp8", &[]), None);
    assert!(sh(6144, 576, 4096, "mxfp8", &[]).is_some());
    assert_eq!(sh(128, 64, 8, "mxfp8", &[]), None);
    // Fused epilogues: residual, bias, SwiGLU, mul, silu, GELU, bias+residual.
    let base = linear(&rows, 4096, 12288);
    let y = base.entries[0].outputs[0].node.0 as usize;
    let out_ty = base.nodes[y].ty.clone();
    let (eb, em) = ("tessera_mm_bf16", "tessera_mm_mxfp8_r8");
    for (g, reads) in cases![
        (with_epi(base.clone(), 1), 3); (with_epi(base.clone(), 2), 3);
        (with_epi(base.clone(), 3), 3); (with_stage(base.clone(), Stage::Mul, Some(out_ty)), 3);
        (with_stage(base.clone(), Stage::Act(Act::Silu), None), 2)
    ] {
        assert_eq!(mm_entry(&g, 16, "bf16", &[]), Some((bf, eb, reads)));
        assert_eq!(mm_entry(&g, 8, "mxfp8", &[]), Some((mx, em, reads)));
    }
    for (mode, entry, reads) in [(6u8, eb, 3), (7, eb, 3), (8, "tessera_mm_bf64", 4)] {
        let got = mm_entry(&with_epi(base.clone(), mode), 16, "bf16", &[]);
        assert_eq!(got, Some((bf, entry, reads)));
    }
}
/// Fast-path diagnostics report rule and hardware rejections accurately.
#[test]
fn lowering_report_diagnostics() {
    let rows = [Dim::bounded(Rows, 1 << 24)];
    let plat = |b: &str, p| Platform {
        backend: b.into(),
        ..p
    };
    let cuda = plat("cuda", Platform::host(Limits::assumed()));
    let cuda_no_bf16 = plat("cuda", Platform::assumed(Limits::assumed()));
    let metal = plat("metal", Platform::assumed(Limits::assumed()));
    let mxfp8 = named("mxfp8").expect("mxfp8 form");
    let exp = |g: &Graph, m, d: &Device| explain(g, 0, &[(Rows, m)], d).unwrap();
    let dev_of = |p, f| Device::default().on(p).pinned(Pins::all(f));
    let g_ok = linear(&rows, 512, 256);
    let dev = dev_of(cuda.clone(), BF16_FORM);
    let r = exp(&g_ok, 1, &dev);
    assert!(!r.has_fallbacks(), "{}", r.format(10));
    assert!(r.warning("--explain-lowering").is_none());
    let g_unaligned = linear(&rows, 608, 256);
    let r = exp(&g_unaligned, 1, &dev_of(cuda, mxfp8));
    assert!(r.has_fallbacks());
    let msg = r.format(10);
    for want in ["fast_gemv", "k=608 is not a multiple of 128"] {
        assert!(msg.contains(want), "{msg}");
    }
    let warn = r.warning("--explain-lowering").expect("warning");
    for want in ["warning: lowering fell off fast path", "--explain-lowering"] {
        assert!(warn.contains(want), "{warn}");
    }
    assert!(!exp(&g_ok, 4096, &dev).has_fallbacks());
    let msg = exp(&g_ok, 1 << 23, &dev).format(9);
    assert!(msg.contains("exceeds 65535"), "{msg}");
    let r = exp(&g_ok, 8, &dev_of(cuda_no_bf16, BF16_FORM));
    assert!(r.has_fallbacks());
    let msg = r.format(10);
    for want in ["fast_mm", "requires fp16 tensor tiles"] {
        assert!(msg.contains(want), "{msg}");
    }
    assert!(!exp(&g_unaligned, 1, &dev_of(metal, mxfp8)).has_fallbacks());
    let g_mx = linear(&rows, 6144, 6144);
    let sm121 = sm121_platform();
    let sm90 = cuda_chip("sm_90", "NVIDIA H100", 132, 3350e9, sm121.limits);
    let d121 = dev_of(sm121, mxfp8);
    let want = ["fast_mm_mxfp8_prep", "fast_mm_mxfp8_mx8"];
    assert_eq!(step_names(&g_mx, 256, &d121), want);
    assert_eq!(step_names(&linear(&rows, 6144, 576), 2048, &d121), want);
    let pnames = step_names(&sib_graph(&rows, 6144, 2048, 2), 2048, &d121);
    let cnt = |k| pnames.iter().filter(|&&n| n == k).count();
    assert_eq!((cnt(want[0]), cnt(want[1])), (1, 2));
    let d90 = dev_of(sm90, mxfp8);
    assert_eq!(step_names(&g_mx, 256, &d90), ["fast_mm_mxfp8"]);
}
#[test]
fn fast_mm_loads() {
    let rows = [Dim::bounded(Rows, 512)];
    let (bf, bs) = ("fast_mm_bf16", "fast_mm_bf16_sk");
    let (mx, ms) = ("fast_mm_mxfp8", "fast_mm_mxfp8_sk");
    let (i4, i4s) = ("fast_mm_int4", "fast_mm_int4_sk");
    let (b, x, q) = ("bf16", "mxfp8", "int4_g32");
    let cases = cases![
        (4096, 12288, 16, b, bf, "bf16", false); (12288, 4096, 16, b, bf, "bf16_ks2", false);
        (36864, 1536, 8, b, bs, "bf16_sk", false); (2304, 24, 8, b, bs, "bf16_sk", false);
        (256, 24, 8, b, bf, "bf16_ks2", false); (6144, 576, 72, x, ms, "mxfp8_r64_dbuf_sk", true);
        (256, 64, 8, x, mx, "mxfp8_r8", true); (2304, 512, 8, x, ms, "mxfp8_r8_sk", true);
        (2304, 3072, 256, x, mx, "mxfp8_r64_dbuf", true); (6144, 4096, 8, x, mx, "mxfp8_r8", true);
        (6144, 576, 8, x, ms, "mxfp8_r8_sk", true); (12288, 6144, 16, x, mx, "mxfp8_r16", true);
        (6144, 576, 16, x, ms, "mxfp8_r16_sk", true); (12288, 6144, 24, x, mx, "mxfp8_r32", true);
        (6144, 576, 24, x, ms, "mxfp8_r32_sk", true);
        (2048, 4096, 256, x, mx, "mxfp8_r64_dbuf", true);
        (12288, 6144, 40, x, ms, "mxfp8_r64_dbuf_sk", true);
        (4096, 6144, 4, q, i4, "int4_g32_r8", false); (4096, 512, 8, q, i4s, "int4_g32_r8_sk", false);
        (4096, 6144, 12, q, i4, "int4_g32_r8", false); (4096, 512, 16, q, i4s, "int4_g32_r8_sk", false);
        (4096, 6144, 256, q, i4, "int4_r64", false); (4096, 2048, 32, q, i4s, "int4_r64_sk", false)
    ];
    for (k, n, m, form, want_kind, want_entry, want_e4m3) in cases {
        let (kind, entry, reads, load) =
            mm_draft(&linear(&rows, k, n), m, form, Knobs::default(), false)
                .expect("matched fast_mm");
        let want_entry = format!("tessera_mm_{want_entry}");
        assert_eq!((kind, entry, reads), (want_kind, want_entry.as_str(), 2));
        let (t, g8) = (&load.trip, entry.contains("g32_r8"));
        let ok = if g8 {
            t.float > 0.0 && t.bf16_flops == 0.0
        } else {
            t.bf16_flops > 0.0
        };
        assert!(
            ok && t.loads > 0.0 && t.width > 0.0 && (t.e4m3 > 0.0) == want_e4m3,
            "{entry}"
        );
    }
    for (n, m, wk, we) in cases![(6144, 12, i4, "g32_r16"); (512, 16, i4s, "g32_r16_sk")] {
        let g = with_bf16_x(linear(&rows, 4096, n));
        let (k, e, r, l) = mm_draft(&g, m, q, Knobs::default(), false).expect(we);
        assert_eq!((k, e, r), (wk, format!("tessera_mm_int4_{we}").as_str(), 2));
        assert_eq!((l.trip.bf16_flops, l.trip.float), (512.0, 0.0));
    }
    let sh_bf = |k, n, sp: &[&str]| mm_entry(&linear(&rows, k, n), 16, "bf16", sp);
    for (k, n, groups, e) in [(12288, 4096, 0, ""), (4096, 12288, 2048, "_ks2")] {
        let sp = format!("fast_mm_bf16:split_groups={groups}");
        let e = format!("tessera_mm_bf16{e}");
        assert_eq!(sh_bf(k, n, &[&sp]), Some((bf, e.as_str(), 2)));
    }
    let g_mx = linear(&rows, 6144, 6144);
    let mx = |r, sp| mm_draft(&g_mx, r, "mxfp8", with_knobs(sp), true).map(|(n, e, _, _)| (n, e));
    let (mn, ms) = ("fast_mm_mxfp8_mx8", "fast_mm_mxfp8_mx8_sk");
    let (en, es) = ("tessera_mm_mxfp8_mx8", "tessera_mm_mxfp8_mx8_sk");
    assert!(mx(32, &[]).is_none());
    assert_eq!(mx(32, &["fast_mm_mxfp8_mx8:min_rows=32"]), Some((mn, en)));
    assert!(mx(128, &["fast_mm_mxfp8_mx8:min_rows=256"]).is_none());
    let sk41 = ["fast_mm_mxfp8_sk:splits=4", "fast_mm_mxfp8_mx8_sk:splits=1"];
    assert_eq!(mx(256, &sk41), Some((mn, en)));
    assert_eq!(mx(256, &["fast_mm_mxfp8_mx8_sk:splits=2"]), Some((ms, es)));
    let k_blk = with_knobs(&["fast_mm_bf16:min_blocks=3"]);
    let g_blk = linear(&rows, 4096, 12288);
    let (_, e_base, _, _) = mm_draft(&g_blk, 16, "bf16", Knobs::default(), false).unwrap();
    let (_, e_blk, _, _) = mm_draft(&g_blk, 16, "bf16", k_blk.clone(), false).unwrap();
    assert_eq!(e_base, e_blk);
    let tree = mm_tree(&g_blk, 16, "bf16", k_blk);
    let d_blk = &propose_mm(&tree, tree.outputs[0].0).unwrap()[0];
    let src = fixed_src(&*d_blk.kernel).1;
    assert!(src.contains("#define MM_BF16_BLK 3"));
}
#[test]
fn mx8_evict_knob() {
    assert_eq!(bare_bounds(mx8_source(), Backend::Cuda), 0);
    assert!(Knobs::default().parse("fast_mm_mxfp8_mx8:evict=2").is_err());
    let ev0 = with_knobs(&["fast_mm_mxfp8_mx8:evict=0"]);
    let check_pair = |base: &[Draft], alt: &[Draft], raw: bool| {
        assert_eq!(base.len(), alt.len());
        for (b, a) in base.iter().zip(alt.iter()) {
            let (sb, sa) = (fixed_src(&*b.kernel).1, fixed_src(&*a.kernel).1);
            if raw {
                assert_eq!(sb, mx8_source());
            } else {
                assert!(!sb.starts_with("#define MM_MX8_EVICT"));
            }
            assert!(sa.starts_with("#define MM_MX8_EVICT 0\n"));
            assert_ne!(b.kernel.load_key(), a.kernel.load_key());
        }
    };
    let rows = [Dim::bounded(Rows, 256)];
    let tree_bf16 = |g, r, k| {
        let mut t = mm_tree(g, r, "mxfp8", k);
        t.compute = Compute::Bf16;
        t
    };
    // 128x128 mx8: non-split and split-K (prep + matmul + reduce).
    let g128 = linear(&rows, 6144, 6144);
    let mxfp8 = named("mxfp8").unwrap();
    let mx_out = Pins::all(mxfp8).site(Site::Matmul, mxfp8).outputs(mxfp8);
    let (ev, sk) = ("fast_mm_mxfp8_mx8:evict=0", "fast_mm_mxfp8_mx8_sk:splits=2");
    for (pins, s0, s1, want, raw) in [
        (Pins::all(mxfp8), &[][..], &[ev][..], 2, true),
        (mx_out, &[sk][..], &[ev, sk][..], 3, false),
    ] {
        let t0 = pinned_tree(&g128, 128, pins.clone(), with_knobs(s0));
        let t1 = pinned_tree(&g128, 128, pins, with_knobs(s1));
        let d0 = propose_mm_mx8(&t0, t0.outputs[0].0).unwrap();
        let d1 = propose_mm_mx8(&t1, t1.outputs[0].0).unwrap();
        assert_eq!(d0.len(), want);
        check_pair(&d0, &d1, raw);
    }
    // 64x64 r64 mx8 prep + matmul.
    let g64 = linear(&rows, 2048, 2048);
    let r0 = tree_bf16(&g64, 32, Knobs::default());
    let r1 = tree_bf16(&g64, 32, ev0.clone());
    let d0 = propose_r64_mx8(&r0, r0.outputs[0].0).unwrap();
    let d1 = propose_r64_mx8(&r1, r1.outputs[0].0).unwrap();
    check_pair(&d0, &d1, true);
    // Multi-output r64 mx8 prep + matmul.
    let mut gm = sib_graph(&rows, 2048, 1024, 2);
    let (y1, y2) = (gm.entries[0].outputs[0].node, gm.entries[0].outputs[1].node);
    let ty = gm.nodes[y1.0 as usize].ty.clone();
    let add = Op::Row(Row(vec![Stage::Add]));
    let mul = Op::Row(Row(vec![Stage::Mul]));
    gm.entries[0].outputs[0].node = push_node(&mut gm, add, vec![y1, y2], ty.clone());
    gm.entries[0].outputs[1].node = push_node(&mut gm, mul, vec![y1, y2], ty);
    let m0 = tree_bf16(&gm, 32, Knobs::default());
    let m1 = tree_bf16(&gm, 32, ev0);
    let d0 = propose_mm_multi_mx8(&m0, m0.node(m0.outputs[0].0).args[1]).unwrap();
    let d1 = propose_mm_multi_mx8(&m1, m1.node(m1.outputs[0].0).args[1]).unwrap();
    check_pair(&d0, &d1, true);
}
/// A CUDA platform whose `name` picks a chip cost model.
pub(crate) fn cuda_chip(arch: &str, name: &str, units: usize, bw: f64, limits: Limits) -> Platform {
    Platform {
        backend: "cuda".into(),
        arch: arch.into(),
        name: name.into(),
        units,
        bandwidth: bw,
        ..Platform::host(limits)
    }
}
fn sm121_platform() -> Platform {
    let limits = Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    };
    let mut sm121 = cuda_chip("sm_121", "NVIDIA GB10", 48, 273e9, limits);
    sm121.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
    sm121
}
#[test]
fn bf16_inputs_skip_widen() {
    let g = with_bf16_x(linear(&[Dim::bounded(Rows, 256)], 4096, 4096));
    let cuda = Device::default().on(sm121_platform());
    for (w_form, list) in cases![
        ("bf16", &[1u64, 16, 64, 256][..]); ("mxfp8", &[1, 16, 64]); ("int4_g32", &[1, 16]);
        ("rocmfp4", &[1, 16]); ("rocmfp4_fast", &[1, 16]); ("rocmfp2", &[1, 16]);
        ("trellis_k4", &[1, 64])
    ] {
        let pins = Pins::all(named(w_form).unwrap())
            .site(Site::Matmul, BF16_FORM)
            .outputs(BF16_FORM);
        let dev = cuda.clone().pinned(pins);
        for &rows in list {
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).expect("lowers");
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            let cast = names
                .iter()
                .any(|n| n.contains("widen") || n.contains("narrow"));
            assert!(!cast, "{w_form} rows={rows}: unexpected cast in {names:?}");
            let has = |d| {
                plan.steps
                    .iter()
                    .any(|s| fixed_src(&*s.kernel).1.contains(d))
            };
            let both = has("#define X_BF16 1") && has("#define Y_BF16 1");
            assert!(both, "{w_form} {rows}");
        }
    }
}
#[test]
fn cuda_trellis_selection() {
    let rows = [Dim::bounded(Rows, 2048)];
    let cuda = sm121_platform();
    let form = named("trellis_k4").unwrap();
    let dev = Device::default()
        .on(cuda.clone())
        .pinned(Pins::default().pin("w", form));
    let g = turned(&rows);
    let split = lower(&g, 0, &[(Rows, 16)], &dev).unwrap();
    assert!(split.counters.is_some());
    assert_eq!(step_names(&g, 16, &dev), ["trellis_turned_trellis_k4"]);
    let prep = ["trellis_prep_f16", "trellis_turned_f16_trellis_k4"];
    for m in [24, 64] {
        assert_eq!(step_names(&g, m, &dev), prep);
    }
    let tr_rot = named("trellis_k4_rot").unwrap();
    let dev_rot = Device::default().on(cuda.clone()).pinned(Pins::all(tr_rot));
    let g2k = linear(&rows, 2048, 2048);
    let red = [prep[0], prep[1], "trellis_reduce_epi"];
    assert_eq!(step_names(&g2k, 52, &dev_rot), red);
    assert_eq!(step_names(&with_epi(g2k.clone(), 6), 64, &dev_rot), red);
    let g4k = linear(&rows, 4096, 4096);
    assert_eq!(step_names(&with_epi(g4k, 8), 257, &dev_rot), prep);
    let mut dev_k = Device::default().on(cuda).pinned(Pins::all(tr_rot));
    dev_k.knobs = with_knobs(&[
        "trellis_turned:t8_min_blocks=3",
        "trellis_turned:prep_min_blocks=2",
        "trellis_turned:reduce_min_blocks=5",
    ]);
    let plan = lower(&g2k, 0, &[(Rows, 52)], &dev_k).unwrap();
    let src = |i: usize| fixed_src(&*plan.steps[i].kernel).1;
    assert!(
        src(0).contains("#define DTR_FORCE_FP16 1") && src(0).contains("#define DTR_PREP_BLK 2")
    );
    assert!(src(1).contains("#define DTR_T8_BLK 3"));
    assert!(src(2).contains("#define DTR_RED_BLK 5"));
}
fn norm_mxfp8_graph(rows_max: u64) -> Graph {
    use tessera_graph::{DimExpr, Output, Weight as GWeight};
    let mut g = linear(&[Dim::bounded(Rows, rows_max)], 4096, 4096);
    let args = &g.nodes[g.entries[0].outputs[0].node.0 as usize].args;
    let (inp, w1) = (args[0], args[1]);
    let ty = g.nodes[inp.0 as usize].ty.clone();
    let port = g.entries[0].inputs.len() as u32;
    g.entries[0].inputs.push(Port {
        role: Role::Logits,
        ty: ty.clone(),
    });
    let res = push_node(&mut g, Op::Input { entry: 0, port }, vec![], ty.clone());
    let add = Op::Row(Row(vec![Stage::Add]));
    let sum = push_node(&mut g, add, vec![inp, res], ty.clone());
    let push_w = |g: &mut Graph, name: &str, ty: TensorType| {
        let idx = g.weights.len() as u32;
        let path = vec![PathSeg::Field(name.into())];
        g.weights.push(GWeight {
            path,
            ty: ty.clone(),
        });
        push_node(g, Op::Weight(idx), vec![], ty)
    };
    let norm_ty = TensorType::new(vec![DimExpr::Const(4096)], DType::F32);
    let nw = push_w(&mut g, "norm", norm_ty);
    let rms = Op::Row(Row(vec![Stage::RmsNorm { eps: 1e-5 }]));
    let norm = push_node(&mut g, rms, vec![sum, nw], ty.clone());
    let w2_ty = g.nodes[w1.0 as usize].ty.clone();
    let w2 = push_w(&mut g, "w2", w2_ty);
    let h = push_node(&mut g, Op::Matmul, vec![norm, w1], ty.clone());
    let y = push_node(&mut g, Op::Matmul, vec![h, w2], ty);
    g.entries[0].outputs = [y, sum]
        .map(|node| Output {
            node,
            role: Role::Logits,
        })
        .into();
    g
}
fn norm_mxfp8_device(knobs: Knobs) -> Device {
    let mxfp8 = named("mxfp8").expect("mxfp8");
    let f32f = tessera_lower::form::F32_FORM;
    let pins = Pins::all(mxfp8).pin("*norm*", f32f).site(Site::Norm, mxfp8);
    let pins = pins.site(Site::Matmul, mxfp8).site(Site::Residual, f32f);
    let mut dev = Device::default().on(sm121_platform()).pinned(pins);
    dev.knobs = knobs;
    dev
}
#[test]
fn mxfp8_edges_skip_prep() {
    let dev = norm_mxfp8_device(Knobs::default());
    let ns = step_names(&norm_mxfp8_graph(128), 64, &dev);
    let cast = |n: &&str| n.contains("widen") || n.contains("narrow");
    let prep = ns.contains(&"fast_mm_mxfp8_prep") || !ns.contains(&"fast_norm_mxfp8");
    assert!(!ns.iter().any(cast) && !prep, "{ns:?}");
}
#[test]
fn bf16_norm_blk_knobs() {
    use tessera_graph::DimExpr;
    for bad in [
        "fast_mm_bf16:bf64_min_blocks=4",
        "fast_mm_bf16_sk:bf64_min_blocks=4",
        "fast_mm_bf16:bf128_min_blocks=3",
        "fast_mm_bf16:bf128x128_min_blocks=3",
        "fast_norm_mxfp8:min_blocks=7",
    ] {
        assert!(Knobs::default().parse(bad).is_err(), "accepted {bad}");
    }
    let rows = [Dim::bounded(Rows, 2048)];
    let (g_tall, g_sk) = (linear(&rows, 512, 4096), linear(&rows, 4096, 128));
    let g_big = with_bf16_x(linear(&rows, 512, 2048));
    let g_b2 = with_epi(linear(&rows, 1024, 4096), 8 | 16);
    type Prop = fn(&Tree, tessera_lower::T) -> Option<Vec<Draft>>;
    let bf16 = Pins::all(BF16_FORM);
    let chk = |g, m, prop: Prop, tag: &str, v: u32| {
        let (k, f) = if tag == "bf64_sk" {
            ("fast_mm_bf16_sk", "bf64")
        } else {
            ("fast_mm_bf16", tag)
        };
        let sp = format!("{k}:{f}_min_blocks={v}");
        let want_e = format!("tessera_mm_{tag}");
        let want_d = format!("#define MM_{}_BLK {v}", tag.to_uppercase());
        let t0 = pinned_tree(g, m, bf16.clone(), Knobs::default());
        let t1 = pinned_tree(g, m, bf16.clone(), with_knobs(&[&sp]));
        let d0 = &prop(&t0, t0.outputs[0].0).expect(&sp)[0];
        let d1 = &prop(&t1, t1.outputs[0].0).expect(&sp)[0];
        let ((e0, s0), (e1, s1)) = (fixed_src(&*d0.kernel), fixed_src(&*d1.kernel));
        assert_eq!((e0, e1), (want_e.as_str(), want_e.as_str()), "{sp}");
        let ok = !s0.starts_with(&want_d) && s1.starts_with(&want_d);
        assert!(ok && d0.kernel.load_key() != d1.kernel.load_key(), "{sp}");
    };
    chk(&g_tall, 128, propose_mm, "bf64", 3);
    chk(&g_sk, 64, propose_mm, "bf64_sk", 3);
    chk(&g_tall, 128, propose_mm_bf128, "bf128", 1);
    chk(&g_big, 512, propose_mm, "bf128x128", 1);
    chk(&g_big, 512, propose_mm_r64_fallback, "bf64", 3);
    chk(&g_b2, 16, propose_mm, "bf64_sk", 3);
    // Scoped splits veto matches unscoped in mxfp8_wide_site.
    let g_wide = linear(&rows, 6144, 128);
    let wide = |sp| {
        let t = mm_tree(&g_wide, 8, "mxfp8", with_knobs(&[sp]));
        let r = t.outputs[0].0;
        (
            fixed_src(&*propose_mm(&t, r).unwrap()[0].kernel).0,
            propose_mm_mxfp8_wide(&t, r).is_some(),
        )
    };
    let w_un = wide("fast_mm_mxfp8_sk:splits=1");
    assert_eq!(w_un, ("tessera_mm_mxfp8_r8", false));
    assert_eq!(wide("fast_mm_mxfp8_sk:splits=1,rows=8..8"), w_un);
    let r8_sk = wide("fast_mm_mxfp8_sk:splits=1,rows=16..16").0;
    assert_eq!(r8_sk, "tessera_mm_mxfp8_r8_sk");
    // Verify plan-Rows scoping when tensor rows are 2*Rows.
    let scale_rows = |mut g: Graph| -> Graph {
        let r2 = DimExpr::Mul(Box::new(Rows.into()), Box::new(2u64.into()));
        let rw = |ty: &mut TensorType| {
            for d in &mut ty.shape.0 {
                if *d == Rows.into() {
                    *d = r2.clone();
                }
            }
        };
        g.entries[0].inputs.iter_mut().for_each(|i| rw(&mut i.ty));
        g.nodes.iter_mut().for_each(|n| rw(&mut n.ty));
        g
    };
    let g_tall_2r = scale_rows(linear(&rows, 512, 4096));
    for (r, want) in [(64, true), (128, false)] {
        let sp = format!("fast_mm_bf16:bf64_min_blocks=3,rows={r}..{r}");
        let t = pinned_tree(&g_tall_2r, 64, bf16.clone(), with_knobs(&[&sp]));
        let s = fixed_src(&*propose_mm(&t, t.outputs[0].0).unwrap()[0].kernel).1;
        assert_eq!(s.starts_with("#define MM_BF64_BLK 3\n"), want);
    }
    // fast_norm_mxfp8:min_blocks default, override, load_key, and 2*Rows scoping.
    let norm_src = |g: &Graph, m: u64, k: Knobs| {
        let steps = lower(g, 0, &[(Rows, m)], &norm_mxfp8_device(k))
            .unwrap()
            .steps;
        let st = steps
            .iter()
            .find(|s| s.kernel.name() == "fast_norm_mxfp8")
            .unwrap();
        (fixed_src(&*st.kernel).1, st.kernel.load_key().unwrap())
    };
    let g_norm = norm_mxfp8_graph(128);
    let (ns0, nk0) = norm_src(&g_norm, 64, Knobs::default());
    let (ns1, nk1) = norm_src(&g_norm, 64, with_knobs(&["fast_norm_mxfp8:min_blocks=6"]));
    assert!(ns0 == mx8_source() && ns1.starts_with("#define MM_NORM_BLK 6\n") && nk0 != nk1);
    let g_norm_2r = scale_rows(norm_mxfp8_graph(128));
    for (r, want) in [(64, true), (128, false)] {
        let sp = format!("fast_norm_mxfp8:min_blocks=5,rows={r}..{r}");
        let got = norm_src(&g_norm_2r, 64, with_knobs(&[&sp])).0;
        assert_eq!(got.starts_with("#define MM_NORM_BLK 5\n"), want);
    }
}
#[test]
fn mx8_epilogue_reads() {
    let base = linear(&[Dim::bounded(Rows, 512)], 6144, 6144);
    let y = base.entries[0].outputs[0].node.0 as usize;
    let out_ty = base.nodes[y].ty.clone();
    let tanh = with_stage(base.clone(), Stage::Act(Act::Tanh), None);
    for g in [
        with_epi(base.clone(), 1),
        with_epi(base.clone(), 2),
        with_epi(base.clone(), 9),
        with_stage(tanh, Stage::Mul, Some(out_ty)),
    ] {
        let (_, entry, _, load) = mm_draft(&g, 256, "mxfp8", Knobs::default(), true).expect("mx8");
        assert_eq!(load.reads.len(), 3, "{entry}");
    }
}
/// Six 4 MB sibling weights stream on GB10, like serving.
#[test]
fn gb10_sibling_rows() {
    let pins = Pins::all(named("mxfp8").expect("mxfp8"));
    let dev = Device::guess(&tessera_lower::Settings::default())
        .on(sm121_platform())
        .pinned(pins)
        .with_compute(Compute::Bf16);
    let mut g = sib_graph(&[Dim::bounded(Rows, 8)], 2048, 2048, 6);
    for i in 0..6 {
        let y = g.entries[0].outputs[i].node;
        let op = Op::Row(Row(vec![Stage::Scale(1.0)]));
        let ty = g.nodes[y.0 as usize].ty.clone();
        g.entries[0].outputs[i].node = push_node(&mut g, op, vec![y], ty);
    }
    let fused = |s: &tessera_lower::Step| matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry.contains("_r8_m"));
    let any = |r| {
        let plan = lower(&g, 0, &[(Rows, r)], &dev).unwrap();
        plan.steps.iter().any(fused)
    };
    assert_eq!((any(2), any(4), any(8)), (false, false, true));
}
#[test]
fn int4_knobs() {
    let (i4, sk, rs) = ("fast_mm_int4", "fast_mm_int4_sk", [Dim::bounded(Rows, 256)]);
    let ng = |p, s| Knobs::default().parse(&format!("{p}:{s}")).is_err();
    let bs = "evict=2 min_blocks=9 wide_min_blocks=7 tall_min_blocks=3 wide_rows=9 tall_rows=65";
    assert!(bare_bounds(int4_source(), Backend::Cuda) == 0 && bs.split(' ').all(|s| ng(i4, s)));
    let (h, s, q) = (linear(&rs, 6144, 38720), linear(&rs, 4096, 512), "int4_g32");
    let (hb, sb) = (with_bf16_x(h.clone()), with_bf16_x(s.clone()));
    let e = |m, sp| mm_entry(&hb, m, q, &[&format!("{i4}:{sp}")]).unwrap().1;
    let (g8, g8s) = ("tessera_mm_int4_g32_r8", "tessera_mm_int4_g32_r8_sk");
    let (g16, g16s) = ("tessera_mm_int4_g32_r16", "tessera_mm_int4_g32_r16_sk");
    let (l8, l16, src) = ("tessera_mm_int4_r8", "tessera_mm_int4_r16", int4_source());
    assert!(ng(sk, "tall_min_blocks=3") && e(15, "tall_rows=8") == "tessera_mm_int4_r64");
    assert!(e(6, "wide_rows=4") == g16 && e(24, "tall_rows=32") == g16);
    let run = |t: &Tree| propose_mm(t, t.outputs[0].0).unwrap();
    let rd = "fast_mm_int4_sk:reduce_min_blocks=4";
    for (g, p, sf) in [(&hb, i4, ""), (&sb, sk, "_sk")] {
        for (m, w, k) in [(4, "r8", ""), (15, "r16", "wide_"), (60, "r64", "tall_")] {
            let b = run(&mm_tree(g, m, q, Knobs::default()));
            let (sp, we) = (format!("{p}:{k}min_blocks=1"), format!("{w}{sf}"));
            let ka = with_knobs(&[&sp, "fast_mm_int4:evict=1", rd]);
            let a = run(&mm_tree(g, m, q, ka));
            let ((be, bs), (_, s0)) = (fixed_src(&*b[0].kernel), fixed_src(&*a[0].kernel));
            assert!(be.ends_with(&we) && bs.ends_with(src) && s0.contains("MM_I4_EVICT 1"));
            assert!(s0.contains(&format!("#define MM_I4_{}_BLK 1", we.to_uppercase())));
            assert!((0..b.len()).all(|i| b[i].kernel.load_key() != a[i].kernel.load_key()));
            assert!(b.len() < 2 || fixed_src(&*a[1].kernel).1.contains("#define MM_RED_BLK 4"));
        }
    }
    // Legacy 128-thread entry names stay isolated on rocmfp* forms.
    let ent = |g, m, f| fixed_src(&*run(&mm_tree(g, m, f, Knobs::default()))[0].kernel);
    for (f, c) in [("rocmfp4", 1), ("rocmfp4_fast", 2), ("rocmfp2", 3)] {
        let d8 = run(&mm_tree(&h, 4, f, Knobs::default()));
        let (e8, n8) = (fixed_src(&*d8[0].kernel).0, d8[0].kernel.needs());
        assert_eq!(
            (e8, n8.group_threads, n8.group_bytes),
            (l8, 128, 16 * 76 * 4)
        );
        assert_eq!(ent(&h, 12, f).0, l16);
        let s60 = ent(&h, 60, f).1;
        assert!(s60.contains(&format!("#define MM_I4_FORM {c}")));
    }
    // Versioned 256-thread int4_g32 entries, F32 Exact routing, and presets.
    for (g, m, want, smem, bf) in cases![
        (&h, 4u64, g8, 8 * 296 * 4, false); (&h, 12, g8, 8 * 296 * 4, false);
        (&hb, 4, g8, (8 * 512 + 8 * 296) * 4, false); (&hb, 12, g16, 16 * 148 * 4, true)
    ] {
        let d = run(&mm_tree(g, m, q, Knobs::default()));
        let (nd, (e0, s0)) = (d[0].kernel.needs(), fixed_src(&*d[0].kernel));
        assert_eq!((e0, nd.group_threads, nd.group_bytes), (want, 256, smem));
        assert_eq!((nd.fp16_tile, nd.bf16_tile), (false, bf));
        assert_eq!(s0.contains("#define X_BF16 1"), std::ptr::eq(g, &hb));
    }
    let p = |a| Platform::preset("cuda", a).unwrap();
    let (p121, p75) = (p("sm_121"), p("sm_75"));
    let chk = |plat: &Platform, f, (k, n, m, xb, ks), fav, (we, gr, th): (&str, _, _)| {
        let g = linear(&rs, k, n);
        let g = if xb { with_bf16_x(g) } else { g };
        let pins = Pins::all(named(f).unwrap());
        let mut d = Device::default().on(plat.clone()).pinned(pins);
        if fav {
            d = d.favoring("fast_mm").requiring_favored(true);
        }
        if ks > 0 {
            d.set_knobs(&with_knobs(&[&format!("{sk}:splits={ks}")]));
        }
        let st = &lower(&g, 0, &[(Rows, m)], &d).unwrap().steps;
        let ln = st[0].kernel.launches(&st[0]).remove(0).bound(&|_| None);
        let (ln, ns) = (ln.unwrap(), 1 + we.ends_with("_sk") as usize);
        assert_eq!(fixed_src(&*st[0].kernel).0, we);
        assert_eq!((st.len(), ln.shape), (ns, Shape::grid(gr, th)));
        assert!(ks <= 1 || ln.args.last().and_then(|a| a.u32()) == Some(ks));
    };
    // Default selection and row-tiled M=9..16 grids.
    for (plat, cfg, want) in cases![
        (&p121, (3072u64, 32768u64, 4u64, true, 0u32), (g8, (2048, 1), 256)); (&p121, (3072, 32768, 12, true, 0), (g16, (2048, 1), 256));
        (&p121, (256, 16, 9, false, 1), (g8, (1, 2), 256)); (&p121, (1024, 2048, 12, false, 1), (g8, (128, 2), 256));
        (&p121, (3072, 512, 16, false, 4), (g8s, (128, 2), 256)); (&p75, (3072, 2048, 9, true, 0), (g8, (128, 2), 256));
        (&p75, (3072, 512, 16, true, 4), (g8s, (128, 2), 256)); (&p121, (3072, 2_097_152, 12, true, 0), (g16, (131_072, 1), 256))
    ] {
        chk(plat, q, cfg, false, want);
    }
    // Reject dims above u32::MAX, keep N*K > u32::MAX valid.
    let big = u32::MAX as u64 + 1;
    for (k, n) in [(big, 16u64), (256u64, big)] {
        let g = linear(&rs, k, n);
        let t = mm_tree(&g, 4, q, Knobs::default());
        assert!(propose_mm(&t, t.outputs[0].0).is_none());
    }
    // Parity shapes lower to intended entries and grids across presets.
    let (r64, r64s) = ("tessera_mm_int4_r64", "tessera_mm_int4_r64_sk");
    for (f, cfg, want) in cases![
        (q, (768u64, 2048u64, 3u64, true, 0u32), (g8, (128, 1), 256)); (q, (3072, 512, 3, true, 4), (g8s, (128, 1), 256));
        (q, (3072, 512, 12, true, 4), (g16s, (128, 1), 256)); (q, (2048, 1024, 64, true, 0), (r64s, (64, 1), 256));
        (q, (1024, 1024, 40, false, 0), (r64s, (32, 1), 256)); (q, (1024, 2048, 128, true, 1), (r64, (16, 2), 256));
        ("rocmfp4", (1024, 2048, 4, true, 0), (l8, (128, 1), 128)); ("rocmfp4", (1024, 2048, 12, false, 0), (l16, (128, 1), 128));
        ("rocmfp2", (1024, 2048, 4, true, 0), (l8, (128, 1), 128))
    ] {
        chk(&p121, f, cfg, true, want);
    }
}
