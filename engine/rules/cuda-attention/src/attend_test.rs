use super::*;
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{
    Act, Attend, DType, Dim, Entry, EntryKind, Graph, Mask, Node, NodeId, Op, Output, Port, Role,
    Select, Stage, TensorType, View,
};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM, Load};
use tessera_lower::{Device, Pins, Tree, kept};
use tessera_rule_cases::testing::indexer::indexer_parity;

pub(super) type Check = fn(&Tree, T) -> Option<Result<Vec<Draft>, String>>;

pub(super) fn push(g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType) -> NodeId {
    let id = NodeId(g.nodes.len() as u32);
    g.nodes.push(Node {
        op,
        args,
        ty,
        numerics: None,
    });
    id
}

fn f32_ty(s: &[tessera_graph::DimName]) -> TensorType {
    let dims: Vec<_> = s.iter().copied().map(Into::into).collect();
    TensorType::new(dims, DType::F32)
}

pub(super) fn kept_dev(f: &'static dyn Load) -> Device {
    Device::default().pinned(Pins::default().kept(f))
}

fn with_knob(mut dev: Device, spec: &str) -> Device {
    dev.knobs.parse(spec).unwrap();
    dev
}

pub(super) fn draft_out(t: &Tree, f: Check) -> Vec<Draft> {
    f(t, t.outputs[0].0).unwrap().unwrap()
}

pub(super) fn draft_cuda_text(d: &Draft) -> &'static str {
    match d.kernel.source() {
        Source::Fixed { text, .. } => text[Backend::Cuda],
        Source::Made(_) => "",
    }
}

fn entry_of(t: &Tree, f: Check) -> String {
    draft_out(t, f)[0].kernel.source().entry().to_owned()
}

pub(super) fn base_graph(rows: u64, h: u64, kvh: u64, d: u64) -> Graph {
    let (b, f) = (Dim::bounded, Dim::fixed);
    Graph::new(vec![
        b(Seqs, 2),
        b(Rows, rows),
        b(Context, 4096),
        f(Heads, h),
        f(KvHeads, kvh),
        f(HeadDim, d),
    ])
}

pub(super) fn add_inputs(g: &mut Graph, specs: &[(Role, TensorType)]) -> Vec<NodeId> {
    let (mut ids, mut inputs) = (vec![], vec![]);
    for (p, (role, ty)) in specs.iter().enumerate() {
        let op = Op::Input {
            entry: 0,
            port: p as u32,
        };
        ids.push(push(g, op, vec![], ty.clone()));
        inputs.push(Port {
            role: *role,
            ty: ty.clone(),
        });
    }
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs,
        outputs: vec![],
    });
    ids
}

pub(super) fn set_out(g: &mut Graph, node: NodeId) {
    g.entries[0].outputs.push(Output {
        role: Role::Logits,
        node,
    });
}

fn ring_graph_sinks(heads: u64, kv_heads: u64, width: u64, mla: bool, sinks: bool) -> Graph {
    let mut g = base_graph(4, heads, kv_heads, width);
    let q_ty = f32_ty(&[Rows, Heads, HeadDim]);
    let kv_ty = f32_ty(&[Rows, KvHeads, HeadDim]);
    let kept_ty = f32_ty(&[Seqs, Context, KvHeads, HeadDim]);
    let ids = TensorType::new([Rows], DType::U32);
    let mut specs = vec![(Role::Tokens, q_ty.clone()), (Role::Tokens, kv_ty.clone())];
    if !mla {
        specs.push((Role::Tokens, kv_ty));
    }
    specs.extend([(Role::Slots, ids.clone()), (Role::Positions, ids)]);
    let ins = add_inputs(&mut g, &specs);
    let (v_in, sl, pos) = if mla {
        (ins[1], ins[2], ins[3])
    } else {
        (ins[2], ins[3], ins[4])
    };
    g.kept.push(kept_ty.clone());
    let k = push(
        &mut g,
        Op::Append(0),
        vec![ins[1], sl, pos],
        kept_ty.clone(),
    );
    let v = if mla {
        k
    } else {
        g.kept.push(kept_ty.clone());
        push(&mut g, Op::Append(1), vec![v_in, sl, pos], kept_ty)
    };
    let mut args = vec![ins[0], k, v, sl, pos];
    if sinks {
        let sink_ty = f32_ty(&[Heads]);
        let si = g.weights.len() as u32;
        g.weights.push(tessera_graph::Weight {
            path: vec![tessera_graph::PathSeg::Field("sinks".into())],
            ty: sink_ty.clone(),
        });
        args.push(push(&mut g, Op::Weight(si), vec![], sink_ty));
    }
    let att = Attend {
        mask: Mask::Back(511),
        scale: 0.125,
        picked: false,
        ragged: true,
        sinks,
        rel_bias: false,
        tree: false,
        slot_bias: false,
    };
    let out = push(&mut g, Op::Attend(att), args, q_ty);
    set_out(&mut g, out);
    g
}

pub(super) fn ring_graph(heads: u64, kv_heads: u64, width: u64, mla: bool) -> Graph {
    ring_graph_sinks(heads, kv_heads, width, mla, false)
}

pub(super) fn ring_tree<'a>(g: &'a Graph, dev: &Device, rows: u64) -> Tree<'a> {
    let mut tree = super::stage_test::paged_tree(g, dev, rows);
    tree.chip.clone_from(&dev.platform.arch);
    tree
}

pub(super) fn slice_latent(g: &mut Graph) {
    use tessera_graph::DimName::Ffn;
    g.dims.push(Dim::fixed(Ffn, MLA_LATENT as u64));
    let att = g.entries[0].outputs[0].node;
    let sl = View::Slice {
        axis: 2,
        start: 0.into(),
        len: (MLA_LATENT as u64).into(),
    };
    let node = push(g, Op::View(sl), vec![att], f32_ty(&[Rows, Heads, Ffn]));
    g.entries[0].outputs[0].node = node;
}

/// A GQA/MLA step of `draft` over its reads.
pub(super) fn gqa_step(draft: &Draft) -> tessera_lower::Step {
    let n = draft.reads.len().max(6) as u32;
    let reads = (0..n).map(|i| tessera_lower::Slot::floats(i, 16)).collect();
    tessera_lower::Step {
        kernel: draft.kernel.clone(),
        rule: "fast_gqa_attend",
        site: None,
        reads,
        write: tessera_lower::Slot::floats(n, 16),
        also: vec![],
        covers: vec![],
        zone: 0,
        lane: 0,
        table: None,
        index_table: None,
    }
}

fn check_ring(g: &Graph, mla: bool, want: &'static str) {
    let (mut offers, rows) = (Vec::new(), if mla { 4 } else { 16 });
    for kv_form in [FP8_FORM, BF16_FORM, F32_FORM] {
        let tree = ring_tree(g, &kept_dev(kv_form), rows);
        let (_, layout, ring) = tree.kept_layout(0).unwrap();
        assert!(layout.name() == "ring" && ring < 4096);
        let mut drafts = draft_out(&tree, if mla { check_mla } else { check_gqa });
        assert_eq!(drafts[0].kernel.name(), want);
        if !mla {
            let step = gqa_step(&drafts[0]);
            let args = step.launches().remove(0).args;
            let tail = [Arg::KeptHost(step.reads[1]), Arg::KeptHost(step.reads[2])];
            assert_eq!(&args[args.len() - 2..], &tail);
        }
        offers.push(drafts.remove(0));
    }
    let gpu = || {
        let mut p = tessera_lower::Platform::default();
        (p.name, p.backend) = ("NVIDIA GB10".into(), "cuda".into());
        (p.units, p.bandwidth, p.limits) = (48, 273e9, tessera_lower::Limits::assumed());
        Device::default().on(p)
    };
    let (a, b) = (&offers[0], &offers[2]);
    let sec = |d: &Device, o: &Draft| d.seconds(&*o.kernel, o.len);
    let ((x, y), (ab, ba)) = ((sec(&gpu(), a), sec(&gpu(), b)), (gpu(), gpu()));
    assert_ne!(x, y);
    let got = (sec(&ab, a), sec(&ab, b), sec(&ba, b), sec(&ba, a));
    assert_eq!(got, (x, y, y, x));
}

#[test]
fn ring_layout_shift() {
    let p16: &dyn Layout = &kept::PAGED16;
    assert_eq!(kept_stride(kept::DENSE, 512), Some((512, kept::DENSE)));
    assert_eq!(kept_stride(kept::RING, 512), Some((512, kept::RING)));
    assert_eq!(kept_stride(p16, 512), Some((32, p16)));
    assert_eq!(page_shift(kept::DENSE), 0);
    assert_eq!((page_shift(kept::RING), page_shift(p16)), (RING_SHIFT, 4));
}

#[test]
fn ring_attend_matches() {
    let g_m = ring_graph(32, 1, MLA_WIDTH as u64, true);
    check_ring(&g_m, true, "fast_mla_attend");
    let g_g = ring_graph(16, 4, GQA_WIDTH as u64, false);
    check_ring(&g_g, false, "fast_gqa_attend");
}

#[test]
fn gqa_multirow_grid() {
    let chk = |kv: &'static dyn Load, kvh: u64, r: u64, want: usize| {
        let g = ring_graph(32, kvh, GQA_WIDTH as u64, false);
        let d = draft_out(&ring_tree(&g, &kept_dev(kv), r), check_gqa);
        let Shape::Grid { down, .. } = gqa_step(&d[0]).launches()[0].shape else {
            panic!()
        };
        assert_eq!(down, want, "kv={} kvh={kvh} r={r}", kv.name());
    };
    chk(BF16_FORM, 8, 8, 16);
    chk(BF16_FORM, 8, 7, 16);
    chk(BF16_FORM, 8, 1, 8);
    chk(BF16_FORM, 4, 8, 16);
    chk(BF16_FORM, 2, 8, 16);
    chk(FP8_FORM, 8, 8, 16);
    chk(F32_FORM, 8, 8, 64);
}

#[test]
fn mla_attend_knobs() {
    let g = ring_graph(32, 1, MLA_WIDTH as u64, true);
    let mut base = kept_dev(BF16_FORM);
    base.platform.arch = "sm_120".into();
    let mut tuned = base.clone();
    let ks = "split_goal=4,rows=1,chip=sm_120;splits=1,rows=2;splits=1,chip=sm_80;min_blocks=4;reduce_threads=128";
    for s in ks.split(';') {
        tuned = with_knob(tuned, &format!("fast_mla_attend:{s}"));
    }
    let db = draft_out(&ring_tree(&g, &base, 1), check_mla);
    let dt = draft_out(&ring_tree(&g, &tuned, 1), check_mla);
    assert_eq!((db.len(), dt.len(), dt[0].kernel.sizes()[5]), (2, 2, 2));
    assert_ne!(db[0].kernel.identity(), dt[0].kernel.identity());
    assert!(draft_cuda_text(&dt[0]).contains("#define MLA_MIN_BLOCKS 4"));
    assert_eq!(dt[1].kernel.needs().group_threads, 128);
    assert_eq!(
        (db[1].kernel.source().entry(), dt[1].kernel.source().entry()),
        ("tessera_mla_reduce", "t128_tessera_mla_reduce")
    );
}

#[test]
fn mla_fp8_opt() {
    let base = kept_dev(FP8_FORM);
    let opt = with_knob(base.clone(), "fast_mla_attend:fp8_q=1");
    let opt64 = with_knob(base.clone(), "fast_mla_attend_64:fp8_q=1");
    let i4 = with_knob(kept_dev(INT4_FORM), "fast_mla_attend:fp8_q=1");
    let (bf, f32d, i4n) = (kept_dev(BF16_FORM), kept_dev(F32_FORM), kept_dev(INT4_FORM));
    let (m, m64): (Check, Check) = (check_mla, check_mla64);
    for sinks in [false, true] {
        let mut g = ring_graph_sinks(32, 1, MLA_WIDTH as u64, true, sinks);
        slice_latent(&mut g);
        let mut g64 = ring_graph_sinks(64, 1, MLA_WIDTH as u64, true, sinks);
        slice_latent(&mut g64);
        let gnp = ring_graph_sinks(64, 1, MLA_LATENT as u64, true, sinks);
        let gnp32 = ring_graph_sinks(32, 1, MLA_LATENT as u64, true, sinks);
        let gnp16 = ring_graph_sinks(16, 1, MLA_LATENT as u64, true, sinks);
        for (gr, dev, rows, check, want) in [
            (&g, &base, 4, m, "tessera_mla_attend_512_fp8"),
            (&g, &opt, 4, m, "tessera_mla_attend_fp8_v512"),
            (&gnp32, &opt, 4, m, "tessera_mla_attend_nope_fp8_v512"),
            (&gnp32, &base, 4, m, "tessera_mla_attend_nope_fp8"),
            (&gnp16, &base, 4, m, "tessera_mla_attend_nope_fp8"),
            (&gnp32, &bf, 4, m, "tessera_mla_attend_nope_bf16"),
            (&gnp32, &f32d, 4, m, "tessera_mla_attend_nope_f32"),
            (&gnp32, &i4n, 4, m, "tessera_mla_attend_nope_int4"),
            (&g64, &base, 4, m64, "tessera_mla_attend_64_512_fp8"),
            (&g64, &opt64, 4, m64, "tessera_mla_attend_64_fp8_v512"),
            (&g, &opt64, 128, m64, "tessera_mla_attend_64_fp8_v512"),
            (&gnp, &opt64, 4, m64, "tessera_mla_attend_64_nope_fp8_v512"),
        ] {
            assert_eq!(entry_of(&ring_tree(gr, dev, rows), check), want);
        }
        let db4 = draft_out(&ring_tree(&g, &opt, 4), m);
        let sb64 = draft_out(&ring_tree(&g, &opt, 64), m);
        assert!(draft_cuda_text(&db4[0]).contains("#define MLA_FP8_DB 1"));
        assert!(!draft_cuda_text(&sb64[0]).contains("#define MLA_FP8_DB 1"));
        let nope16 = "tessera_mla_attend_nope_int4_v512";
        for (gr, w32, w16) in [
            (&g, MLA_I4_32_ENTRY, "tessera_mla_attend_int4_v512"),
            (&gnp32, MLA_NOPE_I4_32_ENTRY, nope16),
        ] {
            let ti = ring_tree(gr, &i4, 16);
            let oi = ti.node(ti.outputs[0].0).args[0];
            let at = |f: Check| f(&ti, oi).unwrap().unwrap().remove(0);
            let (d32, d16) = (at(check_mla), at(check_mla_fallback));
            assert_eq!(d32.kernel.source().entry(), w32);
            assert_eq!(d16.kernel.source().entry(), w16);
            assert!(d32.kernel.needs().mxfp8_tile && !d16.kernel.needs().mxfp8_tile);
        }
    }
}

pub(super) fn indexer_graph() -> Graph {
    indexer_graph_for(32, 128)
}

fn indexer_graph_for(heads: u64, dim: u64) -> Graph {
    let mut g = base_graph(8, heads, 1, dim);
    let kept_ty = f32_ty(&[Seqs, Context, HeadDim]);
    let ids = TensorType::new([Rows], DType::U32);
    let (hc, rc) = (f32_ty(&[Rows, Heads, Context]), f32_ty(&[Rows, Context]));
    let rhd = f32_ty(&[Rows, Heads, HeadDim]);
    let rd = f32_ty(&[Rows, HeadDim]);
    let rkh = f32_ty(&[Rows, KvHeads, Heads]);
    let specs = [
        (Role::Tokens, rhd),
        (Role::Tokens, rd),
        (Role::Tokens, rkh),
        (Role::Slots, ids.clone()),
        (Role::Positions, ids),
    ];
    let ins = add_inputs(&mut g, &specs);
    g.kept.push(kept_ty.clone());
    let k_app = push(&mut g, Op::Append(0), vec![ins[1], ins[3], ins[4]], kept_ty);
    let rcd = f32_ty(&[Rows, Context, HeadDim]);
    let k_gath = push(&mut g, Op::Select(Select::Gather), vec![k_app, ins[3]], rcd);
    let hits = push(&mut g, Op::Matmul, vec![ins[0], k_gath], hc.clone());
    let rop = Op::Row(tessera_graph::Row(vec![Stage::Act(Act::Relu)]));
    let relu = push(&mut g, rop, vec![hits], hc);
    let rch = f32_ty(&[Rows, Context, Heads]);
    let perm = push(
        &mut g,
        Op::View(View::Permute(vec![0, 2, 1])),
        vec![relu],
        rch,
    );
    let rck = f32_ty(&[Rows, Context, KvHeads]);
    let scored = push(&mut g, Op::Matmul, vec![perm, ins[2]], rck);
    let rs = Op::View(View::Reshape(rc.shape.clone()));
    let flat = push(&mut g, rs, vec![scored], rc.clone());
    let cop = Op::Row(tessera_graph::Row(vec![Stage::Causal]));
    let out = push(&mut g, cop, vec![flat, ins[4]], rc);
    set_out(&mut g, out);
    g
}

#[test]
fn indexer_knobs() {
    let (g, base) = (indexer_graph(), kept_dev(FP8_FORM));
    let mut opt = base.clone();
    for s in ["fp8_q=0", "min_blocks=2", "qt_min_blocks=3", "store_cs=1"] {
        opt = with_knob(opt, &format!("fast_indexer:{s}"));
    }
    for (r, qt, mac) in [
        (1, "", "IDX_MIN_BLOCKS 2"),
        (8, "qt_", "IDX_QT_MIN_BLOCKS 3"),
    ] {
        let e0 = entry_of(&ring_tree(&g, &base, r), check_indexer);
        let d = draft_out(&ring_tree(&g, &opt, r), check_indexer);
        assert_eq!(e0, format!("tessera_indexer_{qt}mx8"));
        let fp8 = d[0].kernel.source().entry().to_owned();
        assert_eq!(fp8, format!("tessera_indexer_{qt}fp8"));
        let text = draft_cuda_text(&d[0]);
        assert!(text.contains(&format!("#define {mac}")));
        assert!(text.contains("#define IDX_STORE_CS 1"));
    }
}

#[test]
fn mla64_wins() {
    let g = ring_graph(64, 1, MLA_WIDTH as u64, true);
    let tree = ring_tree(&g, &kept_dev(F32_FORM), 4);
    let (d16, d64) = (draft_out(&tree, check_mla), draft_out(&tree, check_mla64));
    assert_eq!(d64[0].kernel.name(), "fast_mla_attend_64");
    assert_eq!(d64[0].kernel.needs().dynamic_shared, MLA64_SMEM);
    let mut lim = tessera_lower::Limits::assumed();
    (lim.lanes, lim.group_bytes, lim.group_threads, lim.compiler) = (32, 48 * 1024, 1024, true);
    let mut plat = tessera_lower::LowerPlatform::host(lim);
    (plat.name, plat.backend, plat.arch) = ("NVIDIA GB10".into(), "cuda".into(), "sm_121".into());
    (plat.units, plat.bandwidth) = (48, 273e9);
    assert!(!d64[0].kernel.needs().fits(&plat));
    plat.limits.dynamic_group_bytes = 99 * 1024;
    assert!(d64[0].kernel.needs().fits(&plat));
    let gpu = Device::default().on(plat);
    assert!(gpu.seconds(&*d64[0].kernel, d64[0].len) < gpu.seconds(&*d16[0].kernel, d16[0].len));
}

#[test]
fn kernel_flattens() {
    let flat = super::mla_source();
    let entries = "\
GQA_DEF(tessera_gqa_attend_fp8,|GQA_DEF(tessera_gqa_attend_bf16,|GQA_DEF(tessera_gqa_attend_f32,\
|MLA_DEF(tessera_mla_attend_int4,|tessera_mla_attend_nope_int4,|const T* k_host, const T* v_host\
|kv_row_tier(|void REDUCE_FORM(GQA_REDUCE_NAME)(|void REDUCE_FORM(MLA_REDUCE_NAME)(\
|MLA_FP8_MX8_DEF(tessera_mla_attend_fp8_v512,|MLA_FP8_MX8_DEF(tessera_mla_attend_nope_fp8_v512,\
|MLA_I4_MX8_DEF(tessera_mla_attend_nope_int4_32_v512,|tessera_indexer_fp8|tessera_indexer_mx8(\
|tessera_indexer_qt_mx8(|tessera_indexer_bf16|tessera_indexer_f32";
    for e in entries.split('|') {
        assert!(flat.contains(e), "missing {e}");
    }
    assert!(!flat.contains("tessera_indexer_qt4_"));
    let small = super::small_indexer_source();
    let entries = "tessera_indexer_qt4_fp8|tessera_indexer_qt8_fp8|tessera_indexer_qt4_mx8(\
|tessera_indexer_qt8_mx8(|tessera_indexer_qt4_bf16(|tessera_indexer_qt8_bf16(\
|tessera_indexer_qt4_f32|tessera_indexer_qt8_f32";
    for e in entries.split('|') {
        assert!(small.contains(e), "missing {e}");
    }
    let flat64 = super::mla64_source();
    for e in ["fp8,", "bf16,", "f32,", "int4,"] {
        let def = format!("MLA64_DEF(tessera_mla_attend_64_{e}");
        assert!(flat64.contains(&def), "missing {e}");
    }
    assert!(flat64.contains("MLA64_FP8_MX8_DEF(tessera_mla_attend_64_fp8_v512,"));
    assert!(flat64.contains("MLA64_FP8_MX8_DEF(tessera_mla_attend_64_nope_fp8_v512,"));
    assert!(flat64.contains("MLA64_I4_MX8_DEF(tessera_mla_attend_64_int4_v512,"));
    assert!(flat64.contains("MLA64_I4_MX8_DEF(tessera_mla_attend_64_nope_int4_v512,"));
    assert!(flat.contains("void tessera_mla_attend_32_512_int4("));
    assert!(super::indexer_topk::idxtk_source().contains("void tessera_indexer_topk_mx8("));
    assert!(super::stage::stage_text().contains("tessera_mla_stage("));
}

#[test]
fn attend_bf16_io_defines() {
    let chk = |mla: bool, h: u64, kvh: u64, w: usize| {
        let mut g = ring_graph(h, kvh, w as u64, mla);
        (g.entries[0].inputs[0].ty.dtype, g.nodes[0].ty.dtype) = (DType::Bf16, DType::Bf16);
        let dev = Device::default().pinned(Pins::default().kept(BF16_FORM).outputs(BF16_FORM));
        let check: Check = if mla { check_mla } else { check_gqa };
        let d = draft_out(&ring_tree(&g, &dev, 1), check);
        let (ca, cr) = (draft_cuda_text(&d[0]), draft_cuda_text(&d[1]));
        assert_eq!(d.len(), 2);
        assert!(d[0].kernel.accepts(0, BF16_FORM) && d[0].kernel.accepts(5, BF16_FORM));
        assert!(ca.contains("#define X_BF16 1") && !ca.contains("#define Y_BF16 1"));
        assert!(cr.contains("#define Y_BF16 1"));
    };
    chk(true, 32, 1, MLA_WIDTH);
    chk(false, 16, 4, GQA_WIDTH);
}

#[test]
fn reducer_override_storage() {
    use tessera_run::overrides::{Overrides, Pending};
    let dir = tessera_testkit::scratch(&format!("attend-reduce-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let files = Overrides::<()>::new(dir.clone(), Backend::Cuda);
    for (mla, rule, w, check) in [
        (true, "fast_mla_attend", MLA_WIDTH, check_mla as Check),
        (false, "fast_gqa_attend", GQA_WIDTH, check_gqa),
    ] {
        let g = ring_graph(16, 1, w as u64, mla);
        let key = |form| {
            let dev = Device::default().pinned(Pins::default().kept(BF16_FORM).outputs(form));
            let dev = with_knob(dev, &format!("{rule}:reduce_threads=256"));
            let d = draft_out(&ring_tree(&g, &dev, 1), check);
            let Source::Fixed { text, entry } = d[1].kernel.source() else {
                panic!()
            };
            (entry, text[Backend::Cuda])
        };
        let ((f32_k, src), (bf16_k, _)) = (key(F32_FORM), key(BF16_FORM));
        assert_eq!(bf16_k, format!("bf16_{f32_k}"));
        std::fs::write(files.path(f32_k), src).unwrap();
        assert!(matches!(
            files.scan(f32_k, false, String::new),
            Some(Pending::Compile { .. })
        ));
        assert!(files.scan(bf16_k, false, String::new).is_none());
        std::fs::remove_file(files.path(f32_k)).unwrap();
    }
    std::fs::remove_dir(dir).unwrap();
}

fn double_rows_in(g: &mut Graph) {
    use tessera_graph::DimExpr;
    let two = DimExpr::Mul(Box::new(Rows.into()), Box::new(2.into()));
    let it = g.entries[0].inputs.iter_mut().map(|p| &mut p.ty.shape.0);
    for d in it
        .chain(g.nodes.iter_mut().map(|n| &mut n.ty.shape.0))
        .flatten()
    {
        if *d == DimExpr::Dim(Rows) {
            *d = two.clone();
        }
    }
}

fn check_stage_knobs() {
    use super::stage_test::{cuda_dev, paged_tree, sparse_mla};
    assert!(tessera_lower::knob_faults().is_empty());
    let bare = tessera_lower::module::bare_bounds(super::stage::STAGE_KERNEL, Backend::Cuda);
    assert_eq!(bare, 0);
    let (sg, sdev) = (sparse_mla(64, 2048), cuda_dev());
    let has6 = |d: &[Draft]| draft_cuda_text(&d[0]).starts_with("#define MLA_STAGE_MIN_BLOCKS 6\n");
    for (rule, check) in [
        ("fast_mla_attend", check_mla as Check),
        ("fast_mla_attend_64", check_mla64 as Check),
    ] {
        for bad in [0, 7] {
            let s = format!("{rule}:host_stage_min_blocks={bad}");
            assert!(sdev.clone().knobs.parse(&s).is_err());
        }
        let d_def = draft_out(&paged_tree(&sg, &sdev, 64), check);
        let ovr = with_knob(sdev.clone(), &format!("{rule}:host_stage_min_blocks=6"));
        let d_ovr = draft_out(&paged_tree(&sg, &ovr, 64), check);
        assert!(!draft_cuda_text(&d_def[0]).starts_with("#define MLA_STAGE_MIN_BLOCKS"));
        assert!(has6(&d_ovr));
        assert_ne!(d_def[0].kernel.load_key(), d_ovr[0].kernel.load_key());
    }
    let mut sg2 = sparse_mla(64, 2048);
    double_rows_in(&mut sg2);
    for (sc, hit) in [(16, true), (32, false)] {
        let s = format!("fast_mla_attend_64:host_stage_min_blocks=6,rows={sc}..{sc}");
        let d = with_knob(sdev.clone(), &s);
        let out = draft_out(&paged_tree(&sg2, &d, 16), check_mla64);
        assert_eq!(has6(&out), hit);
    }
}

fn check_attend_scoping() {
    let base = kept_dev(FP8_FORM);
    let mut g_mla = ring_graph(64, 1, MLA_WIDTH as u64, true);
    let mut g_gqa = ring_graph(16, 4, GQA_WIDTH as u64, false);
    let mut g_idx = indexer_graph();
    for g in [&mut g_mla, &mut g_gqa, &mut g_idx] {
        g.dims[1] = Dim::bounded(Rows, 64);
        double_rows_in(g);
    }
    let gs = [&g_mla, &g_mla, &g_gqa, &g_idx];
    let cs: [Check; 4] = [check_mla, check_mla64, check_gqa, check_indexer];
    let sp = [
        "mla_attend:min_blocks=3",
        "mla_attend_64:min_blocks=2",
        "gqa_attend:min_blocks=3",
        "indexer:qt_min_blocks=3",
    ];
    let (mc, mv) = (["MLA", "MLA64", "GQA", "IDX_QT"], [3, 2, 3, 3]);
    for i in 0..4 {
        let needle = format!("#define {}_MIN_BLOCKS {}\n", mc[i], mv[i]);
        for (sc, hit) in [(2, true), (4, false)] {
            let d = with_knob(base.clone(), &format!("fast_{},rows={sc}..{sc}", sp[i]));
            let txt = draft_cuda_text(&draft_out(&ring_tree(gs[i], &d, 2), cs[i])[0]);
            assert_eq!(txt.starts_with(&needle), hit, "{} s={sc}", sp[i]);
        }
    }
}

#[test]
fn plan_rows_scoping() {
    check_stage_knobs();
    check_attend_scoping();
}

#[test]
fn sm121_mla_wave_splits() {
    let mut g = ring_graph(16, 1, MLA_WIDTH as u64, true);
    g.dims[1] = Dim::bounded(Rows, 256);
    let (mut sm121, mut sm120, mut sm90) = (
        kept_dev(BF16_FORM),
        kept_dev(BF16_FORM),
        kept_dev(BF16_FORM),
    );
    sm121.platform.arch = "sm_121".into();
    sm120.platform.arch = "sm_120".into();
    sm90.platform.arch = "sm_90".into();
    let sp = |d, r| draft_out(&ring_tree(&g, d, r), check_mla)[0].kernel.sizes()[5];
    let rs = [1, 2, 4, 8, 16, 64, 256];
    let w1 = [24, 12, 6, 4, 3, 3, 1];
    let w0 = [32, 32, 32, 16, 8, 4, 2];
    let w9 = [16, 16, 16, 16, 8, 4, 1];
    for i in 0..rs.len() {
        assert_eq!(
            (sp(&sm121, rs[i]), sp(&sm120, rs[i]), sp(&sm90, rs[i])),
            (w1[i], w0[i], w9[i])
        );
    }
    let gs = [1, 2, 4, 8, 16, 32, 48, 64, 128, 256, 2, 4];
    let ws = [24, 16, 12, 12, 6, 3, 2, 3, 3, 1, 24, 24];
    for i in 0..gs.len() {
        let ctx = if i < 10 { 2048 } else { 8192 };
        assert_eq!(tune::wave_splits(gs[i], ctx, 96, 24, 128), ws[i]);
    }
    let d1 = draft_out(&ring_tree(&g, &sm121, 1), check_mla);
    assert_eq!(d1[1].kernel.source().entry(), "t128_tessera_mla_reduce");
    assert!(draft_cuda_text(&d1[1]).contains("#define MLA_REDUCE_MIN_BLOCKS 8"));
    let mut g_fp8 = ring_graph(32, 1, MLA_WIDTH as u64, true);
    g_fp8.dims[1] = Dim::bounded(Rows, 2048);
    slice_latent(&mut g_fp8);
    let mut f121 = with_knob(kept_dev(FP8_FORM), "fast_mla_attend:fp8_q=1");
    f121.platform.arch = "sm_121".into();
    let txt = |d: &Device| draft_cuda_text(&draft_out(&ring_tree(&g_fp8, d, 2048), check_mla)[0]);
    let t121 = txt(&f121);
    assert!(t121.contains("#define MLA_FP8_DB 1") && t121.contains("#define ATTN_CP_CA 1"));
    assert!(!txt(&with_knob(f121, "fast_mla_attend:kv_l1=0")).contains("#define ATTN_CP_CA 1"));
}

#[test]
fn sm121_indexer_qt_plan() {
    let g = indexer_graph();
    let dev_for = |arch: &str, form| {
        let mut d = kept_dev(form);
        d.platform.arch = arch.into();
        d
    };
    let chk = |a: &str, f: &'static dyn Load, want: &str| {
        let got = entry_of(&ring_tree(&g, &dev_for(a, f), 1), check_indexer);
        assert_eq!(got, want);
    };
    chk("sm_121", BF16_FORM, "tessera_indexer_qt_bf16");
    chk("sm_121", FP8_FORM, "tessera_indexer_mx8");
    chk("sm_120", BF16_FORM, "tessera_indexer_bf16");
    let t_sm = ring_tree(&g, &dev_for("sm_121", BF16_FORM), 1);
    let tune = tune::indexer(&t_sm, 1);
    let rs = [1, 1, 1, 8, 8, 16, 64, 128, 512, 2048, 2048];
    let cs = [2, 8, 32, 8, 32, 8, 8, 8, 2, 8, 32];
    let ws = [64, 128, 384, 192, 704, 192, 704, 704, 512, 1024, 2048];
    for i in 0..rs.len() {
        assert_eq!(tune::indexer_qt_tile(rs[i], cs[i] * 1024, 32, tune), ws[i]);
    }
}

#[test]
fn indexer_qt_small_plan() {
    assert!(tessera_lower::knob_faults().is_empty());
    assert_eq!(
        tessera_lower::module::bare_bounds(super::small_indexer_source(), Backend::Cuda),
        0
    );
    let dev_for = |arch: &str, form| {
        let mut d = kept_dev(form);
        d.platform.arch = arch.into();
        d
    };
    for bad in [
        "fast_indexer:qt_small_heads=2",
        "fast_indexer:qt_small_min_rows=0",
    ] {
        assert!(kept_dev(FP8_FORM).knobs.parse(bad).is_err());
    }
    for (heads, tag, cta_rows) in [(4u64, "qt4", 32usize), (8, "qt8", 16)] {
        assert_eq!(tune::idx_qt_rows(heads as usize), cta_rows);
        let mut g = indexer_graph_for(heads, 128);
        g.dims[1] = Dim::bounded(Rows, 2048);
        for (kv, def_e, qt_e, smem) in [
            (
                FP8_FORM,
                "tessera_indexer_mx8",
                format!("tessera_indexer_{tag}_mx8"),
                25_104usize,
            ),
            (
                BF16_FORM,
                "tessera_indexer_bf16",
                format!("tessera_indexer_{tag}_bf16"),
                33_296,
            ),
            (
                F32_FORM,
                "tessera_indexer_f32",
                format!("tessera_indexer_{tag}_f32"),
                17_936,
            ),
        ] {
            let base = dev_for("sm_121", kv);
            let opt = with_knob(base.clone(), "fast_indexer:qt_small_heads=1");
            assert_eq!(entry_of(&ring_tree(&g, &base, 2048), check_indexer), def_e);
            assert_eq!(entry_of(&ring_tree(&g, &base, 1), check_indexer), def_e);
            let d_def = draft_out(&ring_tree(&g, &base, 37), check_indexer);
            let d_opt = draft_out(&ring_tree(&g, &opt, 37), check_indexer);
            assert_eq!(d_opt[0].kernel.source().entry(), qt_e.as_str());
            assert_eq!(d_opt[0].kernel.needs().group_bytes, smem);
            assert_ne!(d_def[0].kernel.load_key(), d_opt[0].kernel.load_key());
            let l_def = d_def[0].kernel.load(d_def[0].len).unwrap();
            let l_opt = d_opt[0].kernel.load(d_opt[0].len).unwrap();
            assert!(l_opt.reads[0] < l_def.reads[0]);
            let Shape::Grid { down, threads, .. } = gqa_step(&d_opt[0]).launches()[0].shape else {
                panic!()
            };
            assert_eq!((down, threads), (37usize.div_ceil(cta_rows), 256));
        }
        let fp8_opt = with_knob(dev_for("sm_121", FP8_FORM), "fast_indexer:qt_small_heads=1");
        let fp8_no_q = with_knob(fp8_opt.clone(), "fast_indexer:fp8_q=0");
        assert_eq!(
            entry_of(&ring_tree(&g, &fp8_no_q, 2048), check_indexer),
            format!("tessera_indexer_{tag}_fp8")
        );
        // Short decode rows stay on non-qt kernels.
        for r in [1u64, 4] {
            assert_eq!(
                entry_of(&ring_tree(&g, &fp8_opt, r), check_indexer),
                "tessera_indexer_mx8"
            );
        }
        let low_min = with_knob(fp8_opt, "fast_indexer:qt_small_min_rows=1");
        assert_eq!(
            entry_of(&ring_tree(&g, &low_min, 1), check_indexer),
            format!("tessera_indexer_{tag}_mx8")
        );
    }
    let g64 = indexer_graph_for(4, 64);
    let d64 = with_knob(
        dev_for("sm_121", BF16_FORM),
        "fast_indexer:qt_small_heads=1",
    );
    assert_eq!(
        entry_of(&ring_tree(&g64, &d64, 8), check_indexer),
        "tessera_indexer_bf16"
    );
    let g_sm = indexer_graph_for(4, 128);
    let t_sm = ring_tree(&g_sm, &dev_for("sm_121", BF16_FORM), 8);
    let tune = tune::indexer(&t_sm, 8);
    assert_eq!(tune::indexer_qt_tile(8, 8192, 4, tune), 192);
    let mut g2k = indexer_graph_for(4, 128);
    g2k.dims[1] = Dim::bounded(Rows, 2048);
    let t2k = ring_tree(&g2k, &dev_for("sm_121", BF16_FORM), 2048);
    assert_eq!(
        tune::indexer_qt_tile(2048, 8192, 4, tune::indexer(&t2k, 2048)),
        2048
    );
}

#[test]
fn mla64_multi_row_plan() {
    let dev = kept_dev(BF16_FORM);
    for (h, mr) in [(16u64, 4usize), (32, 2)] {
        let mut g = ring_graph(h, 1, MLA_WIDTH as u64, true);
        g.dims[1] = Dim::bounded(Rows, 256);
        let lo = ring_tree(&g, &dev, 64);
        assert!(check_mla64(&lo, lo.outputs[0].0).unwrap().is_err());
        let d = draft_out(&ring_tree(&g, &dev, 128), check_mla64);
        assert_eq!(d[0].kernel.needs().dynamic_shared, MLA64_MR_SMEM);
        assert!(draft_cuda_text(&d[0]).contains(&format!("#define MLA64_MULTI_ROW {mr}\n")));
    }
    let ovr = with_knob(dev, "fast_mla_attend_64:multirow_min_rows=16");
    let mut g16 = ring_graph(16, 1, MLA_WIDTH as u64, true);
    g16.dims[1] = Dim::bounded(Rows, 64);
    let t = ring_tree(&g16, &ovr, 16);
    assert!(check_mla64(&t, t.outputs[0].0).unwrap().is_ok());
    let sg = super::stage_test::sparse_mla(16, 2048);
    let ts = super::stage_test::paged_tree(&sg, &ovr, 128);
    assert!(check_mla64(&ts, ts.outputs[0].0).unwrap().is_err());
    let mut sm = kept_dev(FP8_FORM);
    sm.platform.arch = "sm_121".into();
    let mut g2k = ring_graph(16, 1, MLA_WIDTH as u64, true);
    g2k.dims[1] = Dim::bounded(Rows, 512);
    let t_sm = ring_tree(&g2k, &sm, 512);
    assert!(check_mla64(&t_sm, t_sm.outputs[0].0).unwrap().is_err());
    let t_ok = ring_tree(
        &g2k,
        &with_knob(sm.clone(), "fast_mla_attend_64:multirow_min_keys=512"),
        512,
    );
    assert!(check_mla64(&t_ok, t_ok.outputs[0].0).unwrap().is_ok());
    let sm_fp8 = with_knob(sm, "fast_mla_attend_64:fp8_q=1");
    for (h, ctx, want_ok) in [
        (16u64, 8192u64, false),
        (16, 16384, true),
        (32, 4096, false),
        (32, 6144, true),
    ] {
        let mut gf = ring_graph(h, 1, MLA_WIDTH as u64, true);
        gf.dims[1] = Dim::bounded(Rows, 4096);
        gf.dims[2] = Dim::bounded(Context, ctx);
        let att_id = gf.entries[0].outputs[0].node.0 as usize;
        if let Op::Attend(a) = &mut gf.nodes[att_id].op {
            a.mask = Mask::Causal;
        }
        slice_latent(&mut gf);
        let mut tf = Tree::upto(
            &gf,
            0,
            tessera_lower::Wants::ALL,
            &[(Rows, 4096), (Seqs, 2), (Context, ctx)],
            &[],
            &sm_fp8.pins,
            sm_fp8.kept,
            &sm_fp8.division(),
            0,
        )
        .unwrap();
        tf.knobs = sm_fp8.knobs.clone();
        tf.chip.clone_from(&sm_fp8.platform.arch);
        assert_eq!(check_mla64(&tf, tf.outputs[0].0).unwrap().is_ok(), want_ok);
    }
}

#[test]
fn mla64_kv3_plan() {
    use super::stage_test::{paged_tree, sparse_mla};
    let mut sg = sparse_mla(64, 2048);
    let chk = |sg: &Graph, f: &'static dyn Load, smem: usize, kv3: bool| {
        let d = draft_out(&paged_tree(sg, &kept_dev(f), 4), check_mla64);
        assert_eq!(d[0].kernel.needs().dynamic_shared, smem);
        let has_kv3 = draft_cuda_text(&d[0]).contains("#define MLA64_KV3 1\n");
        assert_eq!(has_kv3, kv3);
    };
    chk(&sg, BF16_FORM, MLA64_SMEM, false);
    sg.dims[5] = Dim::fixed(HeadDim, MLA_LATENT as u64);
    chk(&sg, BF16_FORM, MLA64_KV3_SMEM, true);
    chk(&sg, FP8_FORM, MLA64_SMEM, false);
}

#[test]
fn mla_wht128_fused() {
    let chk = |w: usize, r: u64, sp: usize, fq: bool| {
        let mut g = ring_graph(32, 1, w as u64, true);
        g.dims[1] = Dim::bounded(Rows, 64);
        if w == MLA_WIDTH {
            slice_latent(&mut g);
        }
        let mut dev = with_knob(kept_dev(INT4_FORM), &format!("fast_mla_attend:splits={sp}"));
        if fq {
            dev = with_knob(dev, "fast_mla_attend:fp8_q=1");
        }
        let d = draft_out(&ring_tree(&g, &dev, r), check_mla);
        assert_eq!(d.len(), if sp == 1 { 1 } else { 2 });
        let ta = draft_cuda_text(&d[0]);
        assert!(ta.contains("#define MLA_ROT_Q 1"));
        assert_eq!(ta.contains("#define MLA_ROT_OUT 1"), sp == 1);
        if sp > 1 {
            assert!(draft_cuda_text(&d[1]).contains("#define MLA_ROT_OUT 1"));
        }
    };
    chk(MLA_WIDTH, 4, 1, false);
    chk(MLA_WIDTH, 4, 2, false);
    chk(MLA_WIDTH, 16, 1, true);
    chk(MLA_LATENT, 4, 1, false);
    chk(MLA_LATENT, 4, 2, false);
    chk(MLA_LATENT, 16, 1, true);
}

#[test]
fn indexer_slot_group_parity() {
    let s1: &[u32] = &[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3];
    let p1: &[u32] = &[96, 97, 98, 48, 49, 50, 160, 161, 162, 32, 33, 34];
    let s2: &[u32] = &[0, 1, 0, 2, 1, 2, 0, 3];
    let p2: &[u32] = &[99, 51, 100, 163, 52, 164, 101, 35];
    let p3: &[u32] = &[165, 166, 167, 168, 169, 170, 171, 172];
    let mut g = indexer_graph_for(32, 128);
    let b = Dim::bounded;
    (g.dims[0], g.dims[1], g.dims[2]) = (b(Seqs, 4), b(Rows, 24), b(Context, 512));
    for (kv, want, tol) in [
        (FP8_FORM, "tessera_indexer_qt_mx8", 0.35f32),
        (BF16_FORM, "tessera_indexer_qt_bf16", 0.08),
        (F32_FORM, "tessera_indexer_qt_f32", 0.08),
    ] {
        let pins = Pins::default().kept(kv).activations(BF16_FORM);
        let cases = [
            ("c4_12", s1, p1, want, tol),
            ("inter_8", s2, p2, want, tol),
            ("same_8", &[2; 8][..], p3, want, tol),
        ];
        indexer_parity(
            &g,
            (
                Backend::Cuda,
                "fast_indexer",
                &["fast_indexer:qt_tile_keys=64"],
            ),
            (32, 512),
            pins,
            &[96, 48, 160, 32],
            &cases,
        );
    }
}

#[test]
fn indexer_qt_small_parity() {
    let warmup = [96u32, 48, 160, 32];
    let mut cur = warmup;
    let mut next_pos = |slots: &[u32]| -> Vec<u32> {
        slots
            .iter()
            .map(|&s| {
                let p = cur[s as usize];
                cur[s as usize] += 1;
                p
            })
            .collect()
    };
    let s_mix: Vec<u32> = (0..37u32).map(|i| (i * 3 + (i >> 2)) & 3).collect();
    let p_mix = next_pos(&s_mix);
    let s_int: Vec<u32> = (0..19u32)
        .map(|i| [0, 1, 2, 1, 3, 0][(i % 6) as usize])
        .collect();
    let p_int = next_pos(&s_int);
    let s_same = [2u32; 16];
    let p_same = next_pos(&s_same);
    let knobs = [
        "fast_indexer:qt_small_heads=1",
        "fast_indexer:qt_tile_keys=64",
    ];
    for (heads, tag) in [(4u64, "qt4"), (8, "qt8")] {
        let mut g = indexer_graph_for(heads, 128);
        let b = Dim::bounded;
        (g.dims[0], g.dims[1], g.dims[2]) = (b(Seqs, 4), b(Rows, 40), b(Context, 512));
        for (kv, suf, tol) in [
            (FP8_FORM, "mx8", 0.35f32),
            (BF16_FORM, "bf16", 0.08),
            (F32_FORM, "f32", 0.08),
        ] {
            let want = format!("tessera_indexer_{tag}_{suf}");
            let pins = Pins::default().kept(kv).activations(BF16_FORM);
            let cases = [
                (
                    "mix_37",
                    s_mix.as_slice(),
                    p_mix.as_slice(),
                    want.as_str(),
                    tol,
                ),
                (
                    "inter_19",
                    s_int.as_slice(),
                    p_int.as_slice(),
                    want.as_str(),
                    tol,
                ),
                (
                    "same_16",
                    s_same.as_slice(),
                    p_same.as_slice(),
                    want.as_str(),
                    tol,
                ),
            ];
            indexer_parity(
                &g,
                (Backend::Cuda, "fast_indexer", &knobs),
                (heads, 512),
                pins,
                &warmup,
                &cases,
            );
        }
    }
}
