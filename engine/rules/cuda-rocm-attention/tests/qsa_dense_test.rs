//! Tests for `fast_qsa_dense_attend` selection, absorption, and CUDA parity.
use tessera_attention as _;
use tessera_cuda_attention as _;
use tessera_cuda_gqa256 as _;
use tessera_cuda_rocm_qsa as _;
use tessera_kernels as _;
mod common;
use common::{f32_port, has_step, qsa_cfg, upload_tables};
use tessera_cuda_rocm_attention::cuda_qsa_dense_source;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{self, Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{
    DType, Dim, DimExpr, EntryKind, Graph, Mask, PathSeg, Port, Qsa, Role, TensorType,
};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, INT4_FORM, Load as Stored, NVFP4_FORM};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Compute, Device, Pins, Settings, lower};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::Model;

const INDEX_HEADS: DimName = DimName::named("IndexHeads");
const INDEX_DIM: DimName = DimName::named("IndexDim");
const INDEX_BLOCK_DIM: DimName = DimName::named("IndexBlockDim");
const STEP: &str = "fast_qsa_dense_attend";

fn cuda_dev(arch: &str, lay: &'static dyn Layout, pins: Pins, cmp: Compute) -> Device {
    let mut p = common::test_platform("cuda", arch, 99 * 1024);
    (p.units, p.memory) = (170, 32 << 30);
    kept_device(Device::default().on(p), lay, pins, cmp)
}

fn kept_device(base: Device, lay: &'static dyn Layout, pins: Pins, cmp: Compute) -> Device {
    let mut dev = base.pinned(pins).with_compute(cmp);
    dev.kept = lay;
    dev
}

fn cuda_device(lay: &'static dyn Layout, pins: Pins, cmp: Compute) -> Device {
    cuda_dev("sm_120", lay, pins, cmp)
}

#[derive(Clone, Copy)]
struct RaggedSpec {
    /// `[seqs, ctx, rows, row_scale]`.
    batch: [u64; 4],
    /// `[heads, kv_heads, dim, idx_dim]`.
    dims: [u64; 4],
    mask: Mask,
    scale: f32,
    cfg: Qsa,
    sink_mode: u8,
    emit_picked: bool,
    block_cache: bool,
}

impl Default for RaggedSpec {
    fn default() -> Self {
        Self {
            batch: [2, 2048, 2048, 1],
            dims: [24, 2, 256, 16],
            mask: Mask::Causal,
            scale: 1.0 / 16.0,
            cfg: qsa_cfg(4, 2048, 8),
            sink_mode: 0,
            emit_picked: false,
            block_cache: false,
        }
    }
}

fn live_spec(seqs: u64, ctx: u64, rows: u64, heads: u64, kv_heads: u64, budget: u32) -> RaggedSpec {
    RaggedSpec {
        batch: [seqs, ctx, rows, 1],
        dims: [heads, kv_heads, 256, 16],
        cfg: qsa_cfg(4, budget, 8),
        ..Default::default()
    }
}

fn ragged_qsa_graph(s: RaggedSpec) -> Graph {
    let ([seqs, ctx, rows, rscale], [heads, kv_heads, dim, idx_dim]) = (s.batch, s.dims);
    let mut dims = vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, rows),
        Dim::fixed(Heads, heads),
        Dim::fixed(KvHeads, kv_heads),
        Dim::fixed(HeadDim, dim),
        Dim::fixed(INDEX_HEADS, 2),
        Dim::fixed(INDEX_DIM, idx_dim),
    ];
    if s.block_cache {
        dims.push(Dim::fixed(
            INDEX_BLOCK_DIM,
            idx_dim / u64::from(s.cfg.compress),
        ));
    }
    let m = Model::new(dims);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([INDEX_DIM], DType::F32),
    );
    let r = if rscale == 1 {
        DimExpr::from(Rows)
    } else {
        Rows * rscale
    };
    let port = |role, tail: &[DimName], dt| {
        let mut sh = vec![r.clone()];
        sh.extend(tail.iter().map(|&d| DimExpr::from(d)));
        Port {
            role,
            ty: TensorType::new(sh, dt),
        }
    };
    let tok = |tail: &[DimName]| port(Role::Tokens, tail, DType::F32);
    let kv_p = tok(&[KvHeads, HeadDim]);
    let sl_p = port(Role::Slots, &[], DType::U32);
    let po_p = port(Role::Positions, &[], DType::U32);
    let (qi_p, kr_p) = (tok(&[INDEX_HEADS, INDEX_DIM]), tok(&[INDEX_DIM]));
    let q_p = tok(&[Heads, HeadDim]);
    let kr_kept = m.kept(TensorType::new([Seqs, Context, INDEX_DIM], DType::F32));
    let kv_ty = TensorType::new([Seqs, Context, KvHeads, HeadDim], DType::F32);
    let (k_kept, v_kept) = (m.kept(kv_ty.clone()), m.kept(kv_ty));
    let bk_kept = s.block_cache.then(|| {
        m.kept(TensorType::new(
            [Seqs, Context, INDEX_BLOCK_DIM],
            DType::F32,
        ))
    });
    let mut ports = vec![qi_p, kr_p, q_p, kv_p.clone(), kv_p, sl_p, po_p];
    if s.sink_mode == 1 {
        ports.push(f32_port(&[Heads]));
    } else if s.sink_mode > 1 {
        ports.push(tok(&[Heads]));
    }
    let ins = m.entry_many(EntryKind::Step, &ports);
    let by = [&ins[5], &ins[6]];
    let kr_all = ins[1].append(&kr_kept, by);
    let k_all = ins[3].append(&k_kept, by);
    let v_all = ins[4].append(&v_kept, by);
    let picked = match &bk_kept {
        Some(bk) => m.qsa_rows_cached(s.cfg, [&ins[0], &kr_all, &kn], by, bk),
        None => m.qsa_rows(s.cfg, [&ins[0], &kr_all, &kn], by),
    };
    let qkv = [&ins[2], &k_all, &v_all];
    let out = match ins.get(7) {
        Some(sink) => m.attend_rows_sinks(s.mask, s.scale, qkv, by, Some(&picked), sink),
        None => m.attend_rows(s.mask, s.scale, qkv, by, Some(&picked)),
    };
    if s.emit_picked {
        m.finish([(Role::Logits, &out), (Role::Keys, &picked)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

fn whole_qsa_graph([seqs, ctx, h, kh]: [u64; 4], mask: Mask, cfg: Qsa) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Seqs, seqs),
        Dim::bounded(Context, ctx),
        Dim::fixed(Heads, h),
        Dim::fixed(KvHeads, kh),
        Dim::fixed(HeadDim, 256),
        Dim::fixed(INDEX_HEADS, 2),
        Dim::fixed(INDEX_DIM, 16),
    ]);
    let kn = m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([INDEX_DIM], DType::F32),
    );
    let kv = f32_port(&[Seqs, Context, KvHeads, HeadDim]);
    let ps = [
        f32_port(&[Seqs, Context, INDEX_HEADS, INDEX_DIM]),
        f32_port(&[Seqs, Context, INDEX_DIM]),
        f32_port(&[Seqs, Context, Heads, HeadDim]),
        kv.clone(),
        kv,
    ];
    let [qi, kr, q, k, v] = m.entry(EntryKind::Forward, ps);
    let picked = m.qsa(cfg, [&qi, &kr, &kn]);
    let out = m.attend(mask, 1.0 / 16.0, [&q, &k, &v], Some(&picked));
    m.finish([(Role::Logits, &out)])
}

fn cuda_settings() -> Option<Settings> {
    let settings = common::live(Backend::Cuda)?;
    let g = whole_qsa_graph([1, 32, 4, 1], Mask::Causal, qsa_cfg(4, 64, 8));
    common::live_platform(&settings, &g, &[(Seqs, 1), (Context, 32)]).fp16_tile()?;
    Some(settings)
}

fn pins_with(io: &'static dyn Stored, kv: &'static dyn Stored) -> Pins {
    Pins::all(io).kept(kv)
}

fn paged_with(kv: &'static dyn Stored) -> KeptPins {
    (&kept::PAGED16, pins_with(BF16_FORM, kv))
}

fn live_dev(settings: &Settings, layout: &'static dyn Layout, pins: Pins) -> Device {
    let base = kept_device(Device::guess(settings), layout, pins, Compute::Bf16);
    common::with_knobs(&base, &["fast_qsa_dense_attend:min_rows=16"])
}

#[test]
fn qsa_dense_selection() {
    for e in ["fp8", "bf16", "f32"] {
        assert!(cuda_qsa_dense_source().contains(&format!("tessera_qsa_dense_256_{e}")));
    }
    let sizes = [(Seqs, 1), (Context, 2048), (Rows, 2048)];
    for &(heads, kv_heads) in &[(24u64, 2u64), (12, 1), (8, 1), (3, 1)] {
        for &(layout, mask) in &[
            (kept::DENSE, Mask::Causal),
            (&kept::PAGED16 as &'static dyn Layout, Mask::Causal),
            (kept::RING, Mask::Back(512)),
        ] {
            let mut spec = RaggedSpec::default();
            (spec.dims, spec.mask) = ([heads, kv_heads, 256, 16], mask);
            let g_case = ragged_qsa_graph(spec);
            for &kv in &[FP8_FORM, BF16_FORM, F32_FORM, NVFP4_FORM] {
                for &io in &[F32_FORM, BF16_FORM] {
                    let dev = cuda_device(layout, pins_with(io, kv), Compute::Bf16);
                    assert!(has_step(&lower(&g_case, 0, &sizes, &dev).unwrap(), STEP));
                }
            }
        }
    }
}

#[test]
fn qsa_dense_absorption() {
    let sizes = [(Seqs, 1), (Context, 2048), (Rows, 2048)];
    let dev = cuda_device(
        &kept::PAGED16,
        pins_with(BF16_FORM, FP8_FORM),
        Compute::Bf16,
    );
    let plan = lower(&ragged_qsa_graph(RaggedSpec::default()), 0, &sizes, &dev).unwrap();
    let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    assert!(has_step(&plan, STEP), "{names:?}");
    let qsa_live = |p: &tessera_lower::Plan| {
        p.steps
            .iter()
            .any(|s| s.kernel.name().contains("qsa") && s.kernel.name() != STEP)
    };
    assert!(
        !qsa_live(&plan) && names.iter().filter(|n| n.contains("scatter")).count() == 3,
        "{names:?}"
    );
    let g_pub = ragged_qsa_graph(RaggedSpec {
        emit_picked: true,
        ..Default::default()
    });
    let plan_pub = lower(&g_pub, 0, &sizes, &dev).unwrap();
    assert!(has_step(&plan_pub, STEP) && qsa_live(&plan_pub));
    // Keep cached block_cache live across short/long and wide dims.
    let kept_sig = |p: &tessera_lower::Plan| {
        let mut s: Vec<_> = p
            .kept
            .iter()
            .zip(&p.kept_info)
            .map(|((id, sl), i)| (*id, sl.form.name(), i.width, i.page_rows, i.sparse))
            .collect();
        s.sort_by_key(|x| x.0);
        s
    };
    for (idx_dim, want_k) in [(16, "fast_qsa_keys_inc"), (516, "qsa_keys")] {
        let gc = ragged_qsa_graph(RaggedSpec {
            batch: [2, 4096, 2048, 1],
            dims: [24, 2, 256, idx_dim],
            block_cache: true,
            ..Default::default()
        });
        let ps = lower(&gc, 0, &[(Seqs, 1), (Context, 2048), (Rows, 2048)], &dev).unwrap();
        let pl = lower(&gc, 0, &[(Seqs, 1), (Context, 4096), (Rows, 1)], &dev).unwrap();
        assert!(has_step(&ps, "fast_qsa_dense_attend") && has_step(&ps, want_k));
        assert!(has_step(&pl, want_k) && kept_sig(&ps).len() == 4);
        assert_eq!(kept_sig(&ps), kept_sig(&pl));
    }
}

#[test]
fn qsa_dense_declines() {
    let dev_bf16 = cuda_device(kept::DENSE, pins_with(BF16_FORM, FP8_FORM), Compute::Bf16);
    let dev_exact = cuda_device(kept::DENSE, pins_with(F32_FORM, F32_FORM), Compute::Exact);
    let dev_i4 = cuda_device(
        &kept::PAGED16,
        pins_with(F32_FORM, INT4_FORM),
        Compute::Bf16,
    );
    let dense =
        |g: &Graph, sz: &[(DimName, u64)], d: &Device| has_step(&lower(g, 0, sz, d).unwrap(), STEP);
    let rag = |ctx, rows, dim| {
        let mut s = RaggedSpec::default();
        (s.batch, s.dims[2]) = ([2, ctx, rows, 1], dim);
        ragged_qsa_graph(s)
    };
    let whole = |ctx, mask| whole_qsa_graph([1, ctx, 24, 2], mask, qsa_cfg(4, 128, 8));
    let rows = |ctx, rows| vec![(Seqs, 1), (Context, ctx), (Rows, rows)];
    let keys = |ctx| vec![(Seqs, 1), (Context, ctx)];
    let (g_ok, g_eq) = (rag(2048, 2048, 256), whole(128, Mask::Causal));
    let g_ms = ragged_qsa_graph(RaggedSpec {
        batch: [128, 2048, 2048, 1],
        ..Default::default()
    });
    let g_pk = common::picked_graph(1, 256, 24, 2, 256, 256);
    let ms = |r| vec![(Seqs, 128), (Context, 2048), (Rows, r)];
    let pk = |r| [ms(r), vec![(tessera_lower::PEEK, 1)]].concat();
    let cases = [
        // Boundary: `ctx=2051` selects dense, `ctx=2052` declines.
        (rag(2051, 2051, 256), rows(2051, 2051), &dev_bf16, true),
        (rag(2052, 2052, 256), rows(2052, 2052), &dev_bf16, false),
        // Compute::Exact, paged int4, and rows < 16 must decline.
        (g_ok.clone(), rows(2048, 2048), &dev_exact, false),
        (g_ok.clone(), rows(2048, 2048), &dev_i4, false),
        (g_ok.clone(), rows(2048, 1), &dev_bf16, false),
        (g_ok.clone(), rows(2048, 15), &dev_bf16, false),
        (g_ok.clone(), rows(2048, 16), &dev_bf16, true),
        (g_ok, rows(2048, 128), &dev_bf16, true),
        // Multi-slot ragged decode declines when `rows < seqs * min_slot_rows`.
        (g_ms.clone(), ms(128), &dev_bf16, false),
        (g_ms.clone(), ms(256), &dev_bf16, true),
        // Speculative verify (`PEEK`) bypasses the per-slot guard.
        (g_ms.clone(), pk(8), &dev_bf16, false),
        (g_ms, pk(16), &dev_bf16, true),
        // D != 256, Mask::Bidirectional, and non-QSA listed ids must decline.
        (rag(2048, 2048, 128), rows(256, 128), &dev_bf16, false),
        (whole(128, Mask::Bidirectional), keys(128), &dev_bf16, false),
        (g_pk, rows(256, 128), &dev_bf16, false),
        // Non-ragged whole-sequence selects within `picks`, declines above.
        (g_eq.clone(), keys(128), &dev_bf16, true),
        (whole(132, Mask::Causal), keys(132), &dev_bf16, false),
    ];
    for (i, (g, sz, d, want)) in cases.iter().enumerate() {
        assert_eq!(dense(g, sz, d), *want, "case {i}");
    }
    for (arch, want) in [("sm_61", false), ("sm_70", true), ("sm_75", true)] {
        let dev = cuda_dev(
            arch,
            kept::DENSE,
            pins_with(BF16_FORM, FP8_FORM),
            Compute::Bf16,
        );
        assert_eq!(dense(&g_eq, &keys(128), &dev), want, "{arch}");
    }
}

#[test]
fn qsa_dense_rows_scoping() {
    let g = ragged_qsa_graph(RaggedSpec {
        batch: [1, 128, 64, 2],
        dims: [16, 1, 256, 16],
        cfg: Qsa {
            ragged: true,
            ..qsa_cfg(4, 128, 0)
        },
        ..Default::default()
    });
    let base = Device::default()
        .on(common::test_platform("cuda", "sm_121", 96 * 1024))
        .with_compute(Compute::Bf16)
        .pinned(pins_with(F32_FORM, BF16_FORM));
    let sizes = [(Seqs, 1), (Context, 128), (Rows, 64)];
    let pack = |specs: &[&str]| {
        let p = lower(&g, 0, &sizes, &common::with_knobs(&base, specs)).unwrap();
        p.steps
            .iter()
            .find(|s| s.kernel.name() == STEP)
            .map(|s| s.kernel.sizes()[4])
    };
    // Plan Rows=64 (not 128) drives g_pack and min_rows scoping.
    assert_eq!(pack(&[]), Some(8));
    for (spec, want) in [
        ("g_pack=4,rows=64..64,chip=sm_121", Some(4)),
        ("g_pack=4,rows=128..128,chip=sm_121", Some(8)),
        ("g_pack=4,rows=64..64,chip=sm_89", Some(8)),
        ("min_rows=256,rows=64..64,chip=sm_121", None),
        ("min_rows=256,rows=128..128,chip=sm_121", Some(8)),
    ] {
        assert_eq!(pack(&[&format!("{STEP}:{spec}")]), want, "{spec}");
    }
    let g_ms = ragged_qsa_graph(RaggedSpec {
        batch: [64, 256, 256, 1],
        ..Default::default()
    });
    let ms_ok = |specs: &[&str]| {
        let sz = [(Seqs, 64), (Context, 256), (Rows, 64)];
        has_step(
            &lower(&g_ms, 0, &sz, &common::with_knobs(&base, specs)).unwrap(),
            STEP,
        )
    };
    let ms1 = format!("{STEP}:min_slot_rows=1");
    assert!(!ms_ok(&[]) && ms_ok(&[&ms1]));
}

fn qsa_inputs(
    [h, kh, d]: [usize; 3],
    (sl, po): (&[u32], &[u32]),
    sc: [f32; 3],
    rng: &mut Noise,
) -> Vec<Tensor> {
    let n = sl.len();
    vec![
        rng.scaled(&[n, 2, 16], false, 0.5),
        rng.scaled(&[n, 16], false, 0.5),
        rng.scaled(&[n, h, d], false, sc[0]),
        rng.scaled(&[n, kh, d], false, sc[1]),
        rng.scaled(&[n, kh, d], false, sc[2]),
        Tensor::u32(vec![n], sl.to_vec()),
        Tensor::u32(vec![n], po.to_vec()),
    ]
}

fn qsa_step_inputs(len: usize, start: u32, scales: [f32; 3], rng: &mut Noise) -> Vec<Tensor> {
    let pos: Vec<u32> = (start..start + len as u32).collect();
    qsa_inputs([12, 1, 256], (&vec![0; len], &pos), scales, rng)
}

fn dense_pair(
    st: &Settings,
    (g, sz): (&Graph, &[(DimName, u64)]),
    dev: &Device,
    kn: &Tensor,
    ins: &[Tensor],
) -> (Tensor, Tensor) {
    let want = run_kept(g, std::slice::from_ref(kn), &mut Store::default(), 0, ins).unwrap();
    let plan = lower(g, 0, sz, dev).unwrap();
    assert!(has_step(&plan, STEP));
    let mut runner = open(plan.clone(), st).unwrap();
    upload_tables(runner.as_mut(), &plan, true);
    runner.load(0, kn.view()).unwrap();
    (common::run_step(runner.as_mut(), ins), want[0].clone())
}

type KeptPins = (&'static dyn Layout, Pins);

fn run_ragged_parity(
    st: &Settings,
    spec: RaggedSpec,
    (lay, pins): KeptPins,
    at: (&[u32], &[u32]),
    (seed, tol): (u64, f32),
) {
    let (rows, g, mut rng) = (at.0.len(), ragged_qsa_graph(spec), Noise(seed));
    let sizes = [
        (Seqs, spec.batch[0]),
        (Context, spec.batch[1]),
        (Rows, rows as u64),
    ];
    let (kn, h) = (rng.scaled(&[16], false, 0.5), spec.dims[0] as usize);
    let mut ins = qsa_inputs(
        [h, spec.dims[1] as usize, spec.dims[2] as usize],
        at,
        [0.4; 3],
        &mut rng,
    );
    if spec.sink_mode > 0 {
        let sh = if spec.sink_mode == 1 {
            vec![h]
        } else {
            vec![rows, h]
        };
        let mut s: Vec<f32> = (0..sh.iter().product()).map(|_| rng.draw() * 0.8).collect();
        if !s.is_empty() && (spec.sink_mode == 1 || s.len() > 2) {
            s[0] = f32::NEG_INFINITY;
        }
        ins.push(Tensor::f32(sh, s));
    }
    let (got, want) = dense_pair(st, (&g, &sizes), &live_dev(st, lay, pins), &kn, &ins);
    let (g_out, w_out) = (got.floats().unwrap(), want.floats().unwrap());
    let (diff, cos) = (max_abs_diff(g_out, w_out), cosine_f32(g_out, w_out));
    assert!(
        g_out.iter().all(|x| x.is_finite()) && diff < tol && cos > 0.995,
        "{rows}: {diff} {cos}"
    );
}

#[test]
fn qsa_dense_ragged() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    // Single-slot tail rows across layouts and KV formats.
    let (sl37, po37): (Vec<u32>, Vec<u32>) = (vec![0; 37], (0..37).collect());
    for &(layout, mask) in &[
        (kept::DENSE, Mask::Causal),
        (&kept::PAGED16 as &'static dyn Layout, Mask::Causal),
        (kept::RING, Mask::Back(15)),
    ] {
        let mut spec = live_spec(1, 64, 64, 24, 2, 128);
        spec.mask = mask;
        for &(kv, tol) in &[
            (F32_FORM, 2.5e-2),
            (BF16_FORM, 2.5e-2),
            (FP8_FORM, 6.0e-2),
            (NVFP4_FORM, 1.5e-1),
        ] {
            for &io in &[F32_FORM, BF16_FORM] {
                let kp = (layout, pins_with(io, kv));
                run_ragged_parity(&settings, spec, kp, (&sl37, &po37), (101, tol));
            }
        }
    }
    // Multi-tile 131 rows. FP8 covers the MX8 BK=64 path.
    let (sl131, po131): (Vec<u32>, Vec<u32>) = (vec![0; 131], (0..131).collect());
    for (heads, kv, seed, tol) in [
        (12, BF16_FORM, 214, 2.5e-2),
        (8, BF16_FORM, 210, 2.5e-2),
        (3, BF16_FORM, 205, 2.5e-2),
        (12, FP8_FORM, 303, 6.0e-2),
    ] {
        let (spec, kp) = (live_spec(1, 131, 131, heads, 1, 128), paged_with(kv));
        run_ragged_parity(&settings, spec, kp, (&sl131, &po131), (seed, tol));
    }
}

#[test]
fn qsa_dense_multislot() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let (s2, p2): (Vec<u32>, Vec<u32>) = (0..48).map(|i| (i % 2, i / 2)).unzip();
    let (s4, p4): (Vec<u32>, Vec<u32>) = (0..32).map(|i| (i / 8, i % 8)).unzip();
    let (two, four) = ((2, 64, &s2, &p2), (4, 32, &s4, &p4));
    for ((seqs, ctx, sl, po), sink_mode, mask, seed) in [
        (two, 0, Mask::Causal, 303),
        (two, 1, Mask::Causal, 304),
        (two, 2, Mask::Causal, 305),
        (four, 0, Mask::Causal, 350),
        (four, 0, Mask::Back(3), 351),
    ] {
        let mut spec = live_spec(seqs, ctx, ctx, 24, 2, 128);
        (spec.sink_mode, spec.mask) = (sink_mode, mask);
        let kp = paged_with(BF16_FORM);
        run_ragged_parity(&settings, spec, kp, (sl, po), (seed, 2.5e-2));
    }
    // Non-ragged whole-sequence parity (seqs=2, ctx=40).
    let g = whole_qsa_graph([2, 40, 24, 2], Mask::Causal, qsa_cfg(4, 128, 8));
    let mut rng = Noise(404);
    let kn = rng.scaled(&[16], false, 0.5);
    let ins = vec![
        rng.scaled(&[2, 40, 2, 16], false, 0.5),
        rng.scaled(&[2, 40, 16], false, 0.5),
        rng.scaled(&[2, 40, 24, 256], false, 0.4),
        rng.scaled(&[2, 40, 2, 256], false, 0.4),
        rng.scaled(&[2, 40, 2, 256], false, 0.4),
    ];
    let dev = live_dev(&settings, kept::DENSE, pins_with(BF16_FORM, BF16_FORM));
    let sizes = [(Seqs, 2), (Context, 40)];
    let (got, want) = dense_pair(&settings, (&g, &sizes), &dev, &kn, &ins);
    let diff = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
    assert!(diff < 2.5e-2, "whole-sequence parity diff={diff}");
}

#[test]
fn qsa_dense_prescale() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    // Large scale with tiny Q verifies FP32 post-QK scaling.
    let mut spec = live_spec(1, 32, 32, 12, 1, 64);
    spec.scale = 64.0;
    let g = ragged_qsa_graph(spec);
    let sizes = [(Seqs, 1), (Context, 32), (Rows, 32)];
    let mut rng = Noise(505);
    let kn = rng.scaled(&[16], false, 0.5);
    let ins = qsa_step_inputs(32, 0, [1e-4, 100.0, 0.5], &mut rng);
    for io in [F32_FORM, BF16_FORM] {
        let dev = live_dev(&settings, kept::DENSE, pins_with(io, BF16_FORM));
        let (got, want) = dense_pair(&settings, (&g, &sizes), &dev, &kn, &ins);
        let g_out = got.floats().unwrap();
        assert!(
            g_out.iter().all(|x| x.is_finite())
                && max_abs_diff(g_out, want.floats().unwrap()) < 2.5e-2
        );
    }
}

#[test]
fn qsa_dense_incremental() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let g = ragged_qsa_graph(live_spec(1, 96, 32, 12, 1, 64));
    let mut rng = Noise(808);
    let kn = rng.scaled(&[16], false, 0.5);
    let steps = [0, 32, 64].map(|at| qsa_step_inputs(32, at, [0.35; 3], &mut rng));
    let mut st = Store::default();
    let wants: Vec<_> = steps
        .iter()
        .map(|s| run_kept(&g, std::slice::from_ref(&kn), &mut st, 0, s).unwrap())
        .collect();
    for layout in [kept::DENSE, &kept::PAGED16 as &'static dyn Layout] {
        let dev = live_dev(&settings, layout, pins_with(BF16_FORM, BF16_FORM));
        let plan_dense = lower(&g, 0, &[(Seqs, 1), (Context, 64), (Rows, 32)], &dev).unwrap();
        let plan_sparse = lower(&g, 0, &[(Seqs, 1), (Context, 96), (Rows, 32)], &dev).unwrap();
        let sparse_qsa = plan_sparse
            .steps
            .iter()
            .any(|s| s.kernel.name().contains("qsa"));
        assert!(has_step(&plan_dense, STEP) && sparse_qsa && !has_step(&plan_sparse, STEP));
        let mut runner = open(plan_dense.clone(), &settings).unwrap();
        upload_tables(runner.as_mut(), &plan_dense, false);
        runner.load(0, kn.view()).unwrap();
        for (i, (step, want)) in steps[..2].iter().zip(&wants).enumerate() {
            let ga = common::run_step(runner.as_mut(), step);
            assert!(
                max_abs_diff(ga.floats().unwrap(), want[0].floats().unwrap()) < 2.5e-2,
                "{i}"
            );
        }
        runner.replan(&plan_sparse).unwrap();
        upload_tables(runner.as_mut(), &plan_sparse, false);
        let ga3 = common::run_step(runner.as_mut(), &steps[2]);
        let (g3, w3) = (ga3.floats().unwrap(), wants[2][0].floats().unwrap());
        assert!(max_abs_diff(g3, w3) < 3.5e-2 && cosine_f32(g3, w3) > 0.995);
    }
}
