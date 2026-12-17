//! QSA block-key harness: graphs, plans, CPU model, parity.

use tessera_attention as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_graph::{DType, Dim, DimName, EntryKind, Graph, PathSeg, Port, Qsa, Role, TensorType};
use tessera_interp::{Store, Tensor, run, run_kept};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load};
use tessera_lower::kept::{self, Layout};
use tessera_lower::{Device, Limits, Pins, Plan, Platform, Settings, Shape, Source, lower};
use tessera_testkit::{Noise, fill};
use tessera_trace::{Model, QsaMrope};

const HEADS: DimName = DimName::named("IndexHeads");
const DIM: DimName = DimName::named("IndexDim");
const BLOCK: DimName = DimName::named("IndexBlockDim");

/// EXLR8 indexer: four heads, 128 wide, 64 rotated, interleaved M-RoPE.
pub(super) const EXLR8: Option<QsaMrope> = Some(QsaMrope {
    sections: [11, 11, 10],
    interleaved: true,
});

fn cfg(compress: u32, budget: u32, rotary: u32, mrope: Option<QsaMrope>) -> Qsa {
    Qsa {
        compress,
        budget,
        rotary,
        theta: 1e4,
        eps: 1e-6,
        ragged: false,
        mrope,
        block_cache: None,
    }
}

fn port(role: Role, ty: TensorType) -> Port {
    Port { role, ty }
}

fn dims_rows(ctx: u64, dim: u64, compress: u64, rows: u64) -> Vec<Dim> {
    vec![
        Dim::bounded(Seqs, 2),
        Dim::bounded(Context, ctx),
        Dim::bounded(Rows, rows),
        Dim::fixed(HEADS, 4),
        Dim::fixed(DIM, dim),
        Dim::fixed(BLOCK, dim / compress),
    ]
}

/// Graph floats stay `F32`. Pins request BF16 storage.
fn k_norm(m: &Model) -> tessera_trace::Tensor {
    m.weight(
        &[PathSeg::Field("k_norm".into())],
        TensorType::new([DIM], DType::F32),
    )
}

/// Whole-sequence keys over a plain key buffer.
pub(super) fn whole_at(
    ctx: u64,
    dim: u64,
    compress: u64,
    rotary: u32,
    mrope: Option<QsaMrope>,
) -> Graph {
    let m = Model::new(dims_rows(ctx, dim, compress, 64));
    let kn = k_norm(&m);
    let mut ports = vec![
        port(
            Role::Tokens,
            TensorType::new([Seqs, Context, HEADS, DIM], DType::F32),
        ),
        port(
            Role::Tokens,
            TensorType::new([Seqs, Context, DIM], DType::F32),
        ),
    ];
    if mrope.is_some() {
        ports.push(port(
            Role::Mrope,
            TensorType::new(vec![Seqs.into(), Context.into(), 3u64.into()], DType::U32),
        ));
    }
    let ins = m.entry_many(EntryKind::Forward, &ports);
    let picked = m.qsa_mrope(
        cfg(compress as u32, 4096, rotary, mrope),
        [&ins[0], &ins[1], &kn],
        ins.get(2),
    );
    m.finish([(Role::Keys, &picked)])
}

/// Ragged keys, appended or written to a persistent block cache.
#[allow(clippy::too_many_arguments, reason = "the whole graph shape")]
pub(super) fn ragged_at_rows(
    ctx: u64,
    dim: u64,
    compress: u64,
    rotary: u32,
    mrope: Option<QsaMrope>,
    cached: bool,
    rows_bound: u64,
) -> Graph {
    let m = Model::new(dims_rows(ctx, dim, compress, rows_bound));
    let kn = k_norm(&m);
    let mut ports = vec![
        port(
            Role::Tokens,
            TensorType::new([Rows, HEADS, DIM], DType::F32),
        ),
        port(Role::Tokens, TensorType::new([Rows, DIM], DType::F32)),
        port(Role::Slots, TensorType::new([Rows], DType::U32)),
        port(Role::Positions, TensorType::new([Rows], DType::U32)),
    ];
    if mrope.is_some() {
        ports.push(port(
            Role::Mrope,
            TensorType::new(vec![Rows.into(), 3u64.into()], DType::U32),
        ));
    }
    let ins = m.entry_many(EntryKind::Step, &ports);
    let by = [&ins[2], &ins[3]];
    let keys = m.kept(TensorType::new([Seqs, Context, DIM], DType::F32));
    let kr = ins[1].append(&keys, by);
    let mr = ins.get(4).map(|t| {
        t.append(
            &m.kept(TensorType::new(
                vec![Seqs.into(), Context.into(), 3u64.into()],
                DType::U32,
            )),
            by,
        )
    });
    let qsa = cfg(compress as u32, 2048, rotary, mrope);
    let picked = match cached {
        true => {
            let bk = m.kept(TensorType::new([Seqs, Context, BLOCK], DType::F32));
            m.qsa_rows_mrope_cached(qsa, [&ins[0], &kr, &kn], by, mr.as_ref(), &bk)
        }
        false => m.qsa_rows_mrope(qsa, [&ins[0], &kr, &kn], by, mr.as_ref()),
    };
    m.finish([(Role::Keys, &picked)])
}

fn platform() -> Platform {
    let mut limits = Limits::assumed();
    limits.group_bytes = 128 * 1024;
    Platform {
        backend: "intel".into(),
        arch: "0xe223".into(),
        name: "Intel(R) Arc(TM) Pro B70 Graphics".into(),
        units: 32,
        bandwidth: 608e9,
        ..Platform::assumed(limits)
    }
}

pub(super) fn entries(p: &Plan) -> Vec<String> {
    p.steps
        .iter()
        .map(|s| s.kernel.entry().to_string())
        .collect()
}

fn plan(g: &Graph, ctx: u64, layout: &'static dyn Layout, keys: Option<&'static dyn Load>) -> Plan {
    plan_sizes(
        g,
        &[(Seqs, 2), (Context, ctx), (Rows, 1)],
        layout,
        keys,
        None,
    )
}

pub(super) fn plan_sizes(
    g: &Graph,
    sizes: &[(DimName, u64)],
    layout: &'static dyn Layout,
    keys: Option<&'static dyn Load>,
    bar: Option<&str>,
) -> Plan {
    // Pin activations and kept rows for `qk_keys` bf16 flags.
    let pins = keys.map_or_else(Pins::default, |f| Pins::default().activations(f).kept(f));
    let mut dev = Device::guess(&Settings::default())
        .on(platform())
        .pinned(pins);
    if let Some(name) = bar {
        dev = dev.without(name);
    }
    dev.kept = layout;
    lower(g, 0, sizes, &dev).unwrap()
}

pub(super) fn assert_keys(p: &Plan, want: &str) {
    let seen = entries(p);
    assert!(seen.contains(&want.to_string()), "{seen:?}");
    assert!(
        !seen.iter().any(|e| e.starts_with("plan_qsa_keys")),
        "generic keys kept {seen:?}"
    );
}

pub fn prepares_whole_keys() {
    for bf16 in [false, true] {
        let g = whole_at(8192, 64, 2, 8, None);
        let p = plan(
            &g,
            8192,
            kept::DENSE,
            Some(if bf16 { BF16_FORM } else { F32_FORM }),
        );
        assert_keys(&p, "qk_keys");
    }
}

pub fn prepares_ragged_keys() {
    let paged = kept::named("paged").expect("paged layout");
    for layout in [kept::DENSE, paged, &kept::PAGED16, kept::RING] {
        for cached in [false, true] {
            let g = ragged_at_rows(8192, 64, 2, 8, None, cached, 64);
            let p = plan(&g, 8192, layout, None);
            assert_keys(&p, "qk_keys");
        }
    }
}

pub fn prepares_exlr8_keys() {
    for cached in [false, true] {
        for form in [BF16_FORM, tessera_lower::form::FP8_FORM] {
            let g = ragged_at_rows(8192, 128, 4, 64, EXLR8, cached, 64);
            let p = plan(&g, 8192, &kept::PAGED16, Some(form));
            assert_keys(&p, "qk_keys");
        }
    }
}

pub fn prepares_split_mrope() {
    let split = Some(QsaMrope {
        sections: [2, 1, 1],
        interleaved: false,
    });
    let g = whole_at(8192, 16, 2, 8, split);
    let p = plan(&g, 8192, kept::DENSE, None);
    assert_keys(&p, "qk_keys");
}

/// The expand draft must own a short-context plan.
fn assert_expanded(p: &Plan, tag: &str) {
    let got = entries(p);
    let has = |pfx: &str| got.iter().any(|e| e.starts_with(pfx));
    assert!(
        has("plan_qsa_all_v2"),
        "{tag} lost the expand draft: {got:?}"
    );
    assert!(!has("qk_keys"), "{tag} qk_keys hijacked: {got:?}");
}

pub fn prepares_expand_short_context() {
    for bf16 in [false, true] {
        let g = whole_at(64, 64, 2, 8, None);
        let p = plan(
            &g,
            64,
            kept::DENSE,
            Some(if bf16 { BF16_FORM } else { F32_FORM }),
        );
        assert_expanded(&p, "whole");
    }
    let g = ragged_at_rows(64, 64, 2, 8, None, false, 64);
    let p = plan(&g, 64, kept::DENSE, None);
    assert_expanded(&p, "ragged");
}

/// Lanes per group, mirroring `keys_threads`.
fn model_threads(dim: u32) -> usize {
    dim.clamp(32, 256).next_multiple_of(32).min(256) as usize
}

/// Staged emission uses SLM tables for angles, rows, indices.
pub fn emits_slm_tables() {
    for (dim, compress, rotary, threads) in [
        (128u32, 4u32, 64u32, 128usize),
        (64, 2, 8, 64),
        (16, 2, 8, 32),
        (256, 4, 128, 256),
    ] {
        let g = whole_at(8192, dim as u64, compress as u64, rotary, None);
        let p = plan(&g, 8192, kept::DENSE, None);
        let step = p
            .steps
            .iter()
            .find(|s| s.kernel.entry().to_string() == "qk_keys")
            .unwrap_or_else(|| panic!("no qk_keys step in {:?}", entries(&p)));
        let Source::Fixed { text, .. } = step.kernel.source() else {
            panic!("qk_keys must ship fixed text");
        };
        let text = text[Backend::Intel];
        assert!(
            text.contains(&format!("#define QK_DIM {dim}u")),
            "dim {dim} lost its width define"
        );
        assert!(
            text.contains(&format!("#define QK_THREADS {threads}u")),
            "dim {dim} picked the wrong lane count"
        );
        assert_eq!(threads, model_threads(dim));
        assert!(text.contains("local float qk_ang["), "{dim} lost angles");
        assert!(text.contains("local ulong qk_rows["), "{dim} lost rows");
        assert!(text.contains("local ulong qk_dstt["), "{dim} lost indices");
        assert!(text.contains("ang[j]"), "{dim} lost the angle read");
        assert!(
            text.contains("qk_st1(out_buf, dstt[j],"),
            "{dim} lost dstt writes"
        );
        assert!(
            text.contains("qk_grp_max_store"),
            "{dim} lost the butterfly"
        );
        assert!(
            text.contains("sub_group_shuffle_xor"),
            "{dim} lost the subgroup shuffle"
        );
        assert!(
            text.contains("float sq = 0.0f"),
            "{dim} lost the serial sum"
        );
        assert!(!text.contains("qk_dst("), "{dim} kept the dst helper");
        let launches = step.launches();
        let want = Shape::grid((8192 / compress as usize, 2), threads);
        assert!(
            launches.iter().any(|l| l.shape == want),
            "{dim} grid missing {want:?}: {} launches",
            launches.len()
        );
    }
}

/// f32 model of the kernel arithmetic, shared by both ports.
mod qk_model {
    const SCALE_UP: f32 = f32::from_bits(0x5f80_0000);
    const SCALE_DN: f32 = f32::from_bits(0x1f80_0000);

    #[derive(Clone, Copy)]
    pub struct Mr {
        pub axes: u32,
        pub sections: [u32; 3],
        pub interleaved: bool,
        pub stride: u32,
    }

    #[derive(Clone, Copy)]
    pub(super) struct Cfg {
        pub mode: u32,
        pub param: u32,
        pub shift: u32,
        pub mask: u32,
        pub dim: u32,
        pub compress: u32,
        pub rotary: u32,
        pub theta: f32,
        pub eps: f32,
        pub mrope: Option<Mr>,
    }

    pub struct Block<'a> {
        pub k: &'a [f32],
        pub kn: &'a [f32],
        pub table: &'a [u32],
        pub mrope: &'a [u32],
        pub slot: u32,
        pub start: u32,
        pub inc: bool,
        pub dst_base: usize,
        pub out_len: usize,
    }

    /// OpenCL `fmax`, NaN goes to the number side.
    fn max2(a: f32, b: f32) -> f32 {
        if a.is_nan() {
            b
        } else if b.is_nan() || a > b {
            a
        } else {
            b
        }
    }

    fn rsqrt(x: f32) -> f32 {
        1.0f32 / x.sqrt()
    }

    pub(super) fn qk_row(c: &Cfg, table: &[u32], slot: u32, pos: u32) -> usize {
        match c.mode {
            1 => {
                let page = table[slot as usize * c.param as usize + (pos >> c.shift) as usize]
                    & 0x3FFF_FFFF;
                ((page << c.shift) | (pos & c.mask)) as usize
            }
            2 => (slot * c.param + pos % c.param) as usize,
            3 => (pos * c.param + slot) as usize,
            _ => (slot * c.param + pos) as usize,
        }
    }

    #[derive(Default)]
    struct Acc {
        hi: f32,
        lo: f32,
        hi_err: f32,
        lo_err: f32,
    }

    fn acc_add(a: &mut Acc, v: f32) {
        if v > -1.0 && v < 1.0 {
            let x = v * SCALE_UP;
            let t = a.lo + x;
            let bb = t - a.lo;
            a.lo_err += (a.lo - (t - bb)) + (x - bb);
            a.lo = t;
        } else {
            let x = v * SCALE_DN;
            let t = a.hi + x;
            if t.to_bits() & 0x7F80_0000 != 0x7F80_0000 {
                let bb = t - a.hi;
                a.hi_err += (a.hi - (t - bb)) + (x - bb);
            }
            a.hi = t;
        }
    }

    fn acc_done(a: &Acc, r: u32) -> f32 {
        let rf = r as f32;
        let up = (a.hi / rf + a.hi_err / rf) * SCALE_UP;
        let dn = (a.lo / rf + a.lo_err / rf) * SCALE_DN;
        up + dn
    }

    /// The shared angle routine, exact full-precision `pow` value.
    fn qk_ang(j: u32, base: u32, c: &Cfg, mr: &[u32; 3]) -> f32 {
        let mut pos = base as f32;
        let mut local_j = j;
        let mut denom = c.rotary;
        if let Some(m) = c.mrope {
            let mut axis = 0u32;
            if m.interleaved {
                let rem = j % 3;
                if rem == 1 && j < m.sections[1] * 3 {
                    axis = 1;
                } else if rem == 2 && j < m.sections[2] * 3 {
                    axis = 2;
                }
            } else if j >= m.sections[0] {
                if j < m.sections[0] + m.sections[1] {
                    axis = 1;
                    local_j = j - m.sections[0];
                    denom = m.sections[1] << 1;
                } else {
                    axis = 2;
                    local_j = j - m.sections[0] - m.sections[1];
                    denom = m.sections[2] << 1;
                }
            } else {
                denom = m.sections[0] << 1;
            }
            pos = if axis < m.axes {
                mr[axis as usize] as f32
            } else {
                base as f32
            };
        }
        pos * c.theta.powf(-((local_j << 1) as f32) / denom as f32)
    }

    fn load_mr(b: &Block, c: &Cfg, hoisted: Option<usize>) -> [u32; 3] {
        let mut mr = [0u32; 3];
        if let Some(m) = c.mrope {
            let mrow = if m.stride == 0 {
                hoisted.unwrap_or_else(|| qk_row(c, b.table, b.slot, b.start))
            } else {
                (b.slot * m.stride + b.start) as usize
            };
            for (t, v) in mr.iter_mut().enumerate().take(m.axes.min(3) as usize) {
                *v = b.mrope[mrow * m.axes as usize + t];
            }
        }
        mr
    }

    fn norm_of(pool: &[f32], max_abs: f32, eps: f32) -> (f32, f32) {
        let guard = if eps > 0.0 { eps * rsqrt(eps) } else { 0.0 };
        let mut sc = 1.0f32;
        if max_abs.is_finite() && (max_abs > 1e10 || (max_abs > 0.0 && max_abs < 1e-10)) {
            sc = max2(max_abs, guard);
        }
        let mut sq = 0.0f32;
        for &x in pool {
            let u = x / sc;
            sq += u * u;
        }
        (sc, rsqrt(sq / pool.len() as f32 + (eps / sc) / sc))
    }

    fn apply_norm(pool: &mut [f32], kn: &[f32], sc: f32, inv: f32) {
        for (p, &k) in pool.iter_mut().zip(kn) {
            let raw = *p;
            *p = ((if sc == 1.0 { raw } else { raw / sc }) * inv) * (1.0 + k);
        }
    }

    fn pool_of(b: &Block, c: &Cfg, row_of: impl Fn(usize) -> usize) -> Vec<f32> {
        let dim = c.dim as usize;
        let mut pool = vec![0.0f32; dim];
        for (d, slot) in pool.iter_mut().enumerate() {
            let mut a = Acc::default();
            for o in 0..c.compress as usize {
                acc_add(&mut a, b.k[row_of(o) * dim + d]);
            }
            *slot = acc_done(&a, c.compress);
        }
        pool
    }

    fn rotate(
        pool: &[f32],
        rotary: u32,
        ang_of: impl Fn(usize) -> f32,
        idx_of: impl Fn(usize) -> usize,
        out_len: usize,
    ) -> Vec<f32> {
        let mut out = vec![f32::NAN; out_len];
        let pairs = (rotary >> 1) as usize;
        for j in 0..pairs {
            let ang = ang_of(j);
            let sn = ang.sin();
            let cs = ang.cos();
            let a = pool[j];
            let cc = pool[j + pairs];
            out[idx_of(j)] = a * cs - cc * sn;
            out[idx_of(j + pairs)] = a * sn + cc * cs;
        }
        for e in pairs * 2..pool.len() {
            out[idx_of(e)] = pool[e];
        }
        out
    }

    /// Reference sequence, rows and indices recomputed per element.
    pub(super) fn emit_ref(b: &Block, c: &Cfg) -> Vec<f32> {
        let dim = c.dim as usize;
        let row = |o: usize| qk_row(c, b.table, b.slot, b.start + o as u32);
        let mut pool = pool_of(b, c, row);
        let mut max_abs = 0.0f32;
        for &x in &pool {
            let mag = x.abs();
            if mag > max_abs {
                max_abs = mag;
            }
        }
        let (sc, inv) = norm_of(&pool, max_abs, c.eps);
        apply_norm(&mut pool, b.kn, sc, inv);
        let mr = load_mr(b, c, None);
        let row_w = dim / c.compress as usize;
        let idx = |e: usize| {
            if b.inc {
                qk_row(c, b.table, b.slot, b.start + (e / row_w) as u32) * row_w + e % row_w
            } else {
                b.dst_base + e
            }
        };
        rotate(
            &pool,
            c.rotary,
            |j| qk_ang(j as u32, b.start, c, &mr),
            idx,
            b.out_len,
        )
    }

    /// Optimized sequence, rows, indices and angles staged in tables.
    pub(super) fn emit_opt(b: &Block, c: &Cfg) -> Vec<f32> {
        let dim = c.dim as usize;
        let t = super::model_threads(c.dim);
        let mut rows = vec![0usize; dim];
        for (o, r) in rows.iter_mut().enumerate().take(c.compress as usize) {
            *r = qk_row(c, b.table, b.slot, b.start + o as u32);
        }
        let mut pool = pool_of(b, c, |o| rows[o]);
        let row_w = dim / c.compress as usize;
        let mut dstt = vec![0usize; dim];
        for e in 0..dim {
            dstt[e] = if b.inc {
                rows[e / row_w] * row_w + e % row_w
            } else {
                b.dst_base + e
            };
        }
        let mut red = vec![0.0f32; t / 32];
        for (s, lane_max) in red.iter_mut().enumerate() {
            let mut lanes = [0.0f32; 32];
            for (lane, v) in lanes.iter_mut().enumerate() {
                let tid = s * 32 + lane;
                let mut m = 0.0f32;
                let mut d = tid;
                while d < dim {
                    m = max2(m, pool[d].abs());
                    d += t;
                }
                *v = m;
            }
            for d in [16u32, 8, 4, 2, 1] {
                let src = lanes;
                lanes = std::array::from_fn(|i| max2(lanes[i], src[(i ^ d as usize) & 31]));
            }
            *lane_max = lanes[0];
        }
        let mut max_abs = red[0];
        for &r in &red[1..] {
            max_abs = max2(max_abs, r);
        }
        let (sc, inv) = norm_of(&pool, max_abs, c.eps);
        apply_norm(&mut pool, b.kn, sc, inv);
        let mr = load_mr(b, c, Some(rows[0]));
        let mut ang = vec![0.0f32; dim / 2 + 1];
        for (j, a) in ang.iter_mut().enumerate().take((c.rotary >> 1) as usize) {
            *a = qk_ang(j as u32, b.start, c, &mr);
        }
        rotate(&pool, c.rotary, |j| ang[j], |e| dstt[e], b.out_len)
    }
}

fn bits_eq(got: &[f32], want: &[f32], tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{tag}: element {i}");
    }
}

/// Deterministic keys, styles trip the guard path.
fn keys_data(seed: u64, len: usize, style: u32) -> Vec<f32> {
    let mut noise = Noise(seed);
    let scale = [1.0f32, 1e12, 1e-12, 1.0, 1.0][style as usize];
    let mut v: Vec<f32> = (0..len).map(|_| noise.draw()).collect();
    for x in &mut v {
        *x *= scale;
        if style == 3 {
            *x = x.round();
        }
    }
    if let Some(x) = v.first_mut().filter(|_| style == 4) {
        *x = f32::NAN;
    }
    v
}

#[derive(Clone, Copy)]
struct Case {
    dim: u32,
    compress: u32,
    rotary: u32,
    mode: u32,
    param: u32,
    shift: u32,
    mask: u32,
    slot: u32,
    start: u32,
    inc: bool,
    mrope: Option<qk_model::Mr>,
    eps: f32,
    seed: u64,
    style: u32,
}

/// Runs both ports on one block, bit equality required.
fn check_case(tag: &str, cse: &Case) {
    let c = qk_model::Cfg {
        mode: cse.mode,
        param: cse.param,
        shift: cse.shift,
        mask: cse.mask,
        dim: cse.dim,
        compress: cse.compress,
        rotary: cse.rotary,
        theta: 1e4,
        eps: cse.eps,
        mrope: cse.mrope,
    };
    let table_len = if cse.mode == 1 {
        cse.slot as usize * cse.param as usize
            + ((cse.start + cse.compress) >> cse.shift) as usize
            + 1
    } else {
        0
    };
    // A permuted page table exercises the hoisted rows.
    let table: Vec<u32> = (0..table_len)
        .map(|i| ((i as u32 * 7 + 3) % 16) | (((i as u32) << cse.shift) & 0x3FFF_F000))
        .collect();
    let rows_needed = (0..cse.compress)
        .map(|o| qk_model::qk_row(&c, &table, cse.slot, cse.start + o))
        .max()
        .unwrap_or(0);
    let k = keys_data(cse.seed, (rows_needed + 1) * cse.dim as usize, cse.style);
    let kn = keys_data(cse.seed ^ 0x5eed, cse.dim as usize, 0);
    let mrow = cse.mrope.map_or(0, |m| {
        if m.stride == 0 {
            rows_needed
        } else {
            (cse.slot * m.stride + cse.start) as usize
        }
    });
    let mrope: Vec<u32> = (0..=(mrow * 3 + 2))
        .map(|i| [1u32, 5, 9, 2, 6, 11][i % 6])
        .collect();
    let row_w = (cse.dim / cse.compress) as usize;
    let out_len = if cse.inc {
        (rows_needed + 1) * row_w
    } else {
        cse.dim as usize
    };
    let b = qk_model::Block {
        k: &k,
        kn: &kn,
        table: &table,
        mrope: &mrope,
        slot: cse.slot,
        start: cse.start,
        inc: cse.inc,
        dst_base: 0,
        out_len,
    };
    let want = qk_model::emit_ref(&b, &c);
    let got = qk_model::emit_opt(&b, &c);
    bits_eq(&got, &want, tag);
}

pub fn table_port_bits() {
    let split = || {
        Some(qk_model::Mr {
            axes: 3,
            sections: [2, 1, 1],
            interleaved: false,
            stride: 4,
        })
    };
    let inter = || {
        Some(qk_model::Mr {
            axes: 3,
            sections: [11, 11, 10],
            interleaved: true,
            stride: 0,
        })
    };
    let base = Case {
        dim: 128,
        compress: 4,
        rotary: 64,
        mode: 0,
        param: 4096,
        shift: 0,
        mask: 0,
        slot: 1,
        start: 8,
        inc: false,
        mrope: None,
        eps: 1e-6,
        seed: 7,
        style: 0,
    };
    let paged = Case {
        mode: 1,
        param: 32,
        shift: 4,
        mask: 15,
        start: 20,
        seed: 17,
        ..base
    };
    let mut id = 0u32;
    let mut run = |tag: &str, mut c: Case, f: &dyn Fn(&mut Case)| {
        f(&mut c);
        id += 1;
        check_case(&format!("{tag}#{id}"), &c);
    };
    run("dense", base, &|_| {});
    run("paged", paged, &|_| {});
    run("dense-all-rotated", base, &|c| {
        c.rotary = 128;
        c.seed = 11;
    });
    run("dense-exlr8", base, &|c| {
        c.mrope = inter();
        c.seed = 13;
    });
    run("paged-cached", paged, &|c| {
        c.inc = true;
        c.seed = 19;
    });
    run("paged-rotary-full", paged, &|c| {
        c.rotary = 128;
        c.inc = true;
        c.seed = 23;
    });
    run("ring", base, &|c| {
        c.mode = 2;
        c.param = 64;
        c.dim = 64;
        c.compress = 2;
        c.rotary = 16;
        c.start = 4;
        c.seed = 29;
    });
    run("interleaved", base, &|c| {
        c.mode = 3;
        c.param = 3;
        c.dim = 32;
        c.compress = 4;
        c.rotary = 8;
        c.slot = 2;
        c.seed = 31;
    });
    run("split-mrope-small", base, &|c| {
        c.dim = 16;
        c.compress = 2;
        c.rotary = 8;
        c.mrope = split();
        c.start = 2;
        c.seed = 37;
    });
    for style in [1, 2, 3, 4] {
        let tag = format!("guards-style-{style}");
        run(&tag, base, &|c| {
            c.style = style;
            c.seed = 41 + u64::from(style);
        });
        let tag = format!("guards-style-{style}-paged");
        run(&tag, paged, &|c| {
            c.style = style;
            c.seed = 51 + u64::from(style);
        });
    }
    run("eps-zero", base, &|c| {
        c.eps = 0.0;
        c.seed = 61;
    });
    run("eps-zero-paged-cached", paged, &|c| {
        c.eps = 0.0;
        c.inc = true;
        c.seed = 67;
    });
    run("single-thread-block", base, &|c| {
        c.compress = 128;
        c.rotary = 128;
        c.param = 1024;
        c.start = 0;
        c.seed = 71;
    });
}

pub(super) fn sample(g: &Graph, sizes: &[(DimName, u64)], seed: u64) -> (Vec<Tensor>, Vec<Tensor>) {
    let mut noise = Noise(seed);
    let w: Vec<_> = g
        .weights
        .iter()
        .map(|x| fill(g, &x.ty, sizes, &mut noise).unwrap())
        .collect();
    let rows = sizes
        .iter()
        .find(|(n, _)| *n == Rows)
        .map_or(1, |(_, r)| *r as usize);
    let ins = g.entries[0]
        .inputs
        .iter()
        .map(|p| match p.role {
            Role::Slots => Tensor::u32(vec![rows], vec![0; rows]),
            Role::Positions => Tensor::u32(vec![rows], (0..rows as u32).collect()),
            Role::Mrope => {
                let t = fill(g, &p.ty, sizes, &mut noise).unwrap();
                let n: usize = t.shape.iter().product();
                Tensor::u32(t.shape, (0..n as u32).map(|i| i % 7).collect())
            }
            _ => fill(g, &p.ty, sizes, &mut noise).unwrap(),
        })
        .collect();
    (w, ins)
}

/// `tessera_interp` runs the bf16-pinned parity graphs clean.
pub fn runs_bf16_pinned() {
    for bf16 in [false, true] {
        let form = Some(if bf16 { BF16_FORM } else { F32_FORM });
        let sizes = [(Seqs, 2), (Context, 8192)];
        let g = whole_at(8192, 128, 4, 64, None);
        let (w, ins) = sample(&g, &sizes, 5);
        run(&g, &w, 0, &ins).unwrap();
        assert_keys(&plan_sizes(&g, &sizes, kept::DENSE, form, None), "qk_keys");
        let sizes = [(Seqs, 1), (Context, 4096), (Rows, 512)];
        let g = ragged_at_rows(4096, 128, 4, 64, EXLR8, false, 512);
        let (w, ins) = sample(&g, &sizes, 11);
        run_kept(&g, &w, &mut Store::default(), 0, &ins).unwrap();
        assert_keys(
            &plan_sizes(&g, &sizes, &kept::PAGED16, form, None),
            "qk_keys",
        );
    }
}
