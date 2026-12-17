//! Fused GeGLU activation and trellis prefill activation prep rule.

use crate::plain_bf16;
use tessera_cuda_rocm_trellis::{DtrTune, TrellisPreMma, plan_target, pre_sk_splits, resolve_tile};
use tessera_cuda_trellis_a8::{A8_CUH, dense_mode};
use tessera_device::{cuda_rule, f32_only, sm_arch};
use tessera_graph::{Act, Order, Stage};
use tessera_linear::io::{BLOCK, RocmSource, THREADS, cuda_needs, x_accepts};
use tessera_linear::trellis_form::{dense_pick_cuda, find_matmul, is_k2_form};
use tessera_linear::{Dense, Epi, match_trellis_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Compute, Draft, Kernel, Launch, Load, Read, Shape, Step, T, Term, Tree};

const GEGLU_CU: &str = include_str!("trellis_geglu.cu");

tessera_device::device_module!(
    geglu_source,
    geglu_source_with = Cuda("trellis_geglu.kernel", GEGLU_CU, &[("a8.cuh", A8_CUH)])
);

tessera_kernel_registry::knob_table! {
    kernel "trellis_geglu" as GegluTune;
    enable = 1, knob 0..=1;
    single_max_nblk = 16, knob 0..=16;
    stream_mb = 20, knob 0..=1024;
    min_base = 32, knob 1..=256;
}

const A8_TILE_WORDS: usize = 256;

/// Matches unshared `Mul(Act::GeluTanh(gate), up)` in either order.
fn match_geglu(tree: &Tree, at: T, elems: usize) -> Option<(T, bool, T, bool)> {
    let n = tree.node(at);
    if tree.root(at)
        || tree.outputs.iter().any(|(o, _)| *o == at)
        || tree.appends(at)
        || n.term != Term::Stage(Stage::Mul)
        || n.args.len() != 2
        || tree.elements(at) != elems
    {
        return None;
    }
    for (a, b) in [(n.args[0], n.args[1]), (n.args[1], n.args[0])] {
        if tree.root(a) || tree.outputs.iter().any(|(o, _)| *o == a) || tree.appends(a) {
            continue;
        }
        let an = tree.node(a);
        if an.term != Term::Stage(Stage::Act(Act::GeluTanh)) || an.args.len() != 1 {
            continue;
        }
        let gate = an.args[0];
        if tree.elements(gate) != elems || tree.elements(b) != elems {
            continue;
        }
        let (Some(g_bf16), Some(u_bf16)) = (
            plain_bf16(tree.node(gate).form),
            plain_bf16(tree.node(b).form),
        ) else {
            continue;
        };
        return Some((gate, g_bf16, b, u_bf16));
    }
    None
}

fn dense_mx8_ok(k2: u32, book: u32, mx8_f16: bool) -> bool {
    !is_k2_form(k2, book)
        || (mx8_f16
            && ((book == 3 && matches!(k2, 3 | 4 | 5 | 6 | 8 | 9))
                || (book == 5 && matches!(k2, 4 | 6 | 8 | 10 | 12))))
}

fn prep_len(m: usize, k: usize, fmt: u32, single: bool) -> usize {
    let (tiles, blocks) = (m.div_ceil(64), k / BLOCK);
    match (fmt, single) {
        (0, _) => tiles * blocks * 8 * 512,
        (1, true) => tiles * blocks * 8 * A8_TILE_WORDS + tiles * 64,
        (1, false) => tiles * blocks * 8 * A8_TILE_WORDS + tiles * 64 + m * blocks,
        _ => tiles * blocks * 8 * A8_TILE_WORDS + tiles * 64 * blocks,
    }
}

fn prep_smem(p: &TrellisPrepGeglu) -> usize {
    match p.fmt {
        0 if p.mx8 => 8 * 272 * 4,
        0 => 8 * 512 * 4,
        1 if p.single => {
            let nb = p.k / BLOCK;
            let g = if nb.is_multiple_of(4) {
                4
            } else if nb.is_multiple_of(2) {
                2
            } else {
                1
            };
            g * A8_TILE_WORDS * 4 + 32
        }
        2 => A8_TILE_WORDS * 4 + 32,
        _ => 8 * A8_TILE_WORDS * 4 + 256,
    }
}

fn prep_defs(p: &TrellisPrepGeglu) -> Vec<(&'static str, usize)> {
    let mut defs = vec![
        ("GEGLU_FMT", p.fmt as usize),
        ("GEGLU_MX8", usize::from(p.mx8)),
        ("GEGLU_SINGLE_NBLK", if p.single { p.k / BLOCK } else { 0 }),
        ("GEGLU_G_BF16", usize::from(p.g_bf16)),
        ("GEGLU_U_BF16", usize::from(p.u_bf16)),
        ("GEGLU_TURNED", usize::from(p.turned)),
        ("GEGLU_STREAM", usize::from(p.stream_out)),
    ];
    if let Some(v) = p.min_blocks {
        defs.push(("GEGLU_BLK", v as usize));
    }
    defs
}

fn prep_name(p: &TrellisPrepGeglu) -> &'static str {
    match (p.fmt, p.mx8) {
        (0, true) => "trellis_prep_geglu_mx8",
        (0, false) => "trellis_prep_geglu_f16",
        _ => "trellis_prep_geglu_a8",
    }
}

/// Fused GeGLU activation and trellis prefill activation prep.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = prep_name(self),
    sizes = [self.m, self.k],
    work = self.m * self.k,
    accepts = prep_accepts,
    emits = f32_only,
    needs = cuda_needs(prep_smem(self)),
    order = Order::PerConfig,
    source = geglu_source_with("dtr_prep_geglu", prep_defs(self)),
    launches = prep_launches,
    load = prep_load,
    load_key = tessera_lower::load_key((
        self.m,
        self.k,
        self.fmt,
        self.mx8,
        self.turned,
        self.g_bf16,
        self.u_bf16,
        self.single,
        self.stream_out,
        self.min_blocks,
    )),
    shared,
    unproven,
)]
struct TrellisPrepGeglu {
    m: usize,
    k: usize,
    fmt: u32,
    mx8: bool,
    turned: bool,
    g_bf16: bool,
    u_bf16: bool,
    single: bool,
    stream_out: bool,
    min_blocks: Option<u32>,
}

fn prep_accepts(p: &TrellisPrepGeglu, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(p.g_bf16, form),
        1 => x_accepts(p.u_bf16, form),
        _ => form.name() == "f32",
    }
}

fn prep_load(p: &TrellisPrepGeglu, _: usize) -> Option<Load> {
    let passes = if p.fmt == 1 && !p.single { 2.0 } else { 1.0 };
    let (ge, ue) = (if p.g_bf16 { 2 } else { 4 }, if p.u_bf16 { 2 } else { 4 });
    let out_elem = if p.fmt != 0 || p.mx8 { 1.0 } else { 2.0 };
    let (across, down) = match (p.fmt, p.single) {
        (1, true) => (1, p.m.div_ceil(8)),
        (2, _) => (p.k / BLOCK, p.m.div_ceil(8)),
        _ => (p.k / BLOCK, p.m.div_ceil(64)),
    };
    let mut reads = vec![
        (ge * p.m * p.k) as f64 * passes,
        (ue * p.m * p.k) as f64 * passes,
    ];
    if p.turned {
        reads.push((4 * p.k) as f64);
    }
    Some(Load {
        threads: across * down * THREADS,
        group: THREADS,
        trips: passes,
        reads,
        written: out_elem * (p.m * p.k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn prep_launches(p: &TrellisPrepGeglu, step: &Step) -> Vec<Launch> {
    let (first, across, down) = match (p.fmt, p.single) {
        (1, true) => (1u32, 1, p.m.div_ceil(8)),
        (2, _) => (1u32, p.k / BLOCK, p.m.div_ceil(8)),
        (1, false) => (0u32, p.k / BLOCK, p.m.div_ceil(64)),
        _ => (1u32, p.k / BLOCK, p.m.div_ceil(64)),
    };
    let mut launches = Vec::with_capacity(2 - first as usize);
    for phase in first..2 {
        let suh = if p.turned { step.read(2) } else { step.read(0) };
        launches.push(Launch {
            args: vec![
                step.read(0),
                step.read(1),
                suh,
                step.out(),
                Arg::count(p.m),
                Arg::count(p.k),
                Arg::value(&phase),
            ],
            shape: Shape::Grid {
                across,
                down,
                threads: THREADS,
            },
        });
    }
    launches
}

fn resolve_blk(tune: DtrTune<'_>, tile: usize, d: &Dense) -> Option<u32> {
    match (tile, d.bits, d.book, d.turned()) {
        (128, 4, 0, true) => tune.t16_min_blocks().or_else(|| tune.min_blocks()),
        (64, 4, 0, true) => tune.t8_min_blocks().or_else(|| tune.min_blocks()),
        _ => tune.min_blocks(),
    }
    .map(|v| v as u32)
}

fn eval_trellis_geglu(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let (d, epi): (Dense, Epi) = match_trellis_site(tree, at, dense_pick_cuda)?;
    if epi.mode != 0
        && (tessera_device::epilogue::rot_out(epi.mode)
            || tessera_device::epilogue::per_row_bias2(epi.mode))
    {
        return None;
    }
    let rule = if d.turned() {
        "trellis_turned"
    } else {
        "trellis_mma"
    };
    let target = plan_target(tree, d.m);
    let gtune = GegluTune::at(&tree.knobs, target);
    if gtune.enable() == 0 {
        return None;
    }
    let tune = DtrTune::at(&tree.knobs, target, rule);
    if d.m < tune.prefill_min_rows() {
        return None;
    }
    let (gate, g_bf16, up, u_bf16) = match_geglu(tree, d.x, d.m * d.k)?;
    if pre_sk_splits(&tree.knobs, target).is_some_and(|s| s > 1)
        || tune.splits().is_some_and(|s| s > 1)
    {
        return None;
    }
    let mm = find_matmul(tree, at, None, 12)?;
    let mx8_ok =
        tree.compute_at(mm) == Compute::Bf16 && dense_mx8_ok(d.k2, d.book, tune.mx8_f16() != 0);
    let a8 = dense_mode(tree, mm, &d, mx8_ok);
    let mx8 = mx8_ok && a8 == 0 && sm_arch(&tree.chip).is_some_and(|v| v >= 120);
    let mut tile = match resolve_tile(tree, rule, d.m, d.n) {
        Ok(t) => t,
        Err(e) => return Some(Err(e)),
    };
    let ibs = d.k / BLOCK;
    if ibs < tune.prefill_down_max_ibs() && tune.prefill_tile().is_none() {
        let nblk = d.n / BLOCK;
        if tile == 128 && d.m.div_ceil(128) * nblk <= tune.prefill_t128_down_groups() {
            tile = 64;
        }
        if tile == 64 && d.m.div_ceil(64) * nblk < tune.prefill_t64_down_groups() {
            tile = 32;
        }
    }
    let base = (d.n / BLOCK) * d.m.div_ceil(tile);
    if ibs >= 8 && base < gtune.min_base() {
        // Try a smaller row tile before deferring to split-K.
        let mut fit = None;
        for cand in [64usize, 32] {
            if cand < tile && (d.n / BLOCK) * d.m.div_ceil(cand) >= gtune.min_base() {
                fit = Some(cand);
                break;
            }
        }
        tile = fit?;
    }
    let single = a8 == 1 && ibs <= gtune.single_max_nblk();
    let out_bytes =
        d.m.saturating_mul(d.k)
            .saturating_mul(if a8 != 0 || mx8 { 1 } else { 2 });
    let stream_out = gtune.stream_mb() > 0 && out_bytes >= gtune.stream_mb() << 20;
    let prep = TrellisPrepGeglu {
        m: d.m,
        k: d.k,
        fmt: a8,
        mx8,
        turned: d.turned(),
        g_bf16,
        u_bf16,
        single,
        stream_out,
        min_blocks: tune.prep_min_blocks().map(|v| v as u32),
    };
    let prep_reads: Vec<Read> = [gate, up]
        .into_iter()
        .chain(d.turn.map(|[suh, _]| suh))
        .map(Read::Node)
        .collect();
    let prep_draft = Draft::new(prep, prep_reads, prep_len(d.m, d.k, a8, single));
    let mma = TrellisPreMma {
        m: d.m,
        n: d.n,
        k: d.k,
        ks: 1,
        tile,
        min_blocks: resolve_blk(tune, tile, &d),
        bits: d.k2,
        book: d.book,
        turned: d.turned(),
        y_bf16: if epi.mode == 0 { d.y_bf16 } else { epi.y_bf16 },
        rocm: RocmSource(None),
        mx8,
        mode: epi.mode,
        o_bf16: epi.o_bf16,
        rot_out: false,
        swizzle: tune.prefill_swizzle(),
        a8,
        out_stream_mb: tune.out_stream_mb(),
        form: d.form,
    };
    let mma_reads: Vec<Read> = [Read::Draft(0), Read::Node(d.w)]
        .into_iter()
        .chain(d.turn.map(|[_, svh]| Read::Node(svh)))
        .chain(epi.other.map(Read::Node))
        .chain(epi.bias2.map(Read::Node))
        .collect();
    let mma_draft = Draft::new(mma, mma_reads, d.m * d.n);
    Some(Ok(vec![prep_draft, mma_draft]))
}

cuda_rule!("trellis_geglu", check = eval_trellis_geglu);
