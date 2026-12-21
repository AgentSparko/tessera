//! Fused CUDA prefill 2-projection ReLU^2 rotated trellis MoE.

use tessera_device::flag;
use tessera_cuda_rocm_trellis::{coded_compute, dtr_needs, parse_trellis, prefill_min_rows};
use tessera_device::io::{BLOCK, THREADS, x_accepts};
use tessera_device::trellis_form::{is_k2_form, is_q7x, max_tiles, meta_len};
use tessera_device::{Backend, cuda_rule, f32_only, needs, sm_arch};
use tessera_graph::{Act, Op, Order, Select, Stage};
use tessera_lower::form::{ActDtype, Load as Stored};
use tessera_lower::sites::Coded;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const MOE_RELU2_GROUP: &str = include_str!("group.cu");
pub(crate) const MOE_RELU2_PF: &str = include_str!("prefill.cu");
const GROUP_SMEM: usize = 2064 * 4;
const MX8_TILE_WORDS: usize = 272;

const R2_X_BF16: u32 = 1 << 1;
const R2_HAS_SIGNS_IN: u32 = 1 << 2;
const R2_SIGNS_IN_BF16: u32 = 1 << 3;
const R2_X_ROUND_BF16: u32 = 1 << 4;
const R2_UP_Y_BF16: u32 = 1 << 5;
const R2_RELU_BF16: u32 = 1 << 6;
const R2_INNER_BF16: u32 = 1 << 7;
const R2_CAP_SCALE_BF16: u32 = 1 << 9;
const R2_CAP_TANH_BF16: u32 = 1 << 10;

const R2_HAS_SIGNS_OUT: u32 = 1 << 1;
const R2_SIGNS_OUT_BF16: u32 = 1 << 2;
const R2_OUT_BF16: u32 = 1 << 3;
const R2_SKIP_ZERO: u32 = 1 << 4;
const R2_DN_SPLIT_HALF: u32 = 1 << 5;

const PF_PREP_SMEM: usize = 8 * MX8_TILE_WORDS * 4 + 512;
const PF_UP_SMEM: [usize; 3] = [21_248, 38_400, 42_496];
const PF16_UP_SMEM: [usize; 3] = [34_816, 40_960, 43_008];
const PF_DN_SMEM: [usize; 3] = [17_472, 38_464, 42_560];
const PF16_DN_SMEM: [usize; 3] = [34_880, 41_024, 43_072];
const PF_UP_GEN_EXTRA: usize = 64;

tessera_device::device_module!(
    pub(crate) moe_relu2_group_source,
    pub(crate) moe_relu2_group_source_with = Cuda("moe_relu2_group.kernel", MOE_RELU2_GROUP)
);

tessera_device::device_module!(
    pub(crate) moe_relu2_pf_source,
    pub(crate) moe_relu2_pf_source_with = Cuda(
        "moe_relu2_pf.kernel",
        MOE_RELU2_PF,
        crate::PREFILL_UTIL
    )
);

tessera_lower::knob_table! {
    kernel "picked_trellis_relu2_prefill" as PrefillRelu2Tune;
    dual_ob, knob 0..=1, unset;
    mx8_dual_ob = 1, knob 0..=1;
    bm, knob 64..=128, unset;
    bm128_rows_per_expert = 32, knob 1..=4096;
    down_swizzle = 0, knob 0..=64;
    pre_cs = 0, knob 0..=1;
    skip_zero, knob 0..=1, unset;
    dn_split_half, knob 0..=1, unset;
    prep_min_blocks, knob 1..=8, unset;
    group_min_blocks, knob 1..=8, unset;
    up8_k2_min_blocks, knob 1..=4, unset;
    up_min_blocks, knob 1..=2, unset;
    dn_min_blocks, knob 1..=2, unset;
    a8 = 0, knob 0..=1;
    mx8_f16 = 0, knob 0..=1;
    bm128_rows_per_expert = 64, chip "sm_121";
    mx8_dual_ob = 0, chip "sm_121";
}

fn relu2_mx8_ok(k2: u32, book: u32, mx8_f16: bool) -> bool {
    !is_k2_form(k2, book)
        || (mx8_f16
            && ((book == 3 && matches!(k2, 3 | 4 | 5 | 6 | 8))
                || (book == 5 && matches!(k2, 4 | 6 | 8))))
}

fn pf_mx8_k2_smem(k2: u32, bm128: bool, is_up: bool, dual_ob: bool) -> usize {
    let k = if k2 <= 8 && !dual_ob { 0 } else { k2 as usize };
    let k_bytes = if bm128 {
        (2 * 16 * MX8_TILE_WORDS + 256 * k) * 4
    } else if k == 0 {
        (2 * 8 * MX8_TILE_WORDS) * 4
    } else {
        (3 * 8 * MX8_TILE_WORDS + 2 * 256 * k) * 4
    };
    let ep = match (bm128, is_up) {
        (true, true) => PF16_UP_SMEM[0],
        (false, true) => PF_UP_SMEM[0],
        _ => 0,
    };
    k_bytes.max(ep)
}

fn pf_needs(mx8: bool, bytes: usize) -> Needs {
    Needs {
        mxfp8_tile: mx8,
        ..dtr_needs(bytes)
    }
}

fn pf_pre_len(d: PfDims, mx8: bool, a8: bool) -> usize {
    let words = match (mx8, a8) {
        (true, _) => (d.bm / 8) * MX8_TILE_WORDS,
        (_, true) => tessera_cuda_trellis_a8::slot_words(d.bm),
        _ => (d.bm / 8) * 512,
    };
    max_tiles(d.rows, d.count, d.bm) * (d.k / BLOCK) * words
}

fn pf_prep_smem(mx8: bool) -> usize {
    if mx8 { PF_PREP_SMEM } else { 4 * 512 * 4 + 512 }
}

fn resolve_signs_in(
    tree: &Tree,
    x_t: T,
    hidden: usize,
    fallback_bf16: bool,
) -> (T, bool, Option<(T, bool)>) {
    let node = tree.node(x_t);
    if !tree.root(x_t)
        && node.term == Term::Stage(Stage::Mul)
        && let &[a, b] = node.args.as_slice()
    {
        let elems = tree.elements(x_t);
        for (src, vec) in [(a, b), (b, a)] {
            let (vn, sn) = (tree.node(vec), tree.node(src));
            let ok = tree.leaf(vec)
                && vn.shape == [hidden]
                && tree.elements(src) == elems
                && matches!(vn.form.name(), "f32" | "bf16")
                && matches!(sn.form.name(), "f32" | "bf16");
            if ok {
                let (sbf, vbf) = (sn.form.name() == "bf16", vn.form.name() == "bf16");
                return (src, sbf, Some((vec, vbf)));
            }
        }
    }
    (x_t, fallback_bf16, None)
}

/// Matched 2-projection ReLU^2 rotated trellis MoE chain.
pub(crate) struct Relu2Chain {
    pub x_rows: usize,
    pub total_rows: usize,
    pub down: Coded,
    pub down_reads: Vec<T>,
    pub dk2: u32,
    pub dbook: u32,
    pub up: Coded,
    pub up_reads: Vec<T>,
    pub uk2: u32,
    pub ubook: u32,
    pub x_in: T,
    pub x_bf16: bool,
    pub signs_in: Option<(T, bool)>,
    pub act_flags: u32,
    pub clamp_bits: u32,
    pub pre_min: usize,
}

/// Matches a rotated trellis `up -> relu^2 -> down` MoE chain.
pub(crate) fn match_relu2_chain(tree: &Tree, at: T, _prefill_only: bool) -> Option<Relu2Chain> {
    let (down, down_reads) = Coded::find_capped(tree, at, BLOCK)?;
    let (dk2, dbook) = parse_trellis(&down)?;
    let inner_t = down_reads[0];
    let inner_n = tree.node(inner_t);
    let inner_ok = down.turned
        && matches!(down.post, 0 | 1)
        && down.repeat == 1
        && !tree.root(inner_t)
        && inner_n.term == Term::Stage(Stage::Mul);
    let &[r0, r1] = inner_ok.then_some(inner_n.args.as_slice())? else {
        return None;
    };
    let r_node = tree.node(r0);
    let r_ok =
        r0 == r1 && tree.joins_square(r0) && r_node.term == Term::Stage(Stage::Act(Act::Relu));
    let &[src] = r_ok.then_some(r_node.args.as_slice())? else {
        return None;
    };
    let is_bf16 = |t| tree.node(t).form.name() == "bf16";
    let (up_t, clamp_bits, cap_flags) = if let Some((x, c)) = Coded::softcap(tree, src) {
        let (th, inv) = (tree.node(src).args[0], (1.0f32 / c).to_bits());
        let sc = tree.node(th).args[0];
        let ok = matches!(tree.node(sc).term, Term::Stage(Stage::Scale(v)) if v.to_bits() == inv);
        ok.then_some(())?;
        let f = flag(is_bf16(sc), R2_CAP_SCALE_BF16)
            | flag(is_bf16(th), R2_CAP_TANH_BF16)
            | flag(is_bf16(src), R2_RELU_BF16);
        (x, c.to_bits(), f)
    } else {
        (src, 0, 0)
    };
    let (up, up_reads) = (!tree.root(up_t)).then(|| Coded::find_capped(tree, up_t, BLOCK))??;
    let (uk2, ubook) = parse_trellis(&up)?;
    let up_ok = up.turned
        && up.post == 0
        && up.repeat > 0
        && down.rows.is_multiple_of(up.repeat)
        && (up.rows, up.n, up.count, up.first, up_reads[2])
            == (down.rows, down.k, down.count, down.first, down_reads[2]);
    let (dc, uc) = (
        coded_compute(tree, at, down_reads.get(5).copied())?,
        coded_compute(tree, up_t, None)?,
    );
    let ok = up_ok && !is_q7x(ubook) && !is_q7x(dbook) && uk2 != 9 && dk2 != 9;
    (ok && dc == Compute::Bf16 && uc == Compute::Bf16).then_some(())?;
    let (x_in, x_bf16, signs_in) = resolve_signs_in(tree, up_reads[0], up.k, up.x_bf16);
    let (pre_min, total_rows) = (prefill_min_rows(tree, down.rows, down.count), down.rows);
    let act_flags = cap_flags
        | flag(up.y_bf16, R2_UP_Y_BF16)
        | flag(is_bf16(r0) && (!up.y_bf16 || clamp_bits != 0), R2_RELU_BF16)
        | flag(down.x_bf16, R2_INNER_BF16);
    Some(Relu2Chain {
        x_rows: total_rows / up.repeat,
        total_rows,
        down,
        down_reads,
        dk2,
        dbook,
        up,
        up_reads,
        uk2,
        ubook,
        x_in,
        x_bf16,
        signs_in,
        act_flags,
        clamp_bits,
        pre_min,
    })
}

fn a8_def(a8: bool) -> Option<(&'static str, usize)> {
    a8.then_some(("R2_PF_A8", 1))
}

fn pf_source(
    entry: &'static str,
    kind: usize,
    force_fp16: bool,
    k2_spec: Option<(u32, u32)>,
    down_swizzle: u32,
    pre_cs: bool,
    extra: impl IntoIterator<Item = (&'static str, usize)>,
) -> Source {
    let mut defs = vec![("R2_PF_KIND", kind)];
    defs.extend(force_fp16.then_some(("R2_PF_FORCE_FP16", 1)));
    if let Some((book, k2)) = k2_spec {
        defs.extend((book != 0).then_some(("R2_PF_K2_BOOK", book as usize)));
        defs.extend((k2 != 0).then_some(("R2_PF_K2_BITS", k2 as usize)));
    }
    defs.extend((down_swizzle > 0).then_some(("R2_PF_DN_SWIZZLE", down_swizzle as usize)));
    defs.extend(pre_cs.then_some(("R2_PF_PRE_CS", 1)));
    defs.extend(extra);
    moe_relu2_pf_source_with(entry, defs)
}

fn pf_f16_smem(book: u32, k2: u32, extra: usize, a8: bool) -> usize {
    let fast = book != 0 && k2 != 0;
    let ww = if fast { 256 * k2 as usize } else { 2048 };
    let ws = 1 + usize::from(fast && ww <= 2048);
    let slot = [8 * 512, tessera_cuda_trellis_a8::slot_words(64)][usize::from(a8)];
    (2 * slot + ws * ww) * 4 + extra
}

#[derive(Clone, Copy, Debug, Hash)]
struct PfDims {
    rows: usize,
    k: usize,
    n: usize,
    count: usize,
    whole: usize,
    first: usize,
    bm: usize,
}

fn est_rows(d: PfDims) -> usize {
    if d.whole > d.count {
        (d.rows * d.count).div_ceil(d.whole)
    } else {
        d.rows
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_pf_group",
    order = Order::PerConfig,
    source = moe_relu2_group_source_with("r2_pf_group", self.min_blocks.map(|v| ("R2_PF_GROUP_BLK", v as usize))),
    launches = pf_group_launches,
    load = pf_group_load,
    load_key = load_key((self.d.rows, self.d.count, self.d.first, self.d.bm, self.min_blocks)),
    needs = needs(Backend::Cuda, GROUP_SMEM, THREADS),
    accepts = pf_group_accepts,
    emits = pf_group_emits,
    sizes = [self.d.rows, self.d.count, self.d.bm],
    work = self.d.rows + self.d.count,
    shared,
    unproven,
    pdl,
)]
struct Relu2PfGroup {
    d: PfDims,
    min_blocks: Option<u32>,
}

fn pf_group_load(g: &Relu2PfGroup, _: usize) -> Option<Load> {
    let d = g.d;
    Some(Load {
        threads: THREADS,
        group: THREADS,
        trips: d.rows.div_ceil(THREADS) as f64,
        reads: vec![(d.rows * 4) as f64],
        written: (meta_len(d.rows, d.count, d.bm) * 4) as f64,
        flight: 64.0,
        ..Load::default()
    })
}

fn pf_group_accepts(_: &Relu2PfGroup, input: usize, form: &dyn Stored) -> bool {
    matches!((input, form.name()), (0, "u32"))
}

fn pf_group_emits(_: &Relu2PfGroup, form: &dyn Stored) -> bool {
    matches!(form.name(), "u32")
}

fn pf_group_launches(g: &Relu2PfGroup, step: &Step) -> Vec<Launch> {
    let d = g.d;
    let counts = [d.rows, d.count, d.first, d.bm];
    vec![Launch::plain(step, &counts, Shape::grid((1, 1), THREADS))]
}

/// Rotates routed prefill inputs into MXFP8 or FP16 slots.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_pf_prep",
    shared,
    unproven,
    pdl,
    order = Order::PerConfig,
    needs = pf_needs(self.mx8, pf_prep_smem(self.mx8)),
    accepts = pf_prep_accepts,
    emits = f32_only,
    sizes = [self.d.rows, self.d.k, self.d.bm],
    work = self.d.rows * self.d.k,
    source = pf_source(
        match (self.mx8, self.a8) {
            (true, _) => "r2_pf_prep",
            (_, true) => "r2_pf_prep_a8",
            _ => "r2_pf_prep_f16",
        },
        1,
        !self.mx8,
        None,
        0,
        self.pre_cs,
        self.min_blocks.map(|v| ("R2_PF_PREP_BLK", v as usize)).into_iter().chain(a8_def(self.a8)),
    ),
    launches = pf_prep_launches,
    load = pf_prep_load,
    load_key = load_key((self.d, self.repeat, self.mx8, self.a8, self.flags, self.pre_cs, self.min_blocks)),
)]
struct Relu2PfPrep {
    d: PfDims,
    repeat: usize,
    su_first: usize,
    mx8: bool,
    a8: bool,
    flags: u32,
    pre_cs: bool,
    min_blocks: Option<u32>,
}

fn pf_prep_accepts(p: &Relu2PfPrep, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (p.flags & R2_HAS_SIGNS_IN) != 0;
    match input {
        0 => x_accepts((p.flags & R2_X_BF16) != 0, form),
        1 => form.name() == "u32",
        2 => form.name() == "f32",
        3 if has_sg => x_accepts((p.flags & R2_SIGNS_IN_BF16) != 0, form),
        _ => false,
    }
}

fn count_args(mut args: Vec<Arg>, dims: &[usize]) -> Vec<Arg> {
    args.extend(dims.iter().map(|&d| Arg::count(d)));
    args
}

fn pf_prep_launches(p: &Relu2PfPrep, step: &Step) -> Vec<Launch> {
    let sg = usize::from((p.flags & R2_HAS_SIGNS_IN) != 0) * 3;
    let base = vec![
        step.read(0),
        step.read(1),
        Arg::at(step.reads[2], p.su_first * p.d.k),
        step.read(sg),
        step.out(),
    ];
    let mut args = count_args(
        base,
        &[p.d.rows, p.d.k, p.d.count, p.repeat, p.d.first, p.d.bm],
    );
    args.push(Arg::value(&p.flags));
    let shape = Shape::grid(
        (max_tiles(p.d.rows, p.d.count, p.d.bm), p.d.k / BLOCK),
        THREADS,
    );
    vec![Launch { args, shape }]
}

fn pf_prep_load(p: &Relu2PfPrep, _: usize) -> Option<Load> {
    let tiles = max_tiles(est_rows(p.d), p.d.count, p.d.bm);
    let elem = |flag: u32| if (p.flags & flag) != 0 { 2 } else { 4 };
    let mut reads = vec![
        (elem(R2_X_BF16) * (p.d.rows / p.repeat) * p.d.k) as f64,
        (4 * meta_len(p.d.rows, p.d.count, p.d.bm)) as f64,
        (4 * tiles.min(p.d.count) * p.d.k) as f64,
    ];
    if (p.flags & R2_HAS_SIGNS_IN) != 0 {
        reads.push((elem(R2_SIGNS_IN_BF16) * p.d.k) as f64);
    }
    Some(Load {
        reads,
        written: (if p.mx8 { 1 } else { 2 } * p.d.rows * p.d.k) as f64,
        threads: (p.d.k / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: 1.0,
        flight: 512.0,
        group_bytes: pf_prep_smem(p.mx8) as f64,
        ..Load::default()
    })
}

macro_rules! pf_names {
    ($id:ident, $p:literal) => {
        const $id: [&str; 6] = [
            concat!($p, "_k2_mul1"),
            concat!($p, "_k3_mul1"),
            concat!($p, "_k4_mul1"),
            concat!($p, "_k3_pmcgx"),
            concat!($p, "_k4_pmcgx"),
            concat!($p, "_gen"),
        ];
    };
}
pf_names!(UP8_NAMES, "r2_pf_up");
pf_names!(UP16_NAMES, "r2_pf16_up");
pf_names!(DN1_NAMES, "r2_pf_dn1");
pf_names!(DN2_NAMES, "r2_pf_dn2");
pf_names!(DN16_NAMES, "r2_pf16_dn1");

fn pf_variant(
    book: u32,
    k2: u32,
    names: [&'static str; 6],
    s: [usize; 3],
    gen_extra: usize,
    k3_reg: bool,
) -> (&'static str, usize) {
    let (i, si, extra) = match (book, k2) {
        (1, 4) => (0, 0, 0),
        (1, 6) => (1, if k3_reg { 0 } else { 1 }, 0),
        (1, 8) => (2, 2, 0),
        (2, 6) => (3, 1, 0),
        (2, 8) => (4, 2, 0),
        _ => (5, 2, gen_extra),
    };
    (names[i], s[si] + extra)
}

fn pf_up_entry(k: &Relu2PfUp) -> (&'static str, usize) {
    if !k.mx8 {
        let extra = usize::from(k.ubook == 0 || k.uk2 == 0) * PF_UP_GEN_EXTRA;
        let name = ["r2_pf_up_k2_f16", "r2_pf_up_k2_a8"][usize::from(k.a8)];
        return (name, pf_f16_smem(k.ubook, k.uk2, extra, k.a8));
    }
    let bm128 = k.d.bm == 128;
    if is_k2_form(k.uk2, k.ubook) {
        let name = if bm128 {
            "r2_pf16_up_k2_mx8"
        } else {
            "r2_pf_up_k2_mx8"
        };
        return (name, pf_mx8_k2_smem(k.uk2, bm128, true, false));
    }
    let (names, smems) = if bm128 {
        (UP16_NAMES, PF16_UP_SMEM)
    } else {
        (UP8_NAMES, PF_UP_SMEM)
    };
    pf_variant(k.ubook, k.uk2, names, smems, PF_UP_GEN_EXTRA, bm128)
}

fn pf_up_source(k: &Relu2PfUp) -> Source {
    let extra = k
        .min_blocks
        .map(|v| ("R2_PF_UP_BLK", v as usize))
        .into_iter()
        .chain(k.k2_min_blocks.map(|v| ("R2_PF_UP8_K2_BLK", v as usize)))
        .chain((k.clamp_bits != 0).then_some(("R2_CLAMP_BITS", k.clamp_bits as usize)))
        .chain(a8_def(k.a8));
    let k2_spec = (!k.mx8 || is_k2_form(k.uk2, k.ubook)).then_some((k.ubook, k.uk2));
    pf_source(
        pf_up_entry(k).0,
        if k.mx8 && k.d.bm == 128 { 5 } else { 2 },
        !k.mx8,
        k2_spec,
        0,
        k.pre_cs,
        extra,
    )
}

/// Fused prefill up projection, ReLU^2, and down input rotation.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_pf_up",
    unproven,
    pdl,
    order = Order::PerConfig,
    needs = pf_needs(self.mx8, pf_up_entry(self).1),
    accepts = pf_up_accepts,
    emits = f32_only,
    sizes = [self.d.rows, self.d.n, self.d.k, self.d.bm],
    work = self.d.rows * self.d.n * self.d.k,
    source = pf_up_source(self),
    launches = pf_up_launches,
    load = pf_up_load,
    load_key = load_key((self.d, self.mx8, self.a8, self.flags, self.clamp_bits, self.pre_cs, self.up_form.name(), self.min_blocks, self.k2_min_blocks)),
)]
struct Relu2PfUp {
    d: PfDims,
    up_form: &'static dyn Stored,
    sv_first: usize,
    down_su_first: usize,
    uk2: u32,
    ubook: u32,
    mx8: bool,
    a8: bool,
    flags: u32,
    clamp_bits: u32,
    pre_cs: bool,
    min_blocks: Option<u32>,
    k2_min_blocks: Option<u32>,
}

fn pf_up_accepts(k: &Relu2PfUp, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 3 | 4 => form.name() == "f32",
        1 => form.name() == "u32",
        2 => form.name() == k.up_form.name(),
        _ => false,
    }
}

fn pf_up_launches(k: &Relu2PfUp, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid(
        (k.d.n / BLOCK, max_tiles(k.d.rows, k.d.count, k.d.bm)),
        THREADS,
    );
    let mut launch = Launch::plain(step, &[k.d.rows, k.d.k, k.d.n, k.d.count, k.d.first], shape);
    launch.args[3] = Arg::at(step.reads[3], k.sv_first * k.d.n);
    launch.args[4] = Arg::at(step.reads[4], k.down_su_first * k.d.n);
    launch.args.extend([
        Arg::value(&k.uk2),
        Arg::value(&k.ubook),
        Arg::value(&k.flags),
    ]);
    vec![launch]
}

fn pf_up_load(k: &Relu2PfUp, _: usize) -> Option<Load> {
    let rows = est_rows(k.d);
    let tiles = max_tiles(rows, k.d.count, k.d.bm);
    let elem = if k.mx8 { 1 } else { 2 };
    let mut load = Load {
        reads: vec![
            (elem * rows * k.d.k) as f64,
            (4 * meta_len(k.d.rows, k.d.count, k.d.bm)) as f64,
            k.up_form.bytes(tiles * k.d.n * k.d.k) as f64,
            (4 * tiles * k.d.n) as f64,
            (4 * tiles * k.d.n) as f64,
        ],
        written: (elem * rows * k.d.n) as f64,
        threads: (k.d.n / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: (k.d.k / BLOCK) as f64,
        flight: 1024.0,
        group_bytes: pf_up_entry(k).1 as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    let active_m = rows.div_ceil(tiles).next_multiple_of(8).min(k.d.bm);
    let flops = (2 * active_m * BLOCK * BLOCK / THREADS) as f64;
    let slot = if k.mx8 {
        &mut load.trip.fp8_flops
    } else {
        &mut load.trip.bf16_flops
    };
    *slot = flops;
    Some(load)
}

fn pf_dn_entry(k: &Relu2PfDown) -> (&'static str, usize) {
    if !k.mx8 {
        let names = [
            ["r2_pf_dn1_k2_f16", "r2_pf_dn1_k2_a8"],
            ["r2_pf_dn2_k2_f16", "r2_pf_dn2_k2_a8"],
        ];
        let extra = usize::from(k.dbook == 0 || k.dk2 == 0) * PF_UP_GEN_EXTRA;
        let name = names[usize::from(k.dual_ob)][usize::from(k.a8)];
        return (name, pf_f16_smem(k.dbook, k.dk2, extra, k.a8));
    }
    let full = k.d.bm == 128 && (k.flags & R2_DN_SPLIT_HALF) == 0;
    if is_k2_form(k.dk2, k.dbook) {
        let name = match (full, k.dual_ob) {
            (true, false) => "r2_pf16_dn1_k2_mx8",
            (_, true) => "r2_pf_dn2_k2_mx8",
            _ => "r2_pf_dn1_k2_mx8",
        };
        return (name, pf_mx8_k2_smem(k.dk2, full, false, k.dual_ob));
    }
    let (names, smems) = match (full, k.dual_ob) {
        (true, false) => (DN16_NAMES, PF16_DN_SMEM),
        (_, true) => (DN2_NAMES, PF_DN_SMEM),
        _ => (DN1_NAMES, PF_DN_SMEM),
    };
    pf_variant(k.dbook, k.dk2, names, smems, 0, full && !k.dual_ob)
}

fn pf_dn_source(k: &Relu2PfDown) -> Source {
    let full = k.mx8 && k.d.bm == 128 && (k.flags & R2_DN_SPLIT_HALF) == 0;
    let kind = match (full, k.dual_ob) {
        (true, false) => 6,
        (_, true) => 4,
        _ => 3,
    };
    let extra = k
        .min_blocks
        .map(|v| ("R2_PF_DN_BLK", v as usize))
        .into_iter()
        .chain(a8_def(k.a8));
    let k2_spec = (!k.mx8 || is_k2_form(k.dk2, k.dbook)).then_some((k.dbook, k.dk2));
    pf_source(
        pf_dn_entry(k).0,
        kind,
        !k.mx8,
        k2_spec,
        k.down_swizzle,
        false,
        extra,
    )
}

/// Fused prefill down projection with direct output store.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_pf_down",
    unproven,
    pdl,
    order = Order::PerConfig,
    needs = pf_needs(self.mx8, pf_dn_entry(self).1),
    accepts = pf_dn_accepts,
    emits = x_accepts(self.flags & R2_OUT_BF16 != 0, form),
    sizes = [self.d.rows, self.d.n, self.d.k, self.d.bm],
    work = self.d.rows * self.d.n * self.d.k,
    source = pf_dn_source(self),
    launches = pf_dn_launches,
    load = pf_dn_load,
    load_key = load_key((self.d, self.mx8, self.a8, self.dual_ob, self.flags, self.down_swizzle, self.down_form.name(), self.min_blocks)),
)]
struct Relu2PfDown {
    d: PfDims,
    down_form: &'static dyn Stored,
    sv_first: usize,
    mx8: bool,
    a8: bool,
    dual_ob: bool,
    down_swizzle: u32,
    flags: u32,
    dk2: u32,
    dbook: u32,
    min_blocks: Option<u32>,
}

fn pf_dn_accepts(k: &Relu2PfDown, input: usize, form: &dyn Stored) -> bool {
    let f = form.name();
    match input {
        0 | 3 => f == "f32",
        1 => f == "u32",
        2 => f == k.down_form.name(),
        4 if (k.flags & R2_HAS_SIGNS_OUT) != 0 => {
            x_accepts((k.flags & R2_SIGNS_OUT_BF16) != 0, form)
        }
        _ => false,
    }
}

fn pf_dn_launches(k: &Relu2PfDown, step: &Step) -> Vec<Launch> {
    let sg = usize::from((k.flags & R2_HAS_SIGNS_OUT) != 0) * 4;
    let n_ob = k.d.n / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let down = max_tiles(k.d.rows, k.d.count, k.d.bm)
        * (1 + usize::from((k.flags & R2_DN_SPLIT_HALF) != 0));
    let mut base: Vec<_> = (0..4)
        .map(|i| step.read(i))
        .chain([step.read(sg), step.out()])
        .collect();
    base[3] = Arg::at(step.reads[3], k.sv_first * k.d.n);
    let mut args = count_args(base, &[k.d.rows, k.d.n, k.d.k, k.d.count, k.d.first]);
    args.extend([
        Arg::value(&k.dk2),
        Arg::value(&k.dbook),
        Arg::value(&k.flags),
    ]);
    vec![Launch {
        args,
        shape: Shape::grid((across, down), THREADS),
    }]
}

fn pf_dn_load(k: &Relu2PfDown, _: usize) -> Option<Load> {
    let rows = est_rows(k.d);
    let tiles = max_tiles(rows, k.d.count, k.d.bm);
    let split = (k.flags & R2_DN_SPLIT_HALF) != 0;
    let out_rows = if (k.flags & R2_SKIP_ZERO) != 0 {
        rows
    } else {
        k.d.rows
    };
    let grid_y = if split { tiles * 2 } else { tiles };
    let n_ob = k.d.n / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let elem = |flag: u32| if (k.flags & flag) != 0 { 2 } else { 4 };
    let mut reads = vec![
        (if k.mx8 { 1 } else { 2 } * rows * k.d.k) as f64,
        (4 * meta_len(k.d.rows, k.d.count, k.d.bm)) as f64,
        k.down_form.bytes(tiles * k.d.n * k.d.k) as f64,
        (4 * tiles * k.d.n) as f64,
    ];
    if (k.flags & R2_HAS_SIGNS_OUT) != 0 {
        reads.push((elem(R2_SIGNS_OUT_BF16) * k.d.n) as f64);
    }
    let mut load = Load {
        reads,
        written: (elem(R2_OUT_BF16) * out_rows * k.d.n) as f64,
        threads: across * grid_y * THREADS,
        group: THREADS,
        trips: (k.d.k / BLOCK) as f64,
        flight: 1024.0,
        group_bytes: pf_dn_entry(k).1 as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    let eff_bm = if split { 64 } else { k.d.bm };
    let active_m = rows.div_ceil(grid_y).next_multiple_of(8).min(eff_bm);
    let mult = if k.dual_ob { 4 } else { 2 };
    let flops = (mult * active_m * BLOCK * BLOCK / THREADS) as f64;
    let slot = if k.mx8 {
        &mut load.trip.fp8_flops
    } else {
        &mut load.trip.bf16_flops
    };
    *slot = flops;
    Some(load)
}

fn sole_reader(tree: &Tree, target: T) -> Option<T> {
    if tree.outputs.iter().any(|&(o, _)| o == target) {
        return None;
    }
    let mut found = None;
    for i in (target.0 as usize + 1)..tree.len() {
        let t = T(i as u32);
        if tree.node(t).args.contains(&target) {
            if found.is_some() {
                return None;
            }
            found = Some(t);
        }
    }
    found
}

/// Sharded `rms_gather_mix` consumer when `at` feeds only it.
fn sharded_rgm_consumer(tree: &Tree, at: T, m: &Relu2Chain) -> Option<T> {
    let (ids, first, count) = (m.down_reads[2], m.down.first, m.down.count);
    let rms_t = (m.x_rows >= m.up.repeat).then(|| sole_reader(tree, at))??;
    let rms = tree.node(rms_t);
    let rms_ok = !tree.root(rms_t)
        && matches!(rms.term, Term::Stage(Stage::Rms { .. }))
        && rms.args.first() == Some(&at);
    let mul_t = rms_ok.then(|| sole_reader(tree, rms_t))??;
    let mul = tree.node(mul_t);
    let &[a, b] = mul.args.as_slice() else {
        return None;
    };
    let gather_t = if a == rms_t { b } else { a };
    let gather = tree.node(gather_t);
    let &[table, g_ids] = gather.args.as_slice() else {
        return None;
    };
    let ok = !tree.root(mul_t)
        && mul.term == Term::Stage(Stage::Mul)
        && !tree.root(gather_t)
        && gather.term == Term::Op(Op::Select(Select::Gather))
        && g_ids == ids
        && tree.node(table).shape.first() == Some(&count)
        && tree.share(table).and_then(|s| s.first_axis0()) == Some(first)
        && whole_experts(tree, table, count) > count;
    let mix_t = ok.then(|| sole_reader(tree, mul_t))??;
    let mix = tree.node(mix_t);
    (matches!(mix.term, Term::Op(Op::Mix(_))) && mix.args.first() == Some(&mul_t)).then_some(mix_t)
}

pub(crate) fn whole_experts(tree: &Tree, table: T, count: usize) -> usize {
    tree.share(table).map_or(count, |s| {
        if s.axis == 0 {
            s.whole
        } else {
            s.outer_axis.map_or(count, |[_, _, w]| w)
        }
    })
}

/// Builds a shared tile-grouping draft for routed ReLU^2 MoE picks.
pub(crate) fn group_draft(dims: [usize; 4], ids: Read, min_blocks: Option<u32>) -> Draft {
    let [rows, count, first, bm] = dims;
    let d = PfDims {
        rows,
        k: 0,
        n: 0,
        count,
        whole: count,
        first,
        bm,
    };
    Draft::new(
        Relu2PfGroup { d, min_blocks },
        [ids],
        meta_len(rows, count, bm),
    )
}

/// Fuses prefill rotated trellis 2-projection ReLU^2 MoE stages.
fn propose_relu2_prefill(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = match_relu2_chain(tree, at, true)?;
    let target = crate::plan_target(tree, m.x_rows);
    if m.total_rows <= m.up.repeat || crate::trellis_relu2::decode_allows(tree, &m, target) {
        return None;
    }
    let tune = PrefillRelu2Tune::at(&tree.knobs, target);
    let whole = whole_experts(tree, m.down_reads[1], m.down.count);
    let a8_ok = |k2, book, k| {
        tessera_cuda_trellis_a8::mode([1, 1], &tree.chip, [k2, book], [true, true], k) != 0
    };
    let act = tree.act_dtypes.moe;
    let want_a8 = act == ActDtype::Int8 || (act == ActDtype::Auto && tune.a8() != 0);
    let a8 = want_a8 && a8_ok(m.uk2, m.ubook, m.up.k) && a8_ok(m.dk2, m.dbook, m.down.k);
    let mx8 = !a8
        && act != ActDtype::Fp16
        && sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        && relu2_mx8_ok(m.uk2, m.ubook, tune.mx8_f16() != 0)
        && relu2_mx8_ok(m.dk2, m.dbook, tune.mx8_f16() != 0);
    let bm = match (mx8, tune.bm()) {
        (true, Some(v)) if v >= 128 => 128,
        (true, None) if m.total_rows >= whole.saturating_mul(tune.bm128_rows_per_expert()) => 128,
        _ => 64,
    };
    let prep_flags = flag(m.x_bf16, R2_X_BF16)
        | m.signs_in.map_or(0, |(_, s)| {
            R2_HAS_SIGNS_IN | flag(s, R2_SIGNS_IN_BF16) | flag(m.up.x_bf16, R2_X_ROUND_BF16)
        });
    let mut prep_reads = vec![
        Read::Node(m.x_in),
        Read::Draft(0),
        Read::Node(m.up_reads[3]),
    ];
    if let Some((vec, _)) = m.signs_in {
        prep_reads.push(Read::Node(vec));
    }
    let up_flags = m.act_flags;
    let dual_ob = tune
        .dual_ob()
        .map_or(bm == 64 && (!mx8 || tune.mx8_dual_ob() != 0), |v| v != 0);
    let rgm_mix = tune
        .skip_zero()
        .is_none_or(|v| v != 0)
        .then(|| sharded_rgm_consumer(tree, at, &m))
        .flatten();
    let split_half = bm == 128 && (dual_ob || tune.dn_split_half().is_some_and(|v| v != 0));
    let mut down_flags = flag(m.down.y_bf16, R2_OUT_BF16) | flag(split_half, R2_DN_SPLIT_HALF);
    let mut down_reads = vec![
        Read::Draft(2),
        Read::Draft(0),
        Read::Node(m.down_reads[1]),
        Read::Node(m.down_reads[4]),
    ];
    if m.down.post == 1 {
        down_flags |= R2_HAS_SIGNS_OUT | flag(m.down.o_bf16, R2_SIGNS_OUT_BF16);
        down_reads.push(Read::Node(m.down_reads[5]));
    }
    let pre_cs = tune.pre_cs() != 0;
    let up_dims = PfDims {
        rows: m.total_rows,
        k: m.up.k,
        n: m.up.n,
        count: m.down.count,
        whole,
        first: m.down.first,
        bm,
    };
    let dn_dims = PfDims {
        k: m.down.k,
        n: m.down.n,
        ..up_dims
    };
    let opt = |v: Option<usize>| v.map(|x| x as u32);
    let prep = Relu2PfPrep {
        d: up_dims,
        repeat: m.up.repeat,
        su_first: m.up.su_first,
        mx8,
        a8,
        flags: prep_flags,
        pre_cs,
        min_blocks: opt(tune.prep_min_blocks()),
    };
    let k2_blk = (mx8 && bm == 64 && m.ubook == 1 && m.uk2 == 4)
        .then(|| opt(tune.up8_k2_min_blocks()))
        .flatten();
    let up = Relu2PfUp {
        d: up_dims,
        up_form: m.up.form,
        sv_first: m.up.sv_first,
        down_su_first: m.down.su_first,
        uk2: m.uk2,
        ubook: m.ubook,
        mx8,
        a8,
        flags: up_flags,
        clamp_bits: m.clamp_bits,
        pre_cs,
        min_blocks: opt(tune.up_min_blocks()),
        k2_min_blocks: k2_blk,
    };
    let down = Relu2PfDown {
        d: dn_dims,
        down_form: m.down.form,
        sv_first: m.down.sv_first,
        mx8,
        a8,
        dual_ob,
        down_swizzle: tune.down_swizzle() as u32,
        flags: down_flags,
        dk2: m.dk2,
        dbook: m.dbook,
        min_blocks: opt(tune.dn_min_blocks()),
    };
    let up_reads = [
        Read::Draft(1),
        Read::Draft(0),
        Read::Node(m.up_reads[1]),
        Read::Node(m.up_reads[4]),
        Read::Node(m.down_reads[3]),
    ];
    let grp = group_draft(
        [m.total_rows, m.down.count, m.down.first, bm],
        Read::Node(m.down_reads[2]),
        opt(tune.group_min_blocks()),
    );
    let mut dn_draft = Draft::new(down, down_reads, m.total_rows * m.down.n);
    if let Some(mix_t) = rgm_mix {
        let fast = Relu2PfDown {
            flags: down_flags | R2_SKIP_ZERO,
            ..down
        };
        dn_draft = dn_draft.when_chosen(mix_t, "rms_gather_mix", fast);
    }
    Some(vec![
        grp,
        Draft::new(prep, prep_reads, pf_pre_len(up_dims, mx8, a8)),
        Draft::new(up, up_reads, pf_pre_len(dn_dims, mx8, a8)),
        dn_draft,
    ])
}

cuda_rule!("picked_trellis_relu2_prefill", propose_relu2_prefill);
