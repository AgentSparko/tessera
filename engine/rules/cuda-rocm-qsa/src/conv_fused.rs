//! Fused CUDA/ROCm decode conv with SiLU and per-head RMS.

use tessera_device::{Backend, cuda_prefixed, cuda_rule, form_bf16, needs, rocm_rule};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Ops, Read, Shape, Source,
    Step, T, Term, Tree, load_key, plan_target,
};

/// Whether `form` is BF16 when `bf16` is set, else F32.
fn io_form(bf16: bool, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(bf16)
}

const KERNEL: &str = include_str!("conv_fused.cu");
const MAX_HIST: usize = 16;
const WARP_THREADS: usize = 32;
const CHANNELS_PER_CTA: usize = WARP_THREADS * 4;
/// GB10: from here a tiled span conv beats the walk.
const WALK_ROWS: usize = 65;
/// Rows pass to the kernel as a `u32`.
const WALK_MOST: u64 = u32::MAX as u64;

tessera_lower::knob_table! {
    kernel "conv_silu_rms_cuda" as WalkTune;
    walk_rows = WALK_ROWS, knob 2..=WALK_MOST;
    min_blocks, knob 1..=16, unset;
    tri = 1, knob 0..=1;
    fast_math = 0, knob 0..=1;
    fast_math = 1, chip "sm_121";
}

tessera_lower::knob_table! {
    kernel "conv_silu_rms_rocm" as RocmTune;
    walk_rows, knob 2..=WALK_MOST, unset;
    row_splits = 32, knob 1..=u16::MAX as u64;
    tile_rows = 16, knob 3..=WALK_MOST;
    tri_bytes, knob 0..=usize::MAX as u64, unset;
    // Split the arms when their inputs exceed L3.
    tri_bytes = 32 << 20, chip "gfx1151";
    waves_per_eu, knob 1..=16, unset;
}

fn conv_source(
    rocm: bool,
    bound: Option<usize>,
    fast_math: bool,
    entry: &'static str,
) -> Source {
    if rocm {
        Source::rocm(
            cuda_prefixed(rocm_conv_source(), bound.map(|v| ("CF_WAVES", v))),
            entry,
        )
    } else {
        let defs = bound
            .map(|mb| ("CF_MIN_BLOCKS", mb))
            .into_iter()
            .chain(fast_math.then_some(("CF_FAST_MATH", 1)));
        conv_fused_with(entry, defs)
    }
}

tessera_device::device_module!(
    conv_fused_source,
    conv_fused_with = Cuda("conv_fused.kernel", KERNEL)
);
tessera_device::device_module!(rocm_conv_source = Rocm("conv_fused.kernel", KERNEL));

fn bias_mode(form: Option<&'static dyn Stored>) -> usize {
    form.map_or(0, |f| if f.name() == "bf16" { 2 } else { 1 })
}

fn pick_entry(
    m: bool,
    keeping: Keeping,
    bf16: bool,
    rms: bool,
    io: bool,
    bias: bool,
) -> &'static str {
    const COMMIT: [[&str; 2]; 2] = [
        ["cf_row1_commit", "cf_row1_commit_io"],
        ["cf_rows_commit", "cf_rows_commit_io"],
    ];
    const FWD: [[&str; 2]; 24] = [
        ["cf_row1_silu_f32", "cf_row1_silu_f32_io"],
        ["cf_row1_silu_f32_peek", "cf_row1_silu_f32_peek_io"],
        ["cf_row1_silu_bf16", "cf_row1_silu_bf16_io"],
        ["cf_row1_silu_bf16_peek", "cf_row1_silu_bf16_peek_io"],
        ["cf_row1_rms_f32", "cf_row1_rms_f32_io"],
        ["cf_row1_rms_f32_peek", "cf_row1_rms_f32_peek_io"],
        ["cf_row1_rms_bf16", "cf_row1_rms_bf16_io"],
        ["cf_row1_rms_bf16_peek", "cf_row1_rms_bf16_peek_io"],
        ["cf_row1_bsilu_f32", "cf_row1_bsilu_f32_io"],
        ["cf_row1_bsilu_f32_peek", "cf_row1_bsilu_f32_peek_io"],
        ["cf_row1_bsilu_bf16", "cf_row1_bsilu_bf16_io"],
        ["cf_row1_bsilu_bf16_peek", "cf_row1_bsilu_bf16_peek_io"],
        ["cf_rows_silu_f32", "cf_rows_silu_f32_io"],
        ["cf_rows_silu_f32_peek", "cf_rows_silu_f32_peek_io"],
        ["cf_rows_silu_bf16", "cf_rows_silu_bf16_io"],
        ["cf_rows_silu_bf16_peek", "cf_rows_silu_bf16_peek_io"],
        ["cf_rows_rms_f32", "cf_rows_rms_f32_io"],
        ["cf_rows_rms_f32_peek", "cf_rows_rms_f32_peek_io"],
        ["cf_rows_rms_bf16", "cf_rows_rms_bf16_io"],
        ["cf_rows_rms_bf16_peek", "cf_rows_rms_bf16_peek_io"],
        ["cf_rows_bsilu_f32", "cf_rows_bsilu_f32_io"],
        ["cf_rows_bsilu_f32_peek", "cf_rows_bsilu_f32_peek_io"],
        ["cf_rows_bsilu_bf16", "cf_rows_bsilu_bf16_io"],
        ["cf_rows_bsilu_bf16_peek", "cf_rows_bsilu_bf16_peek_io"],
    ];
    if keeping == Keeping::Commits {
        return COMMIT[usize::from(m)][usize::from(io)];
    }
    let kind = if bias { 2 } else { usize::from(rms) };
    let idx = usize::from(m) * 12
        + kind * 4
        + (usize::from(bf16) << 1)
        + usize::from(keeping == Keeping::Peeks);
    FWD[idx][usize::from(io)]
}

/// Multi-row launches require four consecutive taps.
fn multi(rows: Extent) -> bool {
    rows.most() > 1
}

/// CTA rows before splitting the walk.
fn grid_down(rows: Extent, seqs: usize) -> usize {
    if multi(rows) { seqs } else { 1 }
}

/// Each slot's CTA walks its rows. Idle slots only scan.
fn walk_load(blocks: usize, rows: Extent, seqs: usize, reads: Vec<f64>, written: f64) -> Load {
    let most = rows.most().max(1);
    let (trip, flight) = if multi(rows) {
        // Row math splits over slots. Every CTA scans each row.
        let share = 1.0 / seqs.max(1) as f64;
        let scan = most.div_ceil(WARP_THREADS) as f64 * 4.0 / most as f64;
        let trip = Ops {
            float: 48.0 * share,
            int: 16.0 * share + scan,
            special: 8.0 * share,
            // One slot may hold every row, each awaiting a load.
            loads: 1.0,
            stores: share,
            fresh: 1.0,
            width: 16.0,
            ..Ops::default()
        };
        (trip, 16.0)
    } else {
        (Ops::default(), 1024.0)
    };
    Load {
        threads: blocks * grid_down(rows, seqs) * WARP_THREADS,
        group: WARP_THREADS,
        trips: most as f64,
        trip,
        reads,
        written,
        flight,
        group_bytes: 0.0,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed(match (self.rocm, self.rms_dim > 0) {
        (true, true) => "conv_silu_rms_rocm",
        (true, false) => "conv_silu_rocm",
        (false, true) => "conv_silu_rms_cuda",
        (false, false) => "conv_silu_cuda",
    }),
    sizes = [self.seqs, self.rows.most(), self.width, self.taps, self.dilation, self.rms_dim, usize::from(self.io_bf16)],
    work = self.rows.most() * self.width * self.taps,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = needs(if self.rocm { Backend::Rocm } else { Backend::Cuda }, 0, WARP_THREADS),
    accepts = fused_accepts,
    emits = fused_emits,
    source = fused_source(self),
    launches = fused_launches,
    load = fused_load,
    load_key = load_key((
        (self.keeping == Keeping::Commits, self.keeping == Keeping::Peeks),
        (self.seqs, self.splits), self.rows, self.width, self.taps,
        self.dilation, self.rms_dim, self.w_form.name(), bias_mode(self.bias_form),
        self.io_bf16, self.rocm, (self.bound, self.fast_math),
    )),
    commit = fused_commit,
    no_spare,
    pdl,
)]
struct ConvFused {
    splits: usize,
    seqs: usize,
    rows: Extent,
    width: usize,
    taps: usize,
    dilation: usize,
    rms_dim: usize,
    eps: f32,
    scale: f32,
    keeping: Keeping,
    w_form: &'static dyn Stored,
    bias_form: Option<&'static dyn Stored>,
    io_bf16: bool,
    rocm: bool,
    bound: Option<usize>,
    fast_math: bool,
}

fn fused_source(k: &ConvFused) -> Source {
    let entry = pick_entry(
        multi(k.rows),
        k.keeping,
        k.w_form.name() == "bf16",
        k.rms_dim > 0,
        k.io_bf16,
        k.bias_form.is_some(),
    );
    conv_source(
        k.rocm,
        k.bound,
        k.fast_math && k.keeping != Keeping::Commits,
        entry,
    )
}

fn fused_accepts(k: &ConvFused, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_form(k.io_bf16, form),
        1 => form.name() == k.w_form.name(),
        2 | 3 => !form.narrow(),
        4 if k.bias_form.is_some() => k.bias_form.is_some_and(|bf| form.name() == bf.name()),
        i if i == 4 + usize::from(k.bias_form.is_some()) => form.name() == "f32",
        _ => false,
    }
}

fn fused_emits(k: &ConvFused, form: &dyn Stored) -> bool {
    io_form(k.io_bf16, form)
}

fn fused_commit(k: &ConvFused) -> Option<KernelRef> {
    k.keeping.twin(|keeping| ConvFused {
        keeping,
        splits: 1,
        ..*k
    })
}

fn conv_load(
    blocks: usize,
    rows: Extent,
    [seqs, width, hist, splits]: [usize; 4],
    w_bytes: f64,
    io_bf16: bool,
    keeping: Keeping,
) -> Option<Load> {
    let row_bytes = (if io_bf16 { 2 } else { 4 } * rows.most() * width) as f64;
    let state_bytes = (4 * hist * width * rows.most().min(seqs)) as f64;
    let (reads, written) = match keeping {
        Keeping::Stores => (
            vec![row_bytes + state_bytes, w_bytes],
            row_bytes + state_bytes,
        ),
        Keeping::Peeks => (vec![row_bytes + state_bytes, w_bytes], row_bytes),
        Keeping::Commits => (vec![row_bytes + state_bytes], state_bytes),
    };
    let mut load = walk_load(blocks, rows, seqs, reads, written);
    load.threads *= splits;
    load.trips /= splits as f64;
    Some(load)
}

fn fused_load(k: &ConvFused, _: usize) -> Option<Load> {
    let b_bytes = k.bias_form.map_or(0, |f| f.bytes(k.width));
    conv_load(
        k.width.div_ceil(CHANNELS_PER_CTA),
        k.rows,
        [k.seqs, k.width, (k.taps - 1) * k.dilation, k.splits],
        (k.w_form.bytes(k.width * k.taps) + b_bytes) as f64,
        k.io_bf16,
        k.keeping,
    )
}

fn fused_launches(k: &ConvFused, step: &Step) -> Vec<Launch> {
    let (rows, state, keep) = (
        k.keeping.rows(k.rows),
        step.read(step.reads.len() - 1),
        k.keeping.keep(step),
    );
    let shape = Shape::grid(
        (
            k.width.div_ceil(CHANNELS_PER_CTA),
            grid_down(k.rows, k.seqs) * k.splits,
        ),
        WARP_THREADS,
    );
    let (r0, r2, r3) = (step.read(0), step.read(2), step.read(3));
    let mut args = if k.keeping == Keeping::Commits {
        vec![r0, r2, r3, state, keep]
    } else {
        vec![
            r0,
            step.read(1),
            r2,
            r3,
            state,
            step.out(),
            keep,
            Arg::value(&k.eps),
            Arg::value(&k.scale),
        ]
    };
    args.extend([Arg::size(rows), Arg::count(k.seqs), Arg::count(k.width)]);
    if k.keeping == Keeping::Commits {
        args.push(Arg::count((k.taps - 1) * k.dilation));
    } else {
        args.extend([
            Arg::count(k.taps),
            Arg::count(k.dilation),
            Arg::count(k.rms_dim),
        ]);
        if k.bias_form.is_some() {
            args.extend([step.read(4), Arg::count(bias_mode(k.bias_form))]);
        }
    }
    vec![Launch { args, shape }]
}

type Bias = (T, &'static dyn Stored);

struct FusedSite {
    conv: T,
    bias: Option<Bias>,
    rms_dim: usize,
    eps: f32,
    scale: f32,
    io_bf16: bool,
}

fn unwrap_conv(tree: &Tree, u: T) -> Option<(T, Option<Bias>)> {
    if matches!(tree.node(u).term, Term::Op(Op::Conv(c)) if c.state.is_some()) {
        return Some((u, None));
    }
    form_bf16(tree.node(u).form)?;
    let &[a, b] = tree.inner(u, &Term::Stage(Stage::Add))? else {
        return None;
    };
    for (conv, bias) in [(a, b), (b, a)] {
        let cn = tree.node(conv);
        if !matches!(cn.term, Term::Op(Op::Conv(c)) if c.state.is_some()) {
            continue;
        }
        let bn = tree.node(bias);
        let bf = plain(bn.form);
        if matches!(bf.name(), "f32" | "bf16")
            && bn.shape.len() == 1
            && cn.shape.last() == Some(&bn.shape[0])
        {
            return Some((conv, Some((bias, bf))));
        }
    }
    None
}

fn match_site(tree: &Tree, at: T) -> Option<FusedSite> {
    let node = tree.node(at);
    let io_bf16 = form_bf16(node.form)?;
    let silu_conv = match (&node.term, &node.args[..]) {
        (Term::Stage(Stage::Act(Act::Silu)), &[u]) => Some(u),
        (Term::Op(Op::View(View::Reshape(_))), &[u]) if io_form(io_bf16, tree.node(u).form) => {
            match tree.inner(u, &Term::Stage(Stage::Act(Act::Silu))) {
                Some(&[v]) => Some(v),
                _ => return None,
            }
        }
        _ => None,
    };
    if let Some(u) = silu_conv {
        let (conv, bias) = unwrap_conv(tree, u)?;
        return (tree.elements(at) == tree.elements(conv)).then_some(FusedSite {
            conv,
            bias,
            rms_dim: 0,
            eps: 0.0,
            scale: 1.0,
            io_bf16,
        });
    }
    let (scale, rms_t) = match (&node.term, &node.args[..]) {
        (Term::Stage(Stage::Scale(s)), &[u]) if !tree.root(u) => (*s, u),
        (Term::Stage(Stage::Rms { .. }), _) => (1.0, at),
        _ => return None,
    };
    let rms_node = tree.node(rms_t);
    let Term::Stage(Stage::Rms { eps }) = rms_node.term else {
        return None;
    };
    let rms_dim = *rms_node.shape.last()?;
    if !io_form(io_bf16, rms_node.form)
        || !eps.is_finite()
        || eps < 0.0
        || !scale.is_finite()
        || !(4..=CHANNELS_PER_CTA).contains(&rms_dim)
        || !rms_dim.is_power_of_two()
    {
        return None;
    }
    let [mut mid] = rms_node.args[..] else {
        return None;
    };
    if matches!(tree.node(mid).term, Term::Op(Op::View(View::Reshape(_)))) {
        let (&[u], false) = (&tree.node(mid).args[..], tree.root(mid)) else {
            return None;
        };
        if !io_form(io_bf16, tree.node(mid).form) {
            return None;
        }
        mid = u;
    }
    let [conv] = *tree.inner(mid, &Term::Stage(Stage::Act(Act::Silu)))? else {
        return None;
    };
    let conv_node = tree.node(conv);
    if !io_form(io_bf16, tree.node(mid).form)
        || !matches!(conv_node.term, Term::Op(Op::Conv(c)) if c.state.is_some())
        || !conv_node.shape.last()?.is_multiple_of(CHANNELS_PER_CTA)
        || tree.elements(at) != tree.elements(conv)
    {
        return None;
    }
    Some(FusedSite {
        conv,
        bias: None,
        rms_dim,
        eps,
        scale,
        io_bf16,
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed(if self.rocm { "conv_silu_tri_rocm" } else { "conv_silu_tri_cuda" }),
    sizes = [self.seqs, self.rows.most(), self.widths[0] + self.widths[1] + self.widths[2], self.taps, self.dilation, usize::from(self.io_bf16)],
    work = self.rows.most() * (self.widths[0] + self.widths[1] + self.widths[2]) * self.taps,
    guess = GUESS * 0.18,
    order = Order::PerConfig,
    needs = needs(if self.rocm { Backend::Rocm } else { Backend::Cuda }, 0, WARP_THREADS),
    accepts = tri_accepts,
    emits = tri_emits,
    emits_at = tri_emits_at,
    source = tri_source(self),
    launches = tri_launches,
    load = tri_load,
    load_key = load_key((
        (self.keeping == Keeping::Commits, self.keeping == Keeping::Peeks),
        (self.seqs, self.splits), self.rows, self.widths, self.taps, self.dilation,
        self.rms_dims, self.w_form.name(), self.bias_forms.map(bias_mode),
        self.io_bf16, self.rocm, (self.bound, self.fast_math),
    )),
    commit = tri_commit,
    no_spare,
    pdl,
)]
struct ConvTri {
    splits: usize,
    seqs: usize,
    rows: Extent,
    widths: [usize; 3],
    taps: usize,
    dilation: usize,
    rms_dims: [usize; 3],
    eps: [f32; 3],
    scales: [f32; 3],
    keeping: Keeping,
    w_form: &'static dyn Stored,
    bias_forms: [Option<&'static dyn Stored>; 3],
    io_bf16: bool,
    rocm: bool,
    bound: Option<usize>,
    fast_math: bool,
}

fn tri_commit(k: &ConvTri) -> Option<KernelRef> {
    k.keeping.twin(|keeping| ConvTri {
        keeping,
        splits: 1,
        ..*k
    })
}

fn tri_has_bias(k: &ConvTri) -> bool {
    k.bias_forms.iter().any(Option::is_some)
}

fn tri_state_base(k: &ConvTri) -> usize {
    if tri_has_bias(k) { 11 } else { 8 }
}

fn tri_source(k: &ConvTri) -> Source {
    const COMMIT: [[&str; 2]; 2] = [
        ["cf_row1_tri_commit", "cf_row1_tri_commit_io"],
        ["cf_rows_tri_commit", "cf_rows_tri_commit_io"],
    ];
    const FWD: [[&str; 2]; 16] = [
        ["cf_row1_tri_f32", "cf_row1_tri_f32_io"],
        ["cf_row1_tri_f32_peek", "cf_row1_tri_f32_peek_io"],
        ["cf_row1_tri_bf16", "cf_row1_tri_bf16_io"],
        ["cf_row1_tri_bf16_peek", "cf_row1_tri_bf16_peek_io"],
        ["cf_rows_tri_f32", "cf_rows_tri_f32_io"],
        ["cf_rows_tri_f32_peek", "cf_rows_tri_f32_peek_io"],
        ["cf_rows_tri_bf16", "cf_rows_tri_bf16_io"],
        ["cf_rows_tri_bf16_peek", "cf_rows_tri_bf16_peek_io"],
        ["cf_row1_btri_f32", "cf_row1_btri_f32_io"],
        ["cf_row1_btri_f32_peek", "cf_row1_btri_f32_peek_io"],
        ["cf_row1_btri_bf16", "cf_row1_btri_bf16_io"],
        ["cf_row1_btri_bf16_peek", "cf_row1_btri_bf16_peek_io"],
        ["cf_rows_btri_f32", "cf_rows_btri_f32_io"],
        ["cf_rows_btri_f32_peek", "cf_rows_btri_f32_peek_io"],
        ["cf_rows_btri_bf16", "cf_rows_btri_bf16_io"],
        ["cf_rows_btri_bf16_peek", "cf_rows_btri_bf16_peek_io"],
    ];
    let m = usize::from(multi(k.rows));
    let entry = if k.keeping == Keeping::Commits {
        COMMIT[m][usize::from(k.io_bf16)]
    } else {
        let idx = (usize::from(tri_has_bias(k)) << 3)
            | (m << 2)
            | (usize::from(k.w_form.name() == "bf16") << 1)
            | usize::from(k.keeping == Keeping::Peeks);
        FWD[idx][usize::from(k.io_bf16)]
    };
    conv_source(
        k.rocm,
        k.bound,
        k.fast_math && k.keeping != Keeping::Commits,
        entry,
    )
}

fn tri_accepts(k: &ConvTri, input: usize, form: &dyn Stored) -> bool {
    let st = tri_state_base(k);
    match input {
        0 | 1 => !form.narrow(),
        2 | 4 | 6 => io_form(k.io_bf16, form),
        3 | 5 | 7 => form.name() == k.w_form.name(),
        8..=10 if tri_has_bias(k) => k.bias_forms[input - 8]
            .map_or_else(|| io_form(k.io_bf16, form), |bf| form.name() == bf.name()),
        i if i >= st && i < st + 3 => form.name() == "f32",
        _ => false,
    }
}

fn tri_emits(k: &ConvTri, form: &dyn Stored) -> bool {
    io_form(k.io_bf16, form)
}

fn tri_emits_at(k: &ConvTri, output: usize, form: &dyn Stored) -> bool {
    output >= 3 || io_form(k.io_bf16, form)
}

fn tri_load(k: &ConvTri, _: usize) -> Option<Load> {
    let total_w: usize = k.widths.iter().sum();
    let b_bytes: usize = k
        .bias_forms
        .iter()
        .zip(k.widths)
        .map(|(b, w)| b.map_or(0, |f| f.bytes(w)))
        .sum();
    let blocks = k.widths.iter().map(|w| w.div_ceil(CHANNELS_PER_CTA)).sum();
    let w_bytes = (k.w_form.bytes(total_w * k.taps) + b_bytes) as f64;
    conv_load(
        blocks,
        k.rows,
        [k.seqs, total_w, (k.taps - 1) * k.dilation, k.splits],
        w_bytes,
        k.io_bf16,
        k.keeping,
    )
}

fn tri_launches(k: &ConvTri, step: &Step) -> Vec<Launch> {
    let b = k.widths.map(|w| w.div_ceil(CHANNELS_PER_CTA));
    let (st, rows) = (tri_state_base(k), k.keeping.rows(k.rows));
    let shape = Shape::grid(
        (b[0] + b[1] + b[2], grid_down(k.rows, k.seqs) * k.splits),
        WARP_THREADS,
    );
    let rd = |is: &[usize]| is.iter().map(|&i| step.read(i)).collect::<Vec<_>>();
    let [w0, w1, w2] = k.widths;
    if k.keeping == Keeping::Commits {
        let mut args = rd(&[0, 1, 2, st, 4, st + 1, 6, st + 2]);
        args.push(Arg::size(rows));
        let hist = (k.taps - 1) * k.dilation;
        args.extend([k.seqs, hist, w0, w1, w2, b[0], b[1]].map(Arg::count));
        return vec![Launch { args, shape }];
    }
    let mut args = rd(&[0, 1, 2, 3, st, 4, 5, st + 1, 6, 7, st + 2]);
    args.extend([step.out(), step.out_at(1), step.out_at(2)]);
    for i in 0..3 {
        args.extend([Arg::value(&k.eps[i]), Arg::value(&k.scales[i])]);
    }
    args.push(Arg::size(rows));
    let [r0, r1, r2] = k.rms_dims;
    args.extend(
        [
            k.seqs, k.taps, k.dilation, w0, w1, w2, r0, r1, r2, b[0], b[1],
        ]
        .map(Arg::count),
    );
    if tri_has_bias(k) {
        let bm = bias_mode(k.bias_forms[0])
            | (bias_mode(k.bias_forms[1]) << 2)
            | (bias_mode(k.bias_forms[2]) << 4);
        args.extend([step.read(8), step.read(9), step.read(10), Arg::count(bm)]);
    }
    vec![Launch { args, shape }]
}

struct ConvInfo {
    splits: usize,
    out: T,
    x: T,
    w: T,
    bias: Option<Bias>,
    slots: T,
    positions: T,
    state_idx: u32,
    seqs: usize,
    rows: Extent,
    width: usize,
    taps: usize,
    dilation: usize,
    rms_dim: usize,
    eps: f32,
    scale: f32,
    w_form: &'static dyn Stored,
    io_bf16: bool,
}

fn match_info(tree: &Tree, at: T, rocm: bool) -> Option<ConvInfo> {
    let site = match_site(tree, at)?;
    let conv = tree.node(site.conv);
    let Term::Op(Op::Conv(c)) = conv.term else {
        return None;
    };
    let state_idx = c.state?;
    let [x, w, slots, positions] = conv.args[..] else {
        return None;
    };
    if conv.shape.len() != 2
        || !io_form(site.io_bf16, conv.form)
        || !io_form(site.io_bf16, tree.node(x).form)
    {
        return None;
    }
    let rows = tree.node(x).extents[0];
    if rows.most() == 0 {
        return None;
    }
    let width = conv.shape[1];
    if !width.is_multiple_of(4) {
        return None;
    }
    let w_node = tree.node(w);
    if w_node.shape.len() != 2 || w_node.shape[0] != width {
        return None;
    }
    let w_form = plain(w_node.form);
    if !matches!(w_form.name(), "f32" | "bf16") {
        return None;
    }
    let taps = w_node.shape[1];
    let dilation = c.dilation as usize;
    let hist = taps.checked_sub(1)?.checked_mul(dilation)?;
    if hist == 0 || hist > MAX_HIST || taps > MAX_HIST {
        return None;
    }
    // The multi-row body has four taps and no dilation.
    let target = plan_target(tree, rows.most());
    let tune = RocmTune::at(&tree.knobs, target);
    let walk_rows = if rocm {
        tune.walk_rows()
    } else {
        Some(WalkTune::at(&tree.knobs, target).walk_rows())
    };
    if multi(rows)
        && (taps != 4 || dilation != 1 || walk_rows.is_some_and(|limit| rows.most() >= limit))
    {
        return None;
    }
    let seqs = *tree.fixed_kept(state_idx)?.first()?;
    let c_end = width
        .div_ceil(CHANNELS_PER_CTA)
        .checked_mul(CHANNELS_PER_CTA)?;
    for v in [
        seqs,
        width,
        taps,
        dilation,
        site.rms_dim,
        c_end,
        rows.most(),
    ] {
        u32::try_from(v).ok()?;
    }
    seqs.checked_mul(hist)?.checked_mul(width)?;
    rows.most().checked_mul(width)?;
    let splits = if rocm && seqs == 1 && site.bias.is_none() && multi(rows) {
        rows.most()
            .div_ceil(tune.tile_rows())
            .min(tune.row_splits())
            .min((rows.most() / hist).max(1))
    } else {
        1
    };
    Some(ConvInfo {
        splits,
        out: at,
        x,
        w,
        bias: site.bias,
        slots,
        positions,
        state_idx,
        seqs,
        rows,
        width,
        taps,
        dilation,
        rms_dim: site.rms_dim,
        eps: site.eps,
        scale: site.scale,
        w_form,
        io_bf16: site.io_bf16,
    })
}

fn feeds_post(tree: &Tree, t: T) -> bool {
    let reader = |u: T| {
        if tree.root(u) || tree.outputs.iter().any(|(o, _)| *o == u) {
            return None;
        }
        ((u.0 + 1)..tree.len() as u32)
            .map(T)
            .find(|&v| tree.node(v).args.contains(&u))
    };
    let Some(r1) = reader(t) else {
        return false;
    };
    match (&tree.node(t).term, &tree.node(r1).term) {
        (Term::Stage(Stage::Rms { .. }), Term::Stage(Stage::Scale(_))) => true,
        (Term::Stage(Stage::Act(Act::Silu)), Term::Stage(Stage::Rms { .. })) => true,
        (Term::Op(Op::View(View::Reshape(_))), Term::Stage(Stage::Rms { .. })) => true,
        (Term::Stage(Stage::Act(Act::Silu)), Term::Op(Op::View(View::Reshape(_)))) => reader(r1)
            .is_some_and(|r2| matches!(tree.node(r2).term, Term::Stage(Stage::Rms { .. }))),
        _ => false,
    }
}

fn find_tri(
    tree: &Tree,
    first: &ConvInfo,
    rocm: bool,
    bound: Option<usize>,
    fast_math: bool,
) -> Option<Draft> {
    if !matches!(tree.keeping(), Keeping::Stores | Keeping::Peeks) || feeds_post(tree, first.out) {
        return None;
    }
    let at = first.out;
    let floor = first
        .slots
        .0
        .max(first.positions.0)
        .max(at.0.saturating_sub(256));
    let key = |c: &ConvInfo| {
        (
            c.slots,
            c.positions,
            c.seqs,
            c.taps,
            c.dilation,
            c.w_form.name(),
            c.io_bf16,
        )
    };
    let mut sibs = Vec::with_capacity(2);
    for i in ((floor + 1)..at.0).rev() {
        let t = T(i);
        let ok = matches!(
            tree.node(t).term,
            Term::Stage(Stage::Act(Act::Silu) | Stage::Rms { .. } | Stage::Scale(_))
                | Term::Op(Op::View(View::Reshape(_)))
        );
        let Some(info) = ok.then(|| match_info(tree, t, rocm)).flatten() else {
            continue;
        };
        let dup = info.state_idx == first.state_idx
            || sibs
                .iter()
                .any(|s: &ConvInfo| s.state_idx == info.state_idx);
        let used = tree.outputs.iter().any(|(o, _)| *o == t)
            || ((t.0 + 1)..at.0).any(|u| tree.node(T(u)).args.contains(&t));
        if key(&info) != key(first) || dup || feeds_post(tree, t) || used {
            continue;
        }
        sibs.push(info);
        if sibs.len() == 2 {
            break;
        }
    }
    if sibs.len() != 2 {
        return None;
    }
    let [s1, s2] = [sibs.remove(0), sibs.remove(0)];
    let all = [first, &s1, &s2];
    let bias_forms = all.map(|s| s.bias.map(|(_, f)| f));
    if first.splits > 1 {
        let target = plan_target(tree, first.rows.most());
        if let Some(bytes) = RocmTune::at(&tree.knobs, target).tri_bytes() {
            let elem = if first.io_bf16 { 2 } else { 4 };
            let width: usize = all.iter().map(|s| s.width).sum();
            if width > bytes / elem / first.rows.most() {
                return None;
            }
        }
    }
    let kernel = ConvTri {
        splits: if bias_forms.iter().any(Option::is_some) {
            1
        } else {
            first.splits
        },
        seqs: first.seqs,
        rows: first.rows,
        widths: all.map(|s| s.width),
        taps: first.taps,
        dilation: first.dilation,
        rms_dims: all.map(|s| s.rms_dim),
        eps: all.map(|s| s.eps),
        scales: all.map(|s| s.scale),
        keeping: tree.keeping(),
        w_form: first.w_form,
        bias_forms,
        io_bf16: first.io_bf16,
        rocm,
        bound,
        fast_math,
    };
    let mut reads = vec![Read::Node(first.slots), Read::Node(first.positions)];
    reads.extend(all.iter().flat_map(|s| [Read::Node(s.x), Read::Node(s.w)]));
    if bias_forms.iter().any(Option::is_some) {
        reads.extend(
            all.iter()
                .map(|s| Read::Node(s.bias.map_or(s.x, |(b, _)| b))),
        );
    }
    reads.extend(all.iter().map(|s| Read::Kept(s.state_idx)));
    let rows = first.rows.most();
    let d = Draft::new(kernel, reads, rows * first.width);
    Some(
        d.also(s1.out, rows * s1.width)
            .also(s2.out, rows * s2.width),
    )
}

fn propose_with(tree: &Tree, at: T, rocm: bool) -> Option<Vec<Draft>> {
    let info = match_info(tree, at, rocm)?;
    let target = plan_target(tree, info.rows.most());
    let (bound, try_tri, fast_math) = if rocm {
        (RocmTune::at(&tree.knobs, target).waves_per_eu(), true, false)
    } else {
        let tune = WalkTune::at(&tree.knobs, target);
        (tune.min_blocks(), tune.tri() > 0, tune.fast_math() != 0)
    };
    if try_tri && let Some(tri) = find_tri(tree, &info, rocm, bound, fast_math) {
        return Some(vec![tri]);
    }
    let kernel = ConvFused {
        splits: info.splits,
        seqs: info.seqs,
        rows: info.rows,
        width: info.width,
        taps: info.taps,
        dilation: info.dilation,
        rms_dim: info.rms_dim,
        eps: info.eps,
        scale: info.scale,
        keeping: tree.keeping(),
        w_form: info.w_form,
        bias_form: info.bias.map(|(_, f)| f),
        io_bf16: info.io_bf16,
        rocm,
        bound,
        fast_math,
    };
    let mut reads = [info.x, info.w, info.slots, info.positions]
        .map(Read::Node)
        .to_vec();
    if let Some((b, _)) = info.bias {
        reads.push(Read::Node(b));
    }
    reads.push(Read::Kept(info.state_idx));
    Some(vec![Draft::new(
        kernel,
        reads,
        info.rows.most() * info.width,
    )])
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_with(tree, at, false)
}

fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_with(tree, at, true)
}

cuda_rule!("conv_silu_rms_cuda", propose);
rocm_rule!("conv_silu_rms_rocm", propose_rocm);
