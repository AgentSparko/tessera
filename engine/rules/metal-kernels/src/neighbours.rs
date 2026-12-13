//! 3x3 and arbitrary-tap near MMA convolutions on Metal.

use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::{F16_FORM, Load as Stored, writable};
use tessera_lower::sites::Near;
use tessera_lower::{
    Arg, Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Term, Tree,
    load_key, plan_target,
};

tessera_lower::kernel_module! {
    file = "neighbours.metal",
    base = tessera_kernels::neighbours,
    rule = "neighbours_metal",
    needs = [tile],
    name = "neighbours_metal",
    code = tessera_lower::form::metal_code,
    entries = ["nb_mma_aligned", "nb_mma_general"],
}

const LACKS: &[Backend] = Backend::Metal.others();
const BK: usize = 32;
const STRIDE: usize = 36;
const REDUCE_THREADS: usize = 256;

const BIT_BIAS: u32 = 1;
const BIT_ADD: u32 = 2;
const BIT_SILU: u32 = 4;
const BIT_ADD_AFTER: u32 = 8;

fn fmt_name(code: u32) -> &'static str {
    match code {
        1 => "bf16",
        2 => "f16",
        _ => "f32",
    }
}

fn near_io_fmt(form: &dyn Stored) -> Option<u32> {
    match form.name() {
        "f32" => Some(0),
        "bf16" => Some(1),
        "f16" => Some(2),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.w_form.name() == "f16" { "near_metal_f16" } else { "near_metal" },
    source = PORT.source(self.tune, self.entry),
    order = Order::PerConfig,
    sizes = [self.dims[0], self.dims[1], self.dims[2]],
    work = self.dims[0] * self.dims[1] * self.dims[2],
    guess = GUESS * 0.5,
    emits = form.name() == if self.splits > 1 { "f32" } else { fmt_name((self.mode >> 8) & 3) },
    accepts = near_accepts,
    needs = Needs { tile: true, ..Needs::metal(self.threads, near_smem(self)) },
    launches = near_launches,
    load = near_load,
    load_key = load_key((
        self.dims,
        self.pre_pixels,
        self.mode,
        self.bm,
        self.bn,
        self.threads,
        self.splits,
        self.w_form.name(),
        self.tune,
    )),
)]
struct MetalNear {
    /// `[m, n, k, pixels, in_pixels, cin, taps]`.
    dims: [usize; 7],
    pre_pixels: usize,
    mode: u32,
    bm: usize,
    bn: usize,
    threads: usize,
    splits: usize,
    w_form: &'static dyn Stored,
    entry: &'static str,
    tune: tessera_kernels::neighbours::Tune,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "near_metal_reduce",
    source = PORT.source(self.tune, "near_reduce_epi"),
    order = Order::PerConfig,
    sizes = [self.m, self.n, self.splits],
    work = self.m * self.n * self.splits,
    guess = GUESS,
    emits = form.name() == fmt_name((self.mode >> 8) & 3),
    accepts = reduce_accepts,
    needs = Needs::metal(REDUCE_THREADS, 0),
    launches = reduce_launches,
    load = reduce_load,
    load_key = load_key((self.m, self.n, self.splits, self.mode, self.tune)),
)]
struct MetalNearReduce {
    m: usize,
    n: usize,
    splits: usize,
    mode: u32,
    tune: tessera_kernels::neighbours::Tune,
}

fn reduce_load(k: &MetalNearReduce, _: usize) -> Option<Load> {
    let total = k.m * k.n;
    let y_b = if ((k.mode >> 8) & 3) == 0 { 4 } else { 2 };
    let b_b = if ((k.mode >> 4) & 3) == 0 { 4 } else { 2 };
    let a_b = if ((k.mode >> 10) & 3) == 0 { 4 } else { 2 };
    // Partials stay L2-resident across the split-K reduction.
    let mut reads = vec![(total * 2) as f64];
    if (k.mode & BIT_ADD) != 0 {
        reads.push((a_b * total) as f64);
    }
    if (k.mode & BIT_BIAS) != 0 {
        reads.push((b_b * k.n) as f64);
    }
    Some(Load {
        threads: total.div_ceil(4).div_ceil(REDUCE_THREADS) * REDUCE_THREADS,
        group: REDUCE_THREADS,
        trips: 1.0,
        reads,
        written: (y_b * total) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn reduce_accepts(k: &MetalNearReduce, input: usize, form: &dyn Stored) -> bool {
    let b_want = fmt_name((k.mode >> 4) & 3);
    let a_want = fmt_name((k.mode >> 10) & 3);
    match input {
        0 => form.name() == "f32",
        1 if has_other(k.mode) => {
            if (k.mode & BIT_ADD) != 0 {
                form.name() == a_want
            } else {
                form.name() == b_want
            }
        }
        2 if has_bias2(k.mode) => form.name() == b_want,
        _ => false,
    }
}

fn reduce_launches(k: &MetalNearReduce, step: &Step) -> Vec<Launch> {
    let total = k.m * k.n;
    let slot = |present, idx| step.read(if present { idx } else { 0 });
    let args = vec![
        step.read(0),
        slot(has_other(k.mode), 1),
        slot(has_bias2(k.mode), 2),
        step.out(),
        Arg::count(total),
        Arg::count(k.n),
        Arg::count(k.splits),
        Arg::value(&k.mode),
    ];
    vec![Launch {
        args,
        shape: Shape::grid(
            (total.div_ceil(4).div_ceil(REDUCE_THREADS), 1),
            REDUCE_THREADS,
        ),
    }]
}

fn near_smem(k: &MetalNear) -> usize {
    if k.w_form.name() == F16_FORM.name() {
        k.bm * (k.bn + 4) * 4
    } else {
        (k.bm + k.bn) * STRIDE * 4
    }
}

fn has_other(mode: u32) -> bool {
    (mode & (BIT_BIAS | BIT_ADD)) != 0
}

fn has_bias2(mode: u32) -> bool {
    (mode & (BIT_BIAS | BIT_ADD)) == (BIT_BIAS | BIT_ADD)
}

fn near_accepts(k: &MetalNear, input: usize, form: &dyn Stored) -> bool {
    let epi_base = 3 + usize::from(k.pre_pixels > 0);
    let x_want = fmt_name((k.mode >> 6) & 3);
    let b_want = fmt_name((k.mode >> 4) & 3);
    let a_want = fmt_name((k.mode >> 10) & 3);
    match input {
        0 => form.name() == x_want,
        1 => form.name() == k.w_form.name(),
        2 => !form.narrow(),
        3 if k.pre_pixels > 0 => form.name() == x_want,
        i if i == epi_base && has_other(k.mode) => {
            if (k.mode & BIT_ADD) != 0 {
                form.name() == a_want
            } else {
                form.name() == b_want
            }
        }
        i if i == epi_base + 1 && has_bias2(k.mode) => form.name() == b_want,
        _ => false,
    }
}

fn near_load(k: &MetalNear, _: usize) -> Option<Load> {
    let [m, n, kk, pixels, in_pixels, cin, _] = k.dims;
    let (gm, gn) = (m.div_ceil(k.bm), n.div_ceil(k.bn));
    let batch = m / pixels;
    let x_b = if ((k.mode >> 6) & 3) == 0 { 4 } else { 2 };
    let y_b = if ((k.mode >> 8) & 3) == 0 { 4 } else { 2 };
    let b_b = if ((k.mode >> 4) & 3) == 0 { 4 } else { 2 };
    let a_b = if ((k.mode >> 10) & 3) == 0 { 4 } else { 2 };
    let mut reads = vec![
        (x_b * batch * (in_pixels - k.pre_pixels) * cin) as f64,
        k.w_form.bytes(n * kk) as f64,
    ];
    if k.pre_pixels > 0 {
        reads.push((x_b * batch * k.pre_pixels * cin) as f64);
    }
    if (k.mode & BIT_ADD) != 0 {
        reads.push((a_b * m * n) as f64);
    }
    if (k.mode & BIT_BIAS) != 0 {
        reads.push((b_b * n) as f64);
    }
    let written = if k.splits > 1 {
        (2 * m * n) as f64
    } else {
        (y_b * m * n) as f64
    };
    Some(Load {
        threads: gm * gn * k.splits * k.threads,
        group: k.threads,
        trips: kk.div_ceil(BK * k.splits) as f64,
        reads,
        written,
        flight: 512.0,
        group_bytes: near_smem(k) as f64,
        ..Load::default()
    })
}

fn near_launches(k: &MetalNear, step: &Step) -> Vec<Launch> {
    let base = 3 + usize::from(k.pre_pixels > 0);
    let slot = |present, idx| step.read(if present { idx } else { 0 });
    let [m, n, kk, pixels, in_pixels, cin, taps] = k.dims;
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        slot(k.pre_pixels > 0, 3),
        slot(has_other(k.mode), base),
        slot(has_bias2(k.mode), base + 1),
        step.out(),
        Arg::count(m),
        Arg::count(n),
        Arg::count(kk),
        Arg::count(pixels),
        Arg::count(in_pixels),
        Arg::count(cin),
        Arg::count(taps),
        Arg::count(k.pre_pixels),
        Arg::value(&k.mode),
        Arg::count(k.splits),
    ];
    let tiles = m.div_ceil(k.bm) * n.div_ceil(k.bn);
    vec![Launch {
        args,
        shape: Shape::grid((tiles, k.splits), k.threads),
    }]
}

struct NearSite {
    nodes: [T; 3],
    pre: Option<(T, usize)>,
    dims: [usize; 7],
    w_form: &'static dyn Stored,
    x_fmt: u32,
}

fn match_matmul(tree: &Tree, mat: T) -> Option<NearSite> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x, w] = node.args[..] else {
        return None;
    };
    if !tree.leaf(w) || near_io_fmt(writable(node.form)).is_none() {
        return None;
    }
    let w_node = tree.node(w);
    if !matches!(w_node.form.name(), "f16" | "f32" | "bf16") {
        return None;
    }
    let [n, k] = w_node.shape[..] else {
        return None;
    };
    let x_elems = tree.elements(x);
    if n == 0 || k == 0 || !x_elems.is_multiple_of(k) {
        return None;
    }
    let m = x_elems / k;
    let near: Near = tree.site(x)?;
    let x_fmt = near_io_fmt(tree.node(near.src).form)?;
    if x_fmt == 2 && w_node.form.name() != "f16" {
        return None;
    }
    let dims = [m, n, k, near.pixels, near.in_pixels, near.cin, near.taps];
    if dims.iter().any(|&v| v == 0 || u32::try_from(v).is_err())
        || k != near.taps * near.cin
        || tree.elements(mat) != m.checked_mul(n)?
    {
        return None;
    }
    let (src, pre) = match near.peel_concat(tree) {
        Some((p, body, pp)) if u32::try_from(pp).is_ok() => (body, Some((p, pp))),
        _ => (near.src, None),
    };
    Some(NearSite {
        nodes: [src, w, near.ids],
        pre,
        dims,
        w_form: w_node.form,
        x_fmt,
    })
}

fn match_bias(tree: &Tree, at: T) -> Option<(NearSite, u32, Option<T>)> {
    if let Some(site) = match_matmul(tree, at) {
        return Some((site, 0, None));
    }
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) || near_io_fmt(writable(node.form)).is_none() {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    for (mat, bias) in [(a, b), (b, a)] {
        if mat == bias || tree.root(mat) {
            continue;
        }
        let Some(site) = match_matmul(tree, mat) else {
            continue;
        };
        let n = site.dims[1];
        let bn = tree.node(bias);
        if tree.elements(bias) == n
            && bn.shape.last().copied() == Some(n)
            && let Some(bf) = near_io_fmt(bn.form)
        {
            return Some((site, BIT_BIAS | (bf << 4), Some(bias)));
        }
    }
    None
}

fn match_silu(tree: &Tree, at: T) -> Option<(NearSite, u32, Option<T>)> {
    let node = tree.node(at);
    if node.term == Term::Stage(Stage::Act(Act::Silu)) && near_io_fmt(writable(node.form)).is_some()
    {
        let inner = *node.args.first()?;
        if !tree.root(inner)
            && let Some((site, mode, bias)) = match_bias(tree, inner)
        {
            return Some((site, mode | BIT_SILU, bias));
        }
    }
    match_bias(tree, at)
}

struct MatchedNear {
    site: NearSite,
    mode: u32,
    other: Option<T>,
    bias2: Option<T>,
}

fn match_near_site(tree: &Tree, at: T) -> Option<MatchedNear> {
    let out = tree.node(at);
    let y_fmt = near_io_fmt(writable(out.form))?;
    if out.term == Term::Stage(Stage::Add)
        && let [lhs, rhs] = out.args[..]
    {
        for (cand, extra) in [(lhs, rhs), (rhs, lhs)] {
            if cand == extra || tree.root(cand) {
                continue;
            }
            let Some((site, inner_mode, bias)) = match_silu(tree, cand) else {
                continue;
            };
            let [m, n, ..] = site.dims;
            let en = tree.node(extra);
            if tree.elements(extra) == m * n
                && en.shape == out.shape
                && let Some(af) = near_io_fmt(en.form)
            {
                let after = if (inner_mode & BIT_SILU) != 0 {
                    BIT_ADD_AFTER
                } else {
                    0
                };
                let mode =
                    inner_mode | BIT_ADD | after | (site.x_fmt << 6) | (y_fmt << 8) | (af << 10);
                return Some(MatchedNear {
                    site,
                    mode,
                    other: Some(extra),
                    bias2: bias,
                });
            }
        }
    }
    let (site, inner_mode, bias) = match_silu(tree, at)?;
    let mode = inner_mode | (site.x_fmt << 6) | (y_fmt << 8);
    Some(MatchedNear {
        site,
        mode,
        other: bias,
        bias2: None,
    })
}

fn pick_entry(w_name: &str, m: usize, n: usize, k: usize) -> (usize, usize, usize, &'static str) {
    let tiles64 = m.div_ceil(64) * n.div_ceil(32);
    match w_name {
        "f16" if m <= 24 => (32, 32, 128, "near32x32_f16"),
        "f16"
            if m >= 64
                && n >= 128
                && n.is_multiple_of(64)
                && m.div_ceil(64) * n.div_ceil(64) >= 96 =>
        {
            (64, 64, 256, "near64x64_f16")
        }
        "f16" if n >= 128 && n.is_multiple_of(64) && m.div_ceil(32) * n.div_ceil(64) >= 32 => {
            (32, 64, 128, "near32x64_f16")
        }
        "f16"
            if m <= 48
                || ((n <= 64 || (n.is_multiple_of(64) && k >= 1024))
                    && tiles64 < 32
                    && k >= 512) =>
        {
            (32, 32, 128, "near32x32_f16")
        }
        "f16" => (64, 32, 128, "near64x32_f16"),
        "f32" if m <= 48 => (32, 32, 128, "near32x32_f32"),
        "f32" => (64, 32, 128, "near64x32_f32"),
        _ if m <= 48 => (32, 32, 128, "near32x32_bf16"),
        _ => (64, 32, 128, "near64x32_bf16"),
    }
}

fn pick_splits(w_name: &str, m: usize, n: usize, k: usize, bm: usize, bn: usize) -> usize {
    if w_name != "f16" || k < 512 {
        return 1;
    }
    let tiles = m.div_ceil(bm) * n.div_ceil(bn);
    let steps = k.div_ceil(BK);
    if tiles >= 40 || steps < 16 || m.saturating_mul(n) > 524_288 {
        return 1;
    }
    let max_buf = (2_097_152 / m.saturating_mul(n).max(1)).max(1);
    64usize
        .div_ceil(tiles)
        .min(8)
        .min(steps / 4)
        .min(max_buf)
        .max(1)
}

fn propose_near(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let hit = match_near_site(tree, at)?;
    let site = hit.site;
    let [m, n, kk, pixels, in_pixels, _, taps] = site.dims;
    // Leave plain 3x3 F32/BF16 same-size vision convs to neighbours_metal.
    if taps == 9
        && in_pixels == pixels
        && (hit.mode & 15) == 0
        && site.x_fmt == 0
        && ((hit.mode >> 8) & 3) == 0
        && site.w_form.name() != "f16"
    {
        return None;
    }
    if ((hit.mode >> 8) & 3) == 2 && site.w_form.name() != "f16" {
        return None;
    }
    let (bm, bn, threads, entry) = pick_entry(site.w_form.name(), m, n, kk);
    let splits = pick_splits(site.w_form.name(), m, n, kk, bm, bn);
    let pre_pixels = site.pre.map_or(0, |(_, pp)| pp);
    let tune = PORT.tune(&tree.knobs, &plan_target(tree, m));
    if splits > 1 {
        let near_k = MetalNear {
            dims: site.dims,
            pre_pixels,
            mode: site.x_fmt << 6,
            bm,
            bn,
            threads,
            splits,
            w_form: site.w_form,
            entry,
            tune,
        };
        let base_reads = site
            .nodes
            .into_iter()
            .chain(site.pre.map(|(p, _)| p))
            .map(Read::Node);
        let red_k = MetalNearReduce {
            m,
            n,
            splits,
            mode: hit.mode,
            tune,
        };
        let red_reads = [Read::Draft(0)]
            .into_iter()
            .chain(hit.other.map(Read::Node))
            .chain(hit.bias2.map(Read::Node));
        return Some(vec![
            Draft::new(near_k, base_reads, splits * m * n),
            Draft::new(red_k, red_reads, m * n),
        ]);
    }
    let k = MetalNear {
        dims: site.dims,
        pre_pixels,
        mode: hit.mode,
        bm,
        bn,
        threads,
        splits: 1,
        w_form: site.w_form,
        entry,
        tune,
    };
    let reads = site
        .nodes
        .into_iter()
        .chain(site.pre.map(|(p, _)| p))
        .chain(hit.other)
        .chain(hit.bias2);
    Some(vec![Draft::new(k, reads, m * n)])
}

tessera_lower::rule!("near_metal", propose_near, lacks = LACKS);
