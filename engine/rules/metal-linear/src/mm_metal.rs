//! Native Metal simdgroup_matrix prefill matmul across dense and block forms.

use tessera_graph::{Act, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Backend, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Term, Tree,
    sites,
};

const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = include_str!("mm_metal.metal");
const TX_SOURCE: &str = concat!(
    "// tessera:safe_math\n// tessera:metal4\n",
    include_str!("mm_metal.metal")
);
/// Low default guess so Metal prefers native prefill matmul.
const GUESS: f64 = 1.0e-12;
const EPI_BIAS: u32 = 1;
const EPI_ADD: u32 = 2;
const EPI_GELU: u32 = 4;
const EPI_GELU_TANH: u32 = 8;
const EPI_SILU: u32 = 16;
const EPI_BIAS_BF16: u32 = 32;
const EPI_O_F16: u32 = 256;

/// `(form, bk, min_m, e16_if_block, e32, e64)`.
type Entry = (
    &'static str,
    usize,
    usize,
    Option<&'static str>,
    &'static str,
    &'static str,
);

macro_rules! mm_entries {
    ($(($f:literal, $bk:literal, $min:literal, $e16:expr)),+ $(,)?) => {
        &[$(($f, $bk, $min, $e16, concat!("mm32_", $f), concat!("mm64_", $f))),+]
    };
}

const ENTRIES: &[Entry] = mm_entries![
    ("f16", 32, 64, None),
    ("bf16", 16, 32, None),
    ("fp8", 32, 32, None),
    ("mxfp8", 32, 9, Some("mm16_mxfp8")),
    ("q8_0", 32, 9, Some("mm16_q8_0")),
    ("int4_g32", 32, 9, Some("mm16_int4_g32")),
    ("q4_0", 32, 9, Some("mm16_q4_0")),
];

fn tx_entry(form: &str, tier: usize) -> Option<&'static str> {
    macro_rules! tx {
        ($($f:literal),+) => {
            [$(($f, [concat!("mm_tx16_", $f), concat!("mm_tx32_", $f), concat!("mm_tx64_", $f)])),+]
        };
    }
    const TX: &[(&str, [&str; 3])] = &tx!("f16", "fp8", "mxfp8", "q8_0", "int4_g32", "q4_0");
    let (_, triple) = TX.iter().find(|(f, _)| *f == form)?;
    Some(triple[tier])
}

fn tail_entry(form: &str, m32: bool) -> &'static str {
    match (form, m32) {
        ("f16", true) => "mm32_f16_tail",
        ("f16", false) => "mm64_f16_tail",
        ("bf16", true) => "mm32_bf16_tail",
        ("bf16", false) => "mm64_bf16_tail",
        (_, true) => "mm32_fp8_tail",
        (_, false) => "mm64_fp8_tail",
    }
}

fn f16_io_entry(m32: bool, aligned: bool, x_f16: bool, y_f16: bool) -> &'static str {
    macro_rules! p {
        ($s:literal) => {
            [
                concat!("mm64_f16", $s, "_tail"),
                concat!("mm32_f16", $s, "_tail"),
                concat!("mm64_f16", $s),
                concat!("mm32_f16", $s),
            ]
        };
    }
    const T: [[&str; 4]; 4] = [p!(""), p!("_y16"), p!("_x16"), p!("_xy16")];
    T[(usize::from(x_f16) << 1) | usize::from(y_f16)]
        [(usize::from(aligned) << 1) | usize::from(m32)]
}

/// True on Apple9+ with native `simdgroup_bfloat8x8`.
pub(crate) fn native_bf16(arch: &str) -> bool {
    !(arch.starts_with("apple7")
        || arch.starts_with("apple8")
        || arch.starts_with("applegpu_g13")
        || arch.starts_with("applegpu_g14"))
}

fn bf16_io_entry(m32: bool, aligned: bool, x_bf16: bool, y_bf16: bool) -> &'static str {
    macro_rules! p {
        ($s:literal) => {
            [
                concat!("mm64_bf16_h16", $s, "_tail"),
                concat!("mm32_bf16_h16", $s, "_tail"),
                concat!("mm64_bf16_h16", $s),
                concat!("mm32_bf16_h16", $s),
            ]
        };
    }
    const T: [[&str; 4]; 4] = [p!(""), p!("_ybf"), p!("_xbf"), p!("_xybf")];
    T[(usize::from(x_bf16) << 1) | usize::from(y_bf16)]
        [(usize::from(aligned) << 1) | usize::from(m32)]
}

fn io_name(fmt: u8) -> &'static str {
    match fmt {
        1 => "f16",
        2 => "bf16",
        _ => "f32",
    }
}

fn io_code(name: &str) -> Option<u8> {
    match name {
        "f32" => Some(0),
        "f16" => Some(1),
        "bf16" => Some(2),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "mm_metal",
    source = mm_source(self),
    order = Order::PerConfig,
    sizes = [self.m, self.n, self.k, usize::from(self.tensor) + 1],
    work = self.m * self.n * self.k,
    guess = GUESS,
    emits = form.name() == io_name(self.y_fmt),
    accepts = mm_accepts,
    needs = mm_needs(self),
    launches = mm_launches,
    load = mm_load,
    load_key = tessera_lower::load_key((
        self.m, self.n, self.k, self.epi, self.splits, self.x_fmt, self.y_fmt, self.h16,
        self.form.name(), self.entry,
    )),
)]
struct MetalMm {
    m: usize,
    n: usize,
    k: usize,
    bm: usize,
    bn: usize,
    bk: usize,
    epi: u32,
    splits: usize,
    tensor: bool,
    x_fmt: u8,
    y_fmt: u8,
    h16: bool,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn mm_source(k: &MetalMm) -> tessera_lower::Source {
    let src = if k.tensor { TX_SOURCE } else { SOURCE };
    tessera_lower::Source::metal(src, k.entry)
}

fn mm_accepts(k: &MetalMm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == io_name(k.x_fmt),
        1 => form.name() == k.form.name(),
        2 if (k.epi & EPI_O_F16) != 0 => form.name() == "f16",
        2 if (k.epi & EPI_BIAS_BF16) != 0 => form.name() == "bf16",
        2 if (k.epi & (EPI_BIAS | EPI_ADD)) != 0 => form.name() == "f32",
        _ => false,
    }
}

fn mm_threads(k: &MetalMm) -> usize {
    if k.bm > 32 { 256 } else { 128 }
}

fn mm_smem(k: &MetalMm) -> usize {
    if k.tensor {
        let lut = 1024 * usize::from(matches!(k.form.name(), "mxfp8" | "fp8"));
        k.bn * (k.bk + 8) * 2 + lut
    } else if k.h16 {
        (k.bm + k.bn) * 40 * 2
    } else {
        (k.bm + k.bn) * (k.bk + 4) * 4
    }
}

fn mm_needs(k: &MetalMm) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: mm_smem(k),
        group_threads: mm_threads(k),
        tile: !k.tensor,
        msl_bfloat: k.tensor,
        tensor_ops: k.tensor,
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn mm_load(k: &MetalMm, _: usize) -> Option<Load> {
    let (gm, gn) = (k.m.div_ceil(k.bm), k.n.div_ceil(k.bn));
    let threads = mm_threads(k);
    let bytes = |half: bool| if half { 2 } else { 4 };
    let (x_b, y_b) = (bytes(k.x_fmt != 0), bytes(k.y_fmt != 0));
    let o_b = bytes((k.epi & (EPI_BIAS_BF16 | EPI_O_F16)) != 0);
    let mut reads = vec![
        (x_b * k.m * k.k) as f64,
        (gm.div_ceil(16) * k.form.bytes(k.n * k.k)) as f64,
    ];
    if (k.epi & EPI_BIAS) != 0 {
        reads.push((o_b * k.n) as f64);
    } else if (k.epi & EPI_ADD) != 0 {
        reads.push((o_b * k.m * k.n) as f64);
    }
    let mut load = Load {
        threads: gm * gn * k.splits * threads,
        group: threads,
        trips: k.k.div_ceil(k.bk * k.splits) as f64,
        reads,
        written: (y_b * k.splits * k.m * k.n) as f64,
        flight: if k.tensor { 512.0 } else { 64.0 },
        ..Load::default()
    };
    if matches!(k.form.name(), "mxfp8" | "fp8") {
        let flops = (2 * k.bm * k.bn * k.bk / threads) as f64;
        if k.tensor {
            // Mixed F32×BF16 matmul2d runs below native BF16×BF16 tensor rate.
            load.trip.tensor_flops = 1.44 * flops;
            load.trip.shared = (k.bn * k.bk / threads) as f64;
        } else {
            load.trip.tile_flops = flops;
            load.trip.shared = (2 * (k.bm + k.bn) * k.bk / threads) as f64;
        }
        load.trip.held = (k.bm * k.bn / threads) as f64;
        load.trip.decode = (8 * k.bn * k.bk / threads) as f64;
    }
    Some(load)
}

fn mm_launches(k: &MetalMm, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid(
        (k.m.div_ceil(k.bm) * k.n.div_ceil(k.bn), k.splits),
        mm_threads(k),
    );
    let mut args = vec![step.read(0), step.read(1), step.out()];
    args.extend([k.m, k.n, k.k].map(Arg::count));
    if k.tensor {
        args.push(Arg::count(k.splits));
    } else {
        let other = 2 * usize::from((k.epi & (EPI_BIAS | EPI_ADD)) != 0);
        args.extend([Arg::value(&k.epi), step.read(other)]);
    }
    vec![Launch { args, shape }]
}

const DEQ_THREADS: usize = 256;
const DEQ_ITERS: usize = 8;

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "mm_metal_dequant", sizes = [self.n, self.k], work = self.n * self.k,
    guess = GUESS, accepts = form.name() == self.form.name(), emits = form.name() == "f32",
    needs = Needs { msl_bfloat: true, tensor_ops: true, lacks: LACKS, ..Needs::metal(DEQ_THREADS, 1024) },
    order = Order::PerConfig, source = tessera_lower::Source::metal(TX_SOURCE, self.entry),
    launches = deq_launches, load = deq_load,
)]
struct MetalMmDequant {
    n: usize,
    k: usize,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn deq_grid(k: &MetalMmDequant) -> (usize, usize) {
    let items = (k.n * k.k) / 4;
    (items, items.div_ceil(DEQ_THREADS * DEQ_ITERS))
}

fn deq_load(k: &MetalMmDequant, _: usize) -> Option<Load> {
    let (_, groups) = deq_grid(k);
    let mut load = Load {
        threads: groups * DEQ_THREADS,
        group: DEQ_THREADS,
        trips: DEQ_ITERS as f64,
        reads: vec![k.form.bytes(k.n * k.k) as f64],
        written: (2 * k.n * k.k) as f64,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.decode = 16.0;
    Some(load)
}

fn deq_launches(k: &MetalMmDequant, step: &Step) -> Vec<Launch> {
    let (items, across) = deq_grid(k);
    let count = items / if k.form.name() == "mxfp8" { 8 } else { 1 };
    vec![Launch {
        args: vec![step.read(0), step.out(), Arg::count(count)],
        shape: Shape::grid((across, 1), DEQ_THREADS),
    }]
}

tessera_registry::knob_table! {
    kernel "mm_metal" as MmKnobs;
    tx_splits, knob 1..=32, unset;
    tx_split_max_rows = 64, knob 1..=256;
    tx_split_min_k = 2048, knob 256..=16384;
    tx_split_goal = 240, knob 1..=2048;
    tx_split_min_steps = 8, knob 1..=64;
    tx_split_max = 16, knob 1..=32;
    tx_split_max_floats = 2_097_152, knob 65_536..=33_554_432;
}

fn tx_splits(
    site: &sites::Matmul,
    bm: usize,
    bn: usize,
    bk: usize,
    threads: usize,
    cfg: MmKnobs<'_>,
) -> usize {
    let steps = (site.k / bk).max(1);
    if let Some(forced) = cfg.tx_splits() {
        return forced.min(steps).max(1);
    }
    if site.m > cfg.tx_split_max_rows() || site.k < cfg.tx_split_min_k() {
        return 1;
    }
    let tiles = site.m.div_ceil(bm) * site.n.div_ceil(bn);
    let goal = cfg.tx_split_goal() * 128 / threads;
    if tiles >= goal {
        return 1;
    }
    let max_buf = (cfg.tx_split_max_floats() / (site.m * site.n).max(1)).max(1);
    goal.div_ceil(tiles)
        .min(cfg.tx_split_max())
        .min(steps / cfg.tx_split_min_steps())
        .min(max_buf)
        .max(1)
}

fn tx_kernel(site: &sites::Matmul, bk: usize, cfg: MmKnobs<'_>) -> Option<MetalMm> {
    let wide = site.m >= 64 && site.n >= 128 && site.m.div_ceil(64) * site.n.div_ceil(128) >= 32;
    let (tier, bm, bn, threads) = match (site.m <= 16, wide) {
        (true, _) => (0, 16usize, 32, 128),
        (false, true) => (2, 64, 128, 256),
        (false, false) => (1, 32, 64, 128),
    };
    let entry = tx_entry(site.form.name(), tier)?;
    if i32::try_from(bm.saturating_mul(site.k)).is_err()
        || i32::try_from(site.m.min(bm).saturating_mul(site.n)).is_err()
    {
        return None;
    }
    let splits = tx_splits(site, bm, bn, bk, threads, cfg);
    Some(MetalMm {
        m: site.m,
        n: site.n,
        k: site.k,
        bm,
        bn,
        bk,
        epi: 0,
        splits,
        tensor: true,
        x_fmt: 0,
        y_fmt: 0,
        h16: false,
        form: site.form,
        entry,
    })
}

fn base_site(tree: &Tree, at: T, epi: u32, other: Option<T>, y_fmt: u8) -> Option<Vec<Draft>> {
    let site: sites::Matmul = tree.site(at)?;
    let x_fmt = io_code(tree.node(site.x).form.name())?;
    let mid_fmt = io_code(tree.node(at).form.name())?;
    if site.picked.is_some() || site.m < 9 || site.k == 0 || site.n == 0 {
        return None;
    }
    let &(fname, base_bk, min_m, e16, e32, e64) =
        ENTRIES.iter().find(|e| e.0 == site.form.name())?;
    let compute = tree.compute_at(at);
    let bf16_h16 = fname == "bf16" && compute == Compute::Bf16 && !native_bf16(&tree.chip);
    let f16_io = x_fmt == 1 || y_fmt == 1 || mid_fmt == 1 || (epi & EPI_O_F16) != 0;
    let bf16_io = x_fmt == 2
        || y_fmt == 2
        || mid_fmt == 2
        || (epi & (EPI_ADD | EPI_BIAS_BF16)) == (EPI_ADD | EPI_BIAS_BF16);
    if (f16_io && fname != "f16") || (bf16_io && !bf16_h16) || (f16_io && bf16_io) {
        return None;
    }
    let bk = if bf16_h16 { 32 } else { base_bk };
    let aligned = site.k.is_multiple_of(bk);
    if (fname == "bf16" && compute == Compute::Bf16 && !bf16_h16)
        || site.m < min_m
        || (e16.is_some() && !aligned)
    {
        return None;
    }
    let (bm, bn, entry) = if let Some(e16) = e16
        && site.m <= 16
    {
        (16, 32, e16)
    } else {
        let m32 = site.m <= 32;
        let e = if bf16_h16 {
            bf16_io_entry(m32, aligned, x_fmt == 2, y_fmt == 2)
        } else if fname == "f16" && (x_fmt == 1 || y_fmt == 1) {
            f16_io_entry(m32, aligned, x_fmt == 1, y_fmt == 1)
        } else {
            match (aligned, m32) {
                (true, true) => e32,
                (true, false) => e64,
                (false, _) => tail_entry(fname, m32),
            }
        };
        (if m32 { 32 } else { 64 }, 64, e)
    };
    let (m, n, k, form) = (site.m, site.n, site.k, site.form);
    let kernel = MetalMm {
        m,
        n,
        k,
        bm,
        bn,
        bk,
        epi,
        splits: 1,
        tensor: false,
        x_fmt,
        y_fmt,
        h16: bf16_h16 || x_fmt == 1 || y_fmt == 1,
        form,
        entry,
    };
    let reads: Vec<Read> = [Some(site.x), Some(site.w), other]
        .into_iter()
        .flatten()
        .map(Read::Node)
        .collect();
    let mut drafts = Vec::with_capacity(4);
    let mut choice = 0usize;
    let deq_entry = match fname {
        "mxfp8" => Some("mm_dequant_mxfp8_bf16"),
        "fp8" => Some("mm_dequant_fp8_bf16"),
        _ => None,
    };
    if epi == 0 && !f16_io && !bf16_io && compute == Compute::Bf16 && aligned {
        if let Some(entry) = deq_entry
            && u32::try_from(n.saturating_mul(k) / 4).is_ok()
            && let Some(tmm) =
                crate::tensor_mm_metal::draft_raw(m, n, k, Read::Draft(0), Read::Draft(1))
        {
            let deq = MetalMmDequant { n, k, form, entry };
            drafts
                .push(crate::tensor_mm_metal::cast_draft(m, k, Read::Node(site.x)).choice(choice));
            drafts.push(Draft::new(deq, [site.w], (n * k) / 2).choice(choice));
            drafts.push(tmm.choice(choice));
            choice += 1;
        }
        if m >= 9
            && let Some(tx_k) = tx_kernel(
                &site,
                bk,
                MmKnobs::at(&tree.knobs, tessera_lower::plan_target(tree, m)),
            )
        {
            let splits = tx_k.splits;
            drafts.push(Draft::new(tx_k, reads.clone(), splits * m * n).choice(choice));
            if splits > 1 {
                drafts.push(
                    crate::block_metal::reduce_draft(m, n, splits, Read::Draft(0)).choice(choice),
                );
            }
            choice += 1;
        }
    }
    drafts.push(Draft::new(kernel, reads, m * n).choice(choice));
    Some(drafts)
}

fn match_add(tree: &Tree, add: T, act: u32, y_fmt: u8) -> Option<Vec<Draft>> {
    let node = tree.node(add);
    if node.term != Term::Stage(Stage::Add) || io_code(node.form.name()).is_none() {
        return None;
    }
    let (&a, &b) = (node.args.first()?, node.args.get(1)?);
    let n = *node.shape.last()?;
    for (mm, other) in [(a, b), (b, a)] {
        if mm == other || tree.root(mm) || tree.node(mm).shape != node.shape {
            continue;
        }
        let o = tree.node(other);
        let bias = tree.elements(other) == n && o.shape.last() == Some(&n);
        let bits = match (o.form.name(), o.shape == node.shape, bias) {
            ("f32", true, _) => EPI_ADD,
            ("f16", true, _) => EPI_ADD | EPI_O_F16,
            ("bf16", true, _) => EPI_ADD | EPI_BIAS_BF16,
            ("f32", false, true) => EPI_BIAS,
            ("bf16", false, true) => EPI_BIAS | EPI_BIAS_BF16,
            ("f16", false, true) => EPI_BIAS | EPI_O_F16,
            _ => continue,
        };
        if let Some(d) = base_site(tree, mm, act | bits, Some(other), y_fmt) {
            return Some(d);
        }
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let y_fmt = io_code(node.form.name())?;
    if let Some(d) = base_site(tree, at, 0, None, y_fmt) {
        return Some(d);
    }
    let act = match node.term {
        Term::Stage(Stage::Add) => return match_add(tree, at, 0, y_fmt),
        Term::Stage(Stage::Act(Act::Gelu)) => EPI_GELU,
        Term::Stage(Stage::Act(Act::GeluTanh)) => EPI_GELU_TANH,
        Term::Stage(Stage::Act(Act::Silu)) => EPI_SILU,
        _ => return None,
    };
    let inner = *node.args.first()?;
    (!tree.root(inner)).then(|| {
        match_add(tree, inner, act, y_fmt).or_else(|| base_site(tree, inner, act, None, y_fmt))
    })?
}

tessera_lower::rule!("mm_metal", propose, lacks = LACKS);
