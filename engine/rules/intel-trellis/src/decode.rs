//! Dense EXLR8 trellis decode.

use tessera_graph::Order;
use tessera_linear::Dense;
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Backend, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree, load_key,
};

use crate::{
    BLOCK, INTEL_LACKS, MAX_ROWS, THREADS, dense_meta_multi, dense_meta_multi_red, dense_meta_red,
    dense_meta_stripes, parse_book, rows_for,
};

tessera_lower::knob_table! {
    kernel "intel_trellis_mma" as DenseTune;
    max_rows = 16, knob 1..=16;
    k_stripes = 8, knob 1..=64;
    k_stripes_small = 8, knob 1..=64;
    k_stripe_min_k = 1024, knob 128..=65536;
    min_wgs = 32, knob 1..=256;
    tile_read = 0, knob 0..=1;
    multi_stripes = 0, knob 0..=1;
    multi_stripes = 1, chip "0xe223";
}

/// Kill switch that forces the multi-row path off.
const MULTI_STRIPES_KILL: &str = "TESSERA_DISABLE_TRELLIS_MULTI_STRIPES";

#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for the multi-row dense stripes"
)]
fn multi_stripes_on(tune: &DenseTune) -> bool {
    tune.multi_stripes() != 0
        && std::env::var_os(MULTI_STRIPES_KILL).as_deref() != Some(std::ffi::OsStr::new("1"))
}

/// Flags read by the dense kernel.
pub(crate) fn dense_flags(x_bf16: bool, y_bf16: bool, turned: bool) -> u32 {
    u32::from(x_bf16) | (u32::from(y_bf16) << 1) | (u32::from(turned) << 2)
}

/// K-stripes for `k`, floored so narrow N fills cores.
pub(crate) fn stripe_count(tune: &DenseTune, k: usize, n: usize, rows: usize) -> usize {
    if rows > 1 {
        return 1;
    }
    let blocks = (k >> 7).max(1);
    let want = if k >= tune.k_stripe_min_k() {
        tune.k_stripes()
    } else {
        tune.k_stripes_small()
    };
    let tiles = (n / BLOCK).max(1);
    // Narrow N takes K stripes to fill the cores.
    want.max(tune.min_wgs().div_ceil(tiles)).clamp(1, blocks)
}

/// One block read per tile where the form allows it.
pub(crate) fn tile_read(tune: &DenseTune, k2: u32) -> usize {
    usize::from(tune.tile_read() != 0 && matches!(k2, 4 | 8))
}

/// Dense trellis matmul for few rows, one column per work-item.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = 1.0e-12,
    // One column per work-item, K-split across stripes.
    name = dense_entry(self),
    order = Order::PerConfig,
    needs = dense_needs(self),
    accepts = dense_accepts,
    emits = dense_emits,
    source = dense_source(self),
    launches = dense_launches,
    shape = dense_shape(self),
    load = dense_load,
    load_key = load_key((self.m, self.n, self.k, self.k2, self.book, self.rows, self.stripes, self.tile_read, self.turned, self.x_bf16, self.y_bf16)),
)]
struct IntelDense {
    x: T,
    w: T,
    turn: Option<[T; 2]>,
    m: usize,
    n: usize,
    k: usize,
    k2: u32,
    book: u32,
    rows: usize,
    stripes: usize,
    tile_read: usize,
    turned: bool,
    x_bf16: bool,
    y_bf16: bool,
    form: &'static dyn Stored,
}

fn dense_entry(k: &IntelDense) -> &'static str {
    dense_meta_stripes(k.k2, k.book, k.rows, k.stripes, k.tile_read).1
}

fn dense_source(k: &IntelDense) -> Source {
    let (text, entry) = dense_meta_stripes(k.k2, k.book, k.rows, k.stripes, k.tile_read);
    Source::only(Backend::Intel, text, entry)
}

fn dense_needs(k: &IntelDense) -> Needs {
    let parts = k.rows + 1 + usize::from(k.stripes > 1);
    Needs {
        group_bytes: parts * k.stripes * BLOCK * 4,
        group_threads: THREADS * k.stripes,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

fn dense_shape(k: &IntelDense) -> Shape {
    Shape::grid((k.n / BLOCK, 1), THREADS * k.stripes)
}

fn dense_accepts(k: &IntelDense, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.x_bf16, form),
        1 => form.name() == k.form.name(),
        2 | 3 => form.name() == "f32",
        _ => false,
    }
}

fn dense_emits(k: &IntelDense, form: &dyn Stored) -> bool {
    form.name() == if k.y_bf16 { "bf16" } else { "f32" }
}

/// Builds a launch from inputs, extras, output, sizes, flags.
fn dense_launch(step: &Step, extra: &[Arg], sizes: &[usize], flags: u32, shape: Shape) -> Launch {
    let mut args = vec![step.read(0), step.read(1)];
    args.extend_from_slice(extra);
    args.push(step.out());
    args.extend(sizes.iter().map(|&s| Arg::count(s)));
    args.push(Arg::value(&flags));
    Launch { args, shape }
}

fn dense_launches(k: &IntelDense, step: &Step) -> Vec<Launch> {
    let turn = |i: usize| if k.turned { step.read(i) } else { step.read(0) };
    let f = dense_flags(k.x_bf16, k.y_bf16, k.turned);
    vec![dense_launch(
        step,
        &[turn(2), turn(3)],
        &[k.m, k.n, k.k],
        f,
        dense_shape(k),
    )]
}

fn dense_load(k: &IntelDense, _: usize) -> Option<Load> {
    let mut reads = vec![
        k.form.bytes(k.m * k.n * k.k) as f64,
        ((if k.x_bf16 { 2 } else { 4 }) * k.m * k.k) as f64,
    ];
    if k.turned {
        reads.push((4 * k.k) as f64);
        reads.push((4 * k.n) as f64);
    }
    let group = THREADS * k.stripes;
    Some(Load {
        threads: (k.n / BLOCK) * group,
        group,
        trips: ((k.k / BLOCK) / k.stripes) as f64,
        reads,
        written: ((if k.y_bf16 { 2 } else { 4 }) * k.m * k.n) as f64,
        flight: 1024.0,
        group_bytes: (k.rows + 1 + usize::from(k.stripes > 1)) as f64
            * k.stripes as f64
            * BLOCK as f64
            * 4.0,
        ..Load::default()
    })
}

/// Dense trellis decode, K split across `grid.y` stripes.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    sizes = [self.n, self.k],
    work = self.n * self.k,
    guess = 1.0e-12,
    name = split_entry(self),
    order = Order::PerConfig,
    needs = split_needs(self),
    accepts = split_accepts,
    emits = split_emits,
    source = split_source(self),
    launches = split_launches,
    shape = split_shape(self),
    load = split_load,
    load_key = load_key((self.n, self.k, self.k2, self.book, self.stripes, self.tile_read, self.turned, self.x_bf16)),
)]
struct IntelSplit {
    m: usize,
    n: usize,
    k: usize,
    k2: u32,
    book: u32,
    stripes: usize,
    tile_read: usize,
    turned: bool,
    x_bf16: bool,
    form: &'static dyn Stored,
}

fn split_entry(k: &IntelSplit) -> &'static str {
    dense_meta_stripes(k.k2, k.book, 1, k.stripes, k.tile_read).1
}

fn split_source(k: &IntelSplit) -> Source {
    let (text, entry) = dense_meta_stripes(k.k2, k.book, 1, k.stripes, k.tile_read);
    Source::only(Backend::Intel, text, entry)
}

fn split_needs(_: &IntelSplit) -> Needs {
    Needs {
        // One 128-column block of sub-group partials, `red[8][128]`.
        group_bytes: 8 * BLOCK * 4,
        group_threads: THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

fn split_shape(k: &IntelSplit) -> Shape {
    Shape::grid((k.n / BLOCK, k.stripes), THREADS)
}

fn split_accepts(k: &IntelSplit, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.x_bf16, form),
        1 => form.name() == k.form.name(),
        2 => form.name() == "f32",
        _ => false,
    }
}

fn split_emits(_: &IntelSplit, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn split_launches(k: &IntelSplit, step: &Step) -> Vec<Launch> {
    let su = if k.turned { step.read(2) } else { step.read(0) };
    let f = dense_flags(k.x_bf16, false, k.turned);
    vec![dense_launch(
        step,
        &[su],
        &[k.m, k.n, k.k],
        f,
        split_shape(k),
    )]
}

fn split_load(k: &IntelSplit, _: usize) -> Option<Load> {
    let mut reads = vec![
        k.form.bytes(k.n * k.k) as f64,
        ((if k.x_bf16 { 2 } else { 4 }) * k.k) as f64,
    ];
    if k.turned {
        reads.push((4 * k.k) as f64);
    }
    Some(Load {
        threads: (k.n / BLOCK) * k.stripes * THREADS,
        group: THREADS,
        trips: (k.k / BLOCK) as f64,
        reads,
        written: (4 * k.stripes * k.n) as f64,
        flight: 1024.0,
        group_bytes: (8 * BLOCK * 4) as f64,
        ..Load::default()
    })
}

/// Sums split-K parts and applies the output rotation.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    sizes = [self.n],
    work = self.n,
    guess = 1.0e-13,
    name = red_entry(self),
    order = Order::PerConfig,
    needs = red_needs(self),
    accepts = red_accepts,
    emits = red_emits,
    source = red_source(self),
    launches = red_launches,
    shape = red_shape(self),
    load = red_load,
    load_key = load_key((self.n, self.k2, self.book, self.stripes, self.tile_read, self.turned, self.y_bf16)),
)]
struct IntelRed {
    n: usize,
    k2: u32,
    book: u32,
    stripes: usize,
    tile_read: usize,
    turned: bool,
    y_bf16: bool,
}

fn red_entry(k: &IntelRed) -> &'static str {
    dense_meta_red(k.k2, k.book, 1, k.stripes, k.tile_read).1
}

fn red_source(k: &IntelRed) -> Source {
    let (text, entry) = dense_meta_red(k.k2, k.book, 1, k.stripes, k.tile_read);
    Source::only(Backend::Intel, text, entry)
}

fn red_needs(_: &IntelRed) -> Needs {
    Needs {
        // Each sub-group owns a 128-column block, so no shared memory.
        group_bytes: 0,
        group_threads: THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

/// Column blocks one reduce group covers, one per sub-group.
fn red_blocks(n: usize) -> usize {
    (n / BLOCK).div_ceil(THREADS / 16)
}

fn red_shape(k: &IntelRed) -> Shape {
    Shape::grid((red_blocks(k.n), 1), THREADS)
}

fn red_accepts(_: &IntelRed, input: usize, form: &dyn Stored) -> bool {
    matches!(input, 0 | 1) && form.name() == "f32"
}

fn red_emits(k: &IntelRed, form: &dyn Stored) -> bool {
    form.name() == if k.y_bf16 { "bf16" } else { "f32" }
}

fn red_launches(k: &IntelRed, step: &Step) -> Vec<Launch> {
    let sv = if k.turned { step.read(1) } else { step.read(0) };
    vec![Launch {
        args: vec![
            step.read(0),
            sv,
            step.out(),
            Arg::count(k.n),
            Arg::value(&dense_flags(false, k.y_bf16, k.turned)),
        ],
        shape: red_shape(k),
    }]
}

fn red_load(k: &IntelRed, _: usize) -> Option<Load> {
    Some(Load {
        threads: red_blocks(k.n) * THREADS,
        flight: 1024.0,
        group_bytes: 0.0,
        ..red_cost(k.stripes, k.n, k.turned, k.y_bf16)
    })
}

/// Load of a stripe reduce over `outs` outputs.
pub(crate) fn red_cost(stripes: usize, outs: usize, turned: bool, y_bf16: bool) -> Load {
    let mut reads = vec![(4 * stripes * outs) as f64];
    if turned {
        reads.push((4 * outs) as f64);
    }
    Load {
        group: THREADS,
        trips: stripes as f64,
        reads,
        written: ((if y_bf16 { 2 } else { 4 }) * outs) as f64,
        ..Load::default()
    }
}

/// Dense trellis decode for 2..=16 rows, unstriped.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    work = self.m * self.n * self.k,
    sizes = [self.m, self.n, self.k],
    guess = 1.0e-12,
    name = multi_dense_entry(self),
    order = Order::PerConfig,
    accepts = multi_dense_accepts,
    needs = multi_dense_needs(self),
    emits = multi_dense_emits,
    source = multi_dense_source(self),
    launches = multi_dense_launches,
    shape = multi_dense_shape(self),
    load = multi_dense_load,
    load_key = load_key((self.m, self.n, self.k, self.k2, self.book, self.rows, self.tile_read, self.turned, self.x_bf16, self.y_bf16)),
)]
struct IntelMultiDense {
    x: T,
    w: T,
    turn: Option<[T; 2]>,
    m: usize,
    n: usize,
    k: usize,
    k2: u32,
    book: u32,
    rows: usize,
    tile_read: usize,
    turned: bool,
    x_bf16: bool,
    y_bf16: bool,
    form: &'static dyn Stored,
}

fn multi_dense_entry(k: &IntelMultiDense) -> &'static str {
    dense_meta_multi(k.k2, k.book, k.rows, 1, k.tile_read).1
}

fn multi_dense_source(k: &IntelMultiDense) -> Source {
    let (text, entry) = dense_meta_multi(k.k2, k.book, k.rows, 1, k.tile_read);
    Source::only(Backend::Intel, text, entry)
}

fn multi_dense_needs(_: &IntelMultiDense) -> Needs {
    Needs {
        group_bytes: 2 * BLOCK * 4,
        group_threads: THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

fn multi_dense_shape(k: &IntelMultiDense) -> Shape {
    Shape::grid((k.n / BLOCK, 1), THREADS)
}

fn multi_dense_accepts(k: &IntelMultiDense, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.x_bf16, form),
        1 => form.name() == k.form.name(),
        2 | 3 => form.name() == "f32",
        _ => false,
    }
}

fn multi_dense_emits(k: &IntelMultiDense, form: &dyn Stored) -> bool {
    form.name() == if k.y_bf16 { "bf16" } else { "f32" }
}

fn multi_dense_launches(k: &IntelMultiDense, step: &Step) -> Vec<Launch> {
    let turn = |i: usize| if k.turned { step.read(i) } else { step.read(0) };
    let f = dense_flags(k.x_bf16, k.y_bf16, k.turned);
    let shape = multi_dense_shape(k);
    vec![dense_launch(
        step,
        &[turn(2), turn(3)],
        &[k.m, k.n, k.k],
        f,
        shape,
    )]
}

fn multi_dense_load(k: &IntelMultiDense, _: usize) -> Option<Load> {
    let mut reads = vec![
        k.form.bytes(k.n * k.k) as f64,
        ((if k.x_bf16 { 2 } else { 4 }) * k.m * k.k) as f64,
    ];
    if k.turned {
        reads.push((4 * k.k) as f64);
        reads.push((4 * k.n) as f64);
    }
    Some(Load {
        threads: (k.n / BLOCK) * THREADS,
        group: THREADS,
        trips: (k.k / BLOCK) as f64,
        reads,
        written: ((if k.y_bf16 { 2 } else { 4 }) * k.m * k.n) as f64,
        flight: 1024.0,
        group_bytes: (2 * BLOCK * 4) as f64,
        ..Load::default()
    })
}

/// Multi-row trellis decode, K split across `grid.y` stripes.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    sizes = [self.m, self.n, self.k],
    guess = 1.0e-12,
    work = self.m * self.n * self.k,
    name = multi_split_entry(self),
    order = Order::PerConfig,
    emits = multi_split_emits,
    accepts = multi_split_accepts,
    needs = multi_split_needs(self),
    source = multi_split_source(self),
    launches = multi_split_launches,
    shape = multi_split_shape(self),
    load = multi_split_load,
    load_key = load_key((self.m, self.n, self.k, self.k2, self.book, self.rows, self.stripes, self.tile_read, self.turned, self.x_bf16)),
)]
struct IntelMultiSplit {
    m: usize,
    n: usize,
    k: usize,
    k2: u32,
    book: u32,
    rows: usize,
    stripes: usize,
    tile_read: usize,
    turned: bool,
    x_bf16: bool,
    form: &'static dyn Stored,
}

fn multi_split_entry(k: &IntelMultiSplit) -> &'static str {
    dense_meta_multi(k.k2, k.book, k.rows, k.stripes, k.tile_read).1
}

fn multi_split_source(k: &IntelMultiSplit) -> Source {
    let (text, entry) = dense_meta_multi(k.k2, k.book, k.rows, k.stripes, k.tile_read);
    Source::only(Backend::Intel, text, entry)
}

fn multi_split_needs(_: &IntelMultiSplit) -> Needs {
    Needs {
        // Two fold rows and eight tile partials per row.
        group_bytes: (2 * 2 + 2 * 8) * BLOCK * 4,
        group_threads: THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

fn multi_split_shape(k: &IntelMultiSplit) -> Shape {
    Shape::grid((k.n / BLOCK, k.stripes), THREADS)
}

fn multi_split_accepts(k: &IntelMultiSplit, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.x_bf16, form),
        1 => form.name() == k.form.name(),
        2 => form.name() == "f32",
        _ => false,
    }
}

fn multi_split_emits(_: &IntelMultiSplit, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn multi_split_launches(k: &IntelMultiSplit, step: &Step) -> Vec<Launch> {
    let su = if k.turned { step.read(2) } else { step.read(0) };
    let f = dense_flags(k.x_bf16, false, k.turned);
    let shape = multi_split_shape(k);
    vec![dense_launch(step, &[su], &[k.m, k.n, k.k], f, shape)]
}

fn multi_split_load(k: &IntelMultiSplit, _: usize) -> Option<Load> {
    let mut reads = vec![
        k.form.bytes(k.n * k.k) as f64,
        ((if k.x_bf16 { 2 } else { 4 }) * k.m * k.k) as f64,
    ];
    if k.turned {
        reads.push((4 * k.k) as f64);
    }
    Some(Load {
        threads: (k.n / BLOCK) * k.stripes * THREADS,
        group: THREADS,
        trips: (k.k / BLOCK) as f64,
        reads,
        written: (4 * k.stripes * k.m * k.n) as f64,
        flight: 1024.0,
        group_bytes: ((2 * 2 + 2 * 8) * BLOCK * 4) as f64,
        ..Load::default()
    })
}

/// Sums multi-row split-K parts and applies the output rotation.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    sizes = [self.n],
    work = self.n,
    guess = 1.0e-13,
    order = Order::PerConfig,
    name = multi_red_entry(self),
    accepts = multi_red_accepts,
    needs = multi_red_needs(self),
    emits = multi_red_emits,
    source = multi_red_source(self),
    launches = multi_red_launches,
    shape = multi_red_shape(self),
    load = multi_red_load,
    load_key = load_key((self.m, self.n, self.k2, self.book, self.rows, self.stripes, self.tile_read, self.turned, self.y_bf16)),
)]
struct IntelMultiRed {
    m: usize,
    n: usize,
    k2: u32,
    book: u32,
    rows: usize,
    stripes: usize,
    tile_read: usize,
    turned: bool,
    y_bf16: bool,
}

fn multi_red_entry(k: &IntelMultiRed) -> &'static str {
    dense_meta_multi_red(k.k2, k.book, k.rows, k.stripes, k.tile_read).1
}

fn multi_red_source(k: &IntelMultiRed) -> Source {
    let (text, entry) = dense_meta_multi_red(k.k2, k.book, k.rows, k.stripes, k.tile_read);
    Source::only(Backend::Intel, text, entry)
}

fn multi_red_needs(_: &IntelMultiRed) -> Needs {
    Needs {
        group_bytes: 0,
        group_threads: THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

const RED_MIN_WGS: usize = 20;

/// Row groups for the multi-row reduce.
fn multi_red_row_groups(n: usize, m: usize) -> usize {
    let fill = RED_MIN_WGS.div_ceil((n / BLOCK).max(1)).max(1);
    let need = m.div_ceil(8).max(1);
    fill.min(need)
}

fn multi_red_shape(k: &IntelMultiRed) -> Shape {
    Shape::grid((k.n / BLOCK, multi_red_row_groups(k.n, k.m)), THREADS)
}

fn multi_red_accepts(_: &IntelMultiRed, input: usize, form: &dyn Stored) -> bool {
    matches!(input, 0 | 1) && form.name() == "f32"
}

fn multi_red_emits(k: &IntelMultiRed, form: &dyn Stored) -> bool {
    form.name() == if k.y_bf16 { "bf16" } else { "f32" }
}

fn multi_red_launches(k: &IntelMultiRed, step: &Step) -> Vec<Launch> {
    let sv = if k.turned { step.read(1) } else { step.read(0) };
    vec![Launch {
        args: vec![
            step.read(0),
            sv,
            step.out(),
            Arg::count(k.m),
            Arg::count(k.n),
            Arg::value(&dense_flags(false, k.y_bf16, k.turned)),
        ],
        shape: multi_red_shape(k),
    }]
}

fn multi_red_load(k: &IntelMultiRed, _: usize) -> Option<Load> {
    let mut reads = vec![(4 * k.stripes * k.m * k.n) as f64];
    if k.turned {
        reads.push((4 * k.n) as f64);
    }
    let row_groups = multi_red_row_groups(k.n, k.m);
    let rows_each = k.m.div_ceil(row_groups * 8).max(1);
    Some(Load {
        threads: (k.n / BLOCK) * row_groups * THREADS,
        group: THREADS,
        trips: (k.stripes * rows_each) as f64,
        reads,
        written: ((if k.y_bf16 { 2 } else { 4 }) * k.m * k.n) as f64,
        flight: 1024.0,
        group_bytes: 0.0,
        ..Load::default()
    })
}

fn check_dense(tree: &Tree, at: T) -> Option<Result<IntelDense, String>> {
    let site = match Dense::find_half(tree, at, BLOCK, true)? {
        Ok(site) => site,
        Err(e) => return Some(Err(e)),
    };
    let Some((k2, book)) = parse_book(site.form.name()) else {
        return Some(Err(format!(
            "form {} is not an EXLR8 trellis form",
            site.form.name()
        )));
    };
    let cap = DenseTune::of(&tree.knobs).max_rows().min(MAX_ROWS);
    if site.m > cap {
        return Some(Err(format!("m={} is above max_rows={cap}", site.m)));
    }
    if !site.n.is_multiple_of(BLOCK) || !site.k.is_multiple_of(BLOCK) {
        return Some(Err(format!(
            "n={} k={} must be multiples of {BLOCK}",
            site.n, site.k
        )));
    }
    let tune = DenseTune::of(&tree.knobs);
    let rows = rows_for(site.m);
    let stripes = stripe_count(&tune, site.k, site.n, rows);
    let tile_read = tile_read(&tune, k2);
    Some(Ok(IntelDense {
        x: site.x,
        w: site.w,
        turn: site.turn,
        m: site.m,
        n: site.n,
        k: site.k,
        k2,
        book,
        rows,
        stripes,
        tile_read,
        turned: site.turn.is_some(),
        x_bf16: site.x_bf16,
        y_bf16: site.y_bf16,
        form: site.form,
    }))
}

fn why_dense(tree: &Tree, at: T) -> Option<String> {
    check_dense(tree, at)?.err()
}

fn propose_intel_trellis(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = check_dense(tree, at)?.ok()?;
    if site.rows > 1 {
        let tune = DenseTune::at(&tree.knobs, tessera_lower::plan_target(tree, site.rows));
        if multi_stripes_on(&tune) {
            // Same stripe count the one-row launch takes at this shape.
            let stripe_tune = DenseTune::of(&tree.knobs);
            let stripes = stripe_count(&stripe_tune, site.k, site.n, 1);
            if stripes > 1 {
                let [suh, svh] = site.turn.unwrap_or([site.x, site.x]);
                let split = IntelMultiSplit {
                    m: site.m,
                    n: site.n,
                    k: site.k,
                    k2: site.k2,
                    book: site.book,
                    rows: site.rows,
                    stripes,
                    tile_read: site.tile_read,
                    turned: site.turned,
                    x_bf16: site.x_bf16,
                    form: site.form,
                };
                let red = IntelMultiRed {
                    m: site.m,
                    n: site.n,
                    k2: site.k2,
                    book: site.book,
                    rows: site.rows,
                    stripes,
                    tile_read: site.tile_read,
                    turned: site.turned,
                    y_bf16: site.y_bf16,
                };
                return Some(vec![
                    Draft::new(
                        split,
                        vec![Read::Node(site.x), Read::Node(site.w), Read::Node(suh)],
                        stripes * site.m * site.n,
                    ),
                    Draft::new(red, vec![Read::Draft(0), Read::Node(svh)], site.m * site.n),
                ]);
            }
            let dense = IntelMultiDense {
                x: site.x,
                w: site.w,
                turn: site.turn,
                m: site.m,
                n: site.n,
                k: site.k,
                k2: site.k2,
                book: site.book,
                rows: site.rows,
                tile_read: site.tile_read,
                turned: site.turned,
                x_bf16: site.x_bf16,
                y_bf16: site.y_bf16,
                form: site.form,
            };
            let mut reads = vec![Read::Node(dense.x), Read::Node(dense.w)];
            if let Some([suh, svh]) = dense.turn {
                reads.push(Read::Node(suh));
                reads.push(Read::Node(svh));
            }
            return Some(vec![Draft::new(dense, reads, dense.m * dense.n)]);
        }
    }
    let mut reads = vec![Read::Node(site.x), Read::Node(site.w)];
    if let Some([suh, svh]) = site.turn {
        reads.push(Read::Node(suh));
        reads.push(Read::Node(svh));
    }
    let len = site.m * site.n;
    if site.stripes > 1 {
        let [suh, svh] = site.turn.unwrap_or([site.x, site.x]);
        let split = IntelSplit {
            m: site.m,
            n: site.n,
            k: site.k,
            k2: site.k2,
            book: site.book,
            stripes: site.stripes,
            tile_read: site.tile_read,
            turned: site.turned,
            x_bf16: site.x_bf16,
            form: site.form,
        };
        let red = IntelRed {
            n: site.n,
            k2: site.k2,
            book: site.book,
            stripes: site.stripes,
            tile_read: site.tile_read,
            turned: site.turned,
            y_bf16: site.y_bf16,
        };
        return Some(vec![
            Draft::new(
                split,
                vec![Read::Node(site.x), Read::Node(site.w), Read::Node(suh)],
                site.stripes * site.n,
            ),
            Draft::new(red, vec![Read::Draft(0), Read::Node(svh)], len),
        ]);
    }
    Some(vec![Draft::new(site, reads, len)])
}

tessera_device::device_rule!(
    INTEL_LACKS,
    "intel_trellis_mma",
    propose_intel_trellis,
    why = why_dense
);
