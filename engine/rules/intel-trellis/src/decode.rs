//! Dense EXLR8 trellis decode.

use tessera_device::Dense;
use tessera_device::io::x_accepts;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Read, Shape, Step, T, Tree, load_key};

use crate::{
    BLOCK, INTEL_LACKS, MAX_ROWS, THREADS, dense_meta, dense_meta_red, group_needs, intel,
    multi_chunk, parse_book, rows_for, xw_accepts,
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

/// Bytes of one bf16 or f32 element.
fn width(bf16: bool) -> usize {
    if bf16 { 2 } else { 4 }
}

/// Input `i` when turned, else the unread `x`.
fn turn_read(turned: bool, step: &Step, i: usize) -> Arg {
    step.read(if turned { i } else { 0 })
}

/// One launch: `head`, the output, sizes, then flags.
fn launch(k: &dyn Kernel, step: &Step, head: Vec<Arg>, sizes: &[usize], flags: u32) -> Vec<Launch> {
    let mut args = head;
    args.push(step.out());
    args.extend(sizes.iter().map(|&s| Arg::count(s)));
    args.push(Arg::value(&flags));
    let shape = k.shape().expect("a trellis decode kernel has one shape");
    vec![Launch { args, shape }]
}

/// Load of a dense walk: weight, `x` and turn reads.
fn walk_load(
    w: usize,
    x: usize,
    turn: &[usize],
    [threads, group, trips]: [usize; 3],
    written: usize,
) -> Option<Load> {
    let mut reads = vec![w as f64, x as f64];
    reads.extend(turn.iter().map(|&t| (4 * t) as f64));
    Some(Load {
        threads,
        group,
        trips: trips as f64,
        reads,
        written: written as f64,
        flight: 1024.0,
        ..Load::default()
    })
}

/// Turn read widths, if turned.
fn turn_widths(turned: bool, widths: &[usize]) -> &[usize] {
    if turned { widths } else { &[] }
}

/// Dense walk keys and fields, given the derive's names.
macro_rules! walk_kernel {
    ($s:tt, $input:tt, $form:tt, $step:tt; ($($key:tt)*) $(#[$m:meta])* struct $name:ident { $($f:ident: $t:ident),* }) => {
        $(#[$m])*
        #[launch(
            $($key)*
            sizes = [$s.m, $s.n, $s.k],
            work = $s.m * $s.n * $s.k,
            guess = 1.0e-12,
            name = $s.walk_meta().1,
            order = Order::PerConfig,
            accepts = xw_accepts($s.x_bf16, $s.form, 3, $input, $form),
            emits = x_accepts($s.y_bf16, $form),
            source = intel($s.walk_meta()),
            launches = $s.walk_launches($step),
        )]
        struct $name {
            x: T,
            w: T,
            turn: Option<[T; 2]>,
            m: usize,
            n: usize,
            k: usize,
            k2: u32,
            book: u32,
            rows: usize,
            $($f: $t,)*
            tile_read: usize,
            turned: bool,
            x_bf16: bool,
            y_bf16: bool,
            form: &'static dyn Stored,
        }
    };
}

/// A split kernel: `stripes`, `tile_read` and `turned` between field sets.
macro_rules! stripe_kernel {
    ($(#[$m:meta])* struct $name:ident { $($h:ident: $ht:ty),* } { $($t:ident: $tt:ty),* }) => {
        $(#[$m])*
        struct $name {
            $($h: $ht,)*
            stripes: usize,
            tile_read: usize,
            turned: bool,
            $($t: $tt,)*
        }
    };
}

/// Split walk keys, given the derive's `self`, `input`, `form`, `step`.
macro_rules! split_kernel {
    ($s:tt, $input:tt, $form:tt, $step:tt, $xm:tt; ($($key:tt)*) $(#[$m:meta])* struct $name:ident { $($h:ident: $ht:ty),* }) => {
        stripe_kernel! {
            $(#[$m])*
            #[launch(
                $($key)*
                guess = 1.0e-12,
                name = $s.walk_meta().1,
                order = Order::PerConfig,
                emits = tessera_device::f32_only,
                accepts = xw_accepts($s.x_bf16, $s.form, 2, $input, $form),
                launches = $s.walk_launches($step),
                load = split_load($s.form, [$xm, $s.n, $s.k, $s.stripes], $s.x_bf16, $s.turned),
                load_key = load_key(($($s.$h,)* $s.stripes, $s.tile_read, $s.turned, $s.x_bf16)),
                source = intel($s.walk_meta()),
                shape = Shape::grid(($s.n / BLOCK, $s.stripes), THREADS),
            )]
            struct $name { $($h: $ht),* } { x_bf16: bool, form: &'static dyn Stored }
        }
    };
}

walk_kernel! { self, input, form, step; (
    needs = group_needs((self.rows + 1 + usize::from(self.stripes > 1)) * self.stripes * BLOCK * 4, THREADS * self.stripes),
    shape = Shape::grid((self.n / BLOCK, 1), THREADS * self.stripes),
    load = walk_load(self.form.bytes(self.m * self.n * self.k), width(self.x_bf16) * self.m * self.k, turn_widths(self.turned, &[self.k, self.n]), [(self.n / BLOCK) * THREADS * self.stripes, THREADS * self.stripes, (self.k / BLOCK) / self.stripes], width(self.y_bf16) * self.m * self.n),
    load_key = load_key((self.m, self.n, self.k, self.k2, self.book, self.rows, self.stripes, self.tile_read, self.turned, self.x_bf16, self.y_bf16)),
)
/// Dense trellis matmul for few rows, one column per work-item.
#[derive(Clone, Copy, Debug, Kernel)]
struct IntelDense { stripes: usize }
}

split_kernel! { self, input, form, step, 1; (
    sizes = [self.n, self.k],
    work = self.n * self.k,
    // One 128-column block of sub-group partials, `red[8][128]`.
    needs = group_needs(8 * BLOCK * 4, THREADS),
)
/// Dense trellis decode, K split across `grid.y` stripes.
#[derive(Clone, Copy, Debug, Kernel)]
struct IntelSplit { m: usize, n: usize, k: usize, k2: u32, book: u32 }
}

stripe_kernel! {
/// Sums split-K parts and applies the output rotation.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    sizes = [self.n],
    work = self.n,
    guess = 1.0e-13,
    name = self.walk_meta().1,
    order = Order::PerConfig,
    // Each sub-group owns a 128-column block, so no shared memory.
    needs = group_needs(0, THREADS),
    accepts = matches!(input, 0 | 1) && form.name() == "f32",
    emits = x_accepts(self.y_bf16, form),
    source = intel(self.walk_meta()),
    launches = self.walk_launches(step),
    shape = Shape::grid((red_blocks(self.n), 1), THREADS),
    load = red_load,
    load_key = load_key((self.n, self.k2, self.book, self.stripes, self.tile_read, self.turned, self.y_bf16)),
)]
struct IntelRed { n: usize, k2: u32, book: u32 } { y_bf16: bool }
}

/// Column blocks one reduce group covers, one per sub-group.
fn red_blocks(n: usize) -> usize {
    (n / BLOCK).div_ceil(THREADS / 16)
}

fn red_load(k: &IntelRed, _: usize) -> Option<Load> {
    Some(Load {
        threads: red_blocks(k.n) * THREADS,
        flight: 1024.0,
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
        written: (width(y_bf16) * outs) as f64,
        ..Load::default()
    }
}

walk_kernel! { self, input, form, step; (
    // Staged rows plus the rotation scratch.
    needs = group_needs((self.chunks().0 + 1) * BLOCK * 4, THREADS),
    shape = Shape::grid((self.n / BLOCK, self.chunks().1), THREADS),
    // Every row group reads the whole weight.
    load = walk_load(self.chunks().1 * self.form.bytes(self.n * self.k), width(self.x_bf16) * self.m * self.k, turn_widths(self.turned, &[self.k, self.n]), [(self.n / BLOCK) * self.chunks().1 * THREADS, THREADS, self.k / BLOCK], width(self.y_bf16) * self.m * self.n),
    load_key = load_key((self.m, self.n, self.k, self.k2, self.book, self.rows, self.tile_read, self.turned, self.x_bf16, self.y_bf16)),
)
/// Dense trellis decode for 2..=16 rows, unstriped.
#[derive(Clone, Copy, Debug, Kernel)]
struct IntelMultiDense {}
}

split_kernel! { self, input, form, step, (self.m); (
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    // Two fold rows and eight tile partials per row.
    needs = group_needs((2 * 2 + 2 * 8) * BLOCK * 4, THREADS),
)
/// Multi-row trellis decode, K split across `grid.y` stripes.
#[derive(Clone, Copy, Debug, Kernel)]
struct IntelMultiSplit { m: usize, n: usize, k: usize, k2: u32, book: u32, rows: usize }
}

stripe_kernel! {
/// Sums multi-row split-K parts and applies the output rotation.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    sizes = [self.n],
    work = self.n,
    guess = 1.0e-13,
    order = Order::PerConfig,
    name = self.walk_meta().1,
    accepts = matches!(input, 0 | 1) && form.name() == "f32",
    needs = group_needs(0, THREADS),
    emits = x_accepts(self.y_bf16, form),
    source = intel(self.walk_meta()),
    launches = self.walk_launches(step),
    shape = Shape::grid((self.n / BLOCK, multi_red_row_groups(self.n, self.m)), THREADS),
    load = multi_red_load,
    load_key = load_key((self.m, self.n, self.k2, self.book, self.rows, self.stripes, self.tile_read, self.turned, self.y_bf16)),
)]
struct IntelMultiRed { m: usize, n: usize, k2: u32, book: u32, rows: usize } { y_bf16: bool }
}

const RED_MIN_WGS: usize = 20;

/// Load of a split walk over `m` rows of `x`.
fn split_load(
    form: &dyn Stored,
    [m, n, k, stripes]: [usize; 4],
    x_bf16: bool,
    turned: bool,
) -> Option<Load> {
    let walk = [(n / BLOCK) * stripes * THREADS, THREADS, k / BLOCK];
    let ks = [k];
    walk_load(
        form.bytes(n * k),
        width(x_bf16) * m * k,
        turn_widths(turned, &ks),
        walk,
        4 * stripes * m * n,
    )
}

/// A walk field, or a literal in its place.
macro_rules! walk_field {
    ($s:ident . $l:literal) => {
        $l
    };
    ($s:ident . $f:ident) => {
        $s.$f
    };
}

/// Entry and launch hooks of each walk kernel.
macro_rules! walk_hooks {
    ($($name:ident: $meta:ident($rows:tt, $stripes:tt, $multi:literal), [$($r:literal),*], [$($t:literal),*], [$($size:ident),*], $x:tt, $y:tt;)*) => {$(
        impl $name {
            fn walk_meta(&self) -> (&'static str, &'static str) {
                let (rows, stripes) = (walk_field!(self.$rows), walk_field!(self.$stripes));
                $meta(self.k2, self.book, rows, stripes, self.tile_read, $multi)
            }

            fn walk_launches(&self, step: &Step) -> Vec<Launch> {
                let mut reads = vec![$(step.read($r)),*];
                reads.extend([$($t),*].map(|i| turn_read(self.turned, step, i)));
                let flags = dense_flags(walk_field!(self.$x), walk_field!(self.$y), self.turned);
                launch(self, step, reads, &[$(self.$size),*], flags)
            }
        }
    )*};
}

walk_hooks! {
    IntelDense: dense_meta(rows, stripes, false), [0, 1], [2, 3], [m, n, k], x_bf16, y_bf16;
    IntelSplit: dense_meta(1, stripes, false), [0, 1], [2], [m, n, k], x_bf16, false;
    IntelRed: dense_meta_red(1, stripes, false), [0], [1], [n], false, y_bf16;
    IntelMultiDense: dense_meta(rows, 1, true), [0, 1], [2, 3], [m, n, k], x_bf16, y_bf16;
    IntelMultiSplit: dense_meta(rows, stripes, true), [0, 1], [2], [m, n, k], x_bf16, false;
    IntelMultiRed: dense_meta_red(rows, stripes, true), [0], [1], [m, n], false, y_bf16;
}

impl IntelMultiDense {
    /// Rows per group and the `grid.y` groups covering `m`.
    fn chunks(&self) -> (usize, usize) {
        let chunk = multi_chunk(self.k2, self.book, self.rows);
        (chunk, self.m.div_ceil(chunk).max(1))
    }
}

/// Row groups for the multi-row reduce.
fn multi_red_row_groups(n: usize, m: usize) -> usize {
    let fill = RED_MIN_WGS.div_ceil((n / BLOCK).max(1)).max(1);
    let need = m.div_ceil(8).max(1);
    fill.min(need)
}

fn multi_red_load(k: &IntelMultiRed, _: usize) -> Option<Load> {
    let row_groups = multi_red_row_groups(k.n, k.m);
    let rows_each = k.m.div_ceil(row_groups * 8).max(1);
    let mut reads = vec![(4 * k.stripes * k.m * k.n) as f64];
    if k.turned {
        reads.push((4 * k.n) as f64);
    }
    Some(Load {
        threads: (k.n / BLOCK) * row_groups * THREADS,
        group: THREADS,
        trips: (k.stripes * rows_each) as f64,
        reads,
        written: (width(k.y_bf16) * k.m * k.n) as f64,
        flight: 1024.0,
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
    let (m, n) = (site.m, site.n);
    let target = || tessera_lower::plan_target(tree, site.rows);
    let multi = site.rows > 1 && multi_stripes_on(&DenseTune::at(&tree.knobs, target()));
    // Multi-row launches take the stripe count of the one-row launch.
    let stripes = match multi {
        true => stripe_count(&DenseTune::of(&tree.knobs), site.k, n, 1),
        false => site.stripes,
    };
    let [suh, svh] = site.turn.unwrap_or([site.x, site.x]);
    if stripes > 1 {
        let reads = vec![Read::Node(site.x), Read::Node(site.w), Read::Node(suh)];
        let red_reads = vec![Read::Draft(0), Read::Node(svh)];
        if multi {
            let split = IntelMultiSplit {
                m,
                n,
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
                m,
                n,
                k2: site.k2,
                book: site.book,
                rows: site.rows,
                stripes,
                tile_read: site.tile_read,
                turned: site.turned,
                y_bf16: site.y_bf16,
            };
            return Some(vec![
                Draft::new(split, reads, stripes * m * n),
                Draft::new(red, red_reads, m * n),
            ]);
        }
        let split = IntelSplit {
            m,
            n,
            k: site.k,
            k2: site.k2,
            book: site.book,
            stripes,
            tile_read: site.tile_read,
            turned: site.turned,
            x_bf16: site.x_bf16,
            form: site.form,
        };
        let red = IntelRed {
            n,
            k2: site.k2,
            book: site.book,
            stripes,
            tile_read: site.tile_read,
            turned: site.turned,
            y_bf16: site.y_bf16,
        };
        return Some(vec![
            Draft::new(split, reads, stripes * n),
            Draft::new(red, red_reads, m * n),
        ]);
    }
    if multi {
        let dense = IntelMultiDense {
            x: site.x,
            w: site.w,
            turn: site.turn,
            m,
            n,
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
        let reads = dense_reads(dense.x, dense.w, dense.turn);
        return Some(vec![Draft::new(dense, reads, m * n)]);
    }
    let reads = dense_reads(site.x, site.w, site.turn);
    Some(vec![Draft::new(site, reads, m * n)])
}

/// Reads of an unsplit launch: `x`, `w`, then any turn.
fn dense_reads(x: T, w: T, turn: Option<[T; 2]>) -> Vec<Read> {
    let mut reads = vec![Read::Node(x), Read::Node(w)];
    reads.extend(turn.into_iter().flatten().map(Read::Node));
    reads
}

tessera_device::device_rule!(
    INTEL_LACKS,
    "intel_trellis_mma",
    propose_intel_trellis,
    why = why_dense
);
