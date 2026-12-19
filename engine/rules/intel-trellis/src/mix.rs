//! Fused picked EXLR8 mix matmul over expert buckets.

use tessera_device::io::x_accepts;
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{
    Arg, Backend, Draft, Kernel, Launch, Load, Read, Shape, Source, Step, T, Tree, load_key,
};
use tessera_mem::trellis::parse_mix_form;

use crate::prefill::{PreGroup, max_tiles_bm};
use crate::tune::MixTune;
use crate::{BLOCK, INTEL_LACKS, MIX_ENTRY, THREADS, group_needs, mix_meta};

/// `x` is stored as bf16.
pub(crate) const MIX_X_BF16: u32 = 1;
/// The silu operand is stored as bf16.
pub(crate) const MIX_OTHER_BF16: u32 = 2;
/// The output is stored as bf16.
pub(crate) const MIX_OUT_BF16: u32 = 4;
/// Post op bit position.
pub(crate) const MIX_POST_AT: u32 = 3;
/// Post op bits.
pub(crate) const MIX_POST_MASK: u32 = 7;

/// Static shared bytes per workgroup.
const MIX_SLM: usize = (4 * BLOCK + 64 * 32 + BLOCK) * 4;

/// Flags read by the fused mix kernel.
pub(crate) fn mix_flags(x_bf16: bool, other_bf16: bool, y_bf16: bool, post: u32) -> u32 {
    let mut flags = post << MIX_POST_AT;
    if x_bf16 {
        flags |= MIX_X_BF16;
    }
    if other_bf16 {
        flags |= MIX_OTHER_BF16;
    }
    if y_bf16 {
        flags |= MIX_OUT_BF16;
    }
    flags
}

/// One fused mix site and its reads.
struct Site {
    site: Coded,
    x: T,
    w: T,
    ids: T,
    su: T,
    sv: T,
    other: Option<T>,
    book: u32,
    bm: usize,
    max_t: usize,
}

fn site_at(tree: &Tree, at: T, bm: usize) -> Option<Site> {
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    let book = parse_mix_form(site.form.name())?;
    if !site.turned || site.post > 7 {
        return None;
    }
    let other = if site.has_extra() {
        Some(reads.get(5).copied()?)
    } else {
        None
    };
    Some(Site {
        site,
        x: reads[0],
        w: reads[1],
        ids: reads[2],
        su: reads[3],
        sv: reads[4],
        other,
        book,
        bm,
        max_t: max_tiles_bm(site.rows, site.count, bm),
    })
}

/// Bucket expert rows, rotate, then mix by column.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k,
    guess = 1.0e-12,
    // One bucket tile per column block.
    name = MIX_ENTRY,
    accepts = mix_accepts,
    emits = x_accepts(self.flags & MIX_OUT_BF16 != 0, form),
    needs = group_needs(MIX_SLM, THREADS),
    order = Order::PerConfig,
    source = Source::only(Backend::Intel, mix_meta(self.book), MIX_ENTRY),
    launches = mix_launches,
    shape = mix_shape(self),
    load = mix_load,
    load_key = load_key((self.rows, self.n, self.k, self.count, self.first, self.repeat, self.max_t, self.flags, self.book, self.form.name(), self.x_form.name(), self.other_form.map(|f| f.name()))),
)]
struct IntelMix {
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    first: usize,
    repeat: usize,
    su_first: usize,
    sv_first: usize,
    max_t: usize,
    flags: u32,
    book: u32,
    cap: f32,
    form: &'static dyn Stored,
    x_form: &'static dyn Stored,
    other_form: Option<&'static dyn Stored>,
}

fn mix_shape(k: &IntelMix) -> Shape {
    Shape::grid((k.n / BLOCK, k.max_t), THREADS)
}

fn mix_accepts(k: &IntelMix, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts((k.flags & MIX_X_BF16) != 0, form),
        1 => form.name() == "u32",
        2 => form.name() == k.form.name(),
        3 | 4 | 6 => form.name() == "f32",
        5 => match k.other_form {
            Some(other) => form.name() == other.name(),
            None => x_accepts((k.flags & MIX_X_BF16) != 0, form),
        },
        _ => false,
    }
}

fn mix_launches(k: &IntelMix, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            Arg::at(step.reads[3], k.su_first * k.k),
            Arg::at(step.reads[4], k.sv_first * k.n),
            step.read(5),
            step.read(6),
            step.out(),
            Arg::count(k.n),
            Arg::count(k.k),
            Arg::count(k.first),
            Arg::count(k.repeat),
            Arg::count(k.max_t),
            Arg::value(&k.flags),
            Arg::value(&k.cap),
            Arg::value(&k.book),
        ],
        shape: mix_shape(k),
    }]
}

fn mix_load(k: &IntelMix, _: usize) -> Option<Load> {
    let xe = if (k.flags & MIX_X_BF16) != 0 { 2 } else { 4 };
    let ye = if (k.flags & MIX_OUT_BF16) != 0 { 2 } else { 4 };
    Some(Load {
        threads: (k.n / BLOCK) * k.max_t * THREADS,
        group: THREADS,
        trips: (k.k / BLOCK) as f64,
        reads: vec![
            (xe * (k.rows / k.repeat) * k.k) as f64,
            (4 * k.rows) as f64,
            k.form.bytes(k.count * k.k * k.n) as f64,
            (4 * k.count * k.k) as f64,
            (4 * k.count * k.n) as f64,
            k.other_form.map_or(0, |f| {
                f.bytes(if (k.flags >> MIX_POST_AT) & MIX_POST_MASK == 1 {
                    k.n
                } else {
                    k.rows * k.n
                })
            }) as f64,
        ],
        written: (ye * k.rows * k.n) as f64,
        flight: 8.0,
        ..Load::default()
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let bm = MixTune::of(&tree.knobs).bucket_rows();
    let s = site_at(tree, at, bm)?;
    // Prefill shapes ride the XMX chain, decode rows stay here.
    if crate::standalone::standalone_pre_eligible(tree, &s.site, s.other) {
        return None;
    }
    let (other, other_bf16) = s.other.map_or((s.x, s.site.x_bf16), |t| (t, s.site.o_bf16));
    let kernel = IntelMix {
        rows: s.site.rows,
        n: s.site.n,
        k: s.site.k,
        count: s.site.count,
        first: s.site.first,
        repeat: s.site.repeat,
        su_first: s.site.su_first,
        sv_first: s.site.sv_first,
        max_t: s.max_t,
        flags: mix_flags(s.site.x_bf16, other_bf16, s.site.y_bf16, s.site.post),
        book: s.book,
        cap: s.site.cap,
        form: s.site.form,
        x_form: tree.node(s.x).form,
        other_form: s.other.map(|t| tree.node(t).form),
    };
    let group = PreGroup {
        total_rows: s.site.rows,
        count: s.site.count,
        first: s.site.first,
        bm: s.bm,
        pair: false,
    };
    let meta = 1 + 3 * s.max_t + s.site.rows;
    let reads = vec![
        Read::Node(s.x),
        Read::Node(s.ids),
        Read::Node(s.w),
        Read::Node(s.su),
        Read::Node(s.sv),
        Read::Node(other),
        Read::Draft(0),
    ];
    Some(vec![
        Draft::new(group, vec![Read::Node(s.ids)], meta),
        Draft::new(kernel, reads, s.site.rows * s.site.n),
    ])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_trellis_mix", propose);
