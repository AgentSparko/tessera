//! Native Metal causal conv1d rule with fused epilogues.

use crate::delta_metal::{GUESS, LACKS, SOURCE};
use crate::{io_match, plain_bf16};
use tessera_lower::sites::match_conv_site as match_site;
use tessera_graph::{Op, Order};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, Extent, Keeping, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term,
    Tree, load_key,
};

const MAX_TAPS: usize = 16;
const DECODE_MAX_ROWS: usize = 16;
const CONV_ROWS: usize = 16;
const CONV_THREADS: [usize; 2] = [256, 64];
const CONV_SMEM: usize = 64;

fn conv_entry(taps: usize, dilation: usize) -> Option<&'static str> {
    let hist = (taps - 1) * dilation;
    match (taps, hist) {
        (_, 0) => None,
        (..=4, ..=4) => Some("cm_conv_t4"),
        (..=MAX_TAPS, ..=MAX_TAPS) => Some("cm_conv_rows"),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "conv_metal_rows",
    source = Source::metal(SOURCE, self.entry),
    order = Order::PerConfig,
    sizes = [self.seqs, self.rows.most(), self.width, self.taps, self.dilation, usize::from(self.post), usize::from(self.io_flags), self.rms_dim],
    work = self.rows.most() * self.width * self.taps * 2,
    guess = GUESS,
    emits = io_match((self.io_flags & 4) != 0, form),
    accepts = conv_accepts,
    needs = conv_needs(self),
    launches = conv_launches,
    load = conv_load,
    load_key = load_key((
        (self.seqs, self.rows, self.width, self.taps, self.dilation),
        (self.w_bf16, self.keeping as u8, self.post, self.io_flags),
        (self.rms_dim, self.eps.to_bits(), self.scale.to_bits()),
    )),
    commit = self.keeping.twin(|keeping| MetalConv { keeping, ..*self }),
    no_spare,
)]
struct MetalConv {
    seqs: usize,
    rows: Extent,
    width: usize,
    taps: usize,
    dilation: usize,
    w_bf16: bool,
    keeping: Keeping,
    entry: &'static str,
    post: u8,
    rms_dim: usize,
    eps: f32,
    scale: f32,
    /// Bitmask: 0=x, 1=res, 2=out, 3..5=mid bf16 flags.
    io_flags: u8,
}

impl MetalConv {
    fn bf16(&self, bit: u8) -> bool {
        (self.io_flags & (1 << bit)) != 0
    }

    fn threads(&self) -> usize {
        CONV_THREADS[usize::from(self.rows.most() <= DECODE_MAX_ROWS)]
    }

    fn active_slots(&self) -> usize {
        self.rows.most().min(self.seqs).max(1)
    }
}

fn conv_accepts(k: &MetalConv, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.bf16(0), form),
        1 => io_match(k.w_bf16, form),
        2 | 3 => !form.narrow(),
        4 => {
            let bit = u8::from(k.post == 2 || k.post == 3);
            io_match(k.bf16(bit), form)
        }
        _ => form.name() == "f32",
    }
}

fn conv_needs(k: &MetalConv) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: CONV_SMEM,
        group_threads: k.threads(),
        compiler: true,
        lacks: LACKS,
        ..Needs::default()
    }
}

fn conv_launches(k: &MetalConv, step: &Step) -> Vec<Launch> {
    let threads = k.threads();
    let active_slots = k.active_slots();
    let packed = k.rows.most() < k.seqs;
    let write_keep = k.keeping != Keeping::Peeks;
    let flags = usize::from(k.io_flags)
        | (usize::from(k.w_bf16) << 6)
        | (usize::from(packed) << 7)
        | (usize::from(write_keep) << 8)
        | (k.rms_dim << 9)
        | (usize::from(k.post) << 17);
    let make = |mode: usize, down: usize| Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(5),
            step.read(4),
            step.out(),
            k.keeping.keep(step),
            Arg::count(k.seqs),
            Arg::count(k.width),
            Arg::count(k.taps),
            Arg::count(k.dilation),
            Arg::size(k.keeping.rows(k.rows)),
            Arg::count(mode),
            Arg::count(flags),
            Arg::value(&k.scale),
            Arg::value(&k.eps),
        ],
        shape: Shape::Grid {
            across: (k.width / 4).div_ceil(threads),
            down,
            threads,
        },
    };
    if k.keeping == Keeping::Commits {
        return vec![make(1, active_slots)];
    }
    if k.rows.most() <= DECODE_MAX_ROWS {
        return vec![make(2, active_slots)];
    }
    let scan = make(0, k.rows.most().div_ceil(CONV_ROWS));
    match k.keeping {
        Keeping::Peeks => vec![scan],
        Keeping::Stores => vec![scan, make(1, active_slots)],
        Keeping::Commits => unreachable!(),
    }
}

fn conv_load(k: &MetalConv, _: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let active = k.active_slots();
    let hist = (k.taps.saturating_sub(1) * k.dilation).max(1);
    let state = (4 * active * hist * k.width) as f64;
    let elems = |bf16: bool, n: usize| (if bf16 { 2 } else { 4 } * n) as f64;
    let x_bytes = elems(k.bf16(0), rows * k.width);
    let vec_w = (k.width / 4).max(1);
    let mut load = Load {
        group: k.threads(),
        flight: if k.keeping == Keeping::Commits {
            16.0
        } else {
            64.0
        },
        ..Load::default()
    };
    load.trip.stores = 1.0;
    load.trip.width = 16.0;
    if k.keeping == Keeping::Commits {
        load.threads = active * vec_w;
        load.trips = hist as f64;
        load.reads = vec![x_bytes, state, (8 * rows) as f64];
        load.written = state;
        load.trip.loads = 1.0;
        return Some(load);
    }
    let scan = rows > DECODE_MAX_ROWS;
    let save = k.keeping != Keeping::Peeks;
    load.threads = if scan {
        rows.div_ceil(CONV_ROWS) * vec_w
    } else {
        active * vec_w
    };
    load.trips = if scan {
        CONV_ROWS.min(rows) as f64 + if save { hist as f64 } else { 0.0 }
    } else {
        rows.div_ceil(active) as f64
    };
    load.reads = vec![x_bytes, elems(k.w_bf16, k.width * k.taps), state];
    if matches!(k.post, 2 | 3) {
        load.reads.push(elems(k.bf16(1), rows * k.width));
    }
    load.written = elems(k.bf16(2), rows * k.width) + if save { state } else { 0.0 };
    load.trip.loads = (1 + k.taps) as f64;
    load.trip.float = (8 * k.taps + if k.post == 5 { 16 } else { 0 }) as f64;
    Some(load)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = match_site(tree, at)?;
    let node = tree.node(site.conv);
    let Term::Op(Op::Conv(c)) = node.term else {
        return None;
    };
    let (idx, [x, w, slots, positions]) = (c.state?, node.args.as_slice().try_into().ok()?);
    let &[_, taps] = &tree.node(w).shape[..] else {
        return None;
    };
    let dilation = c.dilation as usize;
    let (rows, width) = (tree.node(x).extents[0], *node.shape.last()?);
    if width == 0
        || !width.is_multiple_of(4)
        || taps < 2
        || (site.post == 5 && !width.is_multiple_of(site.rms_dim))
    {
        return None;
    }
    let x_bf = plain_bf16(tree.node(x).form)?;
    let out_bf = plain_bf16(writable(tree.node(at).form))?;
    let res_bf = site
        .res
        .map_or(Some(false), |r| plain_bf16(tree.node(r).form))?;
    let w_bf16 = plain_bf16(plain(tree.node(w).form))?;
    let entry = conv_entry(taps, dilation)?;
    let seqs = *tree.fixed_kept(idx)?.first()?;
    let io_flags =
        u8::from(x_bf) | (u8::from(res_bf) << 1) | (u8::from(out_bf) << 2) | (site.mid_flags << 3);
    let conv = MetalConv {
        seqs,
        rows,
        width,
        taps,
        dilation,
        w_bf16,
        keeping: tree.keeping(),
        entry,
        post: site.post,
        rms_dim: site.rms_dim,
        eps: site.eps,
        scale: site.scale,
        io_flags,
    };
    let reads = [
        Read::Node(x),
        Read::Node(w),
        Read::Node(slots),
        Read::Node(positions),
        Read::Node(site.res.unwrap_or(x)),
        Read::Kept(idx),
    ];
    Some(vec![Draft::new(conv, reads, rows.most() * width)])
}

tessera_lower::rule!("conv_metal", propose, lacks = LACKS);
