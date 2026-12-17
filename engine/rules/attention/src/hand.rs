//! Ragged recurrence kernels that a backend writes by hand.

use tessera_device::f32_only;
use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Backend, Draft, Extent, Keeping, Kernel, Launch, Load, Needs, Read, Shape, Source, Step,
    T, Term, Tree, load_key, sites,
};

/// Conv threads per group for prefill, then for decode.
const CONV_THREADS: [usize; 2] = [256, 64];
/// Rows one prefill conv group scans.
const CONV_ROWS: usize = 16;

/// One backend's delta rule kernels and their group shapes.
#[derive(Debug)]
pub struct DeltaKernels {
    pub name: &'static str,
    pub source: fn(&'static str) -> Source,
    pub lacks: &'static [Backend],
    pub guess: f64,
    /// Decode, then chunk entries for 128 and 64 keys.
    pub entries: [&'static str; 3],
    /// Threads and value columns per group: decode, then chunks.
    pub groups: [[usize; 2]; 2],
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kernels.name,
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = self.kernels.guess,
    accepts = delta_accepts,
    emits = f32_only,
    needs = delta_needs(self),
    order = Order::PerConfig,
    source = delta_source(self),
    launches = delta_launches,
    commit = self.keeping.twin(|keeping| HandDelta { keeping, ..*self }),
    no_spare,
)]
struct HandDelta {
    site: sites::Delta,
    keeping: Keeping,
    entry: &'static str,
    dec_f4: bool,
    waves: Option<usize>,
    source_with: Option<fn(&'static str, Option<usize>) -> Source>,
    kernels: &'static DeltaKernels,
}

fn delta_source(k: &HandDelta) -> Source {
    k.source_with
        .map_or_else(|| (k.kernels.source)(k.entry), |f| f(k.entry, k.waves))
}

fn delta_accepts(_: &HandDelta, input: usize, form: &dyn Stored) -> bool {
    match input {
        5 | 6 => !form.narrow(),
        _ => form.name() == "f32",
    }
}

fn delta_group(k: &HandDelta) -> [usize; 2] {
    k.kernels.groups[usize::from(!k.dec_f4)]
}

fn delta_needs(k: &HandDelta) -> Needs {
    let chunk = if k.dec_f4 { 16 } else { 8 };
    Needs {
        lanes: 32,
        group_bytes: (chunk * k.site.key_width * 2 + 65) * 4,
        group_threads: delta_group(k)[0],
        compiler: true,
        lacks: k.kernels.lacks,
        ..Needs::default()
    }
}

fn delta_launches(k: &HandDelta, step: &Step) -> Vec<Launch> {
    let d = &k.site;
    let [threads, cols] = delta_group(k);
    let mut args: Vec<Arg> = (0..8).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        k.keeping.keep(step),
        Arg::value(&d.scale),
        Arg::count(d.seqs),
        Arg::count(d.heads),
        Arg::count(d.kv_heads),
        Arg::count(d.width),
        Arg::size(k.keeping.rows(d.rows)),
        Arg::count(usize::from(k.keeping != Keeping::Peeks)),
    ]);
    let across = d.seqs * d.heads * d.width.div_ceil(cols);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across,
            down: 1,
            threads,
        },
    }]
}

/// The delta rule at `at` on f32 rows, with `kernels`.
pub fn propose_delta(kernels: &'static DeltaKernels, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_delta_with(kernels, tree, at, |_| (16, None), None)
}

/// Delta rule with matched-site knob lookup and source override.
pub fn propose_delta_with(
    kernels: &'static DeltaKernels,
    tree: &Tree,
    at: T,
    tune: impl FnOnce(usize) -> (usize, Option<usize>),
    source_with: Option<fn(&'static str, Option<usize>) -> Source>,
) -> Option<Vec<Draft>> {
    let site: sites::Delta = tree.site(at)?;
    let (idx, [slots, positions]) =
        (!site.vector_decay && site.householder == 1).then_some(site.state)??;
    if !matches!(site.key_width, 64 | 128)
        || !site.width.is_multiple_of(8)
        || site.width == 0
        || site.kv_heads == 0
        || tree.node(at).form.name() != "f32"
        || site
            .reads
            .iter()
            .any(|&r| tree.node(r).form.name() != "f32")
    {
        return None;
    }
    let (dec_max_rows, waves) = tune(site.rows.most());
    let dec_f4 =
        site.rows.most() <= dec_max_rows && site.key_width == 128 && site.width.is_multiple_of(16);
    let entry = match (site.key_width, dec_f4) {
        (128, true) => kernels.entries[0],
        (128, false) => kernels.entries[1],
        _ => kernels.entries[2],
    };
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let kernel = HandDelta {
        site,
        keeping: tree.keeping(),
        entry,
        dec_f4,
        waves,
        source_with,
        kernels,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

/// One backend's causal conv kernels over ragged rows.
#[derive(Debug)]
pub struct ConvKernels {
    pub name: &'static str,
    pub source: fn(&'static str) -> Source,
    pub lacks: &'static [Backend],
    pub guess: f64,
    pub group_bytes: usize,
    /// The entry for taps and dilation, if one fits.
    pub entry: fn(usize, usize) -> Option<&'static str>,
    /// Whether a following SiLU fuses as post mode 3.
    pub silu: bool,
    /// Whether 1D bias + SiLU fuses as modes 4/5.
    pub bias_silu: bool,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kernels.name,
    source = (self.kernels.source)(self.entry),
    order = Order::PerConfig,
    sizes = [self.seqs, self.rows.most(), self.width, self.taps, self.dilation],
    work = self.rows.most() * self.width * self.taps * 2,
    guess = self.kernels.guess,
    emits = f32_only,
    accepts = conv_accepts,
    needs = conv_needs(self),
    launches = conv_launches,
    load = conv_load,
    load_key = load_key((
        (self.seqs, self.rows, self.width, self.taps, self.dilation),
        (self.w_bf16, self.keeping as u8, self.post_mode),
        (self.decode_max_rows, self.threads_override, self.kernels.name),
    )),
    commit = self.keeping.twin(|keeping| HandConv { keeping, ..*self }),
    no_spare,
)]
pub(crate) struct HandConv {
    pub(crate) seqs: usize,
    pub(crate) rows: Extent,
    pub(crate) width: usize,
    pub(crate) taps: usize,
    pub(crate) dilation: usize,
    pub(crate) w_bf16: bool,
    pub(crate) keeping: Keeping,
    pub(crate) entry: &'static str,
    pub(crate) post_mode: u32,
    pub(crate) post_scale: f32,
    pub(crate) decode_max_rows: usize,
    pub(crate) threads_override: Option<usize>,
    pub(crate) kernels: &'static ConvKernels,
}

fn conv_accepts(k: &HandConv, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == if k.w_bf16 { "bf16" } else { "f32" },
        2 | 3 => !form.narrow(),
        4 if k.post_mode == 5 => form.name() == "bf16",
        _ => form.name() == "f32",
    }
}

fn conv_threads(k: &HandConv) -> usize {
    k.threads_override
        .unwrap_or(CONV_THREADS[usize::from(k.rows.most() <= k.decode_max_rows)])
}

fn conv_needs(k: &HandConv) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: k.kernels.group_bytes,
        group_threads: conv_threads(k),
        compiler: true,
        lacks: k.kernels.lacks,
        ..Needs::default()
    }
}

fn conv_launches(k: &HandConv, step: &Step) -> Vec<Launch> {
    let threads = conv_threads(k);
    let make = |mode: usize, down: usize| {
        let mut args: Vec<Arg> = [0, 1, 2, 3, 5, 4].map(|i| step.read(i)).into();
        args.extend([step.out(), k.keeping.keep(step)]);
        args.extend([k.seqs, k.width, k.taps, k.dilation].map(Arg::count));
        args.push(Arg::size(k.keeping.rows(k.rows)));
        args.extend([mode, usize::from(k.w_bf16), k.post_mode as usize].map(Arg::count));
        args.extend([
            Arg::value(&k.post_scale),
            Arg::count(usize::from(k.keeping != Keeping::Peeks)),
        ]);
        let shape = Shape::Grid {
            across: (k.width / 4).div_ceil(threads),
            down,
            threads,
        };
        Launch { args, shape }
    };
    if k.rows.most() <= k.decode_max_rows {
        return vec![make(2, k.seqs)];
    }
    let scan = make(0, k.rows.most().div_ceil(CONV_ROWS));
    match k.keeping {
        Keeping::Commits => vec![make(1, k.seqs)],
        Keeping::Peeks => vec![scan],
        Keeping::Stores => vec![scan, make(1, k.seqs)],
    }
}

fn conv_load(k: &HandConv, _len: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let row_bytes = (4 * rows * k.width) as f64;
    let hist = (k.taps.saturating_sub(1) * k.dilation).max(1);
    let state_bytes = (4 * k.seqs * hist * k.width) as f64;
    let vec_w = (k.width / 4).max(1);
    let group = conv_threads(k);
    let is_scan = rows > k.decode_max_rows;
    if is_scan && k.keeping == Keeping::Commits {
        let mut load = Load {
            threads: k.seqs * vec_w,
            group,
            trips: hist as f64,
            reads: vec![state_bytes, (8 * rows) as f64],
            written: state_bytes,
            flight: 16.0,
            ..Load::default()
        };
        (load.trip.loads, load.trip.stores, load.trip.width) = (1.0, 1.0, 16.0);
        return Some(load);
    }
    let w_bytes = (if k.w_bf16 { 2 } else { 4 } * k.width * k.taps) as f64;
    let writes_state = k.keeping != Keeping::Peeks;
    let (mut reads, mut load) = (
        vec![row_bytes, w_bytes, state_bytes],
        Load {
            threads: if is_scan {
                rows.div_ceil(CONV_ROWS) * vec_w
            } else {
                k.seqs * vec_w
            },
            group,
            trips: if is_scan {
                CONV_ROWS.min(rows) as f64 + if writes_state { hist as f64 } else { 0.0 }
            } else {
                (rows / k.seqs.max(1)).max(1) as f64
            },
            written: row_bytes + if writes_state { state_bytes } else { 0.0 },
            flight: 64.0,
            ..Load::default()
        },
    );
    if k.post_mode == 2 {
        reads.push(row_bytes);
    } else if k.post_mode >= 4 {
        reads.push((if k.post_mode == 5 { 2 } else { 4 } * k.width) as f64);
    }
    if is_scan && writes_state {
        // Stores emits scan and commit launches.
        reads.extend([state_bytes, (8 * rows) as f64]);
        let (scan_tt, commit_tt) = (
            (load.threads * CONV_ROWS.min(rows)) as f64,
            (k.seqs * vec_w * hist) as f64,
        );
        let total_tt = load.threads as f64 * load.trips;
        load.trip.loads = (scan_tt * (1 + k.taps) as f64 + commit_tt) / total_tt;
        load.trip.stores = (scan_tt + commit_tt) / total_tt;
        load.trip.float = (scan_tt * (8 * k.taps) as f64) / total_tt;
    } else {
        load.trip.loads = (1 + k.taps) as f64;
        load.trip.stores = 1.0;
        load.trip.float = (8 * k.taps) as f64;
    }
    load.reads = reads;
    load.trip.width = 16.0;
    Some(load)
}

/// Matches `Scale(scale, Add(x, Conv(x, ...)))` where the add is unshared.
fn match_sconv(tree: &Tree, at: T) -> Option<(T, f32)> {
    let node = tree.node(at);
    let Term::Stage(Stage::Scale(scale)) = node.term else {
        return None;
    };
    let add_id = node.args[0];
    let &[a, b] = tree.inner(add_id, &Term::Stage(Stage::Add))? else {
        return None;
    };
    if node.form.name() != "f32" || tree.node(add_id).form.name() != "f32" {
        return None;
    }
    for (x, conv_id) in [(a, b), (b, a)] {
        let cn = tree.node(conv_id);
        if matches!(cn.term, Term::Op(Op::Conv(c)) if c.state.is_some())
            && cn.args.first().copied() == Some(x)
        {
            return Some((conv_id, scale));
        }
    }
    None
}

/// The conv, post mode, scale and residual ending at `at`.
fn conv_post(kernels: &ConvKernels, tree: &Tree, at: T) -> Option<(T, u32, f32, Option<T>)> {
    let node = tree.node(at);
    if kernels.silu
        && node.term == Term::Stage(Stage::Act(Act::Silu))
        && node.form.name() == "f32"
        && let [u] = node.args[..]
    {
        if matches!(tree.node(u).term, Term::Op(Op::Conv(_))) {
            return Some((u, 3, 1.0, None));
        }
        if kernels.bias_silu
            && tree.node(u).form.name() == "f32"
            && let Some(&[a, b]) = tree.inner(u, &Term::Stage(Stage::Add))
        {
            for (conv, bias) in [(a, b), (b, a)] {
                let (cn, bn) = (tree.node(conv), tree.node(bias));
                let mode = match bn.form.name() {
                    "f32" => 4,
                    "bf16" => 5,
                    _ => continue,
                };
                if matches!(cn.term, Term::Op(Op::Conv(c)) if c.state.is_some())
                    && bn.shape.len() == 1
                    && cn.shape.last() == Some(&bn.shape[0])
                {
                    return Some((conv, mode, 1.0, Some(bias)));
                }
            }
        }
    }
    if node.term == Term::Stage(Stage::Add) && node.form.name() == "f32" && node.args.len() == 2 {
        let [a, b] = [node.args[0], node.args[1]];
        for (res, s) in [(a, b), (b, a)] {
            if !tree.root(s)
                && tree.node(res).form.name() == "f32"
                && tree.elements(res) == tree.elements(at)
                && let Some((cid, sc)) = match_sconv(tree, s)
                && res != cid
            {
                return Some((cid, 2, sc, Some(res)));
            }
        }
        return None;
    }
    if let Some((cid, sc)) = match_sconv(tree, at) {
        return Some((cid, 1, sc, None));
    }
    matches!(node.term, Term::Op(Op::Conv(_))).then_some((at, 0, 1.0, None))
}

/// The stateful f32 conv ending at `at`, with `kernels`.
pub fn propose_conv(kernels: &'static ConvKernels, tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_conv_with(kernels, tree, at, |_| (16, None))
}

/// Stateful f32 conv with matched-site knob lookup.
pub fn propose_conv_with(
    kernels: &'static ConvKernels,
    tree: &Tree,
    at: T,
    tune: impl FnOnce(usize) -> (usize, Option<usize>),
) -> Option<Vec<Draft>> {
    let (conv_id, post_mode, post_scale, res_id) = conv_post(kernels, tree, at)?;
    let node = tree.node(conv_id);
    let Term::Op(Op::Conv(c)) = node.term else {
        return None;
    };
    let (idx, [x, w, slots, positions]) = (c.state?, node.args.as_slice().try_into().ok()?);
    let w_bf16 = match tree.node(w).form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    let (rows, width) = (tree.node(x).extents[0], *node.shape.last()?);
    let &[_, taps] = &tree.node(w).shape[..] else {
        return None;
    };
    let dilation = c.dilation as usize;
    if node.form.name() != "f32"
        || tree.node(x).form.name() != "f32"
        || width == 0
        || !width.is_multiple_of(4)
        || taps < 2
    {
        return None;
    }
    let (entry, seqs) = (
        (kernels.entry)(taps, dilation)?,
        *tree.fixed_kept(idx)?.first()?,
    );
    let (decode_max_rows, threads_override) = tune(rows.most());
    let conv = HandConv {
        seqs,
        rows,
        width,
        taps,
        dilation,
        w_bf16,
        keeping: tree.keeping(),
        entry,
        post_mode,
        post_scale,
        decode_max_rows,
        threads_override,
        kernels,
    };
    let reads = [
        Read::Node(x),
        Read::Node(w),
        Read::Node(slots),
        Read::Node(positions),
        Read::Node(res_id.unwrap_or(x)),
        Read::Kept(idx),
    ];
    Some(vec![Draft::new(conv, reads, rows.most() * width)])
}
