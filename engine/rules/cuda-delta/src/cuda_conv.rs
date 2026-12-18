//! Vectorized CUDA ragged causal convolution span rule.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use tessera_attention::conv::match_site;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Op, Order};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain};
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Keeping, Kernel, Launch, Load, Read, Shape, Source, Step, T, Term,
    Tree, load_key,
};

const KERNEL: &str = include_str!("cuda_conv.cu");
const SPAN_ROWS: usize = 65;
const MAX_HIST: usize = 16;
const DEFAULT_WARPS: usize = 2;
const DEFAULT_SPAN_BLK: usize = 8;
const MAX_SM_THREADS: usize = 1024;
const ROWS_THREADS: usize = 32;
const RTILE: usize = 16;
const ROWS_SMEM: usize = 576;

tessera_kernel_registry::knob_table! {
    kernel "conv_span_cuda" as SpanTune;
    span_rows = SPAN_ROWS, knob 1..=65;
    span_rows = 28, chip "sm_121";
    warps = DEFAULT_WARPS, knob 1..=16;
    rtile = RTILE, knob 4..=64;
    min_blocks, knob 1..=16, unset;
    fast_math = 1, knob 0..=1;
}

tessera_kernel_registry::knob_table! {
    kernel "conv_rows_cuda" as RowsTune;
    min_blocks, knob 1..=16, unset;
}

tessera_device::device_module!(
    pub cuda_conv_source,
    cuda_conv_source_with = Cuda("cuda_conv.kernel", KERNEL)
);

fn out_entry(span: bool, commit: bool, bf16: bool, dynamic: bool) -> &'static str {
    if !span && commit {
        return "cc_commit32";
    }
    match (span, bf16, dynamic) {
        (true, false, false) => "cc_span64_f32_s",
        (true, true, false) => "cc_span64_bf16_s",
        (true, false, true) => "cc_span64_f32_d",
        (true, true, true) => "cc_span64_bf16_d",
        (false, false, false) => "cc_rows32_f32_s",
        (false, true, false) => "cc_rows32_bf16_s",
        (false, false, true) => "cc_rows32_f32_d",
        (false, true, true) => "cc_rows32_bf16_d",
    }
}

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        n if n == F32_FORM.name() => Some(false),
        n if n == BF16_FORM.name() => Some(true),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed(if self.span { "conv_span_cuda" } else { "conv_rows_cuda" }),
    sizes = [
        self.seqs,
        self.rows.most(),
        self.width,
        self.taps,
        self.dilation,
        usize::from(self.dynamic),
        usize::from(self.post),
        usize::from(self.io_flags),
        self.rms_dim,
    ],
    work = self.rows.most() * self.width * self.taps,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, self.smem(), self.threads()),
    accepts = conv_accepts,
    emits = form_bf16(form) == Some(self.bf16(2)),
    source = conv_source(self),
    launches = conv_launches,
    load = conv_load,
    load_key = load_key((
        self.span,
        (self.keeping == Keeping::Commits, self.keeping == Keeping::Peeks),
        self.seqs,
        self.rows,
        self.width,
        self.taps,
        self.dilation,
        self.dynamic,
        (self.post, self.rms_dim, self.eps.to_bits()),
        self.w_form.name(),
        self.io_flags,
        (self.warps, self.rtile, self.min_blocks, self.fast_math),
    )),
    commit = self.keeping.twin(|keeping| CudaConv { keeping, ..*self }),
    no_spare,
    pdl,
)]
struct CudaConv {
    span: bool,
    seqs: usize,
    rows: Extent,
    width: usize,
    taps: usize,
    dilation: usize,
    dynamic: bool,
    post: u8,
    rms_dim: usize,
    eps: f32,
    scale: f32,
    keeping: Keeping,
    w_form: &'static dyn Stored,
    /// Bitmask: bit0=x_bf16, bit1=res_bf16, bit2=out_bf16, bits3..5=mid_flags.
    io_flags: u8,
    warps: usize,
    rtile: usize,
    min_blocks: Option<u32>,
    fast_math: bool,
}

impl CudaConv {
    fn bf16(&self, bit: u8) -> bool {
        (self.io_flags & (1 << bit)) != 0
    }

    fn threads(&self) -> usize {
        if self.span {
            self.warps * 32
        } else {
            ROWS_THREADS
        }
    }

    fn smem(&self) -> usize {
        if self.span {
            (self.rtile * (MAX_HIST + 3) + self.warps + 1) * 4
        } else {
            ROWS_SMEM
        }
    }
}

type SpanEntryMap = Mutex<HashMap<(&'static str, usize, usize, bool, bool), &'static str>>;

fn custom_entry(
    base: &'static str,
    warps: usize,
    rtile: usize,
    rms: bool,
    io_abi: bool,
) -> &'static str {
    static NAMES: OnceLock<SpanEntryMap> = OnceLock::new();
    let mut map = NAMES.get_or_init(Default::default).lock().unwrap();
    map.entry((base, warps, rtile, rms, io_abi))
        .or_insert_with(|| {
            let mut s = base.to_string();
            if warps != 0 {
                s.push_str(&format!("_w{warps}_r{rtile}"));
            }
            if rms {
                s.push_str("_rms");
            }
            if io_abi {
                s.push_str("_io");
            }
            Box::leak(s.into_boxed_str())
        })
}

fn conv_source(k: &CudaConv) -> Source {
    let commit = !k.span && k.keeping == Keeping::Commits;
    let base = out_entry(k.span, commit, k.w_form.name() == "bf16", k.dynamic);
    let custom_geom = k.span && (k.warps != DEFAULT_WARPS || k.rtile != RTILE);
    let rms = k.span && k.post == 5;
    let io_abi = if commit {
        k.bf16(0)
    } else {
        k.io_flags != 0 || k.post >= 3
    };
    let entry = if custom_geom || rms || io_abi {
        custom_entry(
            base,
            if custom_geom { k.warps } else { 0 },
            if custom_geom { k.rtile } else { 0 },
            rms,
            io_abi,
        )
    } else {
        base
    };
    let mut defs = Vec::new();
    if io_abi {
        defs.push(("CC_IO_ABI", 1));
    }
    if rms {
        defs.push(("CC_POST_RMS", 1));
    }
    if custom_geom {
        defs.push(("CC_SPAN_CUSTOM", 1));
        defs.push(("CC_SPAN_WARPS", k.warps));
        defs.push(("CC_SPAN_RTILE", k.rtile));
    }
    if let Some(mb) = k.min_blocks {
        let name = if k.span { "CC_SPAN_BLK" } else { "CC_ROWS_BLK" };
        defs.push((name, mb as usize));
    }
    if !k.fast_math {
        defs.push(("CC_FAST_MATH", 0));
    }
    cuda_conv_source_with(entry, defs)
}

fn conv_accepts(k: &CudaConv, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.bf16(0)),
        1 => form.name() == k.w_form.name(),
        2 | 3 => !form.narrow(),
        4 if k.post == 2 || k.post == 3 => form_bf16(form) == Some(k.bf16(1)),
        _ => form.name() == F32_FORM.name(),
    }
}

fn conv_load(k: &CudaConv, _: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let threads = k.threads();
    let smem = k.smem();
    let c_blocks = k.width.div_ceil(threads * 4);
    let (groups, trips) = if k.span {
        (rows.div_ceil(k.rtile) * c_blocks, k.rtile as f64)
    } else if rows == 1 {
        (c_blocks, 1.0)
    } else {
        (k.seqs * c_blocks, rows.div_ceil(k.seqs.max(1)) as f64)
    };
    let byte_w = |bit| if k.bf16(bit) { 2 } else { 4 };
    let x_bytes = (byte_w(0) * rows * k.width) as f64;
    let out_bytes = (byte_w(2) * rows * k.width) as f64;
    let w_elems = if k.dynamic { rows } else { 1 } * k.width * k.taps;
    let mut reads = vec![x_bytes, k.w_form.bytes(w_elems) as f64];
    if k.post == 2 || k.post == 3 {
        reads.push((byte_w(1) * rows * k.width) as f64);
    }
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips,
        reads,
        written: out_bytes,
        flight: 1024.0,
        group_bytes: smem as f64,
        ..Load::default()
    })
}

fn conv_launches(k: &CudaConv, step: &Step) -> Vec<Launch> {
    let rows = k.keeping.rows(k.rows);
    let state = step.read(step.reads.len() - 1);
    let grid = |across, threads| Shape::Grid {
        across,
        down: 1,
        threads,
    };
    if !k.span && k.keeping == Keeping::Commits {
        let c_blocks = k.width.div_ceil(ROWS_THREADS * 4);
        let across = c_blocks * if rows.most() == 1 { 1 } else { k.seqs };
        let hist = ((k.taps - 1) * k.dilation) | (usize::from(k.bf16(0)) << 8);
        let args = vec![
            step.read(0),
            step.read(2),
            step.read(3),
            state,
            k.keeping.keep(step),
            Arg::size(rows),
            Arg::count(k.seqs),
            Arg::count(k.width),
            Arg::count(hist),
        ];
        return vec![Launch {
            args,
            shape: grid(across, ROWS_THREADS),
        }];
    }
    let res = if k.post == 2 || k.post == 3 {
        step.read(4)
    } else {
        step.read(0)
    };
    let post_arg = usize::from(k.post) | (usize::from(k.io_flags) << 8) | (k.rms_dim << 16);
    let mut base = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        res,
        state,
        step.out(),
        k.keeping.keep(step),
        Arg::value(&k.scale),
        Arg::size(rows),
        Arg::count(k.seqs),
        Arg::count(k.width),
        Arg::count(k.taps),
        Arg::count(k.dilation),
        Arg::count(post_arg),
    ];
    if !k.span {
        // Mode 1 skips state writes on Peeks.
        let c_blocks = k.width.div_ceil(ROWS_THREADS * 4);
        let across = c_blocks * if rows.most() == 1 { 1 } else { k.seqs };
        base.push(Arg::count(usize::from(k.keeping == Keeping::Peeks)));
        return vec![Launch {
            args: base,
            shape: grid(across, ROWS_THREADS),
        }];
    }
    let threads = k.threads();
    let c_blocks = k.width.div_ceil(threads * 4);
    let mut state_args = base.clone();
    base.push(Arg::count(0));
    state_args.push(Arg::count(1));
    if k.post == 5 {
        base.push(Arg::value(&k.eps));
        state_args.push(Arg::value(&k.eps));
    }
    let out = Launch {
        args: base,
        shape: grid(rows.most().div_ceil(k.rtile) * c_blocks, threads),
    };
    let st = Launch {
        args: state_args,
        shape: grid(k.seqs * c_blocks, threads),
    };
    match k.keeping {
        Keeping::Commits => vec![st],
        Keeping::Peeks => vec![out],
        Keeping::Stores => vec![out, st],
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = match_site(tree, at)?;
    let node = tree.node(site.conv);
    let Term::Op(Op::Conv(c)) = node.term else {
        return None;
    };
    let idx = c.state?;
    let [x, w, slots, positions] = node.args[..] else {
        return None;
    };
    let rows = tree.node(x).extents[0];
    let width = *node.shape.last()?;
    let (taps, dilation) = (*tree.node(w).shape.last()?, c.dilation as usize);
    let hist = taps.checked_sub(1)? * dilation;
    let w_form = plain(tree.node(w).form);
    if rows.most() == 0
        || !matches!(w_form.name(), "f32" | "bf16")
        || !width.is_multiple_of(4)
        || hist == 0
        || hist > MAX_HIST
        || taps > MAX_HIST
    {
        return None;
    }
    let target = tessera_attention::plan_target(tree, rows.most());
    let span_tune = SpanTune::at(&tree.knobs, target);
    let span = rows.most() >= span_tune.span_rows();
    if site.post == 5 && (!span || !width.is_multiple_of(128)) {
        return None;
    }
    let x_bf16 = form_bf16(tree.node(x).form)?;
    let out_bf16 = form_bf16(tree.node(at).form)?;
    let res_bf16 = site
        .res
        .map_or(Some(false), |r| form_bf16(tree.node(r).form))?;
    let io_flags = u8::from(x_bf16)
        | (u8::from(res_bf16) << 1)
        | (u8::from(out_bf16) << 2)
        | (site.mid_flags << 3);
    let seqs = *tree.fixed_kept(idx)?.first()?;
    let dynamic = tree.node(w).shape.len() > 2;
    // Yield single-row F32 static-weight silu(conv) to conv_silu_rms_cuda.
    if rows.most() == 1
        && site.post == 4
        && !dynamic
        && io_flags == 0
        && node.shape.len() == 2
        && tree.node(w).shape == [width, taps]
    {
        return None;
    }
    let mut reads = vec![
        Read::Node(x),
        Read::Node(w),
        Read::Node(slots),
        Read::Node(positions),
    ];
    if let Some(res) = site.res {
        reads.push(Read::Node(res));
    }
    reads.push(Read::Kept(idx));
    let warps = if span { span_tune.warps() } else { 1 };
    let rtile = if span { span_tune.rtile() } else { RTILE };
    let max_blk = (MAX_SM_THREADS / if span { warps * 32 } else { ROWS_THREADS }).max(1);
    let req_blk = if span {
        span_tune.min_blocks()
    } else {
        RowsTune::at(&tree.knobs, target).min_blocks()
    };
    if req_blk.is_some_and(|mb| mb > max_blk) {
        return None;
    }
    let min_blocks = req_blk
        .map(|mb| mb as u32)
        .or_else(|| (span && DEFAULT_SPAN_BLK > max_blk).then_some(max_blk as u32));
    let k = CudaConv {
        span,
        seqs,
        rows,
        width,
        taps,
        dilation,
        dynamic,
        post: site.post,
        rms_dim: site.rms_dim,
        eps: site.eps,
        scale: site.scale,
        keeping: tree.keeping(),
        w_form,
        io_flags,
        warps,
        rtile,
        min_blocks,
        fast_math: span_tune.fast_math() != 0,
    };
    Some(vec![Draft::new(k, reads, rows.most() * width)])
}

cuda_rule!("conv_span_cuda", propose);
