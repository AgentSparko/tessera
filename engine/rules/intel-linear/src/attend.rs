//! Intel Xe2 XMX FlashAttention-2 prefill and split-KV decode rules.

use tessera_codegen::kept::{Dense, Layout};
use tessera_device::f32_only;
use tessera_graph::{Mask, Op, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Backend, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term,
    Tree,
};

const COMMON: &str = include_str!("common.kernel");
const SOURCE: &str = include_str!("attend.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
const GUESS: f64 = 1.0e-12;
const THREADS: usize = 128;
const BQ: usize = 16;
const BK: usize = 64;

tessera_kernel_registry::knob_table! {
    kernel "intel_attn";
    splits, knob 1..=64, unset;
    split_goal, knob 1..=256, dynamic;
    split_min_keys = 256, knob 64..=4096;
    prefill_min_rows = 16, knob 1..=64;
    kpf = 0, knob 0..=4;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KvFmt {
    F32,
    Bf16,
    F16,
    Fp8,
}

impl KvFmt {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "f32" => Some(Self::F32),
            "bf16" => Some(Self::Bf16),
            "f16" => Some(Self::F16),
            "fp8" => Some(Self::Fp8),
            _ => None,
        }
    }

    fn tag(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Fp8 => "fp8",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct KeptInfo {
    layout: &'static dyn Layout,
    mode: usize,
    param: usize,
    shift: usize,
    mask: usize,
}

impl KeptInfo {
    fn resolve(tree: &Tree, k: T, v: T, most: usize) -> Option<Self> {
        let (layout, context): (&'static dyn Layout, usize) =
            if let Term::Op(Op::Append(ki)) = tree.node(k).term {
                let Term::Op(Op::Append(vi)) = tree.node(v).term else {
                    return None;
                };
                let (_, kl, kc) = tree.kept_layout(ki)?;
                let (_, vl, vc) = tree.kept_layout(vi)?;
                if kl != vl || kc != vc {
                    return None;
                }
                (kl, kc)
            } else if matches!(tree.node(v).term, Term::Op(Op::Append(_))) {
                return None;
            } else {
                (&Dense, most)
            };
        if let Some(page) = layout.page() {
            if !page.is_power_of_two() {
                return None;
            }
            Some(Self {
                layout,
                mode: 1,
                param: context.div_ceil(page),
                shift: page.trailing_zeros() as usize,
                mask: page - 1,
            })
        } else if layout.name() == "dense" {
            Some(Self {
                layout,
                mode: 0,
                param: context,
                shift: 0,
                mask: 0,
            })
        } else {
            None
        }
    }
}

type AttnCache = std::sync::Mutex<
    std::collections::HashMap<(bool, usize, u8, usize), (&'static str, &'static str)>,
>;

fn attn_source(prefill: bool, width: usize, fmt: KvFmt, kpf: usize) -> Source {
    // Cache one specialized source per (mode, width, kv_fmt, kpf).
    static CACHE: std::sync::OnceLock<AttnCache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let kpf = if prefill { 0 } else { kpf.min(4) };
    let key = (prefill, width, fmt as u8, kpf);
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let (text, entry) = *guard.entry(key).or_insert_with(|| {
        let kind = if prefill { "pf" } else { "dec" };
        let suffix = if prefill { String::new() } else { format!("_k{kpf}") };
        let entry: &'static str = Box::leak(
            format!("intel_attn_{kind}_{width}_{}{suffix}", fmt.tag()).into_boxed_str(),
        );
        let mode_def = if prefill { "IA_PREFILL" } else { "IA_DECODE" };
        let kpf_def = if prefill { String::new() } else { format!("#define IA_KPF {kpf}u\n") };
        let prefix = format!(
            "#define {mode_def} 1\n#define IA_D {width}u\n#define IA_FMT {}u\n{kpf_def}#define INTEL_ATTN_ENTRY {entry}\n",
            fmt as u8,
        );
        let full = Box::leak(format!("{prefix}{COMMON}{SOURCE}").into_boxed_str());
        (full, entry)
    });
    Source::only(Backend::Intel, text, entry)
}

fn reduce_source() -> Source {
    static TEXT: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    let full = *TEXT.get_or_init(|| {
        Box::leak(format!("#define IA_REDUCE 1\n{COMMON}{SOURCE}").into_boxed_str())
    });
    Source::only(Backend::Intel, full, "intel_attn_reduce")
}

fn choose_splits(tune: Tune<'_>, base_groups: usize, max_keys: usize) -> usize {
    let cap = (max_keys / 128).clamp(1, 64);
    if let Some(forced) = tune.splits() {
        return forced.clamp(1, cap);
    }
    if max_keys < tune.split_min_keys() {
        return 1;
    }
    let want = tune.split_goal(|| if max_keys >= 4096 { 128 } else { 64 });
    want.div_ceil(base_groups.max(1)).clamp(1, cap)
}

fn smem_bytes(prefill: bool, width: usize) -> usize {
    if prefill {
        (BQ * width + BK * width + BQ * BK) * 2 + BQ * BK * 4 + BQ * 16
    } else {
        8 * width * 4 + 64
    }
}

#[derive(Clone, Copy, Debug)]
struct AttnSpec {
    seqs: usize,
    rows: usize,
    keys: Extent,
    heads: usize,
    kv_heads: usize,
    width: usize,
    scale: f32,
    kept: KeptInfo,
    kv_form: &'static dyn Stored,
    fmt: KvFmt,
    prefill: bool,
    splits: usize,
    kpf: usize,
}

/// Intel Xe2 FlashAttention-2 prefill and split-KV decode kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.0.prefill { "intel_attn_pf" } else { "intel_attn_dec" },
    sizes = [self.0.rows, self.0.keys.most(), self.0.heads, self.0.width],
    work = self.0.rows * self.0.heads * self.0.keys.most() * self.0.width,
    guess = GUESS,
    accepts = attn_accepts,
    emits = f32_only,
    needs = attn_needs(&self.0),
    order = Order::PerConfig,
    source = attn_source(self.0.prefill, self.0.width, self.0.fmt, self.0.kpf),
    launches = attn_launches,
    load = attn_load,
)]
struct IntelAttn(AttnSpec);

fn attn_accepts(k: &IntelAttn, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 | 2 => form.name() == k.0.kv_form.name(),
        _ => !form.narrow(),
    }
}

fn attn_needs(s: &AttnSpec) -> Needs {
    Needs {
        lanes: 0,
        group_bytes: smem_bytes(s.prefill, s.width),
        group_threads: THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        bf16_tile: s.prefill,
        ..Needs::default()
    }
}

fn attn_load(k: &IntelAttn, _: usize) -> Option<Load> {
    let s = &k.0;
    let keys = s.keys.most().max(1) as f64;
    let kv_eb = s.kv_form.element_bytes();
    if s.prefill {
        let blocks = s.rows.div_ceil(BQ);
        let groups = blocks * s.heads;
        let kv_bytes = 2.0 * kv_eb * keys * (s.kv_heads * s.width) as f64 * blocks as f64;
        Some(Load {
            threads: groups * THREADS,
            group: THREADS,
            trips: (keys / BK as f64).max(1.0),
            reads: vec![(4 * s.rows * s.heads * s.width) as f64, kv_bytes],
            written: (4 * s.rows * s.heads * s.width) as f64,
            flight: 256.0,
            group_bytes: smem_bytes(true, s.width) as f64,
            ..Load::default()
        })
    } else {
        let groups = s.rows * s.kv_heads * s.splits;
        let kv_bytes = 2.0 * kv_eb * keys * (s.kv_heads * s.width) as f64 * s.rows as f64;
        Some(Load {
            threads: groups * THREADS,
            group: THREADS,
            trips: (keys / (8 * s.splits) as f64).max(1.0),
            reads: vec![(4 * s.rows * s.heads * s.width) as f64, kv_bytes],
            written: (4 * s.rows * s.heads * s.splits * (s.width + 2)) as f64,
            flight: 256.0,
            group_bytes: smem_bytes(false, s.width) as f64,
            ..Load::default()
        })
    }
}

fn attn_launches(k: &IntelAttn, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let kept = &s.kept;
    let mut args = Vec::with_capacity(18);
    for i in 0..5 {
        args.push(step.read(i));
    }
    let table = step.kept(kept.layout).into_iter().next();
    args.push(table.unwrap_or_else(|| step.read(3)));
    args.push(step.out());
    args.push(Arg::value(&s.scale));
    args.push(Arg::count(s.rows));
    args.push(Arg::size(s.keys));
    for v in [
        s.heads, s.kv_heads, s.splits, kept.mode, kept.param, kept.shift, kept.mask, s.seqs,
    ] {
        args.push(Arg::count(v));
    }
    let groups = match s.prefill {
        true => s.rows.div_ceil(BQ) * s.heads,
        false => s.rows * s.kv_heads * s.splits,
    };
    vec![Launch {
        args,
        shape: Shape::grid((groups, 1), THREADS),
    }]
}

/// Merge split-KV partial softmax outputs on Intel Xe2.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "intel_attn_reduce",
    source = reduce_source(),
    order = Order::PerConfig,
    sizes = [self.rows * self.heads, self.splits, self.width],
    work = self.rows * self.heads * self.splits * self.width,
    guess = GUESS,
    emits = f32_only,
    accepts = reduce_accepts,
    needs = Needs {
        lacks: INTEL_LACKS,
        compiler: true,
        group_threads: THREADS,
        ..Needs::default()
    },
    load = reduce_load,
    launches = reduce_launches,
)]
struct IntelAttnReduce {
    rows: usize,
    heads: usize,
    splits: usize,
    width: usize,
}

fn reduce_accepts(_: &IntelAttnReduce, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn reduce_load(r: &IntelAttnReduce, _: usize) -> Option<Load> {
    let lists = r.rows * r.heads;
    Some(Load {
        threads: lists * THREADS,
        group: THREADS,
        trips: r.splits as f64,
        reads: vec![(4 * lists * r.splits * (r.width + 2)) as f64],
        written: (4 * lists * r.width) as f64,
        flight: 128.0,
        ..Load::default()
    })
}

fn reduce_launches(r: &IntelAttnReduce, step: &Step) -> Vec<Launch> {
    let lists = r.rows * r.heads;
    vec![Launch {
        args: vec![
            step.read(0),
            step.out(),
            Arg::count(lists),
            Arg::count(r.splits),
            Arg::count(r.width),
        ],
        shape: Shape::grid((lists, 1), THREADS),
    }]
}

fn propose_intel_attn(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    if !a.ragged
        || a.tree
        || a.picked
        || a.sinks
        || a.rel_bias
        || a.slot_bias
        || a.mask != Mask::Causal
        || node.form.name() != "f32"
    {
        return None;
    }
    let (q, k, v, slots, positions) = (
        node.args[0],
        node.args[1],
        node.args[2],
        node.args[3],
        node.args[4],
    );
    let kv_form = tree.node(k).form;
    if tree.node(q).form.name() != "f32" || tree.node(v).form.name() != kv_form.name() {
        return None;
    }
    let fmt = KvFmt::from_name(kv_form.name())?;
    let (&[rows, heads, width], &[seqs, most, kv_heads, _]) =
        (&tree.node(q).shape[..], &tree.node(k).shape[..])
    else {
        return None;
    };
    if !matches!(width, 64 | 128 | 256)
        || tree.node(v).shape.last() != Some(&width)
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
    {
        return None;
    }
    let kept = KeptInfo::resolve(tree, k, v, most)?;
    let tune = Tune::at(&tree.knobs, tessera_lower::plan_target(tree, rows));
    let prefill = rows >= tune.prefill_min_rows();
    let keys = tree.node(k).extents[1];
    let splits = if prefill {
        1
    } else {
        choose_splits(tune, rows * kv_heads, keys.most())
    };
    let kpf = if prefill { 0 } else { tune.kpf().min(4) };
    let spec = AttnSpec {
        seqs,
        rows,
        keys,
        heads,
        kv_heads,
        width,
        scale: a.scale,
        kept,
        kv_form,
        fmt,
        prefill,
        splits,
        kpf,
    };
    let out_len = rows * heads * width;
    if splits == 1 {
        return Some(vec![Draft::new(
            IntelAttn(spec),
            [q, k, v, slots, positions],
            out_len,
        )]);
    }
    let part_len = rows * heads * splits * (width + 2);
    let reduce = IntelAttnReduce {
        rows,
        heads,
        splits,
        width,
    };
    Some(vec![
        Draft::new(
            IntelAttn(spec),
            [
                Read::Node(q),
                Read::Node(k),
                Read::Node(v),
                Read::Node(slots),
                Read::Node(positions),
            ],
            part_len,
        ),
        Draft::new(reduce, [Read::Draft(0)], out_len),
    ])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_attn", propose_intel_attn);
