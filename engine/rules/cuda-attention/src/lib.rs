//! Tensor-Core MLA, GQA, and Lightning Indexer rules for CUDA.

#[cfg(test)]
mod attend_test;
mod delta_dec;
mod flash512;
mod flash_mma;
mod flash_mma512;
mod gqa512;
mod group_index;
mod split_q;
mod stage;
#[cfg(test)]
mod stage_test;
mod tune;

pub use stage::{KeptSpan, kept_stride, page_shift, parse_span};
use stage::{StageHost, kept_context};
pub use tune::wave_splits;

use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{Act, DType, Op, Order, Select, Stage, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term,
    Tree,
};

pub const MLA_COMMON_CUH: &str = include_str!("mla_common.cuh");
const KERNEL: &str = concat!(include_str!("mla.cu"), "\n", include_str!("indexer.cu"));
const KERNEL64: &str = include_str!("mla64.cu");
const MLA_WIDTH: usize = 576;
const MLA_LATENT: usize = 512;
const MLA64_SMEM: usize = 75_664;
const MLA64_KV3_SMEM: usize = 94_096;
const MLA64_MR_SMEM: usize = 100_240;
const GQA_WIDTH: usize = 128;
const RING_SHIFT: usize = 32;
const MLA_I4_32_ENTRY: &str = "tessera_mla_attend_int4_32_v512";
const MLA_NOPE_I4_32_ENTRY: &str = "tessera_mla_attend_nope_int4_32_v512";

fn is_i4_32(entry: &str) -> bool {
    matches!(entry, MLA_I4_32_ENTRY | MLA_NOPE_I4_32_ENTRY)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum AttendKind {
    Mla,
    MlaNoPe,
    Mla64,
    Mla64NoPe,
    Gqa,
}

impl AttendKind {
    fn is_mla(self) -> bool {
        matches!(
            self,
            Self::Mla | Self::MlaNoPe | Self::Mla64 | Self::Mla64NoPe
        )
    }

    fn width(self) -> usize {
        match self {
            Self::Mla | Self::Mla64 => MLA_WIDTH,
            Self::MlaNoPe | Self::Mla64NoPe => MLA_LATENT,
            Self::Gqa => GQA_WIDTH,
        }
    }

    fn smem(self) -> usize {
        match self {
            Self::Mla | Self::MlaNoPe => 47_104,
            Self::Mla64 | Self::Mla64NoPe => 0,
            Self::Gqa => 18_432,
        }
    }

    fn is_wide(self) -> bool {
        matches!(self, Self::Mla64 | Self::Mla64NoPe)
    }

    fn dynamic_smem(self) -> usize {
        if self.is_wide() { MLA64_SMEM } else { 0 }
    }

    fn threads(self) -> usize {
        match self {
            Self::Mla | Self::MlaNoPe => 256,
            Self::Mla64 | Self::Mla64NoPe => 512,
            Self::Gqa => 128,
        }
    }

    fn tile_keys(self) -> usize {
        if self.is_mla() { 32 } else { 16 }
    }

    fn row_groups(self, rows: usize, heads: usize, kv_heads: usize, kv_form: &dyn Stored) -> usize {
        let gqa = heads / kv_heads;
        match self {
            Self::Gqa if gqa <= 8 && kv_form.name() != "f32" => rows.div_ceil(16 / gqa),
            Self::Mla64 | Self::Mla64NoPe if matches!(heads, 16 | 32) => rows.div_ceil(64 / heads),
            _ => rows,
        }
    }

    fn names(self) -> (&'static str, &'static str, &'static str) {
        let red = ("fast_mla_reduce", "tessera_mla_reduce");
        match self {
            Self::Mla | Self::MlaNoPe => ("fast_mla_attend", red.0, red.1),
            Self::Mla64 | Self::Mla64NoPe => ("fast_mla_attend_64", red.0, red.1),
            Self::Gqa => ("fast_gqa_attend", "fast_gqa_reduce", "tessera_gqa_reduce"),
        }
    }
}

const LOCAL: &[(&str, &str)] = &[("mla_common.cuh", MLA_COMMON_CUH)];

tessera_device::device_module!(mla_source = Cuda("mla.cu", KERNEL, LOCAL));
tessera_device::device_module!(mla64_source = Cuda("mla64.cu", KERNEL64, LOCAL));

fn attend_entry(
    entry: &'static str,
    wide: bool,
    defs: impl IntoIterator<Item = (&'static str, usize)>,
) -> Source {
    let base = if wide { mla64_source() } else { mla_source() };
    let text = tessera_device::cuda_prefixed(base, defs);
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

pub fn plain_io(form: &dyn Stored) -> bool {
    matches!(form.name(), "f32" | "bf16")
}

pub fn io_match(bf16: bool, form: &dyn Stored) -> bool {
    form.name() == if bf16 { "bf16" } else { "f32" }
}

fn attend_source(k: &SplitAttend) -> Source {
    let mut defs = Vec::new();
    if let Some(v) = k.min_blocks {
        let name = match k.kind {
            AttendKind::Mla | AttendKind::MlaNoPe => "MLA_MIN_BLOCKS",
            AttendKind::Mla64 | AttendKind::Mla64NoPe => "MLA64_MIN_BLOCKS",
            AttendKind::Gqa => "GQA_MIN_BLOCKS",
        };
        defs.push((name, v as usize));
    }
    if k.kind.is_wide() && matches!(k.heads, 16 | 32) {
        defs.push(("MLA64_MULTI_ROW", 64 / k.heads));
    } else if k.is_kv3() {
        defs.push(("MLA64_KV3", 1));
    }
    let flags = [
        (k.rot_q, "MLA_ROT_Q"),
        (k.rot_out, "MLA_ROT_OUT"),
        (k.fp8_db, "MLA_FP8_DB"),
        (k.kv_l1, "ATTN_CP_CA"),
    ];
    defs.extend(flags.into_iter().filter(|f| f.0).map(|(_, n)| (n, 1)));
    let io = io_defs(defs, k.x_bf16, k.y_bf16, false);
    attend_entry(k.entry, k.kind.is_wide(), io)
}

/// Grouped-Q split-K MLA or GQA over KV.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.names().0,
    sizes = [self.rows, self.heads, self.kv_heads, self.keys.most(), self.picks, self.splits],
    work = self.rows * self.heads * self.picks * self.kind.width(),
    accepts = attend_accepts,
    emits = attend_emits,
    needs = attend_needs(self),
    order = Order::PerConfig,
    source = attend_source(self),
    launches = attend_launches,
    load = attend_load, load_key = tessera_lower::load_key(((self.kind, self.rows, self.heads, self.kv_heads, self.out_width, self.keys), (self.context, self.kept.name(), self.picks, self.from_list, self.has_sinks), (self.scale.to_bits(), self.window, self.splits, self.min_blocks, self.kv_form.name(), self.entry, self.stage.is_some(), self.q_split), (self.x_bf16, self.y_bf16, self.rot_q, self.rot_out, self.fp8_db, self.kv_l1))),
    unproven,
)]
struct SplitAttend {
    kind: AttendKind,
    rows: usize,
    heads: usize,
    kv_heads: usize,
    out_width: usize,
    keys: Extent,
    context: usize,
    kept: &'static dyn Layout,
    picks: usize,
    from_list: bool,
    has_sinks: bool,
    scale: f32,
    window: (usize, usize),
    splits: usize,
    min_blocks: Option<u32>,
    x_bf16: bool,
    y_bf16: bool,
    rot_q: bool,
    rot_out: bool,
    fp8_db: bool,
    kv_l1: bool,
    kv_form: &'static dyn Stored,
    entry: &'static str,
    stage: Option<(usize, usize)>,
    q_split: Option<(bool, bool)>,
}

impl SplitAttend {
    fn is_kv3(&self) -> bool {
        self.kind.is_wide()
            && !matches!(self.heads, 16 | 32)
            && self.from_list
            && self.out_width == MLA_LATENT
            && self.kv_form.name() == "bf16"
    }

    fn threads(&self) -> usize {
        if is_i4_32(self.entry) {
            512
        } else {
            self.kind.threads()
        }
    }

    fn hgroups(&self) -> usize {
        match self.kind {
            AttendKind::Mla | AttendKind::MlaNoPe if is_i4_32(self.entry) => self.heads / 32,
            AttendKind::Mla | AttendKind::MlaNoPe => self.heads.div_ceil(16),
            AttendKind::Mla64 | AttendKind::Mla64NoPe => (self.heads / 64).max(1),
            AttendKind::Gqa => self.kv_heads * (self.heads / self.kv_heads).div_ceil(16),
        }
    }

    fn stride(&self) -> usize {
        self.out_width + 4
    }
}

fn attend_accepts(k: &SplitAttend, input: usize, form: &dyn Stored) -> bool {
    match (k.kind, input) {
        (_, 0) => io_match(k.x_bf16, form),
        (_, 5) => io_match(!k.has_sinks && k.x_bf16, form),
        (kind, 1) if kind.is_mla() => form.name() == k.kv_form.name(),
        (AttendKind::Gqa, 1 | 2) => form.name() == k.kv_form.name(),
        (kind, 6) if kind.is_mla() && k.stage.is_some() => matches!(form.name(), "f32" | "u32"),
        (kind, 6 | 7) if kind.is_mla() => io_match(k.x_bf16, form),
        _ => form.name() == "u32",
    }
}

fn attend_emits(k: &SplitAttend, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn attend_needs(k: &SplitAttend) -> Needs {
    let dynamic_shared = if k.kind.is_wide() && matches!(k.heads, 16 | 32) {
        MLA64_MR_SMEM
    } else if k.is_kv3() {
        MLA64_KV3_SMEM
    } else {
        k.kind.dynamic_smem()
    };
    let smem = if k.fp8_db { 47_984 } else { k.kind.smem() };
    Needs {
        dynamic_shared,
        fp16_tile: true,
        mxfp8_tile: is_i4_32(k.entry),
        ..needs(Backend::Cuda, smem, k.threads())
    }
}

fn attend_load(k: &SplitAttend, _: usize) -> Option<Load> {
    let (w, threads) = (k.kind.width(), k.threads());
    let r_groups = k.kind.row_groups(k.rows, k.heads, k.kv_heads, k.kv_form);
    let groups = r_groups * k.hgroups() * k.splits;
    let seen = k.picks.min(k.keys.most()).max(1);
    let (q_elem, y_elem) = (if k.x_bf16 { 2 } else { 4 }, if k.y_bf16 { 2 } else { 4 });
    let q_bytes = (q_elem * k.rows * k.heads * w) as f64;
    let kv_mul = if k.kind.is_mla() {
        k.hgroups()
    } else {
        2 * (k.heads / k.kv_heads).div_ceil(16)
    };
    let kv_bytes = (kv_mul * k.kv_form.bytes(r_groups * seen * k.kv_heads * w)) as f64;
    let out_stride = if k.splits == 1 {
        k.out_width
    } else {
        k.splits * k.stride()
    };
    let out_bytes = (y_elem * k.rows * k.heads * out_stride) as f64;
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: seen.div_ceil(k.kind.tile_keys() * k.splits) as f64,
        reads: vec![kv_bytes, q_bytes],
        written: out_bytes,
        flight: 1024.0,
        ..Load::default()
    })
}

fn attend_launches(k: &SplitAttend, step: &Step) -> Vec<Launch> {
    let r_groups = k.kind.row_groups(k.rows, k.heads, k.kv_heads, k.kv_form);
    let shape = Shape::Grid {
        across: k.splits,
        down: r_groups * k.hgroups(),
        threads: k.threads(),
    };
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.out(),
        Arg::value(&k.scale),
        Arg::count(k.rows),
        Arg::size(k.keys),
        Arg::count(k.context),
        Arg::count(k.heads),
    ];
    if k.kind.is_mla() {
        args.push(Arg::count(k.picks));
        args.push(Arg::count(usize::from(k.from_list)));
    } else {
        args.push(Arg::count(k.kv_heads));
    }
    let page_shift = page_shift(k.kept);
    let table = step
        .kept_for(k.kept, k.kind == AttendKind::Gqa)
        .unwrap_or_else(|| step.read(3));
    args.extend([
        Arg::count(k.window.0),
        Arg::count(k.window.1),
        Arg::count(k.splits),
        table,
        Arg::count(page_shift),
        Arg::count(usize::from(k.has_sinks)),
    ]);
    if k.kind.is_mla() {
        args.push(Arg::KeptHost(step.reads[1]));
        let (buf, ids_off, kv_off) = match k.stage {
            Some((io, ko)) => (step.read(6), io, ko),
            None => (step.read(3), 0, 0),
        };
        args.extend([buf, Arg::count(ids_off), Arg::count(kv_off)]);
        split_q::push_args(
            &mut args,
            k.rows,
            k.heads,
            k.kind.width(),
            k.q_split,
            k.stage.is_some(),
            step,
        );
    } else {
        args.push(Arg::KeptHost(step.reads[1]));
        args.push(Arg::KeptHost(step.reads[2]));
    }
    vec![Launch { args, shape }]
}

/// Combines split-K MLA or GQA partials into final outputs.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.names().1,
    sizes = [self.lists, self.splits, self.out_width],
    work = self.lists * self.splits * self.out_width,
    accepts = red_accepts,
    emits = red_emits,
    needs = red_needs(self),
    order = Order::PerConfig,
    source = reduce_source(self),
    launches = red_launches,
    load = red_load, load_key = tessera_lower::load_key((self.kind, self.lists, self.splits, self.out_width, self.threads, self.min_blocks, self.y_bf16, self.rot_out)),
    unproven,
)]
struct SplitReduce {
    kind: AttendKind,
    lists: usize,
    splits: usize,
    out_width: usize,
    threads: usize,
    min_blocks: Option<u32>,
    y_bf16: bool,
    rot_out: bool,
}

fn reduce_source(r: &SplitReduce) -> Source {
    let (mb_key, width, th_key) = if r.kind.is_mla() {
        ("MLA_REDUCE_MIN_BLOCKS", 160, "MLA_REDUCE_THREADS")
    } else {
        ("GQA_REDUCE_MIN_BLOCKS", 128, "GQA_REDUCE_THREADS")
    };
    let mut defs = Vec::new();
    if let Some(mb) = r.min_blocks {
        defs.push((mb_key, mb as usize));
    }
    if r.rot_out {
        defs.push(("MLA_ROT_OUT", 1));
    }
    let mut entry = r.kind.names().2;
    if r.threads != width {
        defs.push((th_key, r.threads));
        entry = tessera_lower::prefixed(&format!("t{}_", r.threads), entry);
    }
    if r.y_bf16 {
        entry = tessera_lower::prefixed("bf16_", entry);
    }
    attend_entry(entry, false, io_defs(defs, false, r.y_bf16, false))
}

fn red_accepts(_: &SplitReduce, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn red_emits(r: &SplitReduce, form: &dyn Stored) -> bool {
    io_match(r.y_bf16, form)
}

fn red_needs(r: &SplitReduce) -> Needs {
    let group_bytes = if r.kind.is_mla() { 4 * 32 * 3 + 4 } else { 0 };
    needs(Backend::Cuda, group_bytes, r.threads)
}

fn red_load(r: &SplitReduce, _: usize) -> Option<Load> {
    let blocks = if r.kind.is_mla() {
        r.lists
    } else {
        r.lists.div_ceil(r.threads / 32)
    };
    let y_elem = if r.y_bf16 { 2 } else { 4 };
    Some(Load {
        threads: blocks * r.threads,
        group: r.threads,
        trips: r.splits as f64,
        reads: vec![(4 * r.lists * r.splits * (r.out_width + 4)) as f64],
        written: (y_elem * r.lists * r.out_width) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn red_launches(r: &SplitReduce, step: &Step) -> Vec<Launch> {
    let across = if r.kind.is_mla() {
        r.lists
    } else {
        r.lists.div_ceil(r.threads / 32)
    };
    let shape = Shape::Grid {
        across,
        down: 1,
        threads: r.threads,
    };
    let mut args = vec![
        step.read(0),
        step.out(),
        Arg::count(r.lists),
        Arg::count(r.splits),
    ];
    if r.kind.is_mla() {
        args.push(Arg::count(r.out_width));
    }
    vec![Launch { args, shape }]
}

/// Declines the site with a reason when `cond` is false.
macro_rules! require {
    (f32 $tree:expr, $($what:literal $t:expr),+) => {
        $(
            let form = $tree.node($t).form.name();
            require!(form == "f32", "{} form {} (requires f32)", $what, form);
        )+
    };
    (io $tree:expr, $($what:literal $t:expr),+) => {
        $(
            let form = $tree.node($t).form;
            require!(plain_io(form), "{} form {} (requires f32 or bf16)", $what, form.name());
        )+
    };
    ($cond:expr, $($why:tt)+) => {
        if !$cond {
            return Some(Err(format!($($why)+)));
        }
    };
}

fn check(tree: &Tree, at: T, kind: AttendKind, fb: bool) -> Option<Result<Vec<Draft>, String>> {
    let allow_rot = matches!(kind, AttendKind::Mla | AttendKind::MlaNoPe);
    let (attend_t, out_width, rot_out) =
        split_q::out_width(tree, at, kind.is_mla(), allow_rot, kind.width());
    let node = tree.node(attend_t);
    let Term::Op(Op::Attend(a)) = &node.term else {
        return None;
    };
    let (q_raw, k, v) = (node.args[0], node.args[1], node.args[2]);
    // MLA reads one latent cache as keys and values.
    let own = if kind.is_mla() { k == v } else { !a.picked };
    let (&[rows, heads, width], &[_, most, kv_heads, kw]) =
        (&tree.node(q_raw).shape[..], &tree.node(k).shape[..])
    else {
        return None;
    };
    if !a.ragged || a.tree || !own {
        return None;
    }
    let (q, q_split, rot_q) = if kind.is_mla() {
        split_q::peel(tree, q_raw, rows, heads, allow_rot)
    } else {
        (q_raw, None, false)
    };
    require!(io tree, "output" at, "attend" attend_t, "query" q);
    let x_bf16 = tree.node(q).form.name() == "bf16";
    let y_bf16 = tree.node(at).form.name() == "bf16";
    let (kv_form, vf) = (tree.node(k).form, tree.node(v).form.name());
    let kv = kv_form.name();
    require!(vf == kv, "key form {kv} and value form {vf} differ");
    let tune = tune::AttendTune::at(tree, kind, rows);
    let fp8_q = tune.fp8_q();
    let (i4_32_e, i4_16_e) = match (kind, kv) {
        (AttendKind::MlaNoPe, "int4_512") => {
            (MLA_NOPE_I4_32_ENTRY, "tessera_mla_attend_nope_int4_v512")
        }
        (AttendKind::Mla, "int4") => (MLA_I4_32_ENTRY, "tessera_mla_attend_int4_v512"),
        _ => ("", ""),
    };
    let i4_v512 =
        fp8_q && !i4_16_e.is_empty() && out_width == MLA_LATENT && rows >= tune.i4_v512_min_rows();
    let i4_32 = i4_v512 && heads >= tune.i4_wide_min_heads() && heads.is_multiple_of(32);
    if fb && !i4_32 {
        return None;
    }
    let entry = if i4_32 && !fb {
        Some(i4_32_e)
    } else if i4_v512 {
        Some(i4_16_e)
    } else {
        kind.kv_entry(kv, out_width, fp8_q)
    };
    require!(
        entry.is_some(),
        "kv form {kv} (supports fp8, bf16, f32, int4)"
    );
    let want = kind.width();
    let v_width = tree.node(v).shape.last() == Some(&want);
    require!(
        width == want && kw == want && v_width,
        "head width {width} (requires {want})"
    );
    require!(rows > 0, "rows={rows} (requires at least 1)");
    let groups = kv_heads > 0 && heads.is_multiple_of(kv_heads);
    require!(
        groups,
        "heads={heads} not a multiple of kv_heads={kv_heads}"
    );
    let [slots, positions] = [node.args[3], node.args[4]];
    if a.rel_bias || a.slot_bias {
        return None;
    }
    let sinks = match a.sinks_arg() {
        Some(si) => {
            let s = node.args[si];
            if tree.node(s).shape.len() > 1 {
                return None;
            }
            require!(f32 tree, "sinks" s);
            s
        }
        None => q,
    };
    let (reads, picks, hgroups) = if kind.is_mla() {
        require!(kv_heads == 1, "kv_heads={kv_heads} (requires 1)");
        let (group_heads, exact) = match (kind, entry) {
            (AttendKind::Mla64 | AttendKind::Mla64NoPe, _) => (64, true),
            (_, Some(e)) if is_i4_32(e) => (32, true),
            _ => (16, false),
        };
        let (ids, picks) = match a.ids_arg() {
            Some(i) => {
                let ids = node.args[i];
                (ids, *tree.node(ids).shape.last()?)
            }
            None => (positions, most),
        };
        let (w0, w1) = a.mask.window(most);
        let seen_k = picks.min(w0.saturating_add(w1).saturating_add(1).min(most));
        let multi_row = kind.is_wide()
            && !a.picked
            && matches!(heads, 16 | 32)
            && rows >= tune.multirow_min_rows()
            && seen_k >= tune.multirow_min_keys(kv, fp8_q, heads);
        let fits = if multi_row {
            true
        } else if exact {
            heads >= group_heads && heads.is_multiple_of(group_heads)
        } else {
            heads > 0
        };
        require!(fits, "heads={heads} (requires a multiple of {group_heads})");
        (
            [q, k, ids, slots, positions, sinks],
            picks,
            heads.div_ceil(group_heads),
        )
    } else {
        let gqa = heads / kv_heads;
        let fits = gqa >= 4 && (gqa <= 16 || gqa.is_multiple_of(16));
        require!(fits, "{gqa} heads per kv head (requires 4..=16 or n*16)");
        let hgroups = kv_heads * gqa.div_ceil(16);
        ([q, k, v, slots, positions, sinks], most, hgroups)
    };
    let Some((context, kept)) = kept_context(tree, k, v, most) else {
        return Some(Err(
            "keys and values share no dense, ring, or paged cache".into()
        ));
    };
    let entry = entry?;
    let eff = hgroups << usize::from(is_i4_32(entry));
    let r_groups = kind.row_groups(rows, heads, kv_heads, kv_form);
    let keys = tree.node(k).extents[1];
    let window = a.mask.window(most);
    let span = window
        .0
        .saturating_add(window.1)
        .saturating_add(1)
        .min(most);
    let seen = picks.min(span).max(1);
    let splits = tune::split_count(kind, r_groups * eff, seen, tune);
    let min_blocks = tune.min_blocks().map(|v| v as u32);
    let reduce_min_blocks = tune.reduce_min_blocks().map(|v| v as u32);
    let red_threads = tune.reduce_threads();
    require!(
        red_threads.is_multiple_of(32),
        "reduce_threads={red_threads} (requires a multiple of 32)"
    );
    let stage = (matches!(kind, AttendKind::Mla | AttendKind::Mla64) && a.picked)
        .then(|| StageHost::plan(tune, rows, keys, context, kept, picks, window, kv_form))
        .flatten();
    let fp8_db = fp8_q && !kind.is_wide() && kv == "fp8" && out_width == MLA_LATENT;
    let attend = SplitAttend {
        kind,
        rows,
        heads,
        kv_heads,
        out_width,
        keys,
        context,
        kept,
        picks,
        from_list: a.picked,
        has_sinks: a.sinks,
        scale: a.scale,
        window,
        splits,
        min_blocks,
        x_bf16,
        y_bf16: splits == 1 && y_bf16,
        rot_q,
        rot_out: splits == 1 && rot_out,
        fp8_db: fp8_db && rows <= tune.fp8_db_max_rows(),
        kv_l1: tune.kv_l1(),
        kv_form,
        entry,
        stage: stage.map(|(s, _)| (s.ids_off, s.kv_off)),
        q_split: q_split.map(|(_, ns, rs)| (ns, rs)),
    };
    let mut drafts = Vec::with_capacity(3);
    let mut attend_reads: Vec<Read> = reads.into_iter().map(Read::Node).collect();
    if let Some((st, len)) = stage {
        drafts.push(Draft::new(
            st,
            [reads[1], reads[2], reads[3], reads[4]],
            len,
        ));
        attend_reads.push(Read::Draft(0));
    }
    split_q::push_read(&mut attend_reads, q_split.map(|(r, _, _)| r));
    let (lists, at_idx) = (rows * heads, drafts.len());
    if splits == 1 {
        drafts.push(Draft::new(attend, attend_reads, lists * out_width));
        return Some(Ok(drafts));
    }
    let reduce = SplitReduce {
        kind,
        lists,
        splits,
        out_width,
        threads: red_threads,
        min_blocks: reduce_min_blocks,
        y_bf16,
        rot_out,
    };
    let p_len = lists * splits * attend.stride();
    drafts.push(Draft::new(attend, attend_reads, p_len));
    drafts.push(Draft::new(reduce, [Read::Draft(at_idx)], lists * out_width));
    Some(Ok(drafts))
}

fn check_mla(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check(tree, at, split_q::mla_kind(tree, at, false), false)
}
fn check_mla_fallback(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check(tree, at, split_q::mla_kind(tree, at, false), true)
}
fn check_mla64(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check(tree, at, split_q::mla_kind(tree, at, true), false)
}
fn check_gqa(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check(tree, at, AttendKind::Gqa, false)
}

cuda_rule!("fast_mla_attend", check = check_mla);
cuda_rule!("fast_mla_attend_fallback", check = check_mla_fallback);
cuda_rule!("fast_mla_attend_64", check = check_mla64);
cuda_rule!("fast_gqa_attend", check = check_gqa);

const IDX_SM_WORDS: usize = 4608;
const IDX_SMEM: usize = IDX_SM_WORDS * 8 + 128 * 4;
const IDX_QT_SMEM: usize = 2 * 64 * 128 * 2 + 256 * 4 * 4 + 112;
const IDX_MAX_HEADS: usize = 128;

fn idx_kv_entry(kv: &str, qt: bool, fp8_q: bool, heads: usize, dim: usize) -> Option<&'static str> {
    match (kv, qt, fp8_q) {
        ("fp8", false, true) if dim == 128 && heads <= 64 => Some("tessera_indexer_mx8"),
        ("fp8", false, _) => Some("tessera_indexer_fp8"),
        ("bf16", false, _) => Some("tessera_indexer_bf16"),
        ("f32", false, _) => Some("tessera_indexer_f32"),
        ("fp8", true, true) => Some("tessera_indexer_qt_mx8"),
        ("fp8", true, false) => Some("tessera_indexer_qt_fp8"),
        ("bf16", true, _) => Some("tessera_indexer_qt_bf16"),
        ("f32", true, _) => Some("tessera_indexer_qt_f32"),
        _ => None,
    }
}

/// Tensor-Core Lightning Indexer over dense, ring, or paged keys.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_indexer",
    sizes = [self.rows, self.out_keys, self.heads, self.dim],
    work = self.rows * self.out_keys * self.heads * self.dim,
    accepts = idx_accepts,
    emits = idx_emits,
    needs = idx_needs(self),
    order = Order::PerConfig,
    source = {
        let mb = if self.qt {
            self.qt_min_blocks.map(|v| ("IDX_QT_MIN_BLOCKS", v as usize))
        } else {
            self.min_blocks.map(|v| ("IDX_MIN_BLOCKS", v as usize))
        };
        let defs = mb.into_iter().chain(self.store_cs.then_some(("IDX_STORE_CS", 1)));
        attend_entry(self.entry, false, io_defs(defs, self.x_bf16, self.y_bf16, self.o_bf16))
    },
    launches = idx_launches,
    load = idx_load, load_key = tessera_lower::load_key(((self.rows, self.out_keys, self.keys, self.context, self.kept.name(), self.heads), (self.dim, self.masked, self.qt, self.tile_keys, self.min_blocks, self.qt_min_blocks), (self.k_form.name(), self.entry, self.x_bf16, self.y_bf16, self.store_cs))),
    unproven,
)]
struct FastIndexer {
    rows: usize,
    out_keys: usize,
    keys: Extent,
    context: usize,
    kept: &'static dyn Layout,
    heads: usize,
    dim: usize,
    masked: bool,
    qt: bool,
    tile_keys: usize,
    min_blocks: Option<u32>,
    qt_min_blocks: Option<u32>,
    x_bf16: bool,
    y_bf16: bool,
    o_bf16: bool,
    store_cs: bool,
    k_form: &'static dyn Stored,
    entry: &'static str,
}

fn idx_accepts(k: &FastIndexer, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.x_bf16, form),
        1 => form.name() == k.k_form.name(),
        2 => io_match(k.o_bf16, form),
        _ => form.name() == "u32",
    }
}

fn idx_emits(k: &FastIndexer, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn idx_needs(k: &FastIndexer) -> Needs {
    Needs {
        fp16_tile: true,
        ..needs(
            Backend::Cuda,
            if k.qt { IDX_QT_SMEM } else { IDX_SMEM },
            if k.qt { 256 } else { 128 },
        )
    }
}

fn idx_load(k: &FastIndexer, _: usize) -> Option<Load> {
    let tk = k.tile_keys;
    let blocks_x = k.out_keys.div_ceil(tk);
    let blocks_y = if k.qt { k.rows.div_ceil(8) } else { k.rows };
    let group = if k.qt { 256 } else { 128 };
    let q_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let q_bytes = (q_elem * k.rows * k.heads * k.dim) as f64;
    let k_bytes = k.k_form.bytes(blocks_y * k.out_keys * k.dim) as f64;
    let out_bytes = (y_elem * k.rows * k.out_keys) as f64;
    Some(Load {
        threads: blocks_x * blocks_y * group,
        group,
        trips: tk.div_ceil(if k.qt { 32 } else { 64 }) as f64 * (k.heads / 16) as f64,
        reads: vec![k_bytes, q_bytes],
        written: out_bytes,
        flight: 1024.0,
        ..Load::default()
    })
}

fn idx_launches(k: &FastIndexer, step: &Step) -> Vec<Launch> {
    let tk = k.tile_keys;
    let shape = Shape::Grid {
        across: k.out_keys.div_ceil(tk),
        down: if k.qt { k.rows.div_ceil(8) } else { k.rows },
        threads: if k.qt { 256 } else { 128 },
    };
    let page_shift = page_shift(k.kept);
    let table = step.kept_for(k.kept, true).unwrap_or_else(|| step.read(3));
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.out_keys),
        Arg::size(k.keys),
        Arg::count(k.context),
        Arg::count(k.heads),
        Arg::count(k.dim),
        Arg::count(usize::from(k.masked)),
        Arg::count(tk),
        table,
        Arg::count(page_shift),
    ];
    vec![Launch { args, shape }]
}

/// Matches stepped ragged Lightning Indexer over keys.
fn check_indexer(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    let (masked_pos, mut cur) = match &node.term {
        Term::Stage(Stage::Causal) => (Some(node.args[1]), node.args[0]),
        Term::Op(Op::Matmul) => (None, at),
        _ => return None,
    };
    if matches!(tree.node(cur).term, Term::Op(Op::View(View::Reshape(_)))) {
        cur = tree.node(cur).args[0];
    }
    let mm_node = tree.node(cur);
    if mm_node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (hits_perm, by_head) = (mm_node.args[0], mm_node.args[1]);
    let perm_node = tree.node(hits_perm);
    let Term::Op(Op::View(View::Permute(order))) = &perm_node.term else {
        return None;
    };
    if perm_node.shape.len() != 3 || order.as_slice() != [0, 2, 1] {
        return None;
    }
    let (rows, out_keys, heads) = (perm_node.shape[0], perm_node.shape[1], perm_node.shape[2]);
    let w_node = tree.node(by_head);
    if w_node.shape != [rows, 1, heads] || rows == 0 {
        return None;
    }
    let hits_relu = perm_node.args[0];
    if tree.node(hits_relu).term != Term::Stage(Stage::Act(Act::Relu)) {
        return None;
    }
    let hits_node = tree.node(tree.node(hits_relu).args[0]);
    if hits_node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (q, k_src) = (hits_node.args[0], hits_node.args[1]);
    let q_node = tree.node(q);
    let &[q_rows, q_heads, dim] = &q_node.shape[..] else {
        return None;
    };
    if q_rows != rows || q_heads != heads || tree.elements(at) != rows * out_keys {
        return None;
    }
    let gather = tree.node(k_src);
    if gather.term != Term::Op(Op::Select(Select::Gather)) {
        return None;
    }
    let (k_append, slots) = (gather.args[0], gather.args[1]);
    let k_node = tree.node(k_append);
    let Term::Op(Op::Append(ki)) = k_node.term else {
        return None;
    };
    let &[_, k_keys, k_dim] = &k_node.shape[..] else {
        return None;
    };
    let per_row = |t: T| tree.elements(t) == rows && tree.node(t).form.dtype() == DType::U32;
    if k_keys != out_keys || k_dim != dim || !per_row(slots) || !masked_pos.is_none_or(per_row) {
        return None;
    }
    let (_, raw_ctx) = tree.kept_rows(ki)?;
    require!(io tree, "output" at, "query" q, "head weight" by_head);
    let x_bf16 = tree.node(q).form.name() == "bf16";
    let y_bf16 = tree.node(at).form.name() == "bf16";
    let o_bf16 = tree.node(by_head).form.name() == "bf16";
    require!(!q_node.extents[0].runtime(), "query rows are runtime-sized");
    let fits = (16..=IDX_MAX_HEADS).contains(&heads) && heads.is_multiple_of(16);
    require!(fits, "heads={heads} (requires n*16, max {IDX_MAX_HEADS})");
    let fits = dim >= 16 && dim.is_multiple_of(16);
    require!(fits, "dim={dim} (requires a multiple of 16)");
    let fits = heads.max(64) * (dim / 2 + 2) <= IDX_SM_WORDS;
    require!(fits, "heads={heads}, dim={dim} exceed shared memory");
    let kf = k_node.form.name();
    let tune = tune::indexer(tree, rows);
    let min_qt_rows = if kf == "bf16" {
        tune.qt_bf16_min_rows()
            .unwrap_or_else(|| tune.qt_min_rows())
    } else {
        tune.qt_min_rows()
    };
    let qt = rows >= min_qt_rows && heads == 32 && dim == 128;
    let tile_keys = if let Some(v) = tune.tile_keys() {
        v
    } else if qt {
        tune.qt_tile_keys(|| tune::indexer_qt_tile(rows, out_keys, tune))
    } else if rows <= tune.small_rows() {
        tune.small_tile_keys()
    } else {
        tune.large_tile_keys()
    };
    let align = if qt { 32 } else { 16 };
    require!(
        tile_keys >= align && tile_keys.is_multiple_of(align),
        "tile_keys={tile_keys} (requires a multiple of {align})"
    );
    let fp8_q = tune.fp8_q() != 0;
    let entry = idx_kv_entry(kf, qt, fp8_q, heads, dim);
    require!(entry.is_some(), "key form {kf} (supports fp8, bf16, f32)");
    let paged = kept_stride(tree.kept, raw_ctx);
    let layout = tree.kept.name();
    require!(
        paged.is_some(),
        "kv layout {layout} is neither dense, ring, nor paged"
    );
    let ((context, kept), entry) = (paged?, entry?);
    let keys = k_node.extents[1];
    let (masked, positions) = match masked_pos {
        Some(pos) => (true, pos),
        None => {
            require!(!keys.runtime(), "runtime key count needs a causal mask");
            (false, slots)
        }
    };
    let kernel = FastIndexer {
        rows,
        out_keys,
        keys,
        context,
        kept,
        heads,
        dim,
        masked,
        qt,
        tile_keys,
        min_blocks: tune.min_blocks().map(|v| v as u32),
        qt_min_blocks: tune.qt_min_blocks().map(|v| v as u32),
        x_bf16,
        y_bf16,
        o_bf16,
        store_cs: tune.store_cs() != 0,
        k_form: k_node.form,
        entry,
    };
    let reads = [q, k_append, by_head, slots, positions];
    Some(Ok(vec![Draft::new(kernel, reads, rows * out_keys)]))
}

cuda_rule!("fast_indexer", check = check_indexer);
