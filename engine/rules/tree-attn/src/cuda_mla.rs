//! CUDA tree-topology MLA attention (F32/BF16/FP8/INT4, split-K).

use crate::common::{
    AttendSpec, LOCAL, TreeAttendSite, io_match, match_tree_attend, reduce_load, split_count,
    tree_tune, wave_splits,
};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, ByBackend, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Tree,
};

const MLA_THREADS: usize = 256;
const MLA_SMEM: usize = 9_280;
const MLA16_THREADS: usize = 128;
const MLA16_SMEM: usize = 47_840;
const MLA32_THREADS: usize = 256;
const MLA32_SMEM: usize = 58_272;
const MLA64_THREADS: usize = 512;
const MLA64_SMEM: usize = 79_136;
const RED_THREADS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MlaMode {
    Scalar,
    Tc16,
    Tc32,
    Tc64,
}

impl MlaMode {
    fn tag(self) -> usize {
        self as usize
    }

    fn is_tc(self) -> bool {
        self != Self::Scalar
    }

    fn head_tile(self) -> usize {
        match self {
            Self::Scalar => 8,
            Self::Tc16 => 16,
            Self::Tc32 => 32,
            Self::Tc64 => 64,
        }
    }

    fn threads(self) -> usize {
        match self {
            Self::Scalar => MLA_THREADS,
            Self::Tc16 => MLA16_THREADS,
            Self::Tc32 => MLA32_THREADS,
            Self::Tc64 => MLA64_THREADS,
        }
    }

    fn smem(self) -> usize {
        match self {
            Self::Scalar => MLA_SMEM,
            Self::Tc16 => MLA16_SMEM,
            Self::Tc32 => MLA32_SMEM,
            Self::Tc64 => MLA64_SMEM,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Scalar => "cuda_tree_mla_attend",
            Self::Tc16 => "cuda_tree_mla16_attend",
            Self::Tc32 => "cuda_tree_mla32_attend",
            Self::Tc64 => "cuda_tree_mla64_attend",
        }
    }
}

tessera_device::device_module!(
    pub(crate) tree_mla_text = Cuda("tree_mla.cu", include_str!("tree_mla.cu"), LOCAL)
);
tessera_device::device_module!(
    tree_mla64_text = Cuda("tree_mla64.cu", include_str!("tree_mla64.cu"), LOCAL)
);

fn mla_entry(kv_name: &str, k_dim: usize, out_dim: usize, mode: MlaMode) -> Option<&'static str> {
    let idx = match (kv_name, k_dim, out_dim) {
        ("fp8", 576, 512) => 0,
        ("bf16", 576, 512) => 1,
        ("int4", 576, 512) => 2,
        ("fp8", 512, 512) => 3,
        ("bf16", 512, 512) => 4,
        ("int4_512", 512, 512) => 5,
        _ => 6,
    };
    const TC16: [&str; 6] = [
        "tree_mla16_attend_fp8_v512",
        "tree_mla16_attend_bf16_v512",
        "tree_mla16_attend_int4_v512",
        "tree_mla16_attend_fp8_l512",
        "tree_mla16_attend_bf16_l512",
        "tree_mla16_attend_int4_l512",
    ];
    const TC32: [&str; 6] = [
        "tree_mla32_attend_fp8_v512",
        "tree_mla32_attend_bf16_v512",
        "tree_mla32_attend_int4_v512",
        "tree_mla32_attend_fp8_l512",
        "tree_mla32_attend_bf16_l512",
        "tree_mla32_attend_int4_l512",
    ];
    const TC64: [&str; 6] = [
        "tree_mla64_attend_fp8_v512",
        "tree_mla64_attend_bf16_v512",
        "tree_mla64_attend_int4_v512",
        "tree_mla64_attend_fp8_l512",
        "tree_mla64_attend_bf16_l512",
        "tree_mla64_attend_int4_l512",
    ];
    match mode {
        MlaMode::Tc16 => TC16.get(idx).copied(),
        MlaMode::Tc32 => TC32.get(idx).copied(),
        MlaMode::Tc64 => TC64.get(idx).copied(),
        MlaMode::Scalar => match (kv_name, k_dim, out_dim) {
            ("fp8", 576, 512) => Some("tree_mla_attend_fp8_v512"),
            ("bf16", 576, 512) => Some("tree_mla_attend_bf16_v512"),
            ("f32", 576, 512) => Some("tree_mla_attend_f32_v512"),
            ("int4", 576, 512) => Some("tree_mla_attend_int4_v512"),
            ("fp8", 576, 576) => Some("tree_mla_attend_fp8_v576"),
            ("bf16", 576, 576) => Some("tree_mla_attend_bf16_v576"),
            ("f32", 576, 576) => Some("tree_mla_attend_f32_v576"),
            ("int4", 576, 576) => Some("tree_mla_attend_int4_v576"),
            ("fp8", 512, 512) => Some("tree_mla_attend_fp8_l512"),
            ("bf16", 512, 512) => Some("tree_mla_attend_bf16_l512"),
            ("f32", 512, 512) => Some("tree_mla_attend_f32_l512"),
            ("int4_512", 512, 512) => Some("tree_mla_attend_int4_l512"),
            _ => None,
        },
    }
}

fn mla_source(
    entry: &'static str,
    mode: MlaMode,
    min_blocks: Option<usize>,
    mla_mx8: bool,
    fast_exp2: bool,
    kv_l1: bool,
) -> Source {
    let base = if mode.is_tc() {
        tree_mla64_text()
    } else {
        tree_mla_text()
    };
    let macro_name = if mode == MlaMode::Tc16 {
        "TREE_MLA16_MIN_BLOCKS"
    } else {
        "TREE_MLA_MIN_BLOCKS"
    };
    let mut defs = Vec::new();
    if let Some(v) = min_blocks {
        defs.push((macro_name, v));
    }
    if mode.is_tc() && !mla_mx8 {
        defs.push(("TREE_MLA_MX8", 0));
    }
    if mode.is_tc() && !fast_exp2 {
        defs.push(("TREE_FAST_EXP2", 0));
    }
    if mode.is_tc() && kv_l1 {
        defs.push(("TREE_KV_L1", 1));
    }
    let text = tessera_device::cuda_prefixed(base, defs);
    Source::Fixed {
        text: ByBackend::from_fn(move |_| text),
        entry,
    }
}

fn mla_needs(k: &CudaTreeMlaAttend) -> Needs {
    if k.mode.is_tc() {
        Needs {
            dynamic_shared: k.mode.smem(),
            bf16_tile: true,
            ..needs(Backend::Cuda, 0, k.mode.threads())
        }
    } else {
        needs(Backend::Cuda, MLA_SMEM, MLA_THREADS)
    }
}

fn mla_tc_splits(rows: usize, heads: usize, h_tile: usize, keys_hint: usize) -> usize {
    if keys_hint <= 256 {
        return 1;
    }
    let groups = rows * (heads / h_tile);
    let ends: &[usize] = &[1, 2, 4, 8, 16];
    let raw = 1usize << ends.iter().filter(|&&end| groups <= end).count();
    let max_splits = (keys_hint / 128).clamp(1, 32);
    raw.min(max_splits)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.mode.name(),
    sizes = [self.s.rows, self.s.heads, self.s.k_dim, self.s.out_dim],
    work = self.s.rows * self.s.heads * self.s.keys.most() * self.s.k_dim,
    guess = GUESS * if self.mode.is_tc() { 0.08 } else { 0.15 },
    accepts = mla_accepts,
    emits = mla_emits,
    needs = mla_needs(self),
    order = Order::PerConfig,
    source = mla_source(self.s.entry, self.mode, self.s.min_blocks, self.mla_mx8, self.fast_exp2, self.kv_l1),
    launches = mla_launches,
    load = mla_load,
    load_key = self.s.load_key((self.mode.tag() << 3) | (usize::from(self.mla_mx8) << 2) | (usize::from(self.fast_exp2) << 1) | usize::from(self.kv_l1)),
)]
struct CudaTreeMlaAttend {
    s: AttendSpec,
    mode: MlaMode,
    mla_mx8: bool,
    fast_exp2: bool,
    kv_l1: bool,
}

fn mla_accepts(k: &CudaTreeMlaAttend, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.s.q_bf16, form),
        1 => form.name() == k.s.kv_form.name(),
        5 => io_match(k.s.sink_bf16, form),
        _ => !form.narrow(),
    }
}

fn mla_emits(k: &CudaTreeMlaAttend, form: &dyn Stored) -> bool {
    k.s.emits(form)
}

fn mla_load(k: &CudaTreeMlaAttend, _: usize) -> Option<Load> {
    let s = &k.s;
    let h_tile = k.mode.head_tile();
    let h_groups = s.heads.div_ceil(h_tile);
    let groups = s.rows * h_groups;
    let threads = k.mode.threads();
    let kv_rows = s.kv_rows();
    let kv_bytes = (s.kv_form.bytes(kv_rows * s.k_dim) * h_groups) as f64;
    let (trips, trip) = if k.mode.is_tc() {
        let t = (kv_rows / (s.splits.max(1) * 32)).max(1) as f64;
        let tile_keys = kv_rows.clamp(1, 32);
        let tc = (h_tile * tile_keys * 2 * (s.k_dim + s.out_dim)) as f64 / threads as f64;
        (
            t,
            Ops {
                bf16_flops: tc,
                ..Ops::default()
            },
        )
    } else {
        let t = (kv_rows / s.splits.max(1)).max(1) as f64;
        let fl = (2 * (s.k_dim + s.out_dim)) as f64 / 32.0;
        (
            t,
            Ops {
                float: fl,
                ..Ops::default()
            },
        )
    };
    Some(s.load(groups, threads, trips, trip, kv_bytes))
}

fn mla_launches(k: &CudaTreeMlaAttend, step: &Step) -> Vec<Launch> {
    let s = &k.s;
    let table = step
        .kept_for(s.kept, !s.sparse)
        .unwrap_or_else(|| step.read(3));
    let mut args = vec![
        step.read(0),
        step.read(1),
        Arg::KeptHost(step.reads[1]),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.read(6),
        step.out(),
        Arg::value(&s.scale),
        Arg::count(s.rows),
        Arg::size(s.keys),
        Arg::count(s.context),
        Arg::count(s.heads),
    ];
    s.push_tail_args(&mut args, table);
    let shape = if k.mode.is_tc() {
        Shape::Grid {
            across: s.splits,
            down: s.rows * (s.heads / k.mode.head_tile()),
            threads: k.mode.threads(),
        }
    } else {
        Shape::Grid {
            across: s.rows * s.heads.div_ceil(8),
            down: s.splits,
            threads: MLA_THREADS,
        }
    };
    vec![Launch { args, shape }]
}

/// Exact split-K log-sum-exp combine for tree attention.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_tree_attn_reduce",
    sizes = [self.total_heads, self.splits, self.v_dim],
    work = self.total_heads * self.splits * self.v_dim,
    guess = GUESS * 0.15,
    accepts = red_accepts,
    emits = red_emits,
    needs = needs(Backend::Cuda, 0, RED_THREADS),
    order = Order::PerConfig,
    source = mla_source("tree_attn_reduce", MlaMode::Scalar, None, true, false, false),
    launches = red_launches,
    load = red_load,
    load_key = tessera_lower::load_key((self.total_heads, self.splits, self.v_dim, self.y_bf16)),
)]
pub(crate) struct CudaTreeAttnReduce {
    pub total_heads: usize,
    pub splits: usize,
    pub v_dim: usize,
    pub y_bf16: bool,
}

fn red_load(k: &CudaTreeAttnReduce, _: usize) -> Option<Load> {
    Some(reduce_load(
        k.total_heads,
        k.splits,
        k.v_dim,
        k.y_bf16,
        RED_THREADS,
        512.0,
    ))
}

fn red_accepts(_: &CudaTreeAttnReduce, _: usize, form: &dyn Stored) -> bool {
    form.name() == F32_FORM.name()
}

fn red_emits(k: &CudaTreeAttnReduce, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn red_launches(k: &CudaTreeAttnReduce, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.out(),
        Arg::count(k.total_heads),
        Arg::count(k.splits),
        Arg::count(k.v_dim),
        Arg::count(usize::from(k.y_bf16)),
    ];
    let shape = Shape::Grid {
        across: k.total_heads,
        down: 1,
        threads: RED_THREADS,
    };
    vec![Launch { args, shape }]
}

/// Emits single-pass or split-K attend + reduce drafts.
pub(crate) fn attend_drafts<K: Kernel + 'static>(
    attend: K,
    reads: impl IntoIterator<Item = T>,
    s: &AttendSpec,
) -> Vec<Draft> {
    let out_len = s.rows * s.heads * s.out_dim;
    if s.splits == 1 {
        return vec![Draft::new(attend, reads, out_len)];
    }
    let part_len = s.rows * s.heads * s.splits * (s.out_dim + 2);
    let reduce = CudaTreeAttnReduce {
        total_heads: s.rows * s.heads,
        splits: s.splits,
        v_dim: s.out_dim,
        y_bf16: s.y_bf16,
    };
    vec![
        Draft::new(attend, reads, part_len),
        Draft::new(reduce, [Read::Draft(0)], out_len),
    ]
}

fn check_mla(tree: &Tree, at: T, mode: MlaMode) -> Option<Result<Vec<Draft>, String>> {
    let s: TreeAttendSite = match_tree_attend(tree, at, true)?;
    if s.k != s.v || s.kv_heads != 1 {
        return None;
    }
    let h_tile = mode.head_tile();
    let tc_fit = match mode {
        MlaMode::Scalar => true,
        MlaMode::Tc16 => s.heads >= 16 && s.heads.is_multiple_of(16) && !s.heads.is_multiple_of(32),
        MlaMode::Tc32 => s.heads >= 32 && s.heads.is_multiple_of(32) && !s.heads.is_multiple_of(64),
        MlaMode::Tc64 => s.heads >= 64 && s.heads.is_multiple_of(64),
    };
    if !tc_fit {
        return None;
    }
    let entry = mla_entry(s.k_form.name(), s.k_dim, s.out_dim, mode)?;
    let keys_hint = if s.ids.is_some() {
        s.picks
    } else {
        s.keys.most()
    };
    let tune = tree_tune(tree, s.rows);
    let splits = if mode.is_tc() {
        let base = mla_tc_splits(s.rows, s.heads, h_tile, keys_hint);
        let w = match mode {
            MlaMode::Tc16 => tune.mla16_split_wave(),
            MlaMode::Tc32 => tune.mla32_split_wave(),
            _ => tune.mla64_split_wave(),
        };
        let mk = tune.mla64_min_keys();
        if w > 0 && keys_hint > mk.saturating_mul(3) {
            base.max(wave_splits(
                s.rows * (s.heads / h_tile),
                keys_hint,
                w,
                tune.split_cap(),
                mk,
            ))
        } else {
            base
        }
    } else {
        let w = tune.mla_split_wave();
        if w > 0 {
            wave_splits(
                s.rows * s.heads.div_ceil(8),
                keys_hint,
                w,
                tune.split_cap(),
                tune.split_min_keys(),
            )
        } else {
            split_count(s.rows, s.heads, keys_hint, 8)
        }
    };
    let min_blocks = match mode {
        MlaMode::Scalar => tune.mla_min_blocks(),
        MlaMode::Tc16 => tune.mla16_min_blocks(),
        MlaMode::Tc32 | MlaMode::Tc64 => None,
    };
    let mla_mx8 = tune.mla_mx8() != 0;
    let spec = AttendSpec::from_site(&s, s.out_dim, splits, entry, min_blocks)?;
    let ids = s.ids.unwrap_or(s.slots);
    let sinks = s.sinks.unwrap_or(s.q);
    let reads = [s.q, s.k, ids, s.slots, s.positions, sinks, s.tree_meta];
    let attend = CudaTreeMlaAttend {
        s: spec,
        mode,
        mla_mx8,
        fast_exp2: tune.fast_exp2() != 0,
        kv_l1: s.k_form.name() == "bf16" && tune.mla_bf16_kv_l1() != 0,
    };
    Some(Ok(attend_drafts(attend, reads, &spec)))
}

fn check_tree_mla(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_mla(tree, at, MlaMode::Scalar)
}

fn check_tree_mla16(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_mla(tree, at, MlaMode::Tc16)
}

fn check_tree_mla32(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_mla(tree, at, MlaMode::Tc32)
}

fn check_tree_mla64(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_mla(tree, at, MlaMode::Tc64)
}

cuda_rule!("cuda_tree_mla", check = check_tree_mla);
cuda_rule!("cuda_tree_mla16", check = check_tree_mla16);
cuda_rule!("cuda_tree_mla32", check = check_tree_mla32);
cuda_rule!("cuda_tree_mla64", check = check_tree_mla64);
