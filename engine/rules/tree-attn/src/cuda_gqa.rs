//! CUDA tree-topology GQA/MHA attention (head_dim <= 256, sinks, split-K, F32/BF16/FP8).

use crate::common::{
    AttendSpec, LOCAL, TreeAttendSite, gqa_tile_across, io_match, match_tree_attend, split_count,
    tree_tune, wave_splits,
};
use crate::cuda_mla::attend_drafts;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, ByBackend, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree,
};

const GQA_THREADS: usize = 128;
const GQA_TC_BM: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GqaMode {
    Scalar,
    Bf16Tc,
    Mx8Fp8,
}

impl GqaMode {
    fn tag(self) -> usize {
        self as usize
    }

    fn is_tc(self) -> bool {
        self != Self::Scalar
    }

    fn smem(self, dim: usize) -> usize {
        match (self, dim) {
            (Self::Mx8Fp8, 64) => 6_144,
            (Self::Mx8Fp8, 128) => 10_240,
            (Self::Mx8Fp8, 256) => 34_816,
            (Self::Bf16Tc, 64) => 10_240,
            (Self::Bf16Tc, 128) => 18_432,
            (Self::Bf16Tc, 256) => 50_464,
            _ => 0,
        }
    }
}

tessera_device::device_module!(
    tree_gqa_text = Cuda("tree_gqa.cu", include_str!("tree_gqa.cu"), LOCAL)
);
tessera_device::device_module!(
    tree_gqa_tc_text = Cuda("tree_gqa_tc.cu", include_str!("tree_gqa_tc.cu"), LOCAL)
);

fn gqa_entry(kv_name: &str, dim: usize, mode: GqaMode) -> Option<&'static str> {
    if mode.is_tc() {
        match (kv_name, dim) {
            ("fp8", 64) => Some("tree_gqa_tc_fp8_d64"),
            ("bf16", 64) => Some("tree_gqa_tc_bf16_d64"),
            ("fp8", 128) => Some("tree_gqa_tc_fp8_d128"),
            ("bf16", 128) => Some("tree_gqa_tc_bf16_d128"),
            ("fp8", 256) => Some("tree_gqa_tc_fp8_d256"),
            ("bf16", 256) => Some("tree_gqa_tc_bf16_d256"),
            _ => None,
        }
    } else {
        match kv_name {
            "fp8" => Some("tree_gqa_attend_fp8"),
            "bf16" => Some("tree_gqa_attend_bf16"),
            "f32" => Some("tree_gqa_attend_f32"),
            _ => None,
        }
    }
}

fn gqa_source(
    entry: &'static str,
    mode: GqaMode,
    min_blocks: Option<usize>,
    fast_exp2: bool,
) -> Source {
    let text = if mode.is_tc() {
        let mut defs: Vec<(&'static str, usize)> = Vec::new();
        if let Some(v) = min_blocks {
            defs.push(("TREE_GQA_TC_MIN_BLOCKS", v));
        }
        if mode == GqaMode::Bf16Tc {
            defs.push(("TREE_GQA_MX8", 0));
        }
        if !fast_exp2 {
            defs.push(("TREE_FAST_EXP2", 0));
        }
        tessera_device::cuda_prefixed(tree_gqa_tc_text(), defs)
    } else {
        tessera_device::cuda_prefixed(
            tree_gqa_text(),
            min_blocks.map(|v| ("TREE_GQA_MIN_BLOCKS", v)),
        )
    };
    Source::Fixed {
        text: ByBackend::from_fn(move |_| text),
        entry,
    }
}

fn gqa_needs(k: &CudaTreeGqaAttend) -> Needs {
    match k.mode {
        GqaMode::Scalar => needs(Backend::Cuda, 0, GQA_THREADS),
        GqaMode::Bf16Tc => Needs {
            dynamic_shared: k.mode.smem(k.s.k_dim),
            bf16_tile: true,
            ..needs(Backend::Cuda, 0, GQA_THREADS)
        },
        GqaMode::Mx8Fp8 => Needs {
            dynamic_shared: k.mode.smem(k.s.k_dim),
            bf16_tile: true,
            mxfp8_tile: true,
            ..needs(Backend::Cuda, 0, GQA_THREADS)
        },
    }
}

fn gqa_tc_across(rows: usize, heads: usize, kv_heads: usize, from_list: bool) -> usize {
    gqa_tile_across(rows, heads, kv_heads, from_list, GQA_TC_BM)
}

fn gqa_tc_splits(
    across: usize,
    keys_hint: usize,
    wave: usize,
    cap: usize,
    min_keys: usize,
) -> usize {
    if keys_hint <= min_keys {
        return 1;
    }
    if wave > 0 {
        return wave_splits(across, keys_hint, wave, cap, min_keys);
    }
    let target = 48usize;
    let raw = target.div_ceil(across.max(1));
    let max_splits = (keys_hint / min_keys.max(1)).clamp(1, cap);
    raw.min(max_splits).max(1)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_tree_gqa_attend",
    sizes = [self.s.rows, self.s.heads, self.s.k_dim, self.s.out_dim],
    work = self.s.rows * self.s.heads * self.s.keys.most() * self.s.k_dim,
    guess = GUESS * match self.mode {
        GqaMode::Mx8Fp8 => 0.05,
        GqaMode::Bf16Tc => 0.08,
        GqaMode::Scalar => 0.18,
    },
    accepts = gqa_accepts,
    emits = gqa_emits,
    needs = gqa_needs(self),
    order = Order::PerConfig,
    source = gqa_source(self.s.entry, self.mode, self.s.min_blocks, self.fast_exp2),
    launches = gqa_launches,
    load = gqa_load,
    load_key = self.s.load_key((self.kv_heads << 3) | (self.mode.tag() << 1) | usize::from(self.fast_exp2)),
)]
struct CudaTreeGqaAttend {
    s: AttendSpec,
    kv_heads: usize,
    mode: GqaMode,
    fast_exp2: bool,
}

fn gqa_accepts(k: &CudaTreeGqaAttend, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.s.q_bf16, form),
        1 | 2 => form.name() == k.s.kv_form.name(),
        6 => io_match(k.s.sink_bf16, form),
        _ => !form.narrow(),
    }
}

fn gqa_emits(k: &CudaTreeGqaAttend, form: &dyn Stored) -> bool {
    k.s.emits(form)
}

fn gqa_load(k: &CudaTreeGqaAttend, _: usize) -> Option<Load> {
    let s = &k.s;
    let across = if k.mode.is_tc() {
        gqa_tc_across(s.rows, s.heads, k.kv_heads, s.from_list)
    } else {
        s.rows * s.heads.div_ceil(4)
    };
    let kv_rows = s.kv_rows();
    let kv_bytes = s.kv_form.bytes(across * kv_rows * (s.k_dim + s.out_dim)) as f64;
    let (trips, trip) = if k.mode.is_tc() {
        let bn = if k.mode == GqaMode::Bf16Tc && s.k_dim == 256 {
            16
        } else {
            32
        };
        let t = (kv_rows / (s.splits.max(1) * bn)).max(1) as f64;
        let q_blk = (s.rows * (s.heads / k.kv_heads)).min(GQA_TC_BM);
        let tc = (q_blk * bn * 2 * (s.k_dim + s.out_dim)) as f64 / GQA_THREADS as f64;
        let ops = if k.mode == GqaMode::Mx8Fp8 {
            Ops {
                bf16_flops: tc * 0.5,
                ..Ops::default()
            }
        } else {
            Ops {
                bf16_flops: tc,
                ..Ops::default()
            }
        };
        (t, ops)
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
    Some(s.load(across, GQA_THREADS, trips, trip, kv_bytes))
}

fn gqa_launches(k: &CudaTreeGqaAttend, step: &Step) -> Vec<Launch> {
    let s = &k.s;
    let across = if k.mode.is_tc() {
        gqa_tc_across(s.rows, s.heads, k.kv_heads, s.from_list)
    } else {
        s.rows * s.heads.div_ceil(4)
    };
    let table = step
        .kept_for(s.kept, !s.sparse)
        .unwrap_or_else(|| step.read(4));
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        Arg::KeptHost(step.reads[1]),
        Arg::KeptHost(step.reads[2]),
        step.read(3),
        step.read(4),
        step.read(5),
        step.read(6),
        step.read(7),
        step.out(),
        Arg::value(&s.scale),
        Arg::count(s.rows),
        Arg::size(s.keys),
        Arg::count(s.context),
        Arg::count(s.heads),
        Arg::count(k.kv_heads),
        Arg::count(s.k_dim),
        Arg::count(s.out_dim),
    ];
    s.push_tail_args(&mut args, table);
    let shape = Shape::Grid {
        across,
        down: s.splits,
        threads: GQA_THREADS,
    };
    vec![Launch { args, shape }]
}

fn check_gqa(tree: &Tree, at: T, mode: GqaMode) -> Option<Result<Vec<Draft>, String>> {
    let s: TreeAttendSite = match_tree_attend(tree, at, false)?;
    if s.k_dim > 256 || s.v_dim > 256 || s.k_form.name() != s.v_form.name() {
        return None;
    }
    let tune = tree_tune(tree, s.rows);
    if mode.is_tc() {
        if tune.gqa_tc() == 0
            || s.k_dim != s.v_dim
            || !matches!(s.k_dim, 64 | 128 | 256)
            || s.kv_heads == 0
            || !s.heads.is_multiple_of(s.kv_heads)
        {
            return None;
        }
        if mode == GqaMode::Mx8Fp8 && (s.k_form.name() != "fp8" || tune.gqa_mx8() == 0) {
            return None;
        }
    }
    let entry = gqa_entry(s.k_form.name(), s.k_dim, mode)?;
    let keys_hint = if s.ids.is_some() {
        s.picks
    } else {
        s.keys.most()
    };
    let splits = if mode.is_tc() {
        let across = gqa_tc_across(s.rows, s.heads, s.kv_heads, s.ids.is_some());
        gqa_tc_splits(
            across,
            keys_hint,
            tune.gqa_tc_split_wave(),
            tune.split_cap(),
            tune.gqa_tc_min_keys(),
        )
    } else {
        let w = tune.gqa_split_wave();
        if w > 0 {
            wave_splits(
                s.rows * s.heads.div_ceil(4),
                keys_hint,
                w,
                tune.split_cap(),
                tune.split_min_keys(),
            )
        } else {
            split_count(s.rows, s.heads, keys_hint, 4)
        }
    };
    let min_blocks = if mode.is_tc() {
        tune.gqa_tc_min_blocks()
    } else {
        tune.gqa_min_blocks()
    };
    let spec = AttendSpec::from_site(&s, s.v_dim, splits, entry, min_blocks)?;
    let ids = s.ids.unwrap_or(s.slots);
    let sinks = s.sinks.unwrap_or(s.q);
    let reads = [s.q, s.k, s.v, ids, s.slots, s.positions, sinks, s.tree_meta];
    let attend = CudaTreeGqaAttend {
        s: spec,
        kv_heads: s.kv_heads,
        mode,
        fast_exp2: tune.fast_exp2() != 0,
    };
    Some(Ok(attend_drafts(attend, reads, &spec)))
}

fn check_tree_gqa(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_gqa(tree, at, GqaMode::Scalar)
}

fn check_tree_gqa_tc(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_gqa(tree, at, GqaMode::Bf16Tc)
}

fn check_tree_gqa_mx8(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_gqa(tree, at, GqaMode::Mx8Fp8)
}

cuda_rule!("cuda_tree_gqa", check = check_tree_gqa);
cuda_rule!("cuda_tree_gqa_tc", check = check_tree_gqa_tc);
cuda_rule!("cuda_tree_gqa_mx8", check = check_tree_gqa_mx8);
