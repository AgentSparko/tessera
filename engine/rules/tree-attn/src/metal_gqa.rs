//! Metal tree-topology GQA/MHA attention (MMA and SIMD-group fallback).

use crate::common::{
    AttendSpec, TreeAttendSite, gqa_tile_across, io_match, match_tree_attend, reduce_load,
};
use tessera_graph::Order;
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Tree,
};

const LACKS: &[Backend] = Backend::Metal.others();
const VEC_THREADS: usize = 128;
const RED_THREADS: usize = 256;
const MMA_BQ: usize = 16;
const MMA_BK: usize = 32;
const VEC_SRC: &str = include_str!("tree_gqa_metal.metal");
const MMA_SRC: &str = include_str!("tree_gqa_mma_metal.metal");

tessera_lower::knob_table! {
    kernel "metal_tree_attn" as MetalTreeTune;
    splits, knob 1..=32, unset;
    min_keys = 128, knob 32..=2048;
    mma = 1, knob 0..=1;
}

fn mma_threads(dim: usize) -> usize {
    if dim == 256 { 256 } else { 128 }
}

fn mma_smem(dim: usize) -> usize {
    (96 * dim + 3_856).next_multiple_of(16)
}

fn mma_entry(kv_name: &str, dim: usize) -> Option<&'static str> {
    match (kv_name, dim) {
        ("fp8", 64) => Some("mt_mma_fp8_d64"),
        ("bf16", 64) => Some("mt_mma_bf16_d64"),
        ("fp8", 128) => Some("mt_mma_fp8_d128"),
        ("bf16", 128) => Some("mt_mma_bf16_d128"),
        ("fp8", 256) => Some("mt_mma_fp8_d256"),
        ("bf16", 256) => Some("mt_mma_bf16_d256"),
        _ => None,
    }
}

fn vec_entry(kv_name: &str) -> Option<&'static str> {
    match kv_name {
        "fp8" => Some("mt_tree_gqa_fp8"),
        "bf16" => Some("mt_tree_gqa_bf16"),
        "f32" => Some("mt_tree_gqa_f32"),
        "f16" => Some("mt_tree_gqa_f16"),
        _ => None,
    }
}

fn mma_across(rows: usize, heads: usize, kv_heads: usize, from_list: bool) -> usize {
    gqa_tile_across(rows, heads, kv_heads, from_list, MMA_BQ)
}

fn pick_splits(tune: &MetalTreeTune<'_>, across: usize, keys_hint: usize) -> usize {
    let min_keys = tune.min_keys().max(1);
    let max_splits = (keys_hint / min_keys).clamp(1, 32);
    if let Some(s) = tune.splits() {
        return s.clamp(1, max_splits);
    }
    if keys_hint <= min_keys {
        return 1;
    }
    128usize.div_ceil(across.max(1)).clamp(1, max_splits)
}

fn keys_bound(s: &TreeAttendSite) -> usize {
    if s.ids.is_some() {
        s.picks
    } else if s.back_win < u32::MAX {
        s.keys.most().min((s.back_win as usize).saturating_add(64))
    } else {
        s.keys.most()
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.mma { "metal_tree_gqa_mma" } else { "metal_tree_gqa_vec" },
    sizes = [self.s.rows, self.s.heads, self.s.k_dim, self.s.out_dim],
    work = self.s.rows * self.s.heads * self.s.keys.most() * self.s.k_dim,
    guess = GUESS * if self.mma { 0.05 } else { 0.15 },
    accepts = mt_accepts,
    emits = mt_emits,
    needs = mt_needs(self),
    order = Order::PerConfig,
    source = Source::metal(if self.mma { MMA_SRC } else { VEC_SRC }, self.s.entry),
    launches = mt_launches,
    load = mt_load,
    load_key = self.s.load_key((self.kv_heads << 2) | usize::from(self.mma)),
)]
struct MetalTreeGqa {
    s: AttendSpec,
    kv_heads: usize,
    mma: bool,
}

fn mt_accepts(k: &MetalTreeGqa, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.s.q_bf16, form),
        1 | 2 => form.name() == k.s.kv_form.name(),
        6 => io_match(k.s.sink_bf16, form),
        _ => !form.narrow(),
    }
}

fn mt_emits(k: &MetalTreeGqa, form: &dyn Stored) -> bool {
    k.s.emits(form)
}

fn mt_needs(k: &MetalTreeGqa) -> Needs {
    if k.mma {
        Needs {
            tile: true,
            msl_bfloat: true,
            ..Needs::metal(mma_threads(k.s.k_dim), mma_smem(k.s.k_dim))
        }
    } else {
        Needs::metal(VEC_THREADS, 0)
    }
}

fn mt_load(k: &MetalTreeGqa, _: usize) -> Option<Load> {
    let s = &k.s;
    let kv_rows = s.kv_rows().max(1);
    if k.mma {
        let across = mma_across(s.rows, s.heads, k.kv_heads, s.from_list);
        let threads = mma_threads(s.k_dim);
        let kv_bytes = s.kv_form.bytes(across * kv_rows * 2 * s.k_dim) as f64;
        let trips = kv_rows.div_ceil(s.splits.max(1) * MMA_BK).max(1) as f64;
        let q_blk = (s.rows * (s.heads / k.kv_heads)).min(MMA_BQ);
        let ops = Ops {
            bf16_flops: (q_blk * MMA_BK * 4 * s.k_dim) as f64 / threads as f64,
            ..Ops::default()
        };
        let mut load = s.load(across, threads, trips, ops, kv_bytes);
        load.group_bytes = mma_smem(s.k_dim) as f64;
        Some(load)
    } else {
        let across = s.rows * s.heads.div_ceil(4);
        let kv_bytes = s.kv_form.bytes(across * kv_rows * (s.k_dim + s.out_dim)) as f64;
        let trips = kv_rows.div_ceil(s.splits.max(1)).max(1) as f64;
        let ops = Ops {
            float: (2 * (s.k_dim + s.out_dim)) as f64 / 32.0,
            ..Ops::default()
        };
        Some(s.load(across, VEC_THREADS, trips, ops, kv_bytes))
    }
}

fn mt_launches(k: &MetalTreeGqa, step: &Step) -> Vec<Launch> {
    let s = &k.s;
    let table = step
        .kept_for(s.kept, !s.sparse)
        .unwrap_or_else(|| step.read(4));
    let mut args: Vec<Arg> = (0..8).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        Arg::value(&s.scale),
        Arg::count(s.rows),
        Arg::size(s.keys),
        Arg::count(s.context),
        Arg::count(s.heads),
        Arg::count(k.kv_heads),
    ]);
    if !k.mma {
        args.push(Arg::count(s.k_dim));
        args.push(Arg::count(s.out_dim));
    }
    s.push_tail_args(&mut args, table);
    let (across, threads) = if k.mma {
        (
            mma_across(s.rows, s.heads, k.kv_heads, s.from_list),
            mma_threads(s.k_dim),
        )
    } else {
        (s.rows * s.heads.div_ceil(4), VEC_THREADS)
    };
    vec![Launch {
        args,
        shape: Shape::Grid {
            across,
            down: s.splits,
            threads,
        },
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_tree_reduce",
    sizes = [self.total_heads, self.splits, self.v_dim],
    work = self.total_heads * self.splits * self.v_dim,
    guess = GUESS * 0.08,
    accepts = mt_red_accepts,
    emits = mt_red_emits,
    needs = Needs::metal(RED_THREADS, 0),
    order = Order::PerConfig,
    source = Source::metal(VEC_SRC, "mt_tree_reduce"),
    launches = mt_red_launches,
    load = mt_red_load,
    load_key = tessera_lower::load_key((self.total_heads, self.splits, self.v_dim, self.y_bf16)),
)]
struct MetalTreeReduce {
    total_heads: usize,
    splits: usize,
    v_dim: usize,
    y_bf16: bool,
}

fn mt_red_accepts(_: &MetalTreeReduce, _: usize, form: &dyn Stored) -> bool {
    form.name() == F32_FORM.name()
}

fn mt_red_emits(k: &MetalTreeReduce, form: &dyn Stored) -> bool {
    io_match(k.y_bf16, form)
}

fn mt_red_load(k: &MetalTreeReduce, _: usize) -> Option<Load> {
    Some(reduce_load(
        k.total_heads,
        k.splits,
        k.v_dim,
        k.y_bf16,
        RED_THREADS,
        256.0,
    ))
}

fn mt_red_launches(k: &MetalTreeReduce, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.out(),
        Arg::count(k.total_heads),
        Arg::count(k.splits),
        Arg::count(k.v_dim),
        Arg::count(usize::from(k.y_bf16)),
    ];
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: k.total_heads,
            down: 1,
            threads: RED_THREADS,
        },
    }]
}

fn mt_drafts(attend: MetalTreeGqa, reads: [T; 8]) -> Vec<Draft> {
    let s = &attend.s;
    let out_len = s.rows * s.heads * s.out_dim;
    if s.splits == 1 {
        return vec![Draft::new(attend, reads, out_len)];
    }
    let part_len = s.rows * s.heads * s.splits * (s.out_dim + 2);
    let reduce = MetalTreeReduce {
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

fn propose_gqa(tree: &Tree, at: T, mma: bool) -> Option<Vec<Draft>> {
    let s = match_tree_attend(tree, at, false)?;
    if s.k_dim > 256 || s.v_dim > 256 || s.k_form.name() != s.v_form.name() {
        return None;
    }
    let tune = MetalTreeTune::at(
        &tree.knobs,
        Target {
            rows: s.rows as u64,
            chip: &tree.chip,
        },
    );
    let entry = if mma {
        if tune.mma() == 0 || s.k_dim != s.v_dim {
            return None;
        }
        mma_entry(s.k_form.name(), s.k_dim)?
    } else {
        vec_entry(s.k_form.name())?
    };
    let across = if mma {
        mma_across(s.rows, s.heads, s.kv_heads, s.ids.is_some())
    } else {
        s.rows * s.heads.div_ceil(4)
    };
    let splits = pick_splits(&tune, across, keys_bound(&s));
    let spec = AttendSpec::from_site(&s, s.v_dim, splits, entry, None)?;
    let ids = s.ids.unwrap_or(s.slots);
    let sinks = s.sinks.unwrap_or(s.q);
    let reads = [s.q, s.k, s.v, ids, s.slots, s.positions, sinks, s.tree_meta];
    let attend = MetalTreeGqa {
        s: spec,
        kv_heads: s.kv_heads,
        mma,
    };
    Some(mt_drafts(attend, reads))
}

fn propose_mma(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_gqa(tree, at, true)
}

fn propose_vec(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_gqa(tree, at, false)
}

tessera_lower::rule!("metal_tree_gqa_mma", propose_mma, lacks = LACKS);
tessera_lower::rule!("metal_tree_gqa_vec", propose_vec, lacks = LACKS);
