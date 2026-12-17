//! Native ROCm listed GQA and grouped QSA prefill attention rules.

use crate::{
    ROCM_FLASH_CUH, RaggedMeta, decode_target, parse_ragged_with, qsa_dense_ok, qsa_unique_ids,
    sunk_args,
};
use tessera_device::{ROCM_LACKS, cuda_prefixed, rocm_rule};
use tessera_graph::Order;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree, load_key,
};

const KERNEL: &str = include_str!("listed.cu");
const LOCAL: &[(&str, &str)] = &[("rocm_flash.cuh", ROCM_FLASH_CUH)];
const WARPS: usize = 4;
const BQ: usize = WARPS * 16;
const THREADS: usize = WARPS * 32;
const LISTED_BK: usize = 64;
const GRP_BK: usize = 16;

tessera_kernel_registry::knob_table! {
    kernel "listed_gqa_rocm" as ListedTune;
    min_rows = 16, knob 1..=65;
    grp_max_ratio = 8, knob 0..=64;
    waves_per_eu, knob 1..=16, unset;
}

tessera_device::device_module!(rocm_listed_source = Rocm("listed_rocm.kernel", KERNEL, LOCAL));

fn listed_entry(width: usize, kv_form: &str, grouped: bool) -> Option<&'static str> {
    if grouped {
        dec_table!("rocm_listed_grp_v2", "", width, kv_form)
    } else {
        dec_table!("rocm_listed_gqa_v2", "", width, kv_form)
    }
}

fn listed_smem(width: usize, grouped: bool) -> usize {
    if grouped {
        (BQ * width + GRP_BK * 2 * width) * 2 + 4096 * 2 + 144 * 11 + 68 * 4
    } else {
        let dc = if width >= 256 { 64 } else { width };
        (16 * width + WARPS * 16 * dc) * 2 + WARPS * 16 * 17
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "listed_gqa_rocm",
    sizes = [self.m.rows.most(), self.m.keys.most(), self.m.heads, self.m.kv_heads, self.m.width, self.m.picks],
    work = self.m.rows.most() * self.m.heads * self.m.seen() * self.m.width,
    guess = GUESS * 0.25,
    accepts = self.m.accepts(input, form),
    emits = form.name() == "f32",
    needs = listed_needs(self.m.width, self.grouped),
    order = Order::PerConfig,
    source = Source::rocm(
        cuda_prefixed(rocm_listed_source(), self.waves.map(|v| ("ROCM_LISTED_WAVES", v))),
        self.entry,
    ),
    launches = listed_launches,
    load = listed_load,
    load_key = load_key((
        self.m.rows,
        self.m.keys,
        self.m.heads,
        self.m.kv_heads,
        self.m.width,
        self.m.window,
        self.m.picks,
        self.m.kv_form.name(),
        self.grouped,
        self.waves,
    )),
)]
struct ListedRocm {
    m: RaggedMeta,
    entry: &'static str,
    grouped: bool,
    waves: Option<usize>,
}

fn listed_needs(width: usize, grouped: bool) -> Needs {
    Needs {
        lanes: 32,
        group_bytes: listed_smem(width, grouped),
        group_threads: THREADS,
        tile: true,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn listed_load(k: &ListedRocm, len: usize) -> Option<Load> {
    let m = &k.m;
    let rows = m.rows.most().max(1);
    let gqa = m.heads / m.kv_heads;
    let groups = if k.grouped {
        rows.div_ceil(BQ / gqa) * m.kv_heads
    } else {
        rows * m.kv_heads * gqa.div_ceil(16)
    };
    let seen = m.seen();
    let bk = if k.grouped { GRP_BK } else { LISTED_BK };
    let q_bytes = (4 * len) as f64;
    let kv_bytes = (m.kv_form.bytes(seen * m.width) * groups) as f64;
    let mut load = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: seen.div_ceil(bk) as f64,
        reads: vec![q_bytes, kv_bytes, kv_bytes],
        written: q_bytes,
        flight: 1024.0,
        group_bytes: listed_smem(m.width, k.grouped) as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load.trip.bf16_flops = (4 * gqa.min(16) * bk * m.width) as f64 / THREADS as f64;
    Some(load)
}

fn listed_launches(k: &ListedRocm, step: &Step) -> Vec<Launch> {
    let m = &k.m;
    let mut args = sunk_args(m, step, None, m.sink_mode);
    args.push(Arg::count(m.picks));
    let gqa = m.heads / m.kv_heads;
    let across = if k.grouped {
        m.rows.most().div_ceil(BQ / gqa) * m.kv_heads
    } else {
        m.rows.most() * m.kv_heads * gqa.div_ceil(16)
    };
    let shape = Shape::Grid {
        across,
        down: 1,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}

fn check_listed_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let (m, reads) = match parse_ragged_with(tree, at, false, true)? {
        Ok(ok) => ok,
        Err(e) => return Some(Err(e)),
    };
    if m.picks == 0 || m.rel_win > 0 || qsa_dense_ok(tree, at, &m, &reads) {
        return None;
    }
    let rows_n = m.rows.most();
    let tune = ListedTune::at(&tree.knobs, decode_target(tree, rows_n));
    let min_rows = tune.min_rows();
    if rows_n < min_rows {
        return Some(Err(format!("rows {rows_n} below {min_rows}")));
    }
    let gqa = m.heads / m.kv_heads;
    let grp_ratio = tune.grp_max_ratio();
    let grouped = qsa_unique_ids(tree, &reads)
        && matches!(gqa, 4 | 8 | 16)
        && rows_n >= 2
        && grp_ratio > 0
        && m.keys.most() <= grp_ratio.saturating_mul(m.picks);
    let Some(entry) = listed_entry(m.width, m.kv_form.name(), grouped) else {
        return Some(Err(format!(
            "unsupported width {} or kv form {}",
            m.width,
            m.kv_form.name()
        )));
    };
    let waves = tune.waves_per_eu();
    Some(Ok(vec![Draft::new(
        ListedRocm {
            m,
            entry,
            grouped,
            waves,
        },
        reads,
        rows_n * m.heads * m.width,
    )]))
}

rocm_rule!("listed_gqa_rocm", check = check_listed_rocm);
