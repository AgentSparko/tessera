//! CUDA and ROCm trellis matmul rules. Linking registers them.

tessera_automod::dir!("src", private, skip = ["moe"]);
pub(crate) mod moe;

use tune::PreSkTune;

pub use chain::{CodedChain, walk_chain};
pub use mma::{TrellisMma, TrellisPreMma};
pub use moe::{coded_compute, down_two_phase, group_draft, parse_trellis, prefill_min_rows};
pub use moe_split::wide_k2_def;
pub use prep_fuse::resolve_tile;
pub(crate) use prep_fuse::{PrepCfg, plan_trellis_pre, rocm_dense_pick};
pub use reduce::TrellisPrep;
pub(crate) use reduce::TrellisRedEpi;
pub use rocm_mma::rocm_trellis_source;
pub(crate) use tessera_device::{Backend, cuda_rule, f32_only, io_defs, needs, sm_arch};
use tessera_linear::Dense;
use tessera_linear::io::{BLOCK, RocmSource, cuda_needs, pick_divisor};
pub(crate) use tessera_linear::trellis_form::{
    arg_bits, dense_pick_cuda, elem, is_k2_form, is_q7x, max_tiles, meta_len, mx8_codes,
};
pub use tessera_linear::trellis_form::{dense_pick, find_matmul};
use tessera_linear::{Epi, match_trellis_site};
pub use tessera_linear::{MixSite, match_mix};
use tessera_lower::{Arg, Compute, Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Tree};
pub use tune::{DtrTune, any_knob_set, plan_target, pre_sk_splits};

const TRELLIS: &str = include_str!("mma.cu");
const PREFILL: &str = include_str!("prefill.cu");
const DTR_SMEM: usize = 4096 * 4;
/// Shared bytes of mul1-f16 kernels: K6 needs 3072 words.
const DTR_WIDE_SMEM: usize = (2048 + 3072) * 4;

tessera_device::device_module!(
    pub(crate) trellis_source,
    pub(crate) trellis_source_with = Cuda(
        "trellis.kernel",
        TRELLIS,
        &[("pmcgx_dec.cuh", include_str!("pmcgx_dec.cuh"))]
    )
);
tessera_device::device_module!(
    pub(crate) prefill_source,
    pub(crate) prefill_source_with = Cuda(
        "prefill.kernel",
        PREFILL,
        &[
            ("prefill_wide.cuh", include_str!("prefill_wide.cuh")),
            ("pmcgx_pre.cuh", include_str!("pmcgx_pre.cuh")),
            ("a8.cuh", tessera_cuda_trellis_a8::A8_CUH),
        ]
    )
);

/// Split groups a matmul of 16 rows or fewer targets.
pub(crate) const TARGET_GROUPS: usize = 288;

/// A user split count must divide `ibs` and fit `cap`.
fn user_splits(want: usize, ibs: usize, cap: usize) -> Result<usize, String> {
    if want <= cap && ibs.is_multiple_of(want) {
        return Ok(want);
    }
    Err(format!(
        "splits={want} (requires a divisor of {ibs} K blocks, at most {cap})"
    ))
}

pub fn dtr_ks(m: usize, n: usize, k: usize, tree: &Tree, rule: &str) -> Result<usize, String> {
    let tune = DtrTune::at(&tree.knobs, plan_target(tree, m), rule);
    let ibs = k / BLOCK;
    if let Some(want) = tune.splits() {
        return user_splits(want, ibs, ibs.clamp(1, 16));
    }
    if m > tune.split_max_rows() || ibs <= 1 {
        return Ok(1);
    }
    let ob = n / BLOCK;
    let no_split_ob = tune.no_split_min_ob();
    let mid_rows = tune.mid_rows();
    let mid_no_split = m <= mid_rows
        && ibs <= tune.no_split_mid_max_ibs()
        && (tune.no_split_mid_aligned() == 0 || ob.is_multiple_of(no_split_ob));
    if no_split_ob > 0 && ob >= no_split_ob && (m <= tune.no_split_max_rows() || mid_no_split) {
        return Ok(1);
    }
    let small_rows = tune.small_rows();
    let target = if m <= small_rows {
        tune.target_small()
    } else if m <= mid_rows {
        tune.target_mid()
    } else {
        tune.target_large()
    };
    let cap_limit = if m <= mid_rows {
        tune.split_cap_mid()
    } else {
        tune.split_cap_large()
    };
    let min_blk = if m > small_rows && ob * 2 >= no_split_ob {
        tune.split_min_blk_mid()
    } else {
        1
    };
    let cap = cap_limit.min((ibs / min_blk).max(1));
    let want = target.div_ceil(ob).clamp(1, cap);
    Ok(pick_divisor(ibs, want, cap))
}

pub(crate) fn dtr_pre_tile(tree: &Tree, rule: &str, m: usize, n: usize) -> usize {
    let tune = DtrTune::at(&tree.knobs, plan_target(tree, m), rule);
    let tile32_max = tune.prefill_tile32_max_rows();
    let wide_rows = tune.prefill_wide_rows();
    let wide_cols = tune.prefill_wide_cols();
    let large = tune.prefill_large_rows();
    let groups = tune.prefill_min_groups();
    let nblk = n / BLOCK;
    let (g128, g96, g64) = (
        m.div_ceil(128) * nblk,
        m.div_ceil(96) * nblk,
        m.div_ceil(64) * nblk,
    );
    let tail_lo = tune.prefill_t128_tail_min();
    let t96_max = tune.prefill_t96_wave_max();
    let t96_fits = tail_lo > 0
        && t96_max > 0
        && g128 > tail_lo
        && g96 > g128
        && g96 <= t96_max
        && g64 > t96_max;
    let t64_fits = tail_lo > 0 && g128 > tail_lo && g64 <= tune.prefill_t64_wave_max();
    if m <= tile32_max {
        32
    } else if t96_fits {
        96
    } else if !t64_fits && ((m > wide_rows && n >= wide_cols) || (m >= large && g128 >= groups)) {
        128
    } else {
        64
    }
}

pub(crate) fn cuda_pre_ks(
    tree: &Tree,
    rule: &str,
    m: usize,
    n: usize,
    k: usize,
    tile: usize,
) -> Result<usize, String> {
    let target = plan_target(tree, m);
    let pre = PreSkTune::at(&tree.knobs, target);
    let dtr = DtrTune::at(&tree.knobs, target, rule);
    let ibs = k / BLOCK;
    if let Some(want) = pre.splits().or_else(|| dtr.splits()) {
        return user_splits(want, ibs, (ibs / 2).max(1));
    }
    if ibs < pre.min_ibs() {
        return Ok(1);
    }
    let base = (n / BLOCK) * m.div_ceil(tile);
    if base >= pre.max_base() {
        return Ok(1);
    }
    let max_k = if base <= pre.mid_base() {
        pre.cap_small()
    } else if tile == 128 {
        pre.cap_t128()
    } else {
        pre.cap()
    };
    let cap = max_k.min((ibs / 2).max(1));
    Ok(pick_divisor(
        ibs,
        pre.target().div_ceil(base).clamp(1, cap),
        cap,
    ))
}

pub fn dtr_tile(tree: &Tree, rule: &str, m: usize) -> usize {
    dtr_tile_for(tree, rule, m, usize::MAX)
}

pub(crate) fn dtr_tile_for(tree: &Tree, rule: &str, m: usize, groups: usize) -> usize {
    let tune = DtrTune::at(&tree.knobs, plan_target(tree, m), rule);
    if m <= tune.tile8_max_rows() {
        8
    } else if m <= tune.tile16_max_rows() {
        if groups <= tune.tile8_min_groups() {
            8
        } else {
            16
        }
    } else {
        32
    }
}

pub fn dtr_needs(bytes: usize) -> Needs {
    Needs {
        fp16_tile: true,
        ..cuda_needs(bytes)
    }
}

/// Defines for `prefill.cu`. `picked` selects the picked kernels.
pub(crate) fn prefill_defs(
    picked: bool,
    mx8: bool,
    only: bool,
    blk: Option<(&'static str, u32)>,
    [x_bf16, y_bf16, o_bf16]: [bool; 3],
) -> Vec<(&'static str, usize)> {
    let mut defs = Vec::new();
    if picked {
        defs.push(("PTR_PREFILL", 1));
    }
    if !mx8 {
        defs.push(("DTR_FORCE_FP16", 1));
    }
    if only && picked {
        defs.push(("PTR_PRE_ONLY_PMCGX", 1));
    } else if only {
        defs.push(("PRE_ONLY_DTR_K4", 1));
    }
    if let Some((name, val)) = blk {
        defs.push((name, val as usize));
    }
    io_defs(defs, x_bf16, y_bf16, o_bf16)
}

/// Whether codebook `book` is mul1-f16.
pub(crate) fn is_mul1_f16(book: u32) -> bool {
    book == tessera_mem::trellis::MUL1_F16_BOOK
}

/// Whether a dense trellis form may use native MXFP8 prefill.
pub(crate) fn dense_mx8_ok(k2: u32, book: u32, mx8_f16: bool) -> bool {
    !is_k2_form(k2, book)
        || (mx8_f16
            && ((book == 3 && matches!(k2, 3 | 4 | 5 | 6 | 8 | 9))
                || (book == 5 && matches!(k2, 4 | 6 | 8 | 10 | 12))))
}

fn trellis_drafts(tree: &Tree, at: T, d: &Dense, epi: Epi) -> Option<Result<Vec<Draft>, String>> {
    let (m, n, k, turned) = (d.m, d.n, d.k, d.turned());
    let rule = if turned {
        "trellis_turned"
    } else {
        "trellis_mma"
    };
    let tune = DtrTune::at(&tree.knobs, plan_target(tree, m), rule);
    if m >= tune.prefill_min_rows() {
        let Some(mm) = find_matmul(tree, at, None, 12) else {
            return Some(Err("trellis site has no matmul within 12 nodes".into()));
        };
        let mx8 =
            tree.compute_at(mm) == Compute::Bf16 && dense_mx8_ok(d.k2, d.book, tune.mx8_f16() != 0);
        let a8 = tessera_cuda_trellis_a8::dense_mode(tree, mm, d, mx8);
        let cfg = prep_fuse::PrepCfg {
            mx8: mx8 && a8 == 0,
            a8,
            rocm: RocmSource(None),
            prep_blk: tune.prep_min_blocks().map(|v| v as u32),
            red_blk: tune.reduce_min_blocks().map(|v| v as u32),
        };
        return Some(prep_fuse::plan_trellis_pre(tree, at, d, epi, cfg));
    }
    if epi.mode != 0
        && (tessera_device::epilogue::rot_out(epi.mode)
            || tessera_device::epilogue::per_row_bias2(epi.mode))
    {
        return None;
    }
    let ks = match dtr_ks(m, n, k, tree, rule) {
        Ok(ks) => ks,
        Err(e) => return Some(Err(e)),
    };
    let tile = match tune.tile_rows() {
        Some(8) => 8,
        Some(16) => 16,
        Some(32) => 32,
        Some(v) => return Some(Err(format!("tile_rows={v} (requires 8, 16, or 32)"))),
        None => dtr_tile_for(tree, rule, m, (n / BLOCK) * ks),
    };
    let mma = TrellisMma {
        m,
        n,
        k,
        ks,
        tile,
        min_blocks: tune.min_blocks().map(|v| v as u32),
        bits: d.k2,
        book: d.book,
        turned,
        y_bf16: if epi.mode == 0 { d.y_bf16 } else { epi.y_bf16 },
        rocm: RocmSource(None),
        x_bf16: d.x_bf16,
        epi: epi.mode,
        o_bf16: epi.o_bf16,
        form: d.form,
    };
    Some(Ok(vec![trellis_mma_epi_draft(d, epi, mma)]))
}

/// Builds a fused split-K draft for `TrellisMma`.
pub(crate) fn trellis_mma_epi_draft(d: &Dense, epi: Epi, mma: TrellisMma) -> Draft {
    let (m, n, ks, tile) = (mma.m, mma.n, mma.ks, mma.tile);
    let reads = [d.x, d.w]
        .into_iter()
        .chain(d.turn.into_iter().flatten())
        .chain(epi.other)
        .chain(epi.bias2);
    let mut draft = Draft::new(mma, reads, m * n);
    if ks > 1 {
        draft = draft
            .scratch(ks * m * n)
            .counters((n / BLOCK) * m.div_ceil(tile));
    }
    draft
}

/// Rotated or plain dense trellis matmul.
fn eval_trellis(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let Some((d, epi)) = match_trellis_site(tree, at, dense_pick_cuda) else {
        return Dense::find_cuda(tree, at, BLOCK, true).and_then(|r| r.err().map(Err));
    };
    trellis_drafts(tree, at, &d, epi)
}

pub fn pre_len(rows: usize, count: usize, k: usize, bm: usize, mx8: bool) -> usize {
    let tile = if mx8 { 272 } else { 512 };
    max_tiles(rows, count, bm) * (k / BLOCK) * (bm / 8) * tile
}

pub fn pre_needs(bytes: usize) -> Needs {
    Needs {
        mxfp8_tile: true,
        ..dtr_needs(bytes)
    }
}

pub(crate) fn k2_l2_ok(bm: usize, min_blocks: Option<u32>) -> bool {
    match (bm, min_blocks) {
        (128, Some(b)) => b < 3,
        (_, Some(b)) => b < 4,
        _ => true,
    }
}

pub(crate) fn pre_smem(bm: usize, mx8: bool, k2_l2: bool) -> usize {
    match (mx8, k2_l2, bm) {
        (true, true, 128) => 2 * 16 * 272 * 4,
        (true, true, _) => 32 * 128 * 4 + 4 * 272 * 4 + 2 * 64 * 4,
        (true, false, 128) => 2 * 16 * 272 * 4 + 1536 * 4,
        (true, false, _) => 2 * 8 * 272 * 4 + 2048 * 4,
        (false, _, _) => ((bm / 8) * 512 * 4 + 2048 * 4).max(25088),
    }
}

/// Each `$base` bare, with `$b`, with `$a`, then with both.
macro_rules! suffix_grid {
    ($($base:literal),*; $a:literal, $b:literal) => {
        [$([[$base, concat!($base, $b)], [concat!($base, $a), concat!($base, $a, $b)]]),*]
    };
}

pub(crate) fn pre_name(turned: bool, mx8: bool, bm: usize) -> &'static str {
    let names = suffix_grid!("picked_pre8", "picked_pre16"; "_f16", "_t");
    names[usize::from(bm == 128)][usize::from(!mx8)][usize::from(turned)]
}

pub(crate) fn prep_entry(dual: bool, mx8: bool, x_bf16: bool) -> &'static str {
    let names = suffix_grid!("ptr_prep", "ptr_prep2"; "_f16", "_bf16");
    names[usize::from(dual)][usize::from(!mx8)][usize::from(x_bf16)]
}

/// Vectorized F32-to-BF16 cast after F32-accumulated MoE Mix.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_cast_bf16",
    sizes = [self.len],
    work = self.len,
    accepts = form.name() == "f32",
    emits = form.name() == "bf16",
    needs = needs(Backend::Cuda, 0, 256),
    source = prefill_source_with("ptr_cast_bf16", [("PTR_PREFILL", 1), ("PTR_CAST_ONLY", 1)].into_iter().chain(self.min_blocks.map(|v| ("PTR_CAST_BLK", v)))),
    launches = cast_bf16_launches,
    load = cast_bf16_load,
    load_key = tessera_lower::load_key((self.len, self.min_blocks)),
)]
pub struct PtrCastBf16 {
    pub(crate) len: usize,
    pub(crate) min_blocks: Option<usize>,
}

pub fn cast_kernel(tree: &Tree, len: usize, rows: usize) -> PtrCastBf16 {
    let min_blocks = tune::PickedTune::at(&tree.knobs, plan_target(tree, rows)).cast_min_blocks();
    PtrCastBf16 { len, min_blocks }
}

/// One launch of `args` over `shape`.
pub fn one_launch(args: Vec<Arg>, shape: Shape) -> Vec<Launch> {
    vec![Launch { args, shape }]
}

fn cast_bf16_launches(k: &PtrCastBf16, step: &Step) -> Vec<Launch> {
    let n_v4 = k.len / 4;
    one_launch(
        vec![step.read(0), step.out(), Arg::count(n_v4)],
        Shape::grid((n_v4.div_ceil(256), 1), 256),
    )
}

fn cast_bf16_load(k: &PtrCastBf16, _: usize) -> Option<Load> {
    Some(Load {
        reads: vec![(4 * k.len) as f64],
        written: (2 * k.len) as f64,
        threads: (k.len / 4).div_ceil(256) * 256,
        group: 256,
        trips: 1.0,
        flight: 512.0,
        ..Load::default()
    })
}

cuda_rule!("trellis_mma", check = eval_trellis);
