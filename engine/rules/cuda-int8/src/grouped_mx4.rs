//! Blackwell MXFP4 grouped MoE Tensor-Core rule with clamped SwiGLU.

use crate::grouped_mx4_prep::{
    BK, BM_LARGE, BM_SMALL, BN_WIDE, BN_WIDE384, DMR_MAX_M, MAX_EXPERTS, RES_MAX_K, Relu2Site,
    SMEM_RES128, SMEM_RES256, THREADS, THREADS_RES256, TILE, dmres_entry, dmw_entry, gemm_entry,
    gu_entry, match_clamped_relu2_pick, match_mx4_pick_any, mx4_smem, mx4_source, peel_up_clamp,
    plain_float, prep_drafts_raw, use_dmix_bn256_raw, use_dmix_res_raw, use_dmr_bm64, use_dmw,
    use_r2w, wide_smem,
};
use crate::grouped_mx4_prep::{MixMatch, PickSite, match_mix, match_mx4_pick};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
    load_key, plan_target,
};

const SORT_BLOCKS: usize = 64;
const BN_GU96: usize = 96;
const THREADS_96: usize = 384;
const SMEM_GU96: usize = 77_568;
const SMEM_GU96_S3: usize = 97_536;
const SMEM_GU96_P: usize = 91_136;
const SMEM_GU96_P64: usize = 43_520;

tessera_lower::knob_table! {
    kernel "cuda_grouped_mx4" as Mx4Tune;
    enabled = 1, knob 0..=1;
    min_rows = 16, knob 1..=1024;
    min_rows = 32, chip "sm_121";
    min_rpe = 4, knob 0..=4096;
    min_rpe = 6, chip "sm_121";
    sort_blocks = SORT_BLOCKS, knob 1..=1024;
    min_blocks, knob 1..=16, unset;
    group_m, knob 1..=64, unset;
    bm, knob 64..=256, unset;
    bm128_rpe, knob 0..=4096, unset;
    bm128_rpe = 49, chip "sm_121";
    bm256_rpe = 0, knob 0..=4096;
    down_mix = 1, knob 0..=1;
    routed_ffn = 1, knob 0..=1;
    dmix_gn = 0, knob 0..=64;
    dmix_evict = 0, knob 0..=2;
    dmix_evict = 2, rows 1..=1024, chip "sm_121";
    gu_bn96 = 0, knob 0..=2;
    gu_bn96 = 1, chip "sm_121";
    gu_bm64_rpe = 65, knob 0..=4096;
    dmix_bn256 = 0, knob 0..=2;
    dmix_bn256 = 1, chip "sm_121";
    dmix_res = 0, knob 0..=3;
    dmix_res = 1, rows 1..=2048, chip "sm_121";
    fuse_add = 1, knob 0..=2;
    share_prep = 0, knob 0..=1;
    w4a8_wide = 0, knob 0..=3;
}

fn planar_dmix_ok(s: &PickSite, out: &dyn Stored, res3: bool) -> bool {
    out.name() == "bf16"
        && s.n().is_multiple_of(if res3 { TILE } else { BN_WIDE })
        && s.k().is_multiple_of(64)
        && s.k() <= RES_MAX_K
}

fn gemm_source(k: &GroupedMx4) -> Source {
    let entry = if k.gu_q {
        gu_entry(k.tile_m, k.r2w, k.relu2, k.planar, k.gu_bn96)
    } else if k.dmix_res != 0 {
        dmres_entry(k.dmix_res, k.sorted_x, k.planar, k.out_form.name() == "f32")
    } else if k.dmw != 0 {
        dmw_entry(k.dmw, k.sorted_x, k.out_form.name() == "f32", k.tile_m)
    } else {
        let mode = match (k.fused, k.relu2, k.dmix_topk > 0, k.dmix_bn256, k.sorted_x) {
            (true, ..) => 1,
            (_, true, ..) => 6,
            (_, _, true, true, true) => 5,
            (_, _, true, true, false) => 4,
            (_, _, true, false, true) => 3,
            (_, _, true, false, false) => 2,
            _ => 0,
        };
        gemm_entry(k.out_form.name() == "f32", mode, k.tile_m)
    };
    let gm_def = ["DS41_MX4_GM", "DS41_MX4_RES_GM"][usize::from(entry == "ds41_mx4_r2q_bm64")];
    let defs = [
        k.min_blocks.map(|mb| ("DS41_MX4_MIN_BLOCKS", mb as usize)),
        k.group_m.map(|gm| (gm_def, gm as usize)),
        (k.dmix_gn > 0).then_some(("DS41_MX4_DMIX_GN", k.dmix_gn as usize)),
        (k.dmix_evict != 0).then_some(("DS41_MX4_DMIX_EVICT", k.dmix_evict as usize)),
        (k.dmix_res >= 2 && k.dmr_bm64).then_some(("DS41_MX4_DMR_BM", BM_SMALL)),
        (k.planar && k.gu_q && k.tile_m == BM_SMALL).then_some(("DS41_MX4_GU_BM", BM_SMALL)),
        (k.x_mode == 1).then_some(("DS41_MX4_TILED_X", 1)),
        (k.x_mode == 2).then_some(("DS41_MX4_FLAT_ROW", 1)),
    ]
    .into_iter()
    .flatten();
    tessera_device::cuda_source_with(mx4_source(), entry, defs)
}

fn gemm_threads(k: &GroupedMx4) -> usize {
    if k.r2w || k.dmw != 0 || k.dmix_res == 2 {
        THREADS_RES256
    } else if k.gu_bn96 != 0 && !(k.planar && k.tile_m == BM_SMALL) {
        THREADS_96
    } else {
        THREADS
    }
}

fn gemm_needs(k: &GroupedMx4) -> Needs {
    let wsm = wide_smem(k.r2w, k.dmw, k.tile_m);
    let dyn_smem = if k.planar && k.gu_q {
        if k.tile_m == BM_SMALL {
            SMEM_GU96_P64
        } else {
            SMEM_GU96_P
        }
    } else if wsm != 0 {
        wsm
    } else if k.gu_bn96 != 0 {
        if k.gu_bn96 >= 2 {
            SMEM_GU96_S3
        } else {
            SMEM_GU96
        }
    } else if k.dmix_res >= 2 {
        if k.dmix_res == 3 {
            SMEM_RES128
        } else {
            SMEM_RES256
        }
    } else {
        0
    };
    let smem = if dyn_smem != 0 {
        0
    } else {
        let sf = k.sorted_x && k.out_form.name() == "f32";
        mx4_smem(k.tile_m, k.gu_q, k.relu2, k.dmix_bn256, sf, k.dmix_res == 1)
    };
    Needs {
        mxfp8_tile: true,
        dynamic_shared: dyn_smem,
        ..needs(Backend::Cuda, smem, gemm_threads(k))
    }
}

fn gemm_n_tile(k: &GroupedMx4) -> usize {
    if k.dmw == 2 {
        BN_WIDE384
    } else if k.r2w || k.dmw == 1 || k.dmix_bn256 || k.dmix_res == 2 {
        BN_WIDE
    } else if k.gu_q && k.tile_m == BM_LARGE {
        32
    } else if k.gu_bn96 != 0 {
        BN_GU96
    } else if k.fused {
        64
    } else {
        TILE
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.fused { "ds41_mx4_gu" } else if self.relu2 { "ds41_mx4_r2" } else if self.dmix_topk > 0 { "ds41_mx4_dmix" } else { "ds41_mx4_gemm" },
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k * if self.fused { 2 } else { 1 },
    accepts = gemm_accepts,
    emits = gemm_emits,
    needs = gemm_needs(self),
    order = if self.dmix_topk > 0 { Order::Any } else { Order::PerConfig },
    source = gemm_source(self),
    launches = gemm_launches,
    load = gemm_load,
    load_key = load_key((
        (self.rows, self.n, self.k, self.count, self.stride, self.offset, self.repeat),
        (self.tile_m, self.max_tiles, self.sort_blocks, self.min_blocks, self.group_m, self.dmix_gn, self.dmix_evict, self.x_mode),
        (self.fused, self.relu2, self.relu2_flags, self.gu_q, self.gu_bn96, self.r2w, self.sorted_x, self.dmix_bn256),
        (self.dmix_res, self.dmr_bm64, self.dmw, self.shared, self.planar, self.swiglu_lim, self.dmix_topk, self.g_bf16, self.bias_mode, self.out_form.name()),
    )),
    unproven,
)]
struct GroupedMx4 {
    out_form: &'static dyn Stored,
    fused: bool,
    relu2: bool,
    relu2_flags: u8,
    gu_q: bool,
    gu_bn96: u8,
    planar: bool,
    r2w: bool,
    sorted_x: bool,
    x_mode: u8,
    dmix_bn256: bool,
    dmix_res: u8,
    dmr_bm64: bool,
    dmw: u8,
    shared: bool,
    g_bf16: bool,
    bias_mode: u8,
    swiglu_lim: u32,
    dmix_topk: usize,
    dmix_gn: u32,
    dmix_evict: u32,
    tile_m: usize,
    max_tiles: usize,
    sort_blocks: usize,
    min_blocks: Option<u32>,
    group_m: Option<u32>,
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    stride: usize,
    offset: usize,
    repeat: usize,
}

fn gemm_accepts(k: &GroupedMx4, input: usize, form: &dyn Stored) -> bool {
    let sort_idx = if k.fused || k.dmix_topk > 0 { 3 } else { 2 };
    if input == 0 {
        form.name() == if k.x_mode != 0 { "f32" } else { "u32" }
    } else if input == 2 && k.dmix_topk > 0 {
        form.name() == if k.g_bf16 { "bf16" } else { "f32" }
    } else if input == 5 && k.bias_mode > 0 {
        form.name() == if k.bias_mode == 2 { "bf16" } else { "f32" }
    } else if input < sort_idx {
        form.name() == if k.planar { "mxfp4p" } else { "mxfp4" }
    } else {
        form.name() == "u32"
    }
}

fn gemm_emits(k: &GroupedMx4, form: &dyn Stored) -> bool {
    if k.gu_q {
        form.name() == "u32"
    } else {
        form.name() == k.out_form.name()
    }
}

fn gemm_load(k: &GroupedMx4, _: usize) -> Option<Load> {
    let n_tile = gemm_n_tile(k);
    let active = k.count.min(k.rows);
    let rpe = k.rows.div_ceil(active.max(1));
    let (eff_m, est_tiles, w_passes) = match k.dmix_res {
        1 => (32, active, 1),
        2 | 3 => (
            if k.dmr_bm64 { BM_SMALL } else { TILE },
            k.rows.div_ceil(DMR_MAX_M).max(active),
            rpe.div_ceil(DMR_MAX_M),
        ),
        _ => {
            let em = if k.dmix_bn256 { BM_SMALL } else { k.tile_m };
            (em, k.rows.div_ceil(em).max(active), rpe.div_ceil(em))
        }
    };
    let groups = k.n.div_ceil(n_tile) * est_tiles;
    let w_factor = if k.fused { 2 } else { 1 };
    let w_row = (k.k / 32) * 17;
    let in_rows = k.rows / k.repeat;
    let reads = vec![
        (w_factor * w_passes * active * k.n * w_row) as f64,
        (in_rows * (k.k + k.k / BK)) as f64,
    ];
    let x_loads = if k.gu_q && k.tile_m == BM_LARGE {
        0.75
    } else {
        (eff_m / BM_SMALL) as f64 * 0.5
    };
    let out_rows = k.rows.checked_div(k.dmix_topk).unwrap_or(k.rows);
    let written = if k.gu_q {
        (k.rows * (k.n + k.n / BK)) as f64
    } else {
        k.out_form.bytes(out_rows * k.n) as f64
    };
    let th = gemm_threads(k);
    let mut load = Load {
        threads: groups * th,
        group: th,
        trips: (k.k / BK) as f64,
        reads,
        written,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.loads = x_loads + 0.5;
    load.trip.width = 16.0;
    load.trip.fresh = 1.0;
    Some(load)
}

fn gemm_launches(k: &GroupedMx4, step: &Step) -> Vec<Launch> {
    gemm_launches_at(k, step, false)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "ds41_mx4_dmix",
    sizes = [self.0.rows, self.0.n, self.0.k],
    work = self.0.rows * self.0.n * self.0.k,
    accepts = gemm_ip_accepts,
    emits = gemm_ip_emits,
    needs = gemm_needs(&self.0),
    order = Order::Any,
    source = gemm_source(&self.0),
    launches = gemm_ip_launches,
    load = gemm_ip_load,
    load_key = load_key((
        (self.0.rows, self.0.n, self.0.k, self.0.count, self.0.stride, self.0.offset, self.0.repeat),
        (self.0.tile_m, self.0.max_tiles, self.0.sort_blocks, self.0.min_blocks, self.0.group_m, self.0.dmix_gn, self.0.dmix_evict),
        (self.0.sorted_x, self.0.x_mode, self.0.dmix_bn256, self.0.dmix_res, self.0.dmr_bm64, self.0.dmw, self.0.shared, self.0.planar, self.0.dmix_topk, self.0.g_bf16, self.0.out_form.name()),
    )),
    overwrites,
    unproven,
)]
struct GroupedMx4Ip(GroupedMx4);

fn gemm_ip_accepts(k: &GroupedMx4Ip, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        form.name() == k.0.out_form.name()
    } else {
        gemm_accepts(&k.0, input - 1, form)
    }
}

fn gemm_ip_emits(k: &GroupedMx4Ip, form: &dyn Stored) -> bool {
    gemm_emits(&k.0, form)
}

fn gemm_ip_launches(k: &GroupedMx4Ip, step: &Step) -> Vec<Launch> {
    gemm_launches_at(&k.0, step, true)
}

fn gemm_ip_load(k: &GroupedMx4Ip, s: usize) -> Option<Load> {
    gemm_load(&k.0, s)
}

fn inplace_bias(tree: &Tree, bias: Option<(T, u8)>, out: &dyn Stored, tune: &Mx4Tune) -> bool {
    let Some((b, mode)) = bias else {
        return false;
    };
    let same = mode == if out.name() == "bf16" { 2 } else { 1 };
    let is_out = tree.outputs.iter().any(|&(o, _)| o == b);
    tune.fuse_add() == 2
        && same
        && !is_out
        && !tree.root(b)
        && !tree.leaf(b)
        && !matches!(tree.node(b).term, Term::Op(Op::View(_)))
        && tree.readers_of(b).len() == 1
}

fn dmix_draft(
    tree: &Tree,
    mut k: GroupedMx4,
    mut reads: Vec<Read>,
    out_elems: usize,
    bias: Option<(T, u8)>,
    tune: &Mx4Tune,
) -> Draft {
    if let Some((b, _)) = bias {
        if inplace_bias(tree, bias, k.out_form, tune) {
            k.bias_mode = 0;
            reads.insert(0, Read::Node(b));
            return Draft::new(GroupedMx4Ip(k), reads, out_elems);
        }
        reads.push(Read::Node(b));
    }
    Draft::new(k, reads, out_elems)
}

fn gemm_launches_at(k: &GroupedMx4, step: &Step, in_place: bool) -> Vec<Launch> {
    let n_tile = gemm_n_tile(k);
    let need_cap = k.dmix_res >= 2 && k.rows > k.tile_m;
    let y_tiles = if k.dmix_res == 1 {
        k.count
    } else if need_cap {
        k.count + k.rows.div_ceil(DMR_MAX_M)
    } else if k.dmix_bn256 && k.tile_m == TILE {
        k.max_tiles * 2
    } else {
        k.max_tiles
    };
    let off = usize::from(in_place);
    let pre_idx = if k.fused || k.dmix_topk > 0 { 3 } else { 2 };
    let off_start = k.sort_blocks * k.count;
    let in_rows = k.rows / k.repeat;
    let xs_off = match k.x_mode {
        2 => k.k / 4,
        1 => in_rows.div_ceil(TILE) * TILE * (k.k / 4),
        _ => in_rows * (k.k / 4),
    };
    let lim = f32::from_bits(k.swiglu_lim);
    let make_args = |k_arg: usize, repeat_arg: usize| {
        let mut args = vec![
            step.read(off),
            Arg::at(step.reads[off], xs_off),
            step.read(off + 1),
        ];
        if k.fused || k.dmix_topk > 0 {
            args.push(step.read(off + 2));
        }
        let meta_off = if need_cap {
            off_start + k.count + 2 + 2 * k.max_tiles
        } else {
            off_start + k.count + 1
        };
        args.extend([
            Arg::at(step.reads[off + pre_idx], off_start),
            step.read(off + pre_idx + 1),
            Arg::at(step.reads[off + pre_idx], meta_off),
            step.out(),
        ]);
        if k.gu_q {
            args.push(Arg::at(step.write, k.rows * (k.n / 4)));
        }
        args.extend([Arg::count(k.n), Arg::count(k_arg), Arg::count(k.stride)]);
        if !k.fused {
            args.push(Arg::count(k.offset));
        }
        args.push(Arg::count(repeat_arg));
        if k.fused {
            args.push(Arg::value(&lim));
        } else if k.relu2 {
            args.push(Arg::value(&lim));
            args.push(Arg::count(k.relu2_flags as usize));
        } else if k.dmix_topk > 0 {
            args.push(Arg::count(usize::from(k.g_bf16)));
            args.push(Arg::count(k.dmix_topk));
            args.push(if k.bias_mode > 0 {
                step.read(off + 5)
            } else {
                step.read(off + 2)
            });
            args.push(Arg::count(k.bias_mode as usize));
        }
        args
    };
    let th = gemm_threads(k);
    let main = Launch {
        args: make_args(k.k, k.repeat),
        shape: Shape::grid((k.n.div_ceil(n_tile), y_tiles), th),
    };
    if in_place || k.gu_q || (!k.shared && k.dmix_topk == 0) {
        return vec![main];
    }
    let out_rows = k.rows.checked_div(k.dmix_topk).unwrap_or(k.rows);
    let total_v4 = (out_rows * k.n) >> if k.out_form.name() == "f32" { 2 } else { 3 };
    let zero = Launch {
        args: make_args(out_rows, 0),
        shape: Shape::grid((total_v4.div_ceil(THREADS), 1), THREADS),
    };
    vec![zero, main]
}

fn match_pick(tree: &Tree, mat: T, n_align: usize) -> Option<PickSite> {
    if !tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        || tree.compute_at(mat) != Compute::Bf16
    {
        return None;
    }
    let site = match_mx4_pick(tree, mat, n_align, Some(MAX_EXPERTS))?;
    let x_rows = site.rows / site.repeat;
    let tune = Mx4Tune::at(&tree.knobs, plan_target(tree, x_rows));
    if tune.enabled() == 0
        || !site.grid_fits_u32()
        || site.rows < tune.min_rows()
        || site.rows < site.count().saturating_mul(tune.min_rpe())
    {
        return None;
    }
    Some(site)
}

fn pick_tile_m(tune: &Mx4Tune, rows: usize, count: usize, can_bm256: bool) -> usize {
    match (tune.bm(), tune.bm128_rpe()) {
        (Some(v), _) if v >= BM_LARGE && can_bm256 => BM_LARGE,
        (Some(v), _) if v >= TILE => TILE,
        (Some(_), _) => BM_SMALL,
        (None, _) if can_bm256 && tune.bm256_rpe() > 0 && rows >= count * tune.bm256_rpe() => {
            BM_LARGE
        }
        (None, Some(r)) if rows < count.saturating_mul(r) => BM_SMALL,
        (None, _) => TILE,
    }
}

fn prep_drafts(
    tree: &Tree,
    site: &PickSite,
    in_rows: usize,
    tune: &Mx4Tune,
    tile_m: usize,
    (can_tile, can_flat_row, need_cap): (bool, bool, bool),
) -> (Vec<Draft>, usize, u8) {
    let dims = (
        site.rows,
        in_rows,
        site.k(),
        site.count(),
        site.first(),
        site.x_f32,
    );
    let cfg = (
        tune.sort_blocks(),
        tile_m,
        can_tile && tune.share_prep() != 0,
        can_flat_row,
        need_cap,
    );
    prep_drafts_raw(tree, (site.x, site.ids), dims, cfg)
}

type DmixSpec = (T, bool, usize, Option<(T, u8)>);

fn build_drafts(
    tree: &Tree,
    site: &PickSite,
    out_form: &'static dyn Stored,
    w_up: Option<T>,
    swiglu_lim: f32,
    relu2: Option<(u32, u8)>,
    dmix: Option<DmixSpec>,
) -> Vec<Draft> {
    let x_rows = dmix.map_or(site.rows / site.repeat, |(_, _, tk, _)| site.rows / tk);
    let tune = Mx4Tune::at(&tree.knobs, plan_target(tree, x_rows));
    let u = |v: Option<usize>| v.map(|x| x as u32);
    let sort_blocks = tune.sort_blocks();
    let tile_m = pick_tile_m(&tune, site.rows, site.count(), false);
    let (g_bf16, dmix_topk, bias) = dmix.map_or((false, 0, None), |(_, gb, tk, b)| (gb, tk, b));
    let dmix_res = if dmix_topk == 0 {
        0
    } else if site.planar {
        2 + u8::from(tune.dmix_res() == 3)
    } else {
        use_dmix_res_raw(tune.dmix_res(), out_form, site.n(), site.k(), tile_m)
    };
    let (mut drafts, max_tiles, x_mode) = prep_drafts(
        tree,
        site,
        site.rows / site.repeat,
        &tune,
        tile_m,
        (
            dmix.is_none(),
            dmix.is_none(),
            dmix_res >= 2 && site.rows > tile_m,
        ),
    );
    let sh = usize::from(x_mode == 2);
    let can_mix = dmix_res == 0 && dmix_topk > 0;
    let dmw = use_dmw(can_mix, tune.w4a8_wide(), x_rows, site, tile_m);
    let (is_relu2, clamp_bits, r2_flags) =
        relu2.map_or((false, swiglu_lim.to_bits(), 0), |(c, f)| (true, c, f));
    let gemm = GroupedMx4 {
        rows: site.rows,
        n: site.n(),
        k: site.k(),
        count: site.count(),
        stride: site.n(),
        offset: 0,
        repeat: site.repeat,
        tile_m,
        max_tiles,
        sort_blocks,
        min_blocks: u(tune.min_blocks()),
        group_m: u(tune.group_m()),
        dmix_gn: tune.dmix_gn() as u32,
        dmix_evict: tune.dmix_evict() as u32,
        fused: w_up.is_some(),
        relu2: is_relu2,
        relu2_flags: r2_flags,
        gu_q: false,
        gu_bn96: 0,
        planar: site.planar,
        r2w: false,
        sorted_x: false,
        x_mode,
        dmix_bn256: x_mode != 2
            && dmix_res == 0
            && dmw == 0
            && dmix_topk > 0
            && use_dmix_bn256_raw(tune.dmix_bn256(), site.n(), tile_m),
        dmix_res,
        dmr_bm64: dmix_res >= 2
            && use_dmr_bm64(tune.bm(), tune.bm128_rpe(), site.rows, site.count()),
        dmw,
        shared: site.shared(),
        g_bf16,
        bias_mode: bias.map_or(0, |(_, m)| m),
        swiglu_lim: clamp_bits,
        dmix_topk,
        out_form,
    };
    let mut gemm_reads = vec![Read::Draft(sh), Read::Node(site.w)];
    if let Some(wu) = w_up {
        gemm_reads.push(Read::Node(wu));
    } else if let Some((g, _, _, _)) = dmix {
        gemm_reads.push(Read::Node(g));
    }
    gemm_reads.extend([Read::Draft(2 + sh), Read::Draft(3 + sh)]);
    let out_elems = if dmix_topk > 0 {
        x_rows * site.n()
    } else {
        site.rows * site.n()
    };
    drafts.push(dmix_draft(tree, gemm, gemm_reads, out_elems, bias, &tune));
    drafts
}

pub fn match_swiglu_pair(tree: &Tree, at: T) -> Option<(PickSite, T, f32)> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let (a, b) = (node.args[0], *node.args.get(1)?);
    let silu = Term::Stage(Stage::Act(Act::Silu));
    for (cand, other) in [(a, b), (b, a)] {
        let cnode = tree.node(cand);
        if cand == other || tree.root(cand) || tree.root(other) || cnode.term != silu {
            continue;
        }
        let g_in = cnode.args[0];
        if tree.root(g_in) {
            continue;
        }
        let (gate_mat, up_mat, lim) = match tree.node(g_in).term {
            Term::Stage(Stage::Min(hi)) if hi > 0.0 => {
                let gmat = tree.node(g_in).args[0];
                let Some(umat) = peel_up_clamp(tree, other, hi) else {
                    continue;
                };
                if tree.root(gmat) || tree.root(umat) {
                    continue;
                }
                (gmat, umat, hi)
            }
            _ => (g_in, other, 0.0f32),
        };
        let (Some(gs), Some(us)) = (
            match_mx4_pick_any(tree, gate_mat, 1, Some(MAX_EXPERTS)),
            match_mx4_pick_any(tree, up_mat, 1, Some(MAX_EXPERTS)),
        ) else {
            continue;
        };
        let key = |s: &PickSite| (s.x, s.ids, s.dims, s.share, s.planar);
        if key(&gs) == key(&us) {
            return Some((gs, us.w, lim));
        }
    }
    None
}

fn match_fused(tree: &Tree, at: T, out_form: &'static dyn Stored) -> Option<Vec<Draft>> {
    let (gs, w_up, lim) = match_swiglu_pair(tree, at)?;
    if gs.planar
        || !tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        || !gs.n().is_multiple_of(64)
        || tree.compute_at(at) != Compute::Bf16
    {
        return None;
    }
    let x_rows = gs.rows / gs.repeat;
    let tune = Mx4Tune::at(&tree.knobs, plan_target(tree, x_rows));
    if tune.enabled() == 0
        || !gs.grid_fits_u32()
        || gs.rows < tune.min_rows()
        || gs.rows < gs.count().saturating_mul(tune.min_rpe())
    {
        return None;
    }
    Some(build_drafts(
        tree,
        &gs,
        out_form,
        Some(w_up),
        lim,
        None,
        None,
    ))
}

fn match_relu2(tree: &Tree, at: T, out_form: &'static dyn Stored) -> Option<Vec<Draft>> {
    if !tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        || tree.compute_at(at) != Compute::Bf16
    {
        return None;
    }
    let Relu2Site {
        pick,
        mat,
        clamp_bits,
        flags,
    } = match_clamped_relu2_pick(tree, at, 64)?;
    if tree.compute_at(mat) != Compute::Bf16 {
        return None;
    }
    let x_rows = pick.rows / pick.repeat;
    let tune = Mx4Tune::at(&tree.knobs, plan_target(tree, x_rows));
    if tune.enabled() == 0
        || !pick.grid_fits_u32()
        || pick.rows < tune.min_rows()
        || pick.rows < pick.count().saturating_mul(tune.min_rpe())
    {
        return None;
    }
    Some(build_drafts(
        tree,
        &pick,
        out_form,
        None,
        0.0,
        Some((clamp_bits, (flags & 1) as u8)),
        None,
    ))
}

fn mix_site(tree: &Tree, at: T) -> Option<(PickSite, MixMatch)> {
    if !tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        || tree.compute_at(at) != Compute::Bf16
    {
        return None;
    }
    let m = match_mix(tree, at)?;
    if tree.compute_at(m.down) != Compute::Bf16 {
        return None;
    }
    let site = match_mx4_pick_any(tree, m.down, 64, Some(MAX_EXPERTS))?;
    (site.grid_fits_u32() && site.repeat == 1 && site.rows == m.x_rows * m.top_k && site.n() == m.n)
        .then_some((site, m))
}

fn match_down_mix(
    tree: &Tree,
    at: T,
    out_form: &'static dyn Stored,
    bias: Option<(T, u8)>,
) -> Option<Vec<Draft>> {
    let (site, m) = mix_site(tree, at)?;
    let tune = Mx4Tune::at(&tree.knobs, plan_target(tree, m.x_rows));
    if tune.enabled() == 0
        || tune.down_mix() == 0
        || (bias.is_some() && tune.fuse_add() == 0)
        || (site.planar && !planar_dmix_ok(&site, out_form, tune.dmix_res() == 3))
        || site.rows < tune.min_rows()
        || site.rows < site.count().saturating_mul(tune.min_rpe())
    {
        return None;
    }
    Some(build_drafts(
        tree,
        &site,
        out_form,
        None,
        0.0,
        None,
        Some((m.gates, m.g_bf16, m.top_k, bias)),
    ))
}

enum UpStage {
    Swiglu(PickSite, T, f32),
    Relu2(Relu2Site),
}

impl UpStage {
    fn pick(&self) -> &PickSite {
        match self {
            Self::Swiglu(s, _, _) => s,
            Self::Relu2(r) => &r.pick,
        }
    }
}

fn match_routed_ffn(
    tree: &Tree,
    at: T,
    out_form: &'static dyn Stored,
    bias: Option<(T, u8)>,
) -> Option<Vec<Draft>> {
    let (ds, m) = mix_site(tree, at)?;
    if tree.root(ds.x) {
        return None;
    }
    let up = if let Some((gs, w_up, lim)) = match_swiglu_pair(tree, ds.x) {
        UpStage::Swiglu(gs, w_up, lim)
    } else {
        let r = match_clamped_relu2_pick(tree, ds.x, 64)?;
        if tree.compute_at(r.mat) != Compute::Bf16 {
            return None;
        }
        UpStage::Relu2(r)
    };
    let gs = up.pick();
    if gs.n() != ds.k()
        || !gs.grid_fits_u32()
        || !gs.n().is_multiple_of(64)
        || gs.ids != ds.ids
        || gs.count() != ds.count()
        || gs.share != ds.share
        || gs.rows != ds.rows
        || gs.repeat != m.top_k
    {
        return None;
    }
    let tune = Mx4Tune::at(&tree.knobs, plan_target(tree, m.x_rows));
    if tune.enabled() == 0
        || tune.down_mix() == 0
        || tune.routed_ffn() == 0
        || (bias.is_some() && tune.fuse_add() == 0)
        || gs.rows < tune.min_rows()
        || gs.rows < gs.count().saturating_mul(tune.min_rpe())
    {
        return None;
    }
    let u = |v: Option<usize>| v.map(|x| x as u32);
    let sort_blocks = tune.sort_blocks();
    let raw_res = use_dmix_res_raw(tune.dmix_res(), out_form, ds.n(), ds.k(), 64);
    let is_swiglu = matches!(up, UpStage::Swiglu(..));
    let planar = gs.planar;
    if (planar && (!is_swiglu || !gs.n().is_multiple_of(BN_GU96) || !gs.k().is_multiple_of(512)))
        || (ds.planar && !planar_dmix_ok(&ds, out_form, tune.dmix_res() == 3))
    {
        return None;
    }
    let tile_m = if planar {
        if use_dmr_bm64(tune.bm(), Some(tune.gu_bm64_rpe()), gs.rows, gs.count()) {
            BM_SMALL
        } else {
            TILE
        }
    } else {
        pick_tile_m(
            &tune,
            gs.rows,
            gs.count(),
            is_swiglu && raw_res == 1 && gs.n().is_multiple_of(32),
        )
    };
    let dmix_res = if ds.planar {
        2 + u8::from(tune.dmix_res() == 3)
    } else if raw_res >= 2 && !tile_m.is_multiple_of(64) {
        1
    } else {
        raw_res
    };
    let (mut drafts, max_tiles, x_mode) = prep_drafts(
        tree,
        gs,
        m.x_rows,
        &tune,
        tile_m,
        (!planar, true, dmix_res >= 2 && gs.rows > tile_m),
    );
    let sh = usize::from(x_mode == 2);
    let mid_words = gs.rows * (gs.n() / 4) + (gs.rows * (gs.n() / BK)).div_ceil(4);
    let gu_bn96 = if planar {
        1
    } else if !is_swiglu || tile_m != TILE || !gs.n().is_multiple_of(BN_GU96) {
        0
    } else if tune.gu_bn96() >= 2 && gs.k().is_multiple_of(512) {
        2
    } else {
        u8::from(tune.gu_bn96() != 0 && gs.k().is_multiple_of(128))
    };
    let (lim_bits, relu2_flags) = match &up {
        UpStage::Swiglu(_, _, lim) => (lim.to_bits(), 0u8),
        UpStage::Relu2(r) => (r.clamp_bits, r.flags as u8),
    };
    let dmw = use_dmw(dmix_res == 0, tune.w4a8_wide(), m.x_rows, &ds, tile_m);
    let gu = GroupedMx4 {
        out_form,
        fused: is_swiglu,
        relu2: !is_swiglu,
        relu2_flags,
        gu_q: true,
        gu_bn96,
        planar,
        r2w: !is_swiglu && use_r2w(tune.w4a8_wide(), m.x_rows, gs.n(), gs.k(), tile_m),
        sorted_x: false,
        x_mode,
        dmix_bn256: false,
        dmix_res: 0,
        dmr_bm64: false,
        dmw: 0,
        shared: gs.shared(),
        g_bf16: false,
        bias_mode: 0,
        swiglu_lim: lim_bits,
        dmix_topk: 0,
        dmix_gn: 0,
        dmix_evict: 0,
        tile_m,
        max_tiles,
        sort_blocks,
        min_blocks: u(tune.min_blocks()),
        group_m: u(tune.group_m()),
        rows: gs.rows,
        n: gs.n(),
        k: gs.k(),
        count: gs.count(),
        stride: gs.n(),
        offset: 0,
        repeat: gs.repeat,
    };
    let dmix = GroupedMx4 {
        fused: false,
        relu2: false,
        relu2_flags: 0,
        gu_q: false,
        gu_bn96: 0,
        planar: ds.planar,
        r2w: false,
        sorted_x: true,
        x_mode: 0,
        dmix_bn256: dmix_res == 0
            && dmw == 0
            && use_dmix_bn256_raw(tune.dmix_bn256(), ds.n(), tile_m),
        dmix_res,
        dmr_bm64: dmix_res >= 2 && use_dmr_bm64(tune.bm(), tune.bm128_rpe(), ds.rows, ds.count()),
        dmw,
        g_bf16: m.g_bf16,
        bias_mode: bias.map_or(0, |(_, b)| b),
        swiglu_lim: 0,
        dmix_topk: m.top_k,
        dmix_gn: tune.dmix_gn() as u32,
        dmix_evict: tune.dmix_evict() as u32,
        n: ds.n(),
        k: ds.k(),
        stride: ds.n(),
        repeat: 1,
        ..gu
    };
    let mut gu_reads = vec![Read::Draft(sh), Read::Node(gs.w)];
    if let UpStage::Swiglu(_, w_up, _) = up {
        gu_reads.push(Read::Node(w_up));
    }
    gu_reads.extend([Read::Draft(2 + sh), Read::Draft(3 + sh)]);
    drafts.push(Draft::new(gu, gu_reads, mid_words));
    let dmix_reads = vec![
        Read::Draft(4 + sh),
        Read::Node(ds.w),
        Read::Node(m.gates),
        Read::Draft(2 + sh),
        Read::Draft(3 + sh),
    ];
    drafts.push(dmix_draft(
        tree,
        dmix,
        dmix_reads,
        m.x_rows * ds.n(),
        bias,
        &tune,
    ));
    Some(drafts)
}

fn match_add_mix(tree: &Tree, at: T, out_form: &'static dyn Stored) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) || node.args.len() != 2 {
        return None;
    }
    let (a, b, elems) = (node.args[0], node.args[1], tree.elements(at));
    for (mix, other) in [(a, b), (b, a)] {
        let oform = tree.node(other).form;
        if mix == other || tree.root(mix) || !plain_float(oform) || tree.elements(other) != elems {
            continue;
        }
        let bias = Some((other, if oform.name() == "bf16" { 2 } else { 1 }));
        if let Some(d) = match_routed_ffn(tree, mix, out_form, bias)
            .or_else(|| match_down_mix(tree, mix, out_form, bias))
        {
            return Some(d);
        }
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let out_form = tree.node(at).form;
    if !plain_float(out_form) {
        return None;
    }
    if let Some(d) = match_add_mix(tree, at, out_form)
        .or_else(|| match_routed_ffn(tree, at, out_form, None))
        .or_else(|| match_fused(tree, at, out_form))
        .or_else(|| match_relu2(tree, at, out_form))
        .or_else(|| match_down_mix(tree, at, out_form, None))
    {
        return Some(d);
    }
    let site = match_pick(tree, at, 64)?;
    Some(build_drafts(tree, &site, out_form, None, 0.0, None, None))
}

cuda_rule!("cuda_grouped_mx4", propose);
