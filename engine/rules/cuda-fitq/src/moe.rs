//! MoE picked CUDA FITQ 1.0 matmul lowering rule for `fitq_mix`.

use crate::{
    DECODE_HDR, FLAG_X_BF16, FLAG_Y_BF16, GEMM_THREADS, REDUCE_THREADS, TILE_SMEM, fitq_backend,
    fitq_source, gemm_load_est, pick_ob, plain_bf16, prep_f32_len, prep_load_est, prep_smem,
    prep_threads, reduce_load_est,
};
use tessera_device::{Backend, cuda_rule, needs, rocm_rule, sm_arch};
use tessera_graph::Order;
use tessera_linear::io::x_accepts;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::module::Target;
use tessera_lower::sites;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Read, Shape, Source, Step, T, Tree, load_key,
};

const SRC: &str = include_str!("fitq_moe.cu");

tessera_device::device_module!(moe_text = Cuda("fitq_moe.kernel", SRC, DECODE_HDR));
tessera_device::device_module!(moe_rocm = Rocm("fitq_moe.kernel", SRC, DECODE_HDR));

fn moe_source<'a>(
    rocm: bool,
    entry: &'static str,
    defs: impl IntoIterator<Item = (&'a str, usize)>,
) -> Source {
    fitq_source(rocm, moe_text(), moe_rocm(), entry, defs)
}

tessera_lower::knob_table! {
    kernel "cuda_fitq_moe_mma" as FitqMoeTune;
    moe_mma_min_rows = 32, knob 8..=1024;
    moe_mma_nt = 4, knob 1..=8;
    moe_split_target = 96, knob 16..=256;
    moe_max_splits = 8, knob 1..=32;
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fitq_moe_prep",
    sizes = [self.rows, self.k],
    work = self.rows * self.k,
    guess = GUESS * 0.05,
    order = Order::PerConfig,
    needs = needs(fitq_backend(self.rocm), prep_smem(self.k), prep_threads(self.k)),
    accepts = moe_accepts(
        input,
        form,
        self.form,
        plain_bf16(form) == Some((self.flags & FLAG_X_BF16) != 0),
    ),
    emits = form.name() == "f32",
    source = moe_source(self.rocm, "fitq_moe_prep", [("FITQ_SMEM", self.k.min(8192) + 32)]),
    launches = moe_prep_launches,
    shape = Shape::grid((self.rows, 1), prep_threads(self.k)),
    load = moe_prep_load,
    load_key = load_key((self.rocm, self.rows, self.k, self.repeat, self.first, self.flags)),
)]
struct FitqMoePrep {
    rocm: bool,
    rows: usize,
    k: usize,
    repeat: usize,
    first: usize,
    flags: u32,
    form: &'static dyn Stored,
}

fn moe_accepts(input: usize, form: &dyn Stored, w_form: &dyn Stored, x_ok: bool) -> bool {
    match input {
        0 => x_ok,
        1 => form.name() == w_form.name(),
        2 => form.name() == "u32",
        _ => false,
    }
}

fn moe_launch(step: &Step, dims: &[usize], shape: Shape, flags: u32) -> Vec<Launch> {
    let mut launch = Launch::plain(step, dims, shape);
    launch.args.push(Arg::value(&flags));
    vec![launch]
}

fn moe_prep_launches(k: &FitqMoePrep, step: &Step) -> Vec<Launch> {
    moe_launch(
        step,
        &[k.rows, k.k, k.repeat, k.first],
        k.shape().expect("grid"),
        k.flags,
    )
}

fn moe_prep_load(k: &FitqMoePrep, _: usize) -> Option<Load> {
    prep_load_est(k.rows, k.k, k.flags)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fitq_moe_gemm",
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    needs = needs(fitq_backend(self.rocm), self.ob * 4 + TILE_SMEM, GEMM_THREADS),
    accepts = moe_accepts(input, form, self.form, form.name() == "f32"),
    emits = x_accepts(self.flags & FLAG_Y_BF16 != 0, form),
    source = moe_source(self.rocm, "fitq_moe_gemm", []),
    launches = moe_gemm_launches,
    shape = Shape::grid((self.n / self.ob, self.rows), GEMM_THREADS),
    load = moe_gemm_load,
    load_key = load_key((self.rocm, self.rows, self.n, self.k, self.ob, self.first, self.flags)),
)]
struct FitqMoeGemm {
    rocm: bool,
    rows: usize,
    n: usize,
    k: usize,
    ob: usize,
    first: usize,
    flags: u32,
    form: &'static dyn Stored,
}

fn moe_gemm_launches(k: &FitqMoeGemm, step: &Step) -> Vec<Launch> {
    moe_launch(
        step,
        &[k.rows, k.n, k.k, k.ob, k.first],
        k.shape().expect("grid"),
        k.flags,
    )
}

fn moe_gemm_load(k: &FitqMoeGemm, _: usize) -> Option<Load> {
    let y_w = if (k.flags & FLAG_Y_BF16) != 0 { 2 } else { 4 };
    gemm_load_est(
        (k.n / k.ob) * k.rows,
        k.k,
        1,
        vec![(k.rows * k.n * k.k / 2) as f64, (k.rows * k.k) as f64],
        (k.rows * k.n * y_w) as f64,
        (k.ob * 4) as f64,
    )
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fitq_moe_bin",
    sizes = [self.rows, self.experts],
    work = self.rows,
    guess = GUESS * 0.01,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, 0, GEMM_THREADS),
    accepts = input == 0 && form.name() == "u32",
    emits = form.name() == "f32",
    source = moe_source(false, "fitq_moe_bin", []),
    launches = moe_bin_launches,
    shape = Shape::grid((1, 1), GEMM_THREADS),
    load = moe_bin_load,
    load_key = load_key((self.rows, self.experts, self.first, self.bm)),
)]
struct FitqMoeBin {
    rows: usize,
    experts: usize,
    first: usize,
    bm: usize,
}

fn moe_bin_launches(k: &FitqMoeBin, step: &Step) -> Vec<Launch> {
    vec![Launch::plain(
        step,
        &[k.rows, k.experts, k.first, k.bm],
        k.shape().expect("grid"),
    )]
}

fn moe_bin_load(k: &FitqMoeBin, _: usize) -> Option<Load> {
    Some(Load {
        threads: GEMM_THREADS,
        group: GEMM_THREADS,
        trips: k.rows.div_ceil(GEMM_THREADS).max(1) as f64,
        reads: vec![(k.rows * 4) as f64],
        written: (bin_f32_len(k.rows, k.experts, k.bm) * 4) as f64,
        ..Load::default()
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fitq_moe_mma",
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k,
    guess = GUESS * 0.05,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, 4096, GEMM_THREADS),
    accepts = moe_mma_accepts(input, form, self.form),
    emits = x_accepts(self.flags & FLAG_Y_BF16 != 0, form),
    source = moe_source(false, "fitq_moe_mma", [("FITQ_MOE_NT", self.nt)]),
    launches = moe_mma_launches,
    shape = Shape::grid((self.n / 128, self.max_tiles), GEMM_THREADS),
    load = moe_mma_load,
    load_key = load_key((self.rows, self.experts, self.n, self.k, self.nt, self.flags)),
)]
struct FitqMoeMma {
    rows: usize,
    experts: usize,
    n: usize,
    k: usize,
    nt: usize,
    max_tiles: usize,
    flags: u32,
    form: &'static dyn Stored,
}

fn moe_mma_accepts(input: usize, form: &dyn Stored, w_form: &dyn Stored) -> bool {
    match input {
        0 | 2 => form.name() == "f32",
        1 => form.name() == w_form.name(),
        _ => false,
    }
}

fn moe_mma_launches(k: &FitqMoeMma, step: &Step) -> Vec<Launch> {
    moe_launch(
        step,
        &[k.rows, k.experts, k.n, k.k],
        k.shape().expect("grid"),
        k.flags,
    )
}

fn moe_mma_load(k: &FitqMoeMma, _: usize) -> Option<Load> {
    let y_w = if (k.flags & FLAG_Y_BF16) != 0 { 2 } else { 4 };
    gemm_load_est(
        (k.n / 128) * k.max_tiles,
        k.k / 2,
        k.nt * 8,
        vec![(k.experts * k.n * k.k / 2) as f64, (k.rows * k.k) as f64],
        (k.rows * k.n * y_w) as f64,
        4096.0,
    )
}

fn moe_max_tiles(rows: usize, experts: usize, bm: usize) -> usize {
    experts + 1 + rows / bm
}

fn bin_f32_len(rows: usize, experts: usize, bm: usize) -> usize {
    1 + 2 * (experts + 1) + rows + 3 * moe_max_tiles(rows, experts, bm)
}

fn pick_moe_nt(want: usize) -> usize {
    for nt in [1, 2, 4, 8] {
        if want <= nt {
            return nt;
        }
    }
    8
}

#[derive(Clone, Copy, Debug)]
struct MoeSplit {
    rocm: bool,
    rows: usize,
    n: usize,
    k: usize,
    ob: usize,
    splits: usize,
    first: usize,
    form: &'static dyn Stored,
}

impl MoeSplit {
    fn dims(self) -> [usize; 6] {
        [self.rows, self.n, self.k, self.ob, self.splits, self.first]
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fitq_moe_split",
    sizes = [self.s.rows, self.s.n, self.s.k, self.s.splits],
    work = self.s.rows * self.s.n * self.s.k,
    guess = GUESS * 0.09,
    order = Order::PerConfig,
    needs = needs(fitq_backend(self.s.rocm), TILE_SMEM, GEMM_THREADS),
    accepts = moe_accepts(input, form, self.s.form, form.name() == "f32"),
    emits = form.name() == "f32",
    source = moe_source(self.s.rocm, "fitq_moe_split", []),
    launches = moe_split_launches,
    shape = Shape::grid((self.s.n / self.s.ob, self.s.rows * self.s.splits), GEMM_THREADS),
    load = moe_split_load,
    load_key = load_key((self.s.rocm, self.s.dims())),
)]
struct FitqMoeSplit {
    s: MoeSplit,
}

fn moe_split_launches(k: &FitqMoeSplit, step: &Step) -> Vec<Launch> {
    vec![Launch::plain(step, &k.s.dims(), k.shape().expect("grid"))]
}

fn moe_split_load(k: &FitqMoeSplit, _: usize) -> Option<Load> {
    let s = k.s;
    gemm_load_est(
        (s.n / s.ob) * s.rows * s.splits,
        s.k / s.splits,
        1,
        vec![(s.rows * s.n * s.k / 2) as f64, (s.rows * s.k) as f64],
        (s.rows * s.splits * s.n * 4) as f64,
        TILE_SMEM as f64,
    )
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fitq_moe_reduce",
    sizes = [self.s.rows, self.s.n, self.s.splits],
    work = self.s.rows * self.s.n * self.s.splits,
    guess = GUESS * 0.01,
    order = Order::PerConfig,
    needs = needs(fitq_backend(self.s.rocm), self.s.ob * 4, REDUCE_THREADS),
    accepts = moe_reduce_accepts(input, form, self.s.form),
    emits = x_accepts(self.flags & FLAG_Y_BF16 != 0, form),
    source = moe_source(self.s.rocm, "fitq_moe_reduce", []),
    launches = moe_reduce_launches,
    shape = Shape::grid((self.s.n / self.s.ob, self.s.rows), REDUCE_THREADS),
    load = moe_reduce_load,
    load_key = load_key((self.s.rocm, self.s.dims(), self.flags)),
)]
struct FitqMoeReduce {
    s: MoeSplit,
    flags: u32,
}

fn moe_reduce_accepts(input: usize, form: &dyn Stored, w_form: &dyn Stored) -> bool {
    match input {
        0 | 3 => form.name() == "f32",
        1 => form.name() == w_form.name(),
        2 => form.name() == "u32",
        _ => false,
    }
}

fn moe_reduce_launches(k: &FitqMoeReduce, step: &Step) -> Vec<Launch> {
    moe_launch(step, &k.s.dims(), k.shape().expect("grid"), k.flags)
}

fn moe_reduce_load(k: &FitqMoeReduce, _: usize) -> Option<Load> {
    let s = k.s;
    reduce_load_est(s.rows, s.n, s.ob, s.splits, k.flags)
}

fn pick_moe_splits(rows: usize, n: usize, k: usize, ob: usize, tune: &FitqMoeTune) -> usize {
    if k < 512 {
        return 1;
    }
    let blocks = (n / ob) * rows;
    if blocks == 0 || blocks >= tune.moe_split_target() || (blocks >= 24 && k < 3072) {
        return 1;
    }
    (tune.moe_split_target() / blocks)
        .clamp(1, tune.moe_max_splits())
        .min((k / 128).max(1))
}

fn propose(tree: &Tree, at: T, rocm: bool) -> Option<Vec<Draft>> {
    let y_bf16 = plain_bf16(writable(tree.node(at).form))?;
    let site: sites::Matmul = tree.site(at)?;
    let pick = site.picked?;
    if site.form.name() != "fitq_mix" || tree.node(pick.ids).form.name() != "u32" {
        return None;
    }
    if site.n == 0 || site.k == 0 || !site.n.is_multiple_of(16) || !site.k.is_multiple_of(16) {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(site.x).form)?;
    let x_elems = tree.elements(site.x);
    if x_elems == 0 || !x_elems.is_multiple_of(site.k) {
        return None;
    }
    let x_rows = x_elems / site.k;
    if x_rows == 0 || !site.m.is_multiple_of(x_rows) || site.m / x_rows != pick.repeat {
        return None;
    }
    let first = pick.first.unwrap_or(0);
    let flags = if x_bf16 { FLAG_X_BF16 } else { 0 } | if y_bf16 { FLAG_Y_BF16 } else { 0 };
    let ob = pick_ob(site.n);
    let prep = FitqMoePrep {
        rocm,
        rows: site.m,
        k: site.k,
        repeat: pick.repeat,
        first,
        flags,
        form: site.form,
    };
    let experts = *tree.node(site.w).shape.first()?;
    let target = Target {
        rows: x_rows as u64,
        chip: &tree.chip,
    };
    let tune = FitqMoeTune::at(&tree.knobs, target);
    if !rocm
        && experts > 0
        && ob == 128
        && site.k.is_multiple_of(32)
        && site.m >= tune.moe_mma_min_rows()
        && sm_arch(&tree.chip).is_some_and(|v| v >= 80)
    {
        let nt = pick_moe_nt(tune.moe_mma_nt());
        let bm = nt * 8;
        let max_tiles = moe_max_tiles(site.m, experts, bm);
        let bin = FitqMoeBin {
            rows: site.m,
            experts,
            first,
            bm,
        };
        let mma = FitqMoeMma {
            rows: site.m,
            experts,
            n: site.n,
            k: site.k,
            nt,
            max_tiles,
            flags,
            form: site.form,
        };
        return Some(vec![
            Draft::new(
                prep,
                [Read::Node(site.x), Read::Node(site.w), Read::Node(pick.ids)],
                prep_f32_len(site.m, site.k),
            ),
            Draft::new(
                bin,
                [Read::Node(pick.ids)],
                bin_f32_len(site.m, experts, bm),
            ),
            Draft::new(
                mma,
                [Read::Draft(0), Read::Node(site.w), Read::Draft(1)],
                site.m * site.n,
            ),
        ]);
    }
    let splits = pick_moe_splits(site.m, site.n, site.k, ob, &tune);
    if splits > 1 {
        let s = MoeSplit {
            rocm,
            rows: site.m,
            n: site.n,
            k: site.k,
            ob,
            splits,
            first,
            form: site.form,
        };
        let split = FitqMoeSplit { s };
        let reduce = FitqMoeReduce { s, flags };
        return Some(vec![
            Draft::new(
                prep,
                [Read::Node(site.x), Read::Node(site.w), Read::Node(pick.ids)],
                prep_f32_len(site.m, site.k),
            ),
            Draft::new(
                split,
                [Read::Draft(0), Read::Node(site.w), Read::Node(pick.ids)],
                site.m * splits * site.n,
            ),
            Draft::new(
                reduce,
                [
                    Read::Draft(0),
                    Read::Node(site.w),
                    Read::Node(pick.ids),
                    Read::Draft(1),
                ],
                site.m * site.n,
            ),
        ]);
    }
    let gemm = FitqMoeGemm {
        rocm,
        rows: site.m,
        n: site.n,
        k: site.k,
        ob,
        first,
        flags,
        form: site.form,
    };
    Some(vec![
        Draft::new(
            prep,
            [Read::Node(site.x), Read::Node(site.w), Read::Node(pick.ids)],
            prep_f32_len(site.m, site.k),
        ),
        Draft::new(
            gemm,
            [Read::Draft(0), Read::Node(site.w), Read::Node(pick.ids)],
            site.m * site.n,
        ),
    ])
}

fn propose_cuda(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(tree, at, false)
}

fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(tree, at, true)
}

cuda_rule!("cuda_fitq_moe", propose_cuda);
rocm_rule!("rocm_fitq_moe", propose_rocm);
