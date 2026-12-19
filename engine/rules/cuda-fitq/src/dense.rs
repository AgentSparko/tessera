//! Dense CUDA FITQ 1.0 matmul lowering rule.

use crate::{
    DECODE_HDR, FLAG_X_BF16, FLAG_Y_BF16, GEMM_THREADS, REDUCE_THREADS, TILE_SMEM, fitq_backend,
    fitq_source, gemm_load_est, pick_ob, plain_bf16, prep_f32_len, prep_load_est, prep_smem,
    prep_threads, reduce_load_est,
};
use tessera_device::io::{weight_x_accepts, x_accepts};
use tessera_device::{Backend, cuda_rule, needs, rocm_rule, sm_arch};
use tessera_graph::{Op, Order};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Read, Shape, Source, Step, T, Term, Tree, load_key,
};
use tessera_mem::fitq::parse_form;

const SRC: &str = include_str!("fitq_dense.cu");

tessera_device::device_module!(dense_text = Cuda("fitq_dense.kernel", SRC, DECODE_HDR));
tessera_device::device_module!(dense_rocm = Rocm("fitq_dense.kernel", SRC, DECODE_HDR));

fn dense_source<'a>(
    rocm: bool,
    entry: &'static str,
    defs: impl IntoIterator<Item = (&'a str, usize)>,
) -> Source {
    fitq_source(rocm, dense_text(), dense_rocm(), entry, defs)
}

tessera_lower::knob_table! {
    kernel "cuda_fitq_dense_split" as FitqSplitTune;
    split_target = 96, knob 16..=256;
    max_splits = 24, knob 1..=64;
    max_split_gx = 32, knob 0..=64;
    mma_min_m = 2, knob 1..=256;
    mma_max_nt = 8, knob 1..=8;
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fitq_dense_prep",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    guess = GUESS * 0.05,
    order = Order::PerConfig,
    needs = needs(fitq_backend(self.rocm), prep_smem(self.k), prep_threads(self.k)),
    accepts = weight_x_accepts(input, self.flags & FLAG_X_BF16 != 0, self.form, form),
    emits = form.name() == "f32",
    source = dense_source(self.rocm, "fitq_dense_prep", [("FITQ_SMEM", self.k.min(8192) + 32)]),
    launches = prep_launches,
    shape = Shape::grid((self.m, 1), prep_threads(self.k)),
    load = prep_load,
    load_key = load_key((self.rocm, self.m, self.k, self.flags, self.form.name())),
)]
struct FitqDensePrep {
    rocm: bool,
    m: usize,
    k: usize,
    flags: u32,
    form: &'static dyn Stored,
}

fn prep_launches(k: &FitqDensePrep, step: &Step) -> Vec<Launch> {
    let mut launch = Launch::plain(step, &[k.m, k.k], k.shape().expect("grid"));
    launch.args.push(Arg::value(&k.flags));
    vec![launch]
}

fn prep_load(k: &FitqDensePrep, _: usize) -> Option<Load> {
    prep_load_est(k.m, k.k, k.flags)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fitq_dense_gemm",
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    needs = needs(fitq_backend(self.rocm), self.bm * self.ob * 4 + TILE_SMEM, GEMM_THREADS),
    accepts = gemm_accepts(self, input, form),
    emits = x_accepts(self.flags & FLAG_Y_BF16 != 0, form),
    source = dense_source(
        self.rocm,
        "fitq_dense_gemm",
        [("FITQ_BM", self.bm), ("FITQ_CODE_ID", self.code_id)]
    ),
    launches = gemm_launches,
    shape = Shape::grid((self.n / self.ob, self.m.div_ceil(self.bm)), GEMM_THREADS),
    load = gemm_load,
    load_key = load_key((self.rocm, self.m, self.n, self.k, self.ob, self.bm, self.flags, self.form.name())),
)]
struct FitqDenseGemm {
    rocm: bool,
    m: usize,
    n: usize,
    k: usize,
    ob: usize,
    bm: usize,
    code_id: usize,
    flags: u32,
    form: &'static dyn Stored,
}

fn gemm_accepts(k: &FitqDenseGemm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.form.name(),
        _ => false,
    }
}

fn gemm_launches(k: &FitqDenseGemm, step: &Step) -> Vec<Launch> {
    let mut launch = Launch::plain(step, &[k.m, k.n, k.k, k.ob], k.shape().expect("grid"));
    launch.args.push(Arg::value(&k.flags));
    vec![launch]
}

fn gemm_load(k: &FitqDenseGemm, _: usize) -> Option<Load> {
    let y_w = if (k.flags & FLAG_Y_BF16) != 0 { 2 } else { 4 };
    let blocks = (k.n / k.ob) * k.m.div_ceil(k.bm);
    gemm_load_est(
        blocks,
        k.k,
        k.bm,
        vec![k.form.bytes(k.n * k.k) as f64, (k.m * k.k) as f64],
        (k.m * k.n * y_w) as f64,
        (k.bm * k.ob * 4) as f64,
    )
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fitq_dense_split",
    sizes = [self.n, self.k, self.splits],
    work = self.n * self.k,
    guess = GUESS * 0.09,
    order = Order::PerConfig,
    needs = needs(fitq_backend(self.rocm), TILE_SMEM, GEMM_THREADS),
    accepts = gemm_accepts_base(input, form, self.form),
    emits = form.name() == "f32",
    source = dense_source(self.rocm, "fitq_dense_split", [("FITQ_CODE_ID", self.code_id)]),
    launches = split_launches,
    shape = Shape::grid((self.n / self.ob, self.splits), GEMM_THREADS),
    load = split_load,
    load_key = load_key((self.rocm, self.n, self.k, self.ob, self.splits, self.form.name())),
)]
struct FitqDenseSplit {
    rocm: bool,
    n: usize,
    k: usize,
    ob: usize,
    splits: usize,
    code_id: usize,
    form: &'static dyn Stored,
}

fn gemm_accepts_base(input: usize, form: &dyn Stored, w_form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == w_form.name(),
        _ => false,
    }
}

fn split_launches(k: &FitqDenseSplit, step: &Step) -> Vec<Launch> {
    vec![Launch::plain(
        step,
        &[k.n, k.k, k.ob, k.splits],
        k.shape().expect("grid"),
    )]
}

fn split_load(k: &FitqDenseSplit, _: usize) -> Option<Load> {
    gemm_load_est(
        (k.n / k.ob) * k.splits,
        k.k / k.splits,
        1,
        vec![k.form.bytes(k.n * k.k) as f64, k.k as f64],
        (k.splits * k.n * 4) as f64,
        TILE_SMEM as f64,
    )
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fitq_dense_reduce",
    sizes = [self.n, self.splits],
    work = self.n * self.splits,
    guess = GUESS * 0.01,
    order = Order::PerConfig,
    needs = needs(fitq_backend(self.rocm), self.ob * 4, REDUCE_THREADS),
    accepts = reduce_accepts(self, input, form),
    emits = x_accepts(self.flags & FLAG_Y_BF16 != 0, form),
    source = dense_source(self.rocm, "fitq_dense_reduce", [("FITQ_CODE_ID", self.code_id)]),
    launches = reduce_launches,
    shape = Shape::grid((self.n / self.ob, 1), REDUCE_THREADS),
    load = reduce_load,
    load_key = load_key((self.rocm, self.n, self.k, self.ob, self.splits, self.flags, self.form.name())),
)]
struct FitqDenseReduce {
    rocm: bool,
    n: usize,
    k: usize,
    ob: usize,
    splits: usize,
    code_id: usize,
    flags: u32,
    form: &'static dyn Stored,
}

fn reduce_accepts(k: &FitqDenseReduce, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 2 => form.name() == "f32",
        1 => form.name() == k.form.name(),
        _ => false,
    }
}

fn reduce_launches(k: &FitqDenseReduce, step: &Step) -> Vec<Launch> {
    let mut launch = Launch::plain(step, &[k.n, k.k, k.ob, k.splits], k.shape().expect("grid"));
    launch.args.push(Arg::value(&k.flags));
    vec![launch]
}

fn reduce_load(k: &FitqDenseReduce, _: usize) -> Option<Load> {
    reduce_load_est(1, k.n, k.ob, k.splits, k.flags)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fitq_dense_mma",
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.05,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, 4096, GEMM_THREADS),
    accepts = gemm_accepts_base(input, form, self.form),
    emits = x_accepts(self.flags & FLAG_Y_BF16 != 0, form),
    source = dense_source(
        false,
        "fitq_dense_mma",
        [("FITQ_MMA_NT", self.nt), ("FITQ_CODE_ID", self.code_id)]
    ),
    launches = mma_launches,
    shape = Shape::grid((self.n / 128, self.m.div_ceil(self.nt * 8)), GEMM_THREADS),
    load = mma_load,
    load_key = load_key((self.m, self.n, self.k, self.nt, self.flags, self.form.name())),
)]
struct FitqDenseMma {
    m: usize,
    n: usize,
    k: usize,
    nt: usize,
    code_id: usize,
    flags: u32,
    form: &'static dyn Stored,
}

fn mma_launches(k: &FitqDenseMma, step: &Step) -> Vec<Launch> {
    let mut launch = Launch::plain(step, &[k.m, k.n, k.k], k.shape().expect("grid"));
    launch.args.push(Arg::value(&k.flags));
    vec![launch]
}

fn mma_load(k: &FitqDenseMma, _: usize) -> Option<Load> {
    let y_w = if (k.flags & FLAG_Y_BF16) != 0 { 2 } else { 4 };
    let blocks = (k.n / 128) * k.m.div_ceil(k.nt * 8);
    gemm_load_est(
        blocks,
        k.k / 2,
        k.nt * 8,
        vec![k.form.bytes(k.n * k.k) as f64, (k.m * k.k) as f64],
        (k.m * k.n * y_w) as f64,
        4096.0,
    )
}

fn pick_mma_nt(m: usize, max_nt: usize) -> usize {
    let want = m.div_ceil(8).min(max_nt);
    for nt in [1, 2, 4, 8] {
        if want <= nt {
            return nt;
        }
    }
    8
}

fn pick_splits(m: usize, n: usize, k: usize, ob: usize, tune: &FitqSplitTune) -> usize {
    if m != 1 || k < 512 {
        return 1;
    }
    let gx = n / ob;
    if gx > tune.max_split_gx() {
        return 1;
    }
    (tune.split_target() / gx)
        .clamp(1, tune.max_splits())
        .min((k / 64).max(1))
}

fn propose(tree: &Tree, at: T, rocm: bool) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x_t, w_t] = node.args[..] else {
        return None;
    };
    if !tree.leaf(w_t) {
        return None;
    }
    let w_node = tree.node(w_t);
    let code = parse_form(w_node.form.name())?;
    let [n, k] = w_node.shape[..] else {
        return None;
    };
    if n == 0 || k == 0 || !n.is_multiple_of(16) || !k.is_multiple_of(16) {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(x_t).form)?;
    let y_bf16 = plain_bf16(writable(node.form))?;
    let x_elems = tree.elements(x_t);
    if x_elems == 0 || !x_elems.is_multiple_of(k) {
        return None;
    }
    let m = x_elems / k;
    let flags = if x_bf16 { FLAG_X_BF16 } else { 0 } | if y_bf16 { FLAG_Y_BF16 } else { 0 };
    let ob = pick_ob(n);
    let bm = if m == 1 {
        1
    } else if m <= 4 || code == tessera_mem::fitq::FitqCode::Plain8 {
        4
    } else {
        6
    };
    let prep = FitqDensePrep {
        rocm,
        m,
        k,
        flags,
        form: w_node.form,
    };
    let target = Target {
        rows: m as u64,
        chip: &tree.chip,
    };
    let tune = FitqSplitTune::at(&tree.knobs, target);
    let splits = pick_splits(m, n, k, ob, &tune);
    if splits > 1 {
        let split = FitqDenseSplit {
            rocm,
            n,
            k,
            ob,
            splits,
            code_id: code.id() as usize,
            form: w_node.form,
        };
        let reduce = FitqDenseReduce {
            rocm,
            n,
            k,
            ob,
            splits,
            code_id: code.id() as usize,
            flags,
            form: w_node.form,
        };
        return Some(vec![
            Draft::new(prep, [Read::Node(x_t), Read::Node(w_t)], prep_f32_len(m, k)),
            Draft::new(split, [Read::Draft(0), Read::Node(w_t)], splits * n),
            Draft::new(
                reduce,
                [Read::Draft(0), Read::Node(w_t), Read::Draft(1)],
                m * n,
            ),
        ]);
    }
    if !rocm
        && ob == 128
        && k.is_multiple_of(32)
        && m >= tune.mma_min_m()
        && sm_arch(&tree.chip).is_some_and(|v| v >= 80)
    {
        let mma = FitqDenseMma {
            m,
            n,
            k,
            nt: pick_mma_nt(m, tune.mma_max_nt()),
            code_id: code.id() as usize,
            flags,
            form: w_node.form,
        };
        return Some(vec![
            Draft::new(prep, [Read::Node(x_t), Read::Node(w_t)], prep_f32_len(m, k)),
            Draft::new(mma, [Read::Draft(0), Read::Node(w_t)], m * n),
        ]);
    }
    let gemm = FitqDenseGemm {
        rocm,
        m,
        n,
        k,
        ob,
        bm,
        code_id: code.id() as usize,
        flags,
        form: w_node.form,
    };
    Some(vec![
        Draft::new(prep, [Read::Node(x_t), Read::Node(w_t)], prep_f32_len(m, k)),
        Draft::new(gemm, [Read::Draft(0), Read::Node(w_t)], m * n),
    ])
}

fn propose_cuda(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(tree, at, false)
}

fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(tree, at, true)
}

cuda_rule!("cuda_fitq_dense", propose_cuda);
rocm_rule!("rocm_fitq_dense", propose_rocm);
