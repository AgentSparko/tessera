//! Dense CUDA FITQ 1.0 matmul lowering rule.

use crate::{
    DECODE_HDR, FLAG_X_BF16, FLAG_Y_BF16, GEMM_THREADS, PREP_THREADS, gemm_load_est, pick_ob,
    plain_bf16, prep_f32_len, prep_load_est, prep_smem,
};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Op, Order};
use tessera_linear::io::{weight_x_accepts, x_accepts};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Read, Shape, Step, T, Term, Tree, load_key,
};
use tessera_mem::fitq::parse_form;

const SRC: &str = include_str!("fitq_dense.cu");

tessera_device::device_module!(
    dense_text,
    dense_source_with = Cuda("fitq_dense.kernel", SRC, DECODE_HDR)
);

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fitq_dense_prep",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    guess = GUESS * 0.05,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, prep_smem(self.k), PREP_THREADS),
    accepts = weight_x_accepts(input, self.flags & FLAG_X_BF16 != 0, self.form, form),
    emits = form.name() == "f32",
    source = dense_source_with("fitq_dense_prep", [("FITQ_SMEM", self.k.min(8192) + 32)]),
    launches = prep_launches,
    shape = Shape::grid((self.m, 1), PREP_THREADS),
    load = prep_load,
    load_key = load_key((self.m, self.k, self.flags, self.form.name())),
)]
struct FitqDensePrep {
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
    needs = needs(Backend::Cuda, self.bm * self.ob * 4, GEMM_THREADS),
    accepts = gemm_accepts(self, input, form),
    emits = x_accepts(self.flags & FLAG_Y_BF16 != 0, form),
    source = dense_source_with("fitq_dense_gemm", [("FITQ_BM", self.bm)]),
    launches = gemm_launches,
    shape = Shape::grid((self.n / self.ob, self.m.div_ceil(self.bm)), GEMM_THREADS),
    load = gemm_load,
    load_key = load_key((self.m, self.n, self.k, self.ob, self.bm, self.flags, self.form.name())),
)]
struct FitqDenseGemm {
    m: usize,
    n: usize,
    k: usize,
    ob: usize,
    bm: usize,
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

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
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
    parse_form(w_node.form.name())?;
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
    } else if m <= 4 {
        4
    } else {
        8
    };
    let prep = FitqDensePrep {
        m,
        k,
        flags,
        form: w_node.form,
    };
    let gemm = FitqDenseGemm {
        m,
        n,
        k,
        ob,
        bm,
        flags,
        form: w_node.form,
    };
    Some(vec![
        Draft::new(prep, [Read::Node(x_t), Read::Node(w_t)], prep_f32_len(m, k)),
        Draft::new(gemm, [Read::Draft(0), Read::Node(w_t)], m * n),
    ])
}

cuda_rule!("cuda_fitq_dense", propose);
