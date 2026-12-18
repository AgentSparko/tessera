//! MoE picked CUDA FITQ 1.0 matmul lowering rule for `fitq_mix`.

use crate::{
    DECODE_HDR, FLAG_X_BF16, FLAG_Y_BF16, GEMM_THREADS, TILE_SMEM, gemm_load_est, pick_ob,
    plain_bf16, prep_f32_len, prep_load_est, prep_smem, prep_threads,
};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_linear::io::x_accepts;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::sites;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Read, Shape, Step, T, Tree, load_key,
};

const SRC: &str = include_str!("fitq_moe.cu");

tessera_device::device_module!(
    moe_text,
    moe_source_with = Cuda("fitq_moe.kernel", SRC, DECODE_HDR)
);

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fitq_moe_prep",
    sizes = [self.rows, self.k],
    work = self.rows * self.k,
    guess = GUESS * 0.05,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, prep_smem(self.k), prep_threads(self.k)),
    accepts = moe_accepts(
        input,
        form,
        self.form,
        plain_bf16(form) == Some((self.flags & FLAG_X_BF16) != 0),
    ),
    emits = form.name() == "f32",
    source = moe_source_with("fitq_moe_prep", [("FITQ_SMEM", self.k.min(8192) + 32)]),
    launches = moe_prep_launches,
    shape = Shape::grid((self.rows, 1), prep_threads(self.k)),
    load = moe_prep_load,
    load_key = load_key((self.rows, self.k, self.repeat, self.first, self.flags)),
)]
struct FitqMoePrep {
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
    needs = needs(Backend::Cuda, self.ob * 4 + TILE_SMEM, GEMM_THREADS),
    accepts = moe_accepts(input, form, self.form, form.name() == "f32"),
    emits = x_accepts(self.flags & FLAG_Y_BF16 != 0, form),
    source = moe_source_with("fitq_moe_gemm", []),
    launches = moe_gemm_launches,
    shape = Shape::grid((self.n / self.ob, self.rows), GEMM_THREADS),
    load = moe_gemm_load,
    load_key = load_key((self.rows, self.n, self.k, self.ob, self.first, self.flags)),
)]
struct FitqMoeGemm {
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

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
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
        rows: site.m,
        k: site.k,
        repeat: pick.repeat,
        first,
        flags,
        form: site.form,
    };
    let gemm = FitqMoeGemm {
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

cuda_rule!("cuda_fitq_moe", propose);
