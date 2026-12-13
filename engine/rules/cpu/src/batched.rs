//! Packed SIMD batched matmul on CPU.

use tessera_codegen::prelude::*;
use tessera_graph::Op;
use tessera_lower::{Draft, GUESS, Kernel, Launch, Shape, Step, T, Term, Tree, ZoneKind, source};

const TARGET_TASKS: usize = 48;

/// One thread per `(batch, row_strip, 32-col block)`.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn cpu_batched(
    x: Buf<F32>,
    w: Buf<F32>,
    mut out: BufMut<F32>,
    batches: u32,
    m: u32,
    n: u32,
    k: u32,
    stripes: u32,
    strip: u32,
) {
    let blocks = (n + 31) / 32;
    let per_b = stripes * blocks;
    let batch = gid() / per_b;
    if batch >= batches {
        return;
    }
    let rem = gid() - batch * per_b;
    let row0 = (rem / blocks) * strip;
    let col = (rem % blocks) * 32;
    if row0 >= m {
        return;
    }
    let rows = if m - row0 < strip { m - row0 } else { strip };
    let cols = if n - col < 32 { n - col } else { 32 };
    out.batched_dots(x, w, batch, row0, rows, (col << 6) | cols, m, n, k);
}

/// Packed SIMD batched matmul for 3D+ `w[batches, n, k]`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_batched",
    sizes = [self.batches, self.m, self.n, self.k],
    work = self.batches * self.m * self.n * self.k,
    guess = GUESS / 8.0,
    runs_on = ZoneKind::Cpu,
    source = source("cpu_batched", cpu_batched_ir()),
    launches = batched_launches,
)]
struct CpuBatched {
    batches: usize,
    m: usize,
    n: usize,
    k: usize,
}

fn batched_launches(k: &CpuBatched, step: &Step) -> Vec<Launch> {
    let blocks = k.n.div_ceil(32);
    let max_stripes = k.m.div_ceil(32).max(1);
    let stripes = TARGET_TASKS
        .div_ceil((k.batches * blocks).max(1))
        .clamp(1, max_stripes);
    let strip = k.m.div_ceil(stripes);
    let shape = Shape::Grid {
        across: k.batches * stripes * blocks,
        down: 1,
        threads: 1,
    };
    vec![Launch::plain(
        step,
        &[k.batches, k.m, k.n, k.k, stripes, strip],
        shape,
    )]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) || node.form.name() != "f32" {
        return None;
    }
    let [x, w] = node.args[..] else {
        return None;
    };
    let wn = tree.node(w);
    let picked = matches!(wn.term, Term::Op(Op::Select(_))) && !tree.appends(wn.args[0]);
    if picked || wn.shape.len() < 3 || tree.node(x).form.name() != "f32" || wn.form.name() != "f32"
    {
        return None;
    }
    let [.., n, k] = wn.shape[..] else {
        return None;
    };
    if n == 0 || k == 0 {
        return None;
    }
    let len = tree.elements(at);
    let rows = len / n;
    let x_rows = tree.elements(x) / k;
    let batches = tree.elements(w) / (n * k);
    if batches == 0 || x_rows != rows || !rows.is_multiple_of(batches) {
        return None;
    }
    let m = rows / batches;
    if m == 0
        || u32::try_from(batches).is_err()
        || u32::try_from(m).is_err()
        || n > (u32::MAX as usize >> 6)
        || u32::try_from(k).is_err()
    {
        return None;
    }
    let kernel = CpuBatched { batches, m, n, k };
    Some(vec![Draft::new(kernel, [x, w], len)])
}

tessera_lower::rule!("cpu_batched", propose);
