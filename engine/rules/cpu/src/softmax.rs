//! SIMD row-wise softmax on CPU.

use tessera_codegen::prelude::*;
use tessera_graph::Stage;
use tessera_lower::{Draft, GUESS, Kernel, Launch, Shape, Step, T, Tree, ZoneKind, sites, source};

const TARGET_TASKS: usize = 48;

/// One thread per strip of rows, vectorized in host SIMD.
#[kernel]
fn cpu_softmax(x: Buf<F32>, mut out: BufMut<F32>, rows: u32, width: u32, strip: u32) {
    let row0 = gid() * strip;
    if row0 >= rows {
        return;
    }
    let count = if rows - row0 < strip {
        rows - row0
    } else {
        strip
    };
    out.softmax_rows(x, row0, count, width);
}

/// Vectorized CPU softmax over rows.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "cpu_softmax",
    sizes = [self.rows, self.width],
    work = self.rows * self.width,
    guess = GUESS / 8.0,
    runs_on = ZoneKind::Cpu,
    source = source("cpu_softmax", cpu_softmax_ir()),
    launches = softmax_launches,
)]
struct CpuSoftmax {
    rows: usize,
    width: usize,
}

fn softmax_launches(k: &CpuSoftmax, step: &Step) -> Vec<Launch> {
    let total = k.rows * k.width;
    let stripes = if total < 2048 {
        1
    } else {
        TARGET_TASKS.min(k.rows.div_ceil(8).max(1))
    };
    let strip = k.rows.div_ceil(stripes);
    let shape = Shape::Grid {
        across: stripes,
        down: 1,
        threads: 1,
    };
    vec![Launch::plain(step, &[k.rows, k.width, strip], shape)]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Stage = tree.site(at)?;
    if site.stage != Stage::Softmax || site.width == 0 {
        return None;
    }
    let rows = site.len / site.width;
    if rows == 0
        || u32::try_from(rows).is_err()
        || u32::try_from(site.width).is_err()
        || tree.node(site.x).form.name() != "f32"
        || tree.node(at).form.name() != "f32"
    {
        return None;
    }
    let k = CpuSoftmax {
        rows,
        width: site.width,
    };
    Some(vec![Draft::new(k, [site.x], site.len)])
}

tessera_lower::rule!("cpu_softmax", propose);
