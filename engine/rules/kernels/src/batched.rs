//! Products of two computed values, batch by batch.

use tessera_codegen::prelude::*;
use tessera_graph::{Op, Order};
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Term, Tree};

const GROUP: usize = 32;
/// Row counts with a decode entry of their own.
const DECODES: usize = 8;
/// The tile entry takes this many rows or more.
const TILE_MIN_ROWS: usize = 16;
/// A decode entry takes rows of this width or more.
const DECODE_MIN_K: usize = 64;

/// One thread per output. Batches of `w` serve rows.
#[kernel]
fn batched(
    x: Buf<F32>,
    w: Buf<F32>,
    mut out: BufMut<F32>,
    len: u32,
    n: u32,
    k: u32,
    x_rows: u32,
    batches: u32,
) {
    if gid() >= len {
        return;
    }
    let row = gid() / n;
    let rows = len / n;
    let x_at = (row / (rows / x_rows)) as u64 * k as u64;
    let w_row = (row / (rows / batches)) * n + gid() % n;
    out[gid() as u64] = x.dot(x_at, w, w_row as u64 * k as u64, k);
}

/// `x[.., k]` times `w[batches, n, k]` transposed.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(batched, threads = self.len, work = self.len * self.k)]
pub struct Batched {
    pub len: usize,
    pub n: usize,
    pub k: usize,
    pub x_rows: usize,
    pub batches: usize,
}

impl Batched {
    /// Rows per batch and input-row broadcast divisor.
    pub fn dims(&self) -> Option<(usize, usize)> {
        if self.n == 0 || self.batches == 0 || self.x_rows == 0 {
            return None;
        }
        let rows = self.len / self.n;
        if !rows.is_multiple_of(self.batches) || !rows.is_multiple_of(self.x_rows) {
            return None;
        }
        let m = rows / self.batches;
        (m > 0).then_some((m, rows / self.x_rows))
    }
}

/// A matmul by a batch of matrices, with its reads.
pub fn site(tree: &Tree, at: T) -> Option<(Batched, [T; 2])> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    let floats = |t: T| tree.node(t).form.dtype().is_float();
    let shape = &tree.node(w).shape;
    // Gathers of kept rows are ours, not picked weights.
    let wn = tree.node(w);
    let picked = matches!(wn.term, Term::Op(Op::Select(_))) && !tree.appends(wn.args[0]);
    if picked || shape.len() < 3 || !floats(x) || !floats(w) {
        return None;
    }
    let [.., n, k] = shape[..] else {
        return None;
    };
    if n == 0 || k == 0 {
        return None;
    }
    let kernel = Batched {
        len: tree.elements(at),
        n,
        k,
        x_rows: tree.elements(x) / k,
        batches: tree.elements(w) / (n * k),
    };
    Some((kernel, [x, w]))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (kernel, reads) = site(tree, at)?;
    Some(vec![Draft::new(kernel, reads, kernel.len)])
}

tessera_lower::rule!("batched", propose);

tessera_lower::kernel_base! {
    kernel "batched";
    abstract {
        // Kernel names: decode, then tiles.
        names: [&'static str; 2],
        // The decode entry for each row count.
        decode: [&'static str; DECODES],
        tiled: &'static str,
        tiled_f16: &'static str,
    }
    concrete {
        // A decode group holds at most 256 threads on Metal.
        warps: BM_WARPS = 4, knob 1..=8;
        // A decode lane group takes this many columns.
        cols: BM_COLS = 2;
        // The same, for two to four rows.
        cols_mid: BM_COLS_MID = 4;
        // A lane group reads this many floats per decode step.
        step: BM_STEP = 128;
        // The tile entry's threads.
        threads: BM_THREADS = 128;
        // Rows and columns of one output tile.
        tile: BM_TILE = 32;
        // One tile step adds this many products.
        depth: BM_TK = 16;
        // Row pitches of the two operand tiles.
        a_pitch: BM_AS = 20;
        b_pitch: BM_BS = 36;
    }
}

/// Launch shapes and loads read each value.
const fn required(_: &Port) -> &'static [&'static str] {
    &[
        "warps", "cols", "cols_mid", "step", "threads", "tile", "depth", "a_pitch", "b_pitch",
    ]
}

/// Decode rows or tiles, in one backend's file.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.port.names[usize::from(self.tiled)],
    sizes = [self.batches, self.m, self.n, self.k],
    work = self.batches * self.m * self.n * self.k,
    accepts = form.name() == if self.f16_io { "f16" } else { "f32" },
    emits = form.name() == if self.f16_io { "f16" } else { "f32" },
    needs = self.needs(),
    order = Order::PerConfig,
    source = self.port.source(self.tune, self.entry()),
    launches = ported_launches,
    load = ported_load,
    unproven,
)]
struct Ported {
    port: &'static Port,
    tune: Tune,
    batches: usize,
    m: usize,
    n: usize,
    k: usize,
    x_div: usize,
    /// A decode group serves this many rows. Zero for tiles.
    mt: usize,
    tiled: bool,
    f16_io: bool,
}

impl Ported {
    fn entry(&self) -> &'static str {
        if self.tiled {
            if self.f16_io {
                self.port.tiled_f16
            } else {
                self.port.tiled
            }
        } else {
            self.port.decode[self.mt - 1]
        }
    }

    fn threads(&self) -> usize {
        if self.tiled {
            self.tune.threads()
        } else {
            self.tune.warps() * GROUP
        }
    }

    /// Both operand tiles and one output tile of floats.
    fn group_bytes(&self) -> usize {
        if !self.tiled {
            return 0;
        }
        let (tile, depth) = (self.tune.tile(), self.tune.depth());
        let (a, b) = (self.tune.a_pitch(), self.tune.b_pitch());
        4 * (tile * a + depth * b + tile * tile)
    }

    fn needs(&self) -> Needs {
        Needs {
            tile: self.tiled,
            ..self.port.module.needs(self.group_bytes(), self.threads())
        }
    }

    /// Groups across the columns and down one batch's rows.
    fn grid(&self) -> (usize, usize) {
        if self.tiled {
            let tile = self.tune.tile();
            return (self.n.div_ceil(tile), self.m.div_ceil(tile));
        }
        let cols = if (2..=4).contains(&self.mt) {
            self.tune.cols_mid()
        } else {
            self.tune.cols()
        };
        let across = self.n.div_ceil(self.tune.warps() * cols);
        (across, self.m.div_ceil(self.mt))
    }
}

fn ported_load(k: &Ported, _: usize) -> Option<Load> {
    let (across, down) = k.grid();
    let step = if k.tiled {
        k.tune.tile()
    } else {
        k.tune.step()
    };
    let threads = k.threads();
    let elem = if k.f16_io { 2 } else { 4 };
    let x_rows = (k.batches * k.m) / k.x_div.max(1);
    Some(Load {
        threads: across * down * k.batches * threads,
        group: threads,
        trips: k.k.div_ceil(step) as f64,
        reads: vec![
            (elem * x_rows * k.k) as f64,
            (elem * k.batches * k.n * k.k) as f64,
        ],
        written: (elem * k.batches * k.m * k.n) as f64,
        flight: 512.0,
        group_bytes: k.group_bytes() as f64,
        ..Load::default()
    })
}

fn ported_launches(k: &Ported, step: &Step) -> Vec<Launch> {
    let (across, down) = k.grid();
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(k.m),
            Arg::count(k.n),
            Arg::count(k.k),
            Arg::count(k.x_div),
            Arg::count(k.batches),
        ],
        shape: Shape::grid((across, down * k.batches), k.threads()),
    }]
}

/// Drafts `port`'s decode or tile entry at `at`.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    let (site, reads) = site(tree, at)?;
    let (len, n, k, batches) = (site.len, site.n, site.k, site.batches);
    if k < 4 {
        return None;
    }
    let (m, x_div) = site.dims()?;
    let forms = [
        tree.node(reads[0]).form.name(),
        tree.node(reads[1]).form.name(),
        tree.node(at).form.name(),
    ];
    let f16_io = forms == ["f16", "f16", "f16"];
    if !f16_io && forms != ["f32", "f32", "f32"] {
        return None;
    }
    let (mt, tiled) = if m >= TILE_MIN_ROWS {
        (0, true)
    } else if !f16_io && k.is_multiple_of(4) && k >= DECODE_MIN_K {
        (m.min(DECODES), false)
    } else {
        return None;
    };
    let target = crate::plan_target(tree, m);
    let kernel = Ported {
        port,
        tune: port.tune(&tree.knobs, &target),
        batches,
        m,
        n,
        k,
        x_div,
        mt,
        tiled,
        f16_io,
    };
    Some(Ok(vec![Draft::new(kernel, reads, len)]))
}
