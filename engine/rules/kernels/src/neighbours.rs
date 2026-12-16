//! A 3x3 convolution: gathered neighbours and a matmul, fused.

use tessera_codegen::prelude::*;
use tessera_graph::{Op, Order, Stage};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::sites::Near;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Shape, Step, T, Term, Tree};

/// Pixels a 3x3 ported kernel reads.
const TAPS: u32 = 9;

/// One thread per output channel. Missing pixels read zero.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn neighbours(
    x: Buf<F32>,
    ids: Buf<U32>,
    #[form(w_form)] w: Buf<Dyn>,
    mut out: BufMut<F32>,
    len: u32,
    pixels: u32,
    in_pixels: u32,
    cin: u32,
    cout: u32,
    taps: u32,
    #[build] w_form: &'static dyn Stored,
) {
    if gid() >= len {
        return;
    }
    let co = gid() % cout;
    let row = gid() / cout;
    let p = row % pixels;
    let first = (row / pixels) * in_pixels * cin;
    let mut sum = 0.0f32;
    for t in 0..taps {
        let id = ids[(p * taps + t) as u64];
        if id < in_pixels {
            let at = first + id * cin;
            let wat = (co * taps + t) * cin;
            for c in 0..cin {
                sum += x[(at + c) as u64] * w[(wat + c) as u64];
            }
        }
    }
    out[gid() as u64] = sum;
}

/// `[Seqs, in_pixels, cin]` through `taps` neighbours to `cout` channels.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    neighbours(self.w_form),
    threads = self.len,
    work = self.len * self.taps * self.cin,
    accepts = match input {
        0 => form.name() == "f32",
        1 => !form.narrow(),
        _ => form.name() == self.w_form.name(),
    },
    // Each output reads its neighbours and its weights afresh.
    load = Some(Load {
        threads: self.len,
        group: 256,
        trips: (self.taps * self.cin) as f64,
        trip: body.trip(),
        reads: vec![
            4.0 * (self.len * self.taps * self.cin) as f64,
            self.w_form.bytes(self.len * self.taps * self.cin) as f64,
        ],
        written: 4.0 * len as f64,
        flight: 4.0,
        ..Load::default()
    }),
    load_key = tessera_lower::load_key((
        self.len,
        self.pixels,
        self.in_pixels,
        self.cin,
        self.cout,
        self.taps,
        self.w_form.name(),
    )),
)]
pub(crate) struct Neighbours {
    pub len: usize,
    pub pixels: usize,
    pub in_pixels: usize,
    pub cin: usize,
    pub cout: usize,
    pub taps: usize,
    pub w_form: &'static dyn Stored,
}

/// Matmuls of each pixel's neighbours, gathered by id.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (flat, w) = (node.args[0], node.args[1]);
    let near: Near = tree.site(flat)?;
    let w_form = plain(tree.node(w).form);
    let ok = w_form.dtype().is_float() && !tree.node(near.src).form.narrow();
    if !ok {
        return None;
    }
    let len = tree.elements(at);
    let batch = tree.elements(near.src) / (near.in_pixels * near.cin);
    let rows = batch * near.pixels;
    if rows == 0 {
        return None;
    }
    let cout = len / rows;
    let k = Neighbours {
        len,
        pixels: near.pixels,
        in_pixels: near.in_pixels,
        cin: near.cin,
        cout,
        taps: near.taps,
        w_form,
    };
    Some(vec![Draft::new(k, [near.src, near.ids, w], len)])
}

tessera_lower::rule!("neighbours", propose);

tessera_lower::kernel_base! {
    kernel "neighbours";
    abstract {
        name: &'static str,
        // The text's code for a form, with fp8 or without.
        code: fn(&dyn Stored, bool) -> Option<usize>,
        // Entries: channels in whole tiles, then any count.
        entries: [&'static str; 2],
    }
    concrete {
        taps: NB_TAPS = TAPS as usize;
        // Rows, columns and depth of one tile step.
        tile: NB_TILE = 32;
        // The row pitch of both operand tiles.
        pitch: NB_PITCH = 36;
    }
}

/// Launch shapes and loads read each value.
const fn required(_: &Port) -> &'static [&'static str] {
    &["taps", "tile", "pitch"]
}

/// Four lane groups load and multiply one tile.
const THREADS: usize = 128;

/// Tiled 3x3 convolution in one backend's file.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.port.name,
    order = Order::PerConfig,
    sizes = [self.rows, self.pixels, self.cin, self.cout],
    work = self.rows * self.cout * TAPS as usize * self.cin,
    needs = self.port.module.needs(self.group_bytes(), THREADS),
    accepts = ported_accepts,
    emits = ported_emits,
    source = self.port.source(self.tune, self.entry()),
    launches = ported_launches,
    load = ported_load,
    unproven,
)]
struct Ported {
    port: &'static Port,
    tune: Tune,
    rows: usize,
    pixels: usize,
    cin: usize,
    cout: usize,
    x_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
}

impl Ported {
    fn tile(&self) -> usize {
        self.tune.tile()
    }

    /// Two operand tiles of floats.
    fn group_bytes(&self) -> usize {
        2 * self.tile() * self.tune.pitch() * 4
    }

    fn entry(&self) -> &'static str {
        let whole = self.cin.is_multiple_of(self.tile());
        self.port.entries[usize::from(!whole)]
    }

    /// Groups across the channels and down the rows.
    fn grid(&self) -> (usize, usize) {
        let tile = self.tile();
        (self.cout.div_ceil(tile), self.rows.div_ceil(tile))
    }
}

fn ported_accepts(k: &Ported, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        form.name() == k.x_form.name()
    } else if input == 2 {
        form.name() == k.w_form.name()
    } else {
        !form.narrow()
    }
}

fn ported_emits(k: &Ported, form: &dyn Stored) -> bool {
    form.name() == k.out_form.name()
}

fn ported_load(k: &Ported, _: usize) -> Option<Load> {
    let (across, down) = k.grid();
    let k_total = TAPS as usize * k.cin;
    let x_bytes = k.x_form.bytes(k.rows * k.cin) as f64;
    let w_bytes = k.w_form.bytes(k.cout * k_total) as f64;
    let out_bytes = k.out_form.bytes(k.rows * k.cout) as f64;
    Some(Load {
        threads: across * down * THREADS,
        group: THREADS,
        trips: k_total.div_ceil(k.tile()) as f64,
        reads: vec![x_bytes, w_bytes],
        written: out_bytes,
        flight: 512.0,
        group_bytes: k.group_bytes() as f64,
        ..Load::default()
    })
}

fn ported_launches(k: &Ported, step: &Step) -> Vec<Launch> {
    let code = k.port.code;
    let x_fmt = code(k.x_form, false).expect("verified x_form");
    let w_fmt = code(k.w_form, true).expect("verified w_form");
    let o_fmt = code(k.out_form, false).expect("verified out_form");
    let flags = x_fmt | (w_fmt << 2) | (o_fmt << 4);
    let (across, down) = k.grid();
    let shape = Shape::grid((across, down), THREADS);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.pixels),
        Arg::count(k.cin),
        Arg::count(k.cout),
        Arg::count(flags),
    ];
    vec![Launch { args, shape }]
}

/// Drafts `port`'s tiled convolution at `at`.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (flat, w) = (node.args[0], node.args[1]);
    let near: Near = tree.site(flat)?;
    if near.taps != TAPS as usize
        || near.in_pixels != near.pixels
        || near.cin == 0
        || near.pixels == 0
    {
        return None;
    }
    let x_form = plain(tree.node(near.src).form);
    let w_form = plain(tree.node(w).form);
    let out_form = writable(node.form);
    (port.code)(x_form, false)?;
    (port.code)(w_form, true)?;
    (port.code)(out_form, false)?;
    let len = tree.elements(at);
    let rows = tree.elements(near.src) / near.cin;
    let cout = len / rows.max(1);
    if rows == 0 || cout == 0 {
        return None;
    }
    let target = crate::plan_target(tree, rows);
    let k = Ported {
        port,
        tune: port.tune(&tree.knobs, &target),
        rows,
        pixels: near.pixels,
        cin: near.cin,
        cout,
        x_form,
        w_form,
        out_form,
    };
    Some(Ok(vec![Draft::new(k, [near.src, near.ids, w], len)]))
}

/// Matched implicit-GEMM `Near` matmul site shared by GPU near rules.
pub struct NearMm {
    pub reads: [T; 3],
    pub pre: Option<(T, usize)>,
    pub dims: [usize; 7],
    pub w_form: &'static dyn Stored,
    pub x_fmt: u32,
}

/// Matches a leaf-weight `Near` matmul with float IO.
pub fn match_near_mm(tree: &Tree, mat: T, fmt: fn(&dyn Stored) -> Option<u32>) -> Option<NearMm> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x, w] = node.args[..] else {
        return None;
    };
    if !tree.leaf(w) || fmt(writable(node.form)).is_none() {
        return None;
    }
    let w_node = tree.node(w);
    let [n, k] = w_node.shape[..] else {
        return None;
    };
    let x_elems = tree.elements(x);
    if n == 0 || k == 0 || !x_elems.is_multiple_of(k) {
        return None;
    }
    let m = x_elems / k;
    let near: Near = tree.site(x)?;
    let x_fmt = fmt(tree.node(near.src).form)?;
    let dims = [m, n, k, near.pixels, near.in_pixels, near.cin, near.taps];
    if dims.iter().any(|&v| v == 0 || u32::try_from(v).is_err())
        || k != near.taps * near.cin
        || tree.elements(mat) != m.checked_mul(n)?
    {
        return None;
    }
    let (src, pre) = match near.peel_concat(tree) {
        Some((p, body, pp)) if u32::try_from(pp).is_ok() => (body, Some((p, pp))),
        _ => (near.src, None),
    };
    Some(NearMm {
        reads: [src, w, near.ids],
        pre,
        dims,
        w_form: w_node.form,
        x_fmt,
    })
}

/// Matches `Add(NearMm, rhs)` returning `(site, rhs, is_bias, rhs_fmt)`.
pub fn match_near_add(
    tree: &Tree,
    at: T,
    fmt: fn(&dyn Stored) -> Option<u32>,
    ok: fn(&NearMm) -> bool,
) -> Option<(NearMm, T, bool, u32)> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) || fmt(writable(node.form)).is_none() {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    for (mat, rhs) in [(a, b), (b, a)] {
        if mat == rhs || tree.root(mat) {
            continue;
        }
        let Some(hit) = match_near_mm(tree, mat, fmt).filter(ok) else {
            continue;
        };
        let [m, n, ..] = hit.dims;
        let rn = tree.node(rhs);
        let Some(rf) = fmt(rn.form) else {
            continue;
        };
        if tree.elements(rhs) == n && rn.shape.last().copied() == Some(n) {
            return Some((hit, rhs, true, rf));
        }
        if tree.elements(rhs) == m * n && rn.shape == node.shape {
            return Some((hit, rhs, false, rf));
        }
    }
    None
}
