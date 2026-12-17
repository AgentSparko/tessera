//! Fused BF16 lm_head, softcap and argmax on ROCm.

use tessera_graph::{Act, DimExpr, Op, Stage, View};
use tessera_kernels::argmax::u32_out;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Read, Shape, Step, T, Term, Tree, load_key,
    module::LANES, sites,
};

/// The fused head takes vocabularies of this width or more.
const MIN_WIDTH: usize = 8192;
const PART: usize = 0;
const FIN: usize = 1;

tessera_lower::kernel_base! {
    kernel "lmhead";
    abstract {
        // Kernel names: chunk peaks, then their reduction.
        names: [&'static str; 2],
        entries: [&'static str; 2],
    }
    concrete {
        // A group holds at most 1024 threads.
        warps: LM_WARPS = 4, knob 1..=32;
        // One group scans this many columns, in a `u32`.
        cols: LM_COLS = 64, knob 1..=u32::MAX as u64;
        // Most rows. One lane of a group writes each.
        rows: LM_ROWS = 8, knob 1..=32;
        fin_warps: LM_FIN_WARPS = 8, knob 1..=32;
    }
}

/// The site test, launch shapes and loads read each value.
const fn required(_: &Port) -> &'static [&'static str] {
    &["warps", "cols", "rows", "fin_warps"]
}

/// Stage 1: fused BF16 matmul, softcap and per-chunk argmax.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.port.names[PART],
    sizes = [self.rows, self.width, self.k, self.parts],
    work = self.rows * self.width * self.k,
    guess = GUESS * 0.1,
    needs = self.port.module.needs(self.group_bytes(), self.threads()),
    accepts = accepts_part,
    emits = u32_out,
    source = self.port.source(self.tune, self.port.entries[PART]),
    launches = part_launches,
    load = part_load,
    load_key = load_key((self.rows, self.width, self.k, self.x_bf16, self.cap_bits, self.tune)),
)]
struct LmheadPart {
    port: &'static Port,
    tune: Tune,
    rows: usize,
    width: usize,
    k: usize,
    parts: usize,
    x_bf16: bool,
    cap_bits: u32,
}

impl LmheadPart {
    fn threads(&self) -> usize {
        self.tune.warps() * LANES
    }

    /// A peak for each row and lane group.
    fn group_bytes(&self) -> usize {
        8 * self.tune.rows() * self.tune.warps()
    }
}

fn accepts_part(k: &LmheadPart, input: usize, form: &dyn Stored) -> bool {
    let want = match (input, k.x_bf16) {
        (0, false) => F32_FORM.name(),
        (0, true) | (1, _) => BF16_FORM.name(),
        _ => return false,
    };
    form.name() == want
}

fn part_launches(k: &LmheadPart, s: &Step) -> Vec<Launch> {
    let cap = f32::from_bits(k.cap_bits);
    let args = vec![
        s.read(0),
        s.read(1),
        s.out(),
        Arg::count(k.rows),
        Arg::count(k.width),
        Arg::count(k.k),
        Arg::count(k.parts),
        Arg::count(usize::from(k.x_bf16)),
        Arg::value(&cap),
    ];
    let shape = Shape::grid((k.parts, 1), k.threads());
    vec![Launch { args, shape }]
}

fn part_load(k: &LmheadPart, _: usize) -> Option<Load> {
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let threads = k.threads();
    // Each lane group takes its share of the columns.
    let cols = k.tune.cols().div_ceil(k.tune.warps());
    Some(Load {
        threads: k.parts * threads,
        group: threads,
        trips: (k.k / 8).div_ceil(LANES) as f64 * cols as f64,
        reads: vec![(k.rows * k.k * x_elem) as f64, (k.width * k.k * 2) as f64],
        written: (k.rows * k.parts * 8) as f64,
        flight: threads as f64,
        group_bytes: k.group_bytes() as f64,
        ..Load::default()
    })
}

/// Stage 2: reduces chunk peaks to token IDs.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.port.names[FIN],
    sizes = [self.rows, self.width, self.parts],
    work = self.rows * self.parts,
    guess = GUESS * 0.1,
    needs = self.port.module.needs(self.group_bytes(), self.threads()),
    accepts = input == 0 && form.name() == "u32",
    emits = u32_out,
    source = self.port.source(self.tune, self.port.entries[FIN]),
    launches = fin_launches,
    load = fin_load,
    load_key = load_key((self.rows, self.parts, self.tune)),
)]
struct LmheadFin {
    port: &'static Port,
    tune: Tune,
    rows: usize,
    width: usize,
    parts: usize,
    first: usize,
    whole: usize,
}

impl LmheadFin {
    fn threads(&self) -> usize {
        self.tune.fin_warps() * LANES
    }

    /// A peak value and index for each lane group.
    fn group_bytes(&self) -> usize {
        8 * self.tune.fin_warps()
    }
}

fn fin_launches(k: &LmheadFin, s: &Step) -> Vec<Launch> {
    let counts = [k.rows, k.width, k.parts, k.first, k.whole];
    let shape = Shape::grid((k.rows, 1), k.threads());
    vec![Launch::plain(s, &counts, shape)]
}

fn fin_load(k: &LmheadFin, _: usize) -> Option<Load> {
    let threads = k.threads();
    Some(Load {
        threads: k.rows * threads,
        group: threads,
        trips: k.parts.div_ceil(threads) as f64,
        reads: vec![(k.rows * k.parts * 8) as f64],
        written: (k.rows * 4) as f64,
        flight: threads as f64,
        group_bytes: k.group_bytes() as f64,
        ..Load::default()
    })
}

/// The scale stage at `t` and its factor, when unshared.
fn scale_of(tree: &Tree, t: T) -> Option<(T, f32)> {
    if tree.root(t) {
        return None;
    }
    match tree.node(t).term {
        Term::Stage(Stage::Scale(s)) => Some((tree.node(t).args[0], s)),
        _ => None,
    }
}

/// Peels an optional `cap * tanh(x / cap)` softcap. Zero means none.
fn peel_softcap(tree: &Tree, t: T) -> (T, f32) {
    let Some((th, cap)) = scale_of(tree, t).filter(|&(_, c)| c > 0.0) else {
        return (t, 0.0);
    };
    if tree.root(th) || tree.node(th).term != Term::Stage(Stage::Act(Act::Tanh)) {
        return (t, 0.0);
    }
    match scale_of(tree, tree.node(th).args[0]) {
        Some((x, inv)) if (cap * inv - 1.0).abs() <= 1e-4 => (x, cap),
        _ => (t, 0.0),
    }
}

/// Peels an optional leading `[0..width]` slice on the last axis.
fn peel_slice(tree: &Tree, t: T, width: usize) -> T {
    if tree.root(t) {
        return t;
    }
    let node = tree.node(t);
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &node.term else {
        return t;
    };
    let last = node.shape.len().saturating_sub(1);
    if *axis as usize == last && *start == DimExpr::Const(0) && node.shape[last] == width {
        node.args[0]
    } else {
        t
    }
}

/// Drafts `port`'s fused head and argmax at `at`.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    let sites::Top {
        x,
        rows,
        width,
        k: top_k,
        first,
        whole,
    } = tree.site(at)?;
    let target = tessera_lower::plan_target(tree, rows);
    let tune = port.tune(&tree.knobs, &target);
    if top_k != 1 || rows == 0 || rows > tune.rows() || width < MIN_WIDTH {
        return None;
    }
    let (capped, cap) = peel_softcap(tree, x);
    let mat = peel_slice(tree, capped, width);
    if tree.root(mat) || tree.node(mat).term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x_in, w) = (tree.node(mat).args[0], tree.node(mat).args[1]);
    if !tree.leaf(w) || tree.node(w).form.name() != BF16_FORM.name() {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if n < width || k == 0 || !k.is_multiple_of(8) || tree.elements(x_in) != rows * k {
        return None;
    }
    let x_bf16 = match tree.node(x_in).form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    let parts = width.div_ceil(tune.cols());
    let part = LmheadPart {
        port,
        tune,
        rows,
        width,
        k,
        parts,
        x_bf16,
        cap_bits: cap.to_bits(),
    };
    let fin = LmheadFin {
        port,
        tune,
        rows,
        width,
        parts,
        first,
        whole,
    };
    Some(Ok(vec![
        Draft::new(part, [x_in, w], rows * parts * 2),
        Draft::new(fin, [Read::Draft(0)], rows),
    ]))
}

tessera_lower::kernel_module! {
    file = "lmhead.cu",
    base = crate::lmhead,
    rule = "rocm_lmhead_argmax",
    names = ["rocm_lmhead_part", "rocm_lmhead_fin"],
    entries = ["rocm_lmhead_part", "rocm_lmhead_fin"],
}
