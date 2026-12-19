//! Intel Xe2 streaming narrow-N BF16/F32 matmul rule.

use tessera_graph::{Act, Op, Order, Stage};
use tessera_linear::{MatmulBase, check_mm_base_with};
use tessera_lower::{
    Arg, Backend, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term, Tree,
};

const COMMON: &str = include_str!("common.kernel");
const SOURCE: &str = include_str!("mm_bf16_narrow.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
const THREADS: usize = 128;
const GROUPS: usize = 8;
const GUESS: f64 = 1.0e-12;
const MIN_M_KILL: &str = "TESSERA_DISABLE_NARROW_MIN_M";

#[allow(
    clippy::disallowed_methods,
    reason = "runtime kill switch for the narrow row floor"
)]
fn min_m_enabled() -> bool {
    std::env::var_os(MIN_M_KILL).as_deref() != Some(std::ffi::OsStr::new("1"))
}

tessera_lower::knob_table! {
    kernel "intel_mm_bf16_narrow";
    min_m = 1, knob 1..=64;
    min_m = 17, chip "0xe223";
    small_m = 32, knob 2..=256;
    max_n = 16, knob 1..=16;
    min_k = 64, knob 8..=4096;
    row4_max = 4, knob 1..=4;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tile {
    Elem,
    Row4,
    Row16,
}

impl Tile {
    fn cols(self) -> usize {
        match self {
            Tile::Elem => 1,
            Tile::Row4 => 4,
            Tile::Row16 => 16,
        }
    }
}

fn narrow_entry(tile: Tile, x_bf16: bool, y_bf16: bool) -> &'static str {
    const NAMES: [&str; 12] = [
        "intel_mm_bf16_narrow_elem_f32_f32",
        "intel_mm_bf16_narrow_elem_f32_bf16",
        "intel_mm_bf16_narrow_elem_bf16_f32",
        "intel_mm_bf16_narrow_elem_bf16_bf16",
        "intel_mm_bf16_narrow_row4_f32_f32",
        "intel_mm_bf16_narrow_row4_f32_bf16",
        "intel_mm_bf16_narrow_row4_bf16_f32",
        "intel_mm_bf16_narrow_row4_bf16_bf16",
        "intel_mm_bf16_narrow_row16_f32_f32",
        "intel_mm_bf16_narrow_row16_f32_bf16",
        "intel_mm_bf16_narrow_row16_bf16_f32",
        "intel_mm_bf16_narrow_row16_bf16_bf16",
    ];
    let io = usize::from(x_bf16) * 2 + usize::from(y_bf16);
    NAMES[tile as usize * 4 + io]
}

type NarrowCache =
    std::sync::Mutex<std::collections::HashMap<(u8, u8, u8), (&'static str, &'static str)>>;

fn narrow_source(k: &NarrowMm) -> Source {
    static CACHE: std::sync::OnceLock<NarrowCache> = std::sync::OnceLock::new();
    let map = CACHE.get_or_init(Default::default);
    let key = (k.tile as u8, u8::from(k.x_bf16), u8::from(k.y_bf16));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let (text, entry) = *guard.entry(key).or_insert_with(|| {
        let entry = narrow_entry(k.tile, k.x_bf16, k.y_bf16);
        let rows = match k.tile {
            Tile::Elem => String::from("#define NARROW_ROWS 0\n"),
            _ => format!("#define NARROW_ROWS 1\n#define ROW_N {}u\n", k.tile.cols()),
        };
        let mut prefix = rows;
        if k.x_bf16 {
            prefix.push_str("#define X_BF16 1\n");
        }
        if k.y_bf16 {
            prefix.push_str("#define Y_BF16 1\n");
        }
        prefix.push_str(&format!("#define INTEL_MM_NARROW_ENTRY {entry}\n"));
        let full = Box::leak(format!("{prefix}{COMMON}{SOURCE}").into_boxed_str());
        (full, entry)
    });
    Source::only(Backend::Intel, text, entry)
}

/// Intel Xe2 streaming narrow BF16 matmul with fused epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = narrow_entry(self.tile, self.x_bf16, self.y_bf16),
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS,
    shape = narrow_shape(self),
    needs = narrow_needs(self),
    accepts = narrow_accepts,
    emits = narrow_emits,
    order = Order::PerConfig,
    source = narrow_source(self),
    launches = narrow_launches,
    load = narrow_load,
)]
struct NarrowMm {
    m: usize,
    n: usize,
    k: usize,
    mode: u32,
    pre: f32,
    post: f32,
    x_bf16: bool,
    y_bf16: bool,
    flags: u32,
    tile: Tile,
}

fn narrow_grid(k: &NarrowMm) -> (usize, usize) {
    match k.tile {
        Tile::Elem => (k.n, k.m),
        _ => (k.m, 1),
    }
}

fn narrow_shape(k: &NarrowMm) -> Shape {
    Shape::grid(narrow_grid(k), THREADS)
}

fn narrow_smem(k: &NarrowMm) -> usize {
    GROUPS * k.tile.cols() * 4
}

fn narrow_needs(k: &NarrowMm) -> Needs {
    Needs {
        lanes: 0,
        group_bytes: narrow_smem(k),
        group_threads: THREADS,
        compiler: true,
        lacks: INTEL_LACKS,
        ..Needs::default()
    }
}

fn narrow_accepts(k: &NarrowMm, input: usize, form: &dyn tessera_lower::form::Load) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.x_bf16),
        1 => form.name() == "bf16",
        2 => k.mode >= 5 && form_bf16(form) == Some((k.flags & 1) != 0),
        _ => false,
    }
}

fn narrow_emits(k: &NarrowMm, form: &dyn tessera_lower::form::Load) -> bool {
    form_bf16(form) == Some(k.y_bf16)
}

fn narrow_load(k: &NarrowMm, _: usize) -> Option<Load> {
    let (across, down) = narrow_grid(k);
    let x_bytes = if k.x_bf16 { 2 } else { 4 };
    let y_bytes = if k.y_bf16 { 2 } else { 4 };
    let o_bytes = if (k.flags & 1) != 0 { 2 } else { 4 };
    let mut reads = vec![(2 * k.n * k.k) as f64, (x_bytes * k.m * k.k) as f64];
    match k.mode {
        5 => reads.push((o_bytes * k.n) as f64),
        6 => reads.push((o_bytes * k.m * k.n) as f64),
        _ => {}
    }
    let cols = k.tile.cols();
    let x_loads = if k.x_bf16 { 1 } else { 2 };
    let threads = across * down * THREADS;
    let trips = k.k as f64 / 1024.0;
    let trip = Ops {
        float: (8 * cols) as f64,
        int: (4 * cols) as f64,
        loads: (x_loads + cols) as f64,
        width: 16.0,
        fresh: 1.0,
        ..Ops::default()
    };
    let written = (y_bytes * k.m * k.n) as f64;
    Some(Load {
        group_bytes: narrow_smem(k) as f64,
        flight: 1024.0,
        reads,
        trip,
        trips,
        group: THREADS,
        threads,
        written,
    })
}

fn narrow_launches(k: &NarrowMm, step: &Step) -> Vec<Launch> {
    let other = step.read(if k.mode >= 5 { 2 } else { 0 });
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            other,
            step.out(),
            Arg::count(k.m),
            Arg::count(k.n),
            Arg::count(k.k),
            Arg::value(&k.mode),
            Arg::value(&k.pre),
            Arg::value(&k.post),
            Arg::value(&k.flags),
        ],
        shape: narrow_shape(k),
    }]
}

fn form_bf16(form: &dyn tessera_lower::form::Load) -> Option<bool> {
    match form.name() {
        "bf16" => Some(true),
        "f32" => Some(false),
        _ => None,
    }
}

fn peel(tree: &Tree, at: T) -> (T, f32) {
    if let Term::Stage(Stage::Scale(s)) = tree.node(at).term {
        (tree.node(at).args[0], s)
    } else {
        (at, 1.0)
    }
}

fn act_code(term: &Term) -> Option<u32> {
    match term {
        Term::Stage(Stage::Act(Act::Silu)) => Some(1),
        Term::Stage(Stage::Act(Act::Sigmoid)) => Some(2),
        Term::Stage(Stage::Act(Act::Tanh)) => Some(3),
        Term::Stage(Stage::Act(Act::Relu)) => Some(4),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug)]
struct Fuse {
    mat: T,
    mode: u32,
    pre: f32,
    post: f32,
    resid: Option<T>,
    flags: u32,
}

fn residual(tree: &Tree, at: T) -> Option<Fuse> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) {
        return None;
    }
    let [left, right] = node.args[..] else {
        return None;
    };
    for (mat, add) in [(left, right), (right, left)] {
        if mat == add || tree.root(mat) {
            continue;
        }
        let mnode = tree.node(mat);
        if mnode.term != Term::Op(Op::Matmul) {
            continue;
        }
        let Some(mat_bf16) = form_bf16(mnode.form) else {
            continue;
        };
        let anode = tree.node(add);
        if form_bf16(anode.form).is_none() {
            continue;
        }
        let Some(&cols) = node.shape.last() else {
            continue;
        };
        let mode = if anode.shape == [cols] {
            5
        } else if anode.shape == node.shape {
            6
        } else {
            continue;
        };
        return Some(Fuse {
            mat,
            mode,
            pre: 1.0,
            post: 1.0,
            resid: Some(add),
            flags: u32::from(mat_bf16) << 1,
        });
    }
    None
}

fn epilogue(tree: &Tree, at: T) -> Option<Fuse> {
    let (inner, post) = peel(tree, at);
    let inner_bf16 = form_bf16(tree.node(inner).form)?;
    if inner != at && tree.root(inner) {
        return None;
    }
    let Some(mode) = act_code(&tree.node(inner).term) else {
        if tree.node(inner).term != Term::Op(Op::Matmul) {
            return None;
        }
        return Some(Fuse {
            mat: inner,
            mode: 0,
            pre: post,
            post: 1.0,
            resid: None,
            flags: u32::from(inner != at && inner_bf16) << 1,
        });
    };
    let src = *tree.node(inner).args.first()?;
    let src_bf16 = form_bf16(tree.node(src).form)?;
    if tree.root(src) {
        return None;
    }
    let (mat, pre) = peel(tree, src);
    let mat_bf16 = form_bf16(tree.node(mat).form)?;
    if mat != src && tree.root(mat) {
        return None;
    }
    if tree.node(mat).term != Term::Op(Op::Matmul) {
        return None;
    }
    let mut flags = u32::from(mat_bf16) << 1;
    if mat != src && src_bf16 {
        flags |= 1 << 2;
    }
    if inner != at && inner_bf16 {
        flags |= 1 << 3;
    }
    Some(Fuse {
        mat,
        mode,
        pre,
        post,
        resid: None,
        flags,
    })
}

fn fuse(tree: &Tree, at: T) -> Option<Fuse> {
    residual(tree, at).or_else(|| epilogue(tree, at))
}

fn propose_narrow(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = form_bf16(tree.node(at).form)?;
    let fuse = fuse(tree, at)?;
    let MatmulBase {
        x,
        w,
        m,
        n,
        k,
        x_bf16,
        form,
        ..
    } = check_mm_base_with(tree, fuse.mat, true, false)?.ok()?;
    if form.name() != "bf16"
        || tree.node(at).shape.last() != Some(&n)
        || tree.elements(at) != m.checked_mul(n)?
    {
        return None;
    }
    if !k.is_multiple_of(8)
        || u32::try_from(m).is_err()
        || u32::try_from(n).is_err()
        || u32::try_from(k).is_err()
        || m.checked_mul(k).is_none()
        || n.checked_mul(k).is_none()
    {
        return None;
    }
    let target = tessera_lower::module::Target {
        rows: m as u64,
        chip: &tree.chip,
    };
    let tune = Tune::at(&tree.knobs, target);
    // Rows below `min_m` ride `intel_gemv` on one K order.
    if (m < tune.min_m() && min_m_enabled()) || n < 2 || n > tune.max_n() || k < tune.min_k() {
        return None;
    }
    let tile = if m <= tune.small_m() {
        Tile::Elem
    } else if n <= tune.row4_max().min(Tile::Row4.cols()) {
        Tile::Row4
    } else if n <= Tile::Row16.cols() {
        Tile::Row16
    } else {
        return None;
    };
    let o_bf16 = fuse
        .resid
        .and_then(|r| form_bf16(tree.node(r).form))
        .unwrap_or(false);
    let kernel = NarrowMm {
        m,
        n,
        k,
        mode: fuse.mode,
        pre: fuse.pre,
        post: fuse.post,
        x_bf16,
        y_bf16,
        flags: u32::from(o_bf16) | fuse.flags,
        tile,
    };
    let mut reads = vec![Read::Node(x), Read::Node(w)];
    if let Some(resid) = fuse.resid {
        reads.push(Read::Node(resid));
    }
    Some(vec![Draft::new(kernel, reads, m * n)])
}

tessera_device::device_rule!(INTEL_LACKS, "intel_mm_bf16_narrow", propose_narrow);
