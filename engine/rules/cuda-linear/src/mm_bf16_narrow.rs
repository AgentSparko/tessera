//! Streaming multi-row narrow BF16 matmul rule on CUDA.

use tessera_device::{form_bf16, kernel_file};
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree, load_key,
    plan_target,
};

mod site;

const THREADS: usize = 256;
const SMALL_M_MAX: usize = 32;
const MAX_N: usize = 16;
const MIN_K: usize = 64;
const MAX_ROWS: usize = 1 << 24;
const MAX_K: usize = 1 << 24;

tessera_lower::knob_table! {
    kernel "mm_bf16_narrow" as DispatchTune;
    small_m_max = SMALL_M_MAX, knob 0..=256;
    small_m_max = 72, chip "sm_121";
}

/// One launch tier. Entries index by input and output form.
struct Tier {
    entries: [&'static str; 4],
    smem: usize,
}

macro_rules! nm_tier {
    ($name:literal, $smem:expr) => {
        Tier {
            entries: [
                concat!("cuda_mm_bf16_narrow_", $name, "_f32_f32"),
                concat!("cuda_mm_bf16_narrow_", $name, "_f32_bf16"),
                concat!("cuda_mm_bf16_narrow_", $name, "_bf16_f32"),
                concat!("cuda_mm_bf16_narrow_", $name, "_bf16_bf16"),
            ],
            smem: $smem,
        }
    };
}

const ELEM: Tier = nm_tier!("elem", 8 * 4);
const ROW4: Tier = nm_tier!("row4", 8 * 4 * 4);
const ROW16: Tier = nm_tier!("row16", 8 * 16 * 4);

fn pick_tier(m: usize, n: usize, small_m_max: usize) -> &'static Tier {
    if m <= small_m_max {
        &ELEM
    } else if n <= 4 {
        &ROW4
    } else {
        &ROW16
    }
}

fn nm_grid(m: usize, n: usize, small_m_max: usize) -> (usize, usize) {
    if m <= small_m_max { (n, m) } else { (m, 1) }
}

/// Multi-row streaming narrow BF16 matmul with fused epilogues.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mm_bf16_narrow",
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = nm_accepts,
    emits = nm_emits,
    needs = nm_needs(self),
    order = Order::PerConfig,
    source = nm_source(self),
    launches = nm_launches,
    shape = Shape::grid(nm_grid(self.m, self.n, self.small_m_max), THREADS),
    load = nm_load,
    load_key = load_key((
        self.m,
        self.n,
        self.k,
        self.mode,
        self.a.to_bits(),
        self.b.to_bits(),
        self.x_bf16,
        self.y_bf16,
        self.flags,
        self.small_m_max,
        self.tune,
    )),
    unproven,
    row_slice = (m, 1, self.small_m_max + 1, if self.mode == 6 { 5 } else { 1 }, 0, 0),
)]
struct NarrowMm {
    m: usize,
    n: usize,
    k: usize,
    mode: u32,
    a: f32,
    b: f32,
    x_bf16: bool,
    y_bf16: bool,
    flags: u32,
    small_m_max: usize,
    tune: base::Tune,
}

fn nm_accepts(k: &NarrowMm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.x_bf16),
        1 => form.name() == BF16_FORM.name(),
        2 if k.mode >= 5 => form_bf16(form) == Some((k.flags & 1) != 0),
        _ => false,
    }
}

fn nm_emits(k: &NarrowMm, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(k.y_bf16)
}

fn nm_needs(k: &NarrowMm) -> Needs {
    PORT.module
        .needs(pick_tier(k.m, k.n, k.small_m_max).smem, THREADS)
}

fn nm_source(k: &NarrowMm) -> Source {
    let io = usize::from(k.x_bf16) * 2 + usize::from(k.y_bf16);
    PORT.source(k.tune, pick_tier(k.m, k.n, k.small_m_max).entries[io])
}

fn nm_load(k: &NarrowMm, _: usize) -> Option<Load> {
    let (across, down) = nm_grid(k.m, k.n, k.small_m_max);
    let groups = across * down;
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let o_elem = if (k.flags & 1) != 0 { 2 } else { 4 };
    let mut reads = vec![(2 * k.n * k.k) as f64, (x_elem * k.m * k.k) as f64];
    if k.mode == 5 {
        reads.push((o_elem * k.n) as f64);
    } else if k.mode == 6 {
        reads.push((o_elem * k.m * k.n) as f64);
    }
    let cols = if k.m <= k.small_m_max { 1 } else { k.n };
    let x_loads = if k.x_bf16 { 1 } else { 2 };
    let trip = Ops {
        float: (8 * cols) as f64,
        int: (4 * cols) as f64,
        loads: (x_loads + cols) as f64,
        width: 16.0,
        fresh: 1.0,
        ..Ops::default()
    };
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: k.k as f64 / 2048.0,
        trip,
        reads,
        written: (y_elem * k.m * k.n) as f64,
        flight: 1024.0,
        ..Load::default()
    })
}

fn nm_launches(k: &NarrowMm, step: &Step) -> Vec<Launch> {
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
            Arg::value(&k.a),
            Arg::value(&k.b),
            Arg::value(&k.flags),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

/// A matmul of rows `x` by a BF16 leaf weight.
struct LeafMm {
    x: T,
    w: T,
    rows: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
}

/// Matches matmul `mat` under `at` within `limits(n, k)`.
fn leaf_mm(tree: &Tree, mat: T, at: T, limits: impl Fn(usize, usize) -> bool) -> Option<LeafMm> {
    let node = tree.node(mat);
    let (x, w) = (node.args[0], node.args[1]);
    if !tree.leaf(w) || tree.node(w).form.name() != BF16_FORM.name() {
        return None;
    }
    let x_bf16 = form_bf16(tree.node(x).form)?;
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if !limits(n, k) {
        return None;
    }
    if tree.node(x).shape.last() != Some(&k) || tree.node(at).shape.last() != Some(&n) {
        return None;
    }
    let total_x = tree.elements(x);
    if total_x == 0 || !total_x.is_multiple_of(k) {
        return None;
    }
    let rows = total_x / k;
    Some(LeafMm {
        x,
        w,
        rows,
        n,
        k,
        x_bf16,
    })
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    let y_bf16 = form_bf16(tree.node(at).form)?;
    let site = site::match_site(tree, at)?;
    let limits = |n: usize, k: usize| {
        n != 0 && n <= MAX_N && (MIN_K..=MAX_K).contains(&k) && k.is_multiple_of(8)
    };
    let LeafMm {
        x,
        w,
        rows: m,
        n,
        k,
        x_bf16,
    } = leaf_mm(tree, site.mat, at, limits)?;
    if !(2..=MAX_ROWS).contains(&m) || tree.elements(at) != m.checked_mul(n)? {
        return None;
    }
    if u32::try_from(m).is_err()
        || u32::try_from(n).is_err()
        || u32::try_from(k).is_err()
        || m.checked_mul(k).is_none()
        || n.checked_mul(k).is_none()
    {
        return None;
    }
    let o_bf16 = site
        .other
        .and_then(|o| form_bf16(tree.node(o).form))
        .unwrap_or(false);
    let flags = u32::from(o_bf16) | site.round_flags;
    let target = plan_target(tree, m);
    let small_m_max = DispatchTune::at(&tree.knobs, target).small_m_max();
    let kernel = NarrowMm {
        m,
        n,
        k,
        mode: site.mode,
        a: site.a,
        b: site.b,
        x_bf16,
        y_bf16,
        flags,
        small_m_max,
        tune: port.tune(&tree.knobs, &target),
    };
    let reads = [x, w].into_iter().chain(site.other);
    Some(Ok(vec![Draft::new(kernel, reads, m * n)]))
}

kernel_file! {
    kernel = "mm_bf16_narrow",
    file = "mm_bf16_narrow.cu",
    rule = "cuda_mm_bf16_narrow",
    check = propose,
    concrete {
        threads: NM_THREADS = 256;
    }
    optional {
        min_blocks: NM_MIN_BLOCKS = 0, knob 1..=5, unset;
    }
}
