//! RDNA 3/3.5/4 vectorized INT4, Q4_0, MXFP8, and Q8_0 GEMV.

use crate::{plan_target, rocm_source};
use tessera_device::{f32_only, rocm_rule};
use tessera_device_linear::{LOCAL, gemv_epi, gemv_launch, gemv_load_for};
use tessera_graph::{Op, Order};
use tessera_linear::io::{rocm_needs, weight_x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Kernel, Launch, Load, Ops, Shape, Step, T, Term, Tree};

const ROCM_GEMV_G12: &str = include_str!("gemv.cu");

tessera_device::device_module!(rocm_g12_gemv = Rocm("rocm_gemv_g12.kernel", ROCM_GEMV_G12, LOCAL));

tessera_lower::knob_table! {
    kernel "rocm_gemv_g12";
    waves_per_eu, knob 1..=16, unset;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum G12Form {
    Int4,
    Q40,
    Mxfp8,
    Q80,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum G12Shape {
    R8,
    R4,
    R2,
    Narrow,
}

macro_rules! g12_entries {
    ($base:literal) => {
        [
            $base,
            concat!($base, "_r4"),
            concat!($base, "_r2"),
            concat!($base, "_narrow"),
        ]
    };
}

const INT4_ENTRIES: [&str; 4] = g12_entries!("rocm_g12_int4");
const Q40_ENTRIES: [&str; 4] = g12_entries!("rocm_g12_q40");
const MXFP8_ENTRIES: [&str; 4] = g12_entries!("rocm_g12_mxfp8");
const Q80_ENTRIES: [&str; 4] = g12_entries!("rocm_g12_q80");

struct G12Spec {
    entry: &'static str,
    name: &'static str,
    smem: usize,
    groups: usize,
    warps: usize,
    trip: Ops,
}

fn spec(form: G12Form, shape: G12Shape, n: usize) -> G12Spec {
    let (idx, rows, warps) = match shape {
        G12Shape::R8 => (0, 8, 2),
        G12Shape::R4 => (1, 4, 2),
        G12Shape::R2 => (2, 2, 2),
        G12Shape::Narrow => (3, 1, 4),
    };
    let (entries, name, sb_words) = match form {
        G12Form::Int4 => (&INT4_ENTRIES, "rocm_gemv_int4_g32", 148),
        G12Form::Q40 => (&Q40_ENTRIES, "rocm_gemv_q4_0", 148),
        G12Form::Mxfp8 => (&MXFP8_ENTRIES, "rocm_gemv_mxfp8", 268),
        G12Form::Q80 => (&Q80_ENTRIES, "rocm_gemv_q8_0", 276),
    };
    let pad = if shape == G12Shape::Narrow { 4 } else { 0 };
    let scale = (rows.max(2) / 2) as f64;
    let (shared, e4m3) = match form {
        G12Form::Mxfp8 => (scale, 2.0 * scale),
        G12Form::Q80 => (scale, 0.0),
        _ => (0.5625 * scale, 0.0),
    };
    G12Spec {
        entry: entries[idx],
        name,
        smem: (warps * sb_words + pad) * 4,
        groups: n.div_ceil(rows),
        warps,
        trip: Ops {
            float: 2.0 * scale,
            int: 2.0 * scale,
            shared,
            e4m3,
            loads: 1.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
    }
}

/// RDNA 3/3.5/4 streaming decode GEMV kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.spec().name,
    sizes = [1, self.n, self.k],
    work = self.n * self.k,
    accepts = gemv_accepts,
    emits = f32_only,
    needs = rocm_needs(self.spec().smem, self.spec().warps * 32, false),
    order = Order::PerConfig,
    source = rocm_source(rocm_g12_gemv(), "ROCM_G12_WAVES", self.waves, self.spec().entry),
    launches = gemv_launches,
    shape = Shape::Grid {
        across: self.spec().groups,
        down: 1,
        threads: self.spec().warps * 32,
    },
    load = gemv_load,
    load_key = tessera_lower::load_key((
        self.n, self.k, self.mode, self.a.to_bits(), self.b.to_bits(),
        self.g12_form, self.g12_shape, self.form.name(), self.waves,
    )),
    unproven,
)]
struct RocmGemvG12 {
    n: usize,
    k: usize,
    mode: u32,
    a: f32,
    b: f32,
    g12_form: G12Form,
    g12_shape: G12Shape,
    form: &'static dyn Stored,
    waves: Option<usize>,
}

impl RocmGemvG12 {
    fn spec(&self) -> G12Spec {
        spec(self.g12_form, self.g12_shape, self.n)
    }
}

fn gemv_accepts(k: &RocmGemvG12, input: usize, form: &dyn Stored) -> bool {
    if k.mode >= 4 && input == 2 {
        return form.name() == "f32";
    }
    weight_x_accepts(input, false, k.form, form)
}

fn gemv_load(k: &RocmGemvG12, _: usize) -> Option<Load> {
    let sp = k.spec();
    let step = if k.g12_shape == G12Shape::Narrow {
        (sp.warps * 1024) as f64
    } else {
        1024.0
    };
    let trips = (k.k as f64 / step).max(1.0);
    let mut load = gemv_load_for(
        k.form,
        [k.n, k.k],
        [sp.groups, sp.warps * 32],
        trips,
        sp.trip,
        [4, 4],
    )?;
    load.flight = 1024.0;
    if k.mode >= 4 {
        load.reads.push((4 * k.n) as f64);
    }
    Some(load)
}

fn gemv_launches(k: &RocmGemvG12, step: &Step) -> Vec<Launch> {
    let act = Some((k.mode, k.a, k.b));
    let mut launches = gemv_launch(k.shape().expect("a grid"), k.n, k.k, act, step);
    let other = step.read(if k.mode >= 4 { 2 } else { 0 });
    launches[0].args.insert(2, other);
    launches
}

fn pick_shape(n: usize, k: usize) -> G12Shape {
    if n <= 256 && k >= 2048 {
        G12Shape::Narrow
    } else if n <= 2048 {
        G12Shape::R2
    } else if k <= 8192 && n <= 32768 {
        G12Shape::R4
    } else {
        G12Shape::R8
    }
}

fn check_gemv_g12(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    if !tree.chip.starts_with("gfx11") && !tree.chip.starts_with("gfx12") {
        return None;
    }
    let (mat, mode, a, b, other) = gemv_epi(tree, at)?;
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if tree.elements(x) != k || n == 0 || other.is_some_and(|o| tree.elements(o) != n) {
        return None;
    }
    let form = tree.node(w).form;
    let g12_form = match form.name() {
        "int4_g32" => G12Form::Int4,
        "q4_0" => G12Form::Q40,
        "mxfp8" => G12Form::Mxfp8,
        "q8_0" => G12Form::Q80,
        _ => return None,
    };
    if tree.node(at).form.name() != "f32"
        || node.form.name() != "f32"
        || tree.node(x).form.name() != "f32"
        || !tree.leaf(w)
    {
        return Some(Err("rocm_gemv_g12 requires f32 io and leaf weight".into()));
    }
    if !k.is_multiple_of(32) {
        return Some(Err(format!(
            "k={k} is not a multiple of 32 for {}",
            form.name()
        )));
    }
    let waves = Tune::at(&tree.knobs, plan_target(tree, 1)).waves_per_eu();
    let kernel = RocmGemvG12 {
        n,
        k,
        mode,
        a,
        b,
        g12_form,
        g12_shape: pick_shape(n, k),
        form,
        waves,
    };
    let reads = [x, w].into_iter().chain(other);
    Some(Ok(vec![Draft::new(kernel, reads, n)]))
}

rocm_rule!("rocm_gemv_g12", check = check_gemv_g12);
