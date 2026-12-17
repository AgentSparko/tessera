//! RDNA 3/3.5/4 vectorized INT4, Q4_0, MXFP8, and Q8_0 GEMV.

use crate::{plan_target, rocm_source};
use tessera_device::{f32_only, rocm_rule};
use tessera_device_linear::{LOCAL, gemv_epi, gemv_launch, gemv_load_for};
use tessera_graph::{Op, Order};
use tessera_linear::io::{rocm_needs, weight_x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::{Matmul, Picked};
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Ops, Shape, Step, T, Term, Tree};

const ROCM_GEMV_G12: &str = include_str!("gemv.cu");

const GEMV_LOCAL: &[(&str, &str)] = &[LOCAL[0], crate::ROCMFPX_CUH];
tessera_device::device_module!(pub(crate) rocm_g12_gemv = Rocm("rocm_gemv_g12.kernel", ROCM_GEMV_G12, GEMV_LOCAL));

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
    RocmFp4,
    RocmFp4Fast,
    RocmFp2,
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

const FORM_META: [([&str; 4], &str, usize); 7] = [
    (g12_entries!("rocm_g12_int4"), "rocm_gemv_int4_g32", 148),
    (g12_entries!("rocm_g12_q40"), "rocm_gemv_q4_0", 148),
    (g12_entries!("rocm_g12_mxfp8"), "rocm_gemv_mxfp8", 268),
    (g12_entries!("rocm_g12_q80"), "rocm_gemv_q8_0", 276),
    (g12_entries!("rocm_g12_rocmfp4"), "rocm_gemv_rocmfp4", 148),
    (
        g12_entries!("rocm_g12_rocmfp4_fast"),
        "rocm_gemv_rocmfp4_fast",
        140,
    ),
    (g12_entries!("rocm_g12_rocmfp2"), "rocm_gemv_rocmfp2", 84),
];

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
    let (ref entries, name, sb_words) = FORM_META[form as usize];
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
        "rocmfp4" => G12Form::RocmFp4,
        "rocmfp4_fast" => G12Form::RocmFp4Fast,
        "rocmfp2" => G12Form::RocmFp2,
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

fn pick_meta(form: G12Form) -> (&'static str, usize) {
    const P: [&str; 3] = [
        "rocm_pick_rocmfp4",
        "rocm_pick_rocmfp4_fast",
        "rocm_pick_rocmfp2",
    ];
    let i = form as usize - G12Form::RocmFp4 as usize;
    (P[i], 2 * FORM_META[form as usize].2 * 4)
}

/// RDNA 3/3.5/4 streaming picked MoE matmul for ROCmFPX weights.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("rocm_picked"),
    sizes = self.dims,
    work = self.dims[0] * self.dims[1] * self.dims[2],
    accepts = picked_accepts,
    emits = f32_only,
    needs = rocm_needs(pick_meta(self.g12_form).1, 64, false),
    order = Order::PerConfig,
    source = rocm_source(rocm_g12_gemv(), "ROCM_G12_WAVES", self.waves, pick_meta(self.g12_form).0),
    launches = picked_launches,
    shape = Shape::Grid { across: self.dims[1].div_ceil(4), down: self.dims[0], threads: 64 },
    load = picked_load,
    load_key = tessera_lower::load_key((self.dims, self.pick, self.g12_form, self.waves)),
    unproven,
)]
struct RocmPickedG12 {
    dims: [usize; 3],
    pick: [usize; 5],
    g12_form: G12Form,
    form: &'static dyn Stored,
    waves: Option<usize>,
}

fn picked_accepts(k: &RocmPickedG12, i: usize, f: &dyn Stored) -> bool {
    f.name() == ["f32", k.form.name(), "u32"].get(i).copied().unwrap_or("")
}

fn picked_load(k: &RocmPickedG12, _: usize) -> Option<Load> {
    let [rows, n, d] = k.dims;
    Some(Load {
        threads: n.div_ceil(4) * rows * 64,
        group: 64,
        trips: (d as f64 / 1024.0).max(1.0),
        reads: vec![
            k.form.bytes(rows * n * d) as f64,
            (4 * (rows / k.pick[3].max(1)) * d) as f64,
            (4 * rows) as f64,
        ],
        written: (4 * rows * n) as f64,
        flight: 1024.0,
        group_bytes: pick_meta(k.g12_form).1 as f64,
        trip: Ops {
            float: 4.0,
            int: 4.0,
            shared: 1.125,
            loads: 1.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
    })
}

fn picked_launches(k: &RocmPickedG12, step: &Step) -> Vec<Launch> {
    let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
    args.extend(k.dims.into_iter().chain(k.pick).map(Arg::count));
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

fn check_picked_g12(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    if !tree.chip.starts_with("gfx11") && !tree.chip.starts_with("gfx12") {
        return None;
    }
    let site: Matmul = tree.site(at)?;
    let Picked {
        count,
        stride,
        offset,
        repeat,
        first,
        ..
    } = site.picked?;
    let g12_form = match site.form.name() {
        "rocmfp4" => G12Form::RocmFp4,
        "rocmfp4_fast" => G12Form::RocmFp4Fast,
        "rocmfp2" => G12Form::RocmFp2,
        _ => return None,
    };
    if site.m == 0 || site.n == 0 || site.k == 0 {
        return None;
    }
    if tree.node(site.x).form.name() != "f32"
        || tree.node(at).form.name() != "f32"
        || !tree.leaf(site.w)
    {
        return Some(Err("rocm_picked_g12 requires f32 io and leaf weight".into()));
    }
    if !site.k.is_multiple_of(32) {
        return Some(Err(format!(
            "k={} not multiple of 32 for {}",
            site.k,
            site.form.name()
        )));
    }
    let k = RocmPickedG12 {
        dims: [site.m, site.n, site.k],
        pick: [count, stride, offset, repeat, first.unwrap_or(0)],
        g12_form,
        form: site.form,
        waves: Tune::at(&tree.knobs, plan_target(tree, site.m)).waves_per_eu(),
    };
    Some(Ok(vec![Draft::new(k, site.reads(), site.m * site.n)]))
}

rocm_rule!("rocm_picked_g12", check = check_picked_g12);
