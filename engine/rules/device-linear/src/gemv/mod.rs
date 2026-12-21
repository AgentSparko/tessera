//! Streaming decode GEMV for BF16, F32, MXFP8 and INT4 weights.

mod relu2;
#[cfg(test)]
mod relu2_test;

use crate::epi::{gemv_launch, gemv_load_for};
use crate::{Backend, WARPS, cuda_rule, needs, rocm_rule, trip};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_linear::io::{THREADS, mx8_code, weight_x_accepts, x_accepts};
use tessera_linear::{gemv_epilogue, peel_row_prefix_weight};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Draft, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree};

tessera_lower::knob_table! {
    kernel "fast_gemv_bf16" as Bf16Tune;
    narrow_max_n = 64, knob 1..=u32::MAX as u64;
    narrow_min_k = 1024, knob 256..=131072;
    warps, knob 1..=32, unset;
    min_blocks, knob 1..=16, unset;
    min_blocks = 4, chip "sm_120";
    evict, knob 0..=1, unset;
    narrow_max_n = 4096, chip "sm_120";
    narrow_max_n = u32::MAX as usize, chip "sm_121";
}

tessera_lower::knob_table! {
    kernel "fast_gemv_mxfp8" as Mxfp8Tune;
    min_blocks, knob 1..=16, unset;
    warps = WARPS, knob 1..=16;
    narrow_max_n = 0, knob 0..=4096;
    narrow_warps = 4, knob 1..=16;
    prefetch, knob 0..=1, unset;
    load_hint, knob 0..=2, unset;
    load_hint = 1, chip "sm_121";
    unroll, knob 1..=8, unset;
}

tessera_lower::knob_table! {
    kernel "fast_gemv_int4_g32" as Int4Tune;
    min_blocks, knob 1..=16, unset;
    warps = WARPS, knob 1..=16;
}

tessera_lower::knob_table! {
    kernel "fast_gemv_f32" as F32Tune;
    warps, knob 1..=32, dynamic;
    min_blocks, knob 1..=16, unset;
}

tessera_lower::knob_table! {
    kernel "rocm_gemv_bf16" as RocmBf16Tune;
    narrow_max_n = 128, knob 1..=1024;
    narrow4_max_n = 512, knob 1..=2048;
    coop_min_k = 1024, knob 256..=8192;
    max_groups = 80, knob 40..=65535;
    max_groups = 192, chip "gfx1100";
    max_groups = 120, chip "gfx1101";
    max_groups = 128, chip "gfx1201";
    waves_per_eu, knob 1..=16, unset;
}

tessera_lower::knob_table! {
    kernel "rocm_gemv" as RocmGemvTune;
    waves_per_eu, knob 1..=16, unset;
}

const R4_ROWS: usize = 2;
const R4_SMEM: usize = WARPS * size_of::<f32>();
const R4_STEP: f64 = 2048.0;

const GEMV: &str = include_str!("gemv.cu");
const ROCM_GEMV: &str = include_str!("rocm.cu");

tessera_device::device_module!(pub(crate) gemv_text, gemv_source_with = Cuda("gemv.kernel", GEMV, crate::LOCAL));
tessera_device::device_module!(pub rocm_gemv_source = Rocm("rocm_gemv.kernel", ROCM_GEMV, crate::LOCAL));

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum GemvKind {
    Bf16,
    /// RDNA 3/3.5 only: two rows per 256-thread group.
    Bf16R4,
    /// RDNA 3/3.5 only: two rows per group.
    Bf16R2,
    Bf16Narrow,
    /// RDNA 3/3.5 only: one 128-thread group per row.
    Bf16Narrow4,
    /// RDNA 3/3.5 only: four rows per 128-thread group.
    F32,
    /// RDNA 3/3.5 only: one 256-thread group per row.
    F32Narrow,
    Mxfp8,
    Int4,
    /// RDNA 3/3.5 only: GGUF Q4_0 blocks.
    Q4_0,
}

impl GemvKind {
    fn is_bf16(self) -> bool {
        !matches!(
            self,
            GemvKind::Mxfp8 | GemvKind::Int4 | GemvKind::Q4_0 | GemvKind::F32 | GemvKind::F32Narrow
        )
    }
}

/// One backend's kernel for a GEMV kind.
struct Spec {
    entry: &'static str,
    name: &'static str,
    smem: usize,
    groups: usize,
    /// One lane's trip: 8 bf16 weights, or a staged chunk.
    trip: Ops,
}

fn rocm_trip(float: f64, int: f64, shared: f64, e4m3: f64) -> Ops {
    Ops {
        float,
        int,
        shared,
        e4m3,
        loads: 1.0,
        width: 16.0,
        fresh: 1.0,
        ..Ops::default()
    }
}

macro_rules! warp_entries {
    ($base:literal) => {
        warp_entries!($base; 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
    };
    ($base:literal; $($w:literal),+) => {[
        $([
            concat!($base, "_w", $w, "_f32_f32"),
            concat!($base, "_w", $w, "_f32_bf16"),
            concat!($base, "_w", $w, "_bf16_f32"),
            concat!($base, "_w", $w, "_bf16_bf16"),
        ]),+
    ]};
}

const MXFP8_ENTRIES: [[&str; 4]; 16] = warp_entries!("tessera_gemv_mxfp8");
const MXFP8P_ENTRIES: [[&str; 4]; 16] = warp_entries!("tessera_gemv_mxfp8p");
const INT4_ENTRIES: [[&str; 4]; 16] = warp_entries!("tessera_gemv_int4");
const INT4_K256_ENTRIES: [[&str; 4]; 16] = warp_entries!("tessera_gemv_int4_k256");

fn warped_entry(
    base: &'static str,
    table: &[[&'static str; 4]; 16],
    warps: usize,
    x_bf16: bool,
    y_bf16: bool,
) -> &'static str {
    if warps == WARPS {
        return base;
    }
    let io = usize::from(x_bf16) * 2 + usize::from(y_bf16);
    table[warps - 1][io]
}

fn int4_entry(k: usize, warps: usize, x_bf16: bool, y_bf16: bool) -> &'static str {
    if k.is_multiple_of(1024) {
        return warped_entry("tessera_gemv_int4", &INT4_ENTRIES, warps, x_bf16, y_bf16);
    }
    let io = usize::from(x_bf16) * 2 + usize::from(y_bf16);
    INT4_K256_ENTRIES[warps - 1][io]
}

fn spec(k: &FastGemv) -> Spec {
    use GemvKind::*;
    let (rocm, kind, n, kk, warps, x_bf16, y_bf16) =
        (k.rocm, k.kind, k.n, k.k, k.warps, k.x_bf16, k.y_bf16);
    let (entry, name, smem, groups, trip) = match (rocm, kind) {
        (false, Bf16 | Bf16R4 | Bf16R2 | Bf16Narrow | Bf16Narrow4) => {
            let (entry, smem, groups) = if matches!(kind, Bf16Narrow | Bf16Narrow4) {
                ("tessera_gemv_bf16_narrow", warps * 4, n)
            } else {
                ("tessera_gemv_bf16", 0, n.div_ceil(warps))
            };
            (
                entry,
                "fast_gemv_bf16",
                smem,
                groups,
                trip(8, 8, 3, if x_bf16 { 32 } else { 48 }),
            )
        }
        (false, F32 | F32Narrow) => (
            "tessera_gemv_f32_narrow",
            "fast_gemv_f32",
            warps * 4,
            n,
            trip(4, 4, 2, if x_bf16 { 24 } else { 32 }),
        ),
        (false, Mxfp8) => {
            let planar = k.form.name() == "mxfp8p";
            let (base, tab) = if planar {
                ("tessera_gemv_mxfp8p", &MXFP8P_ENTRIES)
            } else {
                ("tessera_gemv_mxfp8", &MXFP8_ENTRIES)
            };
            let smem = if planar {
                0
            } else {
                1024 * 4 + warps * 268 * 4
            };
            (
                warped_entry(base, tab, warps, x_bf16, y_bf16),
                "fast_gemv_mxfp8",
                smem,
                n.div_ceil(warps),
                Ops {
                    shared: if planar { 0.0 } else { 3.0 },
                    e4m3: 32.0,
                    ..trip(40, 48, 3, 48)
                },
            )
        }
        (false, Int4) => {
            const NM: [&str; 3] = [
                "fast_gemv_rocmfp4",
                "fast_gemv_rocmfp4_fast",
                "fast_gemv_rocmfp2",
            ];
            let name = crate::rocmfpx_idx(k.form.name()).map_or("fast_gemv_int4_g32", |i| NM[i]);
            let ops = if k.form.name() == "rocmfp2" {
                Ops {
                    shared: 16.0,
                    ..trip(48, 96, 2, 32)
                }
            } else {
                Ops {
                    shared: 40.0,
                    ..trip(80, 160, 3, 48)
                }
            };
            (
                int4_entry(kk, warps, x_bf16, y_bf16),
                name,
                1024 * 4 + warps * 296 * 4,
                (n / 2).div_ceil(warps),
                ops,
            )
        }
        (true, Bf16 | Bf16R4 | Bf16R2) => {
            let (entry, rows, smem) = match kind {
                Bf16R4 => ("rocm_gemv_bf16_r4", R4_ROWS, R4_SMEM),
                Bf16R2 => ("rocm_gemv_bf16_r2", 4, 0),
                _ => ("rocm_gemv_bf16", 16, 0),
            };
            let trip = rocm_trip(8.0, 4.0, 0.0, 0.0);
            let groups = match kind {
                Bf16R4 => n.div_ceil(rows).min(k.max_groups),
                Bf16R2 => n.div_ceil(rows).min(4096),
                _ => n.div_ceil(rows),
            };
            (entry, "rocm_gemv_bf16", smem, groups, trip)
        }
        (true, Bf16Narrow | Bf16Narrow4) => {
            let (entry, smem) = match kind {
                Bf16Narrow => ("rocm_gemv_bf16_narrow", WARPS * 4),
                _ => ("rocm_gemv_bf16_narrow4", 4 * 4),
            };
            let trip = rocm_trip(8.0, 4.0, 0.0, 0.0);
            (entry, "rocm_gemv_bf16", smem, n, trip)
        }
        (true, F32 | F32Narrow) => {
            let (entry, smem, groups) = match kind {
                F32Narrow => ("rocm_gemv_f32_narrow", WARPS * 4, n),
                _ => ("rocm_gemv_f32", 0, n.div_ceil(4)),
            };
            let trip = rocm_trip(2.0, 0.0, 0.0, 0.0);
            (entry, "rocm_gemv_f32", smem, groups, trip)
        }
        (_, Int4 | Q4_0) => {
            let (e, nm) = match kind {
                Q4_0 => ("rocm_gemv_q4_0", "rocm_gemv_q4_0"),
                _ => ("rocm_gemv_int4", "rocm_gemv_int4_g32"),
            };
            (
                e,
                nm,
                2 * 144 * 4,
                n.div_ceil(16),
                rocm_trip(16.0, 16.0, 4.5, 0.0),
            )
        }
        (true, Mxfp8) => (
            "rocm_gemv_mxfp8",
            "rocm_gemv_mxfp8",
            (2 * 264 + 256) * 4,
            n.div_ceil(16),
            rocm_trip(16.0, 16.0, 8.0, 16.0),
        ),
    };
    Spec {
        entry,
        name,
        smem,
        groups,
        trip,
    }
}

fn blk_def(kind: GemvKind) -> &'static str {
    match kind {
        GemvKind::Mxfp8 => "GEMV_MXFP8_BLK",
        GemvKind::Int4 => "GEMV_INT4_BLK",
        GemvKind::F32 | GemvKind::F32Narrow => "GEMV_F32_BLK",
        _ => "GEMV_BF16_BLK",
    }
}

/// Streaming decode GEMV for BF16, MXFP8, and INT4_G32 weights.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.spec().name,
    sizes = [1, self.n, self.k],
    work = self.n * self.k,
    accepts = gemv_accepts,
    emits = x_accepts(self.y_bf16, form),
    needs = gemv_needs(self),
    order = Order::PerConfig,
    source = gemv_source(self),
    launches = gemv_launches,
    shape = Shape::grid((self.spec().groups, 1), self.warps * 32),
    load = gemv_load,
    load_key = tessera_lower::load_key((
        self.n, self.k, self.mode, self.a.to_bits(), self.b.to_bits(),
        self.warps, self.custom_warps, self.min_blocks, self.kind, self.form.name(),
        (self.x_bf16, self.y_bf16, self.rocm, self.early, self.prefetch, self.load_hint, self.unroll, self.rms_eps.map(f32::to_bits), self.max_groups),
    )),
    unproven,
    pdl,
)]
struct FastGemv {
    n: usize,
    k: usize,
    mode: u32,
    a: f32,
    b: f32,
    warps: usize,
    custom_warps: bool,
    min_blocks: Option<u32>,
    prefetch: Option<u32>,
    load_hint: Option<u32>,
    unroll: Option<u32>,
    max_groups: usize,
    kind: GemvKind,
    rms_eps: Option<f32>,
    x_bf16: bool,
    y_bf16: bool,
    rocm: bool,
    early: bool,
    form: &'static dyn Stored,
}

impl FastGemv {
    fn spec(&self) -> Spec {
        spec(self)
    }
}

/// Whether the GEMV mode reads one value per output.
fn gemv_has_other(k: &FastGemv) -> bool {
    k.mode >= 4
}

fn gemv_accepts(k: &FastGemv, input: usize, form: &dyn Stored) -> bool {
    if gemv_has_other(k) && input == 2 {
        return form.name() == "f32";
    }
    weight_x_accepts(input, k.x_bf16, k.form, form)
}

fn gemv_needs(k: &FastGemv) -> Needs {
    let smem = k.spec().smem + usize::from(k.rms_eps.is_some()) * k.warps * 4;
    Needs {
        bf16_tile: !k.rocm,
        ..needs(
            if k.rocm { Backend::Rocm } else { Backend::Cuda },
            smem,
            k.warps * 32,
        )
    }
}

fn gemv_source(k: &FastGemv) -> Source {
    let entry = k.spec().entry;
    if k.rocm {
        let text = tessera_device::cuda_prefixed(
            rocm_gemv_source(),
            k.min_blocks.map(|v| ("ROCM_GEMV_WAVES", v as usize)),
        );
        return Source::rocm(text, entry);
    }
    let mut defs = Vec::new();
    if k.custom_warps {
        let def = match k.kind {
            GemvKind::Mxfp8 => "GEMV_MXFP8_WARPS",
            GemvKind::Int4 => "GEMV_INT4_WARPS",
            GemvKind::F32 | GemvKind::F32Narrow => "GEMV_F32_WARPS",
            _ => "GEMV_BF16_WARPS",
        };
        defs.push((def, k.warps));
    }
    for (name, val) in [
        (blk_def(k.kind), k.min_blocks),
        ("GEMV_MXFP8_PREFETCH", k.prefetch),
        ("GEMV_MXFP8_LOAD", k.load_hint.filter(|_| !k.kind.is_bf16())),
        ("GEMV_BF16_EVICT", k.load_hint.filter(|_| k.kind.is_bf16())),
        ("GEMV_MXFP8_UNROLL", k.unroll),
        (
            "GEMV_INT4_K256",
            (k.kind == GemvKind::Int4 && !k.k.is_multiple_of(1024)).then_some(1),
        ),
        ("X_BF16", k.x_bf16.then_some(1)),
        ("Y_BF16", k.y_bf16.then_some(1)),
        ("RMS_EPS_BITS", k.rms_eps.map(f32::to_bits)),
        ("GEMV_EARLY", k.early.then_some(1)),
        ("GEMV_PLANAR", (k.form.name() == "mxfp8p").then_some(1)),
    ] {
        if let Some(v) = val {
            defs.push((name, v as usize));
        }
    }
    defs.extend(mx8_code(k.form));
    defs.extend(crate::rocmfpx_code(k.form, "GEMV_I4_FORM"));
    gemv_source_with(entry, defs)
}

fn gemv_load(k: &FastGemv, _: usize) -> Option<Load> {
    let step = match k.kind {
        GemvKind::Bf16 | GemvKind::Bf16R2 => 256.0,
        GemvKind::Bf16Narrow | GemvKind::Bf16Narrow4 => (k.warps * 256) as f64,
        GemvKind::Bf16R4 => R4_STEP,
        GemvKind::F32 => 128.0,
        GemvKind::F32Narrow => (k.warps * 128) as f64,
        GemvKind::Mxfp8 | GemvKind::Int4 | GemvKind::Q4_0 => 1024.0,
    };
    let spec = k.spec();
    let total_groups = match (k.rocm, k.kind) {
        (true, GemvKind::Bf16R4) => k.n.div_ceil(R4_ROWS),
        (true, GemvKind::Bf16R2) => k.n.div_ceil(4),
        _ => spec.groups,
    };
    let passes = total_groups.div_ceil(spec.groups.max(1));
    let trips = (k.k as f64 / step).max(1.0) * passes as f64;
    let mut load = gemv_load_for(
        k.form,
        [k.n, k.k],
        [spec.groups, k.warps * 32],
        trips,
        spec.trip,
        [if k.x_bf16 { 2 } else { 4 }, if k.y_bf16 { 2 } else { 4 }],
    )?;
    if !k.rocm && matches!(k.kind, GemvKind::Bf16 | GemvKind::Bf16Narrow) {
        load.flight = 32.0;
    }
    if gemv_has_other(k) {
        load.reads.push((4 * k.n) as f64);
    }
    Some(load)
}

fn gemv_launches(k: &FastGemv, step: &Step) -> Vec<Launch> {
    let act = (!k.rocm || k.kind != GemvKind::Mxfp8).then_some((k.mode, k.a, k.b));
    let mut launches = gemv_launch(k.shape().expect("a grid"), k.n, k.k, act, step);
    if act.is_some() {
        let other = step.read(if gemv_has_other(k) { 2 } else { 0 });
        launches[0].args.insert(2, other);
    }
    launches
}

/// Peels unshared `Stage::Rms` over last dim `k`.
pub(crate) fn peel_rms(tree: &Tree, raw_x: T, k: usize) -> Option<(T, f32)> {
    let x_node = tree.node(raw_x);
    if tree.root(raw_x) {
        return None;
    }
    let Term::Stage(Stage::Rms { eps }) = &x_node.term else {
        return None;
    };
    if !eps.is_finite() || *eps < 0.0 {
        return None;
    }
    let &x_in = x_node.args.first()?;
    let in_node = tree.node(x_in);
    (matches!(in_node.form.name(), "f32" | "bf16") && in_node.shape.last() == Some(&k))
        .then_some((x_in, *eps))
}

type GemvPick = (GemvKind, T, T, bool, Option<f32>);

/// CUDA kind with peeled input and leaf weight.
fn cuda_kind(tree: &Tree, mat: T, n: usize, k: usize) -> Option<Result<GemvPick, String>> {
    let node = tree.node(mat);
    let (raw_x, w) = (node.args[0], node.args[1]);
    let bf16_tune = Bf16Tune::at(&tree.knobs, crate::plan_target(tree, 1));
    let narrow_max_n = bf16_tune.narrow_max_n();
    let narrow_min_k = bf16_tune.narrow_min_k();
    let rms_max_n = narrow_max_n.min(64);
    if !matches!(node.form.name(), "f32" | "bf16") {
        return Some(Err(format!(
            "output form {} (requires f32 or bf16)",
            node.form.name()
        )));
    }
    let Some(w_leaf) = peel_row_prefix_weight(tree, w, n, k) else {
        return Some(Err(
            "weight is not a direct leaf or safe row-prefix slice".into()
        ));
    };
    // Kind from leaf form first. RMS only when narrow.
    let kind = match tree.node(w_leaf).form.name() {
        "bf16" if k.is_multiple_of(8) && n <= narrow_max_n && k >= narrow_min_k => {
            GemvKind::Bf16Narrow
        }
        "bf16" if k.is_multiple_of(128) => GemvKind::Bf16,
        // A part trip leaves warp lanes idle: lanes is faster.
        "bf16" if k.is_multiple_of(8) => return None,
        "bf16" => return Some(Err(format!("k={k} is not a multiple of 8 for bf16"))),
        "mxfp8" | "mxfp8p" | "mxint8" if k.is_multiple_of(128) => GemvKind::Mxfp8,
        f @ ("mxfp8" | "mxfp8p" | "mxint8") => {
            return Some(Err(format!("k={k} is not a multiple of 128 for {f}")));
        }
        f @ ("int4_g32" | "rocmfp4" | "rocmfp4_fast" | "rocmfp2") => {
            let align = if f == "rocmfp4_fast" { 512 } else { 256 };
            if !k.is_multiple_of(align) {
                return Some(Err(format!("k={k} is not a multiple of {align} for {f}")));
            }
            if !n.is_multiple_of(2) {
                return Some(Err(format!("n={n} is not even for {f}")));
            }
            GemvKind::Int4
        }
        "f32" if k.is_multiple_of(4) && n <= rms_max_n && k >= 256 => GemvKind::F32Narrow,
        "f32" if n <= 128 => return None,
        other => {
            return Some(Err(format!(
                "weight form {other} (supports bf16, mxfp8, mxint8, int4_g32, rocmfp4, rocmfp4_fast, rocmfp2)"
            )));
        }
    };
    let can_rms = matches!(kind, GemvKind::F32Narrow | GemvKind::Bf16Narrow)
        && match tree.node(w_leaf).form.name() {
            "f32" => k.is_multiple_of(4) && n <= rms_max_n && k >= 256,
            "bf16" => k.is_multiple_of(8) && n <= rms_max_n && k >= narrow_min_k,
            _ => false,
        };
    let (x, rms_eps) = if can_rms {
        peel_rms(tree, raw_x, k).map_or((raw_x, None), |(xi, eps)| (xi, Some(eps)))
    } else {
        (raw_x, None)
    };
    let x_name = tree.node(x).form.name();
    let Some(x_bf16) = tessera_device::form_bf16(tree.node(x).form) else {
        return Some(Err(format!("input form {x_name} (requires f32 or bf16)")));
    };
    Some(Ok((kind, x, w_leaf, x_bf16, rms_eps)))
}

fn rocm_bf16_kind(tune: &RocmBf16Tune<'_>, n: usize, k: usize) -> GemvKind {
    if k >= tune.coop_min_k() {
        if n <= tune.narrow_max_n() {
            GemvKind::Bf16Narrow
        } else if n <= tune.narrow4_max_n() {
            GemvKind::Bf16Narrow4
        } else {
            GemvKind::Bf16R4
        }
    } else if k >= 256 {
        GemvKind::Bf16R2
    } else {
        GemvKind::Bf16
    }
}

/// The RDNA 3/3.5 kind, or why none fits.
fn rocm_kind(
    tree: &Tree,
    mat: T,
    n: usize,
    k: usize,
    mode: u32,
) -> Option<Result<(GemvKind, bool), String>> {
    let node = tree.node(mat);
    let (x, w) = (node.args[0], node.args[1]);
    if node.form.name() != "f32" || tree.node(x).form.name() != "f32" || !tree.leaf(w) {
        return Some(Err("rocm_gemv requires f32 io and leaf weight".into()));
    }
    let w_form = tree.node(w).form.name();
    if (tree.chip.starts_with("gfx11") || tree.chip.starts_with("gfx12"))
        && matches!(
            w_form,
            "int4_g32" | "q4_0" | "mxfp8" | "rocmfp4" | "rocmfp4_fast" | "rocmfp2"
        )
    {
        return None;
    }
    let tune = RocmBf16Tune::at(&tree.knobs, crate::plan_target(tree, 1));
    let kind = match w_form {
        "bf16" if k.is_multiple_of(8) => rocm_bf16_kind(&tune, n, k),
        "bf16" => return Some(Err(format!("k={k} is not a multiple of 8 for bf16"))),
        "f32" if k.is_multiple_of(4) && n <= 128 && k >= 256 => GemvKind::F32Narrow,
        "f32" if k.is_multiple_of(4) => GemvKind::F32,
        "f32" => return Some(Err(format!("k={k} is not a multiple of 4 for f32"))),
        "int4_g32" if k.is_multiple_of(32) => GemvKind::Int4,
        "int4_g32" => return Some(Err(format!("k={k} is not a multiple of 32 for int4_g32"))),
        "q4_0" if k.is_multiple_of(32) => GemvKind::Q4_0,
        "q4_0" => return Some(Err(format!("k={k} is not a multiple of 32 for q4_0"))),
        "mxfp8" if mode == 0 && k.is_multiple_of(32) => GemvKind::Mxfp8,
        "mxfp8" if mode != 0 => return None,
        "mxfp8" => return Some(Err(format!("k={k} is not a multiple of 32 for mxfp8"))),
        other => {
            return Some(Err(format!(
                "weight form {other} (supports f32, bf16, int4_g32, q4_0, mxfp8)"
            )));
        }
    };
    Some(Ok((kind, false)))
}

/// Matmul, mode, scales, and the optional other operand.
pub type GemvSite = (T, u32, f32, f32, Option<T>);

fn check_gemv(
    tree: &Tree,
    (mat, mode, a, b, other): GemvSite,
    y_bf16: bool,
    rocm: bool,
) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(mat);
    if node.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if tree.elements(x) != k || n == 0 || u32::try_from(n).is_err() || u32::try_from(k).is_err() {
        return None;
    }
    if let Some(o) = other
        && tree.elements(o) != n
    {
        return None;
    }
    let picked = if rocm {
        rocm_kind(tree, mat, n, k, mode).map(|r| r.map(|(k, b)| (k, x, w, b, None)))
    } else {
        cuda_kind(tree, mat, n, k)
    };
    let (kind, x, w_leaf, x_bf16, rms_eps) = match picked? {
        Ok(v) => v,
        Err(e) => return Some(Err(e)),
    };
    let bf16 = kind.is_bf16();
    let target = crate::plan_target(tree, 1);
    let u = |v: Option<usize>| v.map(|x| x as u32);
    let (mut prefetch, mut load_hint, mut unroll) = (None, None, None);
    let (warps, custom_warps, min_blocks) = if rocm {
        let threads = match kind {
            GemvKind::Bf16Narrow | GemvKind::Bf16R4 | GemvKind::F32Narrow => THREADS,
            GemvKind::Bf16Narrow4 | GemvKind::Bf16R2 | GemvKind::F32 => 128,
            _ => 64,
        };
        let waves = if bf16 {
            u(RocmBf16Tune::at(&tree.knobs, target).waves_per_eu())
        } else {
            u(RocmGemvTune::at(&tree.knobs, target).waves_per_eu())
        };
        (threads / 32, false, waves)
    } else if kind == GemvKind::Mxfp8 {
        let t = Mxfp8Tune::at(&tree.knobs, target);
        let w = if t.narrow_max_n() > 0 && n <= t.narrow_max_n() {
            t.narrow_warps()
        } else {
            t.warps()
        };
        (prefetch, load_hint, unroll) = (u(t.prefetch()), u(t.load_hint()), u(t.unroll()));
        (w, w != WARPS, u(t.min_blocks()))
    } else if kind == GemvKind::Int4 {
        let t = Int4Tune::at(&tree.knobs, target);
        let w = t.warps();
        (w, w != WARPS, u(t.min_blocks()))
    } else if matches!(kind, GemvKind::F32 | GemvKind::F32Narrow) {
        let t = F32Tune::at(&tree.knobs, target);
        let w = t.warps(|| if n <= 16 && k >= 4096 { 16 } else { WARPS });
        (w, w != WARPS, u(t.min_blocks()))
    } else {
        let t = Bf16Tune::at(&tree.knobs, target);
        let (w, custom) = match t.warps() {
            Some(w) if bf16 => (w, true),
            _ => (WARPS, false),
        };
        load_hint = u(t.evict()).filter(|_| bf16);
        (w, custom, u(t.min_blocks()))
    };
    let max_groups = if rocm {
        RocmBf16Tune::at(&tree.knobs, target).max_groups()
    } else {
        usize::MAX
    };
    let kernel = FastGemv {
        n,
        k,
        mode,
        a,
        b,
        warps,
        custom_warps,
        min_blocks,
        prefetch,
        load_hint,
        unroll,
        max_groups,
        kind,
        rms_eps,
        x_bf16,
        y_bf16,
        rocm,
        early: tree.weighed(w_leaf),
        form: tree.node(w_leaf).form,
    };
    let reads = [x, w_leaf].into_iter().chain(other);
    let mut drafts = vec![Draft::new(kernel, reads.clone(), n).choice(0)];
    let bf16_narrow = !rocm
        && kind == GemvKind::Bf16
        && n <= 512
        && k >= Bf16Tune::at(&tree.knobs, target).narrow_min_k()
        && tree
            .knobs
            .at("fast_gemv_bf16", "narrow_max_n", &target)
            .is_none();
    if bf16_narrow {
        drafts.push(
            Draft::new(
                FastGemv {
                    kind: GemvKind::Bf16Narrow,
                    ..kernel
                },
                reads,
                n,
            )
            .choice(1),
        );
    }
    Some(Ok(drafts))
}

fn propose_with<const ROCM: bool>(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_name = tree.node(at).form.name();
    if !matches!(y_name, "f32" | "bf16") || (ROCM && y_name != "f32") {
        return None;
    }
    let site = gemv_epi(tree, at)?;
    check_gemv(tree, site, y_name == "bf16", ROCM)?.ok()
}

/// Shared epilogues, `tanh`, and gated `sigmoid` or `tanh`.
pub fn gemv_epi(tree: &Tree, at: T) -> Option<GemvSite> {
    let f32_at = |t| tree.node(t).form.name() == "f32";
    let node = tree.node(at);
    if node.term == Term::Stage(Stage::Mul)
        && let Some(&b) = node.args.get(1)
    {
        for (cand, other) in [(node.args[0], b), (b, node.args[0])] {
            if cand == other
                || tree.root(cand)
                || !f32_at(cand)
                || !f32_at(other)
                || tree.node(other).shape != node.shape
            {
                continue;
            }
            let cnode = tree.node(cand);
            let mode = match cnode.term {
                Term::Stage(Stage::Act(Act::Sigmoid)) => 4,
                Term::Stage(Stage::Act(Act::Tanh)) => 5,
                Term::Stage(Stage::Act(Act::Silu)) => 6,
                _ => continue,
            };
            let mat = cnode.args[0];
            if mat != other
                && !tree.root(mat)
                && tree.node(mat).term == Term::Op(Op::Matmul)
                && f32_at(mat)
            {
                return Some((mat, mode, 1.0, 1.0, Some(other)));
            }
        }
    }
    if node.term == Term::Stage(Stage::Act(Act::Tanh)) {
        let mat = node.args[0];
        if !tree.root(mat) && f32_at(mat) {
            return Some((mat, 3, 1.0, 1.0, None));
        }
    }
    let (mat, mode, a, b) = gemv_epilogue(tree, at)?;
    let mut cur = at;
    while cur != mat {
        cur = tree.node(cur).args[0];
        if !f32_at(cur) {
            return None;
        }
    }
    Some((mat, mode, a, b, None))
}

fn why_with<const ROCM: bool>(tree: &Tree, at: T) -> Option<String> {
    let y_bf16 = !ROCM && tree.node(at).form.name() == "bf16";
    check_gemv(tree, (at, 0, 1.0, 1.0, None), y_bf16, ROCM)?.err()
}

cuda_rule!("fast_gemv", propose_with::<false>, why = why_with::<false>);
rocm_rule!("rocm_gemv", propose_with::<true>, why = why_with::<true>);
