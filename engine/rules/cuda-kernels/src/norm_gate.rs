//! Fused CUDA/ROCm RMSNorm with output activation gate.

use crate::kit::{flag_bf16, flag_bytes, form_bf16, kernel_file, plan_target, with_cuda_define};
use tessera_device::{Backend, cuda_prefixed, cuda_rule, needs, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::{plain, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Tree, load_key,
};

tessera_device::device_module!(
    rocm_text = Rocm("norm_gate.kernel", include_str!("norm_gate.cu"), &[])
);

tessera_lower::knob_table! {
    kernel "norm_gate_rocm" as RocmTune;
    small_row_limit = SMALL_ROW_LIMIT, knob 0..=4096;
    fast_path = 1, knob 0..=1;
    nt_stores = 0, knob 0..=1;
    waves_per_eu, knob 1..=16, unset;
}

const WARP_LANES: usize = 32;
pub(crate) const SMALL_ROW_LIMIT: usize = 256;
pub(crate) const MAX_ROWS: usize = (u32::MAX as usize) - 4;
pub(crate) const MAX_WIDTH: usize = (u32::MAX as usize) - 128;

fn flag_slot(flags: u8) -> usize {
    match flags {
        0b0000 => 0,
        0b0010 => 1,
        0b1111 => 2,
        _ => 3,
    }
}

fn pick_entry(warps: usize, flags: u8) -> &'static str {
    const E: [[&str; 4]; 2] = [
        ["ng_w1_f32", "ng_w1_wbf16", "ng_w1_bf16", "ng_w1_mixed"],
        ["ng_w4_f32", "ng_w4_wbf16", "ng_w4_bf16", "ng_w4_mixed"],
    ];
    E[usize::from(warps != 1)][flag_slot(flags)]
}

fn kernel_name(rocm: bool, flags: u8) -> &'static str {
    const N: [[&str; 4]; 2] = [
        [
            "norm_gate_cuda",
            "norm_gate_cuda_wbf16",
            "norm_gate_cuda_bf16",
            "norm_gate_cuda_mixed",
        ],
        [
            "norm_gate_rocm",
            "norm_gate_rocm_wbf16",
            "norm_gate_rocm_bf16",
            "norm_gate_rocm_mixed",
        ],
    ];
    N[usize::from(rocm)][flag_slot(flags)]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = kernel_name(self.rocm, self.flags),
    sizes = [self.rows, self.width, usize::from(self.silu)],
    work = self.rows * self.width,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = if self.rocm { needs(Backend::Rocm, 0, self.warps * WARP_LANES) } else { PORT.module.needs(0, self.warps * WARP_LANES) },
    accepts = input < 3 && form_bf16(form) == Some(flag_bf16(self.flags, input as u8)),
    emits = form_bf16(form) == Some(flag_bf16(self.flags, 3)),
    source = ng_source(self),
    launches = ng_launches,
    shape = Shape::grid((self.rows.div_ceil(self.warps), 1), self.warps * WARP_LANES),
    load = ng_load,
    load_key = load_key((self.rows, self.width, self.warps, self.silu, self.flags, self.tune, self.rocm, self.rocm_waves, self.rocm_fast, self.rocm_nt)),
    row_slice = (rows, 1, 1, 5, 0, 0), stream_io = (if self.width == 128 { 5 } else { 4 }, 0),
)]
struct NormGateCuda {
    rows: usize,
    width: usize,
    warps: usize,
    eps: f32,
    silu: bool,
    /// Bitmask: bit0=x, bit1=w, bit2=z, bit3=out BF16 flags.
    flags: u8,
    tune: Option<base::Tune>,
    rocm: bool,
    rocm_waves: Option<usize>,
    rocm_fast: bool,
    rocm_nt: bool,
}

fn slot_tier(width: usize, step: usize) -> usize {
    let n = width.div_ceil(step).next_power_of_two();
    if n <= 8 { n } else { 0 }
}

fn ng_slots(width: usize, flags: u8) -> usize {
    let step = if flags == 0b1111 && width.is_multiple_of(8) {
        256
    } else {
        128
    };
    usize::from(width > 128) * slot_tier(width, step)
}

fn ng_source(k: &NormGateCuda) -> Source {
    let entry = pick_entry(k.warps, k.flags);
    match k.tune {
        Some(t) => with_cuda_define(
            PORT.source(t, entry),
            "NG_SLOTS",
            ng_slots(k.width, k.flags),
        ),
        None => {
            let slots = if k.rocm_fast {
                ng_slots(k.width, k.flags)
            } else {
                0
            };
            let defs = [
                k.rocm_waves.map(|v| ("NG_WAVES", v)),
                (!k.rocm_fast).then_some(("NG_FAST_PATH", 0)),
                (slots > 0).then_some(("NG_SLOTS", slots)),
                k.rocm_nt.then_some(("NG_NT_STORES", 1)),
            ];
            Source::rocm(
                cuda_prefixed(rocm_text(), defs.into_iter().flatten()),
                entry,
            )
        }
    }
}

fn ng_load(k: &NormGateCuda, _: usize) -> Option<Load> {
    let elems = k.rows * k.width;
    let [x, w, z, o] = [
        flag_bytes(k.flags, 0, elems),
        flag_bytes(k.flags, 1, k.width),
        flag_bytes(k.flags, 2, elems),
        flag_bytes(k.flags, 3, elems),
    ];
    let cached = k.width == 128
        || (k.rocm_fast || k.tune.is_some_and(|t| t.fast_path() != 0))
            && ng_slots(k.width, k.flags) > 0;
    let reads = if cached {
        vec![x, w, z]
    } else {
        vec![x, x, w, z]
    };
    let trip = Ops {
        float: 20.0,
        loads: 3.0,
        width: if k.flags == 0b1111 { 8.0 } else { 16.0 },
        fresh: 1.0,
        ..Ops::default()
    };
    Some(Load {
        threads: k.rows.div_ceil(k.warps) * k.warps * WARP_LANES,
        group: k.warps * WARP_LANES,
        trips: k.width.div_ceil(128) as f64,
        trip,
        reads,
        written: o,
        flight: 512.0,
        ..Load::default()
    })
}

fn ng_launches(k: &NormGateCuda, step: &Step) -> Vec<Launch> {
    let mode = u32::from(k.silu) | (u32::from(k.flags) << 1);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::value(&k.eps),
        Arg::count(k.rows),
        Arg::count(k.width),
        Arg::value(&mode),
    ];
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

pub(crate) fn check_bounds(rows: usize, width: usize) -> Option<usize> {
    if rows == 0 || width == 0 || rows > MAX_ROWS || width > MAX_WIDTH || !width.is_multiple_of(4) {
        return None;
    }
    let warps = if rows <= SMALL_ROW_LIMIT { 1 } else { 4 };
    u32::try_from(rows).ok()?;
    u32::try_from(width).ok()?;
    u32::try_from(rows.div_ceil(warps)).ok()?;
    rows.checked_mul(width)?;
    Some(warps)
}

/// The sigmoid and SiLU wants of one rule.
macro_rules! gate_wants {
    ($sigmoid:ident, $silu:ident, $rule:literal) => {
        tessera_composites::want! {
            const $sigmoid = $rule reads "norm_sigmoid_gate" {
                inputs: ["x", "w", "z"],
                outputs: ["y"],
                values: ["eps"],
                taps: ["norm", "gate"],
                bodies: [0x26a9_0ef3_d21b_c312],
            }
        }
        tessera_composites::want! {
            const $silu = $rule reads "norm_silu_gate" {
                inputs: ["x", "w", "z"],
                outputs: ["y"],
                values: ["eps"],
                taps: ["norm", "gate"],
                bodies: [0x46de_48b4_1d86_83e7],
            }
        }
    };
}
gate_wants!(CUDA_SIGMOID, CUDA_SILU, "norm_gate_cuda");
gate_wants!(ROCM_SIGMOID, ROCM_SILU, "norm_gate_rocm");

type Gated = tessera_composites::Named<3, 1, 1, 0, 2>;

fn match_site(tree: &Tree, at: T, rocm: bool) -> Option<(NormGateCuda, [T; 3])> {
    let [sigmoid, silu] = if rocm {
        [&ROCM_SIGMOID, &ROCM_SILU]
    } else {
        [&CUDA_SIGMOID, &CUDA_SILU]
    };
    let plain_gate = Gated::find(tree, at, sigmoid).map(|site| (site, false));
    let (site, silu) = plain_gate.or_else(|| Some((Gated::find(tree, at, silu)?, true)))?;
    let tessera_composites::Named {
        inputs: reads,
        outputs: [_],
        values: [eps],
        counts: [],
        taps: [norm, gate],
        compute: _,
        body: _,
    } = site;
    let [x, w, z] = reads;
    let len = tree.elements(at);
    let o_bf16 = form_bf16(writable(tree.node(at).form))?;
    let x_node = tree.node(x);
    form_bf16(norm.form)?;
    form_bf16(gate.form)?;
    let (xb, zb, wb) = (
        form_bf16(x_node.form)?,
        form_bf16(tree.node(z).form)?,
        form_bf16(plain(tree.node(w).form))?,
    );
    let width = *x_node.shape.last()?;
    let sized = eps.is_finite()
        && eps >= 0.0
        && len > 0
        && width > 0
        && tree.elements(x) == len
        && tree.elements(z) == len
        && len.is_multiple_of(width)
        && tree.elements(w) == width;
    sized.then_some(())?;
    let rows = len / width;
    let base_warps = check_bounds(rows, width)?;
    let warps = if rocm {
        let lim = RocmTune::at(&tree.knobs, plan_target(tree, rows)).small_row_limit();
        if rows <= lim { 1 } else { 4 }
    } else {
        base_warps
    };
    let flags = u8::from(xb) | (u8::from(wb) << 1) | (u8::from(zb) << 2) | (u8::from(o_bf16) << 3);
    let k = NormGateCuda {
        rows,
        width,
        warps,
        eps,
        silu,
        flags,
        tune: None,
        rocm,
        rocm_waves: None,
        rocm_fast: false,
        rocm_nt: false,
    };
    Some((k, reads))
}

fn propose_with(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
    rocm: bool,
) -> Option<Result<Vec<Draft>, String>> {
    let (mut k, reads) = match_site(tree, at, rocm)?;
    let tgt = plan_target(tree, k.rows);
    if rocm {
        let rt = RocmTune::at(&tree.knobs, tgt);
        k.rocm_waves = rt.waves_per_eu();
        k.rocm_fast = rt.fast_path() != 0;
        k.rocm_nt = rt.nt_stores() != 0;
    } else {
        k.tune = Some(port.tune(&tree.knobs, &tgt));
    }
    Some(Ok(vec![Draft::new(k, reads, k.rows * k.width)]))
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    propose_with(tree, at, port, false)
}

fn propose_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    propose_with(tree, at, &PORT, true)
}

kernel_file! {
    kernel = "norm_gate",
    file = "norm_gate.cu",
    rule = "norm_gate_cuda",
    check = propose,
    concrete {
        w1_threads: NG_W1_THREADS = 32;
        w1_min_groups: NG_W1_MIN_GROUPS = 8, knob 1..=16;
        w4_threads: NG_W4_THREADS = 128;
        w4_min_groups: NG_W4_MIN_GROUPS = 4, knob 1..=8;
        fast_path: NG_FAST_PATH = 1, knob 0..=1;
    }
}

/// Zero-SMEM fused CUDA grouped norm-after-gate with optional D skip.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_ssm_gate_norm",
    sizes = [self.spec.rows, self.spec.groups, self.spec.width, usize::from(self.spec.has_d)],
    work = self.spec.elem_count(),
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    accepts = self.spec.accepts(input, form),
    emits = self.spec.emits(form),
    needs = PORT.module.needs(0, [4, 1][usize::from(self.small)] * WARP_LANES),
    source = with_cuda_define(
        PORT.source(self.tune, ["ng_post_w4", "ng_post_w1"][usize::from(self.small)]),
        "NG_POST_SLOTS",
        if self.tune.fast_path() == 0 {
            if self.spec.width <= 512 { 4 } else { 0 }
        } else {
            slot_tier(self.spec.width, 128)
        },
    ),
    launches = vec![self.spec.launch(step, [4, 1][usize::from(self.small)])],
    load = Some(self.spec.load([4, 1][usize::from(self.small)])),
    load_key = load_key((self.spec.load_key_bits([4, 1][usize::from(self.small)]), self.tune)),
    pdl,
)]
struct PostGateNormCuda {
    spec: tessera_composites::gate_norm::PostGateNorm,
    small: bool,
    tune: base::Tune,
}

fn propose_post(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let spec = tessera_composites::gate_norm::PostGateNorm::find_io(tree, at, true)?;
    let small = spec.groups_total() <= SMALL_ROW_LIMIT;
    let tune = PORT.tune(&tree.knobs, &plan_target(tree, spec.rows));
    let k = PostGateNormCuda { spec, small, tune };
    Some(vec![Draft::new(
        k,
        spec.read_slice().iter().copied(),
        spec.elem_count(),
    )])
}

rocm_rule!("norm_gate_rocm", check = propose_rocm);
cuda_rule!("cuda_ssm_gate_norm", propose_post);
