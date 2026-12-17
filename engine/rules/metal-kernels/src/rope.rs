//! In-place and fused norm rotary positions on Metal.

use tessera_graph::{Order, Pairs, Stage};
use tessera_kernels::rope::{Tune, fused_norm, norm_inplace};
use tessera_lower::form::{F32_FORM, Load as Stored, metal_code, plain, writable};
use tessera_lower::module::LANES;
use tessera_lower::{
    Arg, Backend, DType, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Tree, UNPROVEN, load_key, plan_target, sites,
};

/// Max row width cached in registers for fused norm-rope.
const NORM_CACHE_WIDTH: usize = 512;

const NORM_NAMES: [&str; 4] = [
    "norm_rope_metal",
    "norm_rope_metal_adj",
    "rms_rope_metal",
    "rms_rope_metal_adj",
];

const NORM_H128_ENTRIES: [&str; 3] = [
    "norm_rope_mtl_h128_f32",
    "norm_rope_mtl_h128_bf16",
    "norm_rope_mtl_h128_f16",
];
const NORM_H256_ENTRIES: [&str; 3] = [
    "norm_rope_mtl_h256_f32",
    "norm_rope_mtl_h256_bf16",
    "norm_rope_mtl_h256_f16",
];
const NORM_H512_ENTRIES: [&str; 3] = [
    "norm_rope_mtl_h512_f32",
    "norm_rope_mtl_h512_bf16",
    "norm_rope_mtl_h512_f16",
];
const NORM_GEN_ENTRIES: [&str; 2] = ["norm_rope_mtl_gen_half", "norm_rope_mtl_gen_adj"];

tessera_kernel_registry::knob_table! {
    kernel "norm_rope_metal" as NormTune;
    warps = 4, knob 1..=32;
    target_groups = 8, knob 1..=256;
}

tessera_lower::kernel_module! {
    file = "rope.metal",
    base = tessera_kernels::rope,
    rule = "rope_metal",
    names = ["rope_metal", "rope_metal_adj"],
    code = tessera_lower::form::metal_code,
    entries = [
        ["rope_mtl_f32_half", "rope_mtl_f32_adj"],
        ["rope_mtl_bf16_half", "rope_mtl_bf16_adj"],
        ["rope_mtl_f16_half", "rope_mtl_f16_adj"],
    ],
}

/// Fused RMS norm and rotary embedding in one Metal launch.
#[derive(Clone, Copy, Debug)]
struct NormRopeMetal {
    tune: Tune,
    max_warps: usize,
    target_groups: usize,
    positions: usize,
    heads: usize,
    width: usize,
    turned: usize,
    eps: f32,
    theta: f32,
    adjacent: bool,
    weighted: bool,
    inplace: bool,
    x_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
}

impl NormRopeMetal {
    /// Returns `(across, hpg, warps, threads)` for this launch.
    fn grid(&self) -> (usize, usize, usize, usize) {
        let min_hpg = self.heads.clamp(1, 2);
        let hpg = if self.positions >= self.target_groups {
            self.heads.max(1)
        } else {
            let groups = self.target_groups.div_ceil(self.positions.max(1));
            self.heads.div_ceil(groups).max(min_hpg)
        };
        let warps = hpg.min(self.max_warps).max(1);
        let threads = warps * LANES;
        (self.heads.div_ceil(hpg), hpg, warps, threads)
    }

    fn flags(&self) -> u32 {
        let x = metal_code(self.x_form, false).expect("verified x") as u32;
        let w = metal_code(self.w_form, false).expect("verified w") as u32;
        let o = metal_code(self.out_form, false).expect("verified out") as u32;
        x | (w << 2) | (o << 4) | (u32::from(self.weighted) << 6)
    }
    fn entry(&self) -> &'static str {
        if !self.adjacent && self.x_form.name() == self.out_form.name() {
            let code = metal_code(self.x_form, false).expect("verified x");
            if self.width == 128 {
                return NORM_H128_ENTRIES[code];
            }
            if self.width == 256 {
                return NORM_H256_ENTRIES[code];
            }
            if self.width == 512 {
                return NORM_H512_ENTRIES[code];
            }
        }
        NORM_GEN_ENTRIES[usize::from(self.adjacent)]
    }

    fn shared_bytes(&self) -> usize {
        if !self.adjacent
            && self.x_form.name() == self.out_form.name()
            && matches!(self.width, 128 | 256 | 512)
        {
            return (self.width / 2) * 2 * 4;
        }
        0
    }
}

impl Kernel for NormRopeMetal {
    fn name(&self) -> &'static str {
        let idx = usize::from(!self.weighted) * 2 + usize::from(self.adjacent);
        let base = self.x_form.suffixed(NORM_NAMES[idx]);
        if self.x_form.name() == self.out_form.name() {
            base
        } else {
            self.out_form.suffixed(base)
        }
    }

    fn source(&self) -> Source {
        PORT.source(self.tune, self.entry())
    }

    fn shape(&self) -> Option<Shape> {
        let (across, _, _, threads) = self.grid();
        Some(Shape::Grid {
            across,
            down: self.positions,
            threads,
        })
    }

    fn launches(&self, step: &Step) -> Vec<Launch> {
        let (across, hpg, _, threads) = self.grid();
        let shape = Shape::Grid {
            across,
            down: self.positions,
            threads,
        };
        let x_buf = if self.inplace {
            step.out()
        } else {
            step.read(0)
        };
        let w_buf = if self.weighted {
            step.read(2)
        } else {
            x_buf.clone()
        };
        let args = vec![
            x_buf,
            step.read(1),
            w_buf,
            step.out(),
            Arg::count(self.positions),
            Arg::count(self.heads),
            Arg::count(self.width),
            Arg::count(self.turned),
            Arg::count(hpg),
            Arg::value(&self.flags()),
            Arg::value(&self.eps),
            Arg::value(&self.theta),
        ];
        vec![Launch { args, shape }]
    }

    fn sizes(&self) -> Vec<usize> {
        vec![self.positions, self.heads, self.width, self.turned]
    }

    fn work(&self, _: usize) -> f64 {
        (self.positions * self.heads * self.width) as f64
    }

    fn guess(&self) -> f64 {
        UNPROVEN
    }

    fn order(&self) -> Order {
        Order::PerConfig
    }

    fn overwrites(&self) -> bool {
        self.inplace
    }

    fn needs(&self) -> Needs {
        let (_, _, _, threads) = self.grid();
        PORT.module.needs(self.shared_bytes(), threads)
    }

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        match input {
            0 => form.name() == self.x_form.name(),
            1 => form.dtype() == DType::U32,
            2 if self.weighted => form.name() == self.w_form.name(),
            _ => false,
        }
    }

    fn emits(&self, form: &dyn Stored) -> bool {
        form.name() == self.out_form.name()
    }

    fn load(&self, _: usize) -> Option<Load> {
        let (across, hpg, warps, threads) = self.grid();
        let elems = self.positions * self.heads * self.width;
        let x_bytes = self.x_form.bytes(elems) as f64;
        let cached = self.width <= NORM_CACHE_WIDTH;
        let mut reads = vec![x_bytes; 2 - usize::from(cached)];
        reads.push((4 * self.positions) as f64);
        if self.weighted {
            reads.push(self.w_form.bytes(self.width) as f64);
        }
        let trips = hpg.div_ceil(warps) as f64;
        let vec_wide = !self.adjacent && matches!(self.width, 128 | 256 | 512);
        let chunks = if vec_wide {
            (self.width / 128) as f64
        } else {
            (self.width / 2).div_ceil(LANES) as f64
        };
        let shared_trig = vec_wide && warps > 1 && self.x_form.name() == self.out_form.name();
        let trig_div = if shared_trig { hpg as f64 } else { trips };
        let trig_per_head = (4.0 * (self.turned as f64 / 64.0).max(0.5)) / trig_div;
        let trip = Ops {
            float: 20.0 * chunks,
            special: 1.0 + trig_per_head,
            loads: if cached { chunks } else { 2.0 * chunks },
            stores: chunks,
            fresh: 1.0,
            width: self.x_form.bytes(if vec_wide { 4 } else { 2 }) as f64,
            held: if vec_wide { 28.0 } else { 40.0 },
            ..Ops::default()
        };
        Some(Load {
            threads: across * self.positions * threads,
            group: threads,
            trips,
            trip,
            reads,
            written: self.out_form.bytes(elems) as f64,
            flight: self.x_form.bytes(4) as f64,
            ..Load::default()
        })
    }

    fn load_key(&self) -> Option<u64> {
        Some(load_key((
            self.positions,
            self.heads,
            self.width,
            self.turned,
            self.max_warps,
            self.target_groups,
            self.adjacent,
            self.weighted,
            self.x_form.name(),
            self.w_form.name(),
            self.out_form.name(),
        )))
    }
}

fn check_norm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let sites::Stage {
        stage: Stage::Rope {
            theta,
            pairs,
            turned,
        },
        x,
        operand: Some((pos, positions)),
        len,
        width,
    } = tree.site(at)?
    else {
        return None;
    };
    if positions == 0 || width == 0 || !width.is_multiple_of(2) {
        return None;
    }
    let (src, weight, eps) = fused_norm(tree, x, width)?;
    let heads = len / (positions * width);
    if heads == 0 {
        return None;
    }
    let x_form = plain(tree.node(src).form);
    let w_form = weight.map_or(F32_FORM, |w| plain(tree.node(w).form));
    let out_form = writable(tree.node(at).form);
    for (role, form) in [("input", x_form), ("weight", w_form), ("output", out_form)] {
        if metal_code(form, false).is_none() {
            return Some(Err(format!("unsupported {role} form {}", form.name())));
        }
    }
    let target = plan_target(tree, positions);
    let knobs = NormTune::at(&tree.knobs, target);
    let mut reads = vec![Read::Node(src), Read::Node(pos)];
    if let Some(w) = weight {
        reads.push(Read::Node(w));
    }
    let kernel = NormRopeMetal {
        tune: PORT.tune(&tree.knobs, &target),
        max_warps: knobs.warps(),
        target_groups: knobs.target_groups(),
        positions,
        heads,
        width,
        turned: turned.map_or(width / 2, |t| (t as usize).min(width / 2)),
        eps,
        theta,
        adjacent: pairs == Pairs::Adjacent,
        weighted: weight.is_some(),
        inplace: width <= NORM_CACHE_WIDTH && norm_inplace(tree, src, x_form, out_form),
        x_form,
        w_form,
        out_form,
    };
    Some(Ok(vec![Draft::new(kernel, reads, len)]))
}

fn propose_norm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    check_norm(tree, at)?.ok()
}

fn why_norm(tree: &Tree, at: T) -> Option<String> {
    check_norm(tree, at)?.err()
}

tessera_lower::rule!(
    "norm_rope_metal",
    propose_norm,
    why = why_norm,
    lacks = Backend::Metal.others()
);
