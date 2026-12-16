//! RDNA 3/3.5/4 ROCm double-buffered WMMA near convolution rule.

use tessera_device::epilogue::{
    self, EPI_ADD, EPI_BIAS, EPI_BIAS_ADD, EPI_BIAS_BF16, EPI_BIAS_SILU, EPI_GELU, EPI_GELU_TANH,
    EPI_MUL, EPI_SIGMOID, EPI_SILU, has_bias2, has_other,
};
use tessera_device::{Backend, needs};
use tessera_graph::{Act, Op, Order, Stage};
fn fmt_code(form: &dyn Stored) -> Option<u32> {
    match form.name() {
        "f32" => Some(0),
        "bf16" => Some(1),
        "f16" => Some(2),
        _ => None,
    }
}
use tessera_lower::form::{BF16_FORM, F16_FORM, Load as Stored, writable};
use tessera_lower::{Arg, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree};

const NEAR_T128: usize = 128;
const NEAR_T256: usize = 256;

fn fmt_name(code: u32) -> &'static str {
    match code {
        1 => "bf16",
        2 => "f16",
        _ => "f32",
    }
}

fn bias_fmt(mode: u32) -> u32 {
    let hi = (mode >> 14) & 3;
    if hi != 0 {
        hi
    } else if (mode & EPI_BIAS_BF16) != 0 {
        1
    } else {
        0
    }
}

mod base {
    use super::{RocmMmNear, match_near_site};
    use tessera_graph::DimName;
    use tessera_lower::module::Target;
    use tessera_lower::{Draft, T, Tree};

    tessera_kernel_registry::kernel_base! {
        kernel "near";
        abstract {}
        concrete {
            t128: ROCM_NEAR_T128 = 128;
            t256: ROCM_NEAR_T256 = 256;
            waves: ROCM_NEAR_WAVES = 0, knob 1..=16, unset;
        }
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        let (hit, mode, other, bias2) = match_near_site(tree, at)?;
        let target = Target {
            rows: tree.size(DimName::Rows).unwrap_or(hit.dims[0] as u64),
            chip: &tree.chip,
        };
        let (pre, pre_pixels) = hit.pre.map_or((None, 0), |(p, pp)| (Some(p), pp));
        let mm = RocmMmNear {
            dims: hit.dims,
            pre_pixels,
            mode,
            w_f16: hit.w_form.name() == "f16",
            tune: port.tune(&tree.knobs, &target),
        };
        let ins = hit.reads.into_iter().chain(pre).chain(other).chain(bias2);
        Some(Ok(vec![Draft::new(mm, ins, hit.dims[0] * hit.dims[1])]))
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["t128", "t256"]
    }
}

tessera_lower::kernel_module! {
    file = "near.cu",
    base = base,
    rule = "rocm_mm_near",
}

/// RDNA 3/3.5/4 BK=32 WMMA near convolution with optional prefix concat.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.w_f16 { "rocm_mm_f16_near" } else { "rocm_mm_bf16_near" },
    sizes = [self.dims[0], self.dims[1], self.dims[2]],
    work = self.dims[0] * self.dims[1] * self.dims[2],
    accepts = near_accepts,
    emits = form.name() == fmt_name((self.mode >> 10) & 3),
    needs = Needs {
        tile: true,
        ..needs(Backend::Rocm, self.smem(), self.threads())
    },
    order = Order::PerConfig,
    source = near_source(self),
    launches = near_launches,
    shape = Shape::grid(self.grid(), self.threads()),
    load = near_load,
    load_key = tessera_lower::load_key((
        self.dims, self.pre_pixels, self.mode, self.w_f16, self.tune,
    )),
    unproven,
)]
struct RocmMmNear {
    dims: [usize; 7],
    pre_pixels: usize,
    mode: u32,
    w_f16: bool,
    tune: base::Tune,
}

impl RocmMmNear {
    fn tile(&self) -> (usize, usize) {
        let [m, n, k, ..] = self.dims;
        if m <= 16 || (n <= 64 && k >= 512 && m.div_ceil(64) * n.div_ceil(64) < 16) {
            (16, 64)
        } else if m <= 32 {
            (32, 64)
        } else if m >= 1024 && n >= 1024 && k >= 1024 {
            (128, 128)
        } else if m > 64 && n >= 96 && m.div_ceil(64) * n.div_ceil(128) >= 24 {
            (64, 128)
        } else {
            (64, 64)
        }
    }

    fn entry(&self) -> &'static str {
        match (self.w_f16, self.tile()) {
            (true, (16, _)) => "rocm_near_f16_r16",
            (true, (32, _)) => "rocm_near_f16_r32",
            (true, (64, 64)) => "rocm_near_f16_r64",
            (true, (64, _)) => "rocm_near_f16_r64x128",
            (true, _) => "rocm_near_f16_r128",
            (false, (16, _)) => "rocm_near_bf16_r16",
            (false, (32, _)) => "rocm_near_bf16_r32",
            (false, (64, 64)) => "rocm_near_bf16_r64",
            (false, (64, _)) => "rocm_near_bf16_r64x128",
            (false, _) => "rocm_near_bf16_r128",
        }
    }

    fn smem(&self) -> usize {
        let (bm, bn) = self.tile();
        2 * (bm + bn) * 32 * 2
    }

    fn threads(&self) -> usize {
        if self.tile().1 == 128 {
            NEAR_T256
        } else {
            NEAR_T128
        }
    }

    fn grid(&self) -> (usize, usize) {
        let (bm, bn) = self.tile();
        (self.dims[1].div_ceil(bn), self.dims[0].div_ceil(bm))
    }
}

fn near_accepts(k: &RocmMmNear, input: usize, form: &dyn Stored) -> bool {
    let w_want = if k.w_f16 {
        F16_FORM.name()
    } else {
        BF16_FORM.name()
    };
    let epi_base = 3 + usize::from(k.pre_pixels > 0);
    let x_want = fmt_name((k.mode >> 8) & 3);
    let o_want = fmt_name((k.mode >> 12) & 3);
    let b_want = fmt_name(bias_fmt(k.mode));
    match input {
        0 => form.name() == x_want,
        1 => form.name() == w_want,
        2 => !form.narrow(),
        3 if k.pre_pixels > 0 => form.name() == x_want,
        i if i == epi_base && has_other(k.mode) => {
            if epilogue::per_col(k.mode) {
                form.name() == b_want
            } else {
                form.name() == o_want
            }
        }
        i if i == epi_base + 1 && has_bias2(k.mode) => form.name() == b_want,
        _ => false,
    }
}

fn near_source(k: &RocmMmNear) -> Source {
    PORT.source(k.tune, k.entry())
}

fn near_launches(k: &RocmMmNear, step: &Step) -> Vec<Launch> {
    let epi_base = 3 + usize::from(k.pre_pixels > 0);
    let pick = |ok, idx| step.read(if ok { idx } else { 0 });
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        pick(k.pre_pixels > 0, 3),
        pick(has_other(k.mode), epi_base),
        pick(has_bias2(k.mode), epi_base + 1),
        step.out(),
    ];
    args.extend(k.dims.map(Arg::count));
    args.push(Arg::count(k.pre_pixels));
    args.push(Arg::value(&k.mode));
    vec![Launch {
        args,
        shape: Shape::grid(k.grid(), k.threads()),
    }]
}

fn near_load(k: &RocmMmNear, _: usize) -> Option<Load> {
    let [m, n, kk, pixels, in_pixels, cin, taps] = k.dims;
    let ((across, down), threads) = (k.grid(), k.threads());
    let x_b = if ((k.mode >> 8) & 3) == 0 { 4 } else { 2 };
    let y_b = if ((k.mode >> 10) & 3) == 0 { 4 } else { 2 };
    let o_b = if ((k.mode >> 12) & 3) == 0 { 4 } else { 2 };
    let bw = if bias_fmt(k.mode) == 0 { 4 } else { 2 };
    let mut reads = vec![
        (2 * n * kk) as f64,
        (x_b * (m / pixels) * (in_pixels - k.pre_pixels) * cin) as f64,
        (4 * pixels * taps) as f64,
    ];
    if k.pre_pixels > 0 {
        reads.push((x_b * (m / pixels) * k.pre_pixels * cin) as f64);
    }
    if epilogue::per_out(k.mode) {
        reads.push((o_b * m * n) as f64);
    } else if epilogue::per_col(k.mode) {
        reads.push((bw * n) as f64);
    }
    if has_bias2(k.mode) {
        reads.push((bw * n) as f64);
    }
    let mut load = Load {
        threads: across * down * threads,
        group: threads,
        trips: kk.div_ceil(32) as f64,
        reads,
        written: (y_b * m * n) as f64,
        flight: 1024.0,
        group_bytes: k.smem() as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

use tessera_kernels::neighbours::{NearMm, match_near_add, match_near_mm};

fn rocm_w_ok(hit: &NearMm) -> bool {
    matches!(hit.w_form.name(), "f16" | "bf16")
}

fn match_matmul(tree: &Tree, mat: T) -> Option<NearMm> {
    match_near_mm(tree, mat, fmt_code).filter(rocm_w_ok)
}

fn match_bias_add(tree: &Tree, at: T) -> Option<(NearMm, u32, T)> {
    let (hit, rhs, is_bias, rf) = match_near_add(tree, at, fmt_code, rocm_w_ok)?;
    let mode = if is_bias {
        let bf = match rf {
            1 => EPI_BIAS_BF16,
            2 => 2u32 << 14,
            _ => 0,
        };
        EPI_BIAS | bf
    } else {
        EPI_ADD | (rf << 12)
    };
    Some((hit, mode, rhs))
}

type MatchedSite = (NearMm, u32, Option<T>, Option<T>);

fn match_near_site(tree: &Tree, at: T) -> Option<MatchedSite> {
    let node = tree.node(at);
    let y_fmt = fmt_code(writable(node.form))?;
    let finish = |hit: NearMm, mode: u32, other, bias2| {
        let full = mode | (hit.x_fmt << 8) | (y_fmt << 10);
        Some((hit, full, other, bias2))
    };
    match node.term {
        Term::Op(Op::Matmul) => finish(match_matmul(tree, at)?, 0, None, None),
        Term::Stage(Stage::Add) => {
            if let Some((hit, mode, rhs)) = match_bias_add(tree, at) {
                return finish(hit, mode, Some(rhs), None);
            }
            let [a, b] = node.args[..] else {
                return None;
            };
            for (inner, resid) in [(a, b), (b, a)] {
                if inner == resid || tree.root(inner) {
                    continue;
                }
                let Some(of) = fmt_code(tree.node(resid).form) else {
                    continue;
                };
                let Some((hit, imode, bias)) = match_bias_add(tree, inner) else {
                    continue;
                };
                let [m, n, ..] = hit.dims;
                if epilogue::code(imode) == EPI_BIAS
                    && tree.elements(resid) == m * n
                    && tree.node(resid).shape == node.shape
                {
                    let bf = imode & (EPI_BIAS_BF16 | (3u32 << 14));
                    return finish(hit, EPI_BIAS_ADD | bf | (of << 12), Some(resid), Some(bias));
                }
            }
            None
        }
        Term::Stage(Stage::Mul) => {
            let [a, b] = node.args[..] else {
                return None;
            };
            for (mat, rhs) in [(a, b), (b, a)] {
                if mat == rhs || tree.root(mat) {
                    continue;
                }
                let Some(of) = fmt_code(tree.node(rhs).form) else {
                    continue;
                };
                let Some(hit) = match_matmul(tree, mat) else {
                    continue;
                };
                let [m, n, ..] = hit.dims;
                if tree.elements(rhs) == m * n && tree.node(rhs).shape == node.shape {
                    return finish(hit, EPI_MUL | (of << 12), Some(rhs), None);
                }
            }
            None
        }
        Term::Stage(Stage::Act(act)) => {
            let arg = *node.args.first()?;
            if tree.root(arg) {
                return None;
            }
            match act {
                Act::Silu => {
                    if let Some((hit, imode, bias)) = match_bias_add(tree, arg)
                        && epilogue::code(imode) == EPI_BIAS
                    {
                        let bf = imode & (EPI_BIAS_BF16 | (3u32 << 14));
                        return finish(hit, EPI_BIAS_SILU | bf, Some(bias), None);
                    }
                    finish(match_matmul(tree, arg)?, EPI_SILU, None, None)
                }
                Act::Sigmoid => finish(match_matmul(tree, arg)?, EPI_SIGMOID, None, None),
                Act::Gelu | Act::GeluTanh => {
                    let (hit, imode, bias) = match_bias_add(tree, arg)?;
                    if epilogue::code(imode) != EPI_BIAS {
                        return None;
                    }
                    let base = if act == Act::GeluTanh {
                        EPI_GELU_TANH
                    } else {
                        EPI_GELU
                    };
                    let bf = imode & (EPI_BIAS_BF16 | (3u32 << 14));
                    finish(hit, base | bf, Some(bias), None)
                }
                _ => None,
            }
        }
        _ => None,
    }
}
