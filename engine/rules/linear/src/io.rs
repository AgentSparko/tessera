//! Input forms, epilogue reads and needs for device matmuls.

use tessera_device::epilogue::{bias_bf16, has_bias2, has_other, per_col, per_out, per_row_bias2};
pub use tessera_device::mx8_code;
use tessera_device::{Backend, needs};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Load, Needs, Step, load_key};

pub const BLOCK: usize = 128;
pub const THREADS: usize = 256;

/// Shared activation quantization site for MXFP8 prep kernels.
#[derive(Clone, Copy, Debug)]
pub struct PrepSpec {
    pub m: usize,
    pub k: usize,
    pub x_bf16: bool,
    pub evict: Option<u32>,
    pub min_blocks: Option<u32>,
}

impl PrepSpec {
    pub fn load(&self, groups: usize, written: f64) -> Option<Load> {
        let x_elem = if self.x_bf16 { 2 } else { 4 };
        let mut load = Load {
            threads: groups * THREADS,
            group: THREADS,
            trips: 1.0,
            reads: vec![(x_elem * self.m * self.k) as f64],
            written,
            flight: 512.0,
            ..Load::default()
        };
        load.trip.fresh = 1.0;
        Some(load)
    }

    pub fn load_key(&self) -> u64 {
        load_key((self.m, self.k, self.x_bf16, self.evict, self.min_blocks))
    }
}

/// ROCm source of a shared kernel. Prints as a flag.
#[derive(Clone, Copy)]
pub struct RocmSource(pub Option<&'static str>);

impl RocmSource {
    pub fn is_some(self) -> bool {
        self.0.is_some()
    }
}

impl std::fmt::Debug for RocmSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.is_some().fmt(f)
    }
}

pub fn cuda_needs(group_bytes: usize) -> Needs {
    needs(Backend::Cuda, group_bytes, THREADS)
}

pub fn rocm_needs(group_bytes: usize, group_threads: usize, tile: bool) -> Needs {
    Needs {
        tile,
        ..needs(Backend::Rocm, group_bytes, group_threads)
    }
}

/// An 8-bit MX weight form: `mxfp8` or `mxint8`.
pub fn mx8_weight(form: &dyn Stored) -> bool {
    matches!(form.name(), "mxfp8" | "mxint8")
}

pub fn x_accepts(x_bf16: bool, form: &dyn Stored) -> bool {
    form.name() == if x_bf16 { "bf16" } else { "f32" }
}

/// Checks whether `form` matches f32, bf16, or f16 IO.
pub fn f16_io_accepts(bf16: bool, f16: bool, form: &dyn Stored) -> bool {
    let want = if f16 {
        "f16"
    } else if bf16 {
        "bf16"
    } else {
        "f32"
    };
    form.name() == want
}

fn weight_io_accepts(
    input: usize,
    x_bf16: bool,
    o_bf16: bool,
    expected: &dyn Stored,
    form: &dyn Stored,
) -> bool {
    match input {
        0 => x_accepts(x_bf16, form),
        1 => form.name() == expected.name(),
        2 => x_accepts(o_bf16, form),
        _ => form.name() == "f32",
    }
}

pub fn weight_x_accepts(
    input: usize,
    x_bf16: bool,
    expected: &dyn Stored,
    form: &dyn Stored,
) -> bool {
    weight_io_accepts(input, x_bf16, false, expected, form)
}

pub fn pick_divisor(chunks: usize, want: usize, cap: usize) -> usize {
    for d in want..=cap {
        if chunks.is_multiple_of(d) {
            return d;
        }
    }
    for d in (1..want).rev() {
        if chunks.is_multiple_of(d) {
            return d;
        }
    }
    1
}

pub fn epi_args(
    step: &Step,
    other_at: usize,
    mode: u32,
    active: bool,
    rot_out: bool,
) -> (Arg, Arg) {
    let has_o = active && has_other(mode);
    let other = if has_o {
        step.read(other_at)
    } else {
        step.read(0)
    };
    let bias = if active && (has_bias2(mode) || rot_out) {
        step.read(other_at + usize::from(has_o))
    } else {
        step.read(0)
    };
    (other, bias)
}

pub fn epi_accepts(
    mode: u32,
    input: usize,
    other_at: usize,
    o_bf16: bool,
    form: &dyn Stored,
) -> bool {
    epi_f16_accepts(mode, input, other_at, [o_bf16, false], form)
}

/// Epilogue input form check with optional f16 operand support.
pub fn epi_f16_accepts(
    mode: u32,
    input: usize,
    other_at: usize,
    [o_bf16, o_f16]: [bool; 2],
    form: &dyn Stored,
) -> bool {
    if has_other(mode) && input == other_at {
        return f16_io_accepts(o_bf16, o_f16, form);
    }
    if has_bias2(mode) && input == other_at + 1 {
        return x_accepts(bias_bf16(mode), form);
    }
    form.name() == "f32"
}

pub fn push_epi_reads(reads: &mut Vec<f64>, mode: u32, o_bf16: bool, m: usize, n: usize) {
    push_epi_reads_sized(reads, mode, if o_bf16 { 2.0 } else { 4.0 }, m, n);
}

/// Operand reads for `mode`, at `o_elem` bytes per operand element.
pub fn push_epi_reads_sized(reads: &mut Vec<f64>, mode: u32, o_elem: f64, m: usize, n: usize) {
    if per_out(mode) {
        reads.push(o_elem * (m * n) as f64);
    }
    if per_col(mode) {
        reads.push(o_elem * n as f64);
    }
    if has_bias2(mode) {
        let b_elem = if bias_bf16(mode) { 2 } else { 4 };
        let b_len = if per_row_bias2(mode) { m } else { n };
        reads.push((b_elem * b_len) as f64);
    }
}
