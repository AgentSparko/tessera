//! Shared DFlash bridge pattern matching and launch math.

mod matcher;

pub use self::matcher::{match_bridge, match_join1};
use tessera_graph::{Op, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Extent, Launch, Load, Shape, Step, T, Term, Tree, load_key};

const LANES: usize = 32;
const TC_SMEM: usize = 24_576;
const W_INT4_BIT: u8 = 3;
const W_FP8_BIT: u8 = 4;

/// Metal entry-point names for the 9 fused DFlash bridge kernels.
pub const METAL_ENTRIES: [&str; 9] = [
    "mdb_codes",
    "mdb_rms",
    "mdb_gate",
    "mdb_rgate",
    "mdb_out",
    "mdb_gpred",
    "mdb_rnorm",
    "mdb_dot",
    "mdb_gdot",
];

/// Fused DFlash bridge kernel variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Codes,
    Rms,
    Gate,
    RefineGate,
    Out,
    GatherPred,
    RefineNorm,
    Dot,
    GatherDot,
}

impl Kind {
    pub fn smem_bytes(self, warps: usize) -> usize {
        match self {
            Self::Codes | Self::Rms | Self::RefineNorm => warps * 4,
            _ => 0,
        }
    }
}

pub fn max_width(threads: usize) -> usize {
    (u32::MAX as usize) - threads * 4
}

pub fn max_grid_x(threads: usize) -> usize {
    (u32::MAX as usize) / threads
}

pub fn is_w_int4(flags: u8) -> bool {
    flag_bf16(flags, W_INT4_BIT)
}

fn is_w_fp8(flags: u8) -> bool {
    flag_bf16(flags, W_FP8_BIT)
}

/// Validates loop-wrap and launch-grid bounds for bridge kernels.
pub fn check_bridge_bounds(grid_x: usize, width: usize, threads: usize, counts: &[usize]) -> bool {
    threads > 0
        && threads <= 1024
        && threads.is_multiple_of(32)
        && width > 0
        && width <= max_width(threads)
        && width.is_multiple_of(4)
        && (1..=max_grid_x(threads)).contains(&grid_x)
        && grid_x
            .checked_mul(threads)
            .and_then(|t| u32::try_from(t).ok())
            .is_some()
        && counts.iter().all(|&v| u32::try_from(v).is_ok())
}

pub fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

pub fn flag_bf16(flags: u8, bit: u8) -> bool {
    (flags & (1 << bit)) != 0
}

pub fn flag_bytes(flags: u8, bit: u8, elems: usize) -> f64 {
    (if flag_bf16(flags, bit) { 2 } else { 4 } * elems) as f64
}

pub fn pack_flags(bits: &[bool]) -> u8 {
    bits.iter()
        .enumerate()
        .fold(0u8, |acc, (i, &b)| acc | (u8::from(b) << i))
}

pub fn all_fixed(tree: &Tree, t: T) -> bool {
    tree.node(t)
        .extents
        .iter()
        .all(|e| matches!(e, Extent::Fixed(_)))
}

pub fn peel_reshapes(tree: &Tree, mut t: T) -> T {
    let want = tree.node(t).form.name();
    while !tree.root(t)
        && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_))))
        && tree.node(tree.node(t).args[0]).form.name() == want
    {
        t = tree.node(t).args[0];
    }
    t
}

/// Graph match output for a DFlash bridge operation.
pub struct Matched {
    pub kind: Kind,
    pub reads: Vec<T>,
    pub out_len: usize,
    pub dims: [usize; 5],
    pub vocab: usize,
    pub first: usize,
    pub f: [f32; 2],
    pub flags: u8,
    pub width: usize,
    pub rows_hint: usize,
    pub aux_bound: usize,
}

impl Matched {
    pub(super) fn new(
        kind: Kind,
        reads: Vec<T>,
        out_len: usize,
        dims: [usize; 5],
        flags: u8,
        width: usize,
        rows_hint: usize,
    ) -> Self {
        Self {
            kind,
            reads,
            out_len,
            dims,
            vocab: 0,
            first: 0,
            f: [0.0, 0.0],
            flags,
            width,
            rows_hint,
            aux_bound: 0,
        }
    }

    pub(super) fn with_table(mut self, vocab: usize, first: usize) -> Self {
        (self.vocab, self.first) = (vocab, first);
        self
    }

    pub(super) fn with_floats(mut self, f0: f32, f1: f32) -> Self {
        self.f = [f0, f1];
        self
    }

    pub(super) fn with_aux(mut self, aux_bound: usize) -> Self {
        self.aux_bound = aux_bound;
        self
    }
}

/// Backend-neutral parameters for a fused DFlash bridge step.
#[derive(Clone, Copy, Debug)]
pub struct BridgeCore {
    pub kind: Kind,
    pub dims: [usize; 5],
    pub vocab: usize,
    pub first: usize,
    pub f: [f32; 2],
    pub flags: u8,
    pub tc: bool,
}

impl BridgeCore {
    pub fn from_matched(m: &Matched, tc: bool) -> Self {
        Self {
            kind: m.kind,
            dims: m.dims,
            vocab: m.vocab,
            first: m.first,
            f: m.f,
            flags: m.flags,
            tc,
        }
    }

    pub fn work_elems(&self) -> usize {
        let [d0, d1, d2, d3, _] = self.dims;
        match self.kind {
            Kind::Codes | Kind::Out => d0 * d1 * d2,
            Kind::Rms => d0 * d1,
            Kind::Gate => d0 * (d1 - 1) * d2,
            Kind::RefineGate | Kind::GatherPred | Kind::RefineNorm => d0 * (d1 - 1) * d2 * d3,
            Kind::Dot | Kind::GatherDot => d0 * d1 * d2 * d3,
        }
    }

    pub fn warps(&self, warps: usize, rn_warps: Option<usize>) -> usize {
        if self.tc {
            4
        } else if self.kind == Kind::RefineNorm {
            rn_warps.filter(|&w| w > 0).unwrap_or(warps)
        } else {
            warps
        }
    }

    pub fn threads(&self, warps: usize, rn_warps: Option<usize>) -> usize {
        self.warps(warps, rn_warps) * LANES
    }

    pub fn smem_bytes(&self, warps: usize, rn_warps: Option<usize>) -> usize {
        if self.tc {
            TC_SMEM
        } else {
            self.kind.smem_bytes(self.warps(warps, rn_warps))
        }
    }

    pub fn grid_x(&self, warps: usize, rn_warps: Option<usize>) -> usize {
        let [d0, d1, d2, d3, _] = self.dims;
        let w = self.warps(warps, rn_warps);
        let threads = w * LANES;
        match self.kind {
            Kind::Codes => d0 * d1,
            Kind::Rms => d0,
            Kind::Gate => (d0 * (d1 - 1) * (d2 / 4)).div_ceil(threads),
            Kind::RefineGate | Kind::GatherPred => {
                (d0 * (d1 - 1) * d2 * (d3 / 4)).div_ceil(threads)
            }
            Kind::Out => (d0 * d1 * (d2 / 4)).div_ceil(threads),
            Kind::RefineNorm => d0 * (d1 - 1) * d2,
            Kind::Dot | Kind::GatherDot if self.tc => d0 * d1.div_ceil(16) * d2.div_ceil(8),
            Kind::Dot | Kind::GatherDot => (d0 * d1 * d2).div_ceil(w),
        }
    }

    pub fn check_bounds(&self, m: &Matched, warps: usize, rn_warps: Option<usize>) -> bool {
        let [d0, d1, d2, d3, d4] = self.dims;
        let c = [
            d0,
            d1,
            d2,
            d3,
            d4,
            self.vocab,
            self.first,
            m.out_len,
            m.rows_hint,
            m.aux_bound,
        ];
        check_bridge_bounds(
            self.grid_x(warps, rn_warps),
            m.width,
            self.threads(warps, rn_warps),
            &c,
        )
    }

    pub fn accepts(&self, i: usize, f: &dyn Stored, is_metal: bool) -> bool {
        match (self.kind, i) {
            (Kind::GatherDot, 1) if is_w_int4(self.flags) => f.name() == "int4_g32",
            (Kind::GatherDot, 1) if is_metal && is_w_fp8(self.flags) => f.name() == "fp8_g128",
            (Kind::Codes | Kind::Rms | Kind::Dot | Kind::GatherDot, 0..=1) => {
                form_bf16(f) == Some(flag_bf16(self.flags, i as u8))
            }
            (Kind::Codes | Kind::GatherDot, 2) | (Kind::GatherPred, 1..=2) => f.name() == "u32",
            (Kind::Gate | Kind::RefineGate | Kind::RefineNorm, 0..=3) | (Kind::Out, 0..=2) => {
                form_bf16(f) == Some(flag_bf16(self.flags, i as u8))
            }
            (Kind::GatherPred, 0) => form_bf16(f) == Some(flag_bf16(self.flags, 0)),
            _ => false,
        }
    }

    pub fn emits(&self, f: &dyn Stored) -> bool {
        let bit = match self.kind {
            Kind::Codes | Kind::Rms | Kind::Dot | Kind::GatherDot => 2,
            Kind::Gate | Kind::RefineGate | Kind::RefineNorm => 4,
            Kind::Out => 3,
            Kind::GatherPred => 1,
        };
        form_bf16(f) == Some(flag_bf16(self.flags, bit))
    }

    pub fn launches(&self, step: &Step, warps: usize, rn_warps: Option<usize>) -> Vec<Launch> {
        let n_in = match self.kind {
            Kind::Rms | Kind::Dot => 2,
            Kind::Codes | Kind::Out | Kind::GatherPred | Kind::GatherDot => 3,
            Kind::Gate | Kind::RefineGate | Kind::RefineNorm => 4,
        };
        let n_dims = match self.kind {
            Kind::Rms => 2,
            Kind::Codes | Kind::Gate | Kind::Out => 3,
            Kind::RefineGate | Kind::GatherPred | Kind::RefineNorm => 4,
            Kind::Dot | Kind::GatherDot => 5,
        };
        let mut args: Vec<Arg> = (0..n_in).map(|i| step.read(i)).collect();
        args.push(step.out());
        args.extend(self.dims[..n_dims].iter().map(|&d| Arg::count(d)));
        if matches!(self.kind, Kind::Codes | Kind::GatherPred | Kind::GatherDot) {
            args.extend([Arg::count(self.vocab), Arg::count(self.first)]);
        }
        match self.kind {
            Kind::Codes => args.extend([Arg::value(&self.f[0]), Arg::value(&self.f[1])]),
            Kind::GatherPred | Kind::RefineNorm => args.push(Arg::value(&self.f[0])),
            _ => {}
        }
        args.push(Arg::count(usize::from(self.flags)));
        vec![Launch {
            args,
            shape: Shape::grid(
                (self.grid_x(warps, rn_warps), 1),
                self.threads(warps, rn_warps),
            ),
        }]
    }

    pub fn load(&self, warps: usize, rn_warps: Option<usize>) -> Option<Load> {
        let [d0, d1, d2, d3, d4] = self.dims;
        let threads = self.threads(warps, rn_warps);
        let b = |bit, n| flag_bytes(self.flags, bit, n);
        let step = |w: usize| w.div_ceil(threads * 4) as f64;
        let (reads, written, trips) = match self.kind {
            Kind::Codes => {
                let e = d0 * d1 * d2;
                (
                    vec![b(0, e), b(1, d0 * d2), (d0 * 4) as f64],
                    b(2, e),
                    step(d2),
                )
            }
            Kind::Rms => (vec![b(0, d0 * d1), b(1, d0 * d1)], b(2, d0), step(d1)),
            Kind::Gate => {
                let e = d0 * (d1 - 1) * d2;
                (vec![b(0, e), b(1, e), b(2, d2), b(3, e)], b(4, e), 1.0)
            }
            Kind::RefineGate => {
                let (e, r) = (d0 * (d1 - 1) * d2 * d3, d0 * (d1 - 1) * d3);
                (vec![b(0, r), b(1, e), b(2, d3), b(3, e)], b(4, e), 1.0)
            }
            Kind::Out => {
                let (e, tail) = (d0 * d1 * d2, d0 * (d1 - 1) * d2);
                (vec![b(0, e), b(1, d0 * (d1 - 1)), b(2, tail)], b(3, e), 1.0)
            }
            Kind::GatherPred => {
                let (e, pn) = (d0 * (d1 - 1) * d2 * d3, d0 * (d1 - 1) * d2);
                (
                    vec![b(0, e), (d0 * 4) as f64, (pn * 4) as f64],
                    b(1, e),
                    1.0,
                )
            }
            Kind::RefineNorm => {
                let (e, r, p) = (d0 * (d1 - 1) * d2 * d3, d0 * (d1 - 1) * d3, d0 * (d1 - 1));
                (
                    vec![b(0, r), b(1, p), b(2, e), b(3, d3)],
                    b(4, e),
                    2.0 * step(d3),
                )
            }
            Kind::Dot | Kind::GatherDot => {
                let w_bytes = if self.kind == Kind::GatherDot && is_w_int4(self.flags) {
                    (d0 * d2 * (d3 / 32) * 18) as f64
                } else if self.kind == Kind::GatherDot && is_w_fp8(self.flags) {
                    (d0 * d2 * (d3 / 128) * 132) as f64
                } else {
                    b(1, d0 * d2 * d3)
                };
                let mut r = vec![b(0, (d0 * d1) / d4.max(1) * d3), w_bytes];
                if self.kind == Kind::GatherDot {
                    r.push((d0 * d2 * 4) as f64);
                }
                (r, b(2, d0 * d1 * d2), d3.div_ceil(128) as f64)
            }
        };
        Some(Load {
            threads: self.grid_x(warps, rn_warps) * threads,
            group: threads,
            group_bytes: self.smem_bytes(warps, rn_warps) as f64,
            trips,
            reads,
            written,
            flight: threads as f64,
            ..Load::default()
        })
    }

    pub fn load_key(&self, is_metal: bool, warps: usize, rn_warps: Option<usize>) -> u64 {
        load_key((
            self.kind,
            self.dims,
            self.vocab,
            self.first,
            self.f[0].to_bits(),
            self.f[1].to_bits(),
            self.flags,
            self.tc,
            is_metal,
            warps,
            rn_warps,
        ))
    }
}

/// Matches a DFlash bridge pattern for Metal lowering.
pub fn match_metal(tree: &Tree, at: T) -> Option<(BridgeCore, Matched)> {
    let m = match_bridge(tree, at, true)?;
    Some((BridgeCore::from_matched(&m, false), m))
}
