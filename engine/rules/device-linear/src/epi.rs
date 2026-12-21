//! Trip costs, r64 split picks and GEMV helpers.

use tessera_linear::io::pick_divisor;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Launch, Load, Ops, Shape, Step};

/// One thread's trip. Bf16 widens with one integer op.
pub(crate) fn trip(float: usize, int: usize, loads: usize, bytes: usize) -> Ops {
    Ops {
        float: float as f64,
        int: int as f64,
        loads: loads as f64,
        width: bytes as f64 / loads as f64,
        fresh: 1.0,
        ..Ops::default()
    }
}

pub(crate) use tessera_device::epilogue::{has_bias2, has_other, rocm_o_bf16};
pub(crate) use tessera_device::io_defs;

/// Split-K pick: split toward `target` groups below `stop`.
#[derive(Clone, Copy)]
pub(crate) struct SplitK {
    stop: usize,
    mid: usize,
    /// Most splits at or above `mid` groups, then below.
    caps: [usize; 2],
    target: usize,
    half: bool,
}

impl SplitK {
    pub(crate) const fn new(stop: usize, mid: usize, caps: [usize; 2], target: usize) -> Self {
        Self {
            stop,
            mid,
            caps,
            target,
            half: false,
        }
    }

    /// Caps splits at half the chunks.
    pub(crate) const fn halved(self, half: bool) -> Self {
        Self { half, ..self }
    }

    pub(crate) fn ks(self, chunks: usize, base: usize) -> usize {
        if chunks < 2 || base >= self.stop {
            return 1;
        }
        let room = if self.half { chunks / 2 } else { chunks };
        let cap = self.caps[usize::from(base < self.mid)].min(room);
        pick_divisor(chunks, self.target.div_ceil(base).clamp(1, cap), cap)
    }
}

pub(crate) fn r64_ks(m: usize, n: usize, chunks: usize, cap: usize) -> usize {
    let base = n.div_ceil(64) * m.div_ceil(64);
    let hi = if base <= 2 { cap } else { 8 };
    SplitK::new(96, 32, [4, hi], 96)
        .halved(true)
        .ks(chunks, base)
}

pub fn gemv_load_for(
    form: &dyn Stored,
    [n, k]: [usize; 2],
    [groups, group]: [usize; 2],
    trips: f64,
    trip: Ops,
    [x_elem, y_elem]: [usize; 2],
) -> Option<Load> {
    Some(Load {
        threads: groups * group,
        group,
        trips,
        trip,
        reads: vec![form.bytes(n * k) as f64, (x_elem * k) as f64],
        written: (y_elem * n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

/// One launch of `args` over `shape`.
pub(crate) fn one_launch(args: Vec<Arg>, shape: Shape) -> Vec<Launch> {
    vec![Launch { args, shape }]
}

pub fn gemv_launch(
    shape: Shape,
    n: usize,
    k: usize,
    act: Option<(u32, f32, f32)>,
    step: &Step,
) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(n),
        Arg::count(k),
    ];
    if let Some((mode, a, b)) = act {
        args.extend([Arg::value(&mode), Arg::value(&a), Arg::value(&b)]);
    }
    one_launch(args, shape)
}
