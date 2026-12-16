//! Multi-output ROCm Q8_0 decode GEMV sharing one activation matrix.

use crate::bf16_multi::find_group_for;
use tessera_device::{Backend, cuda_prefixed, needs, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
    load_key,
};

const SRC: &str = include_str!("q8_multi.cu");
const MAX_OUTS: usize = 6;
const MAX_ROWS: usize = 4;
const SB_WORDS: usize = 276;

tessera_device::device_module!(rocm_text = Rocm("q8_multi.kernel", SRC, &[]));

tessera_lower::knob_table! {
    kernel "rocm_q8_multi" as Q8MultiTune;
    narrow_max_n = 512, knob 0..=1024;
    narrow_min_k = 2048, knob 256..=131072;
    lds_max_rows = 2, knob 1..=4;
    waves_per_eu, knob 1..=16, unset;
}

/// Fused sibling ROCm Q8_0 decode GEMVs sharing one input.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.narrow { "rocm_q8_multi_narrow" } else { "rocm_q8_multi" },
    sizes = [self.rows, self.total_n(), self.k],
    work = self.rows * self.total_n() * self.k,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = q8m_needs(self),
    accepts = q8m_accepts,
    emits = q8m_emits,
    emits_at = q8m_emits_at,
    source = q8m_source(self),
    launches = q8m_launches,
    shape = q8m_shape(self),
    load = q8m_load,
    load_key = load_key((
        (self.rows, self.count, self.ns, self.k, self.narrow),
        (self.modes, self.waves),
    )),
)]
struct Q8Multi {
    rows: usize,
    count: u8,
    ns: [usize; MAX_OUTS],
    modes: [u32; MAX_OUTS],
    a: [f32; MAX_OUTS],
    b: [f32; MAX_OUTS],
    k: usize,
    narrow: bool,
    waves: Option<usize>,
}

impl Q8Multi {
    fn total_n(self) -> usize {
        self.ns[..self.count as usize].iter().sum()
    }

    fn cols_per_wg(self) -> usize {
        if self.narrow {
            if self.rows == 1 { 1 } else { 4 }
        } else if self.rows == 1 {
            4
        } else {
            2
        }
    }
}

fn q8m_smem(k: &Q8Multi) -> usize {
    if k.narrow {
        let extra = if k.rows == 1 {
            16
        } else {
            k.rows * 8 * 33 * 16
        };
        4 * SB_WORDS * 4 + extra
    } else {
        2 * SB_WORDS * 4
    }
}

fn q8m_needs(k: &Q8Multi) -> Needs {
    let warps = if k.narrow { 4 } else { 2 };
    needs(Backend::Rocm, q8m_smem(k), warps * 32)
}

fn q8m_shape(k: &Q8Multi) -> Shape {
    let threads = if k.narrow { 128 } else { 64 };
    Shape::grid((k.total_n().div_ceil(k.cols_per_wg()), 1), threads)
}

fn q8m_source(k: &Q8Multi) -> Source {
    const WIDE: [&str; 4] = [
        "rocm_q8m_wide_m1",
        "rocm_q8m_wide_m2",
        "rocm_q8m_wide_m3",
        "rocm_q8m_wide_m4",
    ];
    const NARROW: [&str; 4] = [
        "rocm_q8m_narrow_m1",
        "rocm_q8m_narrow_m2",
        "rocm_q8m_narrow_m3",
        "rocm_q8m_narrow_m4",
    ];
    let entry = if k.narrow {
        NARROW[k.rows - 1]
    } else {
        WIDE[k.rows - 1]
    };
    let text = cuda_prefixed(rocm_text(), k.waves.map(|v| ("Q8M_WAVES", v)));
    Source::rocm(text, entry)
}

fn q8m_accepts(k: &Q8Multi, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == F32_FORM.name(),
        i if i <= k.count as usize => form.name() == "q8_0",
        _ => false,
    }
}

fn q8m_emits(_: &Q8Multi, form: &dyn Stored) -> bool {
    form.name() == F32_FORM.name()
}

fn q8m_emits_at(k: &Q8Multi, output: usize, form: &dyn Stored) -> bool {
    output < k.count as usize && form.name() == F32_FORM.name()
}

fn q8m_launches(k: &Q8Multi, step: &Step) -> Vec<Launch> {
    let count = k.count as usize;
    let mut args = vec![
        step.read(0),
        Arg::count(count),
        Arg::count(k.total_n()),
        Arg::count(k.k),
    ];
    for i in 0..MAX_OUTS {
        args.push(step.read(1 + i.min(count - 1)));
    }
    for i in 0..MAX_OUTS {
        args.push(step.out_at(i.min(count - 1)));
    }
    for n in k.ns {
        args.push(Arg::count(n));
    }
    for m in k.modes {
        args.push(Arg::value(&m));
    }
    for a in k.a {
        args.push(Arg::value(&a));
    }
    for b in k.b {
        args.push(Arg::value(&b));
    }
    vec![Launch {
        args,
        shape: q8m_shape(k),
    }]
}

pub(crate) fn q8_multi_load(
    rows: usize,
    total_n: usize,
    k: usize,
    threads: usize,
    group: usize,
    trips: f64,
    group_bytes: usize,
) -> Option<Load> {
    let reads = vec![(total_n * (k / 32) * 34) as f64, (4 * rows * k) as f64];
    Some(Load {
        threads,
        group,
        trips,
        reads,
        written: (4 * rows * total_n) as f64,
        flight: 1024.0,
        group_bytes: group_bytes as f64,
        trip: Ops {
            fresh: 1.0,
            ..Ops::default()
        },
    })
}

fn q8m_load(k: &Q8Multi, _: usize) -> Option<Load> {
    let total_n = k.total_n();
    let warps = if k.narrow { 4 } else { 2 };
    let step_k = if k.narrow && k.rows == 1 { 4096 } else { 1024 };
    let group = warps * 32;
    q8_multi_load(
        k.rows,
        total_n,
        k.k,
        total_n.div_ceil(k.cols_per_wg()) * group,
        group,
        (k.k as f64 / step_k as f64).max(1.0),
        q8m_smem(k),
    )
}

fn propose_q8_multi(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !tree.chip.starts_with("gfx11") && !tree.chip.starts_with("gfx12") {
        return None;
    }
    let group = find_group_for(tree, at, "q8_0", 32, MAX_ROWS, true)?;
    let total_n: usize = group.iter().map(|s| s.n).sum();
    let (rows, k) = (group[0].rows, group[0].k);
    let tune = Q8MultiTune::at(&tree.knobs, crate::plan_target(tree, rows));
    let lds_wide = rows >= 2 && rows <= tune.lds_max_rows();
    let narrow = (lds_wide || total_n <= tune.narrow_max_n()) && k >= tune.narrow_min_k();
    let (mut ns, mut modes, mut a, mut b) = (
        [0; MAX_OUTS],
        [0; MAX_OUTS],
        [1.0; MAX_OUTS],
        [1.0; MAX_OUTS],
    );
    let mut reads = Vec::with_capacity(1 + group.len());
    reads.push(Read::Node(group[0].x));
    for (idx, s) in group.iter().enumerate() {
        (ns[idx], modes[idx], a[idx], b[idx]) = (s.n, s.mode, s.a, s.b);
        reads.push(Read::Node(s.w));
    }
    let kernel = Q8Multi {
        rows,
        count: group.len() as u8,
        ns,
        modes,
        a,
        b,
        k,
        narrow,
        waves: tune.waves_per_eu(),
    };
    let mut draft = Draft::new(kernel, reads, rows * ns[0]);
    for s in &group[1..] {
        draft = draft.also(s.out, rows * s.n);
    }
    Some(vec![draft])
}

rocm_rule!("rocm_q8_multi", propose_q8_multi);
