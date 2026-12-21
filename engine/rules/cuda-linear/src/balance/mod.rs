//! CUDA 1D chain balancer for overlapping EP windows.

use tessera_device::cuda_rule;
use tessera_graph::{Op, Select};
use tessera_linear::{plan_target, split_row_extents};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree,
};

const SRC: &str = include_str!("balance.cu");
const MAX_AXES: usize = 4;
const MAX_BITS_EXPERTS: usize = 1024;
const MAX_BITS_RANKS: usize = 32;

tessera_device::device_module!(
    cuda_text,
    cuda_source_with = Cuda("cuda_balance.kernel", SRC, &[])
);

tessera_lower::knob_table! {
    kernel "cuda_balance_ids" as Tune;
    decode_rows = 72, knob 0..=4096;
    warp_max_total = 128, knob 0..=1024;
    bits_threads = 256, knob 32..=256;
    hist_threads = 256, knob 32..=256;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Mode {
    Warp,
    Bits,
    Hist,
}

#[derive(Clone, Debug, Kernel)]
#[launch(
    name = match self.mode {
        Mode::Warp => "cuda_balance_warp",
        Mode::Bits => "cuda_balance_bits",
        Mode::Hist => "cuda_balance_hist",
    },
    sizes = [self.total, self.experts, self.ranks],
    work = self.total + self.experts,
    guess = GUESS * 0.25,
    source = bal_source(self),
    launches = bal_launches,
    accepts = bal_accepts,
    emits = bal_emits,
    needs = bal_needs(self),
    load = bal_load,
)]
struct CudaBalance {
    total: usize,
    rows_fixed: usize,
    row_extents: Vec<Extent>,
    k_ext: Extent,
    decode_rows: usize,
    count: usize,
    rank: usize,
    experts: usize,
    ranks: usize,
    threads: usize,
    mode: Mode,
}

fn bal_accepts(_: &CudaBalance, _: usize, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn bal_emits(_: &CudaBalance, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn bal_source(k: &CudaBalance) -> Source {
    let entry = match k.mode {
        Mode::Warp => "cuda_balance_warp",
        Mode::Bits => "cuda_balance_bits",
        Mode::Hist => "cuda_balance_hist",
    };
    let defs = [
        ("BAL_EXPERTS", k.experts),
        ("BAL_RANKS", k.ranks),
        ("BAL_THREADS", k.threads),
        ("BAL_AXES", k.row_extents.len()),
    ];
    cuda_source_with(entry, defs)
}

fn bal_launches(k: &CudaBalance, step: &Step) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.out(),
        Arg::count(k.rows_fixed),
        Arg::size(k.k_ext),
        Arg::count(k.total),
        Arg::count(k.decode_rows),
        Arg::count(k.count),
        Arg::count(k.rank),
    ];
    for i in 0..MAX_AXES {
        args.push(match k.row_extents.get(i) {
            Some(&ext) => Arg::size(ext),
            None => Arg::count(1),
        });
    }
    let shape = Shape::Grid {
        across: 1,
        down: 1,
        threads: k.threads,
    };
    vec![Launch { args, shape }]
}

fn bal_needs(k: &CudaBalance) -> Needs {
    let align16 = |n: usize| (n * 4).next_multiple_of(16);
    let group_bytes = match k.mode {
        Mode::Warp | Mode::Bits => 128,
        Mode::Hist => align16(k.experts) + 3 * align16(k.ranks),
    };
    Needs {
        group_bytes,
        group_threads: k.threads,
        ..Needs::default()
    }
}

fn bal_load(k: &CudaBalance, _: usize) -> Option<Load> {
    let bytes = (k.total * 4) as f64;
    let trips = match k.mode {
        Mode::Warp | Mode::Bits => (k.total.div_ceil(k.threads) + k.ranks).max(1) as f64,
        Mode::Hist => {
            (k.total.div_ceil(k.threads) + k.experts.div_ceil(k.threads) + k.ranks).max(1) as f64
        }
    };
    Some(Load {
        threads: k.threads,
        group: k.threads,
        trips,
        reads: vec![bytes],
        written: bytes,
        flight: 64.0,
        group_bytes: match k.mode {
            Mode::Warp | Mode::Bits => 128.0,
            Mode::Hist => ((k.experts + 3 * k.ranks) * 4) as f64,
        },
        ..Load::default()
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Select(Select::Balance { experts, extra, tp })) = node.term else {
        return None;
    };
    let experts = experts as usize;
    let (ranks, rank, count) = tree.overlap_info(experts, extra, tp)?;
    let ids = node.args[0];
    let total = tree.elements(ids);
    let (rows_fixed, row_extents) =
        split_row_extents(&node.extents[..node.extents.len().saturating_sub(1)]);
    if row_extents.len() > MAX_AXES
        || total > (u32::MAX - 256) as usize
        || u32::try_from(count).is_err()
        || (ranks as u64)
            .checked_mul(experts as u64)
            .is_none_or(|v| v > u32::MAX as u64)
    {
        return None;
    }
    let k = *node.shape.last().unwrap_or(&1);
    let rows = total / k.max(1);
    let t = Tune::at(&tree.knobs, plan_target(tree, rows));
    let decode_rows = t.decode_rows();
    let can_bits = row_extents.is_empty()
        && rows_fixed <= decode_rows
        && experts <= MAX_BITS_EXPERTS
        && ranks <= MAX_BITS_RANKS;
    let (mode, threads) = if can_bits && total <= t.warp_max_total() {
        (Mode::Warp, 32)
    } else if can_bits {
        (Mode::Bits, (t.bits_threads() & !31).max(32))
    } else {
        (Mode::Hist, (t.hist_threads() & !31).max(32))
    };
    let k_ext = node.extents.last().copied().unwrap_or(Extent::Fixed(1));
    let kern = CudaBalance {
        total,
        rows_fixed,
        row_extents,
        k_ext,
        decode_rows,
        count,
        rank,
        experts,
        ranks,
        threads,
        mode,
    };
    Some(vec![Draft::new(kern, [ids], total)])
}

cuda_rule!("cuda_balance_ids", propose);
