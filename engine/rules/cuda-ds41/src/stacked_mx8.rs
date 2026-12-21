//! CUDA stacked MXFP8 matmul with Blackwell Tensor-Core path.

use tessera_device::{Backend, cuda_rule, form_bf16, io_defs, needs};
use tessera_graph::{Op, Order, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term,
    Tree, load_key, plan_target,
};

const KERNEL: &str = include_str!("stacked_mx8.cu");
const TC16_CUH: &str = include_str!("stacked_mx8_tc16.cuh");
const TC128_CUH: &str = include_str!("stacked_mx8_tc128.cuh");
const SMX8_LOCAL: &[(&str, &str)] = &[
    ("stacked_mx8_tc16.cuh", TC16_CUH),
    ("stacked_mx8_tc128.cuh", TC128_CUH),
];
const WARPS: usize = 8;
const THREADS: usize = 256;
const TC32_THREADS: usize = 128;
const TC16_SMEM: usize = 17_920;
const TC16_PLANAR_SMEM: usize = 17_408;
const SK16_PLANAR_SMEM: usize = 17_424;
const SK16_ONE_CHUNK_PLANAR_SMEM: usize = 8_720;
const TC32_SMEM: usize = 14_080;
const TC32_PLANAR_SMEM: usize = 12_672;
const TC_SMEM: usize = 20_992;
const TC_PLANAR_SMEM: usize = 17_408;
const TC128_SMEM: usize = 38_016;
const TC128_PLANAR_SMEM: usize = 38_016;

tessera_device::device_module!(
    smx8_source,
    smx8_source_with = Cuda("ds41_stacked_mx8.cu", KERNEL, SMX8_LOCAL)
);

tessera_lower::knob_table! {
    kernel "cuda_stacked_mx8" as Smx8Tune;
    enabled = 1, knob 0..=1;
    tc = 1, knob 0..=1;
    tc_min_rows = 16, knob 1..=4096;
    tc_min_rows = 5, chip "sm_121";
    tc32_max_rows = 32, knob 0..=128;
    tc128_min_rows = 128, knob 16..=8192;
    tc16_splits, knob 1..=8, unset;
    min_blocks, knob 1..=16, unset;
    tc32_min_blocks, knob 1..=16, unset;
    tc_min_blocks, knob 1..=16, unset;
    tc128_min_blocks, knob 1..=16, unset;
    x_mx8 = 1, knob 0..=1;
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "ds41_stacked_mx8",
    sizes = [
        self.batches, self.rows, self.n, self.k,
        self.x_stride[0], self.x_stride[1], self.o_stride[0], self.o_stride[1],
    ],
    work = self.len * self.k,
    accepts = smx8_accepts,
    emits = form_bf16(form) == Some(self.y_bf16),
    needs = smx8_needs(self),
    order = Order::PerConfig,
    source = smx8_source_for(self),
    launches = smx8_launches,
    load = smx8_load,
    load_key = load_key((
        (self.len, self.batches, self.rows, self.n, self.k, self.block, self.first, self.step),
        (self.x_stride, self.o_stride, self.tc_tile, self.ks, self.min_blocks, self.x_bf16, self.y_bf16, self.early, self.planar, self.x_mx8),
    )),
    pdl,
    unproven,
)]
struct StackedMx8 {
    len: usize,
    batches: usize,
    rows: usize,
    n: usize,
    k: usize,
    block: usize,
    first: usize,
    step: usize,
    x_stride: [usize; 2],
    o_stride: [usize; 2],
    tc_tile: u8,
    ks: u8,
    min_blocks: Option<u32>,
    x_bf16: bool,
    y_bf16: bool,
    early: bool,
    planar: bool,
    x_mx8: bool,
}

fn smx8_accepts(k: &StackedMx8, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => {
            if k.x_mx8 {
                form.name() == "f32"
            } else {
                form_bf16(form) == Some(k.x_bf16)
            }
        }
        1 => form.name() == if k.planar { "mxfp8p" } else { "mxfp8" },
        _ => false,
    }
}

fn smx8_needs(k: &StackedMx8) -> Needs {
    match k.tc_tile {
        128 => Needs {
            mxfp8_tile: true,
            ..needs(
                Backend::Cuda,
                if k.planar {
                    TC128_PLANAR_SMEM
                } else {
                    TC128_SMEM
                },
                THREADS,
            )
        },
        64 => Needs {
            mxfp8_tile: true,
            ..needs(
                Backend::Cuda,
                if k.planar { TC_PLANAR_SMEM } else { TC_SMEM },
                THREADS,
            )
        },
        32 => Needs {
            mxfp8_tile: true,
            ..needs(
                Backend::Cuda,
                if k.planar {
                    TC32_PLANAR_SMEM
                } else {
                    TC32_SMEM
                },
                TC32_THREADS,
            )
        },
        16 => {
            let ks = usize::from(k.ks);
            let smem = if ks > 1 {
                if ks == k.k / 512 {
                    if k.planar {
                        SK16_ONE_CHUNK_PLANAR_SMEM
                    } else {
                        8_976
                    }
                } else if k.planar {
                    SK16_PLANAR_SMEM
                } else {
                    17_936
                }
            } else if k.planar {
                TC16_PLANAR_SMEM
            } else {
                TC16_SMEM
            };
            Needs {
                mxfp8_tile: true,
                ..needs(Backend::Cuda, smem, TC32_THREADS)
            }
        }
        _ => needs(
            Backend::Cuda,
            if k.planar { 0 } else { WARPS * 544 },
            THREADS,
        ),
    }
}

fn smx8_entry(
    tile: u8,
    ks: u8,
    rows: usize,
    planar: bool,
    x_mx8: bool,
) -> (&'static str, &'static str) {
    macro_rules! e {
        ($s:literal) => {
            if planar {
                concat!("ds41_stacked_mx8p_", $s)
            } else {
                concat!("ds41_stacked_mx8_", $s)
            }
        };
    }
    match tile {
        128 => (
            if x_mx8 { e!("tc128_xmx8") } else { e!("tc128") },
            "DS41_SMX8_TC128_BLK",
        ),
        64 => (e!("tc64"), "DS41_SMX8_TC_BLK"),
        32 => (e!("tc32"), "DS41_SMX8_TC32_BLK"),
        16 => (
            match (ks > 1, rows <= 8) {
                (false, true) => e!("tc8"),
                (false, false) => e!("tc16"),
                (true, true) => e!("sk8"),
                (true, false) => e!("sk16"),
            },
            "DS41_SMX8_TC16_BLK",
        ),
        _ => (
            match rows {
                1 => e!("r1"),
                2 => e!("r2"),
                3..=4 => e!("r4"),
                _ => e!("r8"),
            },
            "DS41_SMX8_BLK",
        ),
    }
}

fn smx8_source_for(k: &StackedMx8) -> Source {
    let (entry, blk) = smx8_entry(k.tc_tile, k.ks, k.rows, k.planar, k.x_mx8);
    let mut base: Vec<(&str, usize)> = k
        .min_blocks
        .map(|v| (blk, v as usize))
        .into_iter()
        .collect();
    if k.planar {
        base.push(("DS41_SMX8_PLANAR", 1));
    }
    if k.early {
        base.push(("DS41_SMX8_EARLY", 1));
    }
    if k.x_mx8 {
        base.push(("DS41_SMX8_X_MX8", 1));
    }
    if k.ks > 1 && usize::from(k.ks) == k.k / 512 {
        base.push(("DS41_SMX8_ONE_CHUNK", 1));
    }
    let defs = io_defs(base, k.x_bf16, k.y_bf16, false);
    smx8_source_with(entry, defs)
}

fn smx8_load(k: &StackedMx8, _: usize) -> Option<Load> {
    let elem = |bf16| if bf16 { 2 } else { 4 };
    let rstep = if k.tc_tile > 0 { k.tc_tile as usize } else { 8 };
    let rtiles = k.rows.div_ceil(rstep);
    let w_bytes = k.batches * rtiles * k.n * (k.k / 32) * 33;
    let x_bytes = if k.x_mx8 {
        k.batches * k.rows * (k.k / 32) * 33
    } else {
        elem(k.x_bf16) * k.batches * k.rows * k.k
    };
    let (groups, group, trips, trip, flight) = if k.tc_tile == 16 || k.tc_tile == 32 {
        let ops = Ops {
            fresh: 1.0,
            ..Ops::default()
        };
        let ks = if k.tc_tile == 16 {
            usize::from(k.ks)
        } else {
            1
        };
        let step_k = if k.tc_tile == 16 { 512.0 } else { 128.0 };
        (
            (k.n / 16) * k.batches * rtiles * ks,
            TC32_THREADS,
            (k.k as f64 / step_k) / ks as f64,
            ops,
            1024.0,
        )
    } else if k.tc_tile > 0 {
        let ops = Ops {
            fresh: 1.0,
            ..Ops::default()
        };
        (
            (k.n / rstep) * k.batches * rtiles,
            THREADS,
            k.k as f64 / 64.0,
            ops,
            1024.0,
        )
    } else {
        let r = k.rows.min(8);
        let xl = if k.x_bf16 { 1 } else { 2 };
        let xb = if k.x_bf16 { 16 } else { 32 };
        let loads = (1 + xl * r) as f64;
        let ops = Ops {
            float: (8 * r) as f64,
            int: 4.0,
            loads,
            width: (8 + xb * r) as f64 / loads,
            fresh: 1.0,
            ..Ops::default()
        };
        (
            (k.batches * k.n).div_ceil(WARPS) * rtiles,
            THREADS,
            k.k as f64 / 256.0,
            ops,
            512.0,
        )
    };
    let (mut reads, mut written) = (
        vec![w_bytes as f64, x_bytes as f64],
        (elem(k.y_bf16) * k.len) as f64,
    );
    if k.ks > 1 {
        let sk_bytes = (4 * usize::from(k.ks) * k.len) as f64;
        reads.push(sk_bytes);
        written += sk_bytes;
    }
    Some(Load {
        threads: groups * group,
        group,
        trips,
        trip,
        reads,
        written,
        flight,
        ..Load::default()
    })
}

fn smx8_launches(k: &StackedMx8, step: &Step) -> Vec<Launch> {
    let ([xb, xr], [ob, or]) = (k.x_stride, k.o_stride);
    let dims = [k.rows, k.n, k.k, k.block, k.first, k.step, xb, xr, ob, or];
    let bn = k.batches * k.n;
    let (across, down, thr) = if k.tc_tile == 16 {
        ((k.n / 16) * usize::from(k.ks), k.batches, TC32_THREADS)
    } else if k.tc_tile == 32 {
        (k.n / 16, k.batches * k.rows.div_ceil(32), TC32_THREADS)
    } else if k.tc_tile > 0 {
        let tile = k.tc_tile as usize;
        (k.n / tile, k.batches * k.rows.div_ceil(tile), THREADS)
    } else {
        (bn.div_ceil(WARPS), k.rows.div_ceil(8), THREADS)
    };
    let mut args = vec![step.read(0), step.read(1), step.out()];
    args.push(Arg::count(if k.tc_tile > 0 { k.batches } else { bn }));
    args.extend(dims.map(Arg::count));
    if k.ks > 1 {
        args.extend([
            Arg::count(usize::from(k.ks)),
            step.out_at(1),
            step.out_at(2),
        ]);
    }
    vec![Launch {
        args,
        shape: Shape::grid((across, down), thr),
    }]
}

fn is_swap_102(term: &Term) -> bool {
    if let Term::Op(Op::View(View::Permute(order))) = term {
        order.as_slice() == [1, 0, 2]
    } else {
        false
    }
}

fn is_unshared(tree: &Tree, t: T) -> bool {
    !tree.outputs.iter().any(|&(o, _)| o == t) && tree.readers_of(t).len() == 1
}

fn strip_unshared_reshapes(tree: &Tree, mut t: T) -> Option<T> {
    while let Term::Op(Op::View(View::Reshape(_))) = tree.node(t).term {
        if !is_unshared(tree, t) {
            return None;
        }
        t = tree.node(t).args[0];
    }
    Some(t)
}

fn peel_input(tree: &Tree, x: T, batches: usize, rows: usize, k: usize) -> (T, [usize; 2], bool) {
    let want = tree.node(x).form.name();
    if !is_swap_102(&tree.node(x).term)
        || tree.root(x)
        || tree.node(tree.node(x).args[0]).form.name() != want
    {
        return (x, [rows * k, k], false);
    }
    let inner = tree.node(x).args[0];
    (inner, [k, batches * k], is_unshared(tree, x))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let outer = tree.node(at);
    let (mat_t, node, out_swap) = if is_swap_102(&outer.term) {
        let inner = outer.args[0];
        if tree.root(inner) || tree.node(inner).term != Term::Op(Op::Matmul) {
            return None;
        }
        (inner, tree.node(inner), true)
    } else if outer.term == Term::Op(Op::Matmul) {
        (at, outer, false)
    } else {
        return None;
    };
    let (x, mut w) = (node.args[0], node.args[1]);
    let (&[batches, n, k], &[xb, rows, xk]) =
        (tree.node(w).shape.as_slice(), tree.node(x).shape.as_slice())
    else {
        return None;
    };
    if xb != batches || xk != k || rows == 0 || n == 0 || k == 0 || !k.is_multiple_of(32) {
        return None;
    }
    let y_bf16 = form_bf16(outer.form)?;
    form_bf16(node.form)?;
    let x_bf16 = form_bf16(tree.node(x).form)?;
    let mut first_row = 0usize;
    if let Term::Op(Op::View(View::Slice { axis: 1, start, .. })) = &tree.node(w).term {
        first_row = start.value(&tree.g.dims, &|d| tree.size(d))? as usize;
        w = tree.node(w).args[0];
    }
    if !matches!(&tree.node(w).term, Term::Op(Op::View(View::Reshape(_)))) {
        return None;
    }
    let leaf = tree.node(w).args[0];
    let (&[_, block_rows, width], &[_, stored_w]) = (
        tree.node(w).shape.as_slice(),
        tree.node(leaf).shape.as_slice(),
    ) else {
        return None;
    };
    let leaf_form = tree.node(leaf).form.name();
    if !tree.leaf(leaf)
        || !matches!(leaf_form, "mxfp8" | "mxfp8p")
        || stored_w != width
        || !width.is_multiple_of(32)
    {
        return None;
    }
    let planar = leaf_form == "mxfp8p";
    let target = plan_target(tree, rows);
    let tune = Smx8Tune::at(&tree.knobs, target);
    if tune.enabled() == 0 {
        return None;
    }
    let (x, x_stride, x_peeled) = peel_input(tree, x, batches, rows, k);
    let o_stride = if out_swap {
        [n, batches * n]
    } else {
        [rows * n, n]
    };
    let use_tc = tune.tc() != 0
        && rows >= tune.tc_min_rows()
        && n.is_multiple_of(16)
        && k.is_multiple_of(64)
        && tree.compute_at(mat_t) == Compute::Bf16
        && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120);
    let tc_tile = if use_tc
        && rows >= tune.tc128_min_rows()
        && n.is_multiple_of(128)
        && k.is_multiple_of(256)
    {
        128
    } else if use_tc
        && rows <= 16
        && rows <= tune.tc32_max_rows()
        && k.is_multiple_of(512)
        && width.is_multiple_of(512)
    {
        16
    } else if use_tc && rows <= tune.tc32_max_rows() && k.is_multiple_of(128) {
        32
    } else if use_tc && n.is_multiple_of(64) {
        64
    } else {
        0
    };
    let min_blocks = match tc_tile {
        128 => tune.tc128_min_blocks(),
        64 => tune.tc_min_blocks().or_else(|| tune.min_blocks()),
        16 | 32 => tune.tc32_min_blocks().or_else(|| tune.tc_min_blocks()),
        _ => tune.min_blocks(),
    }
    .map(|v| v as u32);
    let len = batches * rows * n;
    let (block, first, step) = if planar {
        (block_rows, first_row, width)
    } else {
        let rb = (width / 32) * 33;
        (block_rows * rb, first_row * rb, rb)
    };
    let mut kern = StackedMx8 {
        len,
        batches,
        rows,
        n,
        k,
        block,
        first,
        step,
        x_stride,
        o_stride,
        tc_tile,
        ks: 1,
        min_blocks,
        x_bf16,
        y_bf16,
        early: tree.weighed(leaf),
        planar,
        x_mx8: false,
    };
    if tc_tile == 128
        && tune.x_mx8() != 0
        && x_peeled
        && x_stride == [k, batches * k]
        && let Some(src) = strip_unshared_reshapes(tree, x)
        && let Some(total_k) = batches.checked_mul(k)
        && let Some(da) = crate::attend::da_mx8_draft(tree, src, rows, total_k)
    {
        kern.x_bf16 = false;
        kern.x_mx8 = true;
        return Some(vec![
            da,
            Draft::new(kern, [Read::Draft(0), Read::Node(leaf)], len),
        ]);
    }
    let nchunks = k / 512;
    let want_ks = if tc_tile == 16 && nchunks > 1 {
        tune.tc16_splits().unwrap_or(1).clamp(1, nchunks.min(8))
    } else {
        1
    };
    let ks_ok = want_ks > 1
        && want_ks
            .checked_mul(len)
            .and_then(|v| v.checked_mul(4))
            .is_some()
        && u32::try_from((n / 16).saturating_mul(want_ks)).is_ok()
        && u32::try_from(batches.saturating_mul(n / 16)).is_ok();
    let ks = if ks_ok { want_ks as u8 } else { 1 };
    kern.ks = ks;
    let mut draft = Draft::new(kern, [x, leaf], len);
    if ks > 1 {
        draft = draft
            .scratch(usize::from(ks) * len)
            .counters(batches * (n / 16));
    }
    Some(vec![draft])
}

cuda_rule!("cuda_stacked_mx8", propose);
