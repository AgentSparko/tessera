//! Multi-output Blackwell MXFP8 prefill matmul sharing one quantized input.

use super::{
    MAX_N, SMEM_128_FLAT, check_bounds, flat_gather_drafts, flat_gather_info, flat_prep_draft_for,
    flat_prep_len, flat_row_words, mm128_source, mxfp8_prefill_source_with, pick_split_k, pre_len,
    prefill_base_load, prefill_knobs, prep_draft_for, smem_128, y_bytes,
};
use tessera_device::{Backend, cuda_rule, f32_only, io_defs, needs};
use tessera_graph::{Op, Order, Select};
use tessera_linear::find_mxfp8_siblings;
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

pub(super) const MULTI_COUNTS: std::ops::RangeInclusive<usize> = 2..=3;

/// Sibling MXFP8 prefill projections on one 128x128 grid.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.ks > 1 { "cuda_mm_mxfp8_128_multi_sk" } else { "cuda_mm_mxfp8_128_multi" },
    sizes = [self.m, self.total_n(), self.k],
    work = (self.m as f64) * (self.total_n() as f64) * (self.k as f64),
    accepts = if input == 0 { form.name() == if self.flat == 1 { "u32" } else { "f32" } } else { form.name() == self.form.name() },
    emits = if self.ks > 1 { f32_only(self, form) } else { x_accepts(self.y_bf16, form) },
    emits_at = if self.ks > 1 { f32_only(self, form) } else { x_accepts(self.y_bf16, form) },
    needs = Needs { mxfp8_tile: true, ..needs(Backend::Cuda, if self.flat != 0 { SMEM_128_FLAT } else { smem_128(self.k) }, 256) },
    order = Order::PerConfig,
    source = mm128_source(self.entry(), self.k, [false, self.y_bf16, false, self.form.name() == "mxfp8p", self.flat == 2, false], self.min_blocks, None),
    launches = multi_launches,
    shape = self.grid_shape(),
    load = multi_load,
    load_key = load_key((
        self.count, self.m, self.ns, self.k, self.ks, self.y_bf16, self.flat, self.form.name(),
        self.min_blocks,
    )),
    unproven,
)]
struct CudaMxfp8Multi {
    count: u8,
    m: usize,
    ns: [usize; 3],
    k: usize,
    ks: usize,
    y_bf16: bool,
    flat: u8,
    form: &'static dyn Stored,
    min_blocks: Option<u32>,
}

impl CudaMxfp8Multi {
    fn total_n(self) -> usize {
        self.ns[..self.count as usize].iter().sum()
    }
    fn total_nb(self) -> usize {
        self.ns[..self.count as usize]
            .iter()
            .map(|&n| n.div_ceil(128))
            .sum()
    }
    fn entry(self) -> &'static str {
        match (
            self.count,
            self.ks > 1,
            self.flat != 0,
            self.form.name() == "mxfp8p",
        ) {
            (2, false, false, false) => "cuda_mxfp8_128_m2",
            (3, false, false, false) => "cuda_mxfp8_128_m3",
            (2, false, true, false) => "cuda_mxfp8_128_m2_flat",
            (3, false, true, false) => "cuda_mxfp8_128_m3_flat",
            (2, true, _, false) => "cuda_mxfp8_128_m2_sk",
            (3, true, _, false) => "cuda_mxfp8_128_m3_sk",
            (2, false, false, true) => "cuda_mxfp8p_128_m2",
            (3, false, false, true) => "cuda_mxfp8p_128_m3",
            (2, false, true, true) => "cuda_mxfp8p_128_m2_flat",
            (3, false, true, true) => "cuda_mxfp8p_128_m3_flat",
            (2, true, _, true) => "cuda_mxfp8p_128_m2_sk",
            (3, true, _, true) => "cuda_mxfp8p_128_m3_sk",
            _ => unreachable!("multi supports 2 or 3 outputs"),
        }
    }
    fn grid_shape(self) -> Shape {
        Shape::grid((self.total_nb() * self.ks, self.m.div_ceil(128)), 256)
    }
}

fn multi_launches(k: &CudaMxfp8Multi, step: &Step) -> Vec<Launch> {
    let c = k.count as usize;
    let mut args: Vec<Arg> = (0..=c).map(|i| step.read(i)).collect();
    if k.ks > 1 {
        args.push(step.out());
    } else {
        args.extend((0..c).map(|i| step.out_at(i)));
    }
    args.push(Arg::count(k.m));
    args.extend(k.ns[..c].iter().map(|&n| Arg::count(n)));
    args.push(Arg::count(k.k));
    if k.ks > 1 {
        args.push(Arg::count(k.ks));
    }
    vec![Launch {
        args,
        shape: k.grid_shape(),
    }]
}

fn multi_load(k: &CudaMxfp8Multi, _: usize) -> Option<Load> {
    let (c, total_n, m_tiles) = (k.count as usize, k.total_n(), k.m.div_ceil(128));
    let y_elem = y_bytes(k.ks, k.y_bf16);
    let mut reads = Vec::with_capacity(1 + c);
    let x_words = match k.flat {
        2 => flat_row_words(k.m, k.k),
        1 => flat_prep_len(k.m, k.k),
        _ => pre_len(k.m, k.k),
    };
    reads.push((4 * x_words) as f64);
    reads.extend(k.ns[..c].iter().map(|&n| k.form.bytes(n * k.k) as f64));
    if k.ks == 1 && m_tiles > 1 {
        for &n in &k.ns[..c] {
            reads.resize(
                reads.len() + n.div_ceil(1024) * (m_tiles / 2),
                k.form.bytes(n.min(1024) * k.k) as f64,
            );
        }
    }
    let stats = (
        (k.k / 32) as f64 * 0.5 / k.ks as f64,
        (y_elem * k.m * total_n) as f64,
        112.0,
        10_240.0 / (256.0 * 16.0),
    );
    let mut load = prefill_base_load(k.total_nb() * k.ks * m_tiles, 256, reads, stats);
    load.group_bytes = if k.flat != 0 {
        SMEM_128_FLAT
    } else {
        smem_128(k.k)
    } as f64;
    load.trip.fp8_flops = (2 * 128 * 128 * 64 / 256) as f64;
    Some(load)
}

/// Fused split-K reduction for two or three sibling MXFP8 projections.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mm_mxfp8_multi_reduce",
    sizes = [self.m, self.total_n(), self.ks],
    work = (self.m as f64) * (self.total_n() as f64) * (self.ks as f64),
    accepts = form.name() == "f32",
    emits = x_accepts(self.y_bf16, form),
    emits_at = x_accepts(self.y_bf16, form),
    needs = Needs { mxfp8_tile: true, ..needs(Backend::Cuda, 0, 256) },
    order = Order::PerConfig,
    source = multi_red_source(self),
    launches = multi_red_launches,
    shape = self.grid_shape(),
    load = multi_red_load,
    load_key = load_key((self.count, self.m, self.ns, self.ks, self.y_bf16, self.min_blocks)),
    unproven,
)]
struct CudaMxfp8MultiReduce {
    count: u8,
    m: usize,
    ns: [usize; 3],
    ks: usize,
    y_bf16: bool,
    min_blocks: Option<u32>,
}

impl CudaMxfp8MultiReduce {
    fn total_n(self) -> usize {
        self.ns[..self.count as usize].iter().sum()
    }
    fn grid_shape(self) -> Shape {
        Shape::grid(((self.m * (self.total_n() / 4)).div_ceil(256), 1), 256)
    }
}

fn multi_red_source(r: &CudaMxfp8MultiReduce) -> Source {
    let entry = match r.count {
        2 => "cuda_mxfp8_multi_reduce_m2",
        3 => "cuda_mxfp8_multi_reduce_m3",
        _ => unreachable!("multi reduce supports 2 or 3 outputs"),
    };
    let defs = io_defs(
        r.min_blocks.map(|v| ("CMX_RED_MIN_BLK", v as usize)),
        false,
        r.y_bf16,
        false,
    );
    mxfp8_prefill_source_with(entry, defs)
}

fn multi_red_launches(r: &CudaMxfp8MultiReduce, step: &Step) -> Vec<Launch> {
    let c = r.count as usize;
    let mut args = vec![step.read(0)];
    args.extend((0..c).map(|i| step.out_at(i)));
    args.push(Arg::count(r.m));
    args.extend(r.ns[..c].iter().map(|&n| Arg::count(n)));
    args.push(Arg::count(r.ks));
    vec![Launch {
        args,
        shape: r.grid_shape(),
    }]
}

fn multi_red_load(r: &CudaMxfp8MultiReduce, _: usize) -> Option<Load> {
    let (total_n, y_elem) = (r.total_n(), if r.y_bf16 { 2 } else { 4 });
    let groups = (r.m * (total_n / 4)).div_ceil(256);
    Some(Load {
        threads: groups * 256,
        group: 256,
        trips: r.ks as f64,
        reads: vec![(4 * r.ks * r.m * total_n) as f64],
        written: (y_elem * r.m * total_n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

pub(crate) fn check_multi_bounds(m: usize, ns: &[usize], k: usize, ks: usize) -> Option<()> {
    let (mut total_n, mut total_nb) = (0usize, 0usize);
    for &n in ns {
        check_bounds(m, n, k, ks)?;
        total_n = total_n.checked_add(n)?;
        total_nb = total_nb.checked_add(n.div_ceil(128))?;
    }
    if total_n > MAX_N {
        return None;
    }
    m.checked_mul(total_n)?.checked_mul(ks)?.checked_mul(4)?;
    u32::try_from(total_nb.checked_mul(m.div_ceil(128))?).ok()?;
    i32::try_from(total_nb.checked_mul(ks)?).ok()?;
    i32::try_from(m.checked_mul(total_n / 4)?.div_ceil(256)).ok()?;
    Some(())
}

fn has_moe_mx4(tree: &Tree, x: T) -> bool {
    tree.readers_of(x).into_iter().any(|u| {
        let n = tree.node(u);
        if n.term != Term::Op(Op::Matmul) || n.args.first() != Some(&x) {
            return false;
        }
        n.args.get(1).is_some_and(|&pick| {
            let pn = tree.node(pick);
            pn.term == Term::Op(Op::Select(Select::Gather))
                && pn
                    .args
                    .first()
                    .is_some_and(|&w| matches!(tree.node(w).form.name(), "mxfp4" | "mxfp4p"))
        })
    })
}

fn attach_outputs(draft: Draft, m: usize, group: &[(T, T, usize)]) -> Draft {
    group[1..]
        .iter()
        .fold(draft, |d, &(t, _, n)| d.also(t, m * n))
}

fn propose_128_multi(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let (first, group, y_bf16) = find_mxfp8_siblings(tree, at, 16, 32)?;
    let tune = prefill_knobs(tree, first.m);
    let planar = first.form.name() == "mxfp8p" && first.k.is_multiple_of(256);
    if !(planar || first.form.name() == "mxfp8") || first.m < tune.min_rows_128 {
        return None;
    }
    let (mut ns, count) = ([0usize; 3], group.len());
    let mut reads = vec![Read::Draft(0)];
    for (i, &(_, w, n)) in group.iter().enumerate() {
        ns[i] = n;
        reads.push(Read::Node(w));
    }
    let total_n: usize = ns[..count].iter().sum();
    let total_nb: usize = ns[..count].iter().map(|&n| n.div_ceil(128)).sum();
    let base = first.m.div_ceil(128) * total_nb;
    let flat_g = (tune.flat_prep >= 2)
        .then(|| flat_gather_info(tree, first.x, first.m, first.k, first.x_bf16))
        .flatten();
    let ks = if flat_g.is_some() {
        1
    } else {
        pick_split_k(
            base,
            tune.min_groups_128,
            tune.target_sk_groups,
            first.k / 128,
            4,
            8,
            first.m,
            total_n,
        )
    };
    check_multi_bounds(first.m, &ns[..count], first.k, ks)?;
    let flat: u8 = if flat_g.is_some() {
        2
    } else if tune.flat_prep >= 1
        && ks == 1
        && first.k.is_multiple_of(256)
        && has_moe_mx4(tree, first.x)
    {
        1
    } else {
        0
    };
    if flat == 2 {
        reads[0] = Read::Draft(1);
    }
    let mm = CudaMxfp8Multi {
        count: count as u8,
        m: first.m,
        ns,
        k: first.k,
        ks,
        y_bf16: ks == 1 && y_bf16,
        flat,
        form: first.form,
        min_blocks: tune.mm_blk,
    };
    if let Some(fg) = flat_g {
        let [prep, gather] =
            flat_gather_drafts(fg, first.k, first.x_bf16, tune.evict, tune.prep_blk);
        return Some(vec![
            prep,
            gather,
            attach_outputs(Draft::new(mm, reads, first.m * ns[0]), first.m, &group),
        ]);
    }
    let prep = if flat == 1 {
        flat_prep_draft_for(
            first.x,
            first.m,
            first.k,
            first.x_bf16,
            tune.evict,
            tune.prep_blk,
        )
    } else {
        prep_draft_for(
            first.x,
            first.m,
            first.k,
            first.x_bf16,
            tune.evict,
            tune.prep_blk,
        )
    };
    if ks > 1 {
        let red = CudaMxfp8MultiReduce {
            count: count as u8,
            m: first.m,
            ns,
            ks,
            y_bf16,
            min_blocks: tune.red_blk,
        };
        return Some(vec![
            prep,
            Draft::new(mm, reads, ks * first.m * total_n),
            attach_outputs(
                Draft::new(red, [Read::Draft(1)], first.m * ns[0]),
                first.m,
                &group,
            ),
        ]);
    }
    Some(vec![
        prep,
        attach_outputs(Draft::new(mm, reads, first.m * ns[0]), first.m, &group),
    ])
}

cuda_rule!("cuda_mm_mxfp8_128_multi", propose_128_multi);
