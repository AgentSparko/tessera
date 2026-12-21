//! Multi-output streaming MXFP8 matmul sharing one input activation.

use super::mx8::{
    MX8_R64_K256_SMEM, MX8_R64_SMEM, MxIo, Mxfp8Prep, R64_KS, R64_WIDE_KS, mx8_defs, mxfp8_pre_len,
    r64_is_k512,
};
use super::{linear_source_with, mx8_source_with};
use crate::{io_defs, needs};
use tessera_device::Backend;
use tessera_graph::Order;
use tessera_linear::io::{mx8_code, pick_divisor, x_accepts};
use tessera_linear::{MatmulBase, find_mxfp8_siblings};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree,
};

/// Two or three sibling MXFP8 projections launched on one grid.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_mm_mxfp8_multi",
    sizes = [self.m, self.total_n(), self.k],
    work = self.m * self.total_n() * self.k,
    accepts = multi_accepts,
    emits = x_accepts(self.y_bf16, form),
    emits_at = output >= self.count as usize || x_accepts(self.y_bf16, form),
    needs = multi_needs(self),
    order = Order::PerConfig,
    source = multi_source,
    load = multi_load,
    load_key = tessera_lower::load_key((
        self.count,
        self.m,
        self.ns,
        self.k,
        self.ks,
        self.tier,
        [self.dbuf, self.w8a16, self.x_bf16, self.y_bf16],
        self.min_blocks,
        self.evict,
        self.form.name(),
    )),
    launches = multi_launches,
    unproven,
)]
struct FastMmMulti {
    count: u8,
    m: usize,
    ns: [usize; 3],
    k: usize,
    ks: usize,
    tier: u8,
    dbuf: bool,
    w8a16: bool,
    x_bf16: bool,
    y_bf16: bool,
    min_blocks: Option<u32>,
    evict: Option<u32>,
    form: &'static dyn Stored,
}

impl FastMmMulti {
    fn total_n(self) -> usize {
        self.ns[..self.count as usize].iter().sum()
    }

    fn entry(self) -> &'static str {
        let tile = match (self.tier, self.dbuf) {
            (3, true) => 4,
            (4, _) if r64_is_k512(self.k, self.ks) => 5,
            (4, _) => 6,
            (t, _) => usize::from(t),
        };
        let (c, sk) = (usize::from(self.count) - 2, usize::from(self.ks > 1));
        if self.form.name() == "mxfp8p" {
            MULTI_PLANAR[tile][c][sk]
        } else {
            MULTI_ENTRIES[tile][c][sk]
        }
    }
}

macro_rules! multi_entries {
    ($pfx:literal; $($tile:literal),+) => {[$([
        [concat!($pfx, $tile, "_m2"), concat!($pfx, $tile, "_m2_sk")],
        [concat!($pfx, $tile, "_m3"), concat!($pfx, $tile, "_m3_sk")],
    ]),+]};
}

/// Entries by tile, then 2 or 3 outputs, then split.
const MULTI_ENTRIES: [[[&str; 2]; 2]; 7] = multi_entries!(
    "tessera_mm_mxfp8_r"; "8", "16", "32", "64", "64_dbuf", "64_mx8", "64_mx8_k256"
);

/// Planar entries for non-mx8 tiles.
const MULTI_PLANAR: [[[&str; 2]; 2]; 5] =
    multi_entries!("tessera_mm_mxfp8p_r"; "8", "16", "32", "64", "64_dbuf");

fn multi_needs(k: &FastMmMulti) -> Needs {
    let split_pad = if k.ks > 1 { 16 } else { 0 };
    if k.tier == 4 {
        let dynamic_shared = if !r64_is_k512(k.k, k.ks) {
            MX8_R64_K256_SMEM
        } else {
            MX8_R64_SMEM
        };
        return Needs {
            dynamic_shared,
            mxfp8_tile: true,
            ..needs(Backend::Cuda, split_pad, 256)
        };
    }
    if k.tier == 3 {
        if k.dbuf {
            return Needs {
                mxfp8_tile: true,
                dynamic_shared: super::MX64_DBUF_SMEM,
                ..needs(Backend::Cuda, split_pad, 256)
            };
        }
        return Needs {
            fp16_tile: true,
            ..needs(Backend::Cuda, super::MX64_SMEM + split_pad, 256)
        };
    }
    let mx = super::mx_small_smem(k.k.is_multiple_of(512));
    Needs {
        fp16_tile: true,
        ..needs(Backend::Cuda, mx + split_pad, 128)
    }
}

fn multi_accepts(k: &FastMmMulti, input: usize, form: &dyn Stored) -> bool {
    match (input, k.tier == 4) {
        (0, true) => form.name() == "f32",
        (0, false) => x_accepts(k.x_bf16, form),
        _ => form.name() == k.form.name(),
    }
}

fn multi_source(k: &FastMmMulti) -> Source {
    if k.tier == 4 {
        return mx8_source_with(
            k.entry(),
            mx8_defs(
                k.min_blocks.map(|v| ("MM_MX8_R64_BLK", v)),
                k.evict,
                MxIo::F32,
                MxIo::from_flags(k.y_bf16, false),
                MxIo::F32,
            ),
        );
    }
    let dp = match (k.tier, k.dbuf) {
        (0, _) => ("MM_MX_R8_BLK", "MM_MX_R8_SK_BLK"),
        (1, _) => ("MM_MX_R16_BLK", "MM_MX_R16_SK_BLK"),
        (2, _) => ("MM_MX_R32_BLK", "MM_MX_R32_SK_BLK"),
        (_, true) => ("MM_MX_R64_DBUF_BLK", "MM_MX_R64_DBUF_SK_BLK"),
        (_, false) => ("MM_MX_R64_BLK", "MM_MX_R64_SK_BLK"),
    };
    let def = if k.ks > 1 { dp.1 } else { dp.0 };
    let mut defs = io_defs(
        k.min_blocks.map(|v| (def, v as usize)),
        k.x_bf16,
        k.y_bf16,
        false,
    );
    if k.tier < 3 {
        if k.k.is_multiple_of(512) {
            defs.push(("MM_MX_DBUF", 1));
        }
        if k.w8a16 {
            defs.push(("MM_MX_W8A16", 1));
        }
    }
    defs.extend(mx8_code(k.form));
    if k.form.name() == "mxfp8p" {
        defs.push(("MM_MX_PLANAR", 1));
    }
    linear_source_with(k.entry(), defs)
}

fn multi_load(k: &FastMmMulti, _: usize) -> Option<Load> {
    let total_n = k.total_n();
    let (n_tile, threads) = if k.tier >= 3 { (64, 256) } else { (16, 128) };
    let gx = (total_n / n_tile) * k.ks;
    let x_elem = if k.x_bf16 { 2 } else { 4 };
    let y_elem = if k.y_bf16 { 2 } else { 4 };
    let mut reads = Vec::with_capacity(2 + k.count as usize);
    reads.push(if k.tier == 4 {
        (4 * mxfp8_pre_len(k.m, k.k)) as f64
    } else {
        (x_elem * k.m * k.k) as f64
    });
    for &n in &k.ns[..k.count as usize] {
        reads.push(k.form.bytes(n * k.k) as f64);
    }
    let mut written = (y_elem * k.m * total_n) as f64;
    if k.ks > 1 {
        let sk_bytes = (4 * k.ks * k.m * total_n) as f64;
        reads.push(sk_bytes);
        written += sk_bytes;
    }
    let k512 = k.tier == 4 && r64_is_k512(k.k, k.ks);
    let k_step = match (k.tier == 4, k512) {
        (true, true) => 512.0,
        (true, false) => 128.0,
        _ => 256.0,
    };
    let mut load = Load {
        threads: gx * threads,
        group: threads,
        trips: k.k as f64 / (k_step * k.ks as f64),
        reads,
        written,
        flight: if k.tier == 4 { 16.0 } else { 1024.0 },
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    if k.tier == 4 {
        load.trip.fp8_flops = if k512 { 16_384.0 } else { 4_096.0 };
        load.trip.loads = if k512 { 10.25 } else { 3.0 };
        load.trip.width = 16.0;
    } else if k.tier == 3 {
        let smem = [super::MX64_SMEM, super::MX64_DBUF_SMEM][usize::from(k.dbuf)];
        // Every column tile re-reads x, waiting behind the weights.
        super::mx8::mx64_tile_ops(&mut load, k.dbuf, smem, true);
    } else {
        let rows = match k.tier {
            0 => 8,
            1 => 16,
            _ => 32,
        };
        super::mx8::mxfp8_tile_ops(&mut load, rows, k.m, k.x_bf16);
    }
    Some(load)
}

fn multi_launches(k: &FastMmMulti, step: &Step) -> Vec<Launch> {
    let c = k.count as usize;
    let mut args = Vec::with_capacity(1 + 2 * c + 5 + c);
    args.push(step.read(0));
    for i in 0..c {
        args.push(step.read(1 + i));
    }
    for i in 0..c {
        args.push(step.out_at(i));
    }
    args.push(Arg::count(k.m));
    for i in 0..c {
        args.push(Arg::count(k.ns[i]));
    }
    args.push(Arg::count(k.k));
    if k.ks > 1 {
        args.push(Arg::count(k.ks));
        args.push(step.out_at(c));
        args.push(step.out_at(c + 1));
    }
    let (n_tile, threads) = if k.tier >= 3 { (64, 256) } else { (16, 128) };
    let across = (k.total_n() / n_tile) * k.ks;
    crate::one_launch(args, Shape::grid((across, 1), threads))
}

type MultiGroup = (MatmulBase, Vec<(T, T, usize)>, usize, bool);

fn find_multi_group(tree: &Tree, at: T, min_m: usize, k_align: usize) -> Option<MultiGroup> {
    let (first, group, y_bf16) = find_mxfp8_siblings(tree, at, 16, k_align)?;
    if first.m < min_m || first.m > 64 {
        return None;
    }
    let total_nb: usize = group.iter().map(|&(_, _, n)| n / 16).sum();
    if total_nb < 96 {
        return None;
    }
    Some((first, group, total_nb, y_bf16))
}

fn pack_group(x: Read, group: &[(T, T, usize)]) -> ([usize; 3], Vec<Read>) {
    let mut ns = [0; 3];
    let mut reads = Vec::with_capacity(1 + group.len());
    reads.push(x);
    for (i, &(_, w, n)) in group.iter().enumerate() {
        ns[i] = n;
        reads.push(Read::Node(w));
    }
    (ns, reads)
}

fn multi_kernel(
    first: &MatmulBase,
    ns: [usize; 3],
    count: usize,
    ks: usize,
    y_bf16: bool,
) -> FastMmMulti {
    FastMmMulti {
        count: count as u8,
        m: first.m,
        ns,
        k: first.k,
        ks,
        tier: 4,
        dbuf: false,
        w8a16: false,
        x_bf16: first.x_bf16,
        y_bf16,
        min_blocks: None,
        evict: None,
        form: first.form,
    }
}

fn finish_multi_draft(
    kernel: FastMmMulti,
    reads: Vec<Read>,
    group: &[(T, T, usize)],
    total_nb: usize,
) -> Draft {
    let mut draft = Draft::new(kernel, reads, kernel.m * kernel.ns[0]);
    for &(t, _, n) in &group[1..] {
        draft = draft.also(t, kernel.m * n);
    }
    if kernel.ks > 1 {
        let cnts = if kernel.tier >= 3 {
            total_nb / 4
        } else {
            total_nb
        };
        draft = draft
            .scratch(kernel.ks * kernel.m * total_nb * 16)
            .counters(cnts);
    }
    draft
}

fn propose_mm_multi_for(tree: &Tree, at: T, r64_dbuf: bool) -> Option<Vec<Draft>> {
    let (first, group, total_nb, y_bf16) = find_multi_group(tree, at, 2, 256)?;
    let planar = first.form.name() == "mxfp8p";
    if planar && !first.k.is_multiple_of(512) {
        return None;
    }
    let all_n64 = group.iter().all(|&(_, _, n)| n.is_multiple_of(64));
    let tier = match first.m {
        1..=8 => 0,
        9..=16 => 1,
        _ if all_n64 && (r64_dbuf || !planar) => 3,
        17..=32 => 2,
        _ => return None,
    };
    let target = crate::plan_target(tree, first.m);
    let mx_tune = super::tune::Mxfp8Tune::at(&tree.knobs, target);
    // GB10 keeps unquantized activations on 2-4 row decodes.
    if (!r64_dbuf && tier != 3) || first.m < mx_tune.multi_min_rows() {
        return None;
    }
    let w8a16 = tier < 3 && super::tune::mx_w8a16(&tree.knobs, target, first.m);
    let sliced_exact = tree.compute_at(at) == Compute::Exact
        && group.iter().any(|&(t, w, _)| tree.node(t).args[1] != w);
    if sliced_exact
        && matches!(first.form.name(), "mxfp8" | "mxfp8p")
        && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        && (tier == 3 || !w8a16)
    {
        return None;
    }
    let min_blocks = match tier {
        3 => mx_tune.tall_min_blocks(),
        1 | 2 => mx_tune.wide_min_blocks(),
        _ => mx_tune.min_blocks(),
    }
    .map(|v| v as u32);
    let (ns, reads) = pack_group(Read::Node(first.x), &group);
    let chunks = first.k / 256;
    let ks = if tier == 3 {
        let nb64 = total_nb / 4;
        let base = if chunks > 2 && chunks.is_multiple_of(2) {
            chunks / 2
        } else {
            chunks
        };
        if chunks <= 1 || nb64 >= 64 {
            1
        } else {
            let d = (96 / nb64).clamp(1, 4).min(base);
            pick_divisor(base, d, d)
        }
    } else if chunks <= 1 || total_nb >= if tier > 0 { 112 } else { 128 } {
        1
    } else {
        let d = 240usize.div_ceil(total_nb).min(3).min(chunks);
        pick_divisor(chunks, d, d)
    };
    let ks = if tier < 3 {
        super::mx8::planar_ks(first.form, first.k, ks)
    } else {
        ks
    };
    let kernel = FastMmMulti {
        tier,
        dbuf: tier == 3 && r64_dbuf && first.form.name() != "mxint8",
        w8a16,
        min_blocks,
        ..multi_kernel(&first, ns, group.len(), ks, y_bf16)
    };
    Some(vec![finish_multi_draft(kernel, reads, &group, total_nb)])
}

pub(super) fn propose_mm_multi(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_mm_multi_for(tree, at, true)
}

pub(super) fn propose_mm_multi_fallback(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_mm_multi_for(tree, at, false)
}

fn draft_multi_mx8(tree: &Tree, at: T, wide: bool) -> Option<Vec<Draft>> {
    let (first, group, total_nb, y_bf16) = find_multi_group(tree, at, 9, 256)?;
    if first.form.name() != "mxfp8"
        || !group
            .iter()
            .all(|&(t, _, n)| n.is_multiple_of(64) && tree.compute_at(t) == Compute::Bf16)
    {
        return None;
    }
    let chunks = first.k / 256;
    let total_nb64 = total_nb / 4;
    let base_ks = R64_KS.ks(chunks, total_nb64);
    let ks = if wide {
        let wide_ks = R64_WIDE_KS.ks(chunks, total_nb64);
        if wide_ks <= base_ks {
            return None;
        }
        wide_ks
    } else {
        base_ks
    };
    let (ns, reads) = pack_group(Read::Draft(0), &group);
    let mx_tune = super::mx8::Mx8Tune::at(&tree.knobs, crate::plan_target(tree, first.m));
    let evict = mx_tune.evict().map(|v| v as u32);
    let prep = Mxfp8Prep(tessera_linear::io::PrepSpec {
        m: first.m,
        k: first.k,
        min_blocks: mx_tune.prep_min_blocks().map(|v| v as u32),
        evict,
        x_bf16: first.x_bf16,
    });
    let kernel = FastMmMulti {
        evict,
        ..multi_kernel(&first, ns, group.len(), ks, y_bf16)
    };
    Some(vec![
        Draft::new(prep, [Read::Node(first.x)], mxfp8_pre_len(first.m, first.k)),
        finish_multi_draft(kernel, reads, &group, total_nb),
    ])
}

pub(crate) fn propose_mm_multi_mx8(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft_multi_mx8(tree, at, false)
}

pub(super) fn propose_multi_mx8_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft_multi_mx8(tree, at, true)
}
