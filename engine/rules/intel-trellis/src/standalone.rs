//! The standalone picked prefill rule: unturned and mix MoE sites.

use tessera_device::f32_only;
use tessera_graph::Order;
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Read, Step, T, Tree, load_key};
use tessera_mem::trellis::parse_mix_half;

use crate::prefill::{
    PRE_BM, PRE_BN, PRE_THREADS, PTR_OP_MASK, PTR_OTHER_BF16, PTR_PREP1, PreGroup, PreMma,
    WT_MAX_K2, args_of, frag_len, max_pairs, max_tiles, pair_slots, pre_source_pair,
    prep_bytes_pair, prep_cost, prep_shape,
};
use crate::tune::PickedPrefillTune;
use crate::{BLOCK, INTEL_LACKS, parse_book, prefill_half_ok};

/// Single-slot prep: one projection's A fragments, turned or plain.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = PTR_PREP1,
    sizes = [self.total_rows, self.hidden, self.count],
    work = self.total_rows * self.hidden,
    guess = 1.0e-12,
    emits = f32_only,
    accepts = single_prep_accepts,
    needs = crate::group_needs(prep_bytes_pair(self.pair), PRE_THREADS),
    order = Order::PerConfig,
    source = pre_source_pair(self.k2, self.book, false, self.pair, self.turned == 0, PTR_PREP1),
    launches = single_prep_launches,
    shape = prep_shape(self.hidden, self.total_rows, self.count, self.pair),
    load = single_prep_load,
    load_key = load_key((self.total_rows, self.hidden, self.count, self.repeat, self.su_first, self.x_bf16, self.turned, self.pair)),
)]
pub(crate) struct SinglePrep {
    pub total_rows: usize,
    pub hidden: usize,
    pub count: usize,
    pub su_first: usize,
    pub repeat: usize,
    pub x_bf16: bool,
    pub turned: u32,
    pub k2: u32,
    pub book: u32,
    pub pair: bool,
}

pub(crate) fn single_prep_accepts(k: &SinglePrep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.x_bf16, form),
        1 => form.name() == "u32",
        // Unturned sites hand `x` in as the unread scale filler.
        2 if k.turned == 0 => matches!(form.name(), "f32" | "bf16"),
        // The kernel reads the picked scale as `const float *`.
        2 => form.name() == "f32",
        _ => false,
    }
}

fn single_prep_launches(k: &SinglePrep, step: &Step) -> Vec<Launch> {
    // Unturned sites hand `x` in as unread `su`.
    let su = if k.turned != 0 {
        Arg::at(step.reads[2], k.su_first * k.hidden)
    } else {
        step.read(2)
    };
    let tail = vec![
        su,
        step.out(),
        Arg::count(k.total_rows),
        Arg::count(k.hidden),
        Arg::count(k.count),
        Arg::count(k.repeat),
        Arg::count(PRE_BM),
        Arg::value(&u32::from(k.x_bf16)),
        Arg::value(&k.turned),
    ];
    vec![Launch {
        args: args_of(step, 2, tail),
        shape: prep_shape(k.hidden, k.total_rows, k.count, k.pair),
    }]
}

fn single_prep_load(k: &SinglePrep, _: usize) -> Option<Load> {
    let sizes = [k.total_rows, k.hidden, k.count];
    let scale = if k.turned != 0 {
        8 * k.hidden * k.count
    } else {
        0
    };
    Some(prep_cost(sizes, k.pair, k.x_bf16, scale, 1))
}

/// Whether a picked site belongs on the XMX prefill chain.
pub(crate) fn standalone_pre_eligible(tree: &Tree, site: &Coded, other: Option<T>) -> bool {
    let min_rows = PickedPrefillTune::of(&tree.knobs).pre_min_rows().max(256);
    if site.rows < min_rows
        || !site.n.is_multiple_of(PRE_BN)
        || !site.k.is_multiple_of(BLOCK)
        || site.count < 1
    {
        return false;
    }
    let scaled = site.post == 0
        || (site.post == 1
            && !site.turned
            && other.is_some_and(|o| {
                tree.elements(o) == site.n && matches!(tree.node(o).form.name(), "f32" | "bf16")
            }));
    // Half-widths 4, 6 and 8 fill the two weight passes.
    let half = parse_book(site.form.name())
        .map(|(k2, _)| k2)
        .or_else(|| parse_mix_half(site.form.name()).map(|_| WT_MAX_K2));
    scaled && half.is_some_and(prefill_half_ok)
}

/// One picked prefill matmul: route, single-slot prep, DPAS tile.
fn propose_standalone_pre(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, reads) = Coded::find_capped(tree, at, BLOCK)?;
    let other = if site.has_extra() {
        Some(reads[if site.turned { 5 } else { 3 }])
    } else {
        None
    };
    if !standalone_pre_eligible(tree, &site, other) {
        return None;
    }
    let (k2, book, bits) = match parse_book(site.form.name()) {
        Some((k2, book)) => (k2, book, k2),
        None => (WT_MAX_K2, parse_mix_half(site.form.name())?, 0),
    };
    let turned = u32::from(site.turned);
    let (x, w, ids) = (reads[0], reads[1], reads[2]);
    // Unturned sites omit scales, so `x` stands in.
    let su = if site.turned { reads[3] } else { x };
    let sv = if site.turned { reads[4] } else { x };
    let other_bf = if other.is_some() && site.o_bf16 {
        PTR_OTHER_BF16
    } else {
        0
    };
    // Pair same-expert tiles once routed rows reach prefill scale.
    let pair = PickedPrefillTune::of(&tree.knobs).pair() != 0 && site.rows >= 8 * PRE_BM;
    let entries = if pair {
        max_pairs(site.rows, site.count)
    } else {
        max_tiles(site.rows, site.count)
    };
    let slots = if pair {
        pair_slots(site.rows, site.count)
    } else {
        entries
    };
    let stride = usize::from(pair) + 3;
    let group = PreGroup {
        total_rows: site.rows,
        count: site.count,
        first: site.first,
        bm: PRE_BM,
        pair,
    };
    let prep = SinglePrep {
        total_rows: site.rows,
        hidden: site.k,
        count: site.count,
        su_first: if site.turned { site.su_first } else { 0 },
        repeat: site.repeat,
        x_bf16: site.x_bf16,
        turned,
        k2,
        book,
        pair,
    };
    let mma = PreMma {
        rows: site.rows,
        n: site.n,
        k: site.k,
        count: site.count,
        first: site.first,
        sv_first: if site.turned { site.sv_first } else { 0 },
        aux_first: 0,
        bits,
        turned,
        post: (site.post & PTR_OP_MASK) | other_bf,
        cap: site.cap,
        k_top: 0,
        k2,
        book,
        dense: false,
        pair,
        out_bf16: site.y_bf16,
        form: site.form,
    };
    let mut mma_reads = vec![
        Read::Draft(1),
        Read::Node(w),
        Read::Draft(0),
        Read::Node(sv),
    ];
    if let Some(o) = other {
        mma_reads.push(Read::Node(o));
    }
    Some(vec![
        Draft::new(
            group,
            vec![Read::Node(ids)],
            1 + stride * entries + site.rows,
        ),
        Draft::new(
            prep,
            vec![Read::Node(x), Read::Draft(0), Read::Node(su)],
            frag_len(slots, site.k / BLOCK, 1),
        ),
        Draft::new(mma, mma_reads, site.rows * site.n),
    ])
}

tessera_device::device_rule!(
    INTEL_LACKS,
    "intel_picked_trellis_standalone_pre",
    propose_standalone_pre
);
