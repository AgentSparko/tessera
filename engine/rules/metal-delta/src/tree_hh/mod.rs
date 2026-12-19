//! Native Metal zero-spill tree-topology multi-Householder delta rule.

use crate::delta_metal::{GUESS, LACKS};
use crate::{io_match, plain_bf16};
use tessera_graph::{DType, Op, Order};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, Extent, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Source, Step, T,
    Term, Tree, load_key, plan_target,
};

const MAX_NODES: usize = u64::BITS as usize;
const MAX_KEY: usize = 128;
const COW_SLOTS: usize = 5;
const SOURCE: &str = concat!(
    include_str!("../slot_chunk.metal"),
    include_str!("tree_hh_metal.metal"),
);

tessera_lower::knob_table! {
    kernel "tree_delta_hh_metal";
    sgs = 4, knob 4..=8;
}

fn pick_sgs(want: usize, width: usize) -> usize {
    if want >= 8 && width >= 8 { 8 } else { 4 }
}

fn tdh_smem(sgs: usize) -> usize {
    let cow = COW_SLOTS * sgs * 32 * 16;
    let meta = 8 + 8 + 4 + 7 * MAX_NODES;
    (cow + meta).next_multiple_of(16)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "tree_delta_hh_metal",
    sizes = [self.seqs, self.rows.most(), self.heads, self.width, self.householder],
    work = self.out() * self.key_width * self.householder * 4,
    guess = GUESS,
    order = Order::PerConfig,
    accepts = tdh_accepts,
    emits = tdh_emits,
    needs = Needs::metal(self.sgs * 32, tdh_smem(self.sgs)),
    source = Source::metal(SOURCE, if self.sgs == 8 { "tdh_tree_sg8" } else { "tdh_tree_sg4" }),
    launches = tdh_launches,
    commit = tdh_commit,
    load_key = tdh_key(self),
    no_spare,
)]
struct MetalTreeDeltaHh {
    scale: f32,
    seqs: usize,
    rows: Extent,
    heads: usize,
    kv_heads: usize,
    key_width: usize,
    width: usize,
    householder: usize,
    vector_decay: bool,
    keeping: Keeping,
    bf16_mask: u8,
    sgs: usize,
}

impl MetalTreeDeltaHh {
    fn out(&self) -> usize {
        self.rows.most() * self.heads * self.width
    }
}

fn tdh_key(k: &MetalTreeDeltaHh) -> u64 {
    load_key((
        (k.seqs, k.rows, k.heads, k.kv_heads, k.key_width, k.width),
        (
            k.householder,
            k.vector_decay,
            k.keeping as u8,
            k.bf16_mask,
            k.sgs,
        ),
    ))
}

fn tdh_accepts(k: &MetalTreeDeltaHh, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=4 => io_match(((k.bf16_mask >> input) & 1) != 0, form),
        5..=7 => !form.narrow(),
        8 => form.name() == "f32",
        _ => false,
    }
}

fn tdh_emits(k: &MetalTreeDeltaHh, form: &dyn Stored) -> bool {
    io_match(((k.bf16_mask >> 5) & 1) != 0, form)
}

fn tdh_commit(k: &MetalTreeDeltaHh) -> Option<KernelRef> {
    k.keeping.twin(|keeping| MetalTreeDeltaHh { keeping, ..*k })
}

fn tdh_launches(k: &MetalTreeDeltaHh, step: &Step) -> Vec<Launch> {
    let skip_out = k.keeping == Keeping::Commits;
    let flags = usize::from(k.keeping != Keeping::Peeks)
        | (usize::from(skip_out) << 1)
        | (usize::from(k.vector_decay) << 2)
        | (usize::from(k.bf16_mask) << 8);
    let scalars = [
        Arg::count(k.seqs),
        Arg::size(k.keeping.rows(k.rows)),
        Arg::size(k.rows),
        Arg::count(k.heads),
        Arg::count(k.kv_heads),
        Arg::count(k.key_width),
        Arg::count(k.width),
        Arg::count(k.householder),
        Arg::count(flags),
    ];
    let args: Vec<Arg> = (0..9)
        .map(|i| step.read(i))
        .chain([step.out(), k.keeping.keep(step), Arg::value(&k.scale)])
        .chain(scalars)
        .collect();
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: (k.seqs * k.heads).max(1),
            down: k.width.div_ceil(k.sgs).max(1),
            threads: k.sgs * 32,
        },
    }]
}

fn match_hh_shapes(
    tree: &Tree,
    hh: usize,
    q: T,
    k: T,
    v: T,
    rate: T,
) -> Option<(usize, usize, usize, usize, usize)> {
    let &[row_n, kv_heads, dk] = &tree.node(q).shape[..] else {
        return None;
    };
    let (ks, vs, rs) = (
        &tree.node(k).shape[..],
        &tree.node(v).shape[..],
        &tree.node(rate).shape[..],
    );
    let (heads, width) = match (hh, ks, vs, rs) {
        (1, &[_, kh, kd], &[_, h, w], &[_, rh]) if kh == kv_heads && kd == dk && rh == h => (h, w),
        (_, &[_, kh, khh, kd], &[_, h, vhh, w], &[_, rh, rhh])
            if hh > 1 && kh == kv_heads && kd == dk && rh == h && [khh, vhh, rhh] == [hh; 3] =>
        {
            (h, w)
        }
        _ => return None,
    };
    Some((row_n, heads, kv_heads, dk, width))
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::Delta(d)) = &node.term else {
        return None;
    };
    let hh = d.householder as usize;
    let num = tree.g.node(node.from).numerics.unwrap_or_default();
    if !d.tree || hh == 0 || num.accumulate != DType::F32 {
        return None;
    }
    let idx = d.state?;
    let [q_t, k_t, v_t, dec_t, rate_t, slots, positions, parents] = node.args[..] else {
        return None;
    };
    let (row_n, heads, kv_heads, key_width, width) =
        match_hh_shapes(tree, hh, q_t, k_t, v_t, rate_t)?;
    let seqs = *tree.fixed_kept(idx)?.first()?;
    let rows = tree.node(q_t).extents[0];
    let bad_id = [slots, positions, parents]
        .iter()
        .any(|&id| tree.node(id).shape.as_slice() != [row_n]);
    if bad_id
        || seqs == 0
        || heads == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || !(1..=MAX_KEY).contains(&key_width)
        || width == 0
        || !(1..=MAX_NODES).contains(&rows.most())
        || seqs
            .checked_mul(heads)
            .is_none_or(|n| n > u32::MAX as usize)
    {
        return None;
    }
    let mut bf16_mask = u8::from(plain_bf16(writable(node.form))?) << 5;
    for (i, r) in [q_t, k_t, v_t, dec_t, rate_t].into_iter().enumerate() {
        bf16_mask |= u8::from(plain_bf16(tree.node(r).form)?) << i;
    }
    let tune = Tune::at(&tree.knobs, plan_target(tree, rows.most()));
    let sgs = pick_sgs(tune.sgs(), width);
    let reads = [
        Read::Node(q_t),
        Read::Node(k_t),
        Read::Node(v_t),
        Read::Node(dec_t),
        Read::Node(rate_t),
        Read::Node(slots),
        Read::Node(positions),
        Read::Node(parents),
        Read::Kept(idx),
    ];
    let kernel = MetalTreeDeltaHh {
        scale: d.scale,
        seqs,
        rows,
        heads,
        kv_heads,
        key_width,
        width,
        householder: hh,
        vector_decay: tree.node(dec_t).shape.len() == 3,
        keeping: tree.keeping(),
        bf16_mask,
        sgs,
    };
    Some(vec![Draft::new(kernel, reads, kernel.out())])
}

tessera_lower::rule!("tree_delta_hh_metal", propose, lacks = LACKS);
