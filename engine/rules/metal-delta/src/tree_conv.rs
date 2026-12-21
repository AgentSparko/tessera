//! Native Metal tree-topology causal conv1d rule with fused epilogues.

use crate::delta_metal::{GUESS, LACKS};
use crate::{io_match, plain_bf16};
use tessera_lower::sites::match_conv_site as match_site;
use tessera_graph::{Op, Order};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, Extent, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Source, Step, T,
    Term, Tree, load_key,
};

const MAX_NODES: usize = u64::BITS as usize;
const MAX_HIST: usize = 8;
const TCM_THREADS: usize = 128;
const TCM_PLAN_BYTES: usize = 8 + 8 + 4 + MAX_NODES * MAX_HIST + MAX_HIST;
const TCM_SMEM_V4: usize = (TCM_PLAN_BYTES + MAX_HIST * TCM_THREADS * 16).next_multiple_of(16);
const TCM_SMEM_S1: usize = (TCM_PLAN_BYTES + MAX_HIST * TCM_THREADS * 4).next_multiple_of(16);
const SOURCE: &str = concat!(
    include_str!("slot_chunk.metal"),
    include_str!("tree_conv_metal.metal"),
);

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "tree_conv_metal",
    sizes = [self.seqs, self.rows.most(), self.width, self.taps, usize::from(self.post), usize::from(self.io_flags), self.rms_dim],
    work = self.rows.most() * self.width * self.taps * 2,
    guess = GUESS,
    order = Order::PerConfig,
    accepts = tcm_accepts,
    emits = io_match((self.io_flags & 4) != 0, form),
    needs = Needs::metal(TCM_THREADS, if self.vec4 { TCM_SMEM_V4 } else { TCM_SMEM_S1 }),
    source = Source::metal(SOURCE, if self.vec4 { "tcm_tree_v4" } else { "tcm_tree_s1" }),
    launches = tcm_launches,
    commit = tcm_commit,
    load_key = tcm_key(self),
    no_spare,
)]
struct MetalTreeConv {
    seqs: usize,
    rows: Extent,
    width: usize,
    taps: usize,
    w_bf16: bool,
    keeping: Keeping,
    post: u8,
    rms_dim: usize,
    eps: f32,
    scale: f32,
    io_flags: u8,
    vec4: bool,
}

fn tcm_key(k: &MetalTreeConv) -> u64 {
    load_key((
        (k.seqs, k.rows, k.width, k.taps, k.w_bf16, k.keeping as u8),
        (
            k.post,
            k.io_flags,
            k.rms_dim,
            k.eps.to_bits(),
            k.scale.to_bits(),
            k.vec4,
        ),
    ))
}

fn tcm_accepts(k: &MetalTreeConv, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match((k.io_flags & 1) != 0, form),
        1 => io_match(k.w_bf16, form),
        2..=4 => !form.narrow(),
        5 => form.name() == "f32",
        _ => false,
    }
}

fn tcm_commit(k: &MetalTreeConv) -> Option<KernelRef> {
    k.keeping.twin(|keeping| MetalTreeConv { keeping, ..*k })
}

fn tcm_launches(k: &MetalTreeConv, step: &Step) -> Vec<Launch> {
    let skip_out = k.keeping == Keeping::Commits;
    let flags = usize::from(k.io_flags)
        | (usize::from(k.w_bf16) << 6)
        | (usize::from(k.keeping != Keeping::Peeks) << 7)
        | (usize::from(skip_out) << 8)
        | (k.rms_dim << 9)
        | (usize::from(k.post) << 17);
    let mut args: Vec<Arg> = (0..6).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        k.keeping.keep(step),
        Arg::count(k.seqs),
        Arg::size(k.keeping.rows(k.rows)),
        Arg::size(k.rows),
        Arg::count(k.width),
        Arg::count(k.taps),
        Arg::count(flags),
        Arg::value(&k.scale),
        Arg::value(&k.eps),
    ]);
    let lanes = if k.vec4 { k.width / 4 } else { k.width };
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: lanes.div_ceil(TCM_THREADS).max(1),
            down: k.seqs.max(1),
            threads: TCM_THREADS,
        },
    }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = match_site(tree, at)?;
    if !matches!(site.post, 0 | 4 | 5) {
        return None;
    }
    let node = tree.node(site.conv);
    let Term::Op(Op::Conv(c)) = node.term else {
        return None;
    };
    if !c.tree || c.dilation != 1 {
        return None;
    }
    let idx = c.state?;
    let [x, w, slots, positions, parents] = node.args[..] else {
        return None;
    };
    let &[_, taps] = &tree.node(w).shape[..] else {
        return None;
    };
    let hist = taps.checked_sub(1)?;
    let rows = tree.node(x).extents[0];
    let row_n = *tree.node(x).shape.first()?;
    let width = *node.shape.last()?;
    let seqs = *tree.fixed_kept(idx)?.first()?;
    let ids_ok = [slots, positions, parents]
        .into_iter()
        .all(|id| tree.node(id).shape.as_slice() == [row_n]);
    let vec4 = width.is_multiple_of(4);
    if !ids_ok
        || seqs == 0
        || seqs > u32::MAX as usize
        || rows.most() == 0
        || rows.most() > MAX_NODES
        || width == 0
        || width > u32::MAX as usize
        || hist == 0
        || hist > MAX_HIST
        || (site.post == 5 && (!vec4 || !width.is_multiple_of(site.rms_dim)))
    {
        return None;
    }
    let x_bf = plain_bf16(tree.node(x).form)?;
    let out_bf = plain_bf16(writable(tree.node(at).form))?;
    let w_bf16 = plain_bf16(plain(tree.node(w).form))?;
    let io_flags = u8::from(x_bf) | (u8::from(out_bf) << 2) | (site.mid_flags << 3);
    let conv = MetalTreeConv {
        vec4,
        io_flags,
        w_bf16,
        seqs,
        rows,
        width,
        taps,
        scale: site.scale,
        eps: site.eps,
        rms_dim: site.rms_dim,
        post: site.post,
        keeping: tree.keeping(),
    };
    let reads = [
        Read::Node(x),
        Read::Node(w),
        Read::Node(slots),
        Read::Node(positions),
        Read::Node(parents),
        Read::Kept(idx),
    ];
    Some(vec![Draft::new(conv, reads, rows.most() * width)])
}

tessera_lower::rule!("tree_conv_metal", propose, lacks = LACKS);
