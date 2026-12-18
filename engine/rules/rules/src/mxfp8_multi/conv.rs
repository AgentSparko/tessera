//! Project three convolution inputs into one temporary buffer.

use crate::bf16_multi::match_site;
use std::sync::LazyLock;
use tessera_graph::Op;
use tessera_lower::{
    Draft, Keeping, Kernel, KernelRef, Launch, Read, Rule, Step, T, Term, Tree, rules,
};

static CONV: LazyLock<&Rule> = LazyLock::new(|| {
    rules()
        .into_iter()
        .find(|r| r.name == "conv_silu_rms_rocm")
        .expect("ROCm convolution rule")
});

#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.inner.name(),
    sizes = self.inner.sizes(),
    work = self.inner.work(len),
    guess = self.inner.guess(),
    order = self.inner.order(),
    needs = self.inner.needs(),
    accepts = self.inner.accepts(input, form),
    emits = self.inner.emits(form),
    emits_at = self.inner.emits_at(output, form),
    source = self.inner.source(),
    launches = launch,
    load = self.inner.load(len),
    no_spare,
    pdl,
)]
struct PackedConv {
    inner: KernelRef,
    spans: [(usize, usize); 3],
}

fn launch(k: &PackedConv, step: &Step) -> Vec<Launch> {
    let mut split = step.clone();
    let mut offset = 0;
    for (input, width) in k.spans {
        let slot = &mut split.reads[input];
        slot.offset = slot.at(offset);
        slot.len = width;
        offset += width;
    }
    k.inner.launches(&split)
}

pub(super) fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.keeping() != Keeping::Stores {
        return None;
    }
    let [mut conv]: [Draft; 1] = CONV.propose.at(tree, at)?.try_into().ok()?;
    if conv.also.len() != 2 || !conv.kernel.name().starts_with("conv_silu_tri_rocm") {
        return None;
    }
    let mut sites = Vec::new();
    let mut spans = Vec::new();
    for (i, read) in conv.reads.iter_mut().enumerate() {
        let Read::Node(t) = *read else { continue };
        if tree.node(t).term != Term::Op(Op::Matmul) {
            continue;
        }
        let site = match_site(tree, t, None, "mxfp8", 32, 1, true)?;
        let [user] = tree.users(t) else { return None };
        if !matches!(tree.node(*user).term, Term::Op(Op::Conv(_)))
            || tree.outputs.iter().any(|(o, _)| *o == t)
        {
            return None;
        }
        spans.push((i, site.n));
        sites.push(site);
        *read = Read::Draft(0);
    }
    let spans = spans.try_into().ok()?;
    let first = sites.first()?;
    for s in &sites[1..] {
        if s.x != first.x || s.k != first.k || tree.compute_at(s.mat) != tree.compute_at(first.mat)
        {
            return None;
        }
    }
    let (kernel, reads) = super::projection(tree, &sites)?;
    let packed = Draft::new(kernel, reads, kernel.group.total_n());
    conv.kernel = KernelRef::new(PackedConv {
        inner: conv.kernel,
        spans,
    });
    Some(vec![packed, conv])
}
