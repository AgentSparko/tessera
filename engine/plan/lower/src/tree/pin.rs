//! Output role pinning and f32 top-k score preservation.

use crate::form::{F32_FORM, Load};
use crate::tree::{Node as TreeNode, T, Term, Tree, own};
use crate::{Error, Pins, Site, Size, Unsupported};
use std::collections::HashMap;
use tessera_graph::{
    Act, Graph, Lower, Node, NodeId, Op, Output, Parts, Pin, Placement, Role, Row, Select, Stage,
    Takes, View,
};
use tessera_steps::Extent;

/// The pinned form for a float node or stage.
pub(super) fn pinned_form(
    pins: &Pins,
    op: &Op,
    stage: Option<&Stage>,
    role: Option<Role>,
    in_moe: bool,
) -> &'static dyn Load {
    if matches!(op, Op::Append(_)) {
        return pins.kept;
    }
    if let Some(role) = role {
        return role_form(role, pins);
    }
    let facts = stage.map(Stage::facts);
    if facts.is_some_and(|f| f.lower == Lower::Crossing) {
        return if pins.activations.name() == "bf16" {
            pins.activations
        } else {
            F32_FORM
        };
    }
    let routed = in_moe && pins.site_form(Site::Router).is_some();
    let pin = facts.map(|f| f.pin).filter(|p| *p != Pin::Plain);
    let site = match pin.unwrap_or(op.facts().pin) {
        Pin::Norm => Some(Site::Norm),
        Pin::Prob if routed => Some(Site::Router),
        Pin::Prob => Some(Site::Softmax),
        Pin::Residual if routed => Some(Site::Router),
        Pin::Residual => Some(Site::Residual),
        Pin::Router if in_moe && matches!(op, Op::Mix(_)) => Some(Site::Residual),
        Pin::Router => Some(Site::Router),
        Pin::Attention => Some(Site::Attention),
        Pin::Matmul => Some(Site::Matmul),
        Pin::Plain if in_moe => Some(Site::Router),
        Pin::Plain => None,
    };
    site.and_then(|s| pins.site_form(s))
        .unwrap_or(pins.activations)
}

/// Checks that `sh`'s trailing axis meets `f`'s block alignment.
pub(super) fn check_align(node: usize, sh: &[usize], f: &'static dyn Load) -> Result<(), Error> {
    if !sh.last().is_none_or(|k| k.is_multiple_of(f.align())) {
        let (form, align) = (f.name(), f.align());
        return Err(Unsupported::Align { node, form, align }.into());
    }
    Ok(())
}

/// Whether `s` emits a stage node at `ranks`.
pub(super) fn emits_stage(s: &Stage, ranks: usize) -> bool {
    !matches!(s, Stage::OwnRows) && (ranks > 1 || s.facts().lower != Lower::Crossing)
}

/// Output storage form for `role` under `p`.
fn role_form(role: Role, p: &Pins) -> &'static dyn Load {
    if role == Role::Logits {
        p.site_form(Site::Logits).unwrap_or(p.outputs)
    } else {
        p.outputs
    }
}

/// Logit scaling and softcap row stages.
fn logit_post(r: &Row) -> bool {
    !r.0.is_empty()
        && r.0
            .iter()
            .all(|s| matches!(s, Stage::Scale(_) | Stage::Act(Act::Tanh)))
}

/// `logit_post` chain on `Matmul` feeding `TopK`.
fn head_post(g: &Graph, id: usize) -> bool {
    let topk = g.nodes.iter().any(|n| {
        matches!(n.op, Op::Select(Select::TopK { .. }))
            && n.args.first().is_some_and(|a| a.0 as usize == id)
    });
    if !topk {
        return false;
    }
    let (mut cur, mut any) = (id, false);
    while let Op::Row(r) = &g.nodes[cur].op
        && logit_post(r)
    {
        any = true;
        cur = g.nodes[cur].args[0].0 as usize;
    }
    any && g.nodes[cur].op == Op::Matmul
}

/// Scoped pins for graph node `id`, cached by label.
pub(super) fn pins_for<'s, 'l>(
    id: usize,
    base: &'s Pins,
    labels: Option<&'l [String]>,
    spotted: &'s mut HashMap<&'l str, Pins>,
) -> &'s Pins {
    labels.map_or(base, |l| {
        spotted
            .entry(l[id].as_str())
            .or_insert_with(|| base.at(&l[id]))
    })
}

/// Output role per graph node, propagated back through reshapes.
pub(super) fn output_roles<'l>(
    g: &Graph,
    entry: usize,
    base: &Pins,
    labels: Option<&'l [String]>,
    spotted: &mut HashMap<&'l str, Pins>,
) -> (Vec<Option<Role>>, Vec<bool>, Vec<bool>) {
    let n = g.nodes.len();
    let (mut roles, mut clash, mut post_f32) = (vec![None; n], vec![false; n], vec![false; n]);
    for o in &g.entries[entry].outputs {
        if matches!(o.role, Role::Calib(_)) {
            continue;
        }
        let (mut id, mut in_post) = (o.node.0 as usize, false);
        loop {
            let p = pins_for(id, base, labels, spotted);
            if roles[id].is_some_and(|r| role_form(r, p).name() != role_form(o.role, p).name()) {
                clash[id] = true;
            }
            roles[id] = (!clash[id]).then_some(o.role);
            let pass = match &g.nodes[id].op {
                Op::View(View::Reshape(_)) => true,
                Op::Row(r) if r.0.as_slice() == [Stage::AllGather] => {
                    let ap = pins_for(g.nodes[id].args[0].0 as usize, base, labels, spotted);
                    matches!(role_form(o.role, ap).name(), "f32" | "bf16")
                }
                Op::Row(r)
                    if o.role == Role::Logits
                        && role_form(o.role, p).name() == "f32"
                        && logit_post(r)
                        && (in_post || head_post(g, id)) =>
                {
                    (in_post, post_f32[id]) = (true, true);
                    true
                }
                _ => false,
            };
            if !pass {
                break;
            }
            id = g.nodes[id].args[0].0 as usize;
        }
    }
    (roles, clash, post_f32)
}

/// Copy-only row stage that preserves exact element values.
fn copy_stage(s: &Stage) -> bool {
    matches!(s, Stage::OwnRows | Stage::GatherRows | Stage::AllGather)
}

/// Operand node id for a single-operand stage at `j`.
fn stage_rhs(node: &Node, stages: &[Stage], j: usize) -> Option<NodeId> {
    let idx = 1 + stages[..j].iter().filter(|s| s.operands() == 1).count();
    node.args.get(idx).copied()
}

/// Whether `rn` ends with a last-axis `View::Expand` multiply.
fn is_exp_mul(g: &Graph, rn: &Node, ranks: usize) -> bool {
    let Op::Row(r) = &rn.op else { return false };
    let last = rn.ty.shape.0.len().saturating_sub(1);
    let exp = |id: NodeId| matches!(g.node(id).op, Op::View(View::Expand { axis, .. }) if axis as usize == last);
    if r.0.as_slice() == [Stage::Mul] && rn.args.len() == 2 {
        return exp(rn.args[0]) || exp(rn.args[1]);
    }
    let mut it = r.0.iter().enumerate().rev();
    let Some((j, Stage::Mul)) = it.find(|(_, s)| emits_stage(s, ranks) && !copy_stage(s)) else {
        return false;
    };
    let (first, blocked) = scan_row(g, rn, &r.0[..j], ranks, true);
    stage_rhs(rn, &r.0, j).is_some_and(exp) && (first.is_some() || !blocked)
}

/// Scans `stages` backwards for trailing mask or bias stages.
fn scan_row(
    g: &Graph,
    node: &Node,
    stages: &[Stage],
    ranks: usize,
    allow_bias: bool,
) -> (Option<usize>, bool) {
    let (mut first_f32, mut blocked) = (None, false);
    let last = node.ty.shape.0.len().saturating_sub(1);
    for (j, s) in stages.iter().enumerate().rev() {
        if !emits_stage(s, ranks) || copy_stage(s) {
            continue;
        }
        let rhs = (s.operands() == 1)
            .then(|| stage_rhs(node, stages, j))
            .flatten()
            .map(|id| g.node(id));
        let keep = matches!(s, Stage::Causal | Stage::TreeCausal | Stage::Allow)
            || (matches!(s, Stage::Mul)
                && rhs.is_some_and(|r| matches!(r.op, Op::View(View::Expand { axis, .. }) if axis as usize == last)))
            || (matches!(s, Stage::Add) && rhs.is_some_and(|r| is_exp_mul(g, r, ranks)));
        if keep {
            first_f32 = Some(j);
        } else {
            if allow_bias && matches!(s, Stage::Add) && rhs.is_some_and(|b| b.ty.shape.0.len() == 1)
            {
                first_f32 = Some(j);
            }
            blocked = true;
            break;
        }
    }
    (first_f32, blocked)
}

/// Starting stage index per node kept in f32 for `Select::TopK`.
pub(super) fn masked_topk_f32(g: &Graph, live: &[bool], ranks: usize) -> Vec<Option<usize>> {
    let n = g.nodes.len();
    let mut feeds = vec![false; n];
    for (i, node) in g.nodes.iter().enumerate() {
        if live[i]
            && let Op::Select(Select::TopK { .. }) = node.op
            && let Some(a) = node.args.first()
        {
            feeds[a.0 as usize] = true;
        }
    }
    for i in (0..n).rev() {
        if !feeds[i] {
            continue;
        }
        let node = &g.nodes[i];
        match &node.op {
            Op::View(_) => {
                for a in &node.args {
                    feeds[a.0 as usize] = true;
                }
            }
            Op::Mask(_) | Op::Select(Select::Gather | Select::Take) => {
                feeds[node.args[0].0 as usize] = true;
            }
            Op::Row(r) => {
                let (first_f32, blocked) = scan_row(g, node, &r.0, ranks, false);
                feeds[node.args[0].0 as usize] |= !blocked;
                for j in first_f32.unwrap_or(r.0.len())..r.0.len() {
                    if matches!(r.0[j], Stage::Add)
                        && let Some(rhs) = stage_rhs(node, &r.0, j)
                        && is_exp_mul(g, g.node(rhs), ranks)
                    {
                        feeds[rhs.0 as usize] = true;
                    }
                }
            }
            _ => {}
        }
    }
    // Keep pinned form when read outside `TopK`.
    let mut non_topk = vec![false; n];
    for e in &g.entries {
        for o in &e.outputs {
            non_topk[o.node.0 as usize] = true;
        }
    }
    for i in (0..n).rev() {
        if !live[i] {
            continue;
        }
        let node = &g.nodes[i];
        let is_topk = matches!(node.op, Op::Select(Select::TopK { .. }));
        if !is_topk && (non_topk[i] || !feeds[i]) {
            for &a in &node.args {
                non_topk[a.0 as usize] = true;
            }
        }
    }
    let mut keep = vec![None; n];
    for (i, node) in g.nodes.iter().enumerate() {
        if !feeds[i] {
            continue;
        }
        keep[i] = match &node.op {
            Op::Mask(_) => Some(0),
            Op::View(_) => node
                .args
                .iter()
                .any(|a| keep[a.0 as usize].is_some())
                .then_some(0),
            Op::Select(Select::Gather | Select::Take) => {
                keep[node.args[0].0 as usize].is_some().then_some(0)
            }
            Op::Row(r) => {
                let (first_f32, blocked) = scan_row(g, node, &r.0, ranks, !non_topk[i]);
                match !blocked && keep[node.args[0].0 as usize].is_some() {
                    true => Some(0),
                    false => first_f32,
                }
            }
            _ => None,
        };
    }
    keep
}

/// Desired output form, honoring per-output pins past f32 overrides.
pub(super) fn output_form(
    tree: &Tree,
    out: &Output,
    role_clash: &[bool],
    override_f32: &[Option<usize>],
    exact: &[bool],
    pins: (&Pins, Option<&[String]>, &HashMap<&str, Pins>),
) -> Result<&'static dyn Load, Error> {
    let (g, o) = (tree.g, out.node.0 as usize);
    let t = tree.at[o].expect("outputs are needed");
    let mut src = o;
    while matches!(g.nodes[src].op, Op::View(View::Reshape(_))) {
        src = g.nodes[src].args[0].0 as usize;
    }
    let skip = exact[src]
        || matches!(out.role, Role::Calib(_))
        || !g.nodes[o].ty.dtype.is_float()
        || matches!(
            g.nodes[src].op,
            Op::Weight(_) | Op::Input { .. } | Op::Append(_)
        )
        || (override_f32[src].is_none() && !role_clash[src]);
    if skip {
        return Ok(tree.node(t).form);
    }
    let p = pins.1.map_or(pins.0, |l| &pins.2[l[src].as_str()]);
    let form = role_form(out.role, p);
    check_align(o, &tree.node(t).shape, form)?;
    Ok(form)
}

/// Resolves per-kept storage forms across all graph entries.
pub(super) fn kept_forms<'a>(
    g: &Graph,
    base_pins: &Pins,
    labels: Option<&'a [String]>,
    spotted: &mut HashMap<&'a str, Pins>,
    mla_int4: &super::own::MlaInt4Plan,
) -> Vec<&'static dyn Load> {
    let mut forms = Vec::with_capacity(g.kept.len());
    for k in &g.kept {
        forms.push(if k.dtype.is_float() {
            base_pins.kept
        } else {
            tessera_codegen::form::of(k.dtype)
        });
    }
    for (i, n) in g.nodes.iter().enumerate() {
        match n.op {
            Op::Append(k) | Op::CacheComp(tessera_graph::CacheComp { kept: k, .. })
                if g.kept.get(k as usize).is_some_and(|kt| kt.dtype.is_float()) =>
            {
                let p = pins_for(i, base_pins, labels, spotted);
                let form = if matches!(p.kept.name(), "int4" | "nvfp4") {
                    kept_quant(mla_int4, k, p.kept)
                } else {
                    p.kept
                };
                if let Some(slot) = forms.get_mut(k as usize) {
                    *slot = form;
                }
            }
            Op::PoolKv(tessera_graph::PoolKv { state: Some(k), .. }) => {
                if let Some(slot) = forms.get_mut(k as usize) {
                    *slot = crate::form::F32_FORM;
                }
            }
            _ => {}
        }
    }
    forms
}

/// Resolves quantized kept cache form for `int4` or `nvfp4`.
pub(super) fn kept_quant(
    plan: &super::own::MlaInt4Plan,
    k: u32,
    kept: &'static dyn Load,
) -> &'static dyn Load {
    let gqa_w = plan.gqa_kept.get(k as usize).copied().unwrap_or(0) as usize;
    if kept.name() == "nvfp4" {
        if gqa_w != 0 {
            crate::form::NVFP4_G16_FORM
        } else if plan.has_gqa_16 {
            crate::form::FP8_FORM
        } else {
            kept
        }
    } else {
        match plan.mla_kept.get(k as usize).copied().unwrap_or(0) as usize {
            tessera_mem::form::MLA_WIDTH => crate::form::INT4_FORM,
            tessera_mem::form::MLA_LATENT => tessera_codegen::form::INT4_512_FORM,
            _ if gqa_w != 0 && gqa_w.is_multiple_of(32) => crate::form::INT4_G32_FORM,
            _ if plan.has_mla_kept || plan.has_gqa_32 => crate::form::FP8_FORM,
            _ => crate::form::INT4_FORM,
        }
    }
}

/// Whether `op` carries float elements unchanged without arithmetic.
fn exact_carry(op: &Op) -> bool {
    match op {
        Op::View(_) | Op::Select(Select::Take | Select::Gather) => true,
        Op::Row(r) => !r.0.is_empty() && r.0.iter().all(copy_stage),
        _ => false,
    }
}

/// Args whose exact values `n` carries: views carry all.
fn carried(n: &Node) -> &[NodeId] {
    match n.op {
        Op::View(_) => &n.args,
        _ => &n.args[..n.args.len().min(1)],
    }
}

/// Float nodes carrying integer round-trips that must stay f32.
pub(super) fn exact_f32(g: &Graph) -> Vec<bool> {
    let len = g.nodes.len();
    let mut fwd = vec![false; len];
    for (i, n) in g.nodes.iter().enumerate() {
        if n.op == Op::Cast(tessera_graph::DType::F32)
            && n.args
                .first()
                .is_some_and(|a| !g.nodes[a.0 as usize].ty.dtype.is_float())
        {
            fwd[i] = true;
            continue;
        }
        if !n.ty.dtype.is_float() || !exact_carry(&n.op) {
            continue;
        }
        fwd[i] = carried(n).iter().any(|a| fwd[a.0 as usize]);
    }
    let mut bwd = vec![false; len];
    for (i, n) in g.nodes.iter().enumerate().rev() {
        if let Op::Cast(to) = n.op
            && !to.is_float()
            && let Some(a) = n.args.first()
        {
            bwd[a.0 as usize] = true;
            continue;
        }
        if !bwd[i] || !n.ty.dtype.is_float() || !exact_carry(&n.op) {
            continue;
        }
        for a in carried(n) {
            bwd[a.0 as usize] = true;
        }
    }
    let mut out: Vec<bool> = (0..len).map(|i| fwd[i] && bwd[i]).collect();
    for (i, n) in g.nodes.iter().enumerate() {
        if !matches!(&n.op, Op::Row(r) if r.0.as_slice() == [Stage::Min(1.0)]) {
            continue;
        }
        let d = n.args[0].0 as usize;
        if fwd[d] {
            (out[d], out[i]) = (true, true);
        } else if let Op::Row(dr) = &g.nodes[d].op
            && dr.0.as_slice() == [Stage::Mul]
            && g.nodes[d].args == [g.nodes[d].args[0]; 2]
            && let s = g.nodes[d].args[0].0 as usize
            && matches!(&g.nodes[s].op, Op::Row(sr) if matches!(sr.0.as_slice(), [Stage::Shift(_)]))
            && let c = g.nodes[s].args[0].0 as usize
            && fwd[c]
        {
            (out[c], out[s], out[d], out[i]) = (true, true, true, true);
        }
    }
    out
}

/// Nodes owned by `entry`, for append-only entries without outputs.
pub(super) fn entry_owned(g: &Graph, entry: usize) -> Vec<bool> {
    let mut owned = vec![false; g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        owned[i] = match n.op {
            Op::Input { entry: en, .. } => en as usize == entry,
            _ => n.args.iter().any(|a| owned[a.0 as usize]),
        };
    }
    owned
}

/// Enforces block alignment, falling back to F32 on misaligned splits.
pub(super) fn fit_align(
    mut form: &'static dyn Load,
    shape: &[usize],
    split: bool,
    is_float: bool,
    node: usize,
) -> Result<&'static dyn Load, Error> {
    let ok = |x: &dyn Load| shape.last().is_none_or(|k| k.is_multiple_of(x.align()));
    if split && is_float && form.align() > 1 && !ok(form) {
        form = F32_FORM;
    }
    check_align(node, shape, form)?;
    Ok(form)
}

/// Updates stage `(shape, extents)` across a crossing stage.
fn advance_stage(
    stage: &Stage,
    cur: (&mut Vec<usize>, &mut Vec<Extent>),
    out: (&[usize], &[Extent]),
    full_row: Option<Extent>,
    (n, parts, rank): (&Node, &Parts, u32),
) -> Result<(), Error> {
    if cur.0.is_empty() || out.0.is_empty() {
        return Ok(());
    }
    match stage {
        Stage::AllGather => {
            let (ci, oi) = (cur.0.len() - 1, out.0.len() - 1);
            (cur.0[ci], cur.1[ci]) = (out.0[oi], out.1[oi]);
        }
        Stage::ReduceScatter => {
            let (_, cnt) = parts.rows(cur.0[0], rank as usize);
            if cur.1[0] != Extent::Fixed(cur.0[0]) || cnt == 0 {
                return Err(Size::Split {
                    axis: 0,
                    shape: n.ty.shape.clone(),
                    parts: parts.clone(),
                }
                .into());
            }
            (cur.0[0], cur.1[0]) = (cnt, Extent::Fixed(cnt));
        }
        Stage::GatherRows => {
            let row = full_row.unwrap_or(out.1[0]);
            (cur.0[0], cur.1[0]) = (row.most(), row);
        }
        _ => {}
    }
    Ok(())
}

/// Lowers a graph `Op::Row` node into per-stage tree nodes.
#[allow(clippy::too_many_arguments, reason = "row lowering context")]
pub(super) fn lower_row(
    tree: &mut Tree<'_>,
    g: &Graph,
    i: usize,
    r: &Row,
    args: &[T],
    (shape, extents): (&[usize], &[Extent]),
    full_row: Option<Extent>,
    (pins, role, role_clash, keep_from, exact, in_moe): (
        &Pins,
        Option<Role>,
        bool,
        Option<usize>,
        bool,
        bool,
    ),
    sliced: &mut HashMap<(T, usize, usize), T>,
) -> Result<T, Error> {
    let n = &g.nodes[i];
    let from = NodeId(i as u32);
    let ranks = tree.parts.ranks();
    let mut cur = args[0];
    let mut rest = n.args[1..].iter().copied().zip(args[1..].iter().copied());
    let crossing = |s: &Stage| s.facts().lower == Lower::Crossing;
    let stages: Vec<(usize, &Stage)> =
        r.0.iter()
            .enumerate()
            .filter(|(_, s)| ranks > 1 || !crossing(s))
            .collect();
    let wired = n.numerics.and_then(|num| num.wire).is_some();
    let needs_wire = stages
        .iter()
        .any(|(_, s)| matches!(s, Stage::AllReduce | Stage::ReduceScatter));
    if needs_wire && !wired {
        return Err(Unsupported::Wire { node: i }.into());
    }
    let (mut cur_sh, mut cur_ex) = (
        tree.node(args[0]).shape.clone(),
        tree.node(args[0]).extents.clone(),
    );
    let mut stage_split = matches!(g.node(n.args[0]).ty.placement, Placement::Split { .. });
    let mut cur_owned = g.node(n.args[0]).ty.placement == Placement::Owned { axis: 0 };
    let last_emit = stages
        .iter()
        .rposition(|(_, s)| !matches!(s, Stage::OwnRows));
    for (idx, (orig_idx, stage)) in stages.into_iter().enumerate() {
        if matches!(stage, Stage::OwnRows) {
            cur = own::slice_axis0(tree, cur, sliced);
            cur_sh = tree.node(cur).shape.clone();
            cur_ex = tree.node(cur).extents.clone();
            cur_owned = ranks > 1;
            continue;
        }
        advance_stage(
            stage,
            (&mut cur_sh, &mut cur_ex),
            (shape, extents),
            full_row,
            (n, &tree.parts, tree.rank),
        )?;
        match stage {
            Stage::ReduceScatter => cur_owned = ranks > 1,
            Stage::GatherRows => cur_owned = false,
            _ => {}
        }
        let op_pair = (stage.operands() == 1).then(|| rest.next()).flatten();
        let op_split = op_pair
            .is_some_and(|(ga, _)| matches!(g.node(ga).ty.placement, Placement::Split { .. }));
        stage_split = (stage_split || op_split)
            && !matches!(
                stage,
                Stage::AllGather | Stage::AllReduce | Stage::GatherRows
            );
        let op_t = align_owned_op(
            tree,
            g,
            n,
            stage,
            full_row,
            &mut cur,
            &mut cur_sh,
            &mut cur_ex,
            &mut cur_owned,
            op_pair,
            sliced,
        );
        let stage_args = [cur].into_iter().chain(op_t).collect();
        let is_last = Some(idx) == last_emit;
        let stage_role = is_last.then_some(role).flatten();
        let masked = keep_from.is_some_and(|k| orig_idx >= k);
        let keep_f32 = masked || (is_last && role_clash);
        let moe_stage = in_moe
            && !(matches!(stage, Stage::Add)
                && (is_moe_mix(tree, cur) || op_t.is_some_and(|t| is_moe_mix(tree, t))));
        let stage_form = match n.ty.dtype.is_float() {
            true if exact
                || keep_f32
                || (crossing(stage)
                    && stage_role.is_none()
                    && tree.node(cur).form.name() != "bf16") =>
            {
                F32_FORM
            }
            true => pinned_form(pins, &n.op, Some(stage), stage_role, moe_stage),
            false => tessera_codegen::form::of(n.ty.dtype),
        };
        let stage_form = fit_align(stage_form, &cur_sh, stage_split, n.ty.dtype.is_float(), i)?;
        let node = TreeNode::new(
            Term::Stage(stage.clone()),
            stage_args,
            (cur_sh.clone(), cur_ex.clone()),
            stage_form,
            from,
        );
        cur = tree.add(node, None);
        if masked && matches!(stage, Stage::GatherRows) {
            tree.f32_wires.push(cur);
        }
    }
    Ok(cur)
}

/// Aligns row-stage operands to current axis-0 ownership.
#[allow(clippy::too_many_arguments, reason = "stage operand alignment state")]
fn align_owned_op(
    tree: &mut Tree<'_>,
    g: &Graph,
    n: &Node,
    stage: &Stage,
    full_row: Option<Extent>,
    cur: &mut T,
    cur_sh: &mut Vec<usize>,
    cur_ex: &mut Vec<Extent>,
    cur_owned: &mut bool,
    op_pair: Option<(NodeId, T)>,
    sliced: &mut HashMap<(T, usize, usize), T>,
) -> Option<T> {
    let (ga, mut ta) = op_pair?;
    if tree.parts.ranks() <= 1 {
        return Some(ta);
    }
    let op_ty = &g.node(ga).ty;
    let has_row = matches!(stage.facts().operand, Takes::Positions | Takes::Axes)
        || op_ty.shape.0.len() == cur_sh.len();
    let same_lead = tree.node(ta).extents.first() == full_row.as_ref();
    if *cur_owned {
        if op_ty.placement == Placement::Replicated && has_row && same_lead {
            ta = own::slice_axis0(tree, ta, sliced);
        }
    } else if op_ty.placement == (Placement::Owned { axis: 0 })
        && cur_sh.len() == n.ty.shape.0.len()
    {
        *cur = own::slice_axis0(tree, *cur, sliced);
        *cur_sh = tree.node(*cur).shape.clone();
        *cur_ex = tree.node(*cur).extents.clone();
        *cur_owned = true;
    }
    Some(ta)
}

/// Sliding-window span for a pure bounded-window append, if any.
fn ring_append_window(g: &Graph, op: &Op) -> Option<usize> {
    let Op::Append(index) = *op else { return None };
    let mut max_back: Option<usize> = None;
    for n in &g.nodes {
        for (pos, a) in n.args.iter().enumerate() {
            if g.nodes[a.0 as usize].op == Op::Append(index) {
                let b = own::ring_read_back(&n.op, pos)?;
                max_back = Some(max_back.map_or(b, |m| m.max(b)));
            }
        }
    }
    Some(max_back? + 1)
}

/// Kept-mutating nodes in `full` that are not pure sliding-ring appends.
pub(super) fn early_keeps(g: &Graph, full: &[bool]) -> Vec<usize> {
    (0..g.nodes.len())
        .filter(|&i| {
            full[i] && g.nodes[i].op.keeps() && ring_append_window(g, &g.nodes[i].op).is_none()
        })
        .collect()
}

/// Full-depth tail tokens required before `Wants::EARLY` is exact.
pub fn yoco_tail(g: &Graph, entry: usize) -> usize {
    let Some(e) = g.entries.get(entry) else {
        return 0;
    };
    let all: Vec<usize> = e.outputs.iter().map(|o| o.node.0 as usize).collect();
    let full = if all.is_empty() {
        entry_owned(g, entry)
    } else {
        super::needed(g, &all)
    };
    let roots = early_keeps(g, &full);
    if roots.is_empty() {
        return 0;
    }
    let early = super::needed(g, &roots);
    let (mut tail, mut omitted) = (0usize, false);
    for i in 0..g.nodes.len() {
        if !full[i] || early[i] || !g.nodes[i].op.keeps() {
            continue;
        }
        let Some(w) = ring_append_window(g, &g.nodes[i].op) else {
            return 0;
        };
        tail = tail.saturating_add(w.saturating_sub(1));
        omitted = true;
    }
    if omitted { tail.saturating_add(1) } else { 0 }
}

/// Whether `t` is a routed MoE `Op::Mix` through view wrappers.
fn is_moe_mix(tree: &Tree, mut t: T) -> bool {
    loop {
        match tree.node(t).term {
            Term::Op(Op::Mix(_)) => return true,
            Term::Op(Op::View(View::Slice { .. } | View::Reshape(_))) => t = tree.node(t).args[0],
            _ => return false,
        }
    }
}

/// Roots inside a cover at `t`. `None` if one leaks.
pub(super) fn absorbs(tree: &Tree, t: T, reads: &[T], writes: &[T]) -> Option<Vec<T>> {
    Some(
        absorbs_shares(tree, t, reads, writes)?
            .into_iter()
            .filter_map(|(r, u, n)| (u == n).then_some(r))
            .collect(),
    )
}

/// Roots inside a cover with `(used, total)` shares.
pub(super) fn absorbs_shares(
    tree: &Tree,
    t: T,
    reads: &[T],
    writes: &[T],
) -> Option<Vec<(T, usize, usize)>> {
    let args = &tree.node(t).args;
    if writes.is_empty() && args.iter().all(|a| tree.leaf(*a) || reads.contains(a)) {
        return Some(Vec::new());
    }
    if writes.iter().any(|w| *w != t && w.0 >= t.0) {
        return None;
    }
    let inside = tree.inside_with(t, reads, writes);
    let (mut absorbed, mut kept) = (Vec::new(), Vec::new());
    for n in inside.iter().copied().rev().filter(|&n| n != t) {
        let us = tree.users(n);
        if writes.contains(&n) {
            let early = |u: &T| u.0 > n.0 && u.0 < t.0 && (!inside.contains(u) || kept.contains(u));
            let is_map = |u: T| matches!(&tree.node(u).term, Term::Stage(s) if super::map_stage(s).is_some());
            let ch = |&u: &T| u.0 > t.0 && tree.node(u).args.contains(&t) && is_map(u);
            if us.iter().any(early) || (tree.joins(n) && us.iter().any(ch)) {
                return None;
            }
            absorbed.push((n, 1, 1));
            continue;
        }
        let ok = |m: &&T| !kept.contains(m) && inside.contains(m);
        let is_gr = matches!(tree.node(n).term, Term::Stage(Stage::GatherRows));
        let view = is_gr
            || matches!(
                tree.node(n).term,
                Term::Op(Op::View(View::Expand { .. } | View::Reshape(_)))
            );
        let (used, total) = (
            us.iter().filter(ok).count(),
            tree.readers[n.0 as usize] as usize,
        );
        if used == total {
            absorbed.extend(tree.root(n).then_some((n, 1, 1)));
        } else if !tree.output(n) && view {
            kept.push(n);
            if is_gr && tree.root(n) && used > 0 {
                absorbed.push((n, used, total));
            }
        } else {
            return None;
        }
    }
    absorbed.reverse();
    Some(absorbed)
}

/// Builds CSR offsets and targets mapping nodes to direct consumers.
pub(super) fn build_users(nodes: &[super::Node], counts: &[u32]) -> (Vec<u32>, Vec<T>) {
    let mut off = Vec::with_capacity(nodes.len() + 1);
    off.push(0);
    for &c in counts {
        off.push(off[off.len() - 1] + c);
    }
    let (mut cur, mut dst) = (off.clone(), vec![T(0); *off.last().unwrap() as usize]);
    for (i, n) in nodes.iter().enumerate() {
        for a in &n.args {
            let s = &mut cur[a.0 as usize];
            (dst[*s as usize], *s) = (T(i as u32), *s + 1);
        }
    }
    (off, dst)
}

/// Resolves view forms across coalesced `AllGather` boundaries.
pub(super) fn gather_view_form(
    tree: &Tree<'_>,
    op: &Op,
    pl: Placement,
    args: &[T],
    role: Option<Role>,
) -> Option<&'static dyn Load> {
    let n0 = tree.node(*args.first()?);
    match op {
        Op::View(View::Concat) if matches!(pl, Placement::Partial | Placement::Split { .. }) => {
            let same = |&a| tree.node(a).form.name() == n0.form.name();
            Some(if args.iter().all(same) {
                n0.form
            } else {
                F32_FORM
            })
        }
        Op::View(View::Permute(_)) if matches!(pl, Placement::Split { .. }) => Some(n0.form),
        Op::View(View::Slice { start, .. }) if role.is_none() => match n0.term {
            Term::Stage(Stage::AllReduce) => Some(n0.form),
            Term::Stage(Stage::AllGather) => {
                let p = tree.node(n0.args[0]);
                let c = matches!(p.term, Term::Op(Op::View(View::Permute(_))))
                    .then(|| tree.node(p.args[0]))
                    .filter(|c| c.term == Term::Op(Op::View(View::Concat)) && c.args.len() == 2)?;
                tree.eval(start)
                    .map(|o| tree.node(c.args[usize::from(o != 0)]).form)
            }
            _ => None,
        },
        Op::View(View::Permute(_))
            if role.is_none()
                && matches!(n0.term, Term::Op(Op::View(View::Slice { .. })))
                && tree.node(n0.args[0]).term == Term::Stage(Stage::AllGather) =>
        {
            Some(n0.form)
        }
        _ => None,
    }
}
