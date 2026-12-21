//! Fused QSA indexer Q norm + RoPE and K paged scatter.

use super::{
    KvNormScatter, NormMatch, ROPE_ADJ, ROPE_HALF, ROPE_NONE, RopeMatch, Tune, WIDE, match_norm,
    match_rope, peel_reshapes,
};
use tessera_codegen::kept::Layout;
use tessera_graph::{DType, Op, Pairs, View};
use tessera_lower::form::{F32_FORM, Load as Stored, plain, writable};
use tessera_lower::{Draft, Read, T, Term, Tree};

pub(super) struct ResolvedRope {
    pub mode: u32,
    pub xor: u32,
    pub theta: f32,
    pub turned: usize,
    pub rotary_width: usize,
    pub mrope: Option<(T, usize, usize)>,
}

pub(super) fn resolve_rope(
    rope: Option<RopeMatch>,
    head_width: usize,
    lane_cap: usize,
    chunks: u32,
    lanes: usize,
) -> Option<ResolvedRope> {
    match rope {
        None => Some(ResolvedRope {
            mode: ROPE_NONE,
            xor: 0,
            theta: 10_000.0,
            turned: head_width / 2,
            rotary_width: head_width,
            mrope: None,
        }),
        Some(rm) if rm.input_width != head_width => None,
        Some(rm) if rm.pairs == Pairs::Adjacent && rm.mrope.is_none() && chunks > 0 => {
            let rot_w = rm.rotary_width.unwrap_or(head_width);
            Some(ResolvedRope {
                mode: ROPE_ADJ,
                xor: 0,
                theta: rm.theta,
                turned: rm.turned.map_or(rot_w / 2, |v| v as usize),
                rotary_width: rot_w,
                mrope: None,
            })
        }
        Some(rm) if rm.pairs == Pairs::Halves && chunks > 0 && lanes == 32 => {
            let rot_w = rm.rotary_width.unwrap_or(head_width);
            let turned = rm.turned.map_or(rot_w / 2, |v| v as usize);
            let xor = if rot_w <= lane_cap {
                if !rot_w.is_multiple_of(8) || !(rot_w / 8).is_power_of_two() {
                    return None;
                }
                (rot_w / 8) as u32
            } else if chunks >= 2 && rot_w == lane_cap * 2 && rm.mrope.is_none() {
                if chunks == 4 { 32 } else { 0 }
            } else if chunks == 4 && rot_w == lane_cap * 4 && rm.mrope.is_none() {
                0
            } else {
                return None;
            };
            Some(ResolvedRope {
                mode: ROPE_HALF,
                xor,
                theta: rm.theta,
                turned,
                rotary_width: rot_w,
                mrope: rm.mrope,
            })
        }
        Some(_) => None,
    }
}

pub(super) fn float_ok(d: DType) -> bool {
    matches!(d, DType::F32 | DType::Bf16 | DType::F16 | DType::Fp8)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_scatter(
    tree: &Tree,
    require_cached: bool,
    tok_rows: usize,
    heads: usize,
    total_width: usize,
    slots_n: usize,
    context: usize,
    index: u32,
    kept: &'static dyn Layout,
    nm: &NormMatch,
    rope: Option<RopeMatch>,
    x_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
    q_form: &'static dyn Stored,
    base_reads: [T; 3],
) -> Option<(KvNormScatter, Vec<Read>)> {
    let head_width = nm.head_width;
    let w_form = match nm.weight {
        Some(w_id) => {
            let wn = tree.node(w_id);
            if tree.elements(w_id) != head_width || !float_ok(wn.form.dtype()) {
                return None;
            }
            plain(wn.form)
        }
        None => F32_FORM,
    };
    let cap = Tune::at(&tree.knobs, crate::plan_target(tree, tok_rows)).vec();
    let vec = if cap < WIDE as usize { 1 } else { WIDE };
    let lane_cap = tree.lanes * WIDE as usize;
    let chunks = if vec != WIDE {
        0u32
    } else if head_width <= lane_cap {
        1
    } else if head_width <= lane_cap * 2 {
        2
    } else if head_width <= lane_cap * 4 {
        4
    } else {
        0
    };
    let is_int4 = out_form.name() == "int4_g32";
    let is_nvfp4 = out_form.name() == "nvfp4_g16";
    if (require_cached || is_int4 || is_nvfp4) && chunks == 0 {
        return None;
    }
    if is_int4 && (tree.lanes != 32 || !head_width.is_multiple_of(32)) {
        return None;
    }
    if is_nvfp4 && (!matches!(tree.lanes, 32 | 64) || !head_width.is_multiple_of(16)) {
        return None;
    }
    let rr = resolve_rope(rope, head_width, lane_cap, chunks, tree.lanes)?;
    let (mrope_id, mrope_s1, mrope_s2) = match rr.mrope {
        Some((id, s1, s2)) => (Some(id), s1, s2),
        None => (None, 0, 0),
    };
    let k = KvNormScatter {
        vec,
        lanes: tree.lanes,
        tok_rows,
        heads,
        q_heads: 0,
        q_stride: head_width,
        q_row_stride: 0,
        v_row_stride: 0,
        v_offset: 0,
        k_plain: false,
        head_width,
        total_width,
        slots: slots_n,
        context,
        is_clip: nm.is_clip,
        weighted: nm.weight.is_some(),
        zero_centered: nm.zero_centered,
        mrope_s1,
        mrope_s2,
        rope_mode: rr.mode,
        rope_xor: rr.xor,
        rotary_width: rr.rotary_width,
        turned: rr.turned,
        threshold: nm.threshold,
        eps: nm.eps,
        q_scale: 1.0,
        theta: rr.theta,
        kept,
        sparse: tree.is_sparse_kept(index),
        hadamard: false,
        x_form,
        w_form,
        out_form,
        q_form,
    };
    let mut reads = vec![
        Read::Node(base_reads[0]),
        Read::Node(base_reads[1]),
        Read::Node(base_reads[2]),
    ];
    if let Some(mr_id) = mrope_id {
        reads.push(Read::Node(mr_id));
    }
    if let Some(w_id) = nm.weight {
        reads.push(Read::Node(w_id));
    }
    Some((k, reads))
}

fn slice_parts(tree: &Tree, raw: T) -> Option<(T, usize, usize, usize)> {
    let t = peel_reshapes(tree, raw);
    if tree.leaf(t) {
        return None;
    }
    let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(t).term else {
        return None;
    };
    let src = tree.node(t).args[0];
    let src_shape = &tree.node(src).shape;
    if (*axis as usize) + 1 != src_shape.len() {
        return None;
    }
    let stride = *src_shape.last()?;
    let offset = usize::try_from(tree.eval(start)?).ok()?;
    let width = *tree.node(t).shape.last()?;
    Some((peel_reshapes(tree, src), stride, offset, width))
}

pub(super) fn find_qsa_qk_site(tree: &Tree, at: T) -> Option<Draft> {
    let node = tree.node(at);
    let Term::Op(Op::Append(index)) = node.term else {
        return None;
    };
    let (_, kept, context) = tree.kept_layout(index)?;
    let [k_raw, slots, positions] = node.args[..] else {
        return None;
    };
    if tree.node(slots).form.dtype() != DType::U32
        || tree.node(positions).form.dtype() != DType::U32
    {
        return None;
    }
    let tok_rows = tree.elements(slots);
    if tok_rows == 0 || tree.elements(positions) != tok_rows {
        return None;
    }
    let end = (at.0 + 64).min(tree.len() as u32);
    let q_out = ((at.0 + 1)..end).map(T).find_map(|u| {
        let n = tree.node(u);
        matches!(n.term, Term::Op(Op::Qsa(_)))
            .then(|| (n.args.len() >= 2 && n.args[1] == at).then_some(n.args[0]))
            .flatten()
    })?;
    if q_out.0 >= at.0 {
        return None;
    }
    let (qk, in_stride, v_offset, k_slice_w) = slice_parts(tree, k_raw)?;
    let total_width: usize = node.shape[2..].iter().product();
    if k_slice_w != total_width
        || v_offset.checked_add(total_width)? > in_stride
        || tree.elements(qk) != tok_rows * in_stride
    {
        return None;
    }
    let (q_norm_id, rope) = match_rope(tree, q_out, positions, tok_rows);
    let q_nm = match_norm(tree, q_norm_id, false)?;
    let head_width = q_nm.head_width;
    if head_width == 0
        || !head_width.is_multiple_of(WIDE as usize)
        || !in_stride.is_multiple_of(WIDE as usize)
        || !v_offset.is_multiple_of(WIDE as usize)
        || total_width == 0
        || !total_width.is_multiple_of(head_width)
    {
        return None;
    }
    let heads = total_width / head_width;
    let q_elems = tree.elements(q_out);
    let unit = tok_rows * head_width;
    if q_elems == 0 || !q_elems.is_multiple_of(unit) {
        return None;
    }
    let q_heads = q_elems / unit;
    let (q_src, q_row_stride, q_off, q_slice_w) = slice_parts(tree, q_nm.input)?;
    if q_src != qk || q_row_stride != in_stride || q_off != 0 || q_slice_w != q_heads * head_width {
        return None;
    }
    let qk_node = tree.node(qk);
    let q_node = tree.node(q_out);
    if !float_ok(qk_node.form.dtype())
        || !float_ok(node.form.dtype())
        || !matches!(q_node.form.dtype(), DType::F32 | DType::Bf16 | DType::F16)
    {
        return None;
    }
    let (mut k, reads) = build_scatter(
        tree,
        true,
        tok_rows,
        heads,
        total_width,
        node.shape[0],
        context,
        index,
        kept,
        &q_nm,
        rope,
        plain(qk_node.form),
        writable(node.form),
        writable(q_node.form),
        [qk, slots, positions],
    )?;
    k.q_heads = q_heads;
    k.q_row_stride = in_stride;
    k.v_row_stride = in_stride;
    k.v_offset = v_offset;
    k.k_plain = true;
    let k_elems = tok_rows * total_width;
    Some(Draft::new(k, reads, k_elems).also(q_out, q_elems))
}
