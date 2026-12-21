//! Fused per-head norm, optional RoPE, and kept KV cache scatter.

mod kernel;
mod qsa_qk;

use kernel::{ROPE_ADJ, ROPE_HALF, ROPE_NONE, WIDE, kv_norm_scatter_ir};
use tessera_codegen::kept::{self, Layout};
use tessera_graph::{DType, Op, Order, Pairs, Stage, View};
use tessera_lower::form::{F32_FORM, Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
};

tessera_lower::knob_table! {
    kernel "kv_norm_scatter";
    vec = WIDE as usize, knob 1..=4;
}

/// Fused per-head norm, optional RoPE, and kept-cache scatter.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.qkv() {
        if self.rope_mode != ROPE_NONE {
            "qkv_rope_scatter"
        } else {
            "qkv_norm_scatter"
        }
    } else if self.is_clip {
        "l2_clip_scatter"
    } else if self.rope_mode != ROPE_NONE {
        "rms_rope_scatter"
    } else {
        "rms_scatter"
    },
    order = Order::PerConfig,
    sizes = [self.tok_rows, self.total_heads(), self.head_width],
    work = self.tok_rows * self.total_heads() * self.head_width,
    needs = Needs::lanes(self.lanes),
    accepts = norm_scatter_accepts,
    emits = form.name() == self.out_form.name(),
    emits_at = norm_scatter_emits_at,
    source = norm_scatter_source,
    launches = norm_scatter_launches,
    load = Some(norm_scatter_load(self)),
    load_key = self.cost_key(),
    unproven,
)]
pub(crate) struct KvNormScatter {
    pub lanes: usize,
    vec: u32,
    pub tok_rows: usize,
    pub heads: usize,
    pub q_heads: usize,
    pub q_stride: usize,
    pub q_row_stride: usize,
    pub v_row_stride: usize,
    pub v_offset: usize,
    pub k_plain: bool,
    pub head_width: usize,
    pub total_width: usize,
    pub slots: usize,
    pub context: usize,
    pub is_clip: bool,
    pub weighted: bool,
    pub zero_centered: bool,
    pub mrope_s1: usize,
    pub mrope_s2: usize,
    pub rope_mode: u32,
    pub rope_xor: u32,
    pub rotary_width: usize,
    pub turned: usize,
    pub threshold: f32,
    pub eps: f32,
    pub q_scale: f32,
    pub theta: f32,
    pub kept: &'static dyn Layout,
    pub sparse: bool,
    pub hadamard: bool,
    pub x_form: &'static dyn Stored,
    pub w_form: &'static dyn Stored,
    pub out_form: &'static dyn Stored,
    pub q_form: &'static dyn Stored,
}

impl KvNormScatter {
    fn qkv(&self) -> bool {
        self.q_heads > 0
    }

    fn has_mrope(&self) -> bool {
        self.mrope_s1 > 0 || self.mrope_s2 > 0
    }

    fn total_heads(&self) -> usize {
        if self.qkv() {
            if self.k_plain {
                self.q_heads + self.heads
            } else {
                self.q_heads + self.heads * 2
            }
        } else {
            self.heads
        }
    }

    fn chunks(&self) -> u32 {
        let cap = self.lanes * WIDE as usize;
        if self.vec != WIDE {
            0
        } else if self.head_width <= cap {
            1
        } else if self.head_width <= cap * 2 {
            2
        } else if self.head_width <= cap * 4 {
            4
        } else {
            0
        }
    }

    fn cost_key(&self) -> u64 {
        let base = tessera_lower::load_key((
            (
                self.tok_rows,
                self.total_width,
                self.heads,
                self.q_heads,
                self.q_stride,
                self.head_width,
                self.is_clip,
                self.weighted,
                self.zero_centered,
                self.rope_mode,
            ),
            (
                self.has_mrope(),
                self.hadamard,
                self.kept.name(),
                self.x_form.name(),
                self.w_form.name(),
                self.out_form.name(),
                self.q_form.name(),
            ),
        ));
        if self.vec == WIDE && self.rope_mode == ROPE_NONE && !self.k_plain {
            base
        } else {
            tessera_lower::load_key((
                (
                    base,
                    self.vec,
                    self.rope_xor,
                    self.rotary_width,
                    self.turned,
                ),
                (
                    self.mrope_s1,
                    self.mrope_s2,
                    self.theta.to_bits(),
                    self.k_plain,
                    self.q_row_stride,
                    self.v_row_stride,
                    self.v_offset,
                ),
            ))
        }
    }

    fn cached(&self) -> bool {
        self.chunks() > 0
    }

    fn head_rows(&self) -> usize {
        self.tok_rows * self.total_heads()
    }
}

fn norm_scatter_accepts(k: &KvNormScatter, input: usize, form: &dyn Stored) -> bool {
    let mr = usize::from(k.has_mrope());
    let w_idx = if k.weighted { Some(3 + mr) } else { None };
    let q_base = 3 + mr + usize::from(k.weighted);
    match input {
        0 => form.name() == k.x_form.name(),
        1 | 2 => !form.narrow(),
        3 if k.has_mrope() => !form.narrow(),
        i if Some(i) == w_idx => form.name() == k.w_form.name(),
        i if k.qkv() && (i == q_base || i == q_base + 1) => form.name() == k.x_form.name(),
        i if k.qkv() && k.weighted && i == q_base + 2 => form.name() == k.w_form.name(),
        _ => false,
    }
}

fn norm_scatter_emits_at(k: &KvNormScatter, output: usize, form: &dyn Stored) -> bool {
    match output {
        0 => form.name() == k.out_form.name(),
        1 if k.k_plain => form.name() == k.q_form.name(),
        1 => form.name() == k.out_form.name(),
        2 if k.qkv() && !k.k_plain => form.name() == k.q_form.name(),
        _ => false,
    }
}

fn norm_scatter_body(k: &KvNormScatter) -> tessera_codegen::ir::Body {
    let lanes = k.lanes as u32;
    let qkv = k.qkv();
    let has_mrope = k.has_mrope();
    let out_quant: u32 = match k.out_form.name() {
        "int4_g32" => 1,
        "nvfp4_g16" => 2,
        _ => 0,
    };
    let ir_out = if out_quant != 0 { F32_FORM } else { k.out_form };
    macro_rules! call_ir {
        ($w:expr, $c:expr) => {
            kv_norm_scatter_ir::<$w, $c>(
                lanes,
                k.is_clip,
                k.weighted,
                k.zero_centered,
                has_mrope,
                qkv,
                k.k_plain,
                k.rope_mode,
                k.rope_xor,
                out_quant,
                k.hadamard,
                k.x_form,
                k.w_form,
                ir_out,
                k.q_form,
            )
        };
    }
    let mut raw = match (k.vec, k.chunks()) {
        (1, _) => call_ir!(1, 0),
        (_, 1) => call_ir!(WIDE, 1),
        (_, 2) => call_ir!(WIDE, 2),
        (_, 4) => call_ir!(WIDE, 4),
        (_, _) => call_ir!(WIDE, 0),
    };
    if out_quant != 0 {
        raw.params.retain(|p| !matches!(p.name(), "out" | "k_out"));
    } else {
        raw.params
            .retain(|p| !matches!(p.name(), "out_b" | "k_out_b"));
    }
    if !has_mrope {
        raw.params
            .retain(|p| !matches!(p.name(), "mrope" | "mrope_s1" | "mrope_s2"));
    }
    if !k.weighted {
        raw.params.retain(|p| !matches!(p.name(), "w" | "q_w"));
    }
    if !qkv {
        raw.params.retain(|p| {
            !matches!(
                p.name(),
                "q_in" | "v_in" | "q_w" | "k_out" | "k_out_b" | "q_out" | "q_heads" | "q_stride"
                    | "q_scale"
            )
        });
    }
    if k.k_plain {
        raw.params
            .retain(|p| !matches!(p.name(), "x" | "w" | "k_out" | "k_out_b"));
    } else {
        raw.params
            .retain(|p| !matches!(p.name(), "q_row_stride" | "v_row_stride" | "v_offset"));
    }
    kept::attach(raw, k.kept)
}

fn norm_scatter_source(k: &KvNormScatter) -> Source {
    let body = norm_scatter_body(k);
    let r = ["rms", "rope_adj", "rope_half"][(k.rope_mode as usize).min(2)];
    let p = if k.k_plain {
        "qk_"
    } else if k.qkv() {
        "qkv_"
    } else {
        ""
    };
    let kind = if k.is_clip {
        "l2_clip".into()
    } else if p.is_empty() && k.rope_mode != ROPE_NONE {
        format!("rms_{r}")
    } else {
        format!("{p}{r}")
    };
    let c = match (k.vec, k.chunks()) {
        (1, _) => "_v1",
        (_, 1) => "_c1",
        (_, 2) => "_c2",
        (_, 4) => "_c4",
        _ => "",
    };
    let z_tag = if k.zero_centered { "_zc" } else { "" };
    let m_tag = if k.has_mrope() { "_mr" } else { "" };
    let h_tag = if k.hadamard { "_wht" } else { "" };
    let mut entry = format!("plan_{kind}_scatter_{}{c}{z_tag}{m_tag}", k.kept.name());
    if k.rope_mode == ROPE_HALF && k.rope_xor != 16 {
        entry.push_str(&format!("_rx{}", k.rope_xor));
    }
    if k.weighted {
        entry.push_str(&format!("_w{}", k.w_form.name()));
    }
    entry.push_str(&format!(
        "{h_tag}_{}_{}",
        k.x_form.name(),
        k.out_form.name()
    ));
    if k.qkv() {
        entry.push_str(&format!("_q{}_v2", k.q_form.name()));
    }
    Source::named(body, entry)
}

fn norm_scatter_launches(k: &KvNormScatter, step: &Step) -> Vec<Launch> {
    let mut args = if k.k_plain {
        vec![step.read(1), step.read(2)]
    } else {
        vec![step.read(0), step.read(1), step.read(2)]
    };
    let mut next_r = 3;
    if k.has_mrope() {
        args.push(step.read(next_r));
        next_r += 1;
    }
    if k.k_plain {
        args.push(step.read(0));
        args.push(step.read(0));
        if k.weighted {
            args.push(step.read(next_r));
        }
        args.push(step.out());
        args.push(step.out_at(1));
    } else {
        if k.weighted {
            args.push(step.read(next_r));
            next_r += 1;
        }
        if k.qkv() {
            args.push(step.read(next_r));
            args.push(step.read(next_r + 1));
            if k.weighted {
                args.push(step.read(next_r + 2));
            }
        }
        args.push(step.out());
        if k.qkv() {
            args.push(step.out_at(1));
            args.push(step.out_at(2));
        }
    }
    args.extend(step.kept_for(k.kept, !k.sparse));
    args.push(Arg::count(k.head_rows()));
    args.push(Arg::count(k.heads));
    if k.qkv() {
        args.push(Arg::count(k.q_heads));
        args.push(Arg::count(k.q_stride));
    }
    if k.k_plain {
        args.push(Arg::count(k.q_row_stride));
        args.push(Arg::count(k.v_row_stride));
        args.push(Arg::count(k.v_offset));
    }
    args.extend([k.head_width, k.total_width, k.turned].map(Arg::count));
    if k.has_mrope() {
        args.push(Arg::count(k.mrope_s1));
        args.push(Arg::count(k.mrope_s2));
    }
    args.push(Arg::value(&k.threshold));
    args.push(Arg::value(&k.eps));
    let step_ln = -2.0f32 * k.theta.ln() / k.rotary_width as f32;
    args.push(Arg::value(&step_ln));
    if k.qkv() {
        args.push(Arg::value(&k.q_scale));
    }
    let kept_vals = k.kept.values(k.slots, k.context);
    args.extend(kept_vals.into_iter().map(|v| Arg::count(v as usize)));
    vec![Launch {
        args,
        shape: Shape::Line(k.head_rows() * k.lanes),
    }]
}

fn norm_scatter_load(k: &KvNormScatter) -> Load {
    let body = norm_scatter_body(k);
    let kv_elems = k.tok_rows * k.total_width;
    let q_elems = k.tok_rows * k.q_heads * k.head_width;
    let x_bytes = k.x_form.bytes(kv_elems) as f64;
    let mut reads = if k.k_plain {
        vec![k.x_form.bytes(q_elems) as f64, x_bytes]
    } else if k.qkv() {
        vec![k.x_form.bytes(q_elems) as f64, x_bytes, x_bytes]
    } else if k.cached() {
        vec![x_bytes]
    } else {
        vec![x_bytes, x_bytes]
    };
    if k.weighted {
        let wb = k.w_form.bytes(k.head_width) as f64;
        reads.push(if k.qkv() && !k.k_plain { 2.0 * wb } else { wb });
    }
    reads.push((8 * k.tok_rows) as f64);
    let written = if k.k_plain {
        (k.out_form.bytes(kv_elems) + k.q_form.bytes(q_elems)) as f64
    } else if k.qkv() {
        (2 * k.out_form.bytes(kv_elems) + k.q_form.bytes(q_elems)) as f64
    } else {
        k.out_form.bytes(kv_elems) as f64
    };
    Load {
        threads: k.head_rows() * k.lanes,
        group: 256,
        trips: k.head_width.div_ceil(k.lanes * k.vec as usize) as f64,
        trip: body.trip(),
        reads,
        written,
        flight: 16.0,
        ..Load::default()
    }
}

fn peel_reshapes(tree: &Tree, mut t: T) -> T {
    while !tree.root(t) && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        t = tree.node(t).args[0];
    }
    t
}

fn peel_scale(tree: &Tree, raw: T, require_inner: bool) -> (T, f32) {
    let t = peel_reshapes(tree, raw);
    if !tree.leaf(t)
        && (!require_inner || !tree.root(t))
        && let Term::Stage(Stage::Scale(s)) = tree.node(t).term
        && s.is_finite()
    {
        let inner = peel_reshapes(tree, tree.node(t).args[0]);
        if !tree.root(inner) {
            return (inner, s);
        }
    }
    (raw, 1.0)
}

fn peel_hadamard(tree: &Tree, raw: T, require_inner: bool) -> (T, bool) {
    let t = peel_reshapes(tree, raw);
    if !tree.leaf(t)
        && (!require_inner || !tree.root(t))
        && tree.node(t).term == Term::Stage(Stage::Hadamard { block: 128 })
    {
        (tree.node(t).args[0], true)
    } else {
        (raw, false)
    }
}

struct NormMatch {
    is_clip: bool,
    threshold: f32,
    eps: f32,
    weight: Option<T>,
    zero_centered: bool,
    input: T,
    head_width: usize,
}

struct RopeMatch {
    theta: f32,
    pairs: Pairs,
    turned: Option<u32>,
    rotary_width: Option<usize>,
    input_width: usize,
    mrope: Option<(T, usize, usize)>,
}

fn match_rope_stage(tree: &Tree, id: T, positions: T, tok_rows: usize) -> Option<(T, RopeMatch)> {
    let n = tree.node(id);
    if n.args.len() != 2 {
        return None;
    }
    match n.term {
        Term::Stage(Stage::Rope {
            theta,
            pairs,
            turned,
        }) if n.args[1] == positions => Some((
            n.args[0],
            RopeMatch {
                theta,
                pairs,
                turned,
                rotary_width: None,
                input_width: *n.shape.last()?,
                mrope: None,
            },
        )),
        Term::Stage(Stage::Mrope {
            theta,
            pairs: Pairs::Halves,
            sections,
            interleaved: true,
        }) => {
            let mr = n.args[1];
            let mn = tree.node(mr);
            if mn.form.dtype() == DType::U32
                && mn.shape.last() == Some(&3)
                && tree.elements(mr) == tok_rows * 3
                && (sections[1] > 0 || sections[2] > 0)
            {
                Some((
                    n.args[0],
                    RopeMatch {
                        theta,
                        pairs: Pairs::Halves,
                        turned: None,
                        rotary_width: None,
                        input_width: *n.shape.last()?,
                        mrope: Some((mr, sections[1] as usize, sections[2] as usize)),
                    },
                ))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn match_rope(tree: &Tree, raw: T, positions: T, tok_rows: usize) -> (T, Option<RopeMatch>) {
    let t = peel_reshapes(tree, raw);
    if tree.leaf(t) {
        return (t, None);
    }
    if let Some((src, rm)) = match_rope_stage(tree, t, positions, tok_rows) {
        return (peel_reshapes(tree, src), Some(rm));
    }
    let node = tree.node(t);
    if node.term == Term::Op(Op::View(View::Concat))
        && node.args.len() == 2
        && !tree.leaf(node.args[0])
        && !tree.leaf(node.args[1])
        && let Some((front_id, mut rm)) = match_rope_stage(tree, node.args[0], positions, tok_rows)
        && rm.turned.is_none()
        && !tree.leaf(front_id)
    {
        let (front_n, back_n) = (tree.node(front_id), tree.node(node.args[1]));
        if let Term::Op(Op::View(View::Slice {
            axis: fa,
            start: fs,
            ..
        })) = &front_n.term
            && let Term::Op(Op::View(View::Slice {
                axis: ba,
                start: bs,
                ..
            })) = &back_n.term
        {
            let src = front_n.args[0];
            let src_shape = &tree.node(src).shape;
            let (fw, bw) = (
                front_n.shape.last().copied().unwrap_or(0),
                back_n.shape.last().copied().unwrap_or(0),
            );
            if back_n.args[0] == src
                && *fa == *ba
                && (*fa as usize) + 1 == src_shape.len()
                && tree.eval(fs) == Some(0)
                && tree.eval(bs) == Some(fw as u64)
                && fw > 0
                && bw > 0
                && fw.is_multiple_of(2)
                && fw + bw == src_shape.last().copied().unwrap_or(0)
            {
                rm.turned = Some((fw / 2) as u32);
                rm.rotary_width = Some(fw);
                rm.input_width = fw + bw;
                return (peel_reshapes(tree, src), Some(rm));
            }
        }
    }
    (t, None)
}

fn match_norm(tree: &Tree, id: T, allow_clip: bool) -> Option<NormMatch> {
    if tree.leaf(id) {
        return None;
    }
    let n = tree.node(id);
    let head_width = *n.shape.last()?;
    match n.term {
        Term::Stage(Stage::L2Clip { threshold, eps }) if allow_clip => Some(NormMatch {
            is_clip: true,
            threshold,
            eps,
            weight: None,
            zero_centered: false,
            input: n.args[0],
            head_width,
        }),
        Term::Stage(Stage::Rms { eps }) => Some(NormMatch {
            is_clip: false,
            threshold: 1.0,
            eps,
            weight: None,
            zero_centered: false,
            input: n.args[0],
            head_width,
        }),
        Term::Stage(Stage::RmsNorm { eps }) => Some(NormMatch {
            is_clip: false,
            threshold: 1.0,
            eps,
            weight: Some(n.args[1]),
            zero_centered: false,
            input: n.args[0],
            head_width,
        }),
        Term::Stage(Stage::Add) if n.args.len() == 2 => {
            for (r_id, mul_id) in [(n.args[0], n.args[1]), (n.args[1], n.args[0])] {
                if tree.leaf(r_id) || tree.leaf(mul_id) {
                    continue;
                }
                let (rn, mn) = (tree.node(r_id), tree.node(mul_id));
                let Term::Stage(Stage::Rms { eps }) = rn.term else {
                    continue;
                };
                if mn.term != Term::Stage(Stage::Mul) || mn.args.len() != 2 || rn.shape != n.shape {
                    continue;
                }
                let w_id = if mn.args[0] == r_id {
                    mn.args[1]
                } else if mn.args[1] == r_id {
                    mn.args[0]
                } else {
                    continue;
                };
                if tree.elements(w_id) == head_width {
                    return Some(NormMatch {
                        is_clip: false,
                        threshold: 1.0,
                        eps,
                        weight: Some(w_id),
                        zero_centered: true,
                        input: rn.args[0],
                        head_width,
                    });
                }
            }
            None
        }
        _ => None,
    }
}

fn kept_out_form(form: &'static dyn Stored) -> Option<&'static dyn Stored> {
    if matches!(form.name(), "int4_g32" | "nvfp4_g16") {
        Some(form)
    } else if qsa_qk::float_ok(form.dtype()) {
        Some(writable(form))
    } else {
        None
    }
}

fn find_site(tree: &Tree, at: T) -> Option<(KvNormScatter, Vec<Read>)> {
    let node = tree.node(at);
    let Term::Op(Op::Append(index)) = node.term else {
        return None;
    };
    let (_, kept, context) = tree.kept_layout(index)?;
    let [raw_src, slots, positions] = node.args[..] else {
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
    let (src_pre, hadamard) = peel_hadamard(tree, raw_src, true);
    let (norm_id, rope) = match_rope(tree, src_pre, positions, tok_rows);
    let nm = match_norm(tree, norm_id, rope.is_none())?;
    let head_width = nm.head_width;
    let total_width: usize = node.shape[2..].iter().product();
    let input_id = peel_reshapes(tree, nm.input);
    let in_node = tree.node(input_id);
    if head_width == 0
        || !head_width.is_multiple_of(WIDE as usize)
        || total_width == 0
        || !total_width.is_multiple_of(head_width)
        || tree.elements(norm_id) != tok_rows * total_width
        || tree.elements(input_id) != tok_rows * total_width
        || !qsa_qk::float_ok(in_node.form.dtype())
    {
        return None;
    }
    let out_form = kept_out_form(node.form)?;
    if hadamard
        && (out_form.name() != "int4_g32" || tree.lanes != 32 || !head_width.is_multiple_of(128))
    {
        return None;
    }
    let (mut k, reads) = qsa_qk::build_scatter(
        tree,
        false,
        tok_rows,
        total_width / head_width,
        total_width,
        node.shape[0],
        context,
        index,
        kept,
        &nm,
        rope,
        plain(in_node.form),
        out_form,
        F32_FORM,
        [input_id, slots, positions],
    )?;
    if hadamard && !k.cached() {
        return None;
    }
    k.hadamard = hadamard;
    Some((k, reads))
}

fn peel_q_input(
    tree: &Tree,
    raw: T,
    head_width: usize,
    tok_rows: usize,
    q_heads: usize,
) -> Option<(T, usize)> {
    let t = peel_reshapes(tree, raw);
    if !tree.leaf(t)
        && let Term::Op(Op::View(View::Slice { axis, start, .. })) = &tree.node(t).term
    {
        let src = tree.node(t).args[0];
        let src_shape = &tree.node(src).shape;
        let stride = src_shape.last().copied().unwrap_or(0);
        if (*axis as usize) + 1 == src_shape.len()
            && tree.eval(start) == Some(0)
            && stride >= head_width
            && stride.is_multiple_of(WIDE as usize)
        {
            let base = peel_reshapes(tree, src);
            if tree.elements(base) == tok_rows * q_heads * stride {
                return Some((base, stride));
            }
        }
    }
    (tree.elements(t) == tok_rows * q_heads * head_width).then_some((t, head_width))
}

fn find_qkv_site(tree: &Tree, at: T) -> Option<Draft> {
    let v_node = tree.node(at);
    let Term::Op(Op::Append(v_index)) = v_node.term else {
        return None;
    };
    let (_, v_kept, v_ctx) = tree.kept_layout(v_index)?;
    let [v_raw, v_slots, v_pos] = v_node.args[..] else {
        return None;
    };
    let (q_out, k_app) = tree.users(at).iter().copied().find_map(|u| {
        let n = tree.node(u);
        matches!(n.term, Term::Op(Op::Attend(_)))
            .then(|| (n.args.len() >= 3 && n.args[2] == at).then_some((n.args[0], n.args[1])))
            .flatten()
    })?;
    if q_out.0 >= at.0 || k_app.0 >= at.0 {
        return None;
    }
    let (mut k, mut reads) = find_site(tree, k_app)?;
    if k.is_clip || !k.cached() {
        return None;
    }
    if reads[1] != Read::Node(v_slots)
        || reads[2] != Read::Node(v_pos)
        || v_kept.name() != k.kept.name()
        || v_ctx != k.context
        || v_node.shape[0] != k.slots
        || tree.is_sparse_kept(v_index) != k.sparse
        || v_node.shape[2..].iter().product::<usize>() != k.total_width
        || kept_out_form(v_node.form).map(|f| f.name()) != Some(k.out_form.name())
    {
        return None;
    }
    let (v_pre, v_had) = peel_hadamard(tree, v_raw, true);
    if v_had != k.hadamard {
        return None;
    }
    let v_in = peel_reshapes(tree, v_pre);
    if tree.elements(v_in) != k.tok_rows * k.total_width
        || plain(tree.node(v_in).form).name() != k.x_form.name()
    {
        return None;
    }
    let q_node = tree.node(q_out);
    let (q_pre, q_had) = peel_hadamard(tree, q_out, false);
    if q_had != k.hadamard {
        return None;
    }
    let (q_norm_id, q_rope) = match_rope(tree, q_pre, v_pos, k.tok_rows);
    let (q_norm_id, q_scale) = peel_scale(tree, q_norm_id, q_norm_id != q_out);
    match (k.rope_mode != ROPE_NONE, q_rope) {
        (true, Some(rm)) => {
            let want_pairs = if k.rope_mode == ROPE_ADJ {
                Pairs::Adjacent
            } else {
                Pairs::Halves
            };
            let q_rot_w = rm.rotary_width.unwrap_or(k.head_width);
            let q_turned = rm.turned.map_or(q_rot_w / 2, |v| v as usize);
            let mr_ok = match (k.has_mrope(), rm.mrope) {
                (false, None) => true,
                (true, Some((mr_id, s1, s2))) => {
                    reads[3] == Read::Node(mr_id) && s1 == k.mrope_s1 && s2 == k.mrope_s2
                }
                _ => false,
            };
            if !mr_ok
                || rm.theta.to_bits() != k.theta.to_bits()
                || rm.pairs != want_pairs
                || q_rot_w != k.rotary_width
                || q_turned != k.turned
                || rm.input_width != k.head_width
            {
                return None;
            }
        }
        (false, None) => {}
        _ => return None,
    }
    let q_nm = match_norm(tree, q_norm_id, false)?;
    if q_nm.head_width != k.head_width
        || q_nm.eps.to_bits() != k.eps.to_bits()
        || q_nm.zero_centered != k.zero_centered
        || q_nm.weight.is_some() != k.weighted
    {
        return None;
    }
    if let Some(w_id) = q_nm.weight
        && (tree.elements(w_id) != k.head_width
            || plain(tree.node(w_id).form).name() != k.w_form.name())
    {
        return None;
    }
    let q_elems = tree.elements(q_out);
    let unit = k.tok_rows * k.head_width;
    if q_elems == 0 || !q_elems.is_multiple_of(unit) {
        return None;
    }
    let q_heads = q_elems / unit;
    let (q_in, q_stride) = peel_q_input(tree, q_nm.input, k.head_width, k.tok_rows, q_heads)?;
    if plain(tree.node(q_in).form).name() != k.x_form.name()
        || !matches!(q_node.form.dtype(), DType::F32 | DType::Bf16 | DType::F16)
    {
        return None;
    }
    k.q_heads = q_heads;
    k.q_stride = q_stride;
    k.q_scale = q_scale;
    k.q_form = writable(q_node.form);
    reads.push(Read::Node(q_in));
    reads.push(Read::Node(v_in));
    if let Some(w_id) = q_nm.weight {
        reads.push(Read::Node(w_id));
    }
    let kv_elems = k.tok_rows * k.total_width;
    Some(
        Draft::new(k, reads, kv_elems)
            .also(k_app, kv_elems)
            .also(q_out, q_elems),
    )
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some((k, reads)) = find_site(tree, at) {
        let out = k.tok_rows * k.total_width;
        return Some(vec![Draft::new(k, reads, out)]);
    }
    if let Some(qkv) = find_qkv_site(tree, at) {
        return Some(vec![qkv]);
    }
    Some(vec![qsa_qk::find_qsa_qk_site(tree, at)?])
}

tessera_lower::rule!("kv_norm_scatter", propose);
