//! CUDA fused sqrt-softplus MoE router rule for DeepSeek-V4.1.

use crate::rope_tail::lead_extent;
use tessera_cuda_attention::{io_match, plain_io};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, DType, DimExpr, Op, Order, Select, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, Kernel, Launch, Load, Read, Shape, Source, Step, T, Term, Tree,
    load_key, sites,
};

const ROUTE_SRC: &str = include_str!("route.cu");
const MAX_WIDTH: usize = 512;
const MAX_K: usize = 32;

const F_RAW_BF16: u32 = 1 << 0;
const F_SC_BF16: u32 = 1 << 1;
const F_BT_BF16: u32 = 1 << 2;
const F_BV_BF16: u32 = 1 << 3;
const F_MK_BF16: u32 = 1 << 4;
const F_ADD_BF16: u32 = 1 << 5;
const F_MUL_BF16: u32 = 1 << 6;
const F_BIAS_BF16: u32 = 1 << 7;
const F_UNIT_BF16: u32 = 1 << 8;
const F_OUT_BF16: u32 = 1 << 9;
const F_HAS_VL: u32 = 1 << 10;
const F_NORM: u32 = 1 << 11;
const F_WRITE_IDS: u32 = 1 << 12;
const F_VLM_BF16: u32 = 1 << 13;
const F_HAS_GUARD: u32 = 1 << 14;
const F_GUARD_TOK: u32 = 1 << 15;
const F_GNB_BF16: u32 = 1 << 16;
const F_GD_BF16: u32 = 1 << 17;
const F_GMUL_BF16: u32 = 1 << 18;
const F_GADD_BF16: u32 = 1 << 19;

tessera_device::device_module!(ds41_route_mod = Cuda("ds41_route.cu", ROUTE_SRC));

fn rt_source(width: usize, wide: bool) -> Source {
    let text = ds41_route_mod();
    let entry = match (wide, width) {
        (true, ..=128) => "tessera_ds41_route_w128",
        (true, 129..=256) => "tessera_ds41_route_w256",
        (true, 257..=384) => "tessera_ds41_route_w384",
        (true, _) => "tessera_ds41_route_w512",
        (false, ..=128) => "tessera_ds41_route_128",
        (false, 129..=256) => "tessera_ds41_route_256",
        (false, 257..=384) => "tessera_ds41_route_384",
        (false, _) => "tessera_ds41_route_512",
    };
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

fn bit(on: bool, mask: u32) -> u32 {
    if on { mask } else { 0 }
}

fn is_bf16(tree: &Tree, t: T) -> Option<bool> {
    let f = tree.node(t).form;
    plain_io(f).then(|| f.name() == "bf16")
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_ds41_route",
    sizes = [self.rows.most(), self.width, self.k],
    work = self.rows.most() * self.width * self.k,
    accepts = rt_accepts,
    emits = rt_emits,
    needs = needs(Backend::Cuda, self.smem(), self.threads()),
    order = Order::PerConfig,
    source = rt_source(self.width, self.wide()),
    launches = rt_launches,
    load = rt_load,
    load_key = load_key((self.rows, self.width, self.k, self.flags)),
    side_route = true,
    unproven,
)]
struct Ds41Route {
    rows: Extent,
    width: usize,
    k: usize,
    flags: u32,
    bos_token: u32,
    tok_off: usize,
    inv_temp: f32,
    sqrt_up: f32,
    sqrt_dn: f32,
    route_scale: f32,
}

impl Ds41Route {
    fn wide(&self) -> bool {
        self.rows.most() <= 32 && self.width > 32
    }

    fn rows_per_cta(&self) -> usize {
        if self.rows.most() <= 32 { 1 } else { 4 }
    }

    fn warps(&self) -> usize {
        if self.wide() {
            match self.width {
                ..=128 => 4,
                129..=256 => 8,
                257..=384 => 12,
                _ => 16,
            }
        } else {
            self.rows_per_cta()
        }
    }

    fn smem(&self) -> usize {
        if self.wide() {
            self.warps() * 32 * 12
        } else {
            0
        }
    }

    fn threads(&self) -> usize {
        self.warps() * 32
    }

    fn has(&self, mask: u32) -> bool {
        (self.flags & mask) != 0
    }
}

fn rt_accepts(k: &Ds41Route, input: usize, form: &dyn Stored) -> bool {
    let vl = k.has(F_HAS_VL);
    let g0 = if vl { 4 } else { 2 };
    match input {
        0 => io_match(k.has(F_RAW_BF16), form),
        1 => io_match(k.has(F_BT_BF16), form),
        2 if vl => io_match(k.has(F_BV_BF16), form),
        3 if vl => io_match(k.has(F_MK_BF16), form),
        i if k.has(F_HAS_GUARD) && i == g0 => io_match(k.has(F_GD_BF16), form),
        i if k.has(F_HAS_GUARD) && i == g0 + 1 => {
            if k.has(F_GUARD_TOK) {
                form.name() == "u32"
            } else {
                io_match(k.has(F_GNB_BF16), form)
            }
        }
        _ => false,
    }
}

fn rt_emits(k: &Ds41Route, form: &dyn Stored) -> bool {
    io_match(k.has(F_OUT_BF16), form)
}

fn rt_launches(k: &Ds41Route, step: &Step) -> Vec<Launch> {
    let vl = k.has(F_HAS_VL);
    let g0 = if vl { 4 } else { 2 };
    let bias_v = if vl { step.read(2) } else { step.read(0) };
    let mask = if vl { step.read(3) } else { step.read(0) };
    let gd = if k.has(F_HAS_GUARD) {
        step.read(g0)
    } else {
        step.read(0)
    };
    let gsrc = if k.has(F_HAS_GUARD) {
        step.read(g0 + 1)
    } else {
        step.read(0)
    };
    let out_ids = if k.has(F_WRITE_IDS) {
        step.out_at(1)
    } else {
        step.out()
    };
    let grid = k.rows.most().max(1).div_ceil(k.rows_per_cta());
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            bias_v,
            mask,
            gd,
            gsrc,
            step.out(),
            out_ids,
            Arg::value(&k.inv_temp),
            Arg::value(&k.sqrt_up),
            Arg::value(&k.sqrt_dn),
            Arg::value(&k.route_scale),
            Arg::size(k.rows),
            Arg::count(k.width),
            Arg::count(k.k),
            Arg::count(k.flags as usize),
            Arg::count(k.bos_token as usize),
            Arg::count(k.tok_off),
        ],
        shape: Shape::grid((grid, 1), k.threads()),
    }]
}

fn rt_load(k: &Ds41Route, _: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let b = |m| if k.has(m) { 2usize } else { 4 };
    let mut reads = vec![
        (rows * k.width * b(F_RAW_BF16)) as f64,
        (k.width * b(F_BT_BF16)) as f64,
    ];
    if k.has(F_HAS_VL) {
        reads.push((k.width * b(F_BV_BF16)) as f64);
        reads.push((rows * b(F_MK_BF16)) as f64);
    }
    if k.has(F_HAS_GUARD) {
        reads.push((k.width * b(F_GD_BF16)) as f64);
        let src_b = if k.has(F_GUARD_TOK) { 4 } else { b(F_GNB_BF16) };
        reads.push((rows * src_b) as f64);
    }
    let id_b = if k.has(F_WRITE_IDS) { 4 } else { 0 };
    let threads = if k.wide() {
        rows * k.threads()
    } else {
        rows * 32
    };
    let trips = if k.wide() {
        (k.k + 1) as f64
    } else {
        (k.width.div_ceil(32) + k.k) as f64
    };
    Some(Load {
        threads,
        group: k.threads(),
        trips,
        reads,
        written: (rows * k.k * (b(F_OUT_BF16) + id_b)) as f64,
        flight: 256.0,
        group_bytes: k.smem() as f64,
        ..Load::default()
    })
}

fn match_scores(tree: &Tree, scores: T) -> Option<(T, f32, f32, f32)> {
    let sn = tree.node(scores);
    let Term::Stage(Stage::Scale(dn)) = sn.term else {
        return None;
    };
    if !(dn.is_finite() && dn > 0.0) {
        return None;
    }
    let &[s2] = tree.inner(sn.args[0], &Term::Stage(Stage::Act(Act::SignedSqrt)))? else {
        return None;
    };
    let s2n = tree.node(s2);
    if tree.root(s2) {
        return None;
    }
    let Term::Stage(Stage::Scale(up)) = s2n.term else {
        return None;
    };
    if !(up.is_finite() && up > 0.0) {
        return None;
    }
    let &[s4] = tree.inner(s2n.args[0], &Term::Stage(Stage::Act(Act::Softplus)))? else {
        return None;
    };
    let (raw, inv_temp) = match tree.node(s4).term {
        Term::Stage(Stage::Scale(v)) if !tree.root(s4) && v.is_finite() => {
            (tree.node(s4).args[0], v)
        }
        _ => (s4, 1.0f32),
    };
    Some((raw, inv_temp, up, dn))
}

fn match_bias_add(tree: &Tree, add: T, scores: T, width: usize) -> Option<(T, bool)> {
    let &[l, r] = tree.inner(add, &Term::Stage(Stage::Add))? else {
        return None;
    };
    let add_bf = is_bf16(tree, add)?;
    [(l, r), (r, l)].into_iter().find_map(|(s, b)| {
        let ok =
            s == scores && tree.elements(b) == width && tree.node(b).shape.last() == Some(&width);
        ok.then_some((b, add_bf))
    })
}

fn peel_expand(tree: &Tree, t: T, last_ax: u32) -> Option<T> {
    if tree.root(t) {
        return None;
    }
    let n = tree.node(t);
    match &n.term {
        Term::Op(Op::View(View::Expand { axis, .. })) if *axis == last_ax => Some(n.args[0]),
        _ => None,
    }
}

fn peel_inv_mask(tree: &Tree, t: T) -> Option<(T, bool)> {
    if tree.root(t) {
        return None;
    }
    let n = tree.node(t);
    let Term::Stage(Stage::Shift(v)) = n.term else {
        return None;
    };
    if v != 1.0 {
        return None;
    }
    let vlm_bf = is_bf16(tree, t)?;
    let sc = n.args[0];
    if tree.root(sc) {
        return None;
    }
    let scn = tree.node(sc);
    match scn.term {
        Term::Stage(Stage::Scale(-1.0)) => Some((scn.args[0], vlm_bf)),
        _ => None,
    }
}

struct BiasMatch {
    bias_t: T,
    bias_v: Option<T>,
    mask: Option<T>,
    add_bf: bool,
    mul_bf: bool,
    bias_bf: bool,
    vlm_bf: bool,
    readers: usize,
}

fn match_term(
    tree: &Tree,
    mul: T,
    scores: T,
    width: usize,
    last_ax: u32,
) -> Option<(T, T, bool, bool, T)> {
    let &[l, r] = tree.inner(mul, &Term::Stage(Stage::Mul))? else {
        return None;
    };
    let mul_bf = is_bf16(tree, mul)?;
    [(l, r), (r, l)].into_iter().find_map(|(a, m)| {
        let (b, add_bf) = match_bias_add(tree, a, scores, width)?;
        let exp = peel_expand(tree, m, last_ax)?;
        Some((b, exp, add_bf, mul_bf, a))
    })
}

fn match_biased(tree: &Tree, biased: T, scores: T, rows: usize, width: usize) -> Option<BiasMatch> {
    let last_ax = tree.node(biased).shape.len().checked_sub(1)? as u32;
    if let Some((bias_t, add_bf)) = match_bias_add(tree, biased, scores, width) {
        return Some(BiasMatch {
            bias_t,
            bias_v: None,
            mask: None,
            add_bf,
            mul_bf: false,
            bias_bf: false,
            vlm_bf: false,
            readers: 2,
        });
    }
    let &[l, r] = tree.inner(biased, &Term::Stage(Stage::Add))? else {
        return None;
    };
    let bias_bf = is_bf16(tree, biased)?;
    let (bt, mt, add_a, mul_a, na) = match_term(tree, l, scores, width, last_ax)?;
    let (bv, mv, add_b, mul_b, nb) = match_term(tree, r, scores, width, last_ax)?;
    if na == nb || add_a != add_b || mul_a != mul_b {
        return None;
    }
    let (bias_t, bias_v, mask, vlm_bf) = if let Some((m0, vb)) = peel_inv_mask(tree, mv)
        && m0 == mt
    {
        (bt, bv, mt, vb)
    } else if let Some((m0, vb)) = peel_inv_mask(tree, mt)
        && m0 == mv
    {
        (bv, bt, mv, vb)
    } else {
        return None;
    };
    if tree.elements(mask) != rows {
        return None;
    }
    Some(BiasMatch {
        bias_t,
        bias_v: Some(bias_v),
        mask: Some(mask),
        add_bf: add_a,
        mul_bf: mul_a,
        bias_bf,
        vlm_bf,
        readers: 3,
    })
}

struct GuardMatch {
    inner: T,
    guard: T,
    src: T,
    bos: u32,
    tok_off: usize,
    from_tok: bool,
    gd_bf: bool,
    src_bf: bool,
    mul_bf: bool,
    add_bf: bool,
}

fn only_inner(tree: &Tree, t: T) -> bool {
    !tree.outputs.iter().any(|&(o, _)| o == t) && tree.readers_of(t).len() == 1
}

fn peel_guard_expand(tree: &Tree, t: T, last_ax: u32) -> Option<T> {
    let n = tree.node(t);
    match &n.term {
        Term::Op(Op::View(View::Expand { axis, .. })) if *axis == last_ax => Some(n.args[0]),
        _ => None,
    }
}

fn peel_bos_tok(tree: &Tree, nb: T, rows: usize) -> Option<(T, u32, usize)> {
    if !only_inner(tree, nb) {
        return None;
    }
    let (inner, tok_off) = match &tree.node(nb).term {
        Term::Op(Op::View(View::Slice {
            axis: 0,
            start: DimExpr::Const(off),
            ..
        })) => {
            let arg = tree.node(nb).args[0];
            if !only_inner(tree, arg) {
                return None;
            }
            (arg, *off as usize)
        }
        _ => (nb, 0usize),
    };
    let cur = match &tree.node(inner).term {
        Term::Op(Op::View(View::Reshape(_))) => {
            let arg = tree.node(inner).args[0];
            if !only_inner(tree, arg) {
                return None;
            }
            arg
        }
        _ => inner,
    };
    let n = tree.node(cur);
    let Term::Stage(Stage::Min(hi)) = n.term else {
        return None;
    };
    if hi != 1.0 {
        return None;
    }
    let d = n.args[0];
    if !only_inner(tree, d) {
        return None;
    }
    let dn = tree.node(d);
    let (tok, bos) = match dn.term {
        Term::Op(Op::Cast(DType::F32)) => (dn.args[0], 0u32),
        Term::Stage(Stage::Mul) if dn.args.len() == 2 && dn.args[0] == dn.args[1] => {
            let sh_id = dn.args[0];
            if !only_inner(tree, sh_id) {
                return None;
            }
            let sn = tree.node(sh_id);
            let Term::Stage(Stage::Shift(sh)) = sn.term else {
                return None;
            };
            let pos = -sh;
            if !(pos.is_finite() && pos >= 0.0 && pos.fract() == 0.0 && pos <= 16_777_216.0) {
                return None;
            }
            let c_id = sn.args[0];
            if !only_inner(tree, c_id) {
                return None;
            }
            let cn = tree.node(c_id);
            if cn.term != Term::Op(Op::Cast(DType::F32)) {
                return None;
            }
            (cn.args[0], pos as u32)
        }
        _ => return None,
    };
    let ok = tree.node(tok).form.name() == "u32"
        && tok_off
            .checked_add(rows)
            .is_some_and(|end| end <= tree.elements(tok));
    ok.then_some((tok, bos, tok_off))
}

fn match_guard(tree: &Tree, biased: T, rows: usize, width: usize) -> Option<GuardMatch> {
    let last_ax = tree.node(biased).shape.len().checked_sub(1)? as u32;
    let &[l, r] = tree.inner(biased, &Term::Stage(Stage::Add))? else {
        return None;
    };
    let add_bf = is_bf16(tree, biased)?;
    for (inner, side) in [(l, r), (r, l)] {
        let Some(&[ml, mr]) = tree.inner(side, &Term::Stage(Stage::Mul)) else {
            continue;
        };
        let Some(mul_bf) = is_bf16(tree, side) else {
            continue;
        };
        for (exp, guard) in [(ml, mr), (mr, ml)] {
            if tree.elements(guard) != width || tree.node(guard).shape.last() != Some(&width) {
                continue;
            }
            let Some(gd_bf) = is_bf16(tree, guard) else {
                continue;
            };
            let Some(nb) = peel_guard_expand(tree, exp, last_ax) else {
                continue;
            };
            if tree.elements(nb) != rows {
                continue;
            }
            let (src, bos, tok_off, from_tok, src_bf) = match peel_bos_tok(tree, nb, rows) {
                Some((tok, bos, off)) => (tok, bos, off, true, false),
                None => {
                    let Some(bf) = is_bf16(tree, nb) else {
                        continue;
                    };
                    (nb, 0, 0, false, bf)
                }
            };
            return Some(GuardMatch {
                inner,
                guard,
                src,
                bos,
                tok_off,
                from_tok,
                gd_bf,
                src_bf,
                mul_bf,
                add_bf,
            });
        }
    }
    None
}

fn check_route(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let end = tree.node(at);
    let (unit_id, route_scale, has_scale) = match end.term {
        Term::Stage(Stage::Scale(s)) if s.is_finite() => {
            let inner = end.args[0];
            if tree.root(inner) {
                return None;
            }
            (inner, s, true)
        }
        Term::Stage(Stage::UnitSum) => (at, 1.0f32, false),
        _ => return None,
    };
    let out_form = writable(end.form);
    if !plain_io(out_form) {
        return None;
    }
    let out_bf = out_form.name() == "bf16";
    let (take_id, norm, unit_bf) = if tree.node(unit_id).term == Term::Stage(Stage::UnitSum) {
        let ubf = has_scale && is_bf16(tree, unit_id)?;
        (tree.node(unit_id).args[0], true, ubf)
    } else {
        (unit_id, false, false)
    };
    let &[scores, ids] = tree.inner(take_id, &Term::Op(Op::Select(Select::Take)))? else {
        return None;
    };
    let sc_bf = is_bf16(tree, scores)?;
    let tk_bf = is_bf16(tree, take_id)?;
    if tk_bf && !sc_bf {
        return None;
    }
    let top: sites::Top = tree.site(ids)?;
    let (width, k) = (top.width, top.k);
    if top.rows == 0 || width == 0 || width > MAX_WIDTH || k == 0 || k > MAX_K.min(width) {
        return None;
    }
    if top.first != 0 || top.whole != width {
        return None;
    }
    let rank = tree.node(top.x).shape.len();
    let rows = lead_extent(&tree.node(top.x).extents[..rank.checked_sub(1)?])?;
    if rows.most() != top.rows || tree.elements(scores) != top.rows * width {
        return None;
    }
    let (raw, inv_temp, sqrt_up, sqrt_dn) = match_scores(tree, scores)?;
    let raw_bf = is_bf16(tree, raw)?;
    if tree.elements(raw) != top.rows * width {
        return None;
    }
    let (bm, gm) = match match_biased(tree, top.x, scores, top.rows, width) {
        Some(bm) => (bm, None),
        None => {
            let gm = match_guard(tree, top.x, top.rows, width)?;
            let bm = match_biased(tree, gm.inner, scores, top.rows, width)?;
            (bm, Some(gm))
        }
    };
    let is_out = tree.outputs.iter().any(|&(o, _)| o == scores);
    if is_out || tree.readers_of(scores).len() != bm.readers {
        return None;
    }
    let bt_bf = is_bf16(tree, bm.bias_t)?;
    let (bv_bf, mk_bf, has_vl) = match (bm.bias_v, bm.mask) {
        (Some(bv), Some(mk)) => (is_bf16(tree, bv)?, is_bf16(tree, mk)?, true),
        _ => (false, false, false),
    };
    let write_ids = tree.root(ids);
    let mut flags = bit(raw_bf, F_RAW_BF16)
        | bit(sc_bf, F_SC_BF16)
        | bit(bt_bf, F_BT_BF16)
        | bit(bv_bf, F_BV_BF16)
        | bit(mk_bf, F_MK_BF16)
        | bit(bm.add_bf, F_ADD_BF16)
        | bit(bm.mul_bf, F_MUL_BF16)
        | bit(bm.bias_bf, F_BIAS_BF16)
        | bit(unit_bf, F_UNIT_BF16)
        | bit(out_bf, F_OUT_BF16)
        | bit(has_vl, F_HAS_VL)
        | bit(norm, F_NORM)
        | bit(write_ids, F_WRITE_IDS)
        | bit(bm.vlm_bf, F_VLM_BF16);
    let mut reads = vec![Read::Node(raw), Read::Node(bm.bias_t)];
    if let (Some(bv), Some(mk)) = (bm.bias_v, bm.mask) {
        reads.push(Read::Node(bv));
        reads.push(Read::Node(mk));
    }
    let (bos_token, tok_off) = if let Some(gm) = gm {
        flags |= F_HAS_GUARD
            | bit(gm.from_tok, F_GUARD_TOK)
            | bit(gm.src_bf, F_GNB_BF16)
            | bit(gm.gd_bf, F_GD_BF16)
            | bit(gm.mul_bf, F_GMUL_BF16)
            | bit(gm.add_bf, F_GADD_BF16);
        reads.push(Read::Node(gm.guard));
        reads.push(Read::Node(gm.src));
        (gm.bos, gm.tok_off)
    } else {
        (0, 0)
    };
    let kernel = Ds41Route {
        rows,
        width,
        k,
        flags,
        bos_token,
        tok_off,
        inv_temp,
        sqrt_up,
        sqrt_dn,
        route_scale,
    };
    let mut draft = Draft::new(kernel, reads, top.rows * k);
    if write_ids {
        draft = draft.also(ids, top.rows * k);
    }
    Some(Ok(vec![draft]))
}

cuda_rule!("cuda_ds41_route", check = check_route);
