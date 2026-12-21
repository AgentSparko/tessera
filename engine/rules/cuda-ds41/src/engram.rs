//! CUDA fused DeepSeek-V4.1 Engram gating and injection rule.

use crate::rope_tail::lead_extent;
use tessera_cuda_attention::{io_match, plain_io};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, ByBackend, Draft, Extent, Kernel, Launch, Load, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const ENGRAM_SRC: &str = include_str!("engram.cu");
const MAX_HC: usize = 16;
const FAST_THREADS: usize = 320;
const FAST_MAX_HIDDEN: usize = FAST_THREADS * 16;

const F_H_BF16: u32 = 1 << 0;
const F_KV_BF16: u32 = 1 << 1;
const F_QW_BF16: u32 = 1 << 2;
const F_KW_BF16: u32 = 1 << 3;
const F_HAS_MASK: u32 = 1 << 4;
const F_MASK_BF16: u32 = 1 << 5;
const F_OUT_BF16: u32 = 1 << 6;

tessera_device::device_module!(ds41_engram_mod = Cuda("ds41_engram.cu", ENGRAM_SRC));

tessera_lower::knob_table! {
    kernel "cuda_ds41_engram" as EngramTune;
    enabled = 1, knob 0..=1;
}

fn form_bf16(tree: &Tree, id: T) -> Option<bool> {
    let form = tree.node(id).form;
    plain_io(form).then(|| form.name() == "bf16")
}

fn pack_flags(bits: [bool; 7]) -> u32 {
    bits.into_iter()
        .enumerate()
        .fold(0u32, |acc, (i, on)| acc | (u32::from(on) << i))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_ds41_engram",
    sizes = [self.rows.most(), self.hc, self.hidden],
    work = self.rows.most() * self.hc * self.hidden,
    accepts = eng_accepts,
    emits = eng_emits,
    needs = needs(Backend::Cuda, self.smem(), self.threads()),
    order = Order::PerConfig,
    source = eng_source(self.fast()),
    launches = eng_launches,
    load = eng_load,
    load_key = load_key((self.rows, self.hc, self.hidden, self.flags, self.mask_off)),
    unproven,
)]
struct Ds41Engram {
    rows: Extent,
    hc: usize,
    hidden: usize,
    eps_q: f32,
    eps_k: f32,
    scale: f32,
    flags: u32,
    mask_off: usize,
}

impl Ds41Engram {
    fn has(&self, mask: u32) -> bool {
        (self.flags & mask) != 0
    }

    fn fast(&self) -> bool {
        self.has(F_H_BF16)
            && self.has(F_KV_BF16)
            && self.has(F_OUT_BF16)
            && self.hidden.is_multiple_of(8)
            && self.hidden <= FAST_MAX_HIDDEN
    }

    fn threads(&self) -> usize {
        if self.fast() { FAST_THREADS } else { 256 }
    }

    fn smem(&self) -> usize {
        (self.threads() / 32) * 12 + 4
    }
}

fn eng_source(fast: bool) -> Source {
    let text = ds41_engram_mod();
    let entry = if fast {
        "tessera_ds41_engram_bf16_s2"
    } else {
        "tessera_ds41_engram_generic"
    };
    Source::Fixed {
        text: ByBackend::from_fn(|_| text),
        entry,
    }
}

fn eng_accepts(k: &Ds41Engram, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => io_match(k.has(F_H_BF16), form),
        1 => io_match(k.has(F_KV_BF16), form),
        2 => io_match(k.has(F_QW_BF16), form),
        3 => io_match(k.has(F_KW_BF16), form),
        4 if k.has(F_HAS_MASK) => io_match(k.has(F_MASK_BF16), form),
        _ => false,
    }
}

fn eng_emits(k: &Ds41Engram, form: &dyn Stored) -> bool {
    io_match(k.has(F_OUT_BF16), form)
}

fn eng_launches(k: &Ds41Engram, step: &Step) -> Vec<Launch> {
    let mask = if k.has(F_HAS_MASK) {
        if k.mask_off == 0 {
            step.read(4)
        } else {
            Arg::at(step.reads[4], k.mask_off)
        }
    } else {
        step.read(0)
    };
    let grid = k.rows.most().max(1);
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            mask,
            step.out(),
            Arg::value(&k.eps_q),
            Arg::value(&k.eps_k),
            Arg::value(&k.scale),
            Arg::size(k.rows),
            Arg::count(k.hc),
            Arg::count(k.hidden),
            Arg::count(k.flags as usize),
        ],
        shape: Shape::grid((grid, 1), k.threads()),
    }]
}

fn eng_load(k: &Ds41Engram, _: usize) -> Option<Load> {
    let rows = k.rows.most().max(1);
    let b = |m| if k.has(m) { 2usize } else { 4 };
    let h_elems = rows * k.hc * k.hidden;
    let kv_elems = rows * (k.hc + 1) * k.hidden;
    let w_elems = k.hc * k.hidden;
    let mut reads = vec![
        (h_elems * b(F_H_BF16)) as f64,
        (kv_elems * b(F_KV_BF16)) as f64,
        (w_elems * b(F_QW_BF16)) as f64,
        (w_elems * b(F_KW_BF16)) as f64,
    ];
    if k.has(F_HAS_MASK) {
        reads.push((rows * b(F_MASK_BF16)) as f64);
    }
    let nt = k.threads();
    Some(Load {
        threads: rows * nt,
        group: nt,
        trips: k.hc as f64,
        reads,
        written: (h_elems * b(F_OUT_BF16)) as f64,
        flight: nt as f64,
        group_bytes: k.smem() as f64,
        ..Load::default()
    })
}

fn peel_expand(tree: &Tree, t: T, want_axis: u32, want_shape: &[usize]) -> Option<T> {
    if tree.root(t) {
        return None;
    }
    let n = tree.node(t);
    let Term::Op(Op::View(View::Expand { axis, .. })) = n.term else {
        return None;
    };
    if axis != want_axis || n.shape != want_shape {
        return None;
    }
    let src = n.args[0];
    let s = &tree.node(src).shape;
    let ok = s.len() == want_shape.len()
        && s[want_axis as usize] == 1
        && s.iter()
            .zip(want_shape)
            .enumerate()
            .all(|(i, (&g, &w))| i == want_axis as usize || g == w);
    ok.then(|| tree.strip_reshapes(src))
}

fn peel_row_slice(tree: &Tree, t: T, trail: usize) -> Option<(T, usize)> {
    if tree.root(t) {
        return None;
    }
    let n = tree.node(t);
    let Term::Op(Op::View(View::Slice { axis: 0, start, .. })) = &n.term else {
        return None;
    };
    let st = usize::try_from(tree.eval(start)?).ok()?;
    let inner = n.args[0];
    let in_sh = &tree.node(inner).shape;
    if n.shape.len() <= trail
        || in_sh.len() != n.shape.len()
        || in_sh[1..] != n.shape[1..]
        || st + n.shape[0] > in_sh[0]
    {
        return None;
    }
    let rest: usize = n.shape[1..n.shape.len() - trail].iter().product();
    Some((inner, st * rest))
}

fn peel_mask(tree: &Tree, m: T, hc_ax: u32, row_cnt: usize) -> Option<(T, usize)> {
    let (exp_t, mut off) = peel_row_slice(tree, m, 1).unwrap_or((m, 0));
    let en = tree.node(exp_t);
    let Term::Op(Op::View(View::Expand { axis, .. })) = en.term else {
        return None;
    };
    let exp_sh = &en.shape;
    if axis != hc_ax || exp_sh.len() <= hc_ax as usize {
        return None;
    }
    let src = en.args[0];
    let s = &tree.node(src).shape;
    let ok = s.len() == exp_sh.len()
        && s[hc_ax as usize] == 1
        && s.iter()
            .zip(exp_sh)
            .enumerate()
            .all(|(i, (&g, &w))| i == hc_ax as usize || g == w);
    if !ok {
        return None;
    }
    let mut mk = tree.strip_reshapes(src);
    let mut mk_rows: usize = exp_sh[..exp_sh.len() - 1].iter().product();
    if tree.elements(mk) != mk_rows {
        return None;
    }
    if off == 0
        && let Some((inner, st)) = peel_row_slice(tree, mk, 0)
    {
        let in_rows = tree.elements(inner);
        if st + row_cnt <= in_rows {
            (mk, off, mk_rows) = (inner, st, in_rows);
        }
    }
    ((off == 0 && mk_rows == row_cnt) || off + row_cnt <= mk_rows).then_some((mk, off))
}

fn match_kv_slice(tree: &Tree, t: T, axis: u32, want_start: u64, want_len: usize) -> Option<T> {
    if tree.root(t) {
        return None;
    }
    let n = tree.node(t);
    let Term::Op(Op::View(View::Slice {
        axis: ax, start, ..
    })) = &n.term
    else {
        return None;
    };
    if *ax != axis
        || tree.eval(start) != Some(want_start)
        || n.shape.get(axis as usize) != Some(&want_len)
    {
        return None;
    }
    Some(n.args[0])
}

fn weight_shape_ok(shape: &[usize], hc: usize, hidden: usize) -> bool {
    let trimmed: Vec<usize> = shape.iter().copied().skip_while(|&d| d == 1).collect();
    trimmed == [hc, hidden]
}

fn match_rms_mul(tree: &Tree, t: T, hc: usize, hidden: usize) -> Option<(T, T, f32)> {
    let &[l, r] = tree.inner(t, &Term::Stage(Stage::Mul))? else {
        return None;
    };
    for (rms_id, w_id) in [(l, r), (r, l)] {
        if tree.root(rms_id) {
            continue;
        }
        let Term::Stage(Stage::Rms { eps }) = tree.node(rms_id).term else {
            continue;
        };
        if !eps.is_finite() || eps < 0.0 {
            continue;
        }
        if weight_shape_ok(&tree.node(w_id).shape, hc, hidden) {
            return Some((tree.node(rms_id).args[0], w_id, eps));
        }
    }
    None
}

fn match_engram_pair(
    tree: &Tree,
    h: T,
    v_exp: T,
    g_exp: T,
    hshape: &[usize],
    rows: Extent,
    out_bf: bool,
) -> Option<Draft> {
    let rank = hshape.len();
    let (hc, hidden) = (hshape[rank - 2], hshape[rank - 1]);
    let hc_ax = (rank - 2) as u32;
    let hid_ax = (rank - 1) as u32;
    let row_cnt = rows.most();

    let v_slice = peel_expand(tree, v_exp, hc_ax, hshape)?;
    let kv = match_kv_slice(tree, v_slice, hc_ax, (hc * hidden) as u64, hidden)?;
    let kvn = tree.node(kv);
    if kvn.shape.len() != rank - 1
        || kvn.shape[rank - 2] != (hc + 1) * hidden
        || tree.elements(kv) != row_cnt * (hc + 1) * hidden
    {
        return None;
    }

    let gate_hc = peel_expand(tree, g_exp, hid_ax, hshape)?;
    let gate_shape = &tree.node(gate_hc).shape;
    if gate_shape.len() != rank - 1 || gate_shape[rank - 2] != hc {
        return None;
    }
    let (sig_id, mask) = if let Some(&[gl, gr]) = tree.inner(gate_hc, &Term::Stage(Stage::Mul)) {
        [(gl, gr), (gr, gl)].into_iter().find_map(|(s, m)| {
            let (mk, off) = peel_mask(tree, m, hc_ax, row_cnt)?;
            Some((s, Some((mk, off))))
        })?
    } else {
        (gate_hc, None)
    };

    let &[ss_id] = tree.inner(sig_id, &Term::Stage(Stage::Act(Act::Sigmoid)))? else {
        return None;
    };
    let &[sc_id] = tree.inner(ss_id, &Term::Stage(Stage::Act(Act::SignedSqrt)))? else {
        return None;
    };
    let (mean_id, scale) = match tree.node(sc_id).term {
        Term::Stage(Stage::Scale(s)) if !tree.root(sc_id) && s.is_finite() => {
            (tree.node(sc_id).args[0], s)
        }
        _ => (sc_id, 1.0f32),
    };
    let &[prod_id] = tree.inner(mean_id, &Term::Op(Op::Mean(hid_ax)))? else {
        return None;
    };
    let &[p0, p1] = tree.inner(prod_id, &Term::Stage(Stage::Mul))? else {
        return None;
    };

    let (qw, kw, eps_q, eps_k) = [(p0, p1), (p1, p0)].into_iter().find_map(|(qb, kb)| {
        let (q_in, qw, eps_q) = match_rms_mul(tree, qb, hc, hidden)?;
        if q_in != h {
            return None;
        }
        let (keys, kw, eps_k) = match_rms_mul(tree, kb, hc, hidden)?;
        if tree.elements(keys) != row_cnt * hc * hidden {
            return None;
        }
        let k_slice = tree.strip_reshapes(keys);
        let k_kv = match_kv_slice(tree, k_slice, hc_ax, 0, hc * hidden)?;
        (k_kv == kv).then_some((qw, kw, eps_q, eps_k))
    })?;

    let h_bf = form_bf16(tree, h)?;
    let kv_bf = form_bf16(tree, kv)?;
    let qw_bf = form_bf16(tree, qw)?;
    let kw_bf = form_bf16(tree, kw)?;
    let (has_mask, mask_bf, mask_off) = match mask {
        Some((m, off)) => (true, form_bf16(tree, m)?, off),
        None => (false, false, 0),
    };
    let flags = pack_flags([h_bf, kv_bf, qw_bf, kw_bf, has_mask, mask_bf, out_bf]);
    let mut reads = vec![
        Read::Node(h),
        Read::Node(kv),
        Read::Node(qw),
        Read::Node(kw),
    ];
    if let Some((m, _)) = mask {
        reads.push(Read::Node(m));
    }
    let kernel = Ds41Engram {
        rows,
        hc,
        hidden,
        eps_q,
        eps_k,
        scale,
        flags,
        mask_off,
    };
    Some(Draft::new(kernel, reads, row_cnt * hc * hidden))
}

fn check_engram(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    let end = tree.node(at);
    if end.term != Term::Stage(Stage::Add) || end.args.len() != 2 {
        return None;
    }
    let out_form = writable(end.form);
    if !plain_io(out_form) {
        return None;
    }
    let out_bf = out_form.name() == "bf16";
    let rank = end.shape.len();
    if rank < 2 {
        return None;
    }
    let (hc, hidden) = (end.shape[rank - 2], end.shape[rank - 1]);
    if hc == 0 || hc > MAX_HC || hidden == 0 {
        return None;
    }
    let rows = lead_extent(&end.extents[..rank - 2])?;
    if rows.most() == 0 {
        return None;
    }
    let target = Target {
        rows: rows.most() as u64,
        chip: &tree.chip,
    };
    if EngramTune::at(&tree.knobs, target).enabled() == 0 {
        return None;
    }
    let [a, b] = [end.args[0], end.args[1]];
    for (h, mul_vg) in [(a, b), (b, a)] {
        if tree.node(h).shape != end.shape {
            continue;
        }
        let Some(&[ma, mb]) = tree.inner(mul_vg, &Term::Stage(Stage::Mul)) else {
            continue;
        };
        if tree.node(mul_vg).shape != end.shape {
            continue;
        }
        for (v_exp, g_exp) in [(ma, mb), (mb, ma)] {
            if let Some(draft) = match_engram_pair(tree, h, v_exp, g_exp, &end.shape, rows, out_bf)
            {
                return Some(Ok(vec![draft]));
            }
        }
    }
    None
}

cuda_rule!("cuda_ds41_engram", check = check_engram);
