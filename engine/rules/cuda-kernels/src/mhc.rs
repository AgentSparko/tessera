//! Fused 4-stream mHC CUDA lowering rules.

use crate::kit::{
    flag_bf16, flag_bytes, form_bf16, kernel_file, plan_target, strip_reshapes, with_cuda_define,
};
use base::Tune;
use tessera_device::{Backend, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

tessera_lower::knob_table! {
    kernel "mhc" as MhcTune;
    sinkhorn_min_blocks, knob 1..=12, unset;
    mix_min_blocks, knob 1..=5, unset;
    post_min_blocks, knob 1..=24, unset;
    post_min_blocks = 8, rows 256..=u64::MAX, chip "sm_121";
    fast_pre = 1, knob 0..=1;
    pre_slots = 4, knob 1..=4;
    stream = 0, knob 0..=1;
    stream = 1, rows 256..=u64::MAX, chip "sm_121";
}

pub(crate) fn bf16_mask(flags: &[bool]) -> u8 {
    flags
        .iter()
        .enumerate()
        .fold(0u8, |m, (i, &b)| m | (u8::from(b) << i))
}

fn is_swap_last2(order: &[u32], rank: usize) -> bool {
    order.len() == rank
        && rank >= 2
        && order[..rank - 2]
            .iter()
            .enumerate()
            .all(|(i, &ax)| ax as usize == i)
        && order[rank - 2] as usize == rank - 1
        && order[rank - 1] as usize == rank - 2
}

/// Peels a last-axis slice off `[.., 24]`.
fn peel_scaled_slice(tree: &Tree, t: T, rows: usize, start_v: u64, len: usize) -> Option<T> {
    if tree.root(t) {
        return None;
    }
    let n = tree.node(t);
    let Term::Op(Op::View(View::Slice {
        axis, ref start, ..
    })) = n.term
    else {
        return None;
    };
    if tree.eval(start) != Some(start_v) || n.shape.last() != Some(&len) {
        return None;
    }
    let src = n.args[0];
    let sn = tree.node(src);
    let rank = sn.shape.len();
    (rank >= 2
        && axis as usize == rank - 1
        && sn.shape[rank - 1] == 24
        && tree.elements(src) == rows * 24)
        .then_some(src)
}

#[derive(Clone, Copy, Debug)]
enum MhcKind {
    Sinkhorn(usize, f32, usize, usize),
    PostMix(usize, f32, bool, usize, f32, usize, usize, usize),
    ScaleBias,
    PreMix(usize, f32, Option<f32>, usize),
    Rms(usize, f32, bool),
}

/// Fused 4-stream mHC CUDA kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = Mhc::NAMES[self.kind_idx()],
    sizes = self.sizes(),
    work = self.work(),
    guess = self.guess(),
    order = Order::PerConfig,
    accepts = mhc_accepts,
    emits = mhc_emits,
    needs = Needs { bf16_tile: true, ..needs(Backend::Cuda, self.smem(), self.threads()) },
    source = mhc_source(self),
    launches = mhc_launches,
    load = mhc_load,
    load_key = self.key(),
    pdl,
)]
struct Mhc {
    kind: MhcKind,
    rows: usize,
    bf16: u8,
    port: &'static base::Port,
    tune: Tune,
    min_blocks: Option<usize>,
    fast_pre: bool,
    pre_slots: usize,
    stream: bool,
}

fn mhc_source(k: &Mhc) -> Source {
    let mut src = k.port.source(k.tune, Mhc::ENTRIES[k.kind_idx()]);
    if matches!(k.kind, MhcKind::PreMix(..)) {
        src = with_cuda_define(src, "MHC_FAST_PRE", usize::from(k.fast_pre));
        if matches!(k.kind, MhcKind::PreMix(_, _, Some(_), _)) {
            let slots = if k.fast_pre { k.pre_slots } else { 1 };
            src = with_cuda_define(src, "MHC_PRE_SLOTS", slots);
        }
    }
    if k.stream && matches!(k.kind, MhcKind::PostMix(..) | MhcKind::PreMix(..)) {
        src = with_cuda_define(src, "MHC_STREAM", 1);
    }
    if matches!(k.kind, MhcKind::Rms(.., true)) && !flag_bf16(k.bf16, 1) {
        src = with_cuda_define(src, "MHC_W_F32", 1);
    }
    let Some(mb) = k.min_blocks else {
        return src;
    };
    let def = if matches!(k.kind, MhcKind::Sinkhorn(..)) {
        "MHC_SINKHORN_MIN_BLOCKS"
    } else {
        "MHC_MIX_MIN_BLOCKS"
    };
    with_cuda_define(src, def, mb)
}

impl Mhc {
    const NAMES: [&'static str; 7] = [
        "cuda_mhc_sinkhorn",
        "cuda_mhc_post_mix",
        "cuda_mhc_scale_bias",
        "cuda_mhc_pre_mix",
        "cuda_mhc_pre_norm",
        "cuda_mhc_rms_proj",
        "cuda_mhc_rms_wide",
    ];
    const ENTRIES: [&'static str; 7] = [
        "tessera_mhc_sinkhorn",
        "tessera_mhc_post_mix",
        "tessera_mhc_scale_bias",
        "tessera_mhc_pre_mix",
        "tessera_mhc_pre_norm",
        "tessera_mhc_rms_proj",
        "tessera_mhc_rms_wide",
    ];

    fn kind_idx(&self) -> usize {
        match self.kind {
            MhcKind::Sinkhorn(..) => 0,
            MhcKind::PostMix(..) => 1,
            MhcKind::ScaleBias => 2,
            MhcKind::PreMix(_, _, None, _) => 3,
            MhcKind::PreMix(_, _, Some(_), _) => 4,
            MhcKind::Rms(.., false) => 5,
            MhcKind::Rms(.., true) => 6,
        }
    }

    fn guess(&self) -> f64 {
        match self.kind {
            MhcKind::Rms(..) => GUESS * 0.05,
            _ => GUESS * 0.1,
        }
    }

    fn sizes(&self) -> [usize; 2] {
        match self.kind {
            MhcKind::Sinkhorn(iters, ..) => [self.rows, iters],
            MhcKind::PostMix(dim, ..) | MhcKind::PreMix(dim, ..) => [self.rows, dim],
            MhcKind::ScaleBias => [self.rows, 24],
            MhcKind::Rms(k, ..) => [self.rows, k],
        }
    }

    fn work(&self) -> usize {
        match self.kind {
            MhcKind::Sinkhorn(iters, ..) => self.rows * 16 * iters,
            MhcKind::PostMix(dim, ..) | MhcKind::PreMix(dim, ..) => self.rows * 4 * dim,
            MhcKind::ScaleBias => self.rows * 24 * 2,
            MhcKind::Rms(k, ..) => self.rows * 24 * k,
        }
    }

    fn threads(&self) -> usize {
        match self.kind {
            MhcKind::Sinkhorn(..) | MhcKind::Rms(.., true) => 128,
            MhcKind::PostMix(..) => 64,
            MhcKind::PreMix(_, _, Some(_), _) => 512,
            _ => 256,
        }
    }

    fn smem(&self) -> usize {
        match self.kind {
            MhcKind::Rms(.., true) => 3 * (64 + 24) * 36 * 4,
            _ => 0,
        }
    }

    fn key(&self) -> u64 {
        let base = (
            self.kind_idx() as u8,
            self.rows,
            self.bf16,
            self.tune,
            self.min_blocks,
            self.fast_pre,
            self.pre_slots,
            self.stream,
        );
        match self.kind {
            MhcKind::Sinkhorn(iters, _, stride, off) => load_key((base, iters, stride, off)),
            MhcKind::PostMix(dim, _, fused, it, _, st, of, ro) => {
                load_key((base, dim, fused, it, st, of, ro))
            }
            MhcKind::ScaleBias => load_key(base),
            MhcKind::PreMix(dim, _, _, stride) => load_key((base, dim, stride)),
            MhcKind::Rms(k, ..) => load_key((base, k)),
        }
    }

    fn tuned(
        tree: &Tree,
        rows: usize,
        bf16: u8,
        port: &'static base::Port,
        kind: MhcKind,
        min_blocks: Option<usize>,
    ) -> Self {
        let tgt = plan_target(tree, rows);
        let tune = port.tune(&tree.knobs, &tgt);
        let stream = matches!(kind, MhcKind::PostMix(..) | MhcKind::PreMix(..))
            && MhcTune::at(&tree.knobs, tgt).stream() != 0;
        Self {
            kind,
            rows,
            bf16,
            port,
            tune,
            min_blocks,
            fast_pre: true,
            pre_slots: 1,
            stream,
        }
    }

    fn pre_mix_vec8(&self, dim: usize) -> bool {
        self.fast_pre && (self.bf16 & 9) == 9 && dim.is_multiple_of(8)
    }
}

fn mhc_accepts(k: &Mhc, input: usize, form: &dyn Stored) -> bool {
    let n = match k.kind {
        MhcKind::Sinkhorn(..) => 1,
        MhcKind::PostMix(..) | MhcKind::Rms(..) => 4,
        MhcKind::ScaleBias | MhcKind::PreMix(_, _, Some(_), _) => 3,
        MhcKind::PreMix(_, _, None, _) => 2,
    };
    input < n && form_bf16(form) == Some(flag_bf16(k.bf16, input as u8))
}

fn mhc_emits(k: &Mhc, form: &dyn Stored) -> bool {
    let bit = match k.kind {
        MhcKind::Sinkhorn(..) => 1,
        MhcKind::PostMix(..) | MhcKind::Rms(..) => 4,
        MhcKind::ScaleBias | MhcKind::PreMix(..) => 3,
    };
    form_bf16(form) == Some(flag_bf16(k.bf16, bit))
}

fn post_grid(r: usize, dim: usize, m: u8) -> (bool, usize) {
    let v8 = (m & 19) == 19 && dim.is_multiple_of(8);
    let bpr = (dim / if v8 { 8 } else { 4 }).div_ceil(64).max(1);
    (v8, (r * bpr).max(1))
}

fn mhc_load(k: &Mhc, _: usize) -> Option<Load> {
    let (r, m, group, mut trip) = (k.rows, k.bf16, k.threads(), Ops::default());
    let (blocks, trips, reads, wr, flight) = match k.kind {
        MhcKind::Sinkhorn(it, ..) => {
            (trip.float, trip.special) = (4.0, 1.0);
            let (b, rd, wr) = (
                r.div_ceil(8).max(1),
                flag_bytes(m, 0, r * 16),
                flag_bytes(m, 1, r * 16),
            );
            (b, it as f64, vec![rd], wr, 16.0)
        }
        MhcKind::PostMix(dim, ..) => {
            let (v8, blks) = post_grid(r, dim, m);
            (trip.loads, trip.stores, trip.float, trip.width) =
                (2.0, 1.0, 20.0, if v8 { 8.0 } else { 4.0 });
            let rd = flag_bytes(m, 0, r * 4 * dim) + flag_bytes(m, 1, r * dim);
            (blks, 4.0, vec![rd], flag_bytes(m, 4, r * 4 * dim), 32.0)
        }
        MhcKind::ScaleBias => {
            trip.float = 2.0;
            let n = (r * 24).max(1);
            (
                n.div_ceil(256),
                1.0,
                vec![(n * 2) as f64],
                (n * 2) as f64,
                8.0,
            )
        }
        MhcKind::PreMix(dim, _, None, _) => {
            let w = if k.pre_mix_vec8(dim) { 8 } else { 4 };
            (trip.loads, trip.stores, trip.float, trip.width) = (4.0, 1.0, 8.0, w as f64);
            let (blks, rd, wr) = (
                (r * (dim / w)).div_ceil(256).max(1),
                flag_bytes(m, 0, r * 4 * dim),
                flag_bytes(m, 3, r * dim),
            );
            (blks, 1.0, vec![rd], wr, (w * 4) as f64)
        }
        MhcKind::PreMix(dim, _, Some(_), _) => {
            let v8 = (m & 13) == 13 && dim.is_multiple_of(8);
            (trip.loads, trip.stores, trip.float, trip.width, trip.fresh) =
                (5.0, 1.0, 12.0, if v8 { 16.0 } else { 8.0 }, 1.0);
            let rd = flag_bytes(m, 0, r * 4 * dim);
            let trips = (dim / 8).div_ceil(512).max(1) as f64;
            (r.max(1), trips, vec![rd], flag_bytes(m, 3, r * dim), 64.0)
        }
        MhcKind::Rms(depth, _, false) => {
            (trip.loads, trip.float, trip.width) = (2.0, 24.0, 8.0);
            let mut reads = vec![flag_bytes(m, 0, r * depth); 24];
            reads.push(flag_bytes(m, 1, 24 * depth));
            let trips = (depth / 8).div_ceil(256).max(1) as f64;
            (24 * r.max(1), trips, reads, flag_bytes(m, 4, r * 24), 16.0)
        }
        MhcKind::Rms(depth, _, true) => {
            (trip.loads, trip.bf16_flops, trip.float, trip.width) = (5.5, 1536.0, 16.0, 8.0);
            let reads = vec![flag_bytes(m, 0, r * depth), flag_bytes(m, 1, 24 * depth)];
            let trips = (depth / 64).max(1) as f64;
            (
                r.div_ceil(64).max(1),
                trips,
                reads,
                flag_bytes(m, 4, r * 24),
                24.0,
            )
        }
    };
    Some(Load {
        threads: blocks * group,
        group,
        trips,
        trip,
        reads,
        written: wr,
        flight,
        group_bytes: k.smem() as f64,
    })
}

fn mhc_launches(k: &Mhc, step: &Step) -> Vec<Launch> {
    let (r, c, v) = (k.rows, Arg::count, Arg::value::<f32>);
    let mut args = Vec::new();
    let (extra, grid): (Vec<Arg>, (usize, usize)) = match &k.kind {
        MhcKind::Sinkhorn(it, eps, st, of) => {
            args.push(step.read(0));
            (
                vec![c(r), c(*it), v(eps), c(*st), c(*of)],
                (r.div_ceil(8).max(1), 1),
            )
        }
        MhcKind::PostMix(dim, sc, fu, it, se, st, of, ro) => {
            args.extend(crate::mhc_post_rms::post_read_args(
                step, *dim, *fu, *it, *st, *ro,
            ));
            let ex = vec![
                c(r),
                c(*dim),
                v(sc),
                c(usize::from(*fu)),
                c(*it),
                v(se),
                c(*st),
                c(*of),
            ];
            (ex, (post_grid(r, *dim, k.bf16).1, 1))
        }
        MhcKind::ScaleBias => {
            args.extend((0..3).map(|i| step.read(i)));
            (vec![c(r)], ((r * 24).max(1).div_ceil(256), 1))
        }
        MhcKind::PreMix(dim, hc, Some(ne), st) => {
            args.extend((0..3).map(|i| step.read(i)));
            (vec![c(r), c(*dim), v(hc), v(ne), c(*st)], (r.max(1), 1))
        }
        MhcKind::PreMix(dim, hc, None, st) => {
            args.extend((0..2).map(|i| step.read(i)));
            let w = if k.pre_mix_vec8(*dim) { 8 } else { 4 };
            (
                vec![c(r), c(*dim), v(hc), c(*st)],
                ((r * (*dim / w)).div_ceil(256).max(1), 1),
            )
        }
        MhcKind::Rms(depth, eps, false) => {
            args.extend((0..4).map(|i| step.read(i)));
            (vec![c(r), c(*depth), v(eps)], (r.max(1), 24))
        }
        MhcKind::Rms(depth, eps, true) => {
            args.extend((0..4).map(|i| step.read(i)));
            (vec![c(r), c(*depth), v(eps)], (r.div_ceil(64).max(1), 1))
        }
    };
    args.push(step.out());
    args.extend(extra);
    args.push(c(usize::from(k.bf16)));
    vec![Launch {
        args,
        shape: Shape::grid(grid, k.threads()),
    }]
}

fn peel_sinkhorn_step(tree: &Tree, cur: T, rank: usize) -> Option<(T, Option<f32>)> {
    let n = tree.node(cur);
    if n.term == Term::Stage(Stage::UnitSum) {
        return Some((n.args[0], None));
    }
    let Term::Op(Op::View(View::Slice {
        axis, ref start, ..
    })) = n.term
    else {
        return None;
    };
    if axis as usize != rank - 1 || tree.eval(start) != Some(0) || n.shape[rank - 1] != 4 {
        return None;
    }
    let us = n.args[0];
    if tree.root(us) || tree.node(us).term != Term::Stage(Stage::UnitSum) {
        return None;
    }
    let cat = tree.node(us).args[0];
    if tree.root(cat) || tree.node(cat).term != Term::Op(Op::View(View::Concat)) {
        return None;
    }
    let [x, pad] = tree.node(cat).args[..] else {
        return None;
    };
    if tree.root(pad) || tree.node(x).shape[rank - 1] != 4 || tree.node(pad).shape[rank - 1] != 1 {
        return None;
    }
    let Term::Stage(Stage::Shift(pad_eps)) = tree.node(pad).term else {
        return None;
    };
    let sc = tree.node(pad).args[0];
    if tree.root(sc) || !matches!(tree.node(sc).term, Term::Stage(Stage::Scale(v)) if v == 0.0) {
        return None;
    }
    let sl0 = tree.node(sc).args[0];
    if tree.root(sl0) {
        return None;
    }
    let Term::Op(Op::View(View::Slice {
        axis: a0,
        start: ref s0,
        ..
    })) = tree.node(sl0).term
    else {
        return None;
    };
    (a0 as usize == rank - 1
        && tree.eval(s0) == Some(0)
        && tree.node(sl0).shape[rank - 1] == 1
        && tree.node(sl0).args[0] == x)
        .then_some((x, Some(pad_eps)))
}

fn match_sinkhorn(tree: &Tree, at: T) -> Option<(T, usize, usize, f32, usize, usize)> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if rank < 2 || end.shape[rank - 2..] != [4, 4] {
        return None;
    }
    let (mut cur, mut steps, mut pad_eps) = (at, 0usize, None::<f32>);
    while let Some((perm, pe)) = peel_sinkhorn_step(tree, cur, rank) {
        if cur != at && tree.root(cur) {
            return None;
        }
        if let Some(v) = pe {
            if pad_eps.is_some_and(|p| (p - v).abs() > 1e-12) {
                return None;
            }
            pad_eps = Some(v);
        }
        steps += 1;
        let Term::Op(Op::View(View::Permute(order))) = &tree.node(perm).term else {
            return None;
        };
        if (pe.is_none() && tree.root(perm)) || !is_swap_last2(order, rank) {
            return None;
        }
        cur = tree.node(perm).args[0];
    }
    if steps == 0 || steps.is_multiple_of(2) || tree.root(cur) {
        return None;
    }
    let Term::Stage(Stage::Shift(eps)) = tree.node(cur).term else {
        return None;
    };
    if pad_eps.is_some_and(|p| (p - eps).abs() > 1e-12) {
        return None;
    }
    let sm = tree.node(cur).args[0];
    if tree.root(sm) || tree.node(sm).term != Term::Stage(Stage::Softmax) {
        return None;
    }
    let raw = strip_reshapes(tree, tree.node(sm).args[0]);
    let rows: usize = end.shape[..rank - 2].iter().product();
    let (src, stride, off) =
        peel_scaled_slice(tree, raw, rows, 8, 16).map_or((raw, 16, 0), |s| (s, 24, 8));
    Some((src, rows, steps.div_ceil(2), eps, stride, off))
}

fn propose_sinkhorn(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let out_b = form_bf16(writable(tree.node(at).form))?;
    let (src, rows, iters, eps, stride, off) = match_sinkhorn(tree, at)?;
    let mask = bf16_mask(&[form_bf16(tree.node(src).form)?, out_b]);
    let mb = MhcTune::at(&tree.knobs, plan_target(tree, rows)).sinkhorn_min_blocks();
    let kind = MhcKind::Sinkhorn(iters, eps, stride, off);
    Some(vec![Draft::new(
        Mhc::tuned(tree, rows, mask, port, kind, mb),
        [src],
        rows * 16,
    )])
}

fn match_mixed(tree: &Tree, t: T, rows: usize, dim: usize, rank: usize) -> Option<(T, T)> {
    let n = tree.node(t);
    if tree.root(t) || n.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (comb_t, h_t) = (n.args[0], n.args[1]);
    let cs = &tree.node(comb_t).shape;
    if cs.len() != rank
        || cs[rank - 2..] != [4, 4]
        || cs[..rank - 2].iter().product::<usize>() != rows
    {
        return None;
    }
    let Term::Op(Op::View(View::Permute(order))) = &tree.node(h_t).term else {
        return None;
    };
    if tree.root(h_t) || !is_swap_last2(order, rank) {
        return None;
    }
    let hyper = tree.node(h_t).args[0];
    let hs = &tree.node(hyper).shape;
    (hs.len() == rank
        && hs[rank - 2..] == [4, dim]
        && hs[..rank - 2].iter().product::<usize>() == rows)
        .then_some((hyper, comb_t))
}

fn match_scaled_y(
    tree: &Tree,
    t: T,
    rows: usize,
    dim: usize,
    rank: usize,
    slice: Option<(usize, usize)>,
) -> Option<(T, T)> {
    let n = tree.node(t);
    if tree.root(t) || n.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let peel_exp = |id: T, want: usize| match tree.node(id).term {
        Term::Op(Op::View(View::Expand { axis, .. }))
            if !tree.root(id) && axis as usize == want =>
        {
            Some(strip_reshapes(tree, tree.node(id).args[0]))
        }
        _ => None,
    };
    let (whole, want_off) = slice.map_or((rows, None), |(o, w)| (w, Some(o)));
    let try_pair = |yc: T, pc: T| -> Option<(T, T)> {
        let pc = match want_off {
            Some(wo) => {
                let (inner, o, w) = crate::mhc_post_rms::peel_row_slice(tree, pc, rows, rank)?;
                (o == wo && w == whole).then_some(inner)?
            }
            None => pc,
        };
        let (y, p) = (peel_exp(yc, rank - 2)?, peel_exp(pc, rank - 1)?);
        (tree.elements(y) == rows * dim && tree.elements(p) == whole * 4).then_some((y, p))
    };
    try_pair(n.args[0], n.args[1]).or_else(|| try_pair(n.args[1], n.args[0]))
}

fn peel_post(tree: &Tree, post: T, rows: usize) -> Option<(T, f32)> {
    if tree.root(post) {
        return None;
    }
    let Term::Stage(Stage::Scale(scale)) = tree.node(post).term else {
        return None;
    };
    let sl = tree.inner(
        tree.node(post).args[0],
        &Term::Stage(Stage::Act(Act::Sigmoid)),
    )?[0];
    Some((peel_scaled_slice(tree, sl, rows, 4, 4)?, scale))
}

/// Matched 4-stream post-mix operands and Sinkhorn parameters.
pub(crate) struct PostMixMatch {
    pub hyper: T,
    pub y: T,
    pub post: T,
    pub comb_in: T,
    pub rows: usize,
    pub row_off: usize,
    pub dim: usize,
    pub scale: f32,
    pub fused: bool,
    pub sh_it: usize,
    pub sh_eps: f32,
    pub sh_st: usize,
    pub sh_off: usize,
}

/// Matches a 4-stream post-mix node `at`.
pub(crate) fn match_post_mix(tree: &Tree, at: T) -> Option<PostMixMatch> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::Add) || rank < 2 || end.shape[rank - 2] != 4 {
        return None;
    }
    let dim = end.shape[rank - 1];
    if dim == 0 || !dim.is_multiple_of(4) {
        return None;
    }
    let rows: usize = end.shape[..rank - 2].iter().product();
    let pair = |mt, st| {
        let (mt_in, slice) = match crate::mhc_post_rms::peel_row_slice(tree, mt, rows, rank) {
            Some((inner, o, w)) => (inner, Some((o, w))),
            None => (mt, None),
        };
        let whole = slice.map_or(rows, |(_, w)| w);
        Some((
            match_mixed(tree, mt_in, whole, dim, rank)?,
            match_scaled_y(tree, st, rows, dim, rank, slice)?,
            slice.map_or(0, |(o, _)| o),
            whole,
        ))
    };
    let ((hyper, comb_t), (y, raw_post), row_off, whole) =
        pair(end.args[0], end.args[1]).or_else(|| pair(end.args[1], end.args[0]))?;
    let (post, scale, fused) =
        peel_post(tree, raw_post, whole).map_or((raw_post, 0.0, false), |(s, sc)| (s, sc, true));
    let (comb_in, sh_it, sh_eps, sh_st, sh_off) = if !tree.root(comb_t)
        && let Some((src, r2, it, eps, st, of)) = match_sinkhorn(tree, comb_t)
        && r2 == whole
    {
        (src, it, eps, st, of)
    } else {
        (comb_t, 0, 0.0, 16, 0)
    };
    Some(PostMixMatch {
        hyper,
        y,
        post,
        comb_in,
        rows,
        row_off,
        dim,
        scale,
        fused,
        sh_it,
        sh_eps,
        sh_st,
        sh_off,
    })
}

fn propose_post_mix(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let pm = match_post_mix(tree, at)?;
    let mask = bf16_mask(&[
        form_bf16(tree.node(pm.hyper).form)?,
        form_bf16(tree.node(pm.y).form)?,
        form_bf16(tree.node(pm.post).form)?,
        form_bf16(tree.node(pm.comb_in).form)?,
        form_bf16(writable(tree.node(at).form))?,
    ]);
    let tgt = plan_target(tree, pm.rows);
    let mhc_t = MhcTune::at(&tree.knobs, tgt);
    let has = |k| tree.knobs.at("mhc", k, &tgt).is_some();
    let mb = if has("mix_min_blocks") && !has("post_min_blocks") {
        mhc_t.mix_min_blocks()
    } else {
        mhc_t.post_min_blocks().or_else(|| mhc_t.mix_min_blocks())
    };
    let kind = MhcKind::PostMix(
        pm.dim, pm.scale, pm.fused, pm.sh_it, pm.sh_eps, pm.sh_st, pm.sh_off, pm.row_off,
    );
    Some(vec![Draft::new(
        Mhc::tuned(tree, pm.rows, mask, port, kind, mb),
        [pm.hyper, pm.y, pm.post, pm.comb_in],
        pm.rows * 4 * pm.dim,
    )])
}

/// Matches fused `hyper.mix` with sigmoid weights.
fn match_pre_mix(tree: &Tree, at: T) -> Option<(T, T, usize, usize, f32, usize)> {
    let n = tree.node(at);
    let Term::Op(Op::Mix(axis)) = n.term else {
        return None;
    };
    let (hyper, pre) = (n.args[0], n.args[1]);
    let hs = &tree.node(hyper).shape;
    let rank = hs.len();
    if rank < 2 || axis as usize != rank - 2 || hs[rank - 2] != 4 {
        return None;
    }
    let (dim, rows): (usize, usize) = (hs[rank - 1], hs[..rank - 2].iter().product());
    if dim == 0 || !dim.is_multiple_of(4) || rows == 0 || tree.root(pre) {
        return None;
    }
    let Term::Stage(Stage::Shift(hc_eps)) = tree.node(pre).term else {
        return None;
    };
    let sl = tree.inner(
        tree.node(pre).args[0],
        &Term::Stage(Stage::Act(Act::Sigmoid)),
    )?[0];
    let (scaled, stride) = peel_scaled_slice(tree, sl, rows, 0, 4).map_or_else(
        || (tree.elements(sl) == rows * 4).then_some((sl, 4)),
        |s| Some((s, 24)),
    )?;
    Some((hyper, scaled, rows, dim, hc_eps, stride))
}

fn propose_pre_mix(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let (mix_t, norm) = match end.term {
        Term::Stage(Stage::RmsNorm { eps }) => {
            if tree.root(end.args[0]) {
                return None;
            }
            (
                end.args[0],
                Some((strip_broadcast_views(tree, end.args[1]), eps)),
            )
        }
        _ => (at, None),
    };
    let (hyper, scaled, rows, dim, hc_eps, stride) = match_pre_mix(tree, mix_t)?;
    let (g_b, norm_eps) = match norm {
        Some((g, eps)) => (tree.node(g).shape == [dim])
            .then(|| (form_bf16(tree.node(g).form), Some(eps)))
            .and_then(|(b, e)| Some((b?, e)))?,
        None => (false, None),
    };
    let mask = bf16_mask(&[
        form_bf16(tree.node(hyper).form)?,
        form_bf16(tree.node(scaled).form)?,
        g_b,
        form_bf16(writable(end.form))?,
    ]);
    let mhc_t = MhcTune::at(&tree.knobs, plan_target(tree, rows));
    let mb = mhc_t.mix_min_blocks();
    let fast_pre = mhc_t.fast_pre() != 0;
    let pre_slots = dim.div_ceil(4096).clamp(1, mhc_t.pre_slots());
    let mut k = Mhc::tuned(
        tree,
        rows,
        mask,
        port,
        MhcKind::PreMix(dim, hc_eps, norm_eps, stride),
        mb,
    );
    k.fast_pre = fast_pre;
    k.pre_slots = pre_slots;
    let draft = match norm {
        Some((g, _)) => Draft::new(k, [hyper, scaled, g], rows * dim),
        None => Draft::new(k, [hyper, scaled], rows * dim),
    };
    Some(vec![draft])
}

fn strip_broadcast_views(tree: &Tree, mut t: T) -> T {
    while !tree.root(t)
        && matches!(
            tree.node(t).term,
            Term::Op(Op::View(View::Reshape(_) | View::Expand { .. }))
        )
    {
        t = tree.node(t).args[0];
    }
    t
}

fn match_scale_slice(tree: &Tree, t: T, want_start: u64, want_len: usize) -> Option<T> {
    let n = tree.node(t);
    if !matches!(n.term, Term::Op(Op::View(View::Expand { axis: 0, .. }))) || n.shape != [want_len]
    {
        return None;
    }
    let sl = tree.node(n.args[0]);
    let Term::Op(Op::View(View::Slice {
        axis: 0, ref start, ..
    })) = sl.term
    else {
        return None;
    };
    let sc = sl.args[0];
    if *start != tessera_graph::DimExpr::Const(want_start)
        || sl.shape != [1]
        || tree.node(sc).shape != [3]
    {
        return None;
    }
    let inner = match tree.node(sc).term {
        Term::Stage(Stage::Scale(v)) if (v - 1.0).abs() < 1e-6 => tree.node(sc).args[0],
        _ => sc,
    };
    (tree.node(inner).shape == [3]).then_some(inner)
}

fn match_hc_scales(tree: &Tree, t: T) -> Option<T> {
    let n2 = tree.node(strip_broadcast_views(tree, t));
    if !matches!(n2.term, Term::Op(Op::View(View::Concat))) || n2.shape != [24] {
        return None;
    }
    let n1 = tree.node(n2.args[0]);
    if !matches!(n1.term, Term::Op(Op::View(View::Concat))) || n1.shape != [8] {
        return None;
    }
    let (s0, s1, s2) = (
        match_scale_slice(tree, n1.args[0], 0, 4)?,
        match_scale_slice(tree, n1.args[1], 1, 4)?,
        match_scale_slice(tree, n2.args[1], 2, 16)?,
    );
    (s0 == s1 && s1 == s2).then_some(s0)
}

fn try_rms_proj(
    tree: &Tree,
    at: T,
    proj: T,
    scale: T,
    base: T,
    rows: usize,
    port: &'static base::Port,
) -> Option<Vec<Draft>> {
    let valid_dim = |n: usize| n > 0 && u32::try_from(n).is_ok();
    if !valid_dim(rows) || tree.root(proj) {
        return None;
    }
    let (rms_id, w_id) = match (&tree.node(proj).term, &tree.node(proj).args[..]) {
        (Term::Op(Op::Matmul), [r, w]) if tree.leaf(*w) && !tree.root(*r) => (*r, *w),
        _ => return None,
    };
    let (&[24, depth], &Term::Stage(Stage::Rms { eps })) =
        (&tree.node(w_id).shape[..], &tree.node(rms_id).term)
    else {
        return None;
    };
    let x_id = strip_reshapes(tree, tree.node(rms_id).args[0]);
    if !valid_dim(depth) || !depth.is_multiple_of(8) || tree.elements(x_id) != rows * depth {
        return None;
    }
    let (x_bf16, w_bf16) = (
        form_bf16(tree.node(x_id).form)?,
        form_bf16(tree.node(w_id).form)?,
    );
    let mask = bf16_mask(&[
        x_bf16,
        w_bf16,
        form_bf16(tree.node(scale).form)?,
        form_bf16(tree.node(base).form)?,
        form_bf16(writable(tree.node(at).form))?,
    ]);
    let inputs = [x_id, w_id, scale, base];
    let mk = |wide: bool| {
        Draft::new(
            Mhc::tuned(tree, rows, mask, port, MhcKind::Rms(depth, eps, wide), None),
            inputs,
            rows * 24,
        )
        .choice(usize::from(wide))
    };
    let mut drafts = vec![mk(false)];
    if rows >= 16 && x_bf16 && depth.is_multiple_of(64) {
        drafts.push(mk(true));
    }
    Some(drafts)
}

/// Matches a 24-column mHC scale+bias node `at`.
pub(crate) fn match_scale_bias_site(tree: &Tree, at: T) -> Option<(T, T, T, usize)> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::Add) || rank < 2 || end.shape[rank - 1] != 24 {
        return None;
    }
    let rows: usize = end.shape[..rank - 1].iter().product();
    let try_pair = |mul_t: T, bias_t: T| -> Option<(T, T, T)> {
        let (base, mn) = (strip_broadcast_views(tree, bias_t), tree.node(mul_t));
        if tree.node(base).shape != [24] || mn.term != Term::Stage(Stage::Mul) {
            return None;
        }
        let (ma, mb) = (mn.args[0], mn.args[1]);
        let (proj, scale) = match_hc_scales(tree, mb)
            .map(|s| (ma, s))
            .or_else(|| match_hc_scales(tree, ma).map(|s| (mb, s)))?;
        (tree.elements(proj) == rows * 24).then_some((proj, scale, base))
    };
    let (proj, scale, base) =
        try_pair(end.args[0], end.args[1]).or_else(|| try_pair(end.args[1], end.args[0]))?;
    Some((proj, scale, base, rows))
}

fn propose_scale_bias(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let (proj, scale, base, rows) = match_scale_bias_site(tree, at)?;
    if let Some(fused) = try_rms_proj(tree, at, proj, scale, base, rows, port) {
        return Some(fused);
    }
    let end = tree.node(at);
    let mask = bf16_mask(&[
        form_bf16(tree.node(proj).form)?,
        form_bf16(tree.node(scale).form)?,
        form_bf16(tree.node(base).form)?,
        form_bf16(writable(end.form))?,
    ]);
    let mb = MhcTune::at(&tree.knobs, plan_target(tree, rows)).mix_min_blocks();
    Some(vec![Draft::new(
        Mhc::tuned(tree, rows, mask, port, MhcKind::ScaleBias, mb),
        [proj, scale, base],
        rows * 24,
    )])
}

fn propose_hc_proj(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let mut out = crate::mhc_post_rms::propose_post_rms(tree, at, port).unwrap_or_default();
    if let Some(sb) = propose_scale_bias(tree, at, port) {
        out.extend(sb);
    }
    (!out.is_empty()).then_some(out)
}

fn check(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    propose_sinkhorn(tree, at, port)
        .or_else(|| propose_post_mix(tree, at, port))
        .or_else(|| propose_hc_proj(tree, at, port))
        .or_else(|| propose_pre_mix(tree, at, port))
        .map(Ok)
}

kernel_file! {
    file = "mhc.cu",
    rule = "cuda_mhc",
    check = check,
    concrete {
        sinkhorn_threads: MHC_SINKHORN_THREADS = 128;
        mix_threads: MHC_MIX_THREADS = 256;
        post_threads: MHC_POST_THREADS = 64;
        pre_threads: MHC_PRE_THREADS = 512;
    }
}

pub(crate) use base::{Port as MhcPort, Tune as MhcPortTune};
