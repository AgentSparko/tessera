//! Fused CUDA KFly target-tap melding kernels.

use crate::kit::{flag_bf16, flag_bytes, form_bf16, kernel_file, plan_target};
use tessera_device::{Backend, needs};
use tessera_graph::{Op, Order, Select, Stage, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Shape, Step, T, Term, Tree, load_key,
};

const THREADS: usize = 128;
const BLOCK_W: usize = 128;
const TC_SMEM: usize = 16 * 136 * 2;
const MAX_WIDTH: usize = (u32::MAX as usize) - THREADS;
const MAX_GRID_X: usize = i32::MAX as usize;

kernel_file! {
    kernel = "kfly_meld",
    file = "kfly_meld.cu",
    rule = "cuda_kfly_meld",
    check = check_kfly_meld,
    concrete {
        km_threads: KM_THREADS = 128;
        km_tc: KM_TC = 1, knob 0..=1;
        km_tc_blocks: KM_TC_BLOCKS = 4, knob 1..=8;
    }
}

const ENTRIES: [&str; 6] = [
    "cuda_kfly_meld_linear",
    "cuda_kfly_meld_l3",
    "cuda_kfly_meld_l3_sign",
    "cuda_kfly_meld_linear_tc",
    "cuda_kfly_meld_l3_tc",
    "cuda_kfly_meld_l3_sign_tc",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Kind {
    Linear,
    L3,
    L3Sign,
}

impl Kind {
    fn grid_x(self, rows: usize, meld_w: usize, tc: bool) -> usize {
        let raw = rows * (meld_w / (BLOCK_W << usize::from(self != Self::Linear)));
        if tc {
            raw.div_ceil(if self == Self::Linear { 16 } else { 8 })
        } else {
            raw
        }
    }
}

fn km_needs(k: &KflyMeld) -> tessera_lower::Needs {
    let smem = if k.tc {
        TC_SMEM
    } else {
        BLOCK_W * (4 << usize::from(k.kind != Kind::Linear))
    };
    tessera_lower::Needs {
        bf16_tile: k.tc,
        ..needs(Backend::Cuda, smem, THREADS)
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_kfly_meld",
    sizes = [self.rows, self.meld_w, self.total_w],
    work = self.rows * (self.meld_w * BLOCK_W + self.total_w),
    guess = GUESS * if self.tc { 0.05 } else { 0.1 },
    order = Order::PerConfig,
    accepts = km_accepts,
    emits = km_emits,
    needs = km_needs(self),
    source = PORT.source(self.tune, ENTRIES[usize::from(self.tc) * 3 + self.kind as usize]),
    launches = km_launches,
    load = km_load,
    load_key = load_key((self.kind, self.rows, self.meld_w, self.total_w, self.topk, self.experts, self.flags, self.tc, self.tune)),
)]
struct KflyMeld {
    kind: Kind,
    rows: usize,
    meld_w: usize,
    total_w: usize,
    topk: usize,
    experts: usize,
    flags: u8,
    tc: bool,
    tune: base::Tune,
}

fn km_accepts(k: &KflyMeld, i: usize, f: &dyn Stored) -> bool {
    match (k.kind, i) {
        (_, 0..=2) => form_bf16(f) == Some(flag_bf16(k.flags, i as u8)),
        (Kind::L3 | Kind::L3Sign, 3) => f.name() == "u32",
        (Kind::L3 | Kind::L3Sign, 4) => form_bf16(f) == Some(flag_bf16(k.flags, 4)),
        (Kind::L3Sign, 5) => form_bf16(f) == Some(flag_bf16(k.flags, 5)),
        _ => false,
    }
}

fn km_emits(k: &KflyMeld, f: &dyn Stored) -> bool {
    form_bf16(f) == Some(flag_bf16(k.flags, 3))
}

fn km_launches(k: &KflyMeld, step: &Step) -> Vec<Launch> {
    let n_in = [3, 5, 6][k.kind as usize];
    let mut args: Vec<Arg> = (0..n_in).map(|i| step.read(i)).collect();
    args.extend([
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.meld_w),
        Arg::count(k.total_w),
    ]);
    if k.kind != Kind::Linear {
        args.extend([Arg::count(k.topk), Arg::count(k.experts)]);
    }
    args.push(Arg::count(usize::from(k.flags)));
    vec![Launch {
        args,
        shape: Shape::grid((k.kind.grid_x(k.rows, k.meld_w, k.tc), 1), THREADS),
    }]
}

fn km_load(k: &KflyMeld, _: usize) -> Option<Load> {
    let mut reads = vec![
        flag_bytes(k.flags, 0, k.rows * k.total_w),
        flag_bytes(k.flags, 1, k.meld_w),
        flag_bytes(k.flags, 2, BLOCK_W * BLOCK_W),
    ];
    if k.kind != Kind::Linear {
        reads.extend([(k.rows * k.topk * 4) as f64, flag_bytes(k.flags, 4, k.rows)]);
    }
    if k.kind == Kind::L3Sign {
        reads.push(flag_bytes(k.flags, 5, k.rows * k.meld_w));
    }
    Some(Load {
        threads: k.kind.grid_x(k.rows, k.meld_w, k.tc) * THREADS,
        group: THREADS,
        trips: 1.0,
        reads,
        written: flag_bytes(k.flags, 3, k.rows * k.total_w),
        flight: THREADS as f64,
        ..Load::default()
    })
}

fn slice1(tree: &Tree, t: T, want_start: usize, want_len: usize) -> Option<T> {
    let n = tree.node(t);
    let Term::Op(Op::View(View::Slice {
        axis: 1, ref start, ..
    })) = n.term
    else {
        return None;
    };
    (tree.eval(start)? as usize == want_start && n.shape.len() == 2 && n.shape[1] == want_len)
        .then_some(n.args[0])
}

fn embed_top1(tree: &Tree, t: T, rows: usize, cols: usize) -> Option<(T, T, usize, usize)> {
    let rn = tree.node(t);
    let sl =
        matches!(rn.term, Term::Op(Op::View(View::Reshape(_)))).then(|| tree.node(rn.args[0]))?;
    let Term::Op(Op::View(View::Slice {
        axis: 1, ref start, ..
    })) = sl.term
    else {
        return None;
    };
    let ga = (rn.shape == [rows, cols] && tree.eval(start)? == 0 && sl.shape == [rows, 1, cols])
        .then(|| tree.node(sl.args[0]))?;
    let (tn, idn) = matches!(ga.term, Term::Op(Op::Select(Select::Gather)))
        .then(|| (tree.node(ga.args[0]), tree.node(ga.args[1])))?;
    (idn.form.name() == "u32"
        && idn.shape.len() == 2
        && idn.shape[0] == rows
        && idn.shape[1] > 0
        && tn.shape.len() == 2
        && tn.shape[1] == cols
        && tn.shape[0] > 0
        && form_bf16(tn.form).is_some())
    .then_some((ga.args[1], ga.args[0], idn.shape[1], tn.shape[0]))
}

fn core_mm(tree: &Tree, mm_t: T) -> Option<(T, T, T, usize, usize)> {
    let mm = tree.node(mm_t);
    let (xr_t, h128) = matches!(mm.term, Term::Op(Op::Matmul)).then(|| (mm.args[0], mm.args[1]))?;
    let xr = tree.node(xr_t);
    let mul = (tree.node(h128).shape == [BLOCK_W, BLOCK_W]
        && form_bf16(tree.node(h128).form).is_some()
        && matches!(xr.term, Term::Op(Op::View(View::Reshape(_))))
        && xr.shape.len() == 2
        && xr.shape[1] == BLOCK_W)
        .then(|| tree.node(xr.args[0]))?;
    let (rows, meld_w) = (mul.term == Term::Stage(Stage::Mul) && mul.shape.len() == 2)
        .then(|| (mul.shape[0], mul.shape[1]))?;
    let blocks =
        (rows > 0 && meld_w > 0 && meld_w.is_multiple_of(BLOCK_W)).then_some(meld_w / BLOCK_W)?;
    if xr.shape[0] != rows * blocks || mm.shape != [rows * blocks, BLOCK_W] {
        return None;
    }
    let (a, b) = (mul.args[0], mul.args[1]);
    let (x, s) = match (tree.node(a).shape.as_slice(), tree.node(b).shape.as_slice()) {
        (sa, sb) if sa == [rows, meld_w] && sb == [meld_w] => (a, b),
        (sa, sb) if sb == [rows, meld_w] && sa == [meld_w] => (b, a),
        _ => return None,
    };
    (form_bf16(tree.node(x).form).is_some() && form_bf16(tree.node(s).form).is_some())
        .then_some((x, s, h128, rows, meld_w))
}

fn core_reshaped(tree: &Tree, t: T) -> Option<(T, T, T, usize, usize)> {
    let n = tree.node(t);
    let c = (matches!(n.term, Term::Op(Op::View(View::Reshape(_)))) && n.shape.len() == 2)
        .then(|| core_mm(tree, n.args[0]))??;
    (n.shape == [c.3, c.4]).then_some(c)
}

fn half_swap(tree: &Tree, t: T) -> Option<(T, T, T, usize, usize)> {
    let add = tree.node(t);
    let (rows, meld_w) = (add.term == Term::Stage(Stage::Add) && add.shape.len() == 2)
        .then(|| (add.shape[0], add.shape[1]))?;
    let half = (rows > 0 && meld_w.is_multiple_of(BLOCK_W * 2)).then_some(meld_w / 2)?;
    let try_pair = |prod: T, lh: T| {
        let pn = tree.node(prod);
        if pn.term != Term::Stage(Stage::Mul) || tree.node(lh).shape != [rows, meld_w] {
            return None;
        }
        let check = |diff: T, exp: T| {
            let dn = tree.node(diff);
            let neg = |u: T| {
                matches!(tree.node(u).term, Term::Stage(Stage::Scale(v)) if (v + 1.0).abs() < 1e-6)
                    && tree.node(u).args[0] == lh
            };
            let sw = (dn.term == Term::Stage(Stage::Add)).then(|| {
                if neg(dn.args[1]) {
                    Some(dn.args[0])
                } else if neg(dn.args[0]) {
                    Some(dn.args[1])
                } else {
                    None
                }
            })??;
            let (swn, en) = (tree.node(sw), tree.node(exp));
            let ok_v = matches!(swn.term, Term::Op(Op::View(View::Concat)))
                && swn.args.len() == 2
                && slice1(tree, swn.args[0], half, half) == Some(lh)
                && slice1(tree, swn.args[1], 0, half) == Some(lh)
                && matches!(en.term, Term::Op(Op::View(View::Expand { axis: 1, .. })))
                && en.shape == [rows, meld_w];
            let (ids, tbl, topk, exp_n) = ok_v.then(|| embed_top1(tree, en.args[0], rows, 1))??;
            Some((lh, ids, tbl, topk, exp_n))
        };
        check(pn.args[0], pn.args[1]).or_else(|| check(pn.args[1], pn.args[0]))
    };
    try_pair(add.args[0], add.args[1]).or_else(|| try_pair(add.args[1], add.args[0]))
}

type Matched = (Kind, Vec<T>, usize, usize, usize, usize, usize);

fn match_inner(tree: &Tree, t: T) -> Option<Matched> {
    let tn = tree.node(t);
    let (rows, meld_w) = (tn.shape.len() == 2).then(|| (tn.shape[0], tn.shape[1]))?;
    let (mixed, sign) = if tn.term == Term::Stage(Stage::Mul) {
        embed_top1(tree, tn.args[1], rows, meld_w)
            .map(|s| (tn.args[0], Some(s)))
            .or_else(|| embed_top1(tree, tn.args[0], rows, meld_w).map(|s| (tn.args[1], Some(s))))
            .unwrap_or((t, None))
    } else {
        (t, None)
    };
    if let Some((lh, ids, sw, topk, experts)) = half_swap(tree, mixed) {
        let (x, s, h, cr, cw) = core_reshaped(tree, lh)?;
        let mut reads = ((cr, cw) == (rows, meld_w)).then(|| vec![x, s, h, ids, sw])?;
        let kind = match sign {
            Some((si, st, sk, se)) if (si, sk, se) == (ids, topk, experts) => {
                reads.push(st);
                Kind::L3Sign
            }
            Some(_) => return None,
            None => Kind::L3,
        };
        return Some((kind, reads, rows, meld_w, meld_w, topk, experts));
    }
    let (x, s, h, rows, meld_w) = sign
        .is_none()
        .then(|| core_mm(tree, mixed).or_else(|| core_reshaped(tree, mixed)))??;
    Some((Kind::Linear, vec![x, s, h], rows, meld_w, meld_w, 0, 0))
}

fn check_kfly_meld(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    let n = tree.node(at);
    if n.shape.len() != 2 {
        return None;
    }
    // Fuse KV concat wrapper with RoPE tail.
    let (kind, reads, rows, meld_w, total_w, topk, experts) =
        if matches!(n.term, Term::Op(Op::View(View::Concat)))
            && n.args.len() == 2
            && let Some(mut m) = match_inner(tree, n.args[0])
            && let Some(tail) = n.shape[1].checked_sub(m.3).filter(|&t| t > 0)
            && let (Some(kv0), Some(kv1)) = (
                slice1(tree, m.1[0], 0, m.3),
                slice1(tree, n.args[1], m.3, tail),
            )
            && kv0 == kv1
            && tree.node(kv0).shape == [m.2, m.3 + tail]
            && form_bf16(tree.node(kv0).form).is_some()
        {
            m.1[0] = kv0;
            m.4 = m.3 + tail;
            m
        } else {
            match_inner(tree, at)?
        };
    let gx = kind.grid_x(rows, meld_w, false);
    let ok = total_w.is_multiple_of(4)
        && total_w <= MAX_WIDTH
        && (1..=MAX_GRID_X).contains(&gx)
        && [rows, meld_w, total_w, topk, experts]
            .into_iter()
            .all(|v| u32::try_from(v).is_ok());
    if !ok {
        return None;
    }
    let bf = |t| form_bf16(tree.node(t).form);
    let mut flags = u8::from(bf(at)?) << 3;
    for (bit, idx) in [(0, 0), (1, 1), (2, 2), (4, 4), (5, 5)] {
        if let Some(&t) = reads.get(idx) {
            flags |= u8::from(bf(t)?) << bit;
        }
    }
    let base = KflyMeld {
        kind,
        rows,
        meld_w,
        total_w,
        topk,
        experts,
        flags,
        tc: false,
        tune: port.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    let mut drafts = Vec::with_capacity(2);
    if base.tune.km_tc() != 0 && flag_bf16(flags, 0) {
        drafts.push(
            Draft::new(KflyMeld { tc: true, ..base }, reads.clone(), rows * total_w).choice(0),
        );
    }
    drafts.push(Draft::new(base, reads, rows * total_w).choice(1));
    Some(Ok(drafts))
}
