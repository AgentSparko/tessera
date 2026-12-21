//! Fused CUDA shared-expert ReLU^2 K4 trellis kernels and rule.

use tessera_cuda_rocm_trellis::{
    DtrTune, TrellisPrep, dense_pick, dtr_ks, dtr_needs, dtr_tile, find_matmul, plan_target,
    pre_sk_splits, resolve_tile,
};
use tessera_device::io::{BLOCK, RocmSource, THREADS, weight_x_accepts, x_accepts};
use tessera_device::{Dense, cuda_rule, io_defs};
use tessera_graph::{Act, Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
};

pub(crate) const SHARED_RELU2: &str = include_str!("shared_relu2.cu");
tessera_device::device_module!(
    shared_relu2_source,
    shared_relu2_source_with = Cuda("shared_relu2.kernel", SHARED_RELU2)
);

tessera_lower::knob_table! {
    kernel "trellis_shared_relu2" as SharedRelu2Tune;
    evict, knob 0..=1, unset;
}

const RULE: &str = "trellis_turned";
const DEC_UP_ROT: u8 = 0;
const DEC_UP_RELU2: u8 = 1;
const DEC_DN_PREROT: u8 = 2;
const PRE_UP_ROT: u8 = 3;
const PRE_UP_RELU2: u8 = 4;
const PRE_DN: u8 = 5;
const F_X: u8 = 2;
const F_Y: u8 = 4;
const F_R_RELU: u8 = 8;
const F_R_SQ: u8 = 16;

fn pre_len(m: usize, k: usize) -> usize {
    m.div_ceil(64) * (k / BLOCK) * 8 * 512
}
fn is_sr2_k4(d: &Dense) -> bool {
    d.turned() && d.k2 == 8 && matches!(d.book, 1 | 3)
}
fn is_bf16(name: &str) -> Option<bool> {
    (name == "bf16" || name == "f32").then_some(name == "bf16")
}

/// Matches `Mul(r, r)` where `r = Act::Relu(up)` or `Act::Relu(cap * tanh(up / cap))`.
fn match_relu2(tree: &Tree, at: T) -> Option<(T, bool, bool, u32)> {
    let n = tree.node(at);
    if n.term != Term::Stage(Stage::Mul) || n.args.len() != 2 || n.args[0] != n.args[1] {
        return None;
    }
    let (sq_bf16, r) = (is_bf16(n.form.name())?, n.args[0]);
    if tree.leaf(r) || tree.outputs.iter().any(|(o, _)| *o == r) || tree.appends(r) {
        return None;
    }
    let rn = tree.node(r);
    if rn.term != Term::Stage(Stage::Act(Act::Relu)) || rn.args.len() != 1 {
        return None;
    }
    let relu_bf16 = is_bf16(rn.form.name())?;
    let (up, clamp_bits) = match tessera_lower::sites::Coded::softcap(tree, rn.args[0]) {
        Some((x, cap)) => (x, cap.to_bits()),
        None => (rn.args[0], 0),
    };
    (!tree.root(up) && tree.elements(up) == tree.elements(at))
        .then_some((up, relu_bf16, sq_bf16, clamp_bits))
}

fn sr2_name(k: &SharedRelu2) -> &'static str {
    const N: [&str; 6] = [
        "trellis_sr2_up_rot",
        "trellis_sr2_up_relu2",
        "trellis_sr2_dn_prerot",
        "trellis_sr2_pre_up_rot",
        "trellis_sr2_pre_up_relu2",
        "trellis_sr2_pre_dn",
    ];
    k.4.suffixed(N[k.0 as usize])
}

fn sr2_entry(k: &SharedRelu2) -> &'static str {
    const DEC: [[&str; 2]; 9] = [
        ["dtr_sr2_up_mul1_t1", "dtr_sr2_up_mul1_t1s"],
        ["dtr_sr2_up_mul1_t2", "dtr_sr2_up_mul1_t2s"],
        ["dtr_sr2_up_mul1_t4", "dtr_sr2_up_mul1_t4s"],
        ["dtr_sr2_r2_mul1_t1", "dtr_sr2_r2_mul1_t1s"],
        ["dtr_sr2_r2_mul1_t2", "dtr_sr2_r2_mul1_t2s"],
        ["dtr_sr2_r2_mul1_t4", "dtr_sr2_r2_mul1_t4s"],
        ["dtr_sr2_dn_mul1_t1", "dtr_sr2_dn_mul1_t1s"],
        ["dtr_sr2_dn_mul1_t2", "dtr_sr2_dn_mul1_t2s"],
        ["dtr_sr2_dn_mul1_t4", "dtr_sr2_dn_mul1_t4s"],
    ];
    const PRE: [[&str; 2]; 12] = [
        ["dtr_sr2_pre_mul1_t4r", "dtr_sr2_pre_mul1_t4rs"],
        ["dtr_sr2_pre_mul1_t4u", "dtr_sr2_pre_mul1_t4us"],
        ["dtr_sr2_pre_mul1_t4", "dtr_sr2_pre_mul1_t4s"],
        ["dtr_sr2_pre_mul1_t8r", "dtr_sr2_pre_mul1_t8rs"],
        ["dtr_sr2_pre_mul1_t8u", "dtr_sr2_pre_mul1_t8us"],
        ["dtr_sr2_pre_mul1_t8", "dtr_sr2_pre_mul1_t8s"],
        ["dtr_sr2_pre_mul1_t12r", "dtr_sr2_pre_mul1_t12rs"],
        ["dtr_sr2_pre_mul1_t12u", "dtr_sr2_pre_mul1_t12us"],
        ["dtr_sr2_pre_mul1_t12", "dtr_sr2_pre_mul1_t12s"],
        ["dtr_sr2_pre_mul1_t16r", "dtr_sr2_pre_mul1_t16rs"],
        ["dtr_sr2_pre_mul1_t16u", "dtr_sr2_pre_mul1_t16us"],
        ["dtr_sr2_pre_mul1_t16", "dtr_sr2_pre_mul1_t16s"],
    ];
    let (ks, tile, _) = k.2;
    if k.0 <= DEC_DN_PREROT {
        let ti = usize::from(tile >= 16) + usize::from(tile >= 32);
        return DEC[k.0 as usize * 3 + ti][usize::from(ks > 1)];
    }
    let ti = match tile {
        32 => 0,
        64 => 1,
        96 => 2,
        _ => 3,
    };
    PRE[ti * 3 + (k.0 - PRE_UP_ROT).min(2) as usize][usize::from(ks > 1)]
}

fn sr2_needs(k: &SharedRelu2) -> Needs {
    let (mx, rot) = (k.0 >= PRE_UP_ROT, k.0 == PRE_UP_ROT);
    let smem = match (k.0, k.2.1, rot) {
        (DEC_DN_PREROT, 8, _) => 8_192,
        (DEC_UP_ROT | DEC_UP_RELU2 | DEC_DN_PREROT, _, _) => 16_416,
        (_, 32, true) => 21_248,
        (_, 32, false) => 16_896,
        (_, 64, true) => 21_248,
        (_, 64, false) => 17_408,
        (_, 96, _) => 26_112,
        (_, _, true) => 42_496,
        (_, _, false) => 34_816,
    };
    let mut n = dtr_needs(smem);
    n.mxfp8_tile = mx;
    n
}

fn sr2_source(k: &SharedRelu2) -> Source {
    let (kv, nt, bd) = match (k.0 <= DEC_DN_PREROT, k.2.1) {
        (true, 8) if k.0 == DEC_DN_PREROT => (1, 0, "SR2_DEC_DN_T1_BLK"),
        (true, 8) => (1, 0, "SR2_DEC_T1_BLK"),
        (true, 16) => (1, 0, "SR2_DEC_T2_BLK"),
        (true, _) => (1, 0, "SR2_DEC_T4_BLK"),
        (false, 128) => (2, 16, "SR2_PRE_T16_BLK"),
        (false, 96) => (2, 12, "SR2_PRE_T12_BLK"),
        (false, 64) => (2, 8, "SR2_PRE_T8_BLK"),
        (false, _) => (2, 4, "SR2_PRE_T4_BLK"),
    };
    let mut defs = vec![("SR2_ONLY_KIND", kv)];
    for (on, name, val) in [
        (nt > 0, "SR2_ONLY_NT", nt),
        (k.3 & F_R_RELU != 0, "SR2_RELU_BF16", 1),
        (k.3 & F_R_SQ != 0, "SR2_SQ_BF16", 1),
        (k.6 != 1, "SR2_BOOK", k.6 as usize),
        (k.7 != 0, "SR2_CLAMP_BITS", k.7 as usize),
    ] {
        defs.extend(on.then_some((name, val)));
    }
    defs.extend(k.2.2.map(|v| (bd, v as usize)));
    defs.extend(k.5.map(|v| ("SR2_EVICT", v as usize)));
    let io = io_defs(defs, k.3 & F_X != 0, k.3 & F_Y != 0, false);
    shared_relu2_source_with(sr2_entry(k), io)
}

/// Fused CUDA K4 shared-expert ReLU^2 decode and prefill kernel.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = sr2_name(self),
    sizes = [self.1[0], self.1[1], self.1[2]],
    work = self.1[0] * self.1[1] * self.1[2],
    accepts = weight_x_accepts(input, self.3 & F_X != 0, self.4, form),
    emits = x_accepts(self.3 & F_Y != 0, form),
    needs = sr2_needs(self),
    order = Order::PerConfig,
    source = sr2_source(self),
    launches = sr2_launches,
    load = sr2_load,
    load_key = sr2_key(self),
    unproven,
)]
struct SharedRelu2(
    u8,
    [usize; 3],
    (usize, usize, Option<u32>),
    u8,
    &'static dyn Stored,
    Option<u32>,
    u32,
    u32,
);

fn sr2_key(k: &SharedRelu2) -> u64 {
    tessera_lower::load_key((k.0, k.1, k.2, k.3, k.4.name(), k.5, k.6, k.7))
}

fn sr2_load(k: &SharedRelu2, _: usize) -> Option<Load> {
    let ([m, n, kk], (ks, tile, _)) = (k.1, k.2);
    let groups = (n / BLOCK) * ks * m.div_ceil(tile);
    let x_b = if k.0 <= DEC_DN_PREROT {
        2 + 2 * usize::from(k.0 != DEC_DN_PREROT && k.3 & F_X == 0)
    } else {
        1
    };
    let y_b = match k.0 {
        DEC_UP_ROT => 2,
        PRE_UP_ROT => 1,
        _ => 2 + 2 * usize::from(k.3 & F_Y == 0),
    };
    let wb = k.4.bytes(n * kk) as f64;
    let mut reads = vec![wb, (x_b * m * kk) as f64, (4 * n) as f64];
    reads.extend(matches!(k.0, DEC_UP_ROT | DEC_UP_RELU2).then_some((4 * kk) as f64));
    reads.extend(matches!(k.0, DEC_UP_ROT | PRE_UP_ROT).then_some((4 * n) as f64));
    let l2_dn = k.0 == PRE_DN && ks > 1 && 4 * ks * m * n <= (4 << 20);
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (kk / BLOCK).div_ceil(ks) as f64,
        reads,
        written: (y_b * if l2_dn { 1 } else { ks } * m * n) as f64,
        flight: 1024.0,
        ..Load::default()
    })
}

fn sr2_launches(k: &SharedRelu2, step: &Step) -> Vec<Launch> {
    let ([m, n, kk], (ks, tile, _)) = (k.1, k.2);
    let shape = Shape::grid(((n / BLOCK) * ks, m.div_ceil(tile)), THREADS);
    let (r, out) = (|i| step.read(i), || step.out());
    let (am, an, ak) = (Arg::count(m), Arg::count(n), Arg::count(kk));
    let args = if k.0 <= DEC_DN_PREROT {
        let (su, sv, sd) = match k.0 {
            DEC_UP_ROT => (r(2), r(3), r(4)),
            DEC_UP_RELU2 => (r(2), r(3), r(0)),
            _ => (r(0), r(2), r(0)),
        };
        let (p, c) = match ks > 1 {
            true => (step.out_at(1), step.out_at(2)),
            false => (out(), out()),
        };
        let mut a = vec![r(0), r(1), su, sv, sd, out(), am, an, ak];
        a.extend([Arg::count(ks), p, c]);
        a
    } else {
        let sd = if k.0 == PRE_UP_ROT { r(3) } else { r(0) };
        let mut a = vec![r(0), r(1), r(2), sd, out(), am, an, ak];
        if ks > 1 {
            a.extend([Arg::count(ks), step.out_at(1), step.out_at(2)]);
        }
        a
    };
    vec![Launch { args, shape }]
}

fn sr2_draft(
    d: &Dense,
    kind: u8,
    cfg: (usize, usize, Option<u32>),
    (flags, clamp_bits): (u8, u32),
    evict: Option<u32>,
    reads: impl IntoIterator<Item = Read>,
    out_len: usize,
) -> Draft {
    let (m, n, k, form, book) = (d.m, d.n, d.k, d.form, d.book);
    let kern = SharedRelu2(kind, [m, n, k], cfg, flags, form, evict, book, clamp_bits);
    let mut draft = Draft::new(kern, reads, out_len);
    if cfg.0 > 1 {
        let cnt = (d.n / BLOCK) * d.m.div_ceil(cfg.1);
        draft = draft.scratch(cfg.0 * d.m * d.n).counters(cnt);
    }
    draft
}

fn pre_blk(tune: DtrTune<'_>, tile: usize) -> Option<u32> {
    match tile {
        128 => tune.t16_min_blocks().or_else(|| tune.min_blocks()),
        96 => tune.min_blocks().map(|v| v.min(3)),
        64 => tune.t8_min_blocks().or_else(|| tune.min_blocks()),
        _ => tune.min_blocks(),
    }
    .map(|v| v as u32)
}

fn sr2_ks(m: usize, n: usize, k: usize, tree: &Tree, wave_ctas: usize) -> Result<usize, String> {
    let tune = DtrTune::at(&tree.knobs, plan_target(tree, m), RULE);
    let ibs = k / BLOCK;
    let gb10 = tree.chip.starts_with("sm_121") && tune.splits().is_none();
    if gb10 && m <= tune.tile8_max_rows() && ibs > 1 {
        return Ok((wave_ctas / (n / BLOCK)).clamp(1, tune.split_cap_mid().min(ibs)));
    }
    dtr_ks(m, n, k, tree, RULE)
}

fn plan_decode(
    tree: &Tree,
    up: &Dense,
    dn: Option<&Dense>,
    (rf, clamp_bits): (u8, u32),
) -> Result<Vec<Draft>, String> {
    let tgt = plan_target(tree, up.m);
    let tune = DtrTune::at(&tree.knobs, tgt, RULE);
    let [su_u, sv_u] = up.turn.ok_or("shared_up missing rotation")?;
    let tile = match tune.tile_rows() {
        Some(v @ (8 | 16 | 32)) => v,
        Some(v) => return Err(format!("tile_rows={v} (requires 8, 16, or 32)")),
        None => dtr_tile(tree, RULE, up.m),
    };
    let blk = tune.min_blocks().map(|v| v as u32);
    let evict = SharedRelu2Tune::at(&tree.knobs, tgt)
        .evict()
        .map(|v| v as u32);
    let cfg = (sr2_ks(up.m, up.n, up.k, tree, 240)?, tile, blk);
    let uf = rf | if up.x_bf16 { F_X } else { 0 };
    let Some(dn) = dn else {
        let r = [up.x, up.w, su_u, sv_u].map(Read::Node);
        let d = sr2_draft(
            up,
            DEC_UP_RELU2,
            cfg,
            (uf, clamp_bits),
            evict,
            r,
            up.m * up.n,
        );
        return Ok(vec![d]);
    };
    let [su_d, sv_d] = dn.turn.ok_or("shared_down missing rotation")?;
    let ur = [up.x, up.w, su_u, sv_u, su_d].map(Read::Node);
    let up_len = up.m * (up.n / 2) + up.m * (up.n / BLOCK);
    let up_d = sr2_draft(up, DEC_UP_ROT, cfg, (uf, clamp_bits), evict, ur, up_len);
    let dcfg = (sr2_ks(dn.m, dn.n, dn.k, tree, 288)?, tile, blk);
    let dr = [Read::Draft(0), Read::Node(dn.w), Read::Node(sv_d)];
    let df = if dn.y_bf16 { F_Y } else { 0 };
    let dn_d = sr2_draft(dn, DEC_DN_PREROT, dcfg, (df, 0), evict, dr, dn.m * dn.n);
    Ok(vec![up_d, dn_d])
}

fn sr2_pre_ks(d: &Dense, tile: usize, blk: Option<u32>, is_down: bool, tree: &Tree) -> usize {
    let target = plan_target(tree, d.m);
    let (ibs, base) = (d.k / BLOCK, (d.n / BLOCK) * d.m.div_ceil(tile));
    let pinned = pre_sk_splits(&tree.knobs, target).is_some()
        || DtrTune::at(&tree.knobs, target, RULE).splits().is_some()
        || blk.is_some();
    if pinned || !tree.chip.starts_with("sm_121") || ibs < 8 || base == 0 {
        return 1;
    }
    if base < 48 {
        return (48 / base).clamp(1, (ibs / 2).min(8));
    }
    if is_down && tile <= 64 && base < 96 && ibs >= 16 {
        return 2;
    }
    1
}

fn plan_prefill(
    tree: &Tree,
    up: &Dense,
    dn: Option<&Dense>,
    (rf, clamp_bits): (u8, u32),
) -> Result<Vec<Draft>, String> {
    let tune = DtrTune::at(&tree.knobs, plan_target(tree, up.m), RULE);
    let [su_u, sv_u] = up.turn.ok_or("shared_up missing rotation")?;
    let (min_blocks, rocm) = (tune.prep_min_blocks().map(|v| v as u32), RocmSource(None));
    let prep = TrellisPrep {
        m: up.m,
        k: up.k,
        min_blocks,
        turned: true,
        mx8: true,
        x_bf16: up.x_bf16,
        rocm,
    };
    let pr = [Read::Node(up.x), Read::Node(su_u)];
    let mut out = vec![Draft::new(prep, pr, pre_len(up.m, up.k))];
    let dn_turn = dn
        .map(|d| d.turn.ok_or("shared_down missing rotation"))
        .transpose()?;
    let tile = resolve_tile(tree, RULE, up.m, up.n)?;
    let (len, kind) = match dn_turn.is_some() {
        true => (pre_len(up.m, up.n), PRE_UP_ROT),
        false => (up.m * up.n, PRE_UP_RELU2),
    };
    let ur = [Read::Draft(0), Read::Node(up.w), Read::Node(sv_u)];
    let reads = ur.into_iter().chain(dn_turn.map(|t| Read::Node(t[0])));
    let ublk = pre_blk(tune, tile);
    let cfg = (sr2_pre_ks(up, tile, ublk, false, tree), tile, ublk);
    out.push(sr2_draft(up, kind, cfg, (rf, clamp_bits), None, reads, len));
    if let (Some(dn), Some([_, sv_d])) = (dn, dn_turn) {
        let dt = resolve_tile(tree, RULE, dn.m, dn.n)?;
        let df = if dn.y_bf16 { F_Y } else { 0 };
        let dr = [Read::Draft(1), Read::Node(dn.w), Read::Node(sv_d)];
        let dblk = pre_blk(tune, dt);
        let dcfg = (sr2_pre_ks(dn, dt, dblk, true, tree), dt, dblk);
        out.push(sr2_draft(dn, PRE_DN, dcfg, (df, 0), None, dr, dn.m * dn.n));
    }
    Ok(out)
}

fn dispatch(
    tree: &Tree,
    up: &Dense,
    dn: Option<&Dense>,
    act: (u8, u32),
) -> Option<Result<Vec<Draft>, String>> {
    let target = plan_target(tree, up.m);
    let tune = DtrTune::at(&tree.knobs, target, RULE);
    let pmul = up.book == 3 || dn.is_some_and(|d| d.book == 3);
    if up.m >= tune.prefill_min_rows() {
        let split = pre_sk_splits(&tree.knobs, target).is_some_and(|s| s > 1)
            || tune.splits().is_some_and(|s| s > 1);
        if split
            || (pmul && tune.mx8_f16() == 0)
            || !tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 120)
        {
            return None;
        }
        return Some(plan_prefill(tree, up, dn, act));
    }
    if pmul {
        return None;
    }
    Some(plan_decode(tree, up, dn, act))
}

/// Fused shared-expert `down(relu2(up(x)))` and standalone `relu2(up(x))` rule.
fn eval_shared_relu2(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    if let Some(dn) = dense_pick(tree, at)
        && is_sr2_k4(&dn)
        && !tree.root(dn.x)
        && let Some((up_t, r_bf, sq_bf, clamp)) = match_relu2(tree, dn.x)
        && let Some(up) = dense_pick(tree, up_t)
        && is_sr2_k4(&up)
        && up.m == dn.m
        && up.n == dn.k
    {
        let up_mm = find_matmul(tree, up_t, None, 12).unwrap_or(up_t);
        let dn_mm = find_matmul(tree, at, None, 12).unwrap_or(at);
        if tree.compute_at(up_mm) == Compute::Bf16 && tree.compute_at(dn_mm) == Compute::Bf16 {
            let r = if up.y_bf16 || r_bf { F_R_RELU } else { 0 };
            let s = if sq_bf { F_R_SQ } else { 0 };
            return dispatch(tree, &up, Some(&dn), (r | s, clamp));
        }
    }
    let (up_t, r_bf, sq_bf, clamp) = match_relu2(tree, at)?;
    let up = dense_pick(tree, up_t).filter(is_sr2_k4)?;
    let up_mm = find_matmul(tree, up_t, None, 12).unwrap_or(up_t);
    (tree.compute_at(up_mm) == Compute::Bf16).then_some(())?;
    let r = if up.y_bf16 || r_bf { F_R_RELU } else { 0 };
    let y = if sq_bf { F_Y } else { 0 };
    dispatch(tree, &up, None, (r | y, clamp))
}

cuda_rule!("trellis_shared_relu2", check = eval_shared_relu2);
