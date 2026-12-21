//! Fused CUDA KDA vector-decay and `b + f_a` decode kernels.

use crate::plan_target;
use tessera_device::mx8_code;
use tessera_device::trellis_form::io::mx8_weight;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Step, T, Tree,
    load_key,
};

const SRC: &str = include_str!("kda_ab.cu");
/// Tuning cap for unrolled `KDA_BFA_ROWS`.
const MAX_AB_ROWS: usize = 16;

tessera_device::device_module!(kda_text, kda_source_with = Cuda("kda_ab.kernel", SRC, &[]));

tessera_lower::knob_table! {
    kernel "cuda_kda_decay" as DecayTune;
    // Grid-Y holds up to 65535 blocks of 8 rows.
    max_rows = 32, knob 0..=524280;
    max_rows = 512, chip "sm_121";
    warps = 2, knob 1..=8;
    warps = 4, rows 33..=u64::MAX, chip "sm_121";
    min_blocks = 4, knob 1..=16;
    tc_min_rows = 33, knob 1..=65536;
    fast_exp = 0, knob 0..=1;
    fast_exp = 1, chip "sm_121";
}

tessera_lower::knob_table! {
    kernel "cuda_kda_ab" as AbTune;
    max_rows = MAX_AB_ROWS, knob 0..=16;
    warps, knob 1..=8, dynamic;
    min_blocks, knob 1..=16, dynamic;
}

const KD_X_BF16: u32 = 1;
const KD_BIAS_BF16: u32 = 2;
const KD_ALOG_BF16: u32 = 4;
const KD_OUT_BF16: u32 = 8;
const KD_R_EXP: u32 = 16;
const KB_RATE_BF16: u32 = 1;
const KB_R_FA: u32 = 2;

fn is_bf16(form: &dyn Stored) -> Option<bool> {
    let n = form.name();
    (n == BF16_FORM.name() || n == F32_FORM.name()).then(|| n == BF16_FORM.name())
}
fn w_kind(form: &'static dyn Stored) -> Option<&'static dyn Stored> {
    (mx8_weight(form) || form.name() == BF16_FORM.name()).then_some(form)
}
fn bf16_flag(form: &dyn Stored, flags: u32, mask: u32) -> bool {
    is_bf16(form) == Some((flags & mask) != 0)
}
fn decay_rm(m: usize, tc: bool) -> usize {
    if tc {
        if m > 64 { 64 } else { 32 }
    } else {
        *[1, 1, 4, 4, 4].get(m).unwrap_or(&8)
    }
}
fn decay_nt(m: usize, tc: bool) -> usize {
    if tc && m > 64 { 2 } else { 1 }
}
fn decay_bk(m: usize) -> usize {
    if m > 64 { 64 } else { 128 }
}
fn decay_grid(m: usize, n: usize, warps: usize, tc: bool) -> Shape {
    Shape::grid(
        (
            n.div_ceil(warps * 8 * decay_nt(m, tc)),
            m.div_ceil(decay_rm(m, tc)),
        ),
        warps * 32,
    )
}
fn decay_smem(m: usize, warps: usize, tc: bool) -> usize {
    let rm = decay_rm(m, tc);
    if tc {
        (rm + warps * 8 * decay_nt(m, true)) * decay_bk(m) * 2
    } else {
        rm * 576
    }
}
fn decay_needs(k: &KdaDecay) -> Needs {
    let base = needs(Backend::Cuda, decay_smem(k.m, k.warps, k.tc), k.warps * 32);
    if k.tc {
        Needs {
            bf16_tile: true,
            ..base
        }
    } else {
        base
    }
}
fn sm_threads(chip: &str) -> usize {
    let wide = chip.starts_with("sm_80") || chip.starts_with("sm_90") || chip.starts_with("sm_10");
    let cap = if wide { 2048 } else { 1536 };
    if chip.starts_with("sm_75") { 1024 } else { cap }
}

/// Fused KDA `f_b` projection and vector-decay epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_kda_decay",
    sizes = [self.m, self.n, self.k, self.head_dim],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.12,
    order = Order::PerConfig,
    needs = decay_needs(self),
    accepts = dec_accepts,
    emits = dec_emits,
    source = dec_source(self),
    launches = dec_launches,
    shape = decay_grid(self.m, self.n, self.warps, self.tc),
    load = dec_load,
    load_key = load_key((self.m, self.n, self.k, self.head_dim, self.w_form.name(), self.tc, self.fast_exp, self.flags, self.warps, self.min_blocks)),
)]
struct KdaDecay {
    m: usize,
    n: usize,
    k: usize,
    head_dim: usize,
    w_form: &'static dyn Stored,
    tc: bool,
    fast_exp: bool,
    flags: u32,
    scale: f32,
    warps: usize,
    min_blocks: usize,
}

fn dec_accepts(k: &KdaDecay, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => bf16_flag(form, k.flags, KD_X_BF16),
        1 => form.name() == k.w_form.name(),
        2 => bf16_flag(form, k.flags, KD_BIAS_BF16),
        3 => bf16_flag(form, k.flags, KD_ALOG_BF16),
        _ => false,
    }
}
fn dec_emits(k: &KdaDecay, form: &dyn Stored) -> bool {
    bf16_flag(form, k.flags, KD_OUT_BF16)
}
fn dec_source(k: &KdaDecay) -> tessera_lower::Source {
    let rm = decay_rm(k.m, k.tc);
    let entry = if k.tc {
        if rm > 32 {
            "cuda_kda_dec_bf16_tc64"
        } else {
            "cuda_kda_dec_bf16_tc32"
        }
    } else {
        match (mx8_weight(k.w_form), rm) {
            (true, 1) => "cuda_kda_dec_mx8_m1",
            (true, 4) => "cuda_kda_dec_mx8_m4",
            (true, _) => "cuda_kda_dec_mx8_m8",
            (false, 1) => "cuda_kda_dec_bf16_m1",
            (false, 4) => "cuda_kda_dec_bf16_m4",
            (false, _) => "cuda_kda_dec_bf16_m8",
        }
    };
    let defs = [("KDA_DEC_WARPS", k.warps), ("KDA_DEC_BLK", k.min_blocks)]
        .into_iter()
        .chain(mx8_code(k.w_form))
        .chain(k.fast_exp.then_some(("KDA_FAST_EXP", 1)));
    kda_source_with(entry, defs)
}
fn dec_launches(k: &KdaDecay, s: &Step) -> Vec<Launch> {
    let mut args = vec![s.read(0), s.read(1), s.read(2), s.read(3), s.out()];
    args.extend([k.m, k.n, k.k, k.head_dim].map(Arg::count));
    args.extend([Arg::value(&k.scale), Arg::count(k.flags as usize)]);
    vec![Launch {
        args,
        shape: decay_grid(k.m, k.n, k.warps, k.tc),
    }]
}

fn kda_ops(w_mxfp8: bool, x_bf16: bool, w_unit: f64, x_ld: f64, c: [f64; 6]) -> Ops {
    let (e4m3, w_ld, w_b) = if w_mxfp8 {
        (8.0 * w_unit, 1.03125 * w_unit, 8.25 * w_unit)
    } else {
        (0.0, w_unit, 16.0 * w_unit)
    };
    let (loads, x_b) = (w_ld + x_ld, if x_bf16 { 8.0 } else { 16.0 });
    Ops {
        float: c[0] + e4m3,
        int: c[1],
        special: c[2],
        e4m3,
        loads,
        stores: c[3],
        width: (w_b + x_ld * x_b) / loads,
        fresh: 1.0,
        shared: c[4],
        held: c[5],
        ..Ops::default()
    }
}

fn dec_load(k: &KdaDecay, _: usize) -> Option<Load> {
    let (rm, nt, bk) = (
        decay_rm(k.m, k.tc),
        decay_nt(k.m, k.tc),
        if k.tc { decay_bk(k.m) } else { 128 },
    );
    let (threads, trips) = (k.warps * 32, k.k.div_ceil(bk) as f64);
    let (gx, gy, r) = (
        k.n.div_ceil(k.warps * 8 * nt),
        k.m.div_ceil(rm),
        rm.min(k.m) as f64,
    );
    let eb = |mask| if (k.flags & mask) != 0 { 2 } else { 4 };
    let x_ld = (r * (bk / 4) as f64) / (threads as f64);
    let w_mx8 = mx8_weight(k.w_form);
    let reads = vec![
        (k.n * if w_mx8 { (k.k / 32) * 33 } else { 2 * k.k }) as f64,
        (k.m * k.k * eb(KD_X_BF16)) as f64,
        (k.n * eb(KD_BIAS_BF16)) as f64,
        ((k.n / k.head_dim) * eb(KD_ALOG_BF16)) as f64,
    ];
    let x_bf = (k.flags & KD_X_BF16) != 0;
    let trip = if k.tc {
        let mut op = kda_ops(
            false,
            x_bf,
            4.0 * nt as f64 * (bk as f64 / 128.0),
            x_ld,
            [
                (4.0 * r * nt as f64) / trips,
                12.0 + (2.0 * r * nt as f64) / trips,
                (1.0 + r * nt as f64) / (8.0 * trips),
                (r * nt as f64) / (8.0 * trips),
                12.0 * (rm / 16) as f64 * nt as f64 + 4.0 * x_ld,
                48.0,
            ],
        );
        op.bf16_flops = (2 * rm * 8 * nt * bk / 32) as f64;
        op
    } else {
        let counts = [
            32.0 * r + (2.0 * r) / trips,
            16.0 + (2.0 * r) / trips,
            (1.0 + r) / (4.0 * trips),
            r / (4.0 * trips),
            32.0 * r + 4.0 * x_ld,
            64.0,
        ];
        kda_ops(w_mx8, x_bf, 4.0, x_ld, counts)
    };
    Some(Load {
        threads: gx * gy * threads,
        group: threads,
        trips,
        trip,
        reads,
        written: (k.m * k.n * eb(KD_OUT_BF16)) as f64,
        flight: 256.0,
        group_bytes: decay_smem(k.m, k.warps, k.tc) as f64,
    })
}

/// Fused KDA `h @ w.f_a` and `sigmoid(h @ w.b)` decode GEMV.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_kda_bfa",
    sizes = [self.rows, self.n_fa + self.n_b, self.k],
    work = self.rows * (self.n_fa + self.n_b) * self.k,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, self.warps * self.rows * 4, self.warps * 32),
    accepts = bfa_accepts,
    emits = bfa_emits,
    emits_at = bfa_emits_at,
    source = bfa_source(self),
    launches = bfa_launches,
    shape = Shape::grid((self.n_fa + self.n_b, 1), self.warps * 32),
    load = bfa_load,
    load_key = load_key((self.rows, self.n_fa, self.n_b, self.k, self.x_bf16, self.w_form.name(), self.flags, self.warps, self.min_blocks)),
)]
struct KdaBfa {
    rows: usize,
    n_fa: usize,
    n_b: usize,
    k: usize,
    x_bf16: bool,
    w_form: &'static dyn Stored,
    flags: u32,
    warps: usize,
    min_blocks: usize,
}

fn bfa_accepts(k: &KdaBfa, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => is_bf16(form) == Some(k.x_bf16),
        1 | 2 => form.name() == k.w_form.name(),
        _ => false,
    }
}
fn bfa_emits(_: &KdaBfa, form: &dyn Stored) -> bool {
    form.name() == F32_FORM.name()
}
fn bfa_emits_at(k: &KdaBfa, output: usize, form: &dyn Stored) -> bool {
    output > 1
        || (output == 0 && form.name() == F32_FORM.name())
        || (output == 1 && bf16_flag(form, k.flags, KB_RATE_BF16))
}
fn bfa_source(k: &KdaBfa) -> tessera_lower::Source {
    let entry = match (mx8_weight(k.w_form), k.x_bf16) {
        (true, true) => "cuda_kda_bfa_mx8_bf16",
        (true, false) => "cuda_kda_bfa_mx8_f32",
        (false, true) => "cuda_kda_bfa_bf16_bf16",
        (false, false) => "cuda_kda_bfa_bf16_f32",
    };
    let mut defs = vec![("KDA_BFA_WARPS", k.warps), ("KDA_BFA_BLK", k.min_blocks)];
    if k.rows != 1 {
        defs.push(("KDA_BFA_ROWS", k.rows));
    }
    defs.extend(mx8_code(k.w_form));
    kda_source_with(entry, defs)
}
fn bfa_launches(k: &KdaBfa, s: &Step) -> Vec<Launch> {
    let mut args = vec![s.read(0), s.read(1), s.read(2), s.out(), s.out_at(1)];
    args.extend([k.n_fa, k.n_b, k.k, k.flags as usize].map(Arg::count));
    let shape = Shape::grid((k.n_fa + k.n_b, 1), k.warps * 32);
    vec![Launch { args, shape }]
}

fn bfa_load(k: &KdaBfa, _: usize) -> Option<Load> {
    let (cols, group, r) = (k.n_fa + k.n_b, k.warps * 32, k.rows as f64);
    let trips = (k.k as f64 / (k.warps * 256) as f64).max(0.25);
    let w_mx8 = mx8_weight(k.w_form);
    let w_stride = if w_mx8 { (k.k / 32) * 33 } else { 2 * k.k };
    let rate_w = if (k.flags & KB_RATE_BF16) != 0 { 2 } else { 4 };
    let held = match (k.x_bf16, w_mx8, k.rows) {
        (true, true, 1) => 40.0,
        (true, false, 1) => 48.0,
        (true, _, 2..=4) => 64.0,
        (true, _, 5..=8) => 80.0,
        (true, _, _) => 106.0,
        (false, true, 1) => 44.0,
        (false, false, 1) => 63.0,
        (false, true, 2..=4) => 72.0,
        (false, false, 2..=4) => 96.0,
        (false, _, 5..=8) => 112.0,
        (false, _, 9..=12) => 150.0,
        (false, _, _) => 168.0,
    };
    let reads = vec![
        (k.n_fa * w_stride) as f64,
        (k.n_b * w_stride) as f64,
        (k.rows * k.k * if k.x_bf16 { 2 } else { 4 }) as f64,
    ];
    let epi = r / ((group as f64) * trips);
    let counts = [
        8.0 * r + (5.0 * r) / trips,
        8.0 + (2.0 * r) / trips,
        epi,
        epi,
        r / (32.0 * trips),
        held,
    ];
    Some(Load {
        threads: cols * group,
        group,
        trips,
        trip: kda_ops(w_mx8, k.x_bf16, 1.0, 0.03125 * r, counts),
        reads,
        written: (k.rows * (k.n_fa * 4 + k.n_b * rate_w)) as f64,
        flight: 512.0,
        group_bytes: (k.warps * k.rows * 4) as f64,
    })
}

pub(crate) fn check_decay_bounds(m: usize, n: usize, k: usize, hd: usize, w: usize) -> Option<()> {
    (m > 0 && n > 0 && k > 0 && hd > 0 && w > 0 && n.is_multiple_of(hd)).then_some(())?;
    let (gx, gy) = (n.div_ceil(w * 8), m.div_ceil(decay_rm(m, false)));
    let fits = [m, n, k, hd, gx].iter().all(|&v| u32::try_from(v).is_ok());
    (fits && i32::try_from(gx).is_ok() && u16::try_from(gy).is_ok()).then_some(())?;
    for (a, b, c) in [(m, n, k), (m, k, 4), (m, n, 4), (n, k, 2), (n, k / 32, 33)] {
        a.checked_mul(b)?.checked_mul(c)?;
    }
    Some(())
}

pub(crate) fn check_bfa_bounds(rows: usize, n_fa: usize, n_b: usize, k: usize) -> Option<()> {
    let tn = n_fa.checked_add(n_b)?;
    let ok = rows > 0 && rows <= MAX_AB_ROWS && n_fa > 0 && n_b > 0 && k > 0;
    let fits = [n_fa, n_b, k].iter().all(|&v| u32::try_from(v).is_ok());
    (ok && fits && i32::try_from(tn).is_ok()).then_some(())?;
    for (a, b, c) in [(rows, tn, k), (rows, k, 4), (tn, k, 2), (tn, k / 32, 33)] {
        a.checked_mul(b)?.checked_mul(c)?;
    }
    Some(())
}

fn leaf_w(tree: &Tree, w: T) -> Option<(&'static dyn Stored, usize, usize)> {
    let w_form = tree.leaf(w).then(|| w_kind(tree.node(w).form)).flatten()?;
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let mult = if mx8_weight(w_form) { 32 } else { 8 };
    (n > 0 && k > 0 && k.is_multiple_of(mult)).then_some((w_form, n, k))
}

tessera_composites::want! {
    const DECAY = "cuda_kda_decay" reads "kda_decay" {
        inputs: ["x", "f_b", "dt_bias", "a_log"],
        outputs: ["decay"],
        values: ["scale"],
        taps: ["exp"],
        bodies: [0xd6f7_ed21_028f_cafc],
    }
}

tessera_composites::want! {
    const AB = "cuda_kda_ab" reads "kda_ab" {
        inputs: ["x", "f_a", "f_b", "dt_bias", "a_log", "b"],
        outputs: ["decay", "rate"],
        values: [],
        bodies: [0x000b_f6cb_b22b_b9e1],
    }
}

struct DecayMatch {
    reads: [T; 4],
    kernel: KdaDecay,
}

fn match_decay(tree: &Tree, at: T) -> Option<DecayMatch> {
    let tessera_composites::Named {
        inputs: reads,
        outputs: [_],
        values: [scale],
        counts: [],
        taps: [exp],
        compute: _,
        body: _,
    } = tessera_composites::Named::find(tree, at, &DECAY)?;
    let [x, w_fb, dt_bias, a_log] = reads;
    let out_bf16 = scale
        .is_finite()
        .then(|| is_bf16(writable(tree.node(at).form)))??;
    let (w_form, n, k) = leaf_w(tree, w_fb)?;
    let (x_bf16, total_x) = (is_bf16(tree.node(x).form)?, tree.elements(x));
    let m = total_x.checked_div(k)?;
    (m > 0 && total_x == m * k && tree.elements(at) == m.checked_mul(n)?).then_some(())?;
    let heads: usize = exp.shape.iter().product();
    let sized = heads > 0 && n.is_multiple_of(heads);
    (sized && tree.elements(dt_bias) == n && tree.elements(a_log) == heads).then_some(())?;
    let head_dim = n / heads;
    let bias_bf16 = is_bf16(plain(tree.node(dt_bias).form))?;
    let alog_bf16 = is_bf16(plain(tree.node(a_log).form))?;
    let exp_bf16 = is_bf16(exp.form)?;
    let tune = DecayTune::at(&tree.knobs, plan_target(tree, m));
    let (warps, min_blocks) = (tune.warps(), tune.min_blocks());
    let tc = !mx8_weight(w_form)
        && m >= tune.tc_min_rows()
        && tree.compute_at(at) == Compute::Bf16
        && decay_smem(m, warps, true) <= tree.group_bytes;
    (m <= tune.max_rows() && warps * 32 * min_blocks <= sm_threads(&tree.chip)).then_some(())?;
    check_decay_bounds(m, n, k, head_dim, warps)?;
    let flags = (u32::from(x_bf16) * KD_X_BF16)
        | (u32::from(bias_bf16) * KD_BIAS_BF16)
        | (u32::from(alog_bf16) * KD_ALOG_BF16)
        | (u32::from(out_bf16) * KD_OUT_BF16)
        | (u32::from(exp_bf16) * KD_R_EXP);
    let kernel = KdaDecay {
        m,
        n,
        k,
        head_dim,
        w_form,
        tc,
        fast_exp: tune.fast_exp() != 0,
        flags,
        scale,
        warps,
        min_blocks,
    };
    Some(DecayMatch { reads, kernel })
}

fn propose_decay(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let d = match_decay(tree, at)?;
    Some(vec![Draft::new(d.kernel, d.reads, d.kernel.m * d.kernel.n)])
}

fn propose_ab(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let tessera_composites::Named {
        inputs: [h, w_fa, _, _, _, w_b],
        outputs: [decay_out, _],
        values: [],
        counts: [],
        taps: [],
        compute,
        body: _,
    } = tessera_composites::Named::find(tree, at, &AB)?;
    compute?;
    let rate_bf16 = is_bf16(writable(tree.node(at).form))?;
    let (w_form, n_b, k) = leaf_w(tree, w_b)?;
    let (x_bf16, rows) = (
        is_bf16(tree.node(h).form)?,
        tree.elements(h).checked_div(k)?,
    );
    let tune = AbTune::at(&tree.knobs, plan_target(tree, rows));
    let warps = tune.warps(|| if rows <= 4 { 8 } else { 4 });
    let min_blocks = tune.min_blocks(|| {
        if rows <= 4 {
            2
        } else if rows > 8 && !x_bf16 {
            3
        } else {
            4
        }
    });
    let ok = rows > 0
        && rows <= tune.max_rows().min(MAX_AB_ROWS)
        && warps * 32 * min_blocks <= sm_threads(&tree.chip)
        && tree.elements(h) == rows.checked_mul(k)?
        && tree.elements(at) == rows.checked_mul(n_b)?;
    ok.then_some(())?;
    let mut d = match_decay(tree, AB.nested(tree, at, &DECAY)?)?;
    let fa_bf16 = is_bf16(tree.node(d.reads[0]).form)?;
    let (_, n_fa, fa_k) = leaf_w(tree, w_fa)?;
    let fa_ok = d.kernel.m == rows
        && tree.node(w_fa).form.name() == w_form.name()
        && n_fa == d.kernel.k
        && fa_k == k;
    fa_ok.then_some(())?;
    check_bfa_bounds(rows, n_fa, n_b, k)?;
    let flags = (u32::from(rate_bf16) * KB_RATE_BF16) | (u32::from(fa_bf16) * KB_R_FA);
    let bfa = KdaBfa {
        rows,
        n_fa,
        n_b,
        k,
        x_bf16,
        w_form,
        flags,
        warps,
        min_blocks,
    };
    d.kernel.flags &= !KD_X_BF16;
    let r0 = [Read::Node(h), Read::Node(w_fa), Read::Node(w_b)];
    let d0 = Draft::new(bfa, r0, rows * n_fa).also(at, rows * n_b);
    let [_, w_fb, dt_bias, a_log] = d.reads;
    let r1 = [
        Read::Draft(0),
        Read::Node(w_fb),
        Read::Node(dt_bias),
        Read::Node(a_log),
    ];
    let mut d1 = Draft::new(d.kernel, r1, rows * d.kernel.n);
    d1.writes = Some(decay_out);
    Some(vec![d0, d1])
}

cuda_rule!("cuda_kda_decay", propose_decay);
cuda_rule!("cuda_kda_ab", propose_ab);
