//! Fused CUDA HyperConn residual injection and grouped RMSNorm.

use crate::kit::{
    flag_bf16, flag_bytes, form_bf16, kernel_file, plan_target, strip_reshapes, with_cuda_define,
};
use tessera_device::{Backend, cuda_prefixed, cuda_rule, needs, rocm_rule};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Term, Tree, load_key,
};

const THREADS: usize = 256;
pub(super) const NORM_THREADS: usize = 320;
pub(super) fn norm_threads(hidden: usize, rocm: bool, rocm_256: bool, inject: bool) -> usize {
    let ok = if inject {
        rocm && rocm_256
    } else {
        !rocm || rocm_256
    };
    if ok && hidden.is_multiple_of(8) && hidden <= THREADS * 8 {
        THREADS
    } else {
        NORM_THREADS
    }
}
pub(super) fn norm_smem(nt: usize, inject: bool) -> usize {
    (nt / 32) * if inject { 16 } else { 4 }
}
pub(super) fn norm_needs(hidden: usize, rocm: bool, rocm_256: bool, inject: bool) -> Needs {
    let nt = norm_threads(hidden, rocm, rocm_256, inject);
    let backend = if rocm { Backend::Rocm } else { Backend::Cuda };
    needs(backend, norm_smem(nt, inject), nt)
}
pub(super) fn norm_stream(
    hidden: usize,
    slots: usize,
    rocm: bool,
    rocm_256: bool,
    inject: bool,
) -> u16 {
    let nt = norm_threads(hidden, rocm, rocm_256, inject);
    u16::from((hidden & 7) == 0 && hidden <= slots * nt * 8)
}
const MAX_HC: usize = 16;
pub(super) const MAX_INJ: usize = 16;

const DEF_NT_MODE: usize = 5;
const DEF_PIPE: usize = 1;
const DEF_FAST_SIG: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct RocmPostTune {
    pub(super) norm_256: bool,
    pub(super) nt_mode: usize,
    pub(super) pipe: usize,
    pub(super) fast_sig: usize,
}

impl Default for RocmPostTune {
    fn default() -> Self {
        Self {
            norm_256: true,
            nt_mode: DEF_NT_MODE,
            pipe: DEF_PIPE,
            fast_sig: DEF_FAST_SIG,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct RocmNormCfg {
    pub(super) tune: RocmPostTune,
    pub(super) hc: usize,
    pub(super) n_inj: Option<usize>,
}

mod inject;

tessera_device::device_module!(rocm_text = Rocm("hc_post.kernel", include_str!("hc_post.cu"), &[]));

tessera_lower::knob_table! {
    kernel "rocm_hc_post" as RocmTune;
    waves_per_eu, knob 1..=16, unset;
    norm_waves_per_eu, knob 1..=16, unset;
    norm_inj_waves_per_eu, knob 1..=16, unset;
    inject_min_rows = inject::INJECT_MIN_ROWS, knob 1..=4096;
    norm_256 = 1, knob 0..=1;
    nt_mode = 5, knob 0..=7;
    pipe = 1, knob 0..=1;
    fast_sig = 1, knob 0..=1;
}

impl RocmTune<'_> {
    pub(super) fn post_tune(&self) -> RocmPostTune {
        RocmPostTune {
            norm_256: self.norm_256() != 0,
            nt_mode: self.nt_mode(),
            pipe: self.pipe(),
            fast_sig: self.fast_sig(),
        }
    }
}

tessera_lower::knob_table! {
    kernel "hc_post_slots" as HcSlotsTune;
    fast_slots = 1, knob 0..=1;
    max_slots = 4, knob 1..=4;
}

pub(super) fn norm_setup(
    tree: &Tree,
    rows: usize,
    hidden: usize,
    rocm: bool,
    inject: bool,
) -> (Option<base::Tune>, Option<usize>, RocmPostTune, usize) {
    let target = plan_target(tree, rows);
    let (tune, rocm_waves, rocm_tune) = if rocm {
        let rt = RocmTune::at(&tree.knobs, target);
        let w = if inject {
            rt.norm_inj_waves_per_eu()
        } else {
            rt.norm_waves_per_eu()
        };
        (None, w, rt.post_tune())
    } else {
        (
            Some(PORT.tune(&tree.knobs, &target)),
            None,
            RocmPostTune::default(),
        )
    };
    let nt = norm_threads(hidden, rocm, rocm_tune.norm_256, inject);
    let slots = pick_norm_slots(hidden, nt, HcSlotsTune::at(&tree.knobs, target));
    (tune, rocm_waves, rocm_tune, slots)
}

pub(super) fn pick_norm_slots(hidden: usize, nt: usize, t: HcSlotsTune) -> usize {
    let need = hidden.div_ceil(nt * 8);
    if t.fast_slots() != 0 && hidden.is_multiple_of(8) && need <= t.max_slots() {
        need.max(1)
    } else {
        1
    }
}

kernel_file! {
    kernel = "hc_post",
    file = "hc_post.cu",
    rule = "cuda_hc_post",
    check = check_hc_post,
    concrete {
        hcp_threads: HCP_THREADS = 256;
        norm_inj_min_blocks: HCP_NORM_INJ_MIN_BLOCKS = 3, knob 1..=3;
    }
    optional {
        min_blocks: HCP_MIN_BLOCKS = 0, knob 1..=4, unset;
        norm_min_blocks: HCP_NORM_MIN_BLOCKS = 0, knob 1..=4, unset;
    }
}

/// Work items in one row.
fn row_items(hidden: usize) -> usize {
    if hidden.is_multiple_of(8) {
        hidden / 8
    } else {
        hidden
    }
}

fn flag_form(flags: u8, bit: u8, f: &dyn Stored) -> bool {
    form_bf16(f) == Some(flag_bf16(flags, bit))
}

fn post_items(rows: usize, hidden: usize) -> usize {
    rows * row_items(hidden)
}

/// Fused CUDA HyperConn stream residual injection without materialized expands.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm { "rocm_hc_post" } else { "cuda_hc_post" },
    sizes = [self.rows, self.hc, self.hidden],
    work = self.rows * self.hc * self.hidden,
    guess = GUESS * 0.25,
    order = Order::PerConfig,
    accepts = hc_post_accepts,
    emits = hc_post_emits,
    needs = needs(if self.rocm { Backend::Rocm } else { Backend::Cuda }, 0, THREADS),
    source = hc_source(self.tune, self.rocm_waves.map(|v| ("HCP_WAVES", v)), entry_name(false, self.gated, self.flags), 1, NORM_THREADS, None, None),
    launches = hc_post_launches,
    load = hc_post_load,
    load_key = load_key((self.rows, self.hc, self.hidden, self.flags, self.gated, self.tune, self.rocm, self.rocm_waves)),
    pdl,
)]
struct HcPost {
    rows: usize,
    hc: usize,
    hidden: usize,
    /// Bitmask: bit0=hyper, bit1=y, bit2=inj, bit3=out, bit4=y2, bit5=gate BF16 flags.
    flags: u8,
    gated: bool,
    tune: Option<base::Tune>,
    rocm: bool,
    rocm_waves: Option<usize>,
}

pub(super) fn norm_source(
    tune: Option<base::Tune>,
    rocm_waves: Option<usize>,
    entry: &'static str,
    slots: usize,
    hidden: usize,
    flags: u8,
    rocm_cfg: Option<RocmNormCfg>,
) -> Source {
    let inject = rocm_cfg.is_some_and(|c| c.n_inj.is_some()) || entry.contains("_inject_");
    let rocm = tune.is_none();
    let rocm_256 = rocm_cfg.is_none_or(|c| c.tune.norm_256);
    let nt = norm_threads(hidden, rocm, rocm_256, inject);
    let wdef = if inject {
        "HCP_NORM_INJ_WAVES"
    } else {
        "HCP_NORM_WAVES"
    };
    hc_source(
        tune,
        rocm_waves.map(|v| (wdef, v)),
        entry,
        slots,
        nt,
        Some(flags),
        rocm_cfg,
    )
}

pub(super) fn hc_source(
    tune: Option<base::Tune>,
    rocm_waves: Option<(&'static str, usize)>,
    entry: &'static str,
    slots: usize,
    nt: usize,
    flags: Option<u8>,
    rocm_cfg: Option<RocmNormCfg>,
) -> Source {
    let Some(t) = tune else {
        let mut defs: Vec<(&'static str, usize)> = Vec::new();
        if let Some(w) = rocm_waves {
            defs.push(w);
        }
        if slots > 1 {
            defs.push(("HCP_SLOTS", slots));
        }
        if nt != NORM_THREADS {
            defs.push(("HCP_NORM_THREADS", nt));
        }
        if let Some(f) = flags.filter(|_| entry.ends_with("_mixed")) {
            defs.push(("HCP_FLAGS", usize::from(f)));
        }
        if let Some(cfg) = rocm_cfg {
            defs.push(("HCP_HC", cfg.hc));
            if let Some(ni) = cfg.n_inj {
                defs.push(("HCP_N_INJ", ni));
            }
            if cfg.tune.nt_mode != DEF_NT_MODE {
                defs.push(("HCP_NT_MODE", cfg.tune.nt_mode));
            }
            if cfg.tune.pipe != DEF_PIPE {
                defs.push(("HCP_PIPE", cfg.tune.pipe));
            }
            if cfg.tune.fast_sig != DEF_FAST_SIG {
                defs.push(("HCP_FAST_SIG", cfg.tune.fast_sig));
            }
        }
        return Source::rocm(cuda_prefixed(rocm_text(), defs), entry);
    };
    let mut s = PORT.source(t, entry);
    if slots > 1 {
        s = with_cuda_define(s, "HCP_SLOTS", slots);
    }
    if nt != NORM_THREADS {
        s = with_cuda_define(s, "HCP_NORM_THREADS", nt);
    }
    if let Some(f) = flags.filter(|_| entry.ends_with("_mixed")) {
        s = with_cuda_define(s, "HCP_FLAGS", usize::from(f));
    }
    s
}

fn entry_name(norm: bool, gated: bool, flags: u8) -> &'static str {
    match (norm, gated, flags) {
        (false, false, 0) => "cuda_hc_post_f32",
        (false, false, 0b1111) => "cuda_hc_post_bf16",
        (false, false, _) => "cuda_hc_post_mixed",
        (false, true, 0b11_1111) => "cuda_hc_post_gated_bf16",
        (false, true, _) => "cuda_hc_post_gated_mixed",
        (true, false, 0) => "cuda_hc_post_norm_f32",
        (true, false, 0b11_1111) => "cuda_hc_post_norm_bf16",
        (true, false, _) => "cuda_hc_post_norm_mixed",
        (true, true, 0b1111_1111) => "cuda_hc_post_norm_gated_bf16",
        (true, true, _) => "cuda_hc_post_norm_gated_mixed",
    }
}

fn hc_post_accepts(k: &HcPost, i: usize, f: &dyn Stored) -> bool {
    match i {
        0..=2 => flag_form(k.flags, i as u8, f),
        3 | 4 if k.gated => flag_form(k.flags, i as u8 + 1, f),
        _ => false,
    }
}

fn hc_post_emits(k: &HcPost, f: &dyn Stored) -> bool {
    flag_form(k.flags, 3, f)
}

fn hc_post_launches(k: &HcPost, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid((post_items(k.rows, k.hidden).div_ceil(THREADS), 1), THREADS);
    let mut args: Vec<Arg> = (0..if k.gated { 5 } else { 3 })
        .map(|i| step.read(i))
        .collect();
    args.extend([
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.hc),
        Arg::count(k.hidden),
        Arg::count(usize::from(k.flags)),
    ]);
    vec![Launch { args, shape }]
}

fn hc_post_load(k: &HcPost, _: usize) -> Option<Load> {
    let h_elems = k.rows * k.hc * k.hidden;
    let mut reads = vec![
        flag_bytes(k.flags, 0, h_elems),
        flag_bytes(k.flags, 1, k.rows * k.hidden),
        flag_bytes(k.flags, 2, k.rows * k.hc),
    ];
    if k.gated {
        reads.push(flag_bytes(k.flags, 4, k.rows * k.hidden));
        reads.push(flag_bytes(k.flags, 5, k.rows));
    }
    Some(Load {
        threads: post_items(k.rows, k.hidden).div_ceil(THREADS) * THREADS,
        group: THREADS,
        trips: k.hc as f64,
        reads,
        written: flag_bytes(k.flags, 3, h_elems),
        flight: THREADS as f64,
        ..Load::default()
    })
}

fn peel_expand(tree: &Tree, t: T, want_axis: u32, hshape: &[usize]) -> Option<T> {
    if tree.root(t) {
        return None;
    }
    let node = tree.node(t);
    let Term::Op(Op::View(View::Expand { axis, .. })) = node.term else {
        return None;
    };
    if axis != want_axis || node.shape != hshape {
        return None;
    }
    let src = node.args[0];
    let s = &tree.node(src).shape;
    if s.len() != hshape.len()
        || s[want_axis as usize] != 1
        || s.iter()
            .zip(hshape)
            .enumerate()
            .any(|(i, (&g, &w))| i != want_axis as usize && g != w)
    {
        return None;
    }
    Some(strip_reshapes(tree, src))
}

struct PostMatch {
    hyper: T,
    y: T,
    inj: T,
    gated: Option<(T, T, bool, bool)>,
    rows: usize,
    hc: usize,
    hidden: usize,
    total: usize,
    flags: u8,
}

fn peel_gated_add(
    tree: &Tree,
    y: T,
    rows: usize,
    hidden: usize,
) -> Option<(T, T, T, bool, bool, bool)> {
    let yn = (!tree.root(y)).then(|| tree.node(y))?;
    if yn.term != Term::Stage(Stage::Add) || yn.args.len() != 2 || yn.shape.is_empty() {
        return None;
    }
    let last = (yn.shape.len() - 1) as u32;
    let [a, b] = [yn.args[0], yn.args[1]];
    for (y_main, mul_t) in [(a, b), (b, a)] {
        let mn = tree.node(mul_t);
        if tree.root(mul_t)
            || mn.term != Term::Stage(Stage::Mul)
            || mn.args.len() != 2
            || mn.shape != yn.shape
        {
            continue;
        }
        let [ma, mb] = [mn.args[0], mn.args[1]];
        for (y2, exp_t) in [(ma, mb), (mb, ma)] {
            let en = tree.node(exp_t);
            let Term::Op(Op::View(View::Expand { axis, .. })) = en.term else {
                continue;
            };
            if tree.root(exp_t) || axis != last || en.shape != yn.shape || en.args.len() != 1 {
                continue;
            }
            let sig_t = en.args[0];
            let sn = tree.node(sig_t);
            if tree.root(sig_t)
                || sn.term != Term::Stage(Stage::Act(Act::Sigmoid))
                || sn.args.len() != 1
                || sn.shape.len() != yn.shape.len()
                || sn.shape[last as usize] != 1
                || sn.shape[..last as usize] != yn.shape[..last as usize]
                || tree.elements(sig_t) != rows
            {
                continue;
            }
            let gate = peel_reshape_local(tree, sn.args[0]);
            if tree.elements(y_main) != rows * hidden
                || tree.elements(y2) != rows * hidden
                || tree.elements(gate) != rows
            {
                continue;
            }
            if let (Some(yb), Some(y2b), Some(gb)) = (
                form_bf16(tree.node(y_main).form),
                form_bf16(tree.node(y2).form),
                form_bf16(tree.node(gate).form),
            ) {
                return Some((y_main, y2, gate, yb, y2b, gb));
            }
        }
    }
    None
}

fn match_hc_post(tree: &Tree, at: T, peel: bool) -> Option<PostMatch> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Add) {
        return None;
    }
    let o_bf16 = form_bf16(node.form)?;
    let (a, b) = (node.args[0], *node.args.get(1)?);
    for (hyper, mul) in [(a, b), (b, a)] {
        let (mnode, hnode) = (tree.node(mul), tree.node(hyper));
        let Some(h_bf16) = (!tree.root(mul)).then(|| form_bf16(hnode.form)).flatten() else {
            continue;
        };
        let hshape = &hnode.shape;
        let rank = hshape.len();
        if mnode.term != Term::Stage(Stage::Mul)
            || rank < 2
            || mnode.shape != *hshape
            || node.shape != *hshape
        {
            continue;
        }
        let (hc, hidden, total) = (hshape[rank - 2], hshape[rank - 1], tree.elements(hyper));
        let Some(row_stride) = hc.checked_mul(hidden) else {
            continue;
        };
        if !(2..=MAX_HC).contains(&hc)
            || hidden == 0
            || total == 0
            || total != tree.elements(at)
            || !total.is_multiple_of(row_stride)
        {
            continue;
        }
        let rows = total / row_stride;
        if u32::try_from(rows).is_err() || u32::try_from(hidden).is_err() {
            continue;
        }
        let Some(y_elems) = rows.checked_mul(hidden) else {
            continue;
        };
        let Some(inj_elems) = rows.checked_mul(hc) else {
            continue;
        };
        let (ma, mb) = (mnode.args[0], *mnode.args.get(1)?);
        for (y_ex, i_ex) in [(ma, mb), (mb, ma)] {
            let (Some(y), Some(inj)) = (
                peel_expand(tree, y_ex, (rank - 2) as u32, hshape),
                peel_expand(tree, i_ex, (rank - 1) as u32, hshape),
            ) else {
                continue;
            };
            let (Some(yb), Some(ib)) =
                (form_bf16(tree.node(y).form), form_bf16(tree.node(inj).form))
            else {
                continue;
            };
            if tree.elements(y) != y_elems || tree.elements(inj) != inj_elems {
                continue;
            }
            let gated_hit = peel_gated_add(tree, y, rows, hidden);
            if !peel && gated_hit.is_none() {
                continue;
            }
            let (y, yb, gated) = if peel {
                if let Some((ym, y2, g, ymb, y2b, gb)) = gated_hit {
                    (ym, ymb, Some((y2, g, y2b, gb)))
                } else {
                    (y, yb, None)
                }
            } else {
                (y, yb, None)
            };
            let flags = u8::from(h_bf16)
                | (u8::from(yb) << 1)
                | (u8::from(ib) << 2)
                | (u8::from(o_bf16) << 3);
            return Some(PostMatch {
                hyper,
                y,
                inj,
                gated,
                rows,
                hc,
                hidden,
                total,
                flags,
            });
        }
    }
    None
}

fn check_post_with(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
    rocm: bool,
    peel: bool,
) -> Option<Result<Vec<Draft>, String>> {
    let m = match_hc_post(tree, at, peel)?;
    let items = m.rows.checked_mul(row_items(m.hidden))?;
    if i32::try_from(items.div_ceil(THREADS)).is_err() {
        return None;
    }
    let (flags, gated, reads) = match m.gated {
        Some((y2, gate, y2b, gb)) => (
            m.flags | (u8::from(y2b) << 4) | (u8::from(gb) << 5),
            true,
            vec![m.hyper, m.y, m.inj, y2, gate],
        ),
        None => (m.flags, false, vec![m.hyper, m.y, m.inj]),
    };
    let target = plan_target(tree, m.rows);
    let (tune, rocm_waves) = if rocm {
        (None, RocmTune::at(&tree.knobs, target).waves_per_eu())
    } else {
        (Some(port.tune(&tree.knobs, &target)), None)
    };
    let k = HcPost {
        rows: m.rows,
        hc: m.hc,
        hidden: m.hidden,
        flags,
        gated,
        tune,
        rocm,
        rocm_waves,
    };
    Some(Ok(vec![Draft::new(k, reads, m.total)]))
}

fn check_hc_post(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    check_post_with(tree, at, port, false, true)
}
fn check_post_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_post_with(tree, at, &PORT, true, true)
}
fn check_post_plain(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_post_with(tree, at, &PORT, true, false)
}

/// Fused HyperConn residual injection and grouped RMSNorm.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm { "rocm_hc_post_norm" } else { "cuda_hc_post_norm" },
    sizes = [self.rows, self.hc, self.hidden],
    work = self.rows * self.hc * self.hidden,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    accepts = hc_pn_accepts,
    emits = hc_pn_emits_at(self, 0, form),
    emits_at = hc_pn_emits_at,
    needs = norm_needs(self.hidden, self.rocm, self.rocm_tune.norm_256, false),
    source = hc_pn_source(self),
    launches = hc_pn_launches,
    load = hc_pn_load,
    load_key = load_key((self.rows, self.hc, self.hidden, self.flags, self.gated, self.tune, (self.rocm, self.rocm_waves, self.rocm_tune, self.slots, self.fold))),
    row_slice = (rows, 1, if self.fold { self.rows + 1 } else { 1 }, 0b11_0111, 0, 0),
    stream_io = (if self.fold { 0 } else { norm_stream(self.hidden, self.slots, self.rocm, self.rocm_tune.norm_256, false) * 0b01_0011 }, if self.fold { 0 } else { norm_stream(self.hidden, self.slots, self.rocm, self.rocm_tune.norm_256, false) * 2 }),
    pdl,
)]
struct HcPostNorm {
    rows: usize,
    hc: usize,
    hidden: usize,
    eps: f32,
    /// Bitmask: bit0=hyper, bit1=y, bit2=inj, bit3=gain, bit4=hn, bit5=hyper_next, bit6=y2, bit7=gate.
    flags: u8,
    gated: bool,
    tune: Option<base::Tune>,
    rocm: bool,
    rocm_waves: Option<usize>,
    rocm_tune: RocmPostTune,
    slots: usize,
    /// Whether output 0 is the next matmul's MXFP8 prep.
    fold: bool,
}

fn hc_pn_source(k: &HcPostNorm) -> Source {
    let entry = entry_name(true, k.gated, k.flags);
    let rocm_cfg = k.rocm.then_some(RocmNormCfg {
        tune: k.rocm_tune,
        hc: k.hc,
        n_inj: None,
    });
    let mut s = norm_source(
        k.tune,
        k.rocm_waves,
        entry,
        k.slots,
        k.hidden,
        k.flags,
        rocm_cfg,
    );
    if k.fold {
        s = with_cuda_define(s, "HCP_FOLD", 1);
    }
    s
}

fn hc_pn_accepts(k: &HcPostNorm, i: usize, f: &dyn Stored) -> bool {
    match i {
        0..=3 => flag_form(k.flags, i as u8, f),
        4 | 5 if k.gated => flag_form(k.flags, i as u8 + 2, f),
        _ => false,
    }
}

fn hc_pn_emits_at(k: &HcPostNorm, output: usize, f: &dyn Stored) -> bool {
    let bit = match output.checked_sub(usize::from(k.fold)) {
        None => return f.name() == "f32",
        Some(0) => 4,
        Some(1) => 5,
        _ => return false,
    };
    flag_form(k.flags, bit, f)
}

fn hc_pn_launches(k: &HcPostNorm, step: &Step) -> Vec<Launch> {
    let shape = Shape::grid(
        (k.rows * k.hc, 1),
        norm_threads(k.hidden, k.rocm, k.rocm_tune.norm_256, false),
    );
    let mut args: Vec<Arg> = (0..if k.gated { 6 } else { 4 })
        .map(|i| step.read(i))
        .collect();
    let hn = usize::from(k.fold);
    args.extend([step.out_at(hn), step.out_at(hn + 1)]);
    args.push(if k.fold {
        step.out_at(0)
    } else {
        Arg::value(&0u64)
    });
    args.extend([
        Arg::count(k.rows),
        Arg::count(k.hc),
        Arg::count(k.hidden),
        Arg::value(&k.eps),
        Arg::count(usize::from(k.flags)),
    ]);
    vec![Launch { args, shape }]
}

fn hc_pn_load(k: &HcPostNorm, _: usize) -> Option<Load> {
    let h_elems = k.rows * k.hc * k.hidden;
    let mut reads = vec![
        flag_bytes(k.flags, 0, h_elems),
        flag_bytes(k.flags, 1, k.rows * k.hidden),
        flag_bytes(k.flags, 2, k.rows * k.hc),
        flag_bytes(k.flags, 3, k.hc * k.hidden),
    ];
    if k.gated {
        reads.push(flag_bytes(k.flags, 6, k.rows * k.hidden));
        reads.push(flag_bytes(k.flags, 7, k.rows));
    }
    let nt = norm_threads(k.hidden, k.rocm, k.rocm_tune.norm_256, false);
    let prep = k.rows.div_ceil(128) * 128 * k.hc * k.hidden * 33 / 32 * usize::from(k.fold);
    Some(Load {
        threads: k.rows * k.hc * nt,
        group: nt,
        trips: k.hidden.div_ceil(nt * 8) as f64,
        reads,
        written: flag_bytes(k.flags, 4, h_elems) + flag_bytes(k.flags, 5, h_elems) + prep as f64,
        flight: nt as f64,
        group_bytes: norm_smem(nt, false) as f64,
        ..Load::default()
    })
}

fn peel_reshape_local(tree: &Tree, mut t: T) -> T {
    while let Term::Op(Op::View(View::Reshape(_))) = tree.node(t).term {
        t = tree.node(t).args[0];
    }
    t
}

fn valid_gain_shape(shape: &[usize], hc: usize, hidden: usize) -> bool {
    let trimmed: Vec<usize> = shape.iter().copied().skip_while(|&d| d == 1).collect();
    trimmed == [hc * hidden] || trimmed == [hc, hidden]
}

struct PostNormMatch {
    pm: PostMatch,
    post_id: T,
    rms_id: T,
    gain_id: T,
    eps: f32,
    flags: u8,
    gated: bool,
}

fn match_post_norm(tree: &Tree, at: T, peel: bool) -> Option<PostNormMatch> {
    let add = tree.node(at);
    if add.term != Term::Stage(Stage::Add) {
        return None;
    }
    let hn_bf16 = form_bf16(add.form)?;
    let [a, b] = add.args[..] else { return None };
    for (r_id, m_id) in [(a, b), (b, a)] {
        let mn = tree.node(m_id);
        if tree.root(m_id)
            || mn.term != Term::Stage(Stage::Mul)
            || mn.shape != add.shape
            || tree.node(r_id).shape != add.shape
        {
            continue;
        }
        let [ma, mb] = mn.args[..] else { continue };
        let gain_id = if ma == r_id {
            mb
        } else if mb == r_id {
            ma
        } else {
            continue;
        };
        let Some(gain_bf16) = form_bf16(tree.node(gain_id).form) else {
            continue;
        };
        let rms_id = peel_reshape_local(tree, r_id);
        let Term::Stage(Stage::Rms { eps }) = tree.node(rms_id).term else {
            continue;
        };
        if tree.root(rms_id) || !eps.is_finite() || eps < 0.0 {
            continue;
        }
        let post_id = tree.node(rms_id).args[0];
        if !tree.root(post_id) || post_id.0 >= at.0 {
            continue;
        }
        let Some(pm) = match_hc_post(tree, post_id, peel) else {
            continue;
        };
        if tree.node(rms_id).shape != tree.node(post_id).shape
            || tree.elements(at) != pm.total
            || !valid_gain_shape(&tree.node(gain_id).shape, pm.hc, pm.hidden)
            || pm.hidden > (u32::MAX as usize) - NORM_THREADS
            || pm
                .rows
                .checked_mul(pm.hc)
                .and_then(|g| i32::try_from(g).ok())
                .is_none()
            || ((post_id.0 + 1)..at.0)
                .map(T)
                .any(|u| u != rms_id && tree.node(u).args.contains(&post_id))
        {
            continue;
        }
        let base_flags = (pm.flags & 0b0111)
            | (u8::from(gain_bf16) << 3)
            | (u8::from(hn_bf16) << 4)
            | (((pm.flags >> 3) & 1) << 5);
        let (flags, gated) = match pm.gated {
            Some((_, _, y2b, gb)) => (
                base_flags | (u8::from(y2b) << 6) | (u8::from(gb) << 7),
                true,
            ),
            None => (base_flags, false),
        };
        return Some(PostNormMatch {
            pm,
            post_id,
            rms_id,
            gain_id,
            eps,
            flags,
            gated,
        });
    }
    None
}

fn match_hc_post_norm(tree: &Tree, at: T) -> Option<PostNormMatch> {
    match_post_norm(tree, at, true)
}

/// The norm at `x`, also writing an MXFP8 prep.
pub fn hc_norm_fold(tree: &Tree, x: T, (m, k, len): (usize, usize, usize)) -> Option<Draft> {
    let draft = pn_draft(tree, peel_reshape_local(tree, x), false, true, Some(len))?;
    let [rows, hc, hidden] = draft.kernel.sizes()[..] else {
        return None;
    };
    let fits = rows == m && hc * hidden == k && hidden.is_multiple_of(128) && hidden <= 2560;
    fits.then_some(draft)
}

fn pn_draft(tree: &Tree, at: T, rocm: bool, peel: bool, fold: Option<usize>) -> Option<Draft> {
    let m = match_post_norm(tree, at, peel)?;
    let mut reads = vec![m.pm.hyper, m.pm.y, m.pm.inj, m.gain_id];
    if let Some((y2, gate, _, _)) = m.pm.gated {
        reads.extend([y2, gate]);
    }
    let (tune, rocm_waves, rocm_tune, slots) =
        norm_setup(tree, m.pm.rows, m.pm.hidden, rocm, false);
    let kernel = HcPostNorm {
        rows: m.pm.rows,
        hc: m.pm.hc,
        hidden: m.pm.hidden,
        eps: m.eps,
        flags: m.flags,
        gated: m.gated,
        tune,
        rocm,
        rocm_waves,
        rocm_tune,
        slots,
        fold: fold.is_some(),
    };
    let mut draft = Draft::new(kernel, reads, fold.unwrap_or(m.pm.total));
    draft.also.extend(fold.map(|_| (at, m.pm.total)));
    Some(draft.also(m.post_id, m.pm.total))
}

fn check_pn_with(tree: &Tree, at: T, rocm: bool, peel: bool) -> Option<Result<Vec<Draft>, String>> {
    Some(Ok(vec![pn_draft(tree, at, rocm, peel, None)?]))
}
fn check_hc_post_norm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_pn_with(tree, at, false, true)
}
fn check_pn_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_pn_with(tree, at, true, true)
}
fn check_pn_plain(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    check_pn_with(tree, at, true, false)
}

cuda_rule!("cuda_hc_post_norm", check = check_hc_post_norm);
rocm_rule!("rocm_hc_post", check = check_post_rocm);
rocm_rule!("rocm_hc_post_plain", check = check_post_plain);
rocm_rule!("rocm_hc_post_norm", check = check_pn_rocm);
rocm_rule!("rocm_hc_pn_plain", check = check_pn_plain);
