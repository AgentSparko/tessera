//! RDNA 3/3.5/4 wave-cooperative picked MXFP4 decode kernels.

use crate::moe::{MAX_GROUP_EXPERTS, group_draft_raw, max_pick_tiles, meta_len};
use crate::plan_target;
use tessera_cuda_rocm_trellis::match_mix;
use tessera_device::{cuda_prefixed, form_bf16, io_defs, rocm_rule};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_linear::io::{rocm_needs, x_accepts};
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::sites::{Coded, Matmul};
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Term, Tree, load_key,
};

const SRC: &str = include_str!("picked_mxfp4.cu");
const SMEM_U32: usize = 140;
const PF_BM: usize = 16;
const PF_SMEM: usize = (2 * (16 * 32 + 64 * 32) * 2) + (32 * 4);

tessera_device::device_module!(pub(crate) rocm_mx4_source = Rocm("rocm_picked_mxfp4.kernel", SRC));

tessera_kernel_registry::knob_table! {
    kernel "rocm_picked_mxfp4" as Mx4Tune;
    tile_mode = 0, knob 0..=3;
    narrow_max_n = 128, knob 0..=1024;
    narrow_max_rows = 16, knob 0..=65535;
    mix_max_rows = 256, knob 0..=65535;
    nt = 0, knob 0..=1;
    nt = 1, chip "gfx1151";
    reg_steps = 0, knob 0..=4;
    reg_steps = 4, chip "gfx1151";
    waves_per_eu, knob 1..=16, unset;
    waves_per_eu = 8, chip "gfx1151";
    pf_min_rows = 64, knob 16..=65535;
    pf_min_picks_x10 = 10, knob 0..=1000;
    pf_waves_per_eu, knob 1..=16, unset;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Mx4Kind {
    R1,
    R2,
    R4,
    Nar4,
    Pf,
}

impl Mx4Kind {
    fn pick_cols(mode: usize, n: usize, k: usize) -> Self {
        match mode {
            1 => Self::R1,
            2 => Self::R2,
            3 => Self::R4,
            _ if k < 1024 && n >= 2048 => Self::R4,
            _ if k >= 2048 && n <= 1024 => Self::R1,
            _ => Self::R2,
        }
    }

    fn meta(self, mix: bool, direct: bool) -> (usize, usize, usize, &'static str, usize) {
        let (rn, th) = match self {
            Self::R1 => (1, 64),
            Self::R2 => (2, 64),
            Self::R4 => (4, 64),
            Self::Nar4 => (1, 128),
            Self::Pf => (4, 128),
        };
        let smem = match self {
            Self::Pf => PF_SMEM,
            Self::Nar4 => (4 * SMEM_U32 + 4) * 4,
            _ if direct => usize::from(mix) * 4,
            _ => (2 * SMEM_U32 + usize::from(mix)) * 4,
        };
        let (entry, id) = match (mix, self) {
            (false, Self::R1) => ("rocm_mx4_r1", 1),
            (false, Self::R2) => ("rocm_mx4_r2", 2),
            (false, Self::R4) => ("rocm_mx4_r4", 3),
            (false, Self::Nar4) => ("rocm_mx4_nar4", 4),
            (false, Self::Pf) => ("rocm_mx4_pf", 8),
            (true, Self::R1) => ("rocm_mx4_mix_r1", 5),
            (true, Self::R4) => ("rocm_mx4_mix_r4", 7),
            (true, _) => ("rocm_mx4_mix_r2", 6),
        };
        (rn, th, smem, entry, id)
    }

    fn across(self, n: usize) -> usize {
        match self {
            Self::Nar4 => n,
            Self::R1 => n.div_ceil(2),
            Self::R2 => n.div_ceil(4),
            Self::R4 => n.div_ceil(8),
            Self::Pf => n.div_ceil(64),
        }
    }
}

/// RDNA 3/3.5/4 wave-cooperative picked MXFP4 decode and grouped prefill kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.kind == Mx4Kind::Pf { "rocm_picked_mxfp4_pf" } else if self.k_top > 0 { "rocm_picked_mxfp4_mix" } else { "rocm_picked_mxfp4" },
    sizes = [self.dims[0], self.dims[1], self.dims[2], self.k_top],
    work = self.dims[0] * self.dims[1] * self.dims[2],
    accepts = mx4_accepts,
    emits = x_accepts(self.io[1], form),
    needs = { let (_, th, smem, _, _) = self.meta(); rocm_needs(smem, th, self.kind == Mx4Kind::Pf) },
    order = Order::PerConfig,
    source = mx4_source(self),
    launches = mx4_launches,
    shape = Shape::grid((self.kind.across(self.dims[1]), if self.kind == Mx4Kind::Pf { max_pick_tiles(self.dims[0], self.pick[0], PF_BM) } else { self.dims[0] }), self.meta().1),
    load = mx4_load,
    load_key = load_key((
        self.kind, self.dims, self.pick, self.k_top, self.io,
        self.relu2, self.clamp_bits, self.nt, self.waves, self.reg_steps, self.form.name(),
    )),
    unproven,
)]
struct RocmPickedMx4 {
    kind: Mx4Kind,
    dims: [usize; 3],
    pick: [usize; 5],
    k_top: usize,
    io: [bool; 4],
    relu2: bool,
    clamp_bits: u32,
    nt: bool,
    reg_steps: usize,
    waves: Option<usize>,
    form: &'static dyn Stored,
}

impl RocmPickedMx4 {
    fn meta(&self) -> (usize, usize, usize, &'static str, usize) {
        self.kind.meta(self.k_top > 0, self.reg_steps != 0)
    }
}

fn mx4_accepts(k: &RocmPickedMx4, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(k.io[0], form),
        1 => form.name() == k.form.name(),
        2 => form.name() == if k.kind == Mx4Kind::Pf { "f32" } else { "u32" },
        3 if k.k_top > 0 => x_accepts(k.io[2], form),
        _ => false,
    }
}

fn mx4_source(k: &RocmPickedMx4) -> Source {
    let (_, _, _, entry, kind_id) = k.meta();
    let mut defs = io_defs([("MX4_ONLY_KIND", kind_id)], k.io[0], k.io[1], k.io[2]);
    let mut push = |c: bool, name, val| {
        if c {
            defs.push((name, val));
        }
    };
    push(k.nt, "MX4_NT", 1);
    if let Some(w) = k.waves {
        push(true, "ROCM_MX4_WAVES", w);
    }
    push(k.relu2, "MX4_RELU2", 1);
    push(
        k.relu2 && k.clamp_bits != 0,
        "MX4_CLAMP_BITS",
        k.clamp_bits as usize,
    );
    push(k.io[3], "MID_BF16", 1);
    if k.reg_steps != 0 {
        push(true, "MX4_REG_STEPS", k.reg_steps);
        push(true, "MX4_REG_GROUPS", k.dims[2] / 256);
    } else if k.kind != Mx4Kind::Pf {
        let depth = k.dims[2];
        push(depth < 1024, "MX4_NO_MAIN", 1);
        push(depth.is_multiple_of(512), "MX4_K512", 1);
        if depth.is_multiple_of(1024) {
            push(true, "MX4_K1024", 1);
        } else {
            push((depth & 1023) <= 928, "MX4_SMALL_TAIL", 1);
            push(depth.is_multiple_of(256), "MX4_K256", 1);
        }
    }
    Source::rocm(cuda_prefixed(rocm_mx4_source(), defs), entry)
}

fn mx4_launches(k: &RocmPickedMx4, step: &Step) -> Vec<Launch> {
    let shape = k.shape().expect("a grid");
    if k.kind == Mx4Kind::Pf {
        let mt = max_pick_tiles(k.dims[0], k.pick[0], PF_BM);
        let counts = [
            k.dims[1], k.dims[2], k.pick[0], k.pick[1], k.pick[2], k.pick[3], mt,
        ];
        return vec![Launch::plain(step, &counts, shape)];
    }
    let counts = [
        k.dims[1], k.dims[2], k.pick[0], k.pick[1], k.pick[2], k.pick[3], k.pick[4],
    ];
    if k.k_top == 0 {
        return vec![Launch::plain(step, &counts, shape)];
    }
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.out(),
        step.out_at(1),
        step.out_at(2),
    ];
    args.extend(counts.into_iter().chain([k.k_top]).map(Arg::count));
    vec![Launch { args, shape }]
}

fn mx4_load(k: &RocmPickedMx4, _: usize) -> Option<Load> {
    let [rows, n, depth] = k.dims;
    let (rn, th, smem, _, _) = k.meta();
    let rnf = rn as f64;
    let pf = k.kind == Mx4Kind::Pf;
    let tiles = if pf {
        max_pick_tiles(rows, k.pick[0], PF_BM)
    } else {
        rows
    };
    let w_tiles = if pf {
        let passes = rows.div_ceil(k.pick[0].max(1)).div_ceil(PF_BM);
        tiles.min(k.pick[0].saturating_mul(passes).max(1))
    } else {
        rows
    };
    let mut reads = vec![
        k.form.bytes(w_tiles * n * depth) as f64,
        (if k.io[0] { 2 } else { 4 } * (rows / k.pick[3]) * depth) as f64,
        (4 * if pf {
            meta_len(rows, k.pick[0], PF_BM)
        } else {
            rows
        }) as f64,
    ];
    if k.k_top > 0 {
        reads.push((if k.io[2] { 2 } else { 4 } * rows) as f64);
    }
    let out_rows = rows.checked_div(k.k_top).unwrap_or(rows);
    let step_k = if k.kind == Mx4Kind::Nar4 {
        4096.0
    } else {
        1024.0
    };
    let trip = if pf {
        Ops::default()
    } else {
        Ops {
            float: 24.0 * rnf,
            int: 20.0 * rnf,
            loads: 1.5 * rnf,
            width: 16.0,
            fresh: 1.0,
            shared: if k.reg_steps == 0 { rnf } else { 0.0 },
            held: 32.0,
            e2m1: 32.0 * rnf,
            ..Ops::default()
        }
    };
    Some(Load {
        threads: k.kind.across(n) * tiles * th,
        group: th,
        trips: (depth as f64 / step_k).max(1.0),
        trip,
        reads,
        written: (if k.io[1] { 2 } else { 4 } * out_rows * n) as f64,
        flight: 1024.0,
        group_bytes: smem as f64,
    })
}

fn match_relu2(tree: &Tree, at: T) -> Option<(T, bool, u32)> {
    let n = tree.node(at);
    if n.term != Term::Stage(Stage::Mul) || n.args.len() != 2 || n.args[0] != n.args[1] {
        return None;
    }
    let (r, rn) = (n.args[0], tree.node(n.args[0]));
    if !tree.joins_square(r) || rn.term != Term::Stage(Stage::Act(Act::Relu)) {
        return None;
    }
    let r_bf = form_bf16(rn.form)?;
    let &src = rn.args.first()?;
    let (mat, clamp) = Coded::softcap(tree, src).map_or((src, 0), |(x, c)| (x, c.to_bits()));
    if tree.root(mat) || tree.node(mat).term != Term::Op(Op::Matmul) {
        return None;
    }
    Some((mat, r_bf || form_bf16(tree.node(mat).form)?, clamp))
}

fn check_site(tree: &Tree, mat: T) -> Option<(Matmul, T, [usize; 5], usize, bool)> {
    let s: Matmul = tree.site(mat)?;
    let p = s.picked?;
    if s.form.name() != "mxfp4" || tree.node(p.ids).form.name() != "u32" {
        return None;
    }
    let (x_bf, first, x_el) = (
        form_bf16(tree.node(s.x).form)?,
        p.first.unwrap_or(0),
        tree.elements(s.x),
    );
    if s.m == 0 || s.n == 0 || s.k == 0 || !s.k.is_multiple_of(32) || !x_el.is_multiple_of(s.k) {
        return None;
    }
    let x_rows = x_el / s.k;
    if p.count == 0
        || p.stride == 0
        || p.repeat == 0
        || x_rows == 0
        || !s.m.is_multiple_of(x_rows)
        || s.m / x_rows != p.repeat
        || tree.elements(p.ids) != s.m
        || tree.elements(mat) != s.m.checked_mul(s.n)?
        || p.offset.checked_add(s.n)? > p.stride
    {
        return None;
    }
    let pick = [p.count, p.stride, p.offset, p.repeat, first];
    u16::try_from(s.m).ok()?;
    for v in [s.n, s.k].into_iter().chain(pick) {
        u32::try_from(v).ok()?;
    }
    x_rows.checked_mul(s.k)?.checked_mul(4)?;
    p.count
        .checked_mul(p.stride)?
        .checked_mul((s.k / 32).checked_mul(17)?)?;
    s.m.checked_mul(s.n)?.checked_mul(4)?;
    Some((s, p.ids, pick, x_rows, x_bf))
}

fn propose_mx4(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !tree.chip.starts_with("gfx11") && !tree.chip.starts_with("gfx12") {
        return None;
    }
    let (mat, mix, relu2, clamp_bits, y_bf, o_bf, mid_bf) = if let Some(m) = match_mix(tree, at) {
        let mid = form_bf16(tree.node(m.down_at).form)?;
        (
            m.down_at,
            Some((m.rows, m.k_top, m.out_dim, m.w_t)),
            false,
            0,
            m.out_bf16,
            m.w_bf16,
            mid,
        )
    } else {
        let y = form_bf16(writable(tree.node(at).form))?;
        let (m, r2, mid, cb) =
            match_relu2(tree, at).map_or((at, false, false, 0), |(m, mid, cb)| (m, true, mid, cb));
        (m, None, r2, cb, y, false, mid)
    };
    let (s, ids, pick, x_rows, x_bf) = check_site(tree, mat)?;
    let tune = Mx4Tune::at(&tree.knobs, plan_target(tree, x_rows));
    let use_pf = s.m >= tune.pf_min_rows()
        && pick[0] <= MAX_GROUP_EXPERTS
        && s.m.saturating_mul(10) >= pick[0].saturating_mul(tune.pf_min_picks_x10());
    let (kind, k_top) = match mix {
        Some((toks, kt, od, _))
            if !use_pf && s.m == toks * kt && s.n == od && s.m <= tune.mix_max_rows() =>
        {
            (Mx4Kind::pick_cols(tune.tile_mode(), s.n, s.k), kt)
        }
        Some(_) => return None,
        None => {
            if tree.elements(at) != s.m.checked_mul(s.n)? {
                return None;
            }
            let k = if use_pf {
                Mx4Kind::Pf
            } else if s.n <= tune.narrow_max_n() && s.k >= 2048 && s.m <= tune.narrow_max_rows() {
                Mx4Kind::Nar4
            } else {
                Mx4Kind::pick_cols(tune.tile_mode(), s.n, s.k)
            };
            (k, 0)
        }
    };
    let across = kind.across(s.n);
    u32::try_from(across).ok()?;
    let direct = match kind {
        Mx4Kind::R4 => k_top == 0 && s.k < 1024 && s.n.is_multiple_of(4),
        Mx4Kind::R1 => k_top > 0,
        _ => false,
    };
    let reg_steps = if direct && s.k.is_multiple_of(256) {
        tune.reg_steps()
    } else {
        0
    };
    let k = RocmPickedMx4 {
        kind,
        dims: [s.m, s.n, s.k],
        pick,
        k_top,
        io: [x_bf, y_bf, o_bf, mid_bf],
        relu2,
        clamp_bits,
        nt: tune.nt() != 0,
        reg_steps,
        waves: if kind == Mx4Kind::Pf {
            tune.pf_waves_per_eu()
        } else {
            tune.waves_per_eu()
        },
        form: s.form,
    };
    if kind == Mx4Kind::Pf {
        return Some(vec![
            group_draft_raw(s.m, pick[0], pick[4], ids, PF_BM),
            Draft::new(
                k,
                [Read::Node(s.x), Read::Node(s.w), Read::Draft(0)],
                s.m * s.n,
            ),
        ]);
    }
    let draft = match mix {
        Some((toks, _, _, w_t)) => Draft::new(k, [s.x, s.w, ids, w_t], toks * s.n)
            .scratch(s.m * s.n)
            .counters(toks.checked_mul(across)?),
        None => Draft::new(k, [s.x, s.w, ids], s.m * s.n),
    };
    Some(vec![draft])
}

rocm_rule!("rocm_picked_mxfp4", propose_mx4);
