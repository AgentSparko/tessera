//! Fused dual-RMS concat and MXFP8 `Gate::down` site and kernel.

use tessera_graph::{Op, Order, Stage, View};
use tessera_kernels::RowCfg;
use tessera_kernels::gate::{f32_only, peel_slice};
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::module::{LANES, Ported, Target};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Step, T, Term, Tree, load_key,
};

const SMEM_B4N16: usize = 4672;
const SMEM_B8N16: usize = 4528;
const SMEM_B16N64: usize = 11_632;
const SMALL_F32_MAX_ROWS: usize = 8;
const LARGE_MIN_ROWS: usize = 128;
const MAX_SK_H: usize = 9;
const TARGET_CTAS: usize = 144;

tessera_lower::knob_table! {
    kernel "gate_down" as PlanTune;
    small_max_rows = SMALL_F32_MAX_ROWS, knob 8..=64;
    large_min_rows = LARGE_MIN_ROWS, knob 9..=4096;
    target_ctas = TARGET_CTAS, knob 1..=4096;
    max_sk_h = MAX_SK_H, knob 1..=64;
    splits, knob 1..=64, unset;
}

tessera_lower::kernel_base! {
    kernel "gate_down";
    abstract {
        name: &'static str,
        // Small F32, mid MX8, and large MX8 entries.
        entries: [&'static str; 3],
    }
    concrete {
        // Four warps per block.
        warps: GD_WARPS = 4;
        // Minimum resident blocks per SM (7+ spills on f32_b4n16).
        min_groups: GD_MIN_GROUPS = 4, knob 1..=6;
    }
}

/// The launch shape and load read the warp count.
const fn required(_: &Port) -> &'static [&'static str] {
    &["warps"]
}

fn threads(tune: Tune) -> usize {
    tune.warps() * LANES
}

#[derive(Clone, Copy, Debug)]
struct GateDownSpec {
    rows: usize,
    n: usize,
    w_a: usize,
    w_b: usize,
    stride_a: usize,
    off_a: usize,
    stride_b: usize,
    off_b: usize,
    eps_a: f32,
    eps_b: f32,
    bm: usize,
    bn: usize,
    sk_h: usize,
}

impl GateDownSpec {
    fn smem(&self) -> usize {
        match (self.bm, self.bn) {
            (4, 16) => SMEM_B4N16,
            (8, 16) => SMEM_B8N16,
            _ => SMEM_B16N64,
        }
    }

    fn key(&self, name: &'static str, tune: Tune) -> u64 {
        load_key((
            self.rows, self.n, self.w_a, self.w_b, self.bm, self.bn, self.sk_h, name, tune,
        ))
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.0.port.name,
    sizes = [self.0.spec.rows, self.0.spec.n, self.0.spec.w_a + self.0.spec.w_b],
    work = self.0.spec.rows * self.0.spec.n * (self.0.spec.w_a + self.0.spec.w_b),
    guess = GUESS * 0.25,
    accepts = gate_down_accepts,
    emits = f32_only,
    needs = self.0.port.module.needs(self.0.spec.smem(), threads(self.0.tune)),
    order = Order::PerConfig,
    source = self.0.port.source(self.0.tune, self.entry()),
    launches = gate_down_launches,
    load = gate_down_load,
    load_key = self.0.spec.key(self.0.port.name, self.0.tune),
)]
struct GateDown(Ported<GateDownSpec, Port, Tune>);

impl GateDown {
    fn entry(&self) -> &'static str {
        match (self.0.spec.bm, self.0.spec.bn) {
            (4, 16) => self.0.port.entries[0],
            (8, 16) => self.0.port.entries[1],
            _ => self.0.port.entries[2],
        }
    }
}

fn gate_down_accepts(_: &GateDown, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 1 => form.name() == F32_FORM.name(),
        2 => form.name() == "mxfp8",
        _ => false,
    }
}

fn gate_down_load(k: &GateDown, _: usize) -> Option<Load> {
    let s = &k.0.spec;
    let th = threads(k.0.tune);
    let (n_tiles, m_tiles, total_z) = (s.n / s.bn, s.rows.div_ceil(s.bm), 2 * s.sk_h);
    let groups = n_tiles * total_z * m_tiles;
    let st_max = (s.w_a / 128).max(s.w_b / 128);
    let trips = st_max.div_ceil(s.sk_h) as f64;
    let w_bytes = (s.n * ((s.w_a + s.w_b) / 32) * 33) as f64;
    let sk_bytes = (4 * total_z * s.rows * (s.n + n_tiles)) as f64;
    let active = s.rows.min(s.bm) as f64;
    let w_loads = (s.bn * 9) as f64 / th as f64;
    let x_loads = 0.25 * active;
    let held = match (s.bm, s.bn) {
        (4, 16) => 100.0,
        (8, 16) => 83.0,
        _ => 116.0,
    };
    Some(Load {
        threads: groups * th,
        group: th,
        trips,
        trip: Ops {
            loads: w_loads + x_loads,
            fresh: 1.0,
            width: 16.0,
            fp8_flops: (2 * s.bm * s.bn) as f64,
            held,
            e4m3: active,
            ..Ops::default()
        },
        reads: vec![
            (4 * s.rows * s.w_a) as f64,
            (4 * s.rows * s.w_b) as f64,
            w_bytes,
            sk_bytes,
        ],
        written: (4 * s.rows * s.n) as f64 + sk_bytes,
        flight: 256.0,
        group_bytes: s.smem() as f64,
    })
}

fn gate_down_launches(k: &GateDown, step: &Step) -> Vec<Launch> {
    let s = &k.0.spec;
    let (n_tiles, m_tiles, total_z) = (s.n / s.bn, s.rows.div_ceil(s.bm), 2 * s.sk_h);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        step.out_at(1),
        step.out_at(2),
        Arg::value(&s.eps_a),
        Arg::value(&s.eps_b),
        Arg::count(s.rows),
        Arg::count(s.n),
        Arg::count(s.w_a),
        Arg::count(s.w_b),
        Arg::count(s.stride_a),
        Arg::count(s.off_a),
        Arg::count(s.stride_b),
        Arg::count(s.off_b),
        Arg::count(s.sk_h),
    ];
    let shape = Shape::grid((n_tiles * total_z, m_tiles), threads(k.0.tune));
    vec![Launch { args, shape }]
}

fn rms_warps(cfg: RowCfg, rows: usize, width: usize) -> u32 {
    if cfg.use_block(rows, width) {
        cfg.warps(width)
    } else {
        1
    }
}

fn rms_tree_changed(tree: &Tree, target: Target<'_>, rows: usize, w_a: usize, w_b: usize) -> bool {
    let def = RowCfg::default();
    let lane = RowCfg::at(&tree.knobs, "lane_norm", target);
    if rms_warps(lane, rows, w_a) != rms_warps(def, rows, w_a)
        || rms_warps(lane, rows, w_b) != rms_warps(def, rows, w_b)
    {
        return true;
    }
    if w_a == w_b {
        let pair = RowCfg::at(&tree.knobs, "pair_rms_concat", target);
        if rms_warps(pair, rows * 2, w_a) != rms_warps(def, rows * 2, w_a)
            || rms_warps(def, rows * 2, w_a) != rms_warps(def, rows, w_a)
        {
            return true;
        }
    }
    false
}

/// Drafts the fused `Gate::down` kernel with `port`'s file.
pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul)
        || node.form.name() != F32_FORM.name()
        || tree.compute_at(at) != Compute::Bf16
    {
        return None;
    }
    let &[x_raw, w] = node.args.as_slice() else {
        return None;
    };
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if tree.node(w).form.name() != "mxfp8" || tree.node(x_raw).form.name() != F32_FORM.name() {
        return None;
    }
    let concat = if !tree.root(x_raw)
        && matches!(tree.node(x_raw).term, Term::Op(Op::View(View::Reshape(_))))
    {
        tree.node(x_raw).args[0]
    } else {
        x_raw
    };
    if tree.root(concat)
        || tree.node(concat).term != Term::Op(Op::View(View::Concat))
        || tree.node(concat).form.name() != F32_FORM.name()
    {
        return None;
    }
    let &[left, right] = tree.node(concat).args.as_slice() else {
        return None;
    };
    let (&Term::Stage(Stage::Rms { eps: eps_a }), &Term::Stage(Stage::Rms { eps: eps_b })) =
        (&tree.node(left).term, &tree.node(right).term)
    else {
        return None;
    };
    let (a_in, b_in) = (tree.node(left).args[0], tree.node(right).args[0]);
    if tree.root(left)
        || tree.root(right)
        || [left, right, a_in, b_in]
            .into_iter()
            .any(|id| tree.node(id).form.name() != F32_FORM.name())
    {
        return None;
    }
    let w_a = *tree.node(a_in).shape.last()?;
    let w_b = *tree.node(b_in).shape.last()?;
    if w_a < 128
        || w_b < 128
        || !w_a.is_multiple_of(128)
        || !w_b.is_multiple_of(128)
        || w_a + w_b != k
    {
        return None;
    }
    let rows = tree.elements(a_in) / w_a;
    if rows == 0
        || rows * w_a != tree.elements(a_in)
        || rows * w_b != tree.elements(b_in)
        || tree.elements(at) != rows * n
    {
        return None;
    }
    let (a, stride_a, off_a) = peel_slice(tree, a_in, rows, w_a);
    let (b, stride_b, off_b) = peel_slice(tree, b_in, rows, w_b);
    let target = crate::plan_target(tree, rows);
    if !stride_a.is_multiple_of(4)
        || !off_a.is_multiple_of(4)
        || !stride_b.is_multiple_of(4)
        || !off_b.is_multiple_of(4)
        || rms_tree_changed(tree, target, rows, w_a, w_b)
    {
        return None;
    }
    let plan = PlanTune::at(&tree.knobs, target);
    let small_max = plan.small_max_rows();
    let large_min = plan.large_min_rows();
    let (bm, bn) = if (rows <= small_max || (rows <= 32 && (!k.is_multiple_of(256) || k < 512)))
        && n.is_multiple_of(16)
    {
        (4, 16)
    } else if rows >= large_min && k.is_multiple_of(256) && n.is_multiple_of(64) {
        (16, 64)
    } else if k.is_multiple_of(256) && n.is_multiple_of(16) {
        (8, 16)
    } else {
        return None;
    };
    let st_min = (w_a / 128).min(w_b / 128);
    let (n_tiles, m_tiles) = (n / bn, rows.div_ceil(bm));
    let base_ctas = 2 * m_tiles * n_tiles;
    let sk_h = plan.splits().map_or_else(
        || {
            plan.target_ctas()
                .div_ceil(base_ctas)
                .clamp(1, st_min.min(plan.max_sk_h()))
        },
        |v| v.clamp(1, st_min),
    );
    let total_z = 2 * sk_h;
    let tune = port.tune(&tree.knobs, &target);
    let spec = GateDownSpec {
        rows,
        n,
        w_a,
        w_b,
        stride_a,
        off_a,
        stride_b,
        off_b,
        eps_a,
        eps_b,
        bm,
        bn,
        sk_h,
    };
    let draft = Draft::new(GateDown(Ported::new(spec, port, tune)), [a, b, w], rows * n)
        .scratch(total_z * rows * (n + n_tiles))
        .counters(n_tiles * m_tiles);
    Some(Ok(vec![draft]))
}
