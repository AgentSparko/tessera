//! Exact BF16 head argmax over an INT4 screen, on CUDA.

use tessera_graph::{Act, Op, Order, Role, Stage as GraphStage};
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Step, T, Term, Tree, load_key, sites,
};
use tessera_mem::screen::{RECORD, RECORD_BYTES, SCREEN, dot_slack, err_step};

const LANES: usize = 32;
/// Plain BF16 heads this narrow may sum across warps.
const NARROW: usize = 1024;
/// Elements one warp pass covers, eight per lane.
const PASS: usize = 8 * LANES;

mod base {
    use tessera_lower::{Draft, T, Tree};

    tessera_lower::kernel_base! {
        kernel "dualhead";
        abstract {}
        concrete {
            warps: DH_WARPS = 8, knob 1..=32;
            rows: DH_ROWS = 8, knob 1..=32;
            tile: DH_TILE = 256, knob 32..=65536;
            unroll: DH_UNROLL = 4, knob 1..=32;
            vrows: DH_VROWS = 4, knob 1..=32;
            fin_warps: DH_FIN_WARPS = 8, knob 1..=32;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["warps", "rows", "tile", "unroll", "vrows", "fin_warps"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        super::propose(tree, at, port)
    }
}

tessera_lower::knob_table! {
    kernel "dualhead" as Share;
    // Expected candidate share per input row, per mille.
    cand = 2, knob 0..=1000;
    // Minimum BF16 rows for tensor-core screening (33 disables).
    mma_rows = 8, knob 1..=33;
}

tessera_lower::kernel_module! {
    file = "dualhead.cu",
    base = base,
    rule = "cuda_screened_head",
    over = [
        rows = 4, rows 3..=4, chip "sm_121";
        warps = 16, rows 3..=7, chip "sm_121";
        vrows = 2, rows 3..=7, chip "sm_121";
    ],
}

/// The screen's kernel: plans holding it pick through the screen.
pub const SCREEN_KERNEL: &str = "cuda_dh_screen";
/// Split `(a, b)` screen kernel for exact device sampling.
pub const SCREEN_AB_KERNEL: &str = "cuda_dh_screen_ab";

/// One stage of the screened head.
#[derive(Clone, Copy, Debug, Hash, PartialEq)]
enum Stage {
    /// Best INT4 pairs when set, else only INT4 logits.
    Screen(bool),
    /// Split INT4 logits and bounds, keeping BF16 rows bound.
    ScreenAb,
    /// Exact BF16 floor from each row's best INT4 pick.
    Seed,
    /// Folds tile pairs: (from screen pairs, to values).
    Fold(bool, bool),
    Rescore,
}

/// Monotone post-matmul scaling and optional clamped `Tanh` softcap.
#[derive(Clone, Copy, Debug, Hash, PartialEq)]
struct Post {
    s0: u32,
    s1: u32,
    tanh: bool,
    s2: u32,
}

impl Post {
    fn none() -> Self {
        let one = 1.0f32.to_bits();
        Self {
            s0: one,
            s1: one,
            tanh: false,
            s2: one,
        }
    }

    fn args(self) -> [Arg; 4] {
        [
            Arg::value(&f32::from_bits(self.s0)),
            Arg::value(&f32::from_bits(self.s1)),
            Arg::count(usize::from(self.tanh)),
            Arg::value(&f32::from_bits(self.s2)),
        ]
    }
}

/// A stage at the sizes every stage shares.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Kernel)]
#[launch(
    name = self.name(),
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k,
    order = Order::PerConfig,
    accepts = self.accepts(input, form),
    emits = form.name() == if matches!(self.stage, Stage::Screen(false) | Stage::ScreenAb) {
        "f32"
    } else {
        "u32"
    },
    needs = self.needs(),
    source = PORT.source(self.tune, self.entry()),
    launches = head_launches,
    load = Some(self.load()),
    load_key = load_key(self),
    unproven,
)]
struct Head {
    stage: Stage,
    rows: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    mma: bool,
    exact: bool,
    post: Post,
    /// Expected candidate share per row, per mille.
    share: usize,
    tune: base::Tune,
}

impl Head {
    fn at(self, stage: Stage) -> Self {
        Self { stage, ..self }
    }

    fn tiles(&self) -> usize {
        self.n.div_ceil(self.tune.tile())
    }

    fn threads(&self) -> usize {
        match self.stage {
            Stage::Seed | Stage::Fold(..) => self.tune.fin_warps() * LANES,
            _ => self.tune.warps() * LANES,
        }
    }

    fn name(&self) -> &'static str {
        match self.stage {
            Stage::Screen(_) => SCREEN_KERNEL,
            Stage::ScreenAb => SCREEN_AB_KERNEL,
            Stage::Seed => "cuda_dh_seed",
            Stage::Fold(..) => "cuda_dh_fold",
            Stage::Rescore => "cuda_dh_rescore",
        }
    }

    fn use_mma(&self) -> bool {
        self.mma && matches!(self.stage, Stage::Screen(_) | Stage::ScreenAb)
    }

    fn entry(&self) -> &'static str {
        if self.use_mma() {
            match (self.stage, self.rows) {
                (Stage::Screen(_), ..=16) => "dh_screen_mma",
                (Stage::Screen(_), _) => "dh_screen_mma2",
                (Stage::ScreenAb, ..=16) => "dh_screen_ab_mma",
                (Stage::ScreenAb, _) => "dh_screen_ab_mma2",
                _ => unreachable!(),
            }
        } else {
            &self.name()["cuda_".len()..]
        }
    }

    fn accepts(&self, input: usize, form: &dyn Stored) -> bool {
        match (self.stage, input) {
            (Stage::Fold(..), 0) | (Stage::Seed, 2) | (Stage::Rescore, 2 | 3) => {
                form.name() == "u32"
            }
            (Stage::Fold(..), _) => false,
            (_, 0) => form_bf16(form) == Some(self.x_bf16),
            (Stage::Screen(_) | Stage::ScreenAb, 1) => form.name() == SCREEN,
            (Stage::ScreenAb, 2) | (Stage::Seed | Stage::Rescore, 1) => {
                form.name() == BF16_FORM.name()
            }
            _ => false,
        }
    }

    fn needs(&self) -> Needs {
        let norms = match self.stage {
            Stage::Screen(_) | Stage::ScreenAb => self.rows * self.k / 32 * 2,
            _ => 0,
        };
        let static_smem = if self.use_mma() {
            let max_r = if self.rows <= 16 { 16 } else { 32 };
            self.tune.warps() * (8 * 33 + 8 * 7 + max_r * 2) * 4 + max_r * 4
        } else {
            0
        };
        Needs {
            dynamic_shared: norms,
            bf16_tile: self.use_mma(),
            ..PORT.module.needs(static_smem, self.threads())
        }
    }

    /// Row groups' rescore work and BF16 passes, as expected values.
    fn rescored(&self) -> (f64, f64) {
        let (group, keep) = (self.tune.rows(), 1.0 - self.share as f64 / 1000.0);
        let groups = [(self.rows / group, group), (1, self.rows % group)];
        let hit = |(count, rows): (usize, usize)| {
            let any = 1.0 - keep.powi(rows as i32);
            (count as f64 * any * rows as f64, count as f64 * any)
        };
        let [a, b] = groups.map(hit);
        (a.0 + b.0, a.1 + b.1)
    }

    /// Bytes and ops per stage, fitted to GB10 launch times.
    fn load(&self) -> Load {
        let (rows, n, k) = (self.rows as f64, self.n as f64, self.k as f64);
        let x = rows * k * if self.x_bf16 { 2.0 } else { 4.0 };
        // A lane's eight inputs: one 16-byte load, two in f32.
        let x_loads = if self.x_bf16 { 1.0 } else { 2.0 };
        let (tiles, vrows) = (self.tiles(), self.tune.vrows() as f64);
        let warp_rows = (self.tune.tile() / self.tune.warps()) as f64;
        let (bounds, pairs) = (4.0 * rows * n, 8.0 * rows * tiles as f64);
        let (chunks, (work, passes)) = ((self.k / PASS) as f64, self.rescored());
        let records = n * k * RECORD_BYTES as f64 / RECORD as f64;
        let (group, unroll) = (self.tune.rows() as f64, self.tune.unroll() as f64);
        // Each row group rereads the records, and shares their loads.
        let (sweeps, shared) = ((rows / group).ceil(), rows.min(group));
        let screen_load = |written| {
            if self.use_mma() {
                let groups_k = (self.k / 32) as f64;
                let nv_tiles = (self.tune.tile() / self.tune.warps() / 8).max(1) as f64;
                let m_blocks = self.rows.div_ceil(16) as f64;
                (
                    tiles,
                    vec![x, records],
                    written,
                    nv_tiles * groups_k * m_blocks,
                    Ops {
                        bf16_flops: 256.0,
                        float: 8.0,
                        decode: 8.0,
                        loads: 2.0,
                        held: 64.0,
                        ..Ops::default()
                    },
                )
            } else {
                (
                    tiles,
                    vec![x, records * sweeps],
                    written,
                    warp_rows / vrows * chunks * rows,
                    Ops {
                        float: 10.0 * vrows,
                        loads: x_loads + vrows / shared,
                        held: 2.0 * vrows * group + 3.0 * vrows * unroll + 96.0,
                        ..Ops::default()
                    },
                )
            }
        };
        let (groups, reads, written, trips, trip) = match self.stage {
            Stage::Screen(floors) => screen_load(bounds + if floors { pairs } else { 0.0 }),
            Stage::ScreenAb => screen_load(2.0 * bounds + pairs),
            Stage::Seed => (
                self.rows,
                vec![x, 2.0 * rows * k, pairs],
                4.0 * rows,
                chunks,
                Ops::default(),
            ),
            Stage::Fold(..) => (self.rows, vec![pairs], 4.0 * rows, 1.0, Ops::default()),
            Stage::Rescore => (
                tiles,
                vec![x, bounds, 2.0 * n * k * passes],
                pairs,
                warp_rows * chunks * work,
                Ops {
                    float: 8.0,
                    loads: x_loads / 2.0 + 1.0 / shared,
                    held: group + 4.0 * unroll + 56.0,
                    ..Ops::default()
                },
            ),
        };
        Load {
            threads: groups * self.threads(),
            group: self.threads(),
            trips: trips.max(1.0),
            trip: Ops {
                width: 16.0,
                fresh: 1.0,
                ..trip
            },
            reads,
            written,
            flight: 16.0 * unroll,
            ..Load::default()
        }
    }
}

fn head_launches(h: &Head, s: &Step) -> Vec<Launch> {
    let counts = |v: &[usize]| v.iter().map(|&c| Arg::count(c)).collect::<Vec<_>>();
    let sizes = counts(&[h.rows, h.n, h.k, usize::from(h.x_bf16)]);
    let (args, grid) = match h.stage {
        Stage::Screen(pairs) => {
            let on = f32::from(u8::from(h.exact));
            let mut a = vec![s.read(0), s.read(1), s.out()];
            a.extend(sizes);
            a.extend([
                Arg::value(&(on * err_step())),
                Arg::value(&(on * dot_slack(h.k))),
            ]);
            a.push(Arg::count(usize::from(pairs)));
            a.extend(h.post.args());
            (a, (h.tiles(), 1))
        }
        Stage::ScreenAb => {
            let mut a = vec![s.read(0), s.read(1), s.read(2), s.out()];
            a.extend(sizes);
            a.extend([Arg::value(&err_step()), Arg::value(&dot_slack(h.k))]);
            a.push(Arg::count(1));
            (a, (h.tiles(), 1))
        }
        Stage::Seed => {
            let skip = h.rows * h.n;
            let mut a = vec![s.read(0), s.read(1), s.read(2), s.out()];
            a.extend(sizes);
            a.extend(counts(&[h.tiles(), skip]));
            a.extend(h.post.args());
            (a, (h.rows, 1))
        }
        Stage::Fold(floors, values) => {
            let skip = usize::from(floors) * h.rows * h.n;
            let mut a = vec![s.read(0), s.out()];
            a.extend(counts(&[h.rows, h.n, h.tiles(), skip, usize::from(values)]));
            (a, (h.rows, 1))
        }
        Stage::Rescore => {
            let mut a = vec![s.read(0), s.read(1), s.read(2), s.read(3), s.out()];
            a.extend(sizes);
            a.extend(h.post.args());
            (a, (h.tiles(), 1))
        }
    };
    let shape = Shape::grid(grid, h.threads());
    vec![Launch { args, shape }]
}

/// Matmul `mat` over screened BF16 rows: input, rows, records, sizes.
fn screened(tree: &Tree, mat: T, port: &'static base::Port) -> Option<([T; 3], Head)> {
    let (x, w) = (tree.node(mat).args[0], tree.node(mat).args[1]);
    let records = tree.screen(w)?;
    let x_bf16 = form_bf16(tree.node(x).form)?;
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let rows = tree.elements(x) / k.max(1);
    let fits = |v: usize| u32::try_from(v).is_ok();
    if k == 0 || !k.is_multiple_of(PASS) || rows == 0 || !fits(n * rows) || !fits(rows * k) {
        return None;
    }
    let tune = port.tune(&tree.knobs, &target(tree, rows));
    let knobs = Share::of(&tree.knobs);
    let share = knobs.cand();
    let mma = x_bf16
        && rows >= knobs.mma_rows()
        && tune.warps() <= 16
        && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 80);
    // MTP drafts read tapped rows and skip the exact rescore.
    let exact = !matches!(tree.g.nodes[tree.node(x).from.0 as usize].op, Op::Input { entry, port }
        if tree.g.entries[entry as usize].inputs[port as usize].role == Role::Taps);
    let stage = Stage::Screen(true);
    let head = Head {
        stage,
        rows,
        n,
        k,
        x_bf16,
        mma,
        exact,
        post: Post::none(),
        share,
        tune,
    };
    Some(([x, w, records], head))
}

/// Positive finite `Scale` stage at `t`, when unshared and f32.
fn scale_of(tree: &Tree, t: T) -> Option<(T, f32)> {
    if tree.root(t) || tree.node(t).form.name() != "f32" {
        return None;
    }
    match tree.node(t).term {
        Term::Stage(GraphStage::Scale(s)) if s > 0.0 && s.is_finite() => {
            Some((tree.node(t).args[0], s))
        }
        _ => None,
    }
}

/// Peels pre-scales, optional `Tanh`, and optional post-scale.
fn peel_post(tree: &Tree, cur: T) -> (T, Post) {
    let one = 1.0f32.to_bits();
    let is_tanh = |t: T| {
        !tree.root(t)
            && tree.node(t).form.name() == "f32"
            && tree.node(t).term == Term::Stage(GraphStage::Act(Act::Tanh))
    };
    let pre_scales = |t: T| match scale_of(tree, t) {
        Some((p1, b)) => match scale_of(tree, p1) {
            Some((p0, a)) => (p0, a.to_bits(), b.to_bits()),
            None => (p1, b.to_bits(), one),
        },
        None => (t, one, one),
    };
    if let Some((prev, s2)) = scale_of(tree, cur) {
        if is_tanh(prev) {
            let (mat, s0, s1) = pre_scales(tree.node(prev).args[0]);
            return (
                mat,
                Post {
                    s0,
                    s1,
                    tanh: true,
                    s2: s2.to_bits(),
                },
            );
        }
        let (mat, s0, s1) = match scale_of(tree, prev) {
            Some((p0, a)) => (p0, a.to_bits(), s2.to_bits()),
            None => (prev, s2.to_bits(), one),
        };
        return (
            mat,
            Post {
                s0,
                s1,
                tanh: false,
                s2: one,
            },
        );
    }
    if is_tanh(cur) {
        let (mat, s0, s1) = pre_scales(tree.node(cur).args[0]);
        return (
            mat,
            Post {
                s0,
                s1,
                tanh: true,
                s2: one,
            },
        );
    }
    (cur, Post::none())
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    if tree.node(at).term == Term::Op(Op::Matmul) {
        let ([x, w, records], h) = screened(tree, at, port)?;
        if tree.node(at).form.name() != "f32" || h.rows > LANES || h.n <= NARROW {
            return None;
        }
        if !h.exact {
            // Draft logits come from the INT4 records.
            let h = h.at(Stage::Screen(false));
            return Some(Ok(vec![Draft::new(h, [x, records], h.rows * h.n)]));
        }
        if tree.screen_node() == Some(at) {
            let len = h.rows * (2 * h.n + 2 * h.tiles() + h.k);
            let h = h.at(Stage::ScreenAb);
            return Some(Ok(vec![Draft::new(h, [x, records, w], len)]));
        }
        return None;
    }
    let sites::Top {
        x,
        rows,
        width,
        k: top_k,
        first,
        whole,
    } = tree.site(at)?;
    let (mat, post) = peel_post(tree, x);
    // BF16 logits would round ties that the f32 rescore separates.
    let f32 = tree.node(mat).form.name() == "f32";
    if top_k != 1 || tree.root(mat) || tree.node(mat).term != Term::Op(Op::Matmul) || !f32 {
        return None;
    }
    let ([x, w, records], mut h) = screened(tree, mat, port)?;
    h.post = post;
    if h.rows != rows || h.n != width || first != 0 || whole != width || rows > LANES {
        return Some(Err(format!(
            "{rows} rows of {width} need a whole head, {LANES} rows at most"
        )));
    }
    // The rescore sums in the wide GEMV order.
    if h.n <= NARROW {
        return Some(Err(format!("a head of {width} may decode narrow")));
    }
    let tiles = h.tiles();
    let screen = Draft::new(h, [x, records], rows * (h.n + 2 * tiles));
    let guess = Draft::new(h.at(Stage::Fold(true, false)), [Read::Draft(0)], rows);
    if !h.exact {
        return Some(Ok(vec![screen, guess]));
    }
    let seed = [Read::Node(x), Read::Node(w), Read::Draft(0)];
    let reads = [Read::Node(x), Read::Node(w), Read::Draft(0), Read::Draft(1)];
    Some(Ok(vec![
        screen,
        Draft::new(h.at(Stage::Seed), seed, rows),
        Draft::new(h.at(Stage::Rescore), reads, 2 * rows * tiles),
        Draft::new(h.at(Stage::Fold(false, false)), [Read::Draft(2)], rows),
    ]))
}

/// Whether a plain float form is BF16.
fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

/// The plan target for `rows` on the tree's chip.
fn target<'a>(tree: &'a Tree<'_>, rows: usize) -> Target<'a> {
    Target {
        rows: rows as u64,
        chip: &tree.chip,
    }
}
