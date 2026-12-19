//! Small-batch Metal GEMV for small-K, small-N and wide-N shapes.

mod native;

use tessera_graph::Order;
use tessera_linear::{Product, Variant};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::ir::{BinOp, Body, Expr, Stmt, Ty};
use tessera_lower::kernels::finish;
use tessera_lower::prelude::*;
use tessera_lower::{
    Backend, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Step, T, Tree, plan_target,
};

use crate::tiled_metal::matmul_node;

tessera_lower::knob_table! {
    kernel "lanes_metal";
    max_rows, knob 1..=32, dynamic;
    small_k = SMALL_K, knob 32..=1024;
    small_n = SMALL_N, knob 64..=4096;
    wide_simds = WIDE_SIMDS as usize, knob 1..=16;
    wide_single = 0, knob 0..=1;
    mrow_simds = MROW_SIMDS as usize, knob 1..=16;
    m1_cols = 0, knob 0..=4;
    native_coop_n = 1536, knob 64..=4096;
    native_coop_n = 768, chip "applegpu_g17d";
    native_coop8_n = 128, knob 64..=4096;
    native_coop8_n = 256, chip "applegpu_g17d";
    native_only = 0, knob 0..=1;
    native_only = 1, chip "applegpu_g17d";
}

/// Backends this rule skips (Metal / portable GPU only).
const LACKS: &[Backend] = Backend::Metal.others();

/// Default rows under `Compute::Bf16`. Small tiled_metal tiles take more.
const MAX_ROWS: usize = 8;

/// Default rows under `Compute::Exact`. Exact has no bf16 tile.
const EXACT_ROWS: usize = 16;

/// Elements per wide load.
const WIDE: u32 = 4;

/// Lanes per column for small-K shapes (`k <= SMALL_K`).
const SUB: u32 = 8;

/// Threadgroup size for small-K mode (4 SIMD groups = 16 columns).
const SUB_THREADS: u32 = 128;

/// Maximum `k` for sub-warp mode.
const SMALL_K: usize = 128;

/// Metal SIMD groups hold 32 threads.
const LANES: usize = tessera_lower::module::LANES;

/// Maximum `n` for cooperative TG-per-column mode.
const SMALL_N: usize = 512;

/// Columns computed per SIMD group in single-row wide-N mode.
const WIDE_COLS: u32 = 4;

/// Default SIMD groups per threadgroup in single-row wide-N mode.
const WIDE_SIMDS: u32 = 2;

/// Default SIMD groups per threadgroup in multi-row wide-N mode.
const MROW_SIMDS: u32 = 4;

/// Metal GEMV schedule for `(n, k)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    /// 8 lanes per column, 128 threads per group.
    SmallK { pair: bool },
    /// One group per column, shared warp reduction.
    SmallN { simds: u32, pair: bool },
    /// Wide-N: 1 or 4 cols/SIMD for `m==1`, else 1.
    WideN {
        simds: u32,
        pair: bool,
        single: bool,
    },
}

impl Mode {
    fn tag(self) -> u8 {
        match self {
            Self::SmallK { pair } => u8::from(pair),
            Self::SmallN { simds: 4, pair } => 2 + u8::from(pair),
            Self::SmallN { pair, .. } => 4 + u8::from(pair),
            Self::WideN {
                simds,
                pair,
                single,
            } => 6 + (simds as u8 - 1) * 4 + u8::from(pair) * 2 + u8::from(single),
        }
    }

    fn kernel_tag(self) -> usize {
        match self {
            Self::WideN { pair, single, .. } => 6 + usize::from(pair) + 2 * usize::from(single),
            other => other.tag() as usize,
        }
    }

    fn pair(self) -> bool {
        match self {
            Self::SmallK { pair } | Self::SmallN { pair, .. } | Self::WideN { pair, .. } => pair,
        }
    }

    fn threads(self, _m: usize) -> usize {
        match self {
            Self::SmallK { .. } => SUB_THREADS as usize,
            Self::SmallN { simds, .. } | Self::WideN { simds, .. } => simds as usize * LANES,
        }
    }

    fn group_bytes(self, m: usize) -> usize {
        match self {
            Self::SmallN { simds, .. } => 4 * m * simds.max(4) as usize,
            _ => 0,
        }
    }

    fn groups(self, m: usize, n: usize) -> usize {
        match self {
            Self::SmallK { .. } => n.div_ceil((SUB_THREADS / SUB) as usize),
            Self::SmallN { .. } => n,
            Self::WideN { simds, single, .. } if m > 1 || single => n.div_ceil(simds as usize),
            Self::WideN { simds, .. } => n.div_ceil((simds * WIDE_COLS) as usize),
        }
    }

    fn total_threads(self, m: usize, n: usize) -> Option<usize> {
        self.groups(m, n).checked_mul(self.threads(m))
    }

    fn k_step(self) -> usize {
        let elems = if self.pair() { 2 * WIDE } else { WIDE } as usize;
        match self {
            Self::SmallK { .. } => SUB as usize * elems,
            Self::SmallN { simds, .. } => simds as usize * LANES * elems,
            Self::WideN { .. } => LANES * elems,
        }
    }

    fn shape(self, m: usize, n: usize) -> Shape {
        Shape::grid((self.groups(m, n), 1), self.threads(m))
    }
}

/// Weight-sharing single-column GEMV across sub-warp, single-SIMD and cooperative modes.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn gemv_col(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(form)] w: Buf<Dyn>,
    #[form(out_form)] out: BufMut<Dyn>,
    n: u32,
    k: u32,
    #[build] lanes: u32,
    #[build] m: usize,
    #[build] simds: u32,
    #[build] stride: u32,
    #[build] pair: bool,
    #[build] x_form: &'static dyn Stored,
    #[build] form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let mut col = 0u32;
    let mut tid = 0u32;
    if simds == 0 {
        tid = lane() % SUB;
        col = (gid() / SUB_THREADS) * (SUB_THREADS / SUB) + (lid() / SUB);
    } else {
        if simds == 1 {
            tid = lane();
            col = gid() / lanes;
        } else {
            tid = lid();
            col = gid() / stride;
        }
    }
    if col >= n {
        return;
    }
    let at = col as u64 * k as u64;
    let mut s = local::<f32>(m);
    for r in 0..m as u32 {
        s[r as usize] = 0.0;
    }
    if pair {
        for i in (tid * (2 * WIDE)..k).by(stride * 2 * WIDE) {
            let c0 = w.load4(at + i as u64);
            let c1 = w.load4(at + (i + WIDE) as u64);
            let a0 = c0.x;
            let a1 = c0.y;
            let a2 = c0.z;
            let a3 = c0.w;
            for r in 0..m as u32 {
                let v0 = x.load4(r as u64 * k as u64 + i as u64);
                s[r as usize] += v0.x * a0;
                s[r as usize] += v0.y * a1;
                s[r as usize] += v0.z * a2;
                s[r as usize] += v0.w * a3;
            }
            let b0 = c1.x;
            let b1 = c1.y;
            let b2 = c1.z;
            let b3 = c1.w;
            for r in 0..m as u32 {
                let v1 = x.load4(r as u64 * k as u64 + (i + WIDE) as u64);
                s[r as usize] += v1.x * b0;
                s[r as usize] += v1.y * b1;
                s[r as usize] += v1.z * b2;
                s[r as usize] += v1.w * b3;
            }
        }
    } else {
        for i in (tid * WIDE..k).by(stride * WIDE) {
            let c = w.load4(at + i as u64);
            let a0 = c.x;
            let a1 = c.y;
            let a2 = c.z;
            let a3 = c.w;
            for r in 0..m as u32 {
                let v = x.load4(r as u64 * k as u64 + i as u64);
                s[r as usize] += v.x * a0;
                s[r as usize] += v.y * a1;
                s[r as usize] += v.z * a2;
                s[r as usize] += v.w * a3;
            }
        }
    }
    if simds == 0 {
        for r in 0..m as u32 {
            let mut acc = s[r as usize];
            acc += shfl_xor(acc, 4);
            acc += shfl_xor(acc, 2);
            acc += shfl_xor(acc, 1);
            s[r as usize] = acc;
        }
        if tid != 0 {
            return;
        }
    } else {
        if simds == 1 {
            for r in 0..m as u32 {
                let mut v = s[r as usize];
                v = sum32(v);
                s[r as usize] = v;
            }
            if lane() != 0 {
                return;
            }
        } else {
            let mut smem = shared::<f32>(m as u32 * simds);
            let sg = lid() / LANES as u32;
            for r in 0..m as u32 {
                let mut v = s[r as usize];
                v = sum32(v);
                if lane() == 0 {
                    smem[r * simds + sg] = v;
                }
            }
            barrier();
            if lid() != 0 {
                return;
            }
            for r in 0..m as u32 {
                let mut tot = 0.0f32;
                for j in 0..simds {
                    tot += smem[r * simds + j];
                }
                s[r as usize] = tot;
            }
        }
    }
}

/// Single-row wide-N GEMV: 4 columns per SIMD group, reusing `x`.
#[kernel]
#[allow(clippy::too_many_arguments)]
fn gemv_wide_n(
    #[form(x_form)] x: Buf<Dyn>,
    #[form(form)] w: Buf<Dyn>,
    #[form(out_form)] out: BufMut<Dyn>,
    n: u32,
    k: u32,
    #[build] lanes: u32,
    #[build] chunks: u32,
    #[build] x_form: &'static dyn Stored,
    #[build] form: &'static dyn Stored,
    #[build] out_form: &'static dyn Stored,
) {
    let simd = gid() / lanes;
    let col0 = simd * WIDE_COLS;
    if col0 >= n {
        return;
    }
    let mut ats = local::<u64>(WIDE_COLS as usize);
    let mut vals = local::<f32>(WIDE_COLS as usize);
    for c in (0..WIDE_COLS).unroll(4) {
        let mut col = col0 + c;
        if col >= n {
            col = col0;
        }
        ats[c as usize] = col as u64 * k as u64;
        vals[c as usize] = 0.0;
    }
    let step = chunks * WIDE;
    for i in (lane() * step..k).by(LANES as u32 * step).unroll(2) {
        for p in (0..chunks).unroll(2) {
            let off = (i + p * WIDE) as u64;
            let v = x.load4(off);
            let a0 = v.x;
            let a1 = v.y;
            let a2 = v.z;
            let a3 = v.w;
            for c in (0..WIDE_COLS).unroll(4) {
                let wc = w.load4(ats[c as usize] + off);
                vals[c as usize] += a0 * wc.x;
                vals[c as usize] += a1 * wc.y;
                vals[c as usize] += a2 * wc.z;
                vals[c as usize] += a3 * wc.w;
            }
        }
    }
    for c in (0..WIDE_COLS).unroll(4) {
        let mut v = vals[c as usize];
        v = sum32(v);
        vals[c as usize] = v;
    }
    if lane() != 0 {
        return;
    }
}

/// Small-batch Metal GEMV across small-K, small-N and wide-N regimes.
#[derive(Clone, Debug, Kernel)]
#[launch(
    name = self.product.form.suffixed("lanes_metal"),
    sizes = self.product.sizes(),
    work = self.product.work(),
    accepts = self.product.accepts(input, form),
    emits = self.product.emits(form),
    needs = lanes_metal_needs(self.mode, self.product.m),
    order = Order::PerConfig,
    source = self.product.source(self.tree(), "lanes_metal"),
    launches = lanes_metal_launches,
    shape = self.mode.shape(self.product.m, self.product.n),
    load = lanes_metal_load,
    load_key = self.product.key_with(self.mode.tag()),
    guess = GUESS,
)]
pub(crate) struct LanesMetal {
    pub product: Product,
    mode: Mode,
}

impl LanesMetal {
    /// The kernel with the chain's operands and its stores added.
    fn tree(&self) -> Body {
        let Product {
            m,
            x_form,
            form,
            out_form,
            ..
        } = self.product;
        let (mode, lanes) = (self.mode, LANES as u32);
        let build = || match mode {
            Mode::SmallK { pair } => gemv_col_ir(lanes, m, 0, SUB, pair, x_form, form, out_form),
            Mode::SmallN { simds, pair } => {
                gemv_col_ir(lanes, m, simds, simds * lanes, pair, x_form, form, out_form)
            }
            Mode::WideN { pair, single, .. } if m > 1 || single => {
                gemv_col_ir(lanes, m, 1, lanes, pair, x_form, form, out_form)
            }
            Mode::WideN { pair, .. } => {
                gemv_wide_n_ir(lanes, if pair { 2 } else { 1 }, x_form, form, out_form)
            }
        };
        let key: Variant = (
            "lanes_metal",
            mode.kernel_tag(),
            x_form.name(),
            form.name(),
            out_form.name(),
            0,
            m,
            LANES,
        );
        let mut body = self.product.tree(key, build);
        match mode {
            Mode::WideN { single: false, .. } if m == 1 => {
                let col = Expr::bin(BinOp::Add, Expr::var("col0"), Expr::var("c"));
                let at = Expr::cast(Ty::U64, col.clone());
                let val = Expr::index(Expr::var("vals"), Expr::var("c"));
                let then = finish(&self.product.after, val, at);
                body.stmts.push(Stmt::For {
                    var: "c".into(),
                    from: Expr::Int(0),
                    to: Expr::Int(i64::from(WIDE_COLS)),
                    step: Expr::Int(1),
                    unroll: 0,
                    body: vec![Stmt::If {
                        cond: Expr::bin(BinOp::Lt, col, Expr::var("n")),
                        then,
                        els: Vec::new(),
                    }],
                });
            }
            _ => {
                body.stmts
                    .push(self.product.rows("r", "s", Expr::var("col")));
            }
        }
        body
    }
}

fn lanes_metal_needs(mode: Mode, m: usize) -> Needs {
    Needs {
        lanes: LANES,
        group_bytes: mode.group_bytes(m),
        group_threads: mode.threads(m),
        lacks: LACKS,
        ..Needs::default()
    }
}

fn lanes_metal_load(k: &LanesMetal, _: usize) -> Option<Load> {
    let Product {
        m,
        n,
        k: depth,
        form,
        out_form,
        ..
    } = k.product;
    let group = k.mode.threads(m);
    let threads = k.mode.total_threads(m, n)?;
    let elems = if k.mode.pair() { 2 * WIDE } else { WIDE } as usize;
    let trips = depth.div_ceil(k.mode.k_step()) as f64;
    let flight = match k.mode {
        Mode::WideN { .. } => (form.bytes(elems) * WIDE_COLS as usize * 2) as f64,
        _ => (form.bytes(elems) * 4) as f64,
    };
    let mut trip = k.tree().trip();
    // Hardware bf16 loads overlap columns and rows with cached `x`.
    trip.decode = 0.0;
    if m > 1 || matches!(k.mode, Mode::WideN { .. } | Mode::SmallN { .. }) {
        let ilp = match k.mode {
            Mode::WideN { single: false, .. } if m == 1 => WIDE_COLS as f64,
            Mode::SmallN { .. } if m == 1 => 2.0,
            _ => m as f64,
        };
        trip.float /= ilp;
        trip.loads = if k.mode.pair() { 2.0 } else { 1.0 };
        trip.width = form.bytes(WIDE as usize) as f64;
        trip.fresh = 1.0;
    }
    Some(Load {
        threads,
        group,
        trips,
        trip,
        reads: k.product.read_bytes(),
        written: out_form.bytes(m * n) as f64,
        flight,
        group_bytes: k.mode.group_bytes(m) as f64,
    })
}

fn lanes_metal_launches(k: &LanesMetal, step: &Step) -> Vec<Launch> {
    let Product { m, n, k: depth, .. } = k.product;
    k.product.launch(step, &[n, depth], k.mode.shape(m, n))
}

fn pick_mode(tune: Tune<'_>, m: usize, n: usize, k: usize) -> Mode {
    let pair = k.is_multiple_of((2 * WIDE) as usize);
    if k <= tune.small_k() {
        Mode::SmallK { pair }
    } else if n <= tune.small_n() {
        let simds = if n <= 128 { 8 } else { 4 };
        Mode::SmallN { simds, pair }
    } else {
        let single = m == 1 && tune.wide_single() != 0;
        let simds = if m > 1 {
            tune.mrow_simds() as u32
        } else {
            tune.wide_simds() as u32
        };
        Mode::WideN {
            simds,
            pair,
            single,
        }
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (product, reads) = Product::find(tree, at)?;
    let tune = Tune::at(&tree.knobs, plan_target(tree, product.m));
    let mm = matmul_node(tree, at)?;
    let cap = tune.max_rows(|| match tree.compute_at(mm) {
        Compute::Exact => EXACT_ROWS,
        Compute::Bf16 => MAX_ROWS,
    });
    if product.picked.is_some()
        || product.m == 0
        || product.m > cap
        || !product.k.is_multiple_of(WIDE as usize)
    {
        return None;
    }
    let name = product.form.name();
    if name != BF16_FORM.name() && name != F32_FORM.name() {
        return None;
    }
    let mode = pick_mode(tune, product.m, product.n, product.k);
    if u32::try_from(product.n).is_err()
        || product
            .k
            .checked_add(mode.k_step() * 4)
            .is_none_or(|end| end > u32::MAX as usize)
        || mode
            .total_threads(product.m, product.n)
            .is_none_or(|t| t > u32::MAX as usize)
    {
        return None;
    }
    let lanes = LanesMetal {
        product: product.clone(),
        mode,
    };
    let mut drafts = Vec::new();
    let nat = native::native_draft(&product, &reads, tune);
    let skip_dsl = tune.native_only() != 0 && nat.is_some();
    if let Some(nat) = nat {
        drafts.push(nat.choice(0));
    }
    if !skip_dsl {
        drafts.push(Draft::new(lanes, reads, product.outputs()).choice(drafts.len()));
    }
    Some(drafts)
}

tessera_lower::rule!("lanes_metal", propose, lacks = LACKS);
