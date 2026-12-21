//! Dense NVFP4 weights with a shared FP32 scale.

use crate::{flag, match_matmul};
use tessera_device::{Backend, needs};
use tessera_graph::Order;
use tessera_linear::Projections;
use tessera_linear::io::{weight_x_accepts, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, T, Tree, load_key,
};

tessera_lower::knob_table! {
    kernel "nvfp4_route" as Route;
    mma_rows = 5, knob 1..=4294967295;
}

mod base {
    use super::*;

    tessera_lower::kernel_base! {
        kernel "nvfp4";
        abstract {}
        concrete {
            multi: NV4_MULTI = 0, knob 0..=1;
            a4: NV4_A4 = 0, knob 0..=1;
            warps: NV4_WARPS = 4, knob 1..=16;
            rows: NV4_ROWS = 1, knob 1..=4;
            tiles: NV4_TILES = 1, knob 1..=8;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["multi", "a4", "warps", "rows", "tiles"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        let site = match_matmul(tree, at, "nvfp4", 16)?;
        let (m, k) = (site.m, site.k);
        let target = Target {
            rows: m as u64,
            chip: &tree.chip,
        };
        let tune = port.tune(&tree.knobs, &target);
        let group = Projections::from_site(&site, tree, at, (tune.multi() != 0).then_some(8));
        let n = group.checked_width(m, k)?;
        let calibrated = tune.a4() != 0
            && tree.compute_at(at) == Compute::Bf16
            && k.is_multiple_of(64)
            && matches!(target.chip, "sm_120" | "sm_121" | "sm_120a" | "sm_121a");
        let scale = calibrated
            .then(|| tree.input_scale(site.w_t))
            .flatten()
            .filter(|v| v.is_finite() && *v > 0.0);
        let kernel = Nv4 {
            widths: group.widths(),
            weight_bytes: group.weight_bytes(site.form, k),
            m,
            n,
            k,
            form: site.form,
            scale,
            mma: scale.is_some()
                || m >= Route::at(&tree.knobs, target).mma_rows()
                    && (site.x_bf16 || tree.compute_at(at) == Compute::Bf16),
            flags: flag(site.x_bf16, 1) | flag(site.y_bf16, 2),
            tune,
        };
        crate::mxfp8_k32::check_grid(kernel.grid())?;
        if let Some(scale) = scale {
            let groups = m * k / 16;
            u32::try_from(groups).ok()?;
            let pack = Pack {
                groups,
                scale,
                bf: site.x_bf16,
                tune,
            };
            let words = groups / 4 * 9;
            return Some(Ok(vec![
                Draft::new(pack, [site.x_t], words),
                group.draft(kernel, Read::Draft(0), m),
            ]));
        }
        Some(Ok(vec![group.draft(kernel, Read::Node(site.x_t), m)]))
    }
}

tessera_lower::kernel_module! {
    file = "nvfp4.cu",
    base = base,
    rule = "cuda_nvfp4_mm",
    over = [
        rows = 2, rows 2..=2;
        rows = 4, rows 3..=4294967295;
        tiles = 2, rows 17..=32;
        tiles = 4, rows 33..=64;
        tiles = 8, rows 65..=4294967295;
    ],
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_mm",
    sizes = [self.m, self.n, self.k],
    work = self.m as f64 * self.n as f64 * self.k as f64,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = Needs { bf16_tile: self.mma, mxfp8_tile: self.scale.is_some(), ..needs(Backend::Cuda, 0, self.tune.warps() * 32) },
    accepts = weight_x_accepts(input.min(1), self.scale.is_none() && self.flags & 1 != 0, self.form, form),
    emits = x_accepts(self.flags & 2 != 0, form),
    emits_at = x_accepts(self.flags & 2 != 0, form),
    source = PORT.source(self.tune, if self.scale.is_some() { "tessera_nvfp4_a4" } else if self.mma { "tessera_nvfp4_mma" } else { "tessera_nvfp4_mm" }),
    launches = launches(Projections::launch(step, [self.m, self.k], self.widths, self.flags, self.tune.multi() != 0, self.grid()), self.scale),
    shape = self.grid(),
    load = Some(self.traffic()),
    load_key = load_key((self.m, self.widths, self.k, self.flags, self.mma, self.scale.is_some(), self.tune)),
)]
struct Nv4 {
    widths: [usize; 4],
    weight_bytes: usize,
    m: usize,
    n: usize,
    k: usize,
    flags: u32,
    mma: bool,
    scale: Option<f32>,
    form: &'static dyn Stored,
    tune: base::Tune,
}

impl Nv4 {
    fn tile(&self) -> (usize, usize) {
        if self.mma {
            (16 * self.tune.tiles(), 8)
        } else {
            (self.tune.rows(), 1)
        }
    }

    fn grid(&self) -> Shape {
        let (rows, cols) = self.tile();
        let warps = self.tune.warps();
        let grid = (self.n.div_ceil(warps * cols), self.m.div_ceil(rows));
        Shape::grid(grid, warps * 32)
    }

    fn traffic(&self) -> Load {
        let group = self.tune.warps() * 32;
        let (rows, cols) = self.tile();
        let tiles = self.m.div_ceil(rows);
        let x = if self.flags & 1 != 0 { 2 } else { 4 };
        let y = if self.flags & 2 != 0 { 2 } else { 4 };
        let tiles_m = self.tune.tiles();
        let mut trip = Ops {
            fresh: 1.0,
            ..Ops::default()
        };
        let (stride, loads, bytes) = if self.scale.is_some() {
            trip.int = 16.0;
            (64, 3 + 5 * tiles_m, 12 + 20 * tiles_m)
        } else if self.mma {
            trip.float = 4.0;
            trip.int = 10.0;
            trip.e4m3 = 1.0;
            (16, 3 + 4 * tiles_m, 3 + 8 * x * tiles_m)
        } else {
            trip.float = (16 + 16 * rows) as f64;
            trip.int = 12.0;
            trip.e4m3 = 1.0;
            (16 * 32, 9 + 4 * rows, 9 + 16 * x * rows)
        };
        trip.loads = loads as f64;
        trip.width = bytes as f64 / trip.loads;
        if self.mma {
            trip.bf16_flops = (128 * tiles_m) as f64;
        }
        let bytes_per_group = if self.scale.is_some() { 9 } else { 16 * x };
        let bytes_x = self.m * self.k / 16 * bytes_per_group;
        Load {
            group,
            threads: self.n.div_ceil(self.tune.warps() * cols) * tiles * group,
            trips: self.k.div_ceil(stride) as f64,
            trip,
            reads: vec![self.weight_bytes as f64, bytes_x as f64],
            written: (y * self.m * self.n) as f64,
            flight: bytes as f64,
            ..Load::default()
        }
    }
}

fn launches(mut launch: Launch, scale: Option<f32>) -> Vec<Launch> {
    if let Some(s) = scale {
        launch.args.push(Arg::value(&s));
    }
    vec![launch]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_pack",
    sizes = [self.groups],
    work = self.groups as f64 * 16.0,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, 0, self.tune.warps()*32),
    accepts = x_accepts(self.bf, form),
    emits = x_accepts(false, form),
    source = PORT.source(self.tune, "tessera_nvfp4_pack"),
    launches = launches(Launch::plain(step, &[self.groups, usize::from(self.bf)], self.grid()), Some(self.scale)),
    shape = self.grid(),
)]
struct Pack {
    groups: usize,
    scale: f32,
    bf: bool,
    tune: base::Tune,
}

impl Pack {
    fn grid(&self) -> Shape {
        let threads = self.tune.warps() * 32;
        Shape::grid((self.groups.div_ceil(threads), 1), threads)
    }
}
