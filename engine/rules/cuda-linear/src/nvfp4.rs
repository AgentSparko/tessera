//! Dense NVFP4 weights with a shared FP32 scale.

use crate::{flag, match_matmul};
use tessera_device::{Backend, needs};
use tessera_graph::Order;
use tessera_linear::io::{weight_x_accepts, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Step, T, Tree, load_key,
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
            warps: NV4_WARPS = 4, knob 1..=16;
            rows: NV4_ROWS = 1, knob 1..=4;
            tiles: NV4_TILES = 1, knob 1..=8;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["warps", "rows", "tiles"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        let site = match_matmul(tree, at, "nvfp4", 16)?;
        let (m, n, k) = (site.m, site.n, site.k);
        for dim in [m, n, k] {
            if dim == 0 || dim > u32::MAX as usize {
                return None;
            }
        }
        n.checked_mul(k)?.checked_add(4)?;
        m.checked_mul(k)?.checked_mul(4)?;
        m.checked_mul(n)?.checked_mul(4)?;
        let target = Target {
            rows: m as u64,
            chip: &tree.chip,
        };
        let kernel = Nv4 {
            m,
            n,
            k,
            form: site.form,
            mma: m >= Route::at(&tree.knobs, target).mma_rows()
                && (site.x_bf16 || tree.compute_at(at) == Compute::Bf16),
            flags: flag(site.x_bf16, 1) | flag(site.y_bf16, 2),
            tune: port.tune(&tree.knobs, &target),
        };
        crate::mxfp8_k32::check_grid(kernel.grid())?;
        Some(Ok(vec![Draft::new(kernel, [site.x_t, site.w_t], m * n)]))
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
    needs = Needs { bf16_tile: self.mma, ..needs(Backend::Cuda, 0, self.tune.warps() * 32) },
    accepts = weight_x_accepts(input, self.flags & 1 != 0, self.form, form),
    emits = x_accepts(self.flags & 2 != 0, form),
    source = PORT.source(self.tune, if self.mma { "tessera_nvfp4_mma" } else { "tessera_nvfp4_mm" }),
    launches = launches,
    shape = self.grid(),
    load = Some(self.traffic()),
    load_key = load_key((self.m, self.n, self.k, self.flags, self.mma, self.tune)),
)]
struct Nv4 {
    m: usize,
    n: usize,
    k: usize,
    flags: u32,
    mma: bool,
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
        Shape::grid(
            (self.n.div_ceil(warps * cols), self.m.div_ceil(rows)),
            warps * 32,
        )
    }

    fn traffic(&self) -> Load {
        let group = self.tune.warps() * 32;
        let (rows, cols) = self.tile();
        let tiles = self.m.div_ceil(rows);
        let x = if self.flags & 1 != 0 { 2 } else { 4 };
        let y = if self.flags & 2 != 0 { 2 } else { 4 };
        let tiles_m = self.tune.tiles();
        let (loads, bytes) = if self.mma {
            (3 + 4 * tiles_m, 3 + 8 * x * tiles_m)
        } else {
            (9 + 4 * rows, 9 + 16 * x * rows)
        };
        Load {
            group,
            threads: self.n.div_ceil(self.tune.warps() * cols) * tiles * group,
            trips: self.k.div_ceil(if self.mma { 16 } else { 16 * 32 }) as f64,
            trip: if self.mma {
                Ops {
                    float: 4.0,
                    int: 10.0,
                    loads: loads as f64,
                    width: bytes as f64 / loads as f64,
                    fresh: 1.0,
                    e4m3: 1.0,
                    bf16_flops: (128 * self.tune.tiles()) as f64,
                    ..Ops::default()
                }
            } else {
                Ops {
                    float: (16 + 16 * rows) as f64,
                    int: 12.0,
                    loads: loads as f64,
                    width: bytes as f64 / loads as f64,
                    fresh: 1.0,
                    e4m3: 1.0,
                    ..Ops::default()
                }
            },
            reads: vec![
                self.form.bytes(self.n * self.k) as f64,
                (x * self.m * self.k) as f64,
            ],
            written: (y * self.m * self.n) as f64,
            flight: bytes as f64,
            ..Load::default()
        }
    }
}

fn launches(k: &Nv4, step: &Step) -> Vec<Launch> {
    let mut launch = Launch::plain(step, &[k.m, k.n, k.k], k.grid());
    launch.args.push(Arg::value(&k.flags));
    vec![launch]
}
