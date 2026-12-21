//! Tensor Core FP16 MMA kernel for `fp8_g128` matmul.

use tessera_device::match_matmul;
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_linear::io::{weight_x_accepts, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree, load_key,
};

const SRC: &str = include_str!("mma.cu");
const BLOCK_THREADS: usize = 256;
const TILE_COLS_16: usize = 16;
const TILE_COLS_64: usize = 64;
const WIDE_TILE_ROWS: usize = 32;
const MAX_GRID_X: usize = 2_147_483_647;

tessera_lower::knob_table! {
    kernel "cuda_fp8_g128_mma" as Tune;
    min_rows = 5, knob 1..=16;
    min_rows = 3, chip "sm_121";
    min_rows = 3, chip "sm_120";
    wide_min_rows = 17, knob 1..=17; // 17 = off
    wide_min_rows = 3, chip "sm_120";
    wide_min_ctas = 128, knob 0..=4096;
    mma8_blk = 2, knob 1..=3;
    mma16_blk = 2, knob 1..=3;
    mma32_blk = 2, knob 1..=2;
    mma32_b1_max_ctas = 0, knob 0..=64;
    mma32_b1_max_ctas = 32, chip "sm_121";
}

tessera_device::device_module!(
    cuda_text,
    cuda_source = Cuda("fp8_g128_mma.kernel", SRC, &[])
);

/// Eight-warp `m16n8k16` Tensor Core kernel for `fp8_g128`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_fp8_g128_mma",
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.12,
    order = Order::PerConfig,
    needs = Needs {
        bf16_tile: true,
        ..needs(Backend::Cuda, self.smem_bytes(), BLOCK_THREADS)
    },
    accepts = weight_x_accepts(input, self.x_bf16, self.form, form),
    emits = x_accepts(self.y_bf16, form),
    source = self.source(),
    launches = Fp8G128Mma::build_launches,
    shape = self.grid(),
    load = Fp8G128Mma::cost_load,
    load_key = load_key((self.m, self.n, self.k, self.x_bf16, self.y_bf16, self.blk, self.wide)),
)]
struct Fp8G128Mma {
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    blk: usize,
    wide: bool,
    form: &'static dyn Stored,
}

impl Fp8G128Mma {
    fn tile_cols(&self) -> usize {
        if self.wide {
            TILE_COLS_64
        } else {
            TILE_COLS_16
        }
    }

    fn m_tiles(&self) -> usize {
        if self.m <= 16 {
            1
        } else {
            self.m.div_ceil(WIDE_TILE_ROWS)
        }
    }

    fn smem_bytes(&self) -> usize {
        if self.wide {
            (64 * 132 + 4 * 512 + 32) * 4
        } else {
            2 * 16 * 264 * 4
        }
    }

    fn grid(&self) -> Shape {
        Shape::Grid {
            across: self.n.div_ceil(self.tile_cols()) * self.m_tiles(),
            down: 1,
            threads: BLOCK_THREADS,
        }
    }

    fn source(&self) -> Source {
        let (entry, mac) = match (self.m, self.wide) {
            (0..=8, false) => ("tessera_fp8_g128_mma8", "FG128_MMA8_BLK"),
            (0..=8, true) => ("tessera_fp8_g128_wide8", "FG128_MMA32_BLK"),
            (9..=16, false) => ("tessera_fp8_g128_mma16", "FG128_MMA16_BLK"),
            (9..=16, true) => ("tessera_fp8_g128_wide16", "FG128_MMA32_BLK"),
            _ => ("tessera_fp8_g128_mma32", "FG128_MMA32_BLK"),
        };
        cuda_source(entry, [(mac, self.blk)])
    }

    fn build_launches(&self, step: &Step) -> Vec<Launch> {
        let flags = u32::from(self.x_bf16) | (u32::from(self.y_bf16) << 1);
        let mut call = Launch::plain(step, &[self.m, self.n, self.k], self.grid());
        call.args.push(Arg::value(&flags));
        vec![call]
    }

    fn cost_load(&self, _: usize) -> Option<Load> {
        let elem = |bf16| if bf16 { 2 } else { 4 };
        let ctas = self.n.div_ceil(self.tile_cols()) * self.m_tiles();
        let w_bytes = self.form.bytes(self.n * self.k) as f64;
        let x_bytes = (self.m * self.k * elem(self.x_bf16)) as f64;
        let y_bytes = (self.m * self.n * elem(self.y_bf16)) as f64;
        let (mt, trips, flops_per_mt, int_ops, held) = match (self.m, self.wide) {
            (0..=8, false) => (1, self.k.div_ceil(1024), 2048, 24.0, 96.0),
            (0..=8, true) => (1, self.k / 512, 2048, 20.0, 112.0),
            (9..=16, false) => (2, self.k.div_ceil(1024), 2048, 24.0, 118.0),
            (9..=16, true) => (2, self.k / 512, 2048, 20.0, 118.0),
            _ => (
                self.m.min(WIDE_TILE_ROWS).div_ceil(8),
                self.k / 512,
                4096,
                20.0,
                125.0,
            ),
        };
        Some(Load {
            threads: ctas * BLOCK_THREADS,
            group: BLOCK_THREADS,
            trips: trips as f64,
            trip: Ops {
                float: (mt * 8) as f64,
                int: int_ops,
                loads: 1.0,
                width: 16.0,
                fresh: 1.0,
                bf16_flops: (mt * flops_per_mt) as f64,
                held,
                ..Ops::default()
            },
            reads: vec![w_bytes, x_bytes],
            written: y_bytes,
            flight: 512.0,
            group_bytes: self.smem_bytes() as f64,
        })
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = match_matmul(tree, at, "fp8_g128", 512)?;
    let tune = Tune::at(
        &tree.knobs,
        Target {
            rows: site.m as u64,
            chip: &tree.chip,
        },
    );
    if site.m < tune.min_rows() {
        return None;
    }
    let wide = site.m > 16
        || (site.m >= tune.wide_min_rows() && site.n.div_ceil(TILE_COLS_64) >= tune.wide_min_ctas());
    let tile_cols = if wide { TILE_COLS_64 } else { TILE_COLS_16 };
    let m_tiles = if site.m <= 16 {
        1
    } else {
        site.m.div_ceil(WIDE_TILE_ROWS)
    };
    let ctas = site.n.div_ceil(tile_cols).checked_mul(m_tiles)?;
    if ctas > MAX_GRID_X {
        return None;
    }
    let blk = match (site.m, wide) {
        (0..=8, false) => tune.mma8_blk(),
        (9..=16, false) => tune.mma16_blk(),
        (0..=16, true) => tune.mma32_blk(),
        _ if ctas <= tune.mma32_b1_max_ctas() => 1,
        _ => tune.mma32_blk(),
    };
    u32::try_from(site.m).ok()?;
    u32::try_from(site.n).ok()?;
    u32::try_from(site.k).ok()?;
    site.m.checked_mul(site.k)?.checked_mul(4)?;
    site.m.checked_mul(site.n)?.checked_mul(4)?;
    site.n.checked_mul((site.k / 128).checked_mul(132)?)?;
    Some(vec![Draft::new(
        Fp8G128Mma {
            m: site.m,
            n: site.n,
            k: site.k,
            x_bf16: site.x_bf16,
            y_bf16: site.y_bf16,
            blk,
            wide,
            form: site.form,
        },
        [site.x_t, site.w_t],
        site.m * site.n,
    )])
}

cuda_rule!("cuda_fp8_g128_mma", propose);
