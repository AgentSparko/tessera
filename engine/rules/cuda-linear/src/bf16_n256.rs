//! Narrow-N 128x256x32 streaming-X BF16 prefill matmul rule.

use crate::mxfp8_prefill::{
    epi_supported, mm_prefill_launches, pick_split_k, prefill_base_load, split_red_draft,
};
use tessera_device::epilogue::EPI_SIGMOID;
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::io::{epi_accepts, mx8_code, push_epi_reads, weight_x_accepts, x_accepts};
use tessera_linear::{MatmulBase, MmDims, check_mm_base_with, match_mm_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Tree, load_key,
};

pub(crate) const SRC: &str = include_str!("bf16_n256.cu");
const SMEM_BYTES: usize = 73_728;
const SMEM_2STAGE_BF16: usize = 49_152;
const SMEM_2STAGE_MX8: usize = 53_248;
pub(crate) const MIN_ROWS: usize = 256;
pub(crate) const MIN_N: usize = 144;
pub(crate) const MAX_N_TILE: usize = 256;
pub(crate) const TARGET_GROUPS: usize = 48;

pub(crate) const MAX_M: usize = (u32::MAX as usize) - 128;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 64;

tessera_device::device_module!(
    pub(crate) bf16_n256_source,
    pub(crate) bf16_n256_source_with = Cuda(
        "bf16_n256.kernel",
        SRC,
        crate::PREFILL_UTIL
    )
);

tessera_kernel_registry::knob_table! {
    kernel "cuda_mm_bf16_n256" as Bf16N256Tune;
    evict, knob 0..=1, unset;
    min_rows = MIN_ROWS, knob 16..=4096;
    bf16_max_rows = MAX_M, knob 256..=4_294_967_167;
    bf16_max_rows = 6144, chip "sm_121";
    min_n = MIN_N, knob 16..=256;
    max_n_tile = MAX_N_TILE, knob 16..=256;
    target_groups = TARGET_GROUPS, knob 1..=1024;
    red_min_blocks, knob 1..=6, unset;
    stages = 3, knob 2..=3;
    stages = 2, chip "sm_121";
}

struct Bf16N256Site {
    mat: T,
    b: MatmulBase,
    ks: usize,
    evict: Option<u32>,
    red_blk: Option<u32>,
    stages: u32,
}

impl MmDims for Bf16N256Site {
    fn dims(&self) -> (usize, usize) {
        (self.b.m, self.b.n)
    }
}

pub(crate) fn pick_sk(m: usize, n: usize, k: usize, target_groups: usize) -> usize {
    let tg = target_groups;
    pick_split_k(m.div_ceil(128), tg, tg, k / 32, 2, 12, m, n)
}

pub(crate) fn pick_sk_for(m: usize, n: usize, k: usize, target: usize) -> usize {
    let (base, chunks) = (m.div_ceil(128), k / 32);
    if base >= target || chunks < 4 {
        return 1;
    }
    let by_buf = (24 * 1024 * 1024) / m.saturating_mul(n).saturating_mul(4).max(1);
    (target / base).clamp(1, (chunks / 2).min(12).min(by_buf).max(1))
}

pub(crate) fn check_bounds(
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    min_rows: usize,
    min_n: usize,
    max_n_tile: usize,
) -> Option<()> {
    let ok = (min_rows..=MAX_M).contains(&m)
        && (min_n..=max_n_tile.min(MAX_N_TILE)).contains(&n)
        && (32..=MAX_K).contains(&k)
        && ks > 0
        && n.is_multiple_of(16)
        && k.is_multiple_of(32);
    if !ok {
        return None;
    }
    let (grid_y, m_ks, steps_ks) = (
        m.div_ceil(128),
        m.checked_mul(ks)?,
        (k / 32).checked_mul(ks)?,
    );
    let out_elems = m.checked_mul(n)?;
    let red_blocks = (out_elems / 4).div_ceil(256);
    for v in [m, n, k, ks, grid_y, m_ks, steps_ks, red_blocks] {
        u32::try_from(v).ok()?;
    }
    m.checked_mul(k)?.checked_mul(4)?;
    n.checked_mul(k)?.checked_mul(2)?;
    out_elems.checked_mul(ks)?.checked_mul(4)?;
    Some(())
}

/// 128x256x32 streaming-X BF16 matmul (direct or split-K).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.ks > 1 { "cuda_mm_bf16_n256_sk" } else { "cuda_mm_bf16_n256" },
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = bf_accepts,
    emits = x_accepts(self.y_bf16, form),
    needs = Needs {
        fp16_tile: true,
        dynamic_shared: if self.stages == 2 {
            if self.form.name() == "mxint8" { SMEM_2STAGE_MX8 } else { SMEM_2STAGE_BF16 }
        } else {
            SMEM_BYTES
        },
        ..needs(Backend::Cuda, 0, 512)
    },
    order = Order::PerConfig,
    source = bf16_n256_source_with(
        if self.ks > 1 {
            "cuda_bf16_n256_sk"
        } else {
            match self.mode {
                0 => "cuda_bf16_n256_plain",
                EPI_SIGMOID => "cuda_bf16_n256_sig",
                _ => "cuda_bf16_n256_epi",
            }
        },
        io_defs(self.evict.map(|v| ("CBF_EVICT", v as usize)), self.x_bf16, self.y_bf16, self.o_bf16)
            .into_iter()
            .chain((self.stages != 3).then_some(("CBF_STAGES", self.stages as usize)))
            .chain(mx8_code(self.form)),
    ),
    launches = bf_launches,
    shape = Shape::grid((self.ks, self.m.div_ceil(128)), 512),
    load = bf_load,
    load_key = load_key((
        self.m,
        self.n,
        self.k,
        self.ks,
        self.mode,
        [self.x_bf16, self.y_bf16, self.o_bf16],
        self.form.name(),
        self.evict,
        self.stages,
    )),
    unproven,
)]
struct CudaBf16N256 {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
    x_bf16: bool,
    y_bf16: bool,
    o_bf16: bool,
    form: &'static dyn Stored,
    evict: Option<u32>,
    stages: u32,
}

fn bf_accepts(k: &CudaBf16N256, input: usize, form: &dyn Stored) -> bool {
    if input >= 2 {
        return epi_accepts(k.mode, input, 2, k.o_bf16, form);
    }
    weight_x_accepts(input, k.x_bf16, k.form, form)
}

fn bf_launches(k: &CudaBf16N256, step: &Step) -> Vec<Launch> {
    let shape = k.shape().expect("a grid");
    mm_prefill_launches(step, shape, k.m, k.n, k.k, k.ks, k.mode)
}

fn bf_load(k: &CudaBf16N256, _: usize) -> Option<Load> {
    let groups = k.ks * k.m.div_ceil(128);
    let (x_elem, y_elem) = (
        if k.x_bf16 { 2 } else { 4 },
        if k.ks > 1 {
            4 * k.ks
        } else if k.y_bf16 {
            2
        } else {
            4
        },
    );
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, (x_elem * k.m * k.k) as f64];
    if k.ks == 1 {
        push_epi_reads(&mut reads, k.mode, k.o_bf16, k.m, k.n);
    }
    let stats = (
        (k.k / 32) as f64 / k.ks as f64,
        (y_elem * k.m * k.n) as f64,
        104.0,
        if k.x_bf16 { 3.0 } else { 4.0 },
    );
    let mut load = prefill_base_load(groups, 512, reads, stats);
    load.trip.bf16_flops = (2 * 128 * 256 * 32 / 512) as f64;
    Some(load)
}

fn pick_site_for<const TARGET: usize>(tree: &Tree, mat: T) -> Option<Bf16N256Site> {
    let b = check_mm_base_with(tree, mat, true, false)?.ok()?;
    // MXINT8 rows start 8-byte aligned when K%256 == 0.
    let weight = b.form.name() == "bf16" || (b.form.name() == "mxint8" && b.k.is_multiple_of(256));
    if b.x_mx8 || !weight || (!b.x_bf16 && tree.compute_at(mat) != Compute::Bf16) {
        return None;
    }
    let target = Target {
        rows: b.m as u64,
        chip: &tree.chip,
    };
    let tune = Bf16N256Tune::at(&tree.knobs, target);
    if b.x_bf16 && b.n == MAX_N_TILE && b.m > tune.bf16_max_rows() {
        return None;
    }
    let base_ks = pick_sk(b.m, b.n, b.k, tune.target_groups());
    let ks = if TARGET == 0 {
        base_ks
    } else {
        let ks = pick_sk_for(b.m, b.n, b.k, TARGET);
        (ks > base_ks).then_some(ks)?
    };
    check_bounds(
        b.m,
        b.n,
        b.k,
        ks,
        tune.min_rows(),
        tune.min_n(),
        tune.max_n_tile(),
    )?;
    let evict = tune.evict().map(|v| v as u32);
    let red_blk = (ks > 1)
        .then(|| tune.red_min_blocks().map(|v| v as u32))
        .flatten();
    let stages = tune.stages() as u32;
    Some(Bf16N256Site {
        mat,
        b,
        ks,
        evict,
        red_blk,
        stages,
    })
}

fn propose_for<const TARGET: usize>(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_mm_site(tree, at, pick_site_for::<TARGET>)?;
    if !epi_supported(tree, at, site.mat, &epi) {
        return None;
    }
    let (b, sk) = (site.b, site.ks > 1);
    let mm = CudaBf16N256 {
        m: b.m,
        n: b.n,
        k: b.k,
        ks: site.ks,
        mode: if sk { 0 } else { epi.mode },
        x_bf16: b.x_bf16,
        y_bf16: !sk && epi.y_bf16,
        o_bf16: !sk && epi.o_bf16,
        form: b.form,
        evict: site.evict,
        stages: site.stages,
    };
    if sk {
        return Some(vec![
            Draft::new(mm, [Read::Node(b.x), Read::Node(b.w)], site.ks * b.m * b.n),
            split_red_draft(false, b.m, b.n, [site.ks, site.ks], &epi, 0, site.red_blk),
        ]);
    }
    let reads = [b.x, b.w].into_iter().chain(epi.other).chain(epi.bias2);
    Some(vec![Draft::new(mm, reads, b.m * b.n)])
}

fn propose_bf16_n256(t: &Tree, a: T) -> Option<Vec<Draft>> {
    propose_for::<0>(t, a)
}
fn propose_bf16_n256_w80(t: &Tree, a: T) -> Option<Vec<Draft>> {
    propose_for::<80>(t, a)
}
fn propose_bf16_n256_w128(t: &Tree, a: T) -> Option<Vec<Draft>> {
    propose_for::<128>(t, a)
}

cuda_rule!("cuda_mm_bf16_n256", propose_bf16_n256);
cuda_rule!("cuda_mm_bf16_n256_w80", propose_bf16_n256_w80);
cuda_rule!("cuda_mm_bf16_n256_w128", propose_bf16_n256_w128);
