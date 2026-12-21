//! Zero-smem 128B-aligned Planar-SoA MXINT8 thin-decode (M = 1..4) CUDA rules.

use crate::mxfp8_decode::{dec_mid_bf16, decode_launches};
use crate::{MatmulSite, match_matmul};
use tessera_device::epilogue::{
    self, EPI_BIAS_ADD, EPI_BIAS_SILU, EPI_GELU, EPI_GELU_TANH, EPI_ROW_SCALE_ADD, has_bias2,
};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::io::{epi_accepts, push_epi_reads, weight_x_accepts, x_accepts};
use tessera_linear::{Epi, MmDims, match_cuda_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{Draft, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Tree, load_key};
const SOA_NAME: &str = "mxint8_soa";

pub(crate) const SRC: &str = include_str!("mxint8_soa.cu");
const WIDE_WARPS: usize = 4;

pub(crate) const MAX_M: usize = 4;
pub(crate) const MAX_N: usize = (u32::MAX as usize) - 16;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 1024;

tessera_device::device_module!(
    mxint8_soa_source,
    mxint8_soa_source_with = Cuda("mxint8_soa.kernel", SRC, crate::LINEAR_UTIL)
);

tessera_kernel_registry::knob_table! {
    kernel "cuda_mxint8_soa" as SoaTune;
    max_rows = MAX_M, knob 0..=4;
    evict, knob 0..=2, unset;
    evict = 1, chip "sm_121";
    wide_warps = WIDE_WARPS, knob 1..=8;
    narrow_max_n = 512, knob 0..=u32::MAX as u64;
    narrow_max_n = u32::MAX as usize, rows 2..=4, chip "sm_121";
    narrow_min_k = 2048, knob 256..=16384;
    narrow_min_k = 2560, rows 2..=4, chip "sm_121";
    wide_min_blocks, knob 1..=10, unset;
    nar4_min_blocks, knob 1..=10, unset;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SoaKind {
    Wide,
    Nar4,
}

impl SoaKind {
    fn name(self) -> &'static str {
        ["cuda_mxint8_soa_narrow", "cuda_mxint8_soa"][usize::from(self == Self::Wide)]
    }
    fn warps(self, w: usize) -> usize {
        if self == Self::Wide { w } else { 4 }
    }
    fn smem(self, m: usize) -> usize {
        if self == Self::Wide { 0 } else { m * 16 }
    }
    fn entry(self, m: usize) -> &'static str {
        match self {
            Self::Wide => [
                "cuda_mxint8_soa_wide_m1",
                "cuda_mxint8_soa_wide_m2",
                "cuda_mxint8_soa_wide_m3",
                "cuda_mxint8_soa_wide_m4",
            ][m - 1],
            Self::Nar4 => [
                "cuda_mxint8_soa_nar4_m2",
                "cuda_mxint8_soa_nar4_m3",
                "cuda_mxint8_soa_nar4_m4",
            ][m - 2],
        }
    }
    fn groups(self, n: usize, w: usize) -> usize {
        if self == Self::Wide { n.div_ceil(w) } else { n }
    }
}

pub(crate) fn check_bounds(m: usize, n: usize, k: usize) -> Option<()> {
    let ok = (1..=MAX_M).contains(&m) && (1..=MAX_N).contains(&n) && (64..=MAX_K).contains(&k);
    (ok && k.is_multiple_of(64)).then_some(())?;
    m.checked_mul(n)?.checked_mul(k)?.checked_add(0)?;
    n.checked_mul(k)?.checked_add(128)?;
    m.checked_mul(k.max(n))?.checked_mul(4)?;
    Some(())
}

/// Zero-smem Planar-SoA MXINT8 thin-decode kernel for `M = 1..4`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.kind.name(),
    sizes = self.dims,
    work = self.dims[0] * self.dims[1] * self.dims[2],
    accepts = soa_accepts,
    emits = x_accepts(self.bf16[1], form),
    needs = needs(Backend::Cuda, self.kind.smem(self.dims[0]), self.kind.warps(self.wide_warps) * 32),
    order = Order::PerConfig,
    source = soa_source(self),
    launches = soa_launches,
    shape = Shape::grid(
        (self.kind.groups(self.dims[1], self.wide_warps), 1),
        self.kind.warps(self.wide_warps) * 32,
    ),
    load = soa_load,
    load_key = load_key((
        (self.kind, self.dims, self.mode, self.bf16, self.early),
        (self.mid_bf16, self.act_bf16, self.wide_warps, self.evict, self.min_blocks),
    )),
    unproven,
    pdl,
)]
struct CudaMxint8Soa {
    kind: SoaKind,
    dims: [usize; 3],
    mode: u32,
    bf16: [bool; 3],
    mid_bf16: bool,
    act_bf16: bool,
    form: &'static dyn Stored,
    wide_warps: usize,
    evict: Option<u32>,
    min_blocks: Option<u32>,
    early: bool,
}

fn soa_source(k: &CudaMxint8Soa) -> Source {
    let mut defs = vec![("W_I8", 1)];
    let fs = [
        (k.mode == 0, "SOA_PLAIN"),
        (k.mid_bf16, "SOA_MID_BF16"),
        (k.act_bf16, "SOA_ACT_BF16"),
        (k.early, "SOA_EARLY"),
    ];
    defs.extend(fs.into_iter().filter(|f| f.0).map(|f| (f.1, 1)));
    defs.extend(k.evict.map(|v| ("SOA_EVICT", v as usize)));
    let wide = k.kind == SoaKind::Wide;
    defs.extend((wide && k.wide_warps != WIDE_WARPS).then_some(("SOA_WIDE_WARPS", k.wide_warps)));
    let bk = ["SOA_NAR4_BLK", "SOA_WIDE_BLK"][usize::from(wide)];
    defs.extend(k.min_blocks.map(|v| (bk, v as usize)));
    let io = io_defs(defs, k.bf16[0], k.bf16[1], k.bf16[2]);
    mxint8_soa_source_with(k.kind.entry(k.dims[0]), io)
}

fn soa_accepts(k: &CudaMxint8Soa, input: usize, form: &dyn Stored) -> bool {
    if input >= 2 {
        epi_accepts(k.mode, input, 2, k.bf16[2], form)
    } else {
        weight_x_accepts(input, k.bf16[0], k.form, form)
    }
}

fn soa_launches(k: &CudaMxint8Soa, step: &Step) -> Vec<Launch> {
    decode_launches(k.mode, k.dims, k.shape(), step)
}

fn soa_load(k: &CudaMxint8Soa, _: usize) -> Option<Load> {
    const HELD: [[f64; 8]; 2] = [
        [40.0, 46.0, 46.0, 48.0, 48.0, 64.0, 48.0, 64.0],
        [48.0, 48.0, 48.0, 47.0, 48.0, 48.0, 48.0, 48.0],
    ];
    let (w, [m, n, kk], [x_bf16, y_bf16, o_bf16]) = (k.wide_warps, k.dims, k.bf16);
    let (groups, group) = (k.kind.groups(n, w), k.kind.warps(w) * 32);
    let (x_e, y_e) = (if x_bf16 { 2 } else { 4 }, if y_bf16 { 2 } else { 4 });
    let mut reads = vec![k.form.bytes(n * kk) as f64, (x_e * m * kk) as f64];
    push_epi_reads(&mut reads, k.mode, o_bf16, m, n);
    let (ki, step_k) = [(1, 2048.0), (0, 512.0)][usize::from(k.kind == SoaKind::Wide)];
    let held = HELD[ki][(m - 1).min(3) * 2 + usize::from(!x_bf16)];
    let trip = Ops {
        float: (20 * m) as f64,
        int: 12.0,
        loads: 1.03125 + 0.03125 * m as f64,
        width: 16.0,
        fresh: 1.0,
        shared: 0.0,
        held,
        ..Ops::default()
    };
    Some(Load {
        threads: groups * group,
        group,
        trips: ((kk as f64) / step_k).max(0.125),
        trip,
        reads,
        written: (y_e * m * n) as f64,
        flight: 256.0,
        group_bytes: k.kind.smem(m) as f64,
    })
}

struct SoaSite(MatmulSite);

impl MmDims for SoaSite {
    fn dims(&self) -> (usize, usize) {
        (self.0.m, self.0.n)
    }
}

fn pick_soa_site(tree: &Tree, mat: T) -> Option<SoaSite> {
    let s = match_matmul(tree, mat, SOA_NAME, 64)?;
    check_bounds(s.m, s.n, s.k)?;
    Some(SoaSite(s))
}

fn draft_soa(
    tree: &Tree,
    at: T,
    site: SoaSite,
    epi: Epi,
    kind: SoaKind,
    tune: SoaTune<'_>,
) -> Option<Vec<Draft>> {
    let (base, c) = (site.0, epilogue::code(epi.mode));
    let bad = matches!(
        c,
        EPI_BIAS_ADD | EPI_BIAS_SILU | EPI_GELU | EPI_GELU_TANH | EPI_ROW_SCALE_ADD
    );
    (!(epi.y_mx8 || epi.o_mx8 || has_bias2(epi.mode) || bad)).then_some(())?;
    let (mid_bf16, act_bf16) = match epi.mode {
        0 => (false, false),
        _ => dec_mid_bf16(tree, at, [Some(base.x_t), Some(base.w_t), epi.other], c)?,
    };
    let wide_warps = [WIDE_WARPS, tune.wide_warps()][usize::from(kind == SoaKind::Wide)];
    (kind.groups(base.n, wide_warps) <= i32::MAX as usize).then_some(())?;
    let mb = [tune.nar4_min_blocks(), tune.wide_min_blocks()][usize::from(kind == SoaKind::Wide)];
    let kernel = CudaMxint8Soa {
        kind,
        dims: [base.m, base.n, base.k],
        mode: epi.mode,
        bf16: [base.x_bf16, epi.y_bf16, epi.o_bf16],
        mid_bf16,
        act_bf16,
        form: base.form,
        wide_warps,
        evict: tune.evict().map(|v| v as u32),
        min_blocks: mb.map(|v| v as u32),
        early: tree.weighed(base.w_t),
    };
    let reads = [base.x_t, base.w_t].into_iter().chain(epi.other);
    Some(vec![Draft::new(kernel, reads, base.m * base.n)])
}

fn propose_soa<const NARROW: bool>(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_site(tree, at, pick_soa_site)?;
    let (m, n, k) = (site.0.m, site.0.n, site.0.k);
    let t = Target {
        rows: m as u64,
        chip: &tree.chip,
    };
    let tune = SoaTune::at(&tree.knobs, t);
    (m <= tune.max_rows()).then_some(())?;
    let is_narrow = m >= 2 && k >= tune.narrow_min_k() && n <= tune.narrow_max_n();
    let kind =
        (NARROW == is_narrow).then_some(if NARROW { SoaKind::Nar4 } else { SoaKind::Wide })?;
    draft_soa(tree, at, site, epi, kind, tune)
}

cuda_rule!("cuda_mxint8_soa", propose_soa::<false>);
cuda_rule!("cuda_mxint8_soa_narrow", propose_soa::<true>);
