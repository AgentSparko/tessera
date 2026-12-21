//! Blackwell native block-scaled MXFP8 prep and matmul kernels.

use super::tune::{Mxfp8SkTune, Mxfp8Tune, fit_splits, sk_knobs};
use super::*;

tessera_lower::knob_table! {
    kernel "fast_mm_mxfp8_mx8" as Mx8Tune;
    min_rows = 64, knob 16..=512;
    min_groups = 40, knob 1..=2048;
    min_groups = 25, chip "sm_121";
    target_groups = 64, knob 1..=2048;
    target_groups = 32, chip "sm_121";
    max_sk_n = 0, knob 0..=65536;
    max_sk_n = 1024, chip "sm_121";
    wide_min_groups = 96, knob 1..=2048;
    wide_min_groups = 1, chip "sm_121";
    prep_min_blocks, knob 1..=16, unset;
    min_blocks, knob 1..=16, unset;
    r64_min_blocks, knob 1..=16, unset;
    r64_s512_odd = 0, knob 0..=1;
    r64_s512_odd = 1, chip "sm_121";
    r64_smem_epi = 0, knob 0..=1;
    r64_smem_epi = 1, chip "sm_121";
    evict, knob 0..=1, unset;
}

sk_knobs!("fast_mm_mxfp8_mx8_sk" as Mx8SkTune);

const MX8_SMEM: usize = 2 * (128 * 36 + 128 * 32 + 128) * 4;
const MX8_SMEM_IX: usize = 2 * (128 * 36 + 128 * 36) * 4;
pub(super) const MX8_R64_SMEM: usize = (64 * 132 + 2 * 64 * 32 + 2 * 64) * 4;
pub(super) const MX8_R64_K256_SMEM: usize = (2 * 64 * 36 + 2 * 64 * 32 + 2 * 64) * 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum MxIo {
    F32,
    Bf16,
    Mxfp8,
}

impl MxIo {
    pub(super) fn from_flags(bf16: bool, mx8: bool) -> Self {
        if mx8 {
            Self::Mxfp8
        } else if bf16 {
            Self::Bf16
        } else {
            Self::F32
        }
    }

    pub(super) fn matches(self, form: &dyn Stored) -> bool {
        match self {
            Self::F32 => form.name() == "f32",
            Self::Bf16 => form.name() == "bf16",
            Self::Mxfp8 => form.name() == "mxfp8",
        }
    }

    pub(super) fn elem_bytes(self) -> f64 {
        match self {
            Self::F32 => 4.0,
            Self::Bf16 => 2.0,
            Self::Mxfp8 => 33.0 / 32.0,
        }
    }
}

pub(super) fn mxfp8_pre_len(m: usize, k: usize) -> usize {
    (m * k / 128) * 33
}

fn mx8_prep_blocks(m: usize, k: usize, x_bf16: bool) -> usize {
    let per_group = if x_bf16 { 128 } else { 64 };
    (m * (k / 32)).div_ceil(per_group)
}

pub(super) fn r64_is_k512(k: usize, ks: usize) -> bool {
    k.is_multiple_of(512) && ((k / 256) / ks).is_multiple_of(2)
}

pub(super) fn mx8_defs(
    blk: Option<(&'static str, u32)>,
    evict: Option<u32>,
    x_io: MxIo,
    y_io: MxIo,
    o_io: MxIo,
) -> Vec<(&'static str, usize)> {
    let mut defs = io_defs(
        blk.map(|(n, v)| (n, v as usize)),
        x_io == MxIo::Bf16,
        y_io == MxIo::Bf16,
        o_io == MxIo::Bf16,
    );
    if let Some(v) = evict {
        defs.push(("MM_MX8_EVICT", v as usize));
    }
    for (io, name) in [(x_io, "X_MXFP8"), (y_io, "Y_MXFP8"), (o_io, "O_MXFP8")] {
        if io == MxIo::Mxfp8 {
            defs.push((name, 1));
        }
    }
    defs
}

/// Quantizes activations once into packed E4M3 and UE8M0 scales.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_mm_mxfp8_prep",
    sizes = [self.0.m, self.0.k],
    work = self.0.m * self.0.k,
    accepts = x_accepts(self.0.x_bf16, form),
    emits = f32_only,
    needs = mx8_prep_needs(),
    order = Order::PerConfig,
    source = mx8_source_with(
        "tessera_mm_mxfp8_prep",
        mx8_defs(
            self.0.min_blocks.map(|v| ("MM_PREP_BLK", v)),
            self.0.evict,
            MxIo::from_flags(self.0.x_bf16, false),
            MxIo::F32,
            MxIo::F32,
        ),
    ),
    launches = mx8_prep_launches,
    shape = Shape::grid((mx8_prep_blocks(self.0.m, self.0.k, self.0.x_bf16), 1), 256),
    load = mx8_prep_load,
    load_key = self.0.load_key(),
    shared,
    unproven,
    pdl,
)]
pub(super) struct Mxfp8Prep(pub(super) tessera_linear::io::PrepSpec);

fn mx8_prep_needs() -> Needs {
    Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, 0, 256)
    }
}

fn mx8_prep_load(p: &Mxfp8Prep, _: usize) -> Option<Load> {
    let groups = mx8_prep_blocks(p.0.m, p.0.k, p.0.x_bf16);
    p.0.load(groups, (4 * mxfp8_pre_len(p.0.m, p.0.k)) as f64)
}

fn mx8_prep_launches(p: &Mxfp8Prep, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.out(),
        Arg::count(p.0.m),
        Arg::count(p.0.k),
    ];
    crate::one_launch(args, p.shape().expect("a grid"))
}

/// Blackwell native block-scaled MXFP8 Tensor-Core matmul (128x128 or 64x64).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.ks > 1 { "fast_mm_mxfp8_mx8_sk" } else { "fast_mm_mxfp8_mx8" },
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = mx8_mm_accepts,
    emits = self.y_io.matches(form),
    needs = mx8_mm_needs(self),
    order = Order::PerConfig,
    source = mx8_mm_source(self),
    launches = mx8_mm_launches,
    shape = Shape::grid(
        (
            self.n.div_ceil(if self.r64 { 64 } else { 128 }) * self.ks,
            self.m.div_ceil(if self.r64 { 64 } else { 128 }),
        ),
        256,
    ),
    load = mx8_mm_load,
    load_key = tessera_lower::load_key((
        (self.m, self.n, self.k, self.ks, self.mode, self.min_blocks, self.evict),
        (self.form.name(), self.x_mx8, self.r64, self.r64_s512_odd, self.r64_smem_epi, self.y_io, self.o_io),
    )),
    unproven,
    pdl,
)]
struct Mxfp8Mx8 {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mode: u32,
    min_blocks: Option<u32>,
    evict: Option<u32>,
    x_mx8: bool,
    r64: bool,
    r64_s512_odd: bool,
    r64_smem_epi: bool,
    y_io: MxIo,
    o_io: MxIo,
    form: &'static dyn Stored,
}

fn mx8_mm_source(k: &Mxfp8Mx8) -> tessera_lower::Source {
    let planar = k.form.name() == "mxfp8p";
    let entry = match (planar, k.r64, k.ks > 1, r64_is_k512(k.k, k.ks)) {
        (false, true, true, true) => "tessera_mm_mxfp8_r64_mx8_sk",
        (false, true, false, true) => "tessera_mm_mxfp8_r64_mx8",
        (false, true, true, false) => "tessera_mm_mxfp8_r64_mx8_k256_sk",
        (false, true, false, false) => "tessera_mm_mxfp8_r64_mx8_k256",
        (false, false, true, _) => "tessera_mm_mxfp8_mx8_sk",
        (false, false, false, _) => "tessera_mm_mxfp8_mx8",
        (true, true, true, true) => "tessera_mm_mxfp8p_r64_mx8_sk",
        (true, true, false, true) => "tessera_mm_mxfp8p_r64_mx8",
        (true, true, true, false) => "tessera_mm_mxfp8p_r64_mx8_k256_sk",
        (true, true, false, false) => "tessera_mm_mxfp8p_r64_mx8_k256",
        (true, false, true, _) => "tessera_mm_mxfp8p_mx8_sk",
        (true, false, false, _) => "tessera_mm_mxfp8p_mx8",
    };
    let mut defs = mx8_defs(
        k.min_blocks.map(|v| {
            let def = match (k.r64, k.ks > 1) {
                (true, _) => "MM_MX8_R64_BLK",
                (false, true) => "MM_MX8_SK_BLK",
                (false, false) => "MM_MX8_BLK",
            };
            (def, v)
        }),
        k.evict,
        MxIo::from_flags(false, k.x_mx8),
        k.y_io,
        k.o_io,
    );
    if planar {
        defs.push(("MM_MX8_PLANAR", 1));
    }
    if k.r64 && k.r64_s512_odd && !planar && !r64_is_k512(k.k, k.ks) {
        defs.push(("MM_MX8_R64_S512_ODD", 1));
    }
    if k.r64 && k.r64_smem_epi {
        defs.push(("MM_MX8_R64_SMEM_EPI", 1));
    }
    mx8_source_with(entry, defs)
}

fn mx8_mm_accepts(k: &Mxfp8Mx8, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == if k.x_mx8 { "mxfp8" } else { "f32" },
        1 => form.name() == k.form.name(),
        2 => k.o_io.matches(form),
        _ => form.name() == "f32",
    }
}

fn mx8_mm_needs(k: &Mxfp8Mx8) -> Needs {
    let planar = k.form.name() == "mxfp8p";
    let k512 = r64_is_k512(k.k, k.ks);
    let use_k128 = !k512 && if planar { k.ks > 1 } else { !k.r64_s512_odd };
    let dynamic_shared = match (k.r64, k.x_mx8) {
        (true, _) if use_k128 => MX8_R64_K256_SMEM,
        (true, _) => MX8_R64_SMEM,
        (false, true) => MX8_SMEM_IX,
        (false, false) => MX8_SMEM,
    };
    Needs {
        dynamic_shared,
        mxfp8_tile: true,
        ..needs(Backend::Cuda, 0, 256)
    }
}

fn mx8_mm_load(k: &Mxfp8Mx8, _: usize) -> Option<Load> {
    let tile = if k.r64 { 64 } else { 128 };
    let groups = k.n.div_ceil(tile) * k.ks * k.m.div_ceil(tile);
    let o_elem = k.o_io.elem_bytes();
    let y_elem = k.y_io.elem_bytes();
    let mut reads = vec![
        k.form.bytes(k.n * k.k) as f64,
        (4 * mxfp8_pre_len(k.m, k.k)) as f64,
    ];
    push_epi_reads_sized(&mut reads, k.mode, o_elem, k.m, k.n);
    let planar = k.form.name() == "mxfp8p";
    let k512 = k.r64
        && (r64_is_k512(k.k, k.ks)
            || (planar && k.ks == 1)
            || (!planar && k.r64_s512_odd));
    let step = if k512 { 512.0 } else { 128.0 };
    let mut load = Load {
        threads: groups * 256,
        group: 256,
        trips: k.k as f64 / (step * k.ks as f64),
        reads,
        written: y_elem * (k.ks * k.m * k.n) as f64,
        flight: if k512 {
            24.0
        } else if k.r64 {
            16.0
        } else {
            1024.0
        },
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    if !k.r64 {
        load.trip.held = 203.0;
        load.trip.shared = 24.0;
    } else if !k512 {
        load.trip.shared = 12.0;
    }
    load.trip.loads = match (k.r64, k512) {
        (true, true) => 10.25,
        (true, false) => 3.0,
        (false, _) => 8.5,
    };
    load.trip.width = 16.0;
    load.trip.fp8_flops = if k.r64 && !k512 { 4_096.0 } else { 16_384.0 };
    Some(load)
}

fn mx8_mm_launches(k: &Mxfp8Mx8, step: &Step) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(if has_other(k.mode) { 2 } else { 0 }),
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::value(&k.mode),
    ];
    if k.ks > 1 {
        args.push(Arg::count(k.ks));
    }
    crate::one_launch(args, k.shape().expect("a grid"))
}

/// Split-K reduction with optional MXFP8 epilogue and output quantization.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_mm_reduce_mx8",
    sizes = [self.m, self.n, self.ks],
    work = self.m * self.n * self.ks,
    accepts = if input == 1 { self.o_io.matches(form) } else { form.name() == "f32" },
    emits = self.y_io.matches(form),
    needs = mx8_prep_needs(),
    order = Order::PerConfig,
    source = mx8_source_with(
        "tessera_mm_reduce_mx8",
        mx8_defs(
            self.min_blocks.map(|v| ("MM_PREP_BLK", v)),
            self.evict,
            MxIo::F32,
            self.y_io,
            self.o_io,
        ),
    ),
    launches = mx8_red_launches,
    shape = Shape::grid(((self.n / 4).div_ceil(256), self.m), 256),
    load = mx8_red_load,
    load_key = tessera_lower::load_key((
        self.m, self.n, self.ks, self.mode, self.min_blocks, self.evict, self.y_io, self.o_io,
    )),
    unproven,
    pdl,
)]
pub(super) struct Mxfp8Reduce {
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) ks: usize,
    pub(super) mode: u32,
    pub(super) min_blocks: Option<u32>,
    pub(super) evict: Option<u32>,
    pub(super) y_io: MxIo,
    pub(super) o_io: MxIo,
}

fn mx8_red_load(r: &Mxfp8Reduce, _: usize) -> Option<Load> {
    let mut reads = vec![(4 * r.ks * r.m * r.n) as f64];
    push_epi_reads_sized(&mut reads, r.mode, r.o_io.elem_bytes(), r.m, r.n);
    Some(Load {
        threads: (r.n / 4).div_ceil(256) * r.m * 256,
        group: 256,
        trips: r.ks as f64,
        reads,
        written: r.y_io.elem_bytes() * (r.m * r.n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn mx8_red_launches(r: &Mxfp8Reduce, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(usize::from(has_other(r.mode))),
        step.out(),
        Arg::count(r.m),
        Arg::count(r.n),
        Arg::count(r.ks),
        Arg::value(&r.mode),
    ];
    crate::one_launch(args, r.shape().expect("a grid"))
}

fn draft_mx8(
    site: MmSite,
    epi: Epi,
    r64: bool,
    r64_s512_odd: bool,
    r64_smem_epi: bool,
) -> Vec<Draft> {
    let mut drafts = Vec::with_capacity(3);
    let x_read = if site.x_mx8 {
        Read::Node(site.x)
    } else {
        let prep = Mxfp8Prep(tessera_linear::io::PrepSpec {
            m: site.m,
            k: site.k,
            min_blocks: site.prep_min_blocks,
            evict: site.evict,
            x_bf16: site.x_bf16,
        });
        drafts.push(Draft::new(
            prep,
            [Read::Node(site.x)],
            mxfp8_pre_len(site.m, site.k),
        ));
        Read::Draft(0)
    };
    let mm_idx = drafts.len();
    let split = site.ks > 1;
    let (y_io, o_io) = if split {
        (MxIo::F32, MxIo::F32)
    } else {
        (
            MxIo::from_flags(epi.y_bf16, epi.y_mx8),
            MxIo::from_flags(epi.o_bf16, epi.o_mx8),
        )
    };
    let mm = Mxfp8Mx8 {
        m: site.m,
        n: site.n,
        k: site.k,
        ks: if split { site.ks } else { 1 },
        mode: if split { 0 } else { epi.mode },
        min_blocks: site.min_blocks,
        evict: site.evict,
        x_mx8: site.x_mx8,
        r64,
        r64_s512_odd: r64 && r64_s512_odd,
        r64_smem_epi: r64 && r64_smem_epi,
        y_io,
        o_io,
        form: site.form,
    };
    if split {
        drafts.push(Draft::new(
            mm,
            [x_read, Read::Node(site.w)],
            site.ks * site.m * site.n,
        ));
        drafts.push(site.reduce_draft(mm_idx, epi));
        return drafts;
    }
    let reads = [x_read, Read::Node(site.w)]
        .into_iter()
        .chain(epi.other.map(Read::Node));
    drafts.push(Draft::new(mm, reads, site.m * site.n));
    drafts
}

fn mx8_planar_site(tree: &Tree, mat: T) -> Option<MmSite> {
    let MatmulBase {
        x,
        w,
        m,
        n,
        k,
        x_bf16,
        x_f16,
        x_mx8,
        form,
    } = check_mm_base_f16(tree, mat, false, 1)?.ok()?;
    if m < 2 || x_f16 || form.name() != "mxfp8p" || !n.is_multiple_of(16) || !k.is_multiple_of(256)
    {
        return None;
    }
    Some(MmSite {
        x,
        w,
        m,
        n,
        k,
        ks: 1,
        kind: MmKind::Mxfp8,
        min_blocks: None,
        prep_min_blocks: None,
        reduce_min_blocks: None,
        evict: None,
        rms_eps: None,
        x_bf16,
        x_f16,
        x_mx8,
        w8a16: false,
        form,
        x_pairs: false,
        sliced_exact: tree.node(mat).args[1] != w && tree.compute_at(mat) == Compute::Exact,
    })
}

fn mx8_site(tree: &Tree, mat: T) -> Option<MmSite> {
    let mut site = mm_site_mx8(tree, mat)?;
    // Sliced weights must not bypass Exact with prep.
    if site.sliced_exact && !site.x_mx8 {
        return None;
    }
    let target = crate::plan_target(tree, site.m);
    let mx_tune = Mx8Tune::at(&tree.knobs, target);
    let sk_tune = Mx8SkTune::at(&tree.knobs, target);
    if !matches!(site.form.name(), "mxfp8" | "mxfp8p") || site.m < mx_tune.min_rows() {
        return None;
    }
    let chunks = site.k / 256;
    let set = fit_splits(sk_tune.splits(), chunks)
        .or_else(|| fit_splits(Mxfp8SkTune::at(&tree.knobs, target).splits(), chunks));
    let max_n = mx_tune.max_sk_n();
    let base = || {
        mxfp8_tile_ks(
            site.m,
            site.n,
            site.k,
            128,
            mx_tune.min_groups(),
            24,
            mx_tune.target_groups(),
        )
    };
    site.ks = set.unwrap_or_else(|| {
        if max_n > 0 && site.n > max_n {
            1
        } else {
            base()
        }
    });
    site.min_blocks = if site.ks > 1 {
        sk_tune.min_blocks()
    } else {
        mx_tune.min_blocks()
    }
    .map(|v| v as u32);
    site.prep_min_blocks = mx_tune.prep_min_blocks().map(|v| v as u32);
    site.reduce_min_blocks = sk_tune.reduce_min_blocks().map(|v| v as u32);
    site.evict = mx_tune.evict().map(|v| v as u32);
    Some(site)
}

fn r64_eligible(tree: &Tree, at: T, site: &MmSite, epi: &Epi) -> bool {
    !site.x_mx8
        && tree.compute_at(at) == Compute::Bf16
        && site.m > 16
        && site.m <= 64
        && site.n >= 256
        && site.k.is_multiple_of(256)
        && !epi.y_mx8
        && !epi.o_mx8
        && !has_bias2(epi.mode)
        && epilogue::code(epi.mode) != EPI_BIAS_ADD
}

fn draft_mx8_128(tree: &Tree, at: T, wide: bool) -> Option<Vec<Draft>> {
    let f = if wide { mx8_wide_site } else { mx8_site };
    let (site, epi) = match_mm_site(tree, at, f)?;
    let target = crate::plan_target(tree, site.m);
    if Mx8Tune::at(&tree.knobs, target).min_rows() == 64 && r64_eligible(tree, at, &site, &epi) {
        return None;
    }
    Some(draft_mx8(site, epi, false, false, false))
}

pub(crate) fn propose_mm_mx8(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft_mx8_128(tree, at, false)
}

fn mx8_wide_site(tree: &Tree, mat: T) -> Option<MmSite> {
    let mut site = mx8_site(tree, mat)?;
    if !site.x_mx8 && tree.compute_at(mat) != Compute::Bf16 {
        return None;
    }
    let target = crate::plan_target(tree, site.m);
    let sk_tune = Mx8SkTune::at(&tree.knobs, target);
    if fit_splits(sk_tune.splits(), site.k / 256).is_some()
        || fit_splits(Mxfp8SkTune::at(&tree.knobs, target).splits(), site.k / 256).is_some()
    {
        return None;
    }
    let min_g = Mx8Tune::at(&tree.knobs, target).wide_min_groups();
    let ks = mxfp8_tile_ks(site.m, site.n, site.k, 128, min_g, 48, 160);
    if ks <= site.ks {
        return None;
    }
    site.ks = ks;
    site.min_blocks = sk_tune.min_blocks().map(|v| v as u32);
    Some(site)
}

pub(crate) fn propose_mm_mx8_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft_mx8_128(tree, at, true)
}

fn mx8_r64_site<const WIDE: bool>(tree: &Tree, mat: T) -> Option<MmSite> {
    let mut site = mm_site(tree, mat).or_else(|| mx8_planar_site(tree, mat))?;
    if !matches!(site.form.name(), "mxfp8" | "mxfp8p")
        || site.x_mx8
        || tree.compute_at(mat) != Compute::Bf16
        || !(17..=64).contains(&site.m)
        || site.n < 256
        || !site.k.is_multiple_of(256)
    {
        return None;
    }
    let target = crate::plan_target(tree, site.m);
    let mx = Mx8Tune::at(&tree.knobs, target);
    let chunks = site.k / 256;
    let base = site.n.div_ceil(64) * site.m.div_ceil(64);
    let ks = R64_KS.ks(chunks, base);
    site.ks = if WIDE {
        let w = R64_WIDE_KS.ks(chunks, base);
        (w > ks).then_some(w)?
    } else {
        ks
    };
    site.min_blocks = mx.r64_min_blocks().map(|v| v as u32);
    site.prep_min_blocks = mx.prep_min_blocks().map(|v| v as u32);
    site.reduce_min_blocks = Mx8SkTune::at(&tree.knobs, target)
        .reduce_min_blocks()
        .map(|v| v as u32);
    site.evict = mx.evict().map(|v| v as u32);
    Some(site)
}

fn draft_r64_mx8<const WIDE: bool>(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_site(tree, at, mx8_r64_site::<WIDE>)?;
    if epi.y_mx8 || epi.o_mx8 || has_bias2(epi.mode) || epilogue::code(epi.mode) == EPI_BIAS_ADD {
        return None;
    }
    let mx = Mx8Tune::at(&tree.knobs, crate::plan_target(tree, site.m));
    Some(draft_mx8(
        site,
        epi,
        true,
        mx.r64_s512_odd() != 0,
        mx.r64_smem_epi() != 0,
    ))
}

pub(crate) fn propose_r64_mx8(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft_r64_mx8::<false>(tree, at)
}

pub(crate) fn propose_r64_mx8_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    draft_r64_mx8::<true>(tree, at)
}

/// The r64 MX8 split, then its wide variant.
pub(super) const R64_KS: SplitK = SplitK::new(32, 0, [4, 4], 48);
pub(super) const R64_WIDE_KS: SplitK = SplitK::new(128, 32, [6, 9], 160);

pub(super) fn mxfp8_ks(n: usize, k: usize, wide: bool, target: usize) -> usize {
    let chunks = k / 256;
    let nb = n / 16;
    let stop = if wide { 112 } else { 128 };
    SplitK::new(stop, 32, [6, 12], target).ks(chunks, nb)
}

pub(super) fn mxfp8_tile_ks(
    m: usize,
    n: usize,
    k: usize,
    tile: usize,
    min_groups: usize,
    mid_groups: usize,
    target: usize,
) -> usize {
    let chunks = k / 256;
    let base = n.div_ceil(tile) * m.div_ceil(tile);
    SplitK::new(min_groups, mid_groups, [4, 12], target).ks(chunks, base)
}

pub(super) fn mxfp8_tile_ops(load: &mut Load, rows: usize, m: usize, x_bf16: bool) {
    let active = m.min(rows) as f64;
    let x_elem = if x_bf16 { 2.0 } else { 4.0 };
    let x_loads = 0.5 * active;
    let loads = 2.0625 + x_loads;
    let bytes = 33.0 + 2.0 * active * x_elem;
    load.trip.e4m3 = 32.0;
    load.trip.held = match rows {
        32 => 112.0,
        16 => 96.0,
        _ => 80.0,
    };
    if rows == 32 {
        load.group_bytes = 17_920.0;
        load.trip.fresh = 0.0;
        load.trip.float = 32.0;
        load.trip.shared = 20.0;
    }
    load.trip.bf16_flops = (2 * 2 * 16 * rows * 256 / 128) as f64;
    load.trip.loads = loads;
    load.trip.width = bytes / loads;
}

/// One 64-row MXFP8 tile step, with optional double buffering.
pub(super) fn mx64_tile_ops(load: &mut Load, dbuf: bool, group_bytes: usize, serial: bool) {
    let (fl, e4, sh) = if dbuf {
        (192.0, 128.0, 32.0)
    } else {
        (320.0, 256.0, 48.0)
    };
    load.group_bytes = group_bytes as f64;
    let t = &mut load.trip;
    (t.fresh, t.serial) = (0.0, serial);
    (t.held, t.bf16_flops, t.loads, t.width) = (133.0, 8192.0, 20.25, 16.0);
    (t.float, t.e4m3, t.shared) = (fl, e4, sh);
}

pub(super) fn mxfp8_small_load(
    load: &mut Load,
    kind: MmKind,
    ks: usize,
    m: usize,
    n: usize,
    x_bf16: bool,
) {
    if kind.is_fused_split() {
        let sk_bytes = (4 * ks * m * n) as f64;
        load.reads.push(sk_bytes);
        load.written += sk_bytes;
    }
    load.flight = 16.0;
    let rows = match kind {
        MmKind::Mxfp8Mid | MmKind::Mxfp8MidSplit => 32,
        MmKind::Mxfp8Wide | MmKind::Mxfp8WideSplit => 16,
        _ => 8,
    };
    mxfp8_tile_ops(load, rows, m, x_bf16);
}

fn mxfp8_wide_site(tree: &Tree, mat: T) -> Option<MmSite> {
    let mut site = mm_site(tree, mat)?;
    let target = crate::plan_target(tree, site.m);
    let mx_tune = Mxfp8Tune::at(&tree.knobs, target);
    let tall_rows = mx_tune.tall_rows();
    let planar = site.form.name() == "mxfp8p";
    if !(planar || site.form.name() == "mxfp8")
        || site.m > 64
        || fit_splits(Mxfp8SkTune::at(&tree.knobs, target).splits(), site.k / 256).is_some()
    {
        return None;
    }
    let chunks = site.k / 256;
    let nb = site.n / 16;
    let wide_rows = mx_tune.wide_rows();
    let narrow = site.m > 16 && nb < 16;
    let (kind, ks) = if site.m > 16 && site.m <= tall_rows && !narrow {
        let min_g = mx_tune.tall_min_groups();
        let target = mx_tune.tall_target_groups();
        let ks = mxfp8_tile_ks(site.m, site.n, site.k, 64, min_g, 64, target);
        let kind = if ks > 1 {
            MmKind::Mxfp8TallDbufSplit
        } else {
            MmKind::Mxfp8TallDbuf
        };
        if site.kind == kind && ks <= site.ks {
            return None;
        }
        (kind, ks)
    } else {
        let (kind, down) = if site.m <= wide_rows {
            (MmKind::Mxfp8Split, 1)
        } else if site.m <= 16 || narrow {
            (MmKind::Mxfp8WideSplit, site.m.div_ceil(16))
        } else {
            return None;
        };
        let base = nb * down;
        let (stop, target) = if site.m > tall_rows {
            (96, 192)
        } else {
            (384, 576)
        };
        let ks = SplitK::new(stop, 128, [4, 12], target).ks(chunks, base);
        let ks = planar_ks(site.form, site.k, ks);
        if ks <= 1 || (site.kind == kind && ks <= site.ks) {
            return None;
        }
        (kind, ks)
    };
    site.rebind(tree, kind, ks);
    Some(site)
}

fn wide_draft(tree: &Tree, site: MmSite, epi: Epi) -> Option<Vec<Draft>> {
    let code = epilogue::code(epi.mode);
    if site.is_lossy_on_exact(&tree.chip)
        || (!site.kind.is_split()
            && !site.kind.takes_bias2()
            && (code == EPI_BIAS_ADD || has_bias2(epi.mode)))
    {
        return None;
    }
    Some(site.draft(epi))
}

pub(crate) fn propose_mm_mxfp8_wide(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_site(tree, at, mxfp8_wide_site)?;
    let code = epilogue::code(epi.mode);
    if matches!(
        site.kind,
        MmKind::Mxfp8Split | MmKind::Mxfp8WideSplit | MmKind::Mxfp8MidSplit
    ) && (matches!(
        code,
        EPI_GELU_TANH | EPI_GELU | EPI_BIAS_ADD | EPI_BIAS_SILU
    ) || has_bias2(epi.mode))
    {
        return None;
    }
    wide_draft(tree, site, epi)
}

pub(crate) fn propose_mxfp8_wide_fallback(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (mut site, epi) = match_cuda_site(tree, at, mxfp8_wide_site)?;
    if site.form.name() == "mxfp8p" {
        return None;
    }
    site.kind = site.kind.fallback_r64()?;
    wide_draft(tree, site, epi)
}

crate::cuda_rule!("fast_mm_mxfp8_wide", propose_mm_mxfp8_wide);
crate::cuda_rule!("fast_mm_mxfp8_wide_fallback", propose_mxfp8_wide_fallback);

/// f32 rows to BF16 pairs once for the MXINT8 tiles.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_mm_x_bf16",
    sizes = [self.len],
    work = self.len,
    emits = super::f32_only,
    needs = needs(Backend::Cuda, 0, 256),
    order = Order::PerConfig,
    source = super::bf16_source_with("tessera_mm_x_bf16", Vec::new()),
    launches = x_bf16_launches,
    shape = Shape::grid(((self.len / 4).div_ceil(256), 1), 256),
    load = x_bf16_load,
    load_key = tessera_lower::load_key(self.len),
    unproven,
)]
pub(super) struct XBf16 {
    pub(super) len: usize,
}

fn x_bf16_launches(k: &XBf16, step: &Step) -> Vec<Launch> {
    let args = vec![step.read(0), step.out(), Arg::value(&((k.len / 4) as u64))];
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

fn x_bf16_load(k: &XBf16, _: usize) -> Option<Load> {
    let reads = vec![(4 * k.len) as f64];
    let written = (2 * k.len) as f64;
    Some(Load {
        threads: k.len / 4,
        group: 256,
        trips: 1.0,
        reads,
        written,
        ..Load::default()
    })
}

/// Keeps each planar split on whole 512-column chunks.
pub(super) fn planar_ks(form: &dyn Stored, k: usize, ks: usize) -> usize {
    if form.name() == "mxfp8p" {
        tessera_linear::io::pick_divisor(k / 512, ks, ks)
    } else {
        ks
    }
}

pub(super) fn mm_entry_blk(kind: MmKind, form: &str) -> (&'static str, &'static str) {
    use MmKind::*;
    let (planar, i4g) = (form == "mxfp8p", form == "int4_g32");
    macro_rules! mx {
        ($s:literal) => {
            if planar {
                concat!("tessera_mm_mxfp8p_", $s)
            } else {
                concat!("tessera_mm_mxfp8_", $s)
            }
        };
    }
    macro_rules! i4 {
        ($s:literal) => {
            if i4g {
                concat!("tessera_mm_int4_g32_", $s)
            } else {
                concat!("tessera_mm_int4_", $s)
            }
        };
    }
    match kind {
        Bf16 => ("tessera_mm_bf16", "MM_BF16_BLK"),
        Bf16Split => ("tessera_mm_bf16_ks2", "MM_BF16_KS2_BLK"),
        Bf16SplitK => ("tessera_mm_bf16_sk", "MM_BF16_SK_BLK"),
        Bf16Tall => ("tessera_mm_bf64", "MM_BF64_BLK"),
        Bf16TallSplit => ("tessera_mm_bf64_sk", "MM_BF64_SK_BLK"),
        Bf16Wide => ("tessera_mm_bf128", "MM_BF128_BLK"),
        Bf16Big => ("tessera_mm_bf128x128", "MM_BF128X128_BLK"),
        Mxint8 => ("tessera_mm_mxi8", "MM_MXI8_BLK"),
        Mxint8Split => ("tessera_mm_mxi8_sk", "MM_MXI8_SK_BLK"),
        Mxint8Big => ("tessera_mm_mxi8_128", "MM_MXI8_BIG_BLK"),
        Mxfp8 => (mx!("r8"), "MM_MX_R8_BLK"),
        Mxfp8Split => (mx!("r8_sk"), "MM_MX_R8_SK_BLK"),
        Mxfp8Wide => (mx!("r16"), "MM_MX_R16_BLK"),
        Mxfp8WideSplit => (mx!("r16_sk"), "MM_MX_R16_SK_BLK"),
        Mxfp8Mid => (mx!("r32"), "MM_MX_R32_BLK"),
        Mxfp8MidSplit => (mx!("r32_sk"), "MM_MX_R32_SK_BLK"),
        Mxfp8Tall => (mx!("r64"), "MM_MX_R64_BLK"),
        Mxfp8TallSplit => (mx!("r64_sk"), "MM_MX_R64_SK_BLK"),
        Mxfp8TallDbuf => (mx!("r64_dbuf"), "MM_MX_R64_DBUF_BLK"),
        Mxfp8TallDbufSplit => (mx!("r64_dbuf_sk"), "MM_MX_R64_DBUF_SK_BLK"),
        Int4 => (i4!("r8"), "MM_I4_R8_BLK"),
        Int4Split => (i4!("r8_sk"), "MM_I4_R8_SK_BLK"),
        Int4Wide => (i4!("r16"), "MM_I4_R16_BLK"),
        Int4WideSplit => (i4!("r16_sk"), "MM_I4_R16_SK_BLK"),
        Int4Tall => ("tessera_mm_int4_r64", "MM_I4_R64_BLK"),
        Int4TallSplit => ("tessera_mm_int4_r64_sk", "MM_I4_R64_SK_BLK"),
        F32Narrow => ("tessera_mm_f32_narrow", "MM_F32_NARROW_BLK"),
        Bf16Narrow => ("tessera_mm_bf16_narrow", "MM_BF16_NARROW_BLK"),
    }
}

pub(super) fn int4_small_load(t: &mut tessera_lower::Ops, kind: MmKind, m: usize, i4g: bool) {
    use MmKind::*;
    t.width = 16.0;
    match (kind, i4g) {
        (Int4 | Int4Split, true) => {
            t.float = (16 * m.min(8) + 8) as f64;
            t.loads = 4.5;
        }
        (Int4Wide | Int4WideSplit, true) => (t.bf16_flops, t.loads) = (512.0, 4.5),
        (Int4 | Int4Split, false) => (t.bf16_flops, t.loads) = (1024.0, 9.0),
        (Int4Wide | Int4WideSplit, false) => (t.bf16_flops, t.loads) = (2048.0, 9.0),
        _ => unreachable!("non-small int4 kind"),
    }
}

pub(super) fn int4_pick(
    f: &str,
    (m, n, k): (usize, usize, usize),
    x_bf16: bool,
    chip: &str,
    (wide_rows, tall_rows): (usize, usize),
    set: Option<usize>,
) -> (MmKind, usize) {
    let chunks = k / 256;
    if m <= tall_rows {
        let bf16_ok = x_bf16 && !tessera_device::sm_arch(chip).is_some_and(|v| v < 80);
        let wide = m > wide_rows && (f != "int4_g32" || bf16_ok);
        let nb = (n / 16) * m.div_ceil(if wide { 16 } else { 8 });
        let ks = set.unwrap_or_else(|| SplitK::new(112, 32, [6, 12], 320).ks(chunks, nb));
        let kind = match (wide, ks > 1) {
            (false, true) => MmKind::Int4Split,
            (false, false) => MmKind::Int4,
            (true, true) => MmKind::Int4WideSplit,
            (true, false) => MmKind::Int4Wide,
        };
        (kind, ks)
    } else {
        let base = n.div_ceil(128) * m.div_ceil(64);
        let ks = set.unwrap_or_else(|| SplitK::new(96, 48, [4, 12], 144).ks(chunks, base));
        (if ks > 1 { MmKind::Int4TallSplit } else { MmKind::Int4Tall }, ks)
    }
}
