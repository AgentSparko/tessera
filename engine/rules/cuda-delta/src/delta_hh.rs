//! Native CUDA and ROCm multi-Householder Gated DeltaProduct rules.

use crate::kit::{Backend, accepts_io, delta_args, emits_io, kernel_file, needs, plan_target};
use tessera_device::{cuda_prefixed, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Compute, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Source, Step, T,
    Tree, load_key, sites,
};

const KERNEL: &str = include_str!("delta_hh.cu");
const DEC_MAX_ROWS: usize = 16;
const HH_SMEM: usize = 256;

tessera_device::device_module!(rocm_hh_source = Rocm("delta_hh.kernel", KERNEL));

tessera_lower::knob_table! {
    kernel "rocm_delta_hh" as RocmTune;
    dec_max_rows = DEC_MAX_ROWS, knob 0..=16;
    one_row = 1, knob 0..=1;
    dec_v4 = 1, knob 0..=1;
    chunk_v4 = 0, knob 0..=1;
    waves_per_eu, knob 1..=16, unset;
}

kernel_file! {
    kernel = "delta_hh",
    file = "delta_hh.cu",
    rule = "cuda_delta_hh",
    check = propose,
    concrete {
        cdh_threads: CDH_THREADS = 128;
        cdh_dec_groups: CDH_DEC_GROUPS = 2, knob 1..=3;
        cdh_c128_groups: CDH_C128_GROUPS = 3, knob 1..=4;
        cdh_c64_groups: CDH_C64_GROUPS = 4, knob 1..=7;
        cdh_n16_threads: CDH_N16_THREADS = 64;
        cdh_n16_groups: CDH_N16_GROUPS = 6, knob 1..=12;
    }
    entries {
        cdh_dec_groups = 3, chip "sm_121";
        cdh_c64_groups = 6, chip "sm_121";
    }
}

tessera_lower::knob_table! {
    kernel "cuda_delta_hh_dec" as DecTune;
    dec_narrow = 0, knob 0..=1;
    dec_narrow = 1, chip "sm_121";
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HhMode {
    One128,
    Dec128,
    Wide128,
    Chunk128,
    Chunk64,
    Wy128,
    One128N16,
    Dec128N16,
    Wide128N16,
}

impl HhMode {
    fn entry(self, bf16: bool) -> &'static str {
        match (bf16, self) {
            (_, Self::Wy128) => "cuda_delta_hh_wy",
            (false, Self::One128) => "cuda_delta_hh_one128",
            (false, Self::Dec128) => "cuda_delta_hh_dec128",
            (false, Self::Wide128) => "cuda_delta_hh_wide128",
            (false, Self::Chunk128) => "cuda_delta_hh_128",
            (false, Self::Chunk64) => "cuda_delta_hh_64",
            (false, Self::One128N16) => "cuda_delta_hh_one128_n16",
            (false, Self::Dec128N16) => "cuda_delta_hh_dec128_n16",
            (false, Self::Wide128N16) => "cuda_delta_hh_wide128_n16",
            (true, Self::One128) => "cuda_delta_hh_one128_bf16",
            (true, Self::Dec128) => "cuda_delta_hh_dec128_bf16",
            (true, Self::Wide128) => "cuda_delta_hh_wide128_bf16",
            (true, Self::Chunk128) => "cuda_delta_hh_128_bf16",
            (true, Self::Chunk64) => "cuda_delta_hh_64_bf16",
            (true, Self::One128N16) => "cuda_delta_hh_one128_n16_bf16",
            (true, Self::Dec128N16) => "cuda_delta_hh_dec128_n16_bf16",
            (true, Self::Wide128N16) => "cuda_delta_hh_wide128_n16_bf16",
        }
    }

    fn group(self) -> [usize; 2] {
        match self {
            Self::One128 | Self::Dec128 | Self::Wide128 => [128, 64],
            Self::One128N16 | Self::Dec128N16 | Self::Wide128N16 => [64, 16],
            Self::Wy128 | Self::Chunk128 | Self::Chunk64 => [128, 32],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RocmHhMode {
    One128V2,
    One128V4,
    Dec128V2,
    Dec128V4,
    Chunk128V2,
    Chunk128V4,
    Chunk64,
}

impl RocmHhMode {
    fn entry(self, bf16: bool) -> &'static str {
        match (bf16, self) {
            (false, Self::One128V2) => "rocm_delta_hh_one128_v2",
            (false, Self::One128V4) => "rocm_delta_hh_one128_v4",
            (false, Self::Dec128V2) => "rocm_delta_hh_dec128_v2",
            (false, Self::Dec128V4) => "rocm_delta_hh_dec128_v4",
            (false, Self::Chunk128V2) => "rocm_delta_hh_128_v2",
            (false, Self::Chunk128V4) => "rocm_delta_hh_128_v4",
            (false, Self::Chunk64) => "rocm_delta_hh_64",
            (true, Self::One128V2) => "rocm_delta_hh_one128_v2_bf16",
            (true, Self::One128V4) => "rocm_delta_hh_one128_v4_bf16",
            (true, Self::Dec128V2) => "rocm_delta_hh_dec128_v2_bf16",
            (true, Self::Dec128V4) => "rocm_delta_hh_dec128_v4_bf16",
            (true, Self::Chunk128V2) => "rocm_delta_hh_128_v2_bf16",
            (true, Self::Chunk128V4) => "rocm_delta_hh_128_v4_bf16",
            (true, Self::Chunk64) => "rocm_delta_hh_64_bf16",
        }
    }

    fn group(self) -> [usize; 2] {
        match self {
            Self::One128V4 | Self::Dec128V4 | Self::Chunk128V4 => [128, 64],
            Self::One128V2 | Self::Dec128V2 | Self::Chunk128V2 | Self::Chunk64 => [128, 32],
        }
    }
}

fn rocm_source(waves: Option<usize>, entry: &'static str) -> Source {
    Source::rocm(
        cuda_prefixed(rocm_hh_source(), waves.map(|v| ("ROCM_CDH_WAVES", v))),
        entry,
    )
}

fn site_load_key(
    mode: u8,
    d: &sites::Delta,
    keeping: Keeping,
    io_flags: u8,
    extra: Option<usize>,
) -> u64 {
    load_key((
        mode,
        d.seqs,
        d.rows,
        d.heads,
        d.kv_heads,
        d.key_width,
        d.width,
        d.householder,
        keeping as u8,
        io_flags,
        extra,
    ))
}

fn build_launches(
    site: &sites::Delta,
    keeping: Keeping,
    io_flags: u8,
    [threads, cols]: [usize; 2],
    step: &Step,
) -> Vec<Launch> {
    let store = usize::from(keeping != Keeping::Peeks)
        | (usize::from(io_flags) << 1)
        | (site.householder << 8);
    let blocks = site.seqs * site.heads * site.width.div_ceil(cols);
    let args = delta_args(site, keeping, step, store);
    vec![Launch {
        args,
        shape: Shape::grid((blocks, 1), threads),
    }]
}

fn match_site(tree: &Tree, at: T) -> Option<(sites::Delta, u8, Vec<Read>)> {
    let site: sites::Delta = tree.site(at)?;
    let hh_ok = site.householder > 1 && site.householder <= (u32::MAX >> 8) as usize;
    let (site, reads, io_flags) = crate::delta::check_site(tree, at, site, true, hh_ok)?;
    Some((site, io_flags, reads))
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_hh",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * self.site.householder * 4,
    guess = GUESS * 0.25,
    accepts = hh_accepts,
    emits = hh_emits,
    needs = hh_needs(self),
    order = Order::PerConfig,
    source = hh_source(self),
    launches = hh_launches,
    commit = hh_commit,
    load_key = site_load_key(self.mode as u8, &self.site, self.keeping, self.io_flags, self.wy_groups),
    no_spare, pdl,
)]
struct CudaDeltaHh {
    site: sites::Delta,
    keeping: Keeping,
    mode: HhMode,
    tune: base::Tune,
    wy_groups: Option<usize>,
    io_flags: u8,
}

const WY_KERNEL: &str = include_str!("delta_hh_wy.cu");
tessera_device::device_module!(wy_source = Cuda("delta_hh_wy.cu", WY_KERNEL));

tessera_lower::knob_table! {
    kernel "cuda_delta_hh_wy" as WyTune;
    enabled = 1, knob 0..=1;
    min_rows = 256, knob 17..=65536;
    groups = 4, knob 1..=4;
}

fn hh_source(k: &CudaDeltaHh) -> Source {
    let entry = k.mode.entry(k.io_flags != 0);
    match k.wy_groups {
        Some(groups) => Source::cuda(
            cuda_prefixed(wy_source(), [("CDH_WY_GROUPS", groups)]),
            entry,
        ),
        None => PORT.source(k.tune, entry),
    }
}

fn hh_needs(k: &CudaDeltaHh) -> Needs {
    if k.mode == HhMode::Wy128 {
        Needs {
            bf16_tile: true,
            ..needs(Backend::Cuda, 32_320, 128)
        }
    } else {
        let threads = match k.mode {
            HhMode::One128N16 | HhMode::Dec128N16 | HhMode::Wide128N16 => 64,
            _ => 128,
        };
        needs(Backend::Cuda, HH_SMEM, threads)
    }
}

fn hh_accepts(k: &CudaDeltaHh, input: usize, form: &dyn Stored) -> bool {
    accepts_io(k.io_flags, input, form)
}

fn hh_emits(k: &CudaDeltaHh, form: &dyn Stored) -> bool {
    emits_io(k.io_flags, form)
}

fn hh_launches(k: &CudaDeltaHh, step: &Step) -> Vec<Launch> {
    build_launches(&k.site, k.keeping, k.io_flags, k.mode.group(), step)
}

fn hh_commit(k: &CudaDeltaHh) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaDeltaHh { keeping, ..*k })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_delta_hh",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * self.site.householder * 4,
    guess = GUESS * 0.25,
    accepts = rocm_accepts,
    emits = rocm_emits,
    needs = needs(Backend::Rocm, HH_SMEM, 128),
    order = Order::PerConfig,
    source = rocm_source(self.waves, self.mode.entry(self.io_flags != 0)),
    launches = rocm_launches,
    commit = rocm_commit,
    load_key = site_load_key(self.mode as u8, &self.site, self.keeping, self.io_flags, self.waves),
    no_spare,
)]
struct RocmDeltaHh {
    site: sites::Delta,
    keeping: Keeping,
    mode: RocmHhMode,
    waves: Option<usize>,
    io_flags: u8,
}

fn rocm_accepts(k: &RocmDeltaHh, input: usize, form: &dyn Stored) -> bool {
    accepts_io(k.io_flags, input, form)
}

fn rocm_emits(k: &RocmDeltaHh, form: &dyn Stored) -> bool {
    emits_io(k.io_flags, form)
}

fn rocm_launches(k: &RocmDeltaHh, step: &Step) -> Vec<Launch> {
    build_launches(&k.site, k.keeping, k.io_flags, k.mode.group(), step)
}

fn rocm_commit(k: &RocmDeltaHh) -> Option<KernelRef> {
    k.keeping.twin(|keeping| RocmDeltaHh { keeping, ..*k })
}

fn pick_mode(site: &sites::Delta, dec_max: usize, one_row: usize) -> Option<HhMode> {
    let one = one_row == 1 && site.rows.most() == 1 && dec_max >= 1;
    if dec_max > DEC_MAX_ROWS {
        return None;
    }
    match site.key_width {
        128 if one && site.width.is_multiple_of(16) => Some(HhMode::One128),
        128 if site.rows.most() <= dec_max && site.width.is_multiple_of(16) => Some(HhMode::Dec128),
        128 => Some(HhMode::Chunk128),
        64 => Some(HhMode::Chunk64),
        _ => None,
    }
}

fn pick_rocm_mode(site: &sites::Delta, tune: RocmTune) -> Option<RocmHhMode> {
    let rows = site.rows.most();
    let dec_max = tune.dec_max_rows();
    if dec_max > DEC_MAX_ROWS {
        return None;
    }
    let one = tune.one_row() == 1 && rows == 1 && dec_max >= 1;
    let v4_ok = site.width.is_multiple_of(16);
    let dec_v4 = tune.dec_v4() == 1 && v4_ok;
    let chunk_v4 = tune.chunk_v4() == 1 && v4_ok;
    match site.key_width {
        128 if one => Some(if dec_v4 {
            RocmHhMode::One128V4
        } else {
            RocmHhMode::One128V2
        }),
        128 if rows <= dec_max => Some(if dec_v4 {
            RocmHhMode::Dec128V4
        } else {
            RocmHhMode::Dec128V2
        }),
        128 => Some(if chunk_v4 {
            RocmHhMode::Chunk128V4
        } else {
            RocmHhMode::Chunk128V2
        }),
        64 => Some(RocmHhMode::Chunk64),
        _ => None,
    }
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    let (site, io_flags, reads) = match_site(tree, at)?;
    let rows = site.rows.most();
    let plan = plan_target(tree, rows);
    let [dec_max, one_row, slot_rows] = crate::delta::row_knobs(tree, rows);
    let wide =
        rows > DEC_MAX_ROWS && rows <= site.seqs * slot_rows && site.width.is_multiple_of(16);
    let mut mode = match pick_mode(&site, dec_max, one_row)? {
        HhMode::Chunk128 if wide => HhMode::Wide128,
        mode => mode,
    };
    if DecTune::at(&tree.knobs, plan).dec_narrow() == 1 {
        mode = match mode {
            HhMode::One128 => HhMode::One128N16,
            HhMode::Dec128 => HhMode::Dec128N16,
            HhMode::Wide128 => HhMode::Wide128N16,
            mode => mode,
        };
    }
    let mut wy_groups = None;
    if mode == HhMode::Chunk128 && !site.rows.runtime() && tree.keeping() == Keeping::Stores {
        let wy = WyTune::at(&tree.knobs, plan);
        if rows >= wy.min_rows()
            && wy.enabled() != 0
            && site.householder <= 16
            && site.heads.is_multiple_of(site.kv_heads)
            && tree.compute_at(at) == Compute::Bf16
            && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 80)
        {
            mode = HhMode::Wy128;
            wy_groups = Some(wy.groups());
        }
    }
    let kernel = CudaDeltaHh {
        site,
        keeping: tree.keeping(),
        mode,
        wy_groups,
        tune: port.tune(&tree.knobs, &plan),
        io_flags,
    };
    Some(Ok(vec![Draft::new(kernel, reads, site.out())]))
}

fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, io_flags, reads) = match_site(tree, at)?;
    let plan = plan_target(tree, site.rows.most());
    let tune = RocmTune::at(&tree.knobs, plan);
    let mode = pick_rocm_mode(&site, tune)?;
    let kernel = RocmDeltaHh {
        site,
        keeping: tree.keeping(),
        mode,
        waves: tune.waves_per_eu(),
        io_flags,
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

rocm_rule!("rocm_delta_hh", propose_rocm);
