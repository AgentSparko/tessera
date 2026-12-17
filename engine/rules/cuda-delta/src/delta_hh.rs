//! Native CUDA multi-Householder Gated DeltaProduct rules.

use crate::kit::{
    Backend, accepts_io, delta_args, emits_io, form_bf16, kernel_file, needs, plan_target,
};
use tessera_graph::Order;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Read, Shape, Step, T, Tree, load_key, sites,
};

const DEC_MAX_ROWS: usize = 16;
const HH_SMEM: usize = 256;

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
    }
    entries {
        cdh_dec_groups = 3, chip "sm_121";
        cdh_c64_groups = 6, chip "sm_121";
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HhMode {
    One128,
    Dec128,
    Wide128,
    Chunk128,
    Chunk64,
}

impl HhMode {
    fn entry(self, bf16: bool) -> &'static str {
        match (bf16, self) {
            (false, Self::One128) => "cuda_delta_hh_one128",
            (false, Self::Dec128) => "cuda_delta_hh_dec128",
            (false, Self::Wide128) => "cuda_delta_hh_wide128",
            (false, Self::Chunk128) => "cuda_delta_hh_128",
            (false, Self::Chunk64) => "cuda_delta_hh_64",
            (true, Self::One128) => "cuda_delta_hh_one128_bf16",
            (true, Self::Dec128) => "cuda_delta_hh_dec128_bf16",
            (true, Self::Wide128) => "cuda_delta_hh_wide128_bf16",
            (true, Self::Chunk128) => "cuda_delta_hh_128_bf16",
            (true, Self::Chunk64) => "cuda_delta_hh_64_bf16",
        }
    }

    fn group(self) -> [usize; 2] {
        match self {
            Self::One128 | Self::Dec128 | Self::Wide128 => [128, 64],
            Self::Chunk128 | Self::Chunk64 => [128, 32],
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_delta_hh",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * self.site.householder * 4,
    guess = GUESS * 0.25,
    accepts = hh_accepts,
    emits = hh_emits,
    needs = needs(Backend::Cuda, HH_SMEM, 128),
    order = Order::PerConfig,
    source = PORT.source(self.tune, self.mode.entry(self.io_flags != 0)),
    launches = hh_launches,
    commit = hh_commit,
    load_key = hh_load_key(self),
    no_spare, pdl,
)]
struct CudaDeltaHh {
    site: sites::Delta,
    keeping: Keeping,
    mode: HhMode,
    tune: base::Tune,
    io_flags: u8,
}

fn hh_load_key(k: &CudaDeltaHh) -> u64 {
    let d = &k.site;
    load_key((
        k.mode as u8,
        d.seqs,
        d.rows,
        d.heads,
        d.kv_heads,
        d.key_width,
        d.width,
        d.householder,
        k.keeping as u8,
        k.io_flags,
    ))
}

fn hh_accepts(k: &CudaDeltaHh, input: usize, form: &dyn Stored) -> bool {
    accepts_io(k.io_flags, input, form)
}

fn hh_emits(k: &CudaDeltaHh, form: &dyn Stored) -> bool {
    emits_io(k.io_flags, form)
}

fn hh_launches(k: &CudaDeltaHh, step: &Step) -> Vec<Launch> {
    let [threads, cols] = k.mode.group();
    let store = usize::from(k.keeping != Keeping::Peeks)
        | (usize::from(k.io_flags) << 1)
        | (k.site.householder << 8);
    let blocks = k.site.seqs * k.site.heads * k.site.width.div_ceil(cols);
    let args = delta_args(&k.site, k.keeping, step, store);
    vec![Launch {
        args,
        shape: Shape::grid((blocks, 1), threads),
    }]
}

fn hh_commit(k: &CudaDeltaHh) -> Option<KernelRef> {
    k.keeping.twin(|keeping| CudaDeltaHh { keeping, ..*k })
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

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    let site: sites::Delta = tree.site(at)?;
    if site.householder <= 1
        || site.vector_decay
        || site.width == 0
        || !site.width.is_multiple_of(8)
        || site.kv_heads == 0
    {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;
    let out_bf = form_bf16(writable(tree.node(at).form))?;
    let mut io_flags = u8::from(out_bf) << 5;
    for (i, r) in site.reads.into_iter().enumerate() {
        io_flags |= u8::from(form_bf16(tree.node(r).form)?) << i;
    }
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let plan = plan_target(tree, site.rows.most());
    let rows = site.rows.most();
    let [dec_max, one_row, slot_rows] = crate::delta::row_knobs(tree, rows);
    let wide =
        rows > DEC_MAX_ROWS && rows <= site.seqs * slot_rows && site.width.is_multiple_of(16);
    let mode = match pick_mode(&site, dec_max, one_row)? {
        HhMode::Chunk128 if wide => HhMode::Wide128,
        mode => mode,
    };
    let kernel = CudaDeltaHh {
        site,
        keeping: tree.keeping(),
        mode,
        tune: port.tune(&tree.knobs, &plan),
        io_flags,
    };
    Some(Ok(vec![Draft::new(kernel, reads, site.out())]))
}
